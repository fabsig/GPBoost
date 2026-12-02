/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
// Sparse Cholesky factorization on the GPU with NVIDIA cuDSS, see cuda_sparse_cholesky.h
#ifdef USE_CUDSS
#include <GPBoost/cuda_sparse_cholesky.h>
#include <GPBoost/cuda_context.h>

#include <cudss.h>

#include <cmath>
#include <cstdio>
#include <vector>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

#define CUDSS_CHECK(call)                                                                                           \
    {                                                                                                               \
        const cudssStatus_t cudss_check_status = (call);                                                            \
        if (cudss_check_status != CUDSS_STATUS_SUCCESS) {                                                           \
            LightGBM::Log::REDebug("cuDSS error %d at %s:%d", (int)cudss_check_status, __FILE__, __LINE__);         \
            return false;                                                                                           \
        }                                                                                                           \
    }

namespace GPBoost {

	namespace {

		// cuDSS takes its work space from the stream-ordered pool of the device, as all other GPU operations of GPBoost
		int AllocateFromPool(void*, void** ptr, size_t size, cudaStream_t stream) {
			return (cudaMallocAsync(ptr, size, stream) == cudaSuccess) ? 0 : 1;
		}

		int ReturnToPool(void*, void* ptr, size_t, cudaStream_t stream) {
			return (cudaFreeAsync(ptr, stream) == cudaSuccess) ? 0 : 1;
		}

	}  // namespace

	struct SparseCholeskyDevice::Impl {
		explicit Impl(cudaStream_t stream)
			: stream(stream), row_ptr(stream), col_idx(stream), values(stream), rhs(stream), solution(stream) {
		}

		~Impl() {
			Destroy();
		}

		/*! \brief Handle, configuration, and data of cuDSS on the stream of the GPU context */
		bool Create() {
			CUDSS_CHECK(cudssCreate(&handle));
			CUDSS_CHECK(cudssSetStream(handle, stream));
			cudssDeviceMemHandler_t handler = {};
			handler.ctx = nullptr;
			handler.device_alloc = AllocateFromPool;
			handler.device_free = ReturnToPool;
			std::snprintf(handler.name, CUDSS_ALLOCATOR_NAME_LEN, "gpboost_pool");
			CUDSS_CHECK(cudssSetDeviceMemHandler(handle, &handler));
			CUDSS_CHECK(cudssConfigCreate(&config));
			// no matching and scaling (the default for symmetric positive definite matrices), so that the diagonal of the
			//	factor gives the log-determinant
			const cudssMatchingAlg_t matching = CUDSS_MATCHING_ALG_NONE;
			CUDSS_CHECK(cudssConfigSet(config, CUDSS_CONFIG_MATCHING_ALG, &matching, sizeof(matching)));
			const int deterministic_mode = 1;
			CUDSS_CHECK(cudssConfigSet(config, CUDSS_CONFIG_DETERMINISTIC_MODE, &deterministic_mode, sizeof(deterministic_mode)));
			CUDSS_CHECK(cudssDataCreate(handle, &data));
			return true;
		}

		void Destroy() {
			if (A != nullptr) {
				cudssMatrixDestroy(A);
				A = nullptr;
			}
			if (rhs_matrix != nullptr) {
				cudssMatrixDestroy(rhs_matrix);
				rhs_matrix = nullptr;
			}
			if (solution_matrix != nullptr) {
				cudssMatrixDestroy(solution_matrix);
				solution_matrix = nullptr;
			}
			if (data != nullptr) {
				cudssDataDestroy(handle, data);
				data = nullptr;
			}
			if (config != nullptr) {
				cudssConfigDestroy(config);
				config = nullptr;
			}
			if (handle != nullptr) {
				cudssDestroy(handle);
				handle = nullptr;
			}
			for (DeviceBuffer* buffer : { &row_ptr, &col_idx, &values, &rhs, &solution }) {
				buffer->Free();
			}
			analyzed = false;
			factorized = false;
		}

		bool Execute(int phase) {
			CUDSS_CHECK(cudssExecute(handle, phase, config, data, A, solution_matrix, rhs_matrix));
			return true;
		}

		cudaStream_t stream;
		cudssHandle_t handle = nullptr;
		cudssConfig_t config = nullptr;
		cudssData_t data = nullptr;
		cudssMatrix_t A = nullptr;
		cudssMatrix_t rhs_matrix = nullptr;
		cudssMatrix_t solution_matrix = nullptr;
		DeviceBuffer row_ptr;
		DeviceBuffer col_idx;
		DeviceBuffer values;
		DeviceBuffer rhs;
		DeviceBuffer solution;
		int n = 0;
		int64_t nnz = 0;
		bool analyzed = false;
		// a factorization has succeeded since the analysis, so that the next one is a refactorization
		bool factorized = false;
	};

	SparseCholeskyDevice::SparseCholeskyDevice() = default;

	SparseCholeskyDevice::~SparseCholeskyDevice() {
		if (impl_) {
			std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
			impl_.reset();
		}
	}

	bool SparseCholeskyDevice::Available() {
		return GPUContext::Get().Available();
	}

	bool SparseCholeskyDevice::Analyze(int n,
		const int* row_ptr,
		const int* col_idx,
		int64_t nnz) {
		GPUContext& context = GPUContext::Get();
		std::lock_guard<std::mutex> lock(context.Mutex());
		impl_.reset();
		impl_ = std::unique_ptr<Impl>(new Impl(context.Stream()));
		Impl& d = *impl_;
		if (!d.Create()) {
			return false;
		}
		d.n = n;
		d.nnz = nnz;
		if (!d.row_ptr.Allocate(sizeof(int) * (n + 1)) || !d.col_idx.Allocate(sizeof(int) * nnz) ||
			!d.values.Allocate(sizeof(double) * nnz) || !d.rhs.Allocate(sizeof(double) * n) || !d.solution.Allocate(sizeof(double) * n)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.row_ptr.Get<int>(), row_ptr, sizeof(int) * (n + 1), cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.col_idx.Get<int>(), col_idx, sizeof(int) * nnz, cudaMemcpyHostToDevice, d.stream));
		// the values are not needed for the analysis
		CUDA_CHECK(cudaMemsetAsync(d.values.Get<double>(), 0, sizeof(double) * nnz, d.stream));
		CUDSS_CHECK(cudssMatrixCreateCsr(&d.A, n, n, nnz, d.row_ptr.Get<int>(), nullptr, d.col_idx.Get<int>(), d.values.Get<double>(),
			CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_SPD, CUDSS_MVIEW_LOWER, CUDSS_BASE_ZERO));
		CUDSS_CHECK(cudssMatrixCreateDn(&d.rhs_matrix, n, 1, n, d.rhs.Get<double>(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
		CUDSS_CHECK(cudssMatrixCreateDn(&d.solution_matrix, n, 1, n, d.solution.Get<double>(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
		if (!d.Execute(CUDSS_PHASE_ANALYSIS)) {
			return false;
		}
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		d.analyzed = true;
		return true;
	}

	bool SparseCholeskyDevice::Analyzed() const {
		return impl_ && impl_->analyzed;
	}

	bool SparseCholeskyDevice::Factorize(const double* values,
		bool& positive_definite) {
		std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
		Impl& d = *impl_;
		positive_definite = false;
		CUDA_CHECK(cudaMemcpyAsync(d.values.Get<double>(), values, sizeof(double) * d.nnz, cudaMemcpyHostToDevice, d.stream));
		// the error indicator keeps the value of a failed factorization until it is reset
		int info = 0;
		CUDSS_CHECK(cudssDataSet(d.handle, d.data, CUDSS_DATA_INFO, &info, sizeof(info)));
		if (!d.Execute(d.factorized ? CUDSS_PHASE_REFACTORIZATION : CUDSS_PHASE_FACTORIZATION)) {
			return false;
		}
		size_t bytes_written = 0;
		// waits for the factorization
		CUDSS_CHECK(cudssDataGet(d.handle, d.data, CUDSS_DATA_INFO, &info, sizeof(info), &bytes_written));
		// a non-zero value reports, e.g., a non-positive pivot
		positive_definite = (info == 0);
		d.factorized = positive_definite;
		return true;
	}

	bool SparseCholeskyDevice::Solve(const double* rhs,
		double* solution) {
		std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
		Impl& d = *impl_;
		CUDA_CHECK(cudaMemcpyAsync(d.rhs.Get<double>(), rhs, sizeof(double) * d.n, cudaMemcpyHostToDevice, d.stream));
		if (!d.Execute(CUDSS_PHASE_SOLVE)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(solution, d.solution.Get<double>(), sizeof(double) * d.n, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		return true;
	}

	bool SparseCholeskyDevice::LogDeterminantL(double& log_det_L) {
		std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
		Impl& d = *impl_;
		std::vector<double> diagonal(d.n);
		size_t bytes_written = 0;
		CUDSS_CHECK(cudssDataGet(d.handle, d.data, CUDSS_DATA_DIAG, diagonal.data(), sizeof(double) * d.n, &bytes_written));
		// in a fixed order, so that the result does not depend on the run
		log_det_L = 0.;
		for (int i = 0; i < d.n; ++i) {
			log_det_L += std::log(diagonal[i]);
		}
		return true;
	}

	void SparseCholeskyDevice::Release() {
		if (impl_) {
			std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
			impl_.reset();
		}
	}

}  // namespace GPBoost

#endif  // USE_CUDSS
