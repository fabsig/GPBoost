/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
// Steps of preconditioned conjugate gradient algorithms on the GPU, see cuda_cg.h.
//
// Blocks of t vectors are stored row-major (the t entries of a row are contiguous), so that a warp that processes one row
// of a sparse matrix reads the rows of the dense block with coalesced accesses. The triangular solves of the preconditioners
// use cuSPARSE (SpSV for one vector, SpSM for a block), all other operations own kernels. All reductions have a fixed
// order (partial sums per thread block, then a sum over the blocks in order), so that the results do not depend on the
// scheduling.
#ifdef USE_CUDA_GP
#include <GPBoost/cuda_cg.h>
#include <GPBoost/cuda_context.h>
#include <GPBoost/cuda_matrix_kernels.h>

#include <algorithm>
#include <cmath>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

namespace GPBoost {

	namespace {

		constexpr int kWarpSize = 32;
		constexpr int kThreadsPerBlock = 256;
		constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
		// Columns per lane in the kernels for blocks of vectors, i.e., at most 128 right-hand sides
		constexpr int kMaxColumnsPerLane = 4;
		constexpr int kMaxColumns = kMaxColumnsPerLane * kWarpSize;
		// Number of thread blocks of the reductions; fixed, so that the order of summation does not depend on n
		constexpr int kReductionBlocks = 1024;
		// Entries of a sparse row that a warp reads before it uses them, so that the loads of the rows of the dense block
		//	they refer to are in flight at the same time
		constexpr int kEntriesPerChunk = 8;
		// Layout of the coefficients of an iteration on the device and in the host copy: a, r^T z, h^T A h, sums of squares
		//	and largest absolute values of the residuals, b
		constexpr int kNumCoefficients = 6;

		unsigned int NumBlocks(int64_t num_threads) {
			return (unsigned int)((num_threads + kThreadsPerBlock - 1) / kThreadsPerBlock);
		}

		/*! \brief Sparse matrix in CSR format with 32-bit indices on the device */
		struct DeviceCsr {
			explicit DeviceCsr(cudaStream_t stream) : row_ptr(stream), col_idx(stream), values(stream) {
			}
			int n = 0;
			int nnz = 0;
			DeviceBuffer row_ptr;
			DeviceBuffer col_idx;
			DeviceBuffer values;
		};

		/*! \brief Copies the CSR arrays of an n x n matrix to the device */
		bool UploadCsr(int n,
			const int* row_ptr,
			const int* col_idx,
			const double* values,
			int nnz,
			cudaStream_t stream,
			DeviceCsr& A) {
			A.n = n;
			A.nnz = nnz;
			if (!A.row_ptr.Allocate(sizeof(int) * (n + 1)) || !A.col_idx.Allocate(sizeof(int) * nnz) ||
				!A.values.Allocate(sizeof(double) * nnz)) {
				return false;
			}
			CUDA_CHECK(cudaMemcpyAsync(A.row_ptr.Get<int>(), row_ptr, sizeof(int) * (n + 1), cudaMemcpyHostToDevice, stream));
			CUDA_CHECK(cudaMemcpyAsync(A.col_idx.Get<int>(), col_idx, sizeof(int) * nnz, cudaMemcpyHostToDevice, stream));
			CUDA_CHECK(cudaMemcpyAsync(A.values.Get<double>(), values, sizeof(double) * nnz, cudaMemcpyHostToDevice, stream));
			return true;
		}

		/*! \brief A_t = A^T; the CSC format of A is the CSR format of A^T */
		bool TransposeCsr(const DeviceCsr& A,
			cusparseHandle_t handle,
			cudaStream_t stream,
			DeviceCsr& A_t) {
			A_t.n = A.n;
			A_t.nnz = A.nnz;
			if (!A_t.row_ptr.Allocate(sizeof(int) * (A.n + 1)) || !A_t.col_idx.Allocate(sizeof(int) * A.nnz) ||
				!A_t.values.Allocate(sizeof(double) * A.nnz)) {
				return false;
			}
			size_t buffer_size = 0;
			CUSPARSE_CHECK(cusparseCsr2cscEx2_bufferSize(handle, A.n, A.n, A.nnz, A.values.Get<double>(), A.row_ptr.Get<int>(),
				A.col_idx.Get<int>(), A_t.values.Get<double>(), A_t.row_ptr.Get<int>(), A_t.col_idx.Get<int>(), CUDA_R_64F,
				CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &buffer_size));
			DeviceBuffer buffer(stream);
			if (!buffer.Allocate(buffer_size)) {
				return false;
			}
			CUSPARSE_CHECK(cusparseCsr2cscEx2(handle, A.n, A.n, A.nnz, A.values.Get<double>(), A.row_ptr.Get<int>(),
				A.col_idx.Get<int>(), A_t.values.Get<double>(), A_t.row_ptr.Get<int>(), A_t.col_idx.Get<int>(), CUDA_R_64F,
				CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, buffer.Get<void>()));
			return true;
		}

		/*! \brief Y = A X for n x t row-major X and Y; one warp per row, the lanes over the columns */
		__global__ void SpmmWarpPerRow(int n,
			int t,
			const int* row_ptr,
			const int* col_idx,
			const double* values,
			const double* X,
			double* Y) {
			const int64_t row = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
			const int lane = threadIdx.x % kWarpSize;
			if (row >= n) {
				return;
			}
			double sum[kMaxColumnsPerLane] = { 0. };
			const int end = row_ptr[row + 1];
			for (int k0 = row_ptr[row]; k0 < end; k0 += kEntriesPerChunk) {
				int64_t cols[kEntriesPerChunk];
				double vals[kEntriesPerChunk];
#pragma unroll
				for (int u = 0; u < kEntriesPerChunk; ++u) {
					const int k = k0 + u;
					cols[u] = (k < end) ? col_idx[k] : -1;
					vals[u] = (k < end) ? values[k] : 0.;
				}
#pragma unroll
				for (int q = 0; q < kMaxColumnsPerLane; ++q) {
					const int c = lane + q * kWarpSize;
					if (c < t) {
						double s = 0.;
#pragma unroll
						for (int u = 0; u < kEntriesPerChunk; ++u) {
							if (cols[u] >= 0) {
								s += vals[u] * X[cols[u] * t + c];
							}
						}
						sum[q] += s;
					}
				}
			}
#pragma unroll
			for (int q = 0; q < kMaxColumnsPerLane; ++q) {
				const int c = lane + q * kWarpSize;
				if (c < t) {
					Y[row * t + c] = sum[q];
				}
			}
		}

		/*! \brief y = A x for a single vector; one thread per row */
		__global__ void SpmvThreadPerRow(int n,
			const int* row_ptr,
			const int* col_idx,
			const double* values,
			const double* x,
			double* y) {
			const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (row >= n) {
				return;
			}
			double sum = 0.;
			for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
				sum += values[k] * x[col_idx[k]];
			}
			y[row] = sum;
		}

		/*! \brief Y += diag(d) X for n x t row-major X and Y */
		__global__ void AddScaledRows(int n,
			int t,
			const double* d,
			const double* X,
			double* Y) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < (int64_t)n * t) {
				Y[idx] += d[idx / t] * X[idx];
			}
		}

		/*! \brief Y = diag(d) X for n x t row-major X and Y */
		__global__ void ScaleRows(int n,
			int t,
			const double* d,
			const double* X,
			double* Y) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < (int64_t)n * t) {
				Y[idx] = d[idx / t] * X[idx];
			}
		}

		/*!
		* \brief values[p] = sum over the contributions k of entry p, in their order, of (Zt[first[k]] W[obs[k]]) Zt[second[k]] without
		*		fused multiply-adds, so that the sums are those of SumContributionsSigmaIPlusZtWZ() on the CPU
		*/
		__global__ void SumContributions(int num_entries,
			const int* start,
			const int* obs,
			const int* first,
			const int* second,
			const double* Zt_values,
			const double* W,
			double* values) {
			const int p = blockIdx.x * blockDim.x + threadIdx.x;
			if (p < num_entries) {
				double sum = 0.;
				for (int k = start[p]; k < start[p + 1]; ++k) {
					sum = __dadd_rn(sum, __dmul_rn(__dmul_rn(Zt_values[first[k]], W[obs[k]]), Zt_values[second[k]]));
				}
				values[p] = sum;
			}
		}

		/*! \brief values[pos[q]] += add[q]; the positions are distinct */
		__global__ void AddAtPositions(int num,
			const int* pos,
			const double* add,
			double* values) {
			const int q = blockIdx.x * blockDim.x + threadIdx.x;
			if (q < num) {
				values[pos[q]] = __dadd_rn(values[pos[q]], add[q]);
			}
		}

		/*!
		* \brief D^-1 and D^(-1/2) for the diagonal D of a matrix A in CSR format, given by the positions of the diagonal in its rows,
		*		with correctly rounded divisions and square roots as on the CPU
		*/
		__global__ void SSORDiagonal(int n,
			const int* diag_pos,
			const double* values,
			double* D_inv,
			double* D_inv_sqrt) {
			const int i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i < n) {
				D_inv[i] = 1. / values[diag_pos[i]];
				D_inv_sqrt[i] = sqrt(D_inv[i]);
			}
		}

		/*!
		* \brief SSOR factor L D^(-1/2) with L the lower triangle of a symmetric matrix A in CSR format: for row i, the entries of A
		*		up to the diagonal multiplied by D^(-1/2) of their columns, written to the row of L. One thread per row, as
		*		CalcSSORPreconditionerSigmaIPlusZtWZ() on the CPU
		*/
		__global__ void SSORFactor(int n,
			const int* row_ptr,
			const int* col_idx,
			const int* diag_pos,
			const double* values,
			const int* L_row_ptr,
			const double* D_inv_sqrt,
			double* L_values) {
			const int i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i < n) {
				for (int q = row_ptr[i]; q <= diag_pos[i]; ++q) {
					L_values[L_row_ptr[i] + q - row_ptr[i]] = __dmul_rn(values[q], D_inv_sqrt[col_idx[q]]);
				}
			}
		}

		/*! \brief X -= Y */
		__global__ void Subtract(int64_t size,
			const double* Y,
			double* X) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < size) {
				X[idx] -= Y[idx];
			}
		}

		/*!
		* \brief Partial sums over blocks of rows of the column-wise products sum_i X1[i, c] Y1[i, c] (and of X2 Y2 if X2 is not
		*		nullptr). Block b writes partial[(b * num_pairs + pair) * t + c]. Rows are assigned to the warps of a block in a
		*		fixed pattern, and the warps are combined in a fixed order
		*/
		__global__ void ColumnDotsPartial(int n,
			int t,
			const double* X1,
			const double* Y1,
			const double* X2,
			const double* Y2,
			double* partial) {
			__shared__ double warp_sums[2][kWarpsPerBlock][kMaxColumns];
			const int warp = threadIdx.x / kWarpSize;
			const int lane = threadIdx.x % kWarpSize;
			const int num_pairs = (X2 != nullptr) ? 2 : 1;
			const int64_t rows_per_block = ((int64_t)n + gridDim.x - 1) / gridDim.x;
			const int64_t row_begin = blockIdx.x * rows_per_block;
			const int64_t row_end = min((int64_t)n, row_begin + rows_per_block);
			double sum1[kMaxColumnsPerLane] = { 0. };
			double sum2[kMaxColumnsPerLane] = { 0. };
			for (int64_t row = row_begin + warp; row < row_end; row += kWarpsPerBlock) {
				const int64_t offset = row * t;
#pragma unroll
				for (int q = 0; q < kMaxColumnsPerLane; ++q) {
					const int c = lane + q * kWarpSize;
					if (c < t) {
						sum1[q] += X1[offset + c] * Y1[offset + c];
						if (X2 != nullptr) {
							sum2[q] += X2[offset + c] * Y2[offset + c];
						}
					}
				}
			}
#pragma unroll
			for (int q = 0; q < kMaxColumnsPerLane; ++q) {
				const int c = lane + q * kWarpSize;
				if (c < t) {
					warp_sums[0][warp][c] = sum1[q];
					warp_sums[1][warp][c] = sum2[q];
				}
			}
			__syncthreads();
			for (int c = threadIdx.x; c < t; c += blockDim.x) {
				for (int pair = 0; pair < num_pairs; ++pair) {
					double s = 0.;
					for (int w = 0; w < kWarpsPerBlock; ++w) {
						s += warp_sums[pair][w][c];
					}
					partial[((int64_t)blockIdx.x * num_pairs + pair) * t + c] = s;
				}
			}
		}

		/*! \brief result[pair * t + c] = sum of the partial sums of the blocks, in the order of the blocks */
		__global__ void ReducePartials(int num_blocks,
			int num_pairs,
			int t,
			const double* partial,
			double* result) {
			const int idx = blockIdx.x * blockDim.x + threadIdx.x;
			if (idx >= num_pairs * t) {
				return;
			}
			const int pair = idx / t;
			const int c = idx % t;
			double s = 0.;
			for (int b = 0; b < num_blocks; ++b) {
				s += partial[((int64_t)b * num_pairs + pair) * t + c];
			}
			result[idx] = s;
		}

		/*! \brief Partial sums of squares and largest absolute values of the columns of X over blocks of rows, as in ColumnDotsPartial */
		__global__ void ColumnNormsPartial(int n,
			int t,
			const double* X,
			double* partial_sum_squares,
			double* partial_max_abs) {
			__shared__ double warp_sums[kWarpsPerBlock][kMaxColumns];
			__shared__ double warp_max[kWarpsPerBlock][kMaxColumns];
			const int warp = threadIdx.x / kWarpSize;
			const int lane = threadIdx.x % kWarpSize;
			const int64_t rows_per_block = ((int64_t)n + gridDim.x - 1) / gridDim.x;
			const int64_t row_begin = blockIdx.x * rows_per_block;
			const int64_t row_end = min((int64_t)n, row_begin + rows_per_block);
			double sum[kMaxColumnsPerLane] = { 0. };
			double max_abs[kMaxColumnsPerLane] = { 0. };
			for (int64_t row = row_begin + warp; row < row_end; row += kWarpsPerBlock) {
				const int64_t offset = row * t;
#pragma unroll
				for (int q = 0; q < kMaxColumnsPerLane; ++q) {
					const int c = lane + q * kWarpSize;
					if (c < t) {
						const double x = X[offset + c];
						sum[q] += x * x;
						max_abs[q] = fmax(max_abs[q], fabs(x));
					}
				}
			}
#pragma unroll
			for (int q = 0; q < kMaxColumnsPerLane; ++q) {
				const int c = lane + q * kWarpSize;
				if (c < t) {
					warp_sums[warp][c] = sum[q];
					warp_max[warp][c] = max_abs[q];
				}
			}
			__syncthreads();
			for (int c = threadIdx.x; c < t; c += blockDim.x) {
				double s = 0.;
				double m = 0.;
				for (int w = 0; w < kWarpsPerBlock; ++w) {
					s += warp_sums[w][c];
					m = fmax(m, warp_max[w][c]);
				}
				partial_sum_squares[(int64_t)blockIdx.x * t + c] = s;
				partial_max_abs[(int64_t)blockIdx.x * t + c] = m;
			}
		}

		__global__ void ReduceNorms(int num_blocks,
			int t,
			const double* partial_sum_squares,
			const double* partial_max_abs,
			double* sum_squares,
			double* max_abs) {
			const int c = blockIdx.x * blockDim.x + threadIdx.x;
			if (c >= t) {
				return;
			}
			double s = 0.;
			double m = 0.;
			for (int b = 0; b < num_blocks; ++b) {
				s += partial_sum_squares[(int64_t)b * t + c];
				m = fmax(m, partial_max_abs[(int64_t)b * t + c]);
			}
			sum_squares[c] = s;
			max_abs[c] = m;
		}

		/*!
		* \brief a = r^T z / h^T A h for the active columns, 0 for the others. With 'check_curvature', a column with a non-positive
		*		or non-finite h^T A h is not updated either (the matrix is then not positive definite)
		*/
		__global__ void StepSize(int t,
			const double* r_z,
			const double* h_A_h,
			const unsigned char* active,
			bool check_curvature,
			double* a,
			unsigned char* update) {
			const int c = blockIdx.x * blockDim.x + threadIdx.x;
			if (c >= t) {
				return;
			}
			const bool positive_curvature = h_A_h[c] > 0. && isfinite(h_A_h[c]);
			if (active[c] && (positive_curvature || !check_curvature)) {
				a[c] = r_z[c] / h_A_h[c];
				update[c] = 1;
			}
			else {
				a[c] = 0.;
				update[c] = 0;
			}
		}

		/*! \brief U += H diag(a) and R -= V diag(a) for the columns that are updated */
		__global__ void UpdateSolutionAndResidual(int n,
			int t,
			const double* a,
			const unsigned char* update,
			const double* H,
			const double* V,
			double* U,
			double* R) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx >= (int64_t)n * t) {
				return;
			}
			const int c = idx % t;
			if (update[c]) {
				U[idx] += a[c] * H[idx];
				R[idx] -= a[c] * V[idx];
			}
		}

		/*! \brief b = r^T z / (r^T z of the last step) for the active columns, 0 for the others */
		__global__ void DirectionWeight(int t,
			const double* r_z_new,
			const double* r_z,
			const unsigned char* active,
			double* b) {
			const int c = blockIdx.x * blockDim.x + threadIdx.x;
			if (c < t) {
				b[c] = active[c] ? r_z_new[c] / r_z[c] : 0.;
			}
		}

		/*! \brief H = Z + H diag(b) for the active columns */
		__global__ void NextSearchDirection(int n,
			int t,
			const double* b,
			const unsigned char* active,
			const double* Z,
			double* H) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx >= (int64_t)n * t) {
				return;
			}
			const int c = idx % t;
			if (active[c]) {
				H[idx] = Z[idx] + b[c] * H[idx];
			}
		}

		/*! \brief X (n x t, row-major) from M (n x t, column-major) */
		__global__ void ColumnToRowMajor(int n,
			int t,
			const double* M,
			double* X) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < (int64_t)n * t) {
				X[idx] = M[(idx % t) * n + idx / t];
			}
		}

		/*! \brief M (n x t, column-major) from X (n x t, row-major) */
		__global__ void RowToColumnMajor(int n,
			int t,
			const double* X,
			double* M) {
			const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
			if (idx < (int64_t)n * t) {
				M[(idx % t) * n + idx / t] = X[idx];
			}
		}

		/*! \brief A triangular matrix in CSR format on the device, with the triangle and the diagonal that the solves use */
		struct TriangularMatrix {
			int n;
			int nnz;
			const int* row_ptr;
			const int* col_idx;
			const double* values;
			cusparseFillMode_t fill;
			cusparseDiagType_t diag;
		};

		/*!
		* \brief The two triangular solves of a preconditioner with cuSPARSE, Z = second^-1 first^-1 R via 'tmp', with SpSV for
		*		one vector and SpSM for a row-major block of vectors. The analysis is done once for the buffers of a solve
		*/
		class TriangularSolves {
		public:
			TriangularSolves(cusparseHandle_t handle, cudaStream_t stream) : handle_(handle), first_buffer_(stream), second_buffer_(stream) {
			}

			~TriangularSolves() {
				for (cusparseSpSVDescr_t descr : { first_sv_, second_sv_ }) {
					if (descr != nullptr) {
						cusparseSpSV_destroyDescr(descr);
					}
				}
				for (cusparseSpSMDescr_t descr : { first_sm_, second_sm_ }) {
					if (descr != nullptr) {
						cusparseSpSM_destroyDescr(descr);
					}
				}
				for (cusparseDnVecDescr_t vec : { r_vec_, tmp_vec_, z_vec_ }) {
					if (vec != nullptr) {
						cusparseDestroyDnVec(vec);
					}
				}
				for (cusparseDnMatDescr_t mat : { r_mat_, tmp_mat_, z_mat_ }) {
					if (mat != nullptr) {
						cusparseDestroyDnMat(mat);
					}
				}
				for (cusparseSpMatDescr_t mat : { first_, second_ }) {
					if (mat != nullptr) {
						cusparseDestroySpMat(mat);
					}
				}
			}

			TriangularSolves(const TriangularSolves&) = delete;
			TriangularSolves& operator=(const TriangularSolves&) = delete;

			/*! \brief Creates the descriptors and runs the analysis */
			bool Initialize(const TriangularMatrix& first,
				const TriangularMatrix& second,
				int t,
				const double* R,
				double* Z,
				double* tmp) {
				t_ = t;
				const int n = first.n;
				if (!CreateTriangular(first, first_) || !CreateTriangular(second, second_)) {
					return false;
				}
				const double one = 1.;
				size_t size = 0;
				if (t == 1) {
					CUSPARSE_CHECK(cusparseCreateDnVec(&r_vec_, n, const_cast<double*>(R), CUDA_R_64F));
					CUSPARSE_CHECK(cusparseCreateDnVec(&tmp_vec_, n, tmp, CUDA_R_64F));
					CUSPARSE_CHECK(cusparseCreateDnVec(&z_vec_, n, Z, CUDA_R_64F));
					CUSPARSE_CHECK(cusparseSpSV_createDescr(&first_sv_));
					CUSPARSE_CHECK(cusparseSpSV_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, first_, r_vec_, tmp_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, first_sv_, &size));
					if (!first_buffer_.Allocate(size)) {
						return false;
					}
					CUSPARSE_CHECK(cusparseSpSV_analysis(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, first_, r_vec_, tmp_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, first_sv_, first_buffer_.Get<void>()));
					CUSPARSE_CHECK(cusparseSpSV_createDescr(&second_sv_));
					CUSPARSE_CHECK(cusparseSpSV_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, second_, tmp_vec_, z_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, second_sv_, &size));
					if (!second_buffer_.Allocate(size)) {
						return false;
					}
					CUSPARSE_CHECK(cusparseSpSV_analysis(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, second_, tmp_vec_, z_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, second_sv_, second_buffer_.Get<void>()));
				}
				else {
					CUSPARSE_CHECK(cusparseCreateDnMat(&r_mat_, n, t, t, const_cast<double*>(R), CUDA_R_64F, CUSPARSE_ORDER_ROW));
					CUSPARSE_CHECK(cusparseCreateDnMat(&tmp_mat_, n, t, t, tmp, CUDA_R_64F, CUSPARSE_ORDER_ROW));
					CUSPARSE_CHECK(cusparseCreateDnMat(&z_mat_, n, t, t, Z, CUDA_R_64F, CUSPARSE_ORDER_ROW));
					CUSPARSE_CHECK(cusparseSpSM_createDescr(&first_sm_));
					CUSPARSE_CHECK(cusparseSpSM_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, first_, r_mat_, tmp_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, first_sm_, &size));
					if (!first_buffer_.Allocate(size)) {
						return false;
					}
					CUSPARSE_CHECK(cusparseSpSM_analysis(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, first_, r_mat_, tmp_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, first_sm_, first_buffer_.Get<void>()));
					CUSPARSE_CHECK(cusparseSpSM_createDescr(&second_sm_));
					CUSPARSE_CHECK(cusparseSpSM_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, second_, tmp_mat_, z_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, second_sm_, &size));
					if (!second_buffer_.Allocate(size)) {
						return false;
					}
					CUSPARSE_CHECK(cusparseSpSM_analysis(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, second_, tmp_mat_, z_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, second_sm_, second_buffer_.Get<void>()));
				}
				return true;
			}

			/*! \brief Z = second^-1 first^-1 R */
			bool Apply() {
				return ApplyFirst() && ApplySecond();
			}

			/*! \brief tmp = first^-1 R */
			bool ApplyFirst() {
				const double one = 1.;
				if (t_ == 1) {
					CUSPARSE_CHECK(cusparseSpSV_solve(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, first_, r_vec_, tmp_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, first_sv_));
				}
				else {
					CUSPARSE_CHECK(cusparseSpSM_solve(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, first_, r_mat_, tmp_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, first_sm_));
				}
				return true;
			}

			/*! \brief Z = second^-1 tmp */
			bool ApplySecond() {
				const double one = 1.;
				if (t_ == 1) {
					CUSPARSE_CHECK(cusparseSpSV_solve(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, second_, tmp_vec_, z_vec_,
						CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, second_sv_));
				}
				else {
					CUSPARSE_CHECK(cusparseSpSM_solve(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
						&one, second_, tmp_mat_, z_mat_, CUDA_R_64F, CUSPARSE_SPSM_ALG_DEFAULT, second_sm_));
				}
				return true;
			}

		private:
			static bool CreateTriangular(const TriangularMatrix& A,
				cusparseSpMatDescr_t& mat) {
				CUSPARSE_CHECK(cusparseCreateCsr(&mat, A.n, A.n, A.nnz, const_cast<int*>(A.row_ptr), const_cast<int*>(A.col_idx),
					const_cast<double*>(A.values), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
				cusparseFillMode_t fill = A.fill;
				cusparseDiagType_t diag = A.diag;
				CUSPARSE_CHECK(cusparseSpMatSetAttribute(mat, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
				CUSPARSE_CHECK(cusparseSpMatSetAttribute(mat, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
				return true;
			}

			cusparseHandle_t handle_;
			int t_ = 0;
			cusparseSpMatDescr_t first_ = nullptr;
			cusparseSpMatDescr_t second_ = nullptr;
			cusparseDnVecDescr_t r_vec_ = nullptr;
			cusparseDnVecDescr_t tmp_vec_ = nullptr;
			cusparseDnVecDescr_t z_vec_ = nullptr;
			cusparseDnMatDescr_t r_mat_ = nullptr;
			cusparseDnMatDescr_t tmp_mat_ = nullptr;
			cusparseDnMatDescr_t z_mat_ = nullptr;
			cusparseSpSVDescr_t first_sv_ = nullptr;
			cusparseSpSVDescr_t second_sv_ = nullptr;
			cusparseSpSMDescr_t first_sm_ = nullptr;
			cusparseSpSMDescr_t second_sm_ = nullptr;
			DeviceBuffer first_buffer_;
			DeviceBuffer second_buffer_;
		};

		/*! \brief Kinds of the matrix A of CGDevice */
		enum class OperatorKind { kNone, kVecchia, kSparse, kVIF, kVIFPrecision };

		/*! \brief Kinds of the preconditioner P of CGDevice */
		enum class PreconditionerKind { kNone, kVecchia, kLowerFactor, kFITC, kVIFDU, kDiagonal };

		TriangularMatrix Triangular(const DeviceCsr& A,
			const double* values,
			cusparseFillMode_t fill,
			cusparseDiagType_t diag) {
			return TriangularMatrix{ A.n, A.nnz, A.row_ptr.Get<int>(), A.col_idx.Get<int>(), values, fill, diag };
		}

	}  // namespace

	struct CGDevice::Impl {
		explicit Impl(GPUContext& context) : stream(context.Stream()), cusparse(context.Cusparse()), cublas(context.Cublas()), B(stream),
			B_t(stream), B_t_D_inv(stream), A(stream), diag_W(stream), D_inv_B_values(stream), low_rank_factor(stream),
			vif_cross_cov(stream), vif_chol_woodbury(stream), D_inv_plus_W_B_values(stream), L(stream), L_t(stream),
			inverse_diagonal(stream), fitc_cross_cov(stream), fitc_chol_woodbury(stream), vifdu_chol_woodbury(stream), diag_pos(stream), D_inv(stream), D_inv_sqrt(stream), contrib_start(stream), contrib_obs(stream),
			contrib_first(stream), contrib_second(stream), Zt_values(stream), W_obs(stream), SigmaI_pos(stream), SigmaI_values(stream),
			U(stream), R(stream), Z(stream), H(stream), V(stream), tmp(stream), tmp2(stream), small(stream), partial(stream), partial_max(stream),
			coefficients(stream), r_z_new(stream), active(stream), update(stream) {
		}

		~Impl() {
			if (host_coefficients != nullptr) {
				cudaFreeHost(host_coefficients);
			}
		}

		cudaStream_t stream;
		cusparseHandle_t cusparse;
		cublasHandle_t cublas;
		int n = 0;
		// the matrix A: B^T D^-1 B + diag(W), A, L^T L + B^-1 D B^-T + diag(W^-1) with D^-1 B, which has the row pointers and
		//	column indices of B, and the k x n matrix L in 'low_rank_factor' (column-major), or the VIF-Laplace matrix
		//	B^T D^-1 B + diag(W) - B^T D^-1 B C M^-1 C^T B^T D^-1 B with the n x k matrix C in 'vif_cross_cov' and the Cholesky
		//	factor of the k x k matrix M (column-major), which also keeps D^-1 B for the 'vifdu' preconditioner
		OperatorKind operator_kind = OperatorKind::kNone;
		int64_t operator_version = -1;
		DeviceCsr B;
		DeviceCsr B_t;
		DeviceCsr B_t_D_inv;
		DeviceCsr A;
		DeviceBuffer diag_W;
		DeviceBuffer D_inv_B_values;
		DeviceBuffer low_rank_factor;
		int low_rank = 0;
		DeviceBuffer vif_cross_cov;
		DeviceBuffer vif_chol_woodbury;
		int vif_rank = 0;
		// the preconditioner: (D^-1 + W) B, which has the row pointers and column indices of B, L and L^T, the inverse diagonal,
		//	for FITC also the n x k matrix A and the Cholesky factor of its k x k Woodbury matrix (column-major), and for 'vifdu'
		//	the Cholesky factor of its k x k Woodbury matrix with the cross-covariance of the operator. A has a version of its own
		//	since it changes only with the covariance parameters, the Woodbury matrix also with W
		PreconditionerKind preconditioner_kind = PreconditionerKind::kNone;
		int64_t preconditioner_version = -1;
		DeviceBuffer D_inv_plus_W_B_values;
		DeviceCsr L;
		DeviceCsr L_t;
		DeviceBuffer inverse_diagonal;
		DeviceBuffer fitc_cross_cov;
		int64_t fitc_cross_cov_version = -1;
		DeviceBuffer fitc_chol_woodbury;
		int fitc_rank = 0;
		DeviceBuffer vifdu_chol_woodbury;
		// the assembly of A = Sigma^-1 + Z^T W Z and of its SSOR factor L = lower(A) D^(-1/2) in the CSR arrays of A and L, see
		//	SetSparseOperatorAssembly()
		int64_t assembly_pattern_version = -1;
		int num_obs = 0;
		int SigmaI_nnz = 0;
		DeviceBuffer diag_pos;
		DeviceBuffer D_inv;
		DeviceBuffer D_inv_sqrt;
		DeviceBuffer contrib_start;
		DeviceBuffer contrib_obs;
		DeviceBuffer contrib_first;
		DeviceBuffer contrib_second;
		DeviceBuffer Zt_values;
		DeviceBuffer W_obs;
		DeviceBuffer SigmaI_pos;
		DeviceBuffer SigmaI_values;
		// work space of a solve with t right-hand sides; n x t blocks are row-major, 'tmp2' is only allocated for the VIF-Laplace
		//	matrix with the low-rank term subtracted, and 'small' holds the products of a k x n matrix and a block (t x k,
		//	column-major)
		int t = 0;
		DeviceBuffer U;
		DeviceBuffer R;
		DeviceBuffer Z;
		DeviceBuffer H;
		DeviceBuffer V;
		DeviceBuffer tmp;
		DeviceBuffer tmp2;
		DeviceBuffer small;
		DeviceBuffer partial;
		DeviceBuffer partial_max;
		DeviceBuffer coefficients;
		DeviceBuffer r_z_new;
		DeviceBuffer active;
		DeviceBuffer update;
		// pinned host copy of 'coefficients' for the largest block
		double* host_coefficients = nullptr;
		std::unique_ptr<TriangularSolves> triangular_solves;
		// the solves with B^T and D^-1 B of the VIF-Laplace matrix, from H to V
		std::unique_ptr<TriangularSolves> operator_solves;

		double* Coefficient(int which) {
			return coefficients.Get<double>() + (int64_t)which * t;
		}

		/*! \brief Y = A X for a sparse matrix; one thread per row for a single vector, one warp per row for a block */
		void Multiply(const DeviceCsr& M,
			const double* X,
			double* Y) {
			Multiply(M, M.values.Get<double>(), X, Y);
		}

		/*! \brief Y = A X for the sparse matrix with the sparsity pattern of M and the values 'values' */
		void Multiply(const DeviceCsr& M,
			const double* values,
			const double* X,
			double* Y) {
			if (t == 1) {
				SpmvThreadPerRow<<<NumBlocks(n), kThreadsPerBlock, 0, stream>>>(n, M.row_ptr.Get<int>(), M.col_idx.Get<int>(),
					values, X, Y);
			}
			else {
				SpmmWarpPerRow<<<NumBlocks((int64_t)n * kWarpSize), kThreadsPerBlock, 0, stream>>>(n, t, M.row_ptr.Get<int>(),
					M.col_idx.Get<int>(), values, X, Y);
			}
		}

		/*!
		* \brief Y = C M^-1 C^T X for the n x k matrix C in 'vif_cross_cov' and the Cholesky factor 'chol_M' of a k x k matrix M,
		*		with the column-major transposes of the row-major blocks as in the FITC preconditioner: (C^T X)^T = X^T C, two
		*		triangular solves from the right with the Cholesky factor, and (C M^-1 C^T X)^T = (M^-1 C^T X)^T C^T. Uses 'small'
		*/
		bool LowRankProduct(const double* chol_M,
			const double* X,
			double* Y) {
			const double one = 1.;
			const double zero = 0.;
			double* small_t = small.Get<double>();
			const double* cross_cov = vif_cross_cov.Get<double>();
			CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, t, vif_rank, n, &one, X, t, cross_cov, n, &zero, small_t, t));
			CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, t,
				vif_rank, &one, chol_M, vif_rank, small_t, t));
			CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, t,
				vif_rank, &one, chol_M, vif_rank, small_t, t));
			CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, t, n, vif_rank, &one, small_t, t, cross_cov, n, &zero, Y, t));
			return true;
		}

		/*!
		* \brief Y = A X; for the Vecchia-Laplace matrix B^T D^-1 (B X) + W X, which uses 'tmp', for the VIF-Laplace matrix
		*		B^-1 D B^-T X + L^T (L X) + W^-1 X, which uses 'tmp' and 'small' and requires X = H and Y = V, since its triangular
		*		solves are planned for these buffers, and for the VIF-Laplace matrix B^T D^-1 B + W with the low-rank term
		*		subtracted, which uses 'tmp', 'tmp2', and 'small'
		*/
		bool ApplyA(const double* X,
			double* Y) {
			if (operator_kind == OperatorKind::kVecchia) {
				double* BX = tmp.Get<double>();
				Multiply(B, X, BX);
				Multiply(B_t_D_inv, BX, Y);
				AddScaledRows<<<NumBlocks((int64_t)n * t), kThreadsPerBlock, 0, stream>>>(n, t, diag_W.Get<double>(), X, Y);
			}
			else if (operator_kind == OperatorKind::kVIF) {
				CHECK(X == H.Get<double>() && Y == V.Get<double>());
				if (!operator_solves->Apply()) {
					return false;
				}
				// The row-major n x t blocks are the column-major t x n matrices X^T and Y^T, so cuBLAS calculates
				//	(L X)^T = X^T L^T and Y^T += (L X)^T L
				const double one = 1.;
				const double zero = 0.;
				double* L_X_t = small.Get<double>();
				CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, t, low_rank, n, &one, X, t,
					low_rank_factor.Get<double>(), low_rank, &zero, L_X_t, t));
				CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, t, n, low_rank, &one, L_X_t, t,
					low_rank_factor.Get<double>(), low_rank, &one, Y, t));
				AddScaledRows<<<NumBlocks((int64_t)n * t), kThreadsPerBlock, 0, stream>>>(n, t, diag_W.Get<double>(), X, Y);
			}
			else if (operator_kind == OperatorKind::kVIFPrecision) {
				// Y = S + W X - B^T D^-1 B C M^-1 C^T S with S = B^T D^-1 B X, in this order as on the CPU
				double* work = tmp.Get<double>();
				double* work2 = tmp2.Get<double>();
				Multiply(B, X, work);
				Multiply(B_t_D_inv, work, Y);
				if (!LowRankProduct(vif_chol_woodbury.Get<double>(), Y, work)) {
					return false;
				}
				Multiply(B, work, work2);
				Multiply(B_t_D_inv, work2, work);
				const int64_t block_size = (int64_t)n * t;
				AddScaledRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, diag_W.Get<double>(), X, Y);
				Subtract<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(block_size, work, Y);
			}
			else {
				Multiply(A, X, Y);
			}
			return true;
		}

		/*! \brief Prepares the triangular solves of the VIF-Laplace matrix, from H to V, for the buffers of a solve */
		bool PlanOperator() {
			operator_solves.reset();
			if (operator_kind != OperatorKind::kVIF) {
				return true;
			}
			operator_solves.reset(new TriangularSolves(cusparse, stream));
			// B^-1 D B^-T H = (D^-1 B)^-1 B^-T H
			return operator_solves->Initialize(
				Triangular(B_t, B_t.values.Get<double>(), CUSPARSE_FILL_MODE_UPPER, CUSPARSE_DIAG_TYPE_UNIT),
				Triangular(B, D_inv_B_values.Get<double>(), CUSPARSE_FILL_MODE_LOWER, CUSPARSE_DIAG_TYPE_NON_UNIT),
				t, H.Get<double>(), V.Get<double>(), tmp.Get<double>());
		}

		/*! \brief Prepares the triangular solves of the preconditioner, if it has them, for the buffers of a solve */
		bool PlanPreconditioner() {
			triangular_solves.reset();
			if (preconditioner_kind != PreconditionerKind::kVecchia && preconditioner_kind != PreconditionerKind::kLowerFactor &&
				preconditioner_kind != PreconditionerKind::kVIFDU) {
				return true;
			}
			triangular_solves.reset(new TriangularSolves(cusparse, stream));
			if (preconditioner_kind == PreconditionerKind::kVIFDU) {
				// the solves with B^T, from R to tmp, and with B, from tmp to Z, see ApplyPreconditioner()
				return triangular_solves->Initialize(
					Triangular(B_t, B_t.values.Get<double>(), CUSPARSE_FILL_MODE_UPPER, CUSPARSE_DIAG_TYPE_UNIT),
					Triangular(B, B.values.Get<double>(), CUSPARSE_FILL_MODE_LOWER, CUSPARSE_DIAG_TYPE_UNIT),
					t, R.Get<double>(), Z.Get<double>(), tmp.Get<double>());
			}
			if (preconditioner_kind == PreconditionerKind::kVecchia) {
				// P^-1 R = ((D^-1 + W) B)^-1 B^-T R
				return triangular_solves->Initialize(
					Triangular(B_t, B_t.values.Get<double>(), CUSPARSE_FILL_MODE_UPPER, CUSPARSE_DIAG_TYPE_UNIT),
					Triangular(B, D_inv_plus_W_B_values.Get<double>(), CUSPARSE_FILL_MODE_LOWER, CUSPARSE_DIAG_TYPE_NON_UNIT),
					t, R.Get<double>(), Z.Get<double>(), tmp.Get<double>());
			}
			// P^-1 R = L^-T L^-1 R
			return triangular_solves->Initialize(
				Triangular(L, L.values.Get<double>(), CUSPARSE_FILL_MODE_LOWER, CUSPARSE_DIAG_TYPE_NON_UNIT),
				Triangular(L_t, L_t.values.Get<double>(), CUSPARSE_FILL_MODE_UPPER, CUSPARSE_DIAG_TYPE_NON_UNIT),
				t, R.Get<double>(), Z.Get<double>(), tmp.Get<double>());
		}

		/*! \brief Z = P^-1 R */
		bool ApplyPreconditioner() {
			const int64_t block_size = (int64_t)n * t;
			if (preconditioner_kind == PreconditionerKind::kDiagonal) {
				ScaleRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, inverse_diagonal.Get<double>(),
					R.Get<double>(), Z.Get<double>());
				return true;
			}
			if (preconditioner_kind == PreconditionerKind::kNone) {
				CUDA_CHECK(cudaMemcpyAsync(Z.Get<double>(), R.Get<double>(), sizeof(double) * block_size, cudaMemcpyDeviceToDevice, stream));
				return true;
			}
			if (preconditioner_kind == PreconditionerKind::kFITC) {
				// Z = F R - F A M_W^-1 A^T F R with F = diag(d)^-1, with the column-major transposes of the row-major blocks as in
				//	ApplyA(): (A^T F R)^T = (F R)^T A, two triangular solves from the right with the Cholesky factor of M_W, and
				//	-(A M_W^-1 A^T F R)^T = -(M_W^-1 A^T F R)^T A^T
				const double one = 1.;
				const double minus_one = -1.;
				const double zero = 0.;
				double* F_R = tmp.Get<double>();
				double* small_t = small.Get<double>();
				const double* cross_cov = fitc_cross_cov.Get<double>();
				const double* chol_woodbury = fitc_chol_woodbury.Get<double>();
				ScaleRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, inverse_diagonal.Get<double>(),
					R.Get<double>(), F_R);
				CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, t, fitc_rank, n, &one, F_R, t, cross_cov, n, &zero, small_t, t));
				CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, t,
					fitc_rank, &one, chol_woodbury, fitc_rank, small_t, t));
				CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, t,
					fitc_rank, &one, chol_woodbury, fitc_rank, small_t, t));
				CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, t, n, fitc_rank, &minus_one, small_t, t, cross_cov, n, &zero,
					Z.Get<double>(), t));
				AddScaledRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, inverse_diagonal.Get<double>(),
					Z.Get<double>(), F_R);
				CUDA_CHECK(cudaMemcpyAsync(Z.Get<double>(), F_R, sizeof(double) * block_size, cudaMemcpyDeviceToDevice, stream));
				return true;
			}
			if (preconditioner_kind == PreconditionerKind::kVIFDU) {
				// Z = B^-1 (Q + diag(d) D^-1 B C M_P^-1 C^T B^T D^-1 Q) with Q = diag(d) B^-T R and d = (W + D^-1)^-1 in
				//	'inverse_diagonal', as on the CPU. V and Z are work space, since they are not used while the preconditioner is
				//	applied
				double* Q = tmp.Get<double>();
				double* work = V.Get<double>();
				double* work2 = Z.Get<double>();
				if (!triangular_solves->ApplyFirst()) {
					return false;
				}
				ScaleRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, inverse_diagonal.Get<double>(), Q, Q);
				Multiply(B_t_D_inv, Q, work);
				if (!LowRankProduct(vifdu_chol_woodbury.Get<double>(), work, work2)) {
					return false;
				}
				Multiply(B, D_inv_B_values.Get<double>(), work2, work);
				AddScaledRows<<<NumBlocks(block_size), kThreadsPerBlock, 0, stream>>>(n, t, inverse_diagonal.Get<double>(), work, Q);
				return triangular_solves->ApplySecond();
			}
			return triangular_solves->Apply();
		}

		/*! \brief result[pair * t + c]: column-wise dot products X1^T Y1 and, if X2 is not nullptr, X2^T Y2 */
		void ColumnDots(const double* X1,
			const double* Y1,
			const double* X2,
			const double* Y2,
			double* result) {
			const int num_pairs = (X2 != nullptr) ? 2 : 1;
			ColumnDotsPartial<<<kReductionBlocks, kThreadsPerBlock, 0, stream>>>(n, t, X1, Y1, X2, Y2, partial.Get<double>());
			ReducePartials<<<NumBlocks(num_pairs * t), kThreadsPerBlock, 0, stream>>>(kReductionBlocks, num_pairs, t,
				partial.Get<double>(), result);
		}

		/*! \brief Sums of squares and largest absolute values of the columns of R */
		void ResidualNorms(double* sum_squares,
			double* max_abs) {
			ColumnNormsPartial<<<kReductionBlocks, kThreadsPerBlock, 0, stream>>>(n, t, R.Get<double>(), partial.Get<double>(),
				partial_max.Get<double>());
			ReduceNorms<<<1, kMaxColumns, 0, stream>>>(kReductionBlocks, t, partial.Get<double>(), partial_max.Get<double>(),
				sum_squares, max_abs);
		}

		/*! \brief Makes the copies of the operators invalid when the matrix A changes its kind or its size */
		void ChangeOperator(OperatorKind kind,
			int size) {
			if (operator_kind != kind || n != size) {
				operator_kind = kind;
				operator_version = -1;
				preconditioner_version = -1;
				n = size;
			}
		}

		/*! \brief Uploads the n_A x k matrix A of the FITC preconditioner unless 'A_version' is the version of its copy */
		bool UploadFITCCrossCov(int n_A,
			const double* A,
			int k,
			int64_t A_version) {
			if (A_version >= 0 && A_version == fitc_cross_cov_version) {
				return true;
			}
			fitc_cross_cov_version = -1;
			const size_t bytes = sizeof(double) * n_A * k;
			if (!fitc_cross_cov.Allocate(bytes)) {
				return false;
			}
			CUDA_CHECK(cudaMemcpyAsync(fitc_cross_cov.Get<double>(), A, bytes, cudaMemcpyHostToDevice, stream));
			fitc_cross_cov_version = A_version;
			return true;
		}
	};

	CGDevice::CGDevice() = default;

	CGDevice::~CGDevice() {
		if (impl_) {
			std::lock_guard<std::mutex> lock(GPUContext::Get().Mutex());
			impl_.reset();
		}
	}

	bool CGDevice::Available() {
		return GPUContext::Get().Available();
	}

	std::unique_lock<std::mutex> CGDevice::Lock() {
		return std::unique_lock<std::mutex>(GPUContext::Get().Mutex());
	}

	int CGDevice::MaxColumns() {
		return kMaxColumns;
	}

	int CGDevice::NumColumnsThatFit(int64_t n) {
		GPUContext& context = GPUContext::Get();
		if (!context.Available()) {
			return 0;
		}
		size_t free_bytes = 0;
		size_t total_bytes = 0;
		uint64_t reserved_bytes = 0;
		uint64_t used_bytes = 0;
		if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
			cudaMemPoolGetAttribute(context.Pool(), cudaMemPoolAttrReservedMemCurrent, &reserved_bytes) != cudaSuccess ||
			cudaMemPoolGetAttribute(context.Pool(), cudaMemPoolAttrUsedMemCurrent, &used_bytes) != cudaSuccess) {
			cudaGetLastError();
			return 0;
		}
		// the memory that the pool keeps without using it can also be allocated
		const double available_bytes = (double)free_bytes + (double)(reserved_bytes - used_bytes);
		// the blocks U, R, Z, H, V, tmp, and tmp2 of Begin(); a fifth of the memory is left for the buffers of cuSPARSE and the
		//	other allocations of a solve
		const double bytes_per_column = 7. * sizeof(double) * (double)n;
		const double num_columns = std::floor(0.8 * available_bytes / bytes_per_column);
		return (int)std::min(num_columns, (double)kMaxColumns);
	}

	bool CGDevice::SetVecchiaOperator(int n,
		const int* B_row_ptr,
		const int* B_col_idx,
		const double* B_values,
		int B_nnz,
		const int* B_t_D_inv_row_ptr,
		const int* B_t_D_inv_col_idx,
		const double* B_t_D_inv_values,
		int B_t_D_inv_nnz,
		int64_t version) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& d = *impl_;
		d.ChangeOperator(OperatorKind::kVecchia, n);
		if (version == d.operator_version) {
			return true;
		}
		// the copies are invalid until all of them are uploaded, and the preconditioner depends on B
		d.operator_version = -1;
		d.preconditioner_version = -1;
		if (!UploadCsr(n, B_row_ptr, B_col_idx, B_values, B_nnz, d.stream, d.B) ||
			!UploadCsr(n, B_t_D_inv_row_ptr, B_t_D_inv_col_idx, B_t_D_inv_values, B_t_D_inv_nnz, d.stream, d.B_t_D_inv) ||
			!TransposeCsr(d.B, d.cusparse, d.stream, d.B_t) || !d.diag_W.Allocate(sizeof(double) * n)) {
			return false;
		}
		d.operator_version = version;
		return true;
	}

	bool CGDevice::SetVIFOperator(int n,
		const int* B_row_ptr,
		const int* B_col_idx,
		const double* B_values,
		int B_nnz,
		const double* D_inv_B_values,
		const double* L,
		int k,
		int64_t version) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& d = *impl_;
		d.ChangeOperator(OperatorKind::kVIF, n);
		if (version == d.operator_version) {
			return true;
		}
		d.operator_version = -1;
		d.low_rank = k;
		if (!UploadCsr(n, B_row_ptr, B_col_idx, B_values, B_nnz, d.stream, d.B) || !TransposeCsr(d.B, d.cusparse, d.stream, d.B_t) ||
			!d.D_inv_B_values.Allocate(sizeof(double) * B_nnz) || !d.low_rank_factor.Allocate(sizeof(double) * k * n) ||
			!d.diag_W.Allocate(sizeof(double) * n)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.D_inv_B_values.Get<double>(), D_inv_B_values, sizeof(double) * B_nnz, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.low_rank_factor.Get<double>(), L, sizeof(double) * k * n, cudaMemcpyHostToDevice, d.stream));
		d.operator_version = version;
		return true;
	}

	bool CGDevice::SetVIFPrecisionOperator(int n,
		const int* B_row_ptr,
		const int* B_col_idx,
		const double* B_values,
		int B_nnz,
		const int* B_t_D_inv_row_ptr,
		const int* B_t_D_inv_col_idx,
		const double* B_t_D_inv_values,
		int B_t_D_inv_nnz,
		const double* D_inv_B_values,
		const double* C,
		int k,
		const double* chol_M,
		int64_t version) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& d = *impl_;
		d.ChangeOperator(OperatorKind::kVIFPrecision, n);
		if (version == d.operator_version) {
			return true;
		}
		// the copies are invalid until all of them are uploaded, and the preconditioner depends on them
		d.operator_version = -1;
		d.preconditioner_version = -1;
		d.vif_rank = k;
		const size_t size_C = (size_t)n * k;
		if (!UploadCsr(n, B_row_ptr, B_col_idx, B_values, B_nnz, d.stream, d.B) ||
			!UploadCsr(n, B_t_D_inv_row_ptr, B_t_D_inv_col_idx, B_t_D_inv_values, B_t_D_inv_nnz, d.stream, d.B_t_D_inv) ||
			!TransposeCsr(d.B, d.cusparse, d.stream, d.B_t) || !d.D_inv_B_values.Allocate(sizeof(double) * B_nnz) ||
			!d.vif_cross_cov.Allocate(sizeof(double) * size_C) || !d.vif_chol_woodbury.Allocate(sizeof(double) * k * k) ||
			!d.diag_W.Allocate(sizeof(double) * n)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.D_inv_B_values.Get<double>(), D_inv_B_values, sizeof(double) * B_nnz, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.vif_cross_cov.Get<double>(), C, sizeof(double) * size_C, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.vif_chol_woodbury.Get<double>(), chol_M, sizeof(double) * k * k, cudaMemcpyHostToDevice, d.stream));
		d.operator_version = version;
		return true;
	}

	bool CGDevice::SetVIFDUPreconditioner(const double* inverse_diagonal,
		const double* chol_M_P) {
		Impl& d = *impl_;
		d.preconditioner_kind = PreconditionerKind::kVIFDU;
		d.preconditioner_version = -1;
		const int k = d.vif_rank;
		if (!d.inverse_diagonal.Allocate(sizeof(double) * d.n) || !d.vifdu_chol_woodbury.Allocate(sizeof(double) * k * k)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.inverse_diagonal.Get<double>(), inverse_diagonal, sizeof(double) * d.n, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.vifdu_chol_woodbury.Get<double>(), chol_M_P, sizeof(double) * k * k, cudaMemcpyHostToDevice, d.stream));
		return true;
	}

	bool CGDevice::VIFDUGram(const double* D_inv,
		const double* s,
		double* G) {
		Impl& d = *impl_;
		CHECK(d.operator_kind == OperatorKind::kVIFPrecision);
		const int n = d.n;
		const int k = d.vif_rank;
		const int64_t size = (int64_t)n * k;
		DeviceBuffer D_inv_copy(d.stream), s_copy(d.stream), Y(d.stream), G_copy(d.stream);
		if (!D_inv_copy.Allocate(sizeof(double) * n) || !s_copy.Allocate(sizeof(double) * n) || !Y.Allocate(sizeof(double) * size) ||
			!G_copy.Allocate(sizeof(double) * k * k)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(D_inv_copy.Get<double>(), D_inv, sizeof(double) * n, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(s_copy.Get<double>(), s, sizeof(double) * n, cudaMemcpyHostToDevice, d.stream));
		// D^-1 (B C) as by VecchiaCrossCovProductsGPU() and on the CPU, then scaled by s
		if (!CsrTimesDenseOnDevice(n, k, n, d.B.row_ptr.Get<int>(), d.B.col_idx.Get<int>(), d.B.values.Get<double>(),
			d.vif_cross_cov.Get<double>(), Y.Get<double>(), d.stream) ||
			!ScaleRowsColumnMajorOnDevice(n, size, D_inv_copy.Get<double>(), Y.Get<double>(), Y.Get<double>(), d.stream) ||
			!ScaleRowsColumnMajorOnDevice(n, size, s_copy.Get<double>(), Y.Get<double>(), Y.Get<double>(), d.stream)) {
			return false;
		}
		const double one = 1.;
		const double zero = 0.;
		CUBLAS_CHECK(cublasDgemm(d.cublas, CUBLAS_OP_T, CUBLAS_OP_N, k, k, n, &one, Y.Get<double>(), n, Y.Get<double>(), n, &zero,
			G_copy.Get<double>(), k));
		CUDA_CHECK(cudaMemcpyAsync(G, G_copy.Get<double>(), sizeof(double) * k * k, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		return true;
	}

	bool CGDevice::SetDiagW(const double* diag_W) {
		Impl& d = *impl_;
		CUDA_CHECK(cudaMemcpyAsync(d.diag_W.Get<double>(), diag_W, sizeof(double) * d.n, cudaMemcpyHostToDevice, d.stream));
		return true;
	}

	bool CGDevice::SetSparseOperator(int n,
		const int* row_ptr,
		const int* col_idx,
		const double* values,
		int nnz,
		int64_t version) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& d = *impl_;
		d.ChangeOperator(OperatorKind::kSparse, n);
		if (version == d.operator_version) {
			return true;
		}
		d.operator_version = -1;
		if (!UploadCsr(n, row_ptr, col_idx, values, nnz, d.stream, d.A)) {
			return false;
		}
		d.operator_version = version;
		return true;
	}

	bool CGDevice::SetSparseOperatorAssembly(int n,
		const int* row_ptr,
		const int* col_idx,
		int nnz,
		const int* diag_pos,
		const int* L_row_ptr,
		const int* L_col_idx,
		int L_nnz,
		const int* contrib_start,
		const int* contrib_obs,
		const int* contrib_first,
		const int* contrib_second,
		int num_contrib,
		const double* Zt_values,
		int Zt_nnz,
		int num_obs,
		const int* SigmaI_pos,
		int SigmaI_nnz,
		int64_t pattern_version) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& d = *impl_;
		d.ChangeOperator(OperatorKind::kSparse, n);
		if (pattern_version == d.assembly_pattern_version) {
			return true;
		}
		// A and its preconditioner are invalid until they are assembled again
		d.assembly_pattern_version = -1;
		d.operator_version = -1;
		d.preconditioner_version = -1;
		d.A.n = n;
		d.A.nnz = nnz;
		d.L.n = n;
		d.L.nnz = L_nnz;
		d.num_obs = num_obs;
		d.SigmaI_nnz = SigmaI_nnz;
		const size_t contrib_bytes = sizeof(int) * (size_t)num_contrib;
		if (!d.A.row_ptr.Allocate(sizeof(int) * (n + 1)) || !d.A.col_idx.Allocate(sizeof(int) * nnz) ||
			!d.A.values.Allocate(sizeof(double) * nnz) || !d.L.row_ptr.Allocate(sizeof(int) * (n + 1)) ||
			!d.L.col_idx.Allocate(sizeof(int) * L_nnz) || !d.L.values.Allocate(sizeof(double) * L_nnz) ||
			!d.diag_pos.Allocate(sizeof(int) * n) || !d.D_inv.Allocate(sizeof(double) * n) || !d.D_inv_sqrt.Allocate(sizeof(double) * n) ||
			!d.contrib_start.Allocate(sizeof(int) * (nnz + 1)) || !d.contrib_obs.Allocate(contrib_bytes) ||
			!d.contrib_first.Allocate(contrib_bytes) || !d.contrib_second.Allocate(contrib_bytes) ||
			!d.Zt_values.Allocate(sizeof(double) * Zt_nnz) || !d.W_obs.Allocate(sizeof(double) * num_obs) ||
			!d.SigmaI_pos.Allocate(sizeof(int) * SigmaI_nnz) || !d.SigmaI_values.Allocate(sizeof(double) * SigmaI_nnz)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.A.row_ptr.Get<int>(), row_ptr, sizeof(int) * (n + 1), cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.A.col_idx.Get<int>(), col_idx, sizeof(int) * nnz, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.L.row_ptr.Get<int>(), L_row_ptr, sizeof(int) * (n + 1), cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.L.col_idx.Get<int>(), L_col_idx, sizeof(int) * L_nnz, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.diag_pos.Get<int>(), diag_pos, sizeof(int) * n, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.contrib_start.Get<int>(), contrib_start, sizeof(int) * (nnz + 1), cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.contrib_obs.Get<int>(), contrib_obs, contrib_bytes, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.contrib_first.Get<int>(), contrib_first, contrib_bytes, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.contrib_second.Get<int>(), contrib_second, contrib_bytes, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.Zt_values.Get<double>(), Zt_values, sizeof(double) * Zt_nnz, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.SigmaI_pos.Get<int>(), SigmaI_pos, sizeof(int) * SigmaI_nnz, cudaMemcpyHostToDevice, d.stream));
		d.assembly_pattern_version = pattern_version;
		return true;
	}

	bool CGDevice::AssembleSparseOperatorSSOR(const double* W,
		const double* SigmaI_values,
		int64_t version,
		double* A_values,
		double* L_D_inv_sqrt_values,
		double* D_inv) {
		Impl& d = *impl_;
		CHECK(d.assembly_pattern_version >= 0);
		const int n = d.A.n;
		CUDA_CHECK(cudaMemcpyAsync(d.W_obs.Get<double>(), W, sizeof(double) * d.num_obs, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.SigmaI_values.Get<double>(), SigmaI_values, sizeof(double) * d.SigmaI_nnz, cudaMemcpyHostToDevice, d.stream));
		SumContributions<<<NumBlocks(d.A.nnz), kThreadsPerBlock, 0, d.stream>>>(d.A.nnz, d.contrib_start.Get<int>(),
			d.contrib_obs.Get<int>(), d.contrib_first.Get<int>(), d.contrib_second.Get<int>(), d.Zt_values.Get<double>(),
			d.W_obs.Get<double>(), d.A.values.Get<double>());
		AddAtPositions<<<NumBlocks(d.SigmaI_nnz), kThreadsPerBlock, 0, d.stream>>>(d.SigmaI_nnz, d.SigmaI_pos.Get<int>(),
			d.SigmaI_values.Get<double>(), d.A.values.Get<double>());
		SSORDiagonal<<<NumBlocks(n), kThreadsPerBlock, 0, d.stream>>>(n, d.diag_pos.Get<int>(), d.A.values.Get<double>(),
			d.D_inv.Get<double>(), d.D_inv_sqrt.Get<double>());
		SSORFactor<<<NumBlocks(n), kThreadsPerBlock, 0, d.stream>>>(n, d.A.row_ptr.Get<int>(), d.A.col_idx.Get<int>(),
			d.diag_pos.Get<int>(), d.A.values.Get<double>(), d.L.row_ptr.Get<int>(), d.D_inv_sqrt.Get<double>(), d.L.values.Get<double>());
		CUDA_CHECK(cudaGetLastError());
		if (!TransposeCsr(d.L, d.cusparse, d.stream, d.L_t)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(A_values, d.A.values.Get<double>(), sizeof(double) * d.A.nnz, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(L_D_inv_sqrt_values, d.L.values.Get<double>(), sizeof(double) * d.L.nnz, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(D_inv, d.D_inv.Get<double>(), sizeof(double) * n, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		d.operator_version = version;
		d.preconditioner_kind = PreconditionerKind::kLowerFactor;
		d.preconditioner_version = version;
		return true;
	}

	bool CGDevice::SetVecchiaPreconditioner(const double* values,
		int nnz,
		int64_t version) {
		Impl& d = *impl_;
		if (d.preconditioner_kind == PreconditionerKind::kVecchia && version == d.preconditioner_version) {
			return true;
		}
		d.preconditioner_kind = PreconditionerKind::kVecchia;
		d.preconditioner_version = -1;
		if (!d.D_inv_plus_W_B_values.Allocate(sizeof(double) * nnz)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.D_inv_plus_W_B_values.Get<double>(), values, sizeof(double) * nnz, cudaMemcpyHostToDevice, d.stream));
		d.preconditioner_version = version;
		return true;
	}

	bool CGDevice::SetLowerFactorPreconditioner(const int* row_ptr,
		const int* col_idx,
		const double* values,
		int nnz,
		int64_t version) {
		Impl& d = *impl_;
		if (d.preconditioner_kind == PreconditionerKind::kLowerFactor && version == d.preconditioner_version) {
			return true;
		}
		d.preconditioner_kind = PreconditionerKind::kLowerFactor;
		d.preconditioner_version = -1;
		if (!UploadCsr(d.n, row_ptr, col_idx, values, nnz, d.stream, d.L) || !TransposeCsr(d.L, d.cusparse, d.stream, d.L_t)) {
			return false;
		}
		d.preconditioner_version = version;
		return true;
	}

	bool CGDevice::SetFITCPreconditioner(const double* inverse_diagonal,
		const double* A,
		int k,
		int64_t A_version,
		const double* chol_M_W,
		int64_t version) {
		Impl& d = *impl_;
		if (d.preconditioner_kind == PreconditionerKind::kFITC && version == d.preconditioner_version &&
			A_version == d.fitc_cross_cov_version) {
			return true;
		}
		d.preconditioner_kind = PreconditionerKind::kFITC;
		d.preconditioner_version = -1;
		d.fitc_rank = k;
		const size_t n = (size_t)d.n;
		if (!d.UploadFITCCrossCov(d.n, A, k, A_version) || !d.inverse_diagonal.Allocate(sizeof(double) * n) ||
			!d.fitc_chol_woodbury.Allocate(sizeof(double) * k * k)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.inverse_diagonal.Get<double>(), inverse_diagonal, sizeof(double) * n, cudaMemcpyHostToDevice, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(d.fitc_chol_woodbury.Get<double>(), chol_M_W, sizeof(double) * k * k, cudaMemcpyHostToDevice, d.stream));
		d.preconditioner_version = version;
		return true;
	}

	bool CGDevice::FITCProduct(int n,
		const double* A,
		int k,
		int64_t A_version,
		const double* d,
		const double* X,
		int m,
		double* C) {
		if (!impl_) {
			impl_.reset(new Impl(GPUContext::Get()));
		}
		Impl& dev = *impl_;
		if (!dev.UploadFITCCrossCov(n, A, k, A_version)) {
			return false;
		}
		const size_t size_A = (size_t)n * k;
		DeviceBuffer d_copy(dev.stream), D_A(dev.stream), X_copy(dev.stream), C_copy(dev.stream);
		if (!d_copy.Allocate(sizeof(double) * n) || !D_A.Allocate(sizeof(double) * size_A) ||
			!C_copy.Allocate(sizeof(double) * m * k)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d_copy.Get<double>(), d, sizeof(double) * n, cudaMemcpyHostToDevice, dev.stream));
		if (!ScaleRowsColumnMajorOnDevice(n, (int64_t)size_A, d_copy.Get<double>(), dev.fitc_cross_cov.Get<double>(), D_A.Get<double>(),
			dev.stream)) {
			return false;
		}
		const double* X_device = dev.fitc_cross_cov.Get<double>();
		if (X != nullptr) {
			if (!X_copy.Allocate(sizeof(double) * n * m)) {
				return false;
			}
			CUDA_CHECK(cudaMemcpyAsync(X_copy.Get<double>(), X, sizeof(double) * n * m, cudaMemcpyHostToDevice, dev.stream));
			X_device = X_copy.Get<double>();
		}
		const double one = 1.;
		const double zero = 0.;
		CUBLAS_CHECK(cublasDgemm(dev.cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, k, n, &one, X_device, n, D_A.Get<double>(), n, &zero,
			C_copy.Get<double>(), m));
		CUDA_CHECK(cudaMemcpyAsync(C, C_copy.Get<double>(), sizeof(double) * m * k, cudaMemcpyDeviceToHost, dev.stream));
		CUDA_CHECK(cudaStreamSynchronize(dev.stream));
		return true;
	}

	bool CGDevice::SetDiagonalPreconditioner(const double* inverse_diagonal) {
		Impl& d = *impl_;
		d.preconditioner_kind = PreconditionerKind::kDiagonal;
		d.preconditioner_version = -1;
		if (!d.inverse_diagonal.Allocate(sizeof(double) * d.n)) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.inverse_diagonal.Get<double>(), inverse_diagonal, sizeof(double) * d.n, cudaMemcpyHostToDevice, d.stream));
		return true;
	}

	void CGDevice::SetNoPreconditioner() {
		impl_->preconditioner_kind = PreconditionerKind::kNone;
		impl_->preconditioner_version = -1;
	}

	bool CGDevice::Begin(int t,
		const double* rhs,
		const double* U_init) {
		Impl& d = *impl_;
		d.t = t;
		const int64_t block_size = (int64_t)d.n * t;
		const size_t block_bytes = sizeof(double) * block_size;
		const size_t small_bytes = sizeof(double) * t * std::max({ d.low_rank, d.fitc_rank, d.vif_rank });
		if (d.operator_kind == OperatorKind::kVIFPrecision && !d.tmp2.Allocate(block_bytes)) {
			return false;
		}
		if (!d.U.Allocate(block_bytes) || !d.R.Allocate(block_bytes) || !d.Z.Allocate(block_bytes) || !d.H.Allocate(block_bytes) ||
			!d.V.Allocate(block_bytes) || !d.tmp.Allocate(block_bytes) || !d.small.Allocate(small_bytes) ||
			!d.partial.Allocate(sizeof(double) * kReductionBlocks * 2 * t) || !d.partial_max.Allocate(sizeof(double) * kReductionBlocks * t) ||
			!d.coefficients.Allocate(sizeof(double) * kNumCoefficients * t) || !d.r_z_new.Allocate(sizeof(double) * t) ||
			!d.active.Allocate(t) || !d.update.Allocate(t)) {
			return false;
		}
		if (d.host_coefficients == nullptr) {
			CUDA_CHECK(cudaMallocHost(&d.host_coefficients, sizeof(double) * kNumCoefficients * kMaxColumns));
		}
		CUDA_CHECK(cudaMemsetAsync(d.coefficients.Get<double>(), 0, sizeof(double) * kNumCoefficients * t, d.stream));
		CUDA_CHECK(cudaMemsetAsync(d.active.Get<unsigned char>(), 1, t, d.stream));
		if (t == 1) {
			CUDA_CHECK(cudaMemcpyAsync(d.R.Get<double>(), rhs, block_bytes, cudaMemcpyHostToDevice, d.stream));
		}
		else {
			CUDA_CHECK(cudaMemcpyAsync(d.tmp.Get<double>(), rhs, block_bytes, cudaMemcpyHostToDevice, d.stream));
			ColumnToRowMajor<<<NumBlocks(block_size), kThreadsPerBlock, 0, d.stream>>>(d.n, t, d.tmp.Get<double>(), d.R.Get<double>());
		}
		if (!d.PlanOperator()) {
			return false;
		}
		if (U_init != nullptr) {
			CHECK(t == 1);
			CUDA_CHECK(cudaMemcpyAsync(d.U.Get<double>(), U_init, block_bytes, cudaMemcpyHostToDevice, d.stream));
			// A U is calculated from H, since the solves of the VIF-Laplace matrix are planned for H; H is set afterwards
			CUDA_CHECK(cudaMemcpyAsync(d.H.Get<double>(), U_init, block_bytes, cudaMemcpyHostToDevice, d.stream));
			if (!d.ApplyA(d.H.Get<double>(), d.V.Get<double>())) {
				return false;
			}
			Subtract<<<NumBlocks(block_size), kThreadsPerBlock, 0, d.stream>>>(block_size, d.V.Get<double>(), d.R.Get<double>());
		}
		else {
			CUDA_CHECK(cudaMemsetAsync(d.U.Get<double>(), 0, block_bytes, d.stream));
		}
		if (!d.PlanPreconditioner()) {
			return false;
		}
		CUDA_CHECK(cudaGetLastError());
		return true;
	}

	bool CGDevice::ResidualNorms(double* sum_squares,
		double* max_abs) {
		Impl& d = *impl_;
		d.ResidualNorms(d.Coefficient(3), d.Coefficient(4));
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaMemcpyAsync(sum_squares, d.Coefficient(3), sizeof(double) * d.t, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaMemcpyAsync(max_abs, d.Coefficient(4), sizeof(double) * d.t, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		return true;
	}

	bool CGDevice::DownloadResidualColumn(int col,
		double* r) {
		Impl& d = *impl_;
		CUDA_CHECK(cudaMemcpy2DAsync(r, sizeof(double), d.R.Get<double>() + col, sizeof(double) * d.t, sizeof(double), d.n,
			cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		return true;
	}

	bool CGDevice::InitializeSearchDirection() {
		Impl& d = *impl_;
		if (!d.ApplyPreconditioner()) {
			return false;
		}
		CUDA_CHECK(cudaMemcpyAsync(d.H.Get<double>(), d.Z.Get<double>(), sizeof(double) * d.n * d.t, cudaMemcpyDeviceToDevice, d.stream));
		return true;
	}

	bool CGDevice::SetActiveColumns(const unsigned char* active) {
		Impl& d = *impl_;
		CUDA_CHECK(cudaMemcpyAsync(d.active.Get<unsigned char>(), active, d.t, cudaMemcpyHostToDevice, d.stream));
		return true;
	}

	bool CGDevice::Step(bool check_curvature,
		CGStepCoefficients& coefficients) {
		Impl& d = *impl_;
		const int t = d.t;
		const int64_t block_size = (int64_t)d.n * t;
		if (!d.ApplyA(d.H.Get<double>(), d.V.Get<double>())) {
			return false;
		}
		// r^T z and h^T A h are written next to each other
		d.ColumnDots(d.R.Get<double>(), d.Z.Get<double>(), d.H.Get<double>(), d.V.Get<double>(), d.Coefficient(1));
		StepSize<<<1, kMaxColumns, 0, d.stream>>>(t, d.Coefficient(1), d.Coefficient(2), d.active.Get<unsigned char>(),
			check_curvature, d.Coefficient(0), d.update.Get<unsigned char>());
		UpdateSolutionAndResidual<<<NumBlocks(block_size), kThreadsPerBlock, 0, d.stream>>>(d.n, t, d.Coefficient(0),
			d.update.Get<unsigned char>(), d.H.Get<double>(), d.V.Get<double>(), d.U.Get<double>(), d.R.Get<double>());
		d.ResidualNorms(d.Coefficient(3), d.Coefficient(4));
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaMemcpyAsync(d.host_coefficients, d.coefficients.Get<double>(), sizeof(double) * kNumCoefficients * t,
			cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		coefficients.a = d.host_coefficients;
		coefficients.h_A_h = d.host_coefficients + 2 * t;
		coefficients.r_sum_squares = d.host_coefficients + 3 * t;
		coefficients.r_max_abs = d.host_coefficients + 4 * t;
		coefficients.b_previous = d.host_coefficients + 5 * t;
		return true;
	}

	bool CGDevice::UpdateSearchDirection() {
		Impl& d = *impl_;
		const int t = d.t;
		if (!d.ApplyPreconditioner()) {
			return false;
		}
		d.ColumnDots(d.R.Get<double>(), d.Z.Get<double>(), nullptr, nullptr, d.r_z_new.Get<double>());
		DirectionWeight<<<1, kMaxColumns, 0, d.stream>>>(t, d.r_z_new.Get<double>(), d.Coefficient(1), d.active.Get<unsigned char>(),
			d.Coefficient(5));
		NextSearchDirection<<<NumBlocks((int64_t)d.n * t), kThreadsPerBlock, 0, d.stream>>>(d.n, t, d.Coefficient(5),
			d.active.Get<unsigned char>(), d.Z.Get<double>(), d.H.Get<double>());
		CUDA_CHECK(cudaGetLastError());
		return true;
	}

	bool CGDevice::DownloadSolution(double* U) {
		Impl& d = *impl_;
		const int64_t block_size = (int64_t)d.n * d.t;
		const double* U_column_major = d.U.Get<double>();
		if (d.t > 1) {
			RowToColumnMajor<<<NumBlocks(block_size), kThreadsPerBlock, 0, d.stream>>>(d.n, d.t, d.U.Get<double>(), d.tmp.Get<double>());
			U_column_major = d.tmp.Get<double>();
		}
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaMemcpyAsync(U, U_column_major, sizeof(double) * block_size, cudaMemcpyDeviceToHost, d.stream));
		CUDA_CHECK(cudaStreamSynchronize(d.stream));
		return true;
	}

	void CGDevice::End() {
		if (!impl_) {
			return;
		}
		Impl& d = *impl_;
		d.triangular_solves.reset();
		d.operator_solves.reset();
		for (DeviceBuffer* buffer : { &d.U, &d.R, &d.Z, &d.H, &d.V, &d.tmp, &d.tmp2, &d.small, &d.partial, &d.partial_max,
			&d.coefficients, &d.r_z_new, &d.active, &d.update }) {
			buffer->Free();
		}
		d.t = 0;
	}

}  // namespace GPBoost

#endif  // USE_CUDA_GP
