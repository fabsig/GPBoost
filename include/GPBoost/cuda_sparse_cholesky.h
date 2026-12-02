/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CUDA_SPARSE_CHOLESKY_H_
#define GPB_CUDA_SPARSE_CHOLESKY_H_
#ifdef USE_CUDSS
// Plain C++ interface without CUDA or Eigen types, so that host code of either compiler can include it
#include <cstdint>
#include <memory>

namespace GPBoost {

	/*!
	* \brief Sparse Cholesky factorization of a symmetric positive definite matrix on the GPU with NVIDIA cuDSS, in its
	*		deterministic mode, so that repeated factorizations and solves give identical results. The pattern is analyzed
	*		once (reordering with cuDSS's nested dissection and symbolic factorization); the factor stays on the device until
	*		the next factorization. The functions use the stream of the GPU context and hold its lock while they run. Every
	*		function returns false if a CUDA or cuDSS call fails; the caller then computes on the CPU
	*/
	class SparseCholeskyDevice {
	public:
		SparseCholeskyDevice();
		~SparseCholeskyDevice();
		SparseCholeskyDevice(const SparseCholeskyDevice&) = delete;
		SparseCholeskyDevice& operator=(const SparseCholeskyDevice&) = delete;

		/*! \brief True if a GPU can be used */
		static bool Available();

		/*!
		* \brief Uploads the pattern of the lower triangle of an n x n matrix in CSR format (0-based, column indices sorted
		*		within the rows) and analyzes it
		*/
		bool Analyze(int n,
			const int* row_ptr,
			const int* col_idx,
			int64_t nnz);

		/*! \brief True if Analyze() has succeeded and the pattern has not been released since */
		bool Analyzed() const;

		/*!
		* \brief Numerical factorization for the values of the lower triangle in the order of the pattern of Analyze()
		* \param values nnz values in host memory
		* \param[out] positive_definite False if the matrix is not positive definite; the factor must then not be used
		*/
		bool Factorize(const double* values,
			bool& positive_definite);

		/*! \brief solution = A^-1 rhs with the factor of the last successful factorization (n entries each, host memory) */
		bool Solve(const double* rhs,
			double* solution);

		/*! \brief Sum of the logarithms of the diagonal of the Cholesky factor L, i.e., half the log-determinant of A */
		bool LogDeterminantL(double& log_det_L);

		/*! \brief Releases the pattern, the factor, and the work space on the device */
		void Release();

	private:
		struct Impl;
		std::unique_ptr<Impl> impl_;
	};

}  // namespace GPBoost

#endif  // USE_CUDSS
#endif  // GPB_CUDA_SPARSE_CHOLESKY_H_
