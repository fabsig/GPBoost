/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_BLAS_BACKEND_H_
#define GPB_BLAS_BACKEND_H_

// Optional use of an optimized BLAS and LAPACK library (OpenBLAS, Intel MKL, or Apple's Accelerate) for dense
// Cholesky factorizations, inverses, and triangular solves, and for the dense kernels of the supernodal factorization
// of the bundled CHOLMOD. GPBoost does not link a BLAS library: the R and Python packages register a library that is
// already loaded in their process, Accelerate on macOS, or an OpenBLAS that the package links statically, and
// GPBoost's own code (Eigen) is used if there is none.

#include <cstddef>
#include <string>

namespace GPBoost {

	/*!
	* \brief Routines of an OpenBLAS library with 32-bit integers. The trailing size_t arguments are the hidden
	*		lengths of the character arguments of the Fortran calling convention: routines that OpenBLAS implements
	*		in C ignore them, and routines that it takes from the Fortran reference LAPACK may need them
	*/
	struct OpenBLASFunctions {
		void (*dgemm)(const char* transa, const char* transb, const int* m, const int* n, const int* k,
			const double* alpha, const double* A, const int* lda, const double* B, const int* ldb,
			const double* beta, double* C, const int* ldc, size_t, size_t) = nullptr;
		void (*dgemv)(const char* trans, const int* m, const int* n, const double* alpha, const double* A,
			const int* lda, const double* x, const int* incx, const double* beta, double* y, const int* incy,
			size_t) = nullptr;
		void (*dsyrk)(const char* uplo, const char* trans, const int* n, const int* k, const double* alpha,
			const double* A, const int* lda, const double* beta, double* C, const int* ldc, size_t, size_t) = nullptr;
		void (*dtrsm)(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
			const int* n, const double* alpha, const double* A, const int* lda, double* B, const int* ldb,
			size_t, size_t, size_t, size_t) = nullptr;
		void (*dtrsv)(const char* uplo, const char* trans, const char* diag, const int* n, const double* A,
			const int* lda, double* x, const int* incx, size_t, size_t, size_t) = nullptr;
		void (*dpotrf)(const char* uplo, const int* n, double* A, const int* lda, int* info, size_t) = nullptr;
		void (*dpotri)(const char* uplo, const int* n, double* A, const int* lda, int* info, size_t) = nullptr;
		/*! \brief Threading of the library: 0 = sequential, 1 = own threads (pthreads), 2 = OpenMP */
		int (*get_parallel)() = nullptr;
		int (*get_num_threads)() = nullptr;
		void (*set_num_threads)(int num_threads) = nullptr;
		char* (*get_config)() = nullptr;
	};

	/*!
	* \brief Use the BLAS and LAPACK library in a shared library file: OpenBLAS, whose symbols may have the prefix
	*		'scipy_' as in the OpenBLAS of the Python package scipy, Intel MKL (its single dynamic library mkl_rt), or
	*		Apple's Accelerate (macOS 13.3 or later). Nothing changes if the file cannot be loaded, is none of them, or
	*		uses 64-bit integers, or if the environment variable GPBOOST_BLAS is "builtin"
	* \param library_path Path of the shared library (UTF-8)
	* \return True if the library is used from now on
	*/
	bool LoadBLAS(const std::string& library_path);

	/*!
	* \brief Use an OpenBLAS library that is linked into GPBoost. Nothing changes if the environment variable GPBOOST_BLAS is
	*		"builtin"
	* \param functions Routines of the library, all of which have to be given
	*/
	void SetOpenBLAS(const OpenBLASFunctions& functions);

	/*!
	* \brief Set whether a registered BLAS library is used ("auto") or GPBoost's own code ("builtin")
	*/
	void SetBLAS(const std::string& choice);

	/*!
	* \brief Description of the BLAS library that is used: the configuration of OpenBLAS, the version of Intel MKL, or
	*		"Accelerate", and "builtin" if GPBoost uses its own code
	*/
	std::string GetBLAS();

	/*!
	* \brief True if the calling thread uses the registered BLAS library: one has been registered, it has not been
	*		switched off, and the thread is not in a parallel region of OpenMP. In parallel regions, GPBoost's own code is
	*		used, since the threads of the library would compete with the ones of the region
	*/
	bool UseBLAS();

	/*!
	* \brief Cholesky factorization A = L L^T with the registered BLAS library (dpotrf). Use only if 'UseBLAS()' is true
	* \param[in,out] A Column-major n x n matrix whose lower triangle is overwritten by L. Its strictly upper
	*		triangle is neither read nor changed
	* \param n Dimension
	* \return True if A is positive definite
	*/
	bool CholeskyBLAS(double* A, int n);

	/*!
	* \brief True if 'CholeskyBuiltin()' uses its parallel tiled algorithm for an n x n matrix, i.e., if the matrix is large
	*		enough and the calling thread is not in a parallel region of OpenMP
	*/
	bool UseTiledCholesky(int n);

	/*!
	* \brief Cholesky factorization A = L L^T with GPBoost's own code. If 'UseTiledCholesky(n)', the matrix is factorized in
	*		tiles whose triangular solves and updates run in parallel, otherwise as in Eigen::LLT. The order of the operations
	*		on every tile is fixed, so the result does not depend on the number of threads
	* \param[in,out] A Column-major n x n matrix whose lower triangle is overwritten by L. Its strictly upper triangle is
	*		neither read nor changed
	* \param n Dimension
	* \param lda Leading dimension of A
	* \return -1 if A is positive definite, and the index of the first column for which the factorization fails otherwise
	*/
	int CholeskyBuiltin(double* A, int n, int lda);

	/*!
	* \brief Size of the tiles of 'GemmBuiltin()' and 'SyrkLowerBuiltin()' and of the blocks of rows of
	*		'TrsmRightLowerTransposeBuiltin()'. The tiles do not depend on the number of threads, and neither do the results
	*/
	const int BUILTIN_TILE_SIZE = 128;

	/*!
	* \brief C = alpha op(A) op(B) + beta C with GPBoost's own code for column-major matrices, where op(X) is X or X^T (BLAS
	*		dgemm). A large product is calculated for tiles of C of a fixed size, each with Eigen's sequential kernel, in
	*		parallel with a number of threads that grows with the number of operations: Eigen's own parallelization starts
	*		many threads also for products of medium size, which then costs more than it saves. The result does not depend
	*		on the number of threads
	* \param transpose_A If true, op(A) = A^T
	* \param transpose_B If true, op(B) = B^T
	* \param m Number of rows of op(A) and C
	* \param n Number of columns of op(B) and C
	* \param k Number of columns of op(A) and rows of op(B)
	* \param alpha Factor of the product
	* \param A Matrix A
	* \param lda Leading dimension of A
	* \param B Matrix B
	* \param ldb Leading dimension of B
	* \param beta Factor of C
	* \param[in,out] C Matrix C
	* \param ldc Leading dimension of C
	*/
	void GemmBuiltin(bool transpose_A, bool transpose_B, int m, int n, int k, double alpha, const double* A, int lda,
		const double* B, int ldb, double beta, double* C, int ldc);

	/*!
	* \brief C = alpha A A^T + beta C for the lower triangle of an n x n matrix C and an n x k matrix A with GPBoost's own
	*		code (BLAS dsyrk with uplo = 'L' and trans = 'N'). A large product is calculated in parallel for tiles of C, see
	*		'GemmBuiltin'. The strictly upper triangle of C is neither read nor changed
	*/
	void SyrkLowerBuiltin(int n, int k, double alpha, const double* A, int lda, double beta, double* C, int ldc);

	/*!
	* \brief Solve X L^T = alpha B for a lower triangular n x n matrix L and an m x n matrix B, which is overwritten by X,
	*		with GPBoost's own code (BLAS dtrsm with side = 'R', uplo = 'L', transa = 'T', and diag = 'N'). A large system is
	*		solved in parallel for blocks of rows of B, see 'GemmBuiltin'
	*/
	void TrsmRightLowerTransposeBuiltin(int m, int n, double alpha, const double* L, int ldl, double* B, int ldb);

	/*!
	* \brief Inverse (L L^T)^-1 given the lower triangular Cholesky factor L with the registered BLAS library (dpotri).
	*		Use only if 'UseBLAS()' is true
	* \param[in,out] A Column-major n x n matrix with L in its lower triangle, which is overwritten by the lower
	*		triangle of the inverse. Its strictly upper triangle is neither read nor changed
	* \param n Dimension
	* \return True if L is not singular
	*/
	bool CholeskyInverseBLAS(double* A, int n);

	/*!
	* \brief Solve L X = B or L^T X = B with the registered BLAS library (dtrsm) for a lower triangular L. Use only if
	*		'UseBLAS()' is true
	* \param L Column-major n x n matrix with L in its lower triangle
	* \param n Dimension
	* \param[in,out] B Column-major n x num_cols right-hand side, which is overwritten by the solution X
	* \param num_cols Number of columns of B
	* \param transpose If true, L^T X = B is solved
	*/
	void TriangularSolveBLAS(const double* L, int n, double* B, int num_cols, bool transpose);

	// The BLAS and LAPACK routines that CHOLMOD calls, with its arguments, for the shim in
	// external_libs/SuiteSparse/EigenBLAS. Use only if 'UseBLAS()' is true
	void DgemmBLAS(const char* transa, const char* transb, const int* m, const int* n, const int* k,
		const double* alpha, const double* A, const int* lda, const double* B, const int* ldb,
		const double* beta, double* C, const int* ldc);
	void DgemvBLAS(const char* trans, const int* m, const int* n, const double* alpha, const double* A,
		const int* lda, const double* x, const int* incx, const double* beta, double* y, const int* incy);
	void DsyrkBLAS(const char* uplo, const char* trans, const int* n, const int* k, const double* alpha,
		const double* A, const int* lda, const double* beta, double* C, const int* ldc);
	void DtrsmBLAS(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
		const int* n, const double* alpha, const double* A, const int* lda, double* B, const int* ldb);
	void DtrsvBLAS(const char* uplo, const char* trans, const char* diag, const int* n, const double* A,
		const int* lda, double* x, const int* incx);
	void DpotrfBLAS(const char* uplo, const int* n, double* A, const int* lda, int* info);

}  // namespace GPBoost

#endif  // GPB_BLAS_BACKEND_H_
