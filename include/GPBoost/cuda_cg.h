/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CUDA_CG_H_
#define GPB_CUDA_CG_H_
#ifdef USE_CUDA_GP
// Plain C++ interface without CUDA or Eigen types, so that host code of either compiler can include it
#include <cstdint>
#include <memory>
#include <mutex>

namespace GPBoost {

	/*!
	* \brief Coefficients of an iteration of the conjugate gradient algorithm for every column of the block, in host memory
	*		that stays valid until the next call of CGDevice::Step()
	*/
	struct CGStepCoefficients {
		/*! Step sizes a = r^T z / h^T A h; 0 for the columns that are not updated */
		const double* a = nullptr;
		/*! h^T A h */
		const double* h_A_h = nullptr;
		/*! Sums of squares of the residuals after the update */
		const double* r_sum_squares = nullptr;
		/*! Largest absolute values of the residuals after the update */
		const double* r_max_abs = nullptr;
		/*! Weights b of the search directions of the previous iteration (0 in the first iteration) */
		const double* b_previous = nullptr;
	};

	/*!
	* \brief Operators and work space of preconditioned conjugate gradient algorithms on the GPU for A U = R with a symmetric
	*		positive definite matrix A, which is either
	*		- the Vecchia-Laplace matrix Sigma^-1 + W with Sigma^-1 = B^T D^-1 B and a diagonal W (SetVecchiaOperator()),
	*		- a given sparse matrix, e.g., Sigma^-1 + Z^T W Z of grouped random effects (SetSparseOperator()), or
	*		- the VIF-Laplace matrix Sigma + W^-1 with Sigma = L^T L + B^-1 D B^-T for a dense k x n matrix L (SetVIFOperator()), or
	*		- the VIF-Laplace matrix Sigma^-1 + W with Sigma^-1 = B^T D^-1 B - B^T D^-1 B C M^-1 C^T B^T D^-1 B for a dense n x k
	*		  matrix C (SetVIFPrecisionOperator()),
	*		and a preconditioner P that is either B^T (D^-1 + W) B ("vadu"), L L^T for a lower triangular L (e.g., zero fill-in
	*		incomplete Cholesky or SSOR), the FITC preconditioner diag(d) + A M^-1 A^T for a dense n x k matrix A ("fitc"), the
	*		"vifdu" preconditioner of the second VIF-Laplace matrix, a diagonal matrix, or the identity.
	*		The operators stay on the device and are uploaded again only when their versions change. The host carries out the
	*		recursion (CG_utils_gpu.cpp) and calls the steps below, which run on the stream of the GPU context; only the
	*		coefficients of an iteration are copied to the host.
	*		Every function returns false if a CUDA call fails; the caller then computes on the CPU. All functions except
	*		Available(), Lock(), MaxColumns(), and NumColumnsThatFit() must be called while the lock of Lock() is held.
	*/
	class CGDevice {
	public:
		CGDevice();
		~CGDevice();
		CGDevice(const CGDevice&) = delete;
		CGDevice& operator=(const CGDevice&) = delete;

		/*! \brief True if a GPU can be used */
		static bool Available();

		/*! \brief Lock of the GPU context, held during a solve since all GPU operations of the process share its stream */
		static std::unique_lock<std::mutex> Lock();

		/*! \brief Largest number of right-hand sides of a block */
		static int MaxColumns();

		/*!
		* \brief Number of right-hand sides with n entries for which the blocks of Begin() fit into the free memory of the device,
		*		with a margin for the other allocations of a solve, at most MaxColumns(); 0 if not even one fits
		*/
		static int NumColumnsThatFit(int64_t n);

		/*!
		* \brief A = B^T D^-1 B + W: uploads B (unit lower triangular) and B^T D^-1 in CSR format (row-major, compressed,
		*		0-based) unless 'version' is the version of the copies on the device, and forms B^T on the device. W is set
		*		with SetDiagW()
		*/
		bool SetVecchiaOperator(int n,
			const int* B_row_ptr,
			const int* B_col_idx,
			const double* B_values,
			int B_nnz,
			const int* B_t_D_inv_row_ptr,
			const int* B_t_D_inv_col_idx,
			const double* B_t_D_inv_values,
			int B_t_D_inv_nnz,
			int64_t version);

		/*!
		* \brief A = L^T L + B^-1 D B^-T + W^-1: uploads B (unit lower triangular) in CSR format, the values of D^-1 B, which has
		*		the sparsity pattern of B, and the k x n matrix L (column-major) unless 'version' is the version of the copies on the
		*		device, and forms B^T on the device. W^-1 is set with SetDiagW()
		*/
		bool SetVIFOperator(int n,
			const int* B_row_ptr,
			const int* B_col_idx,
			const double* B_values,
			int B_nnz,
			const double* D_inv_B_values,
			const double* L,
			int k,
			int64_t version);

		/*!
		* \brief A = B^T D^-1 B + W - B^T D^-1 B C M^-1 C^T B^T D^-1 B: uploads B (unit lower triangular) and B^T D^-1 in CSR
		*		format, the values of D^-1 B, which has the sparsity pattern of B and is used by the "vifdu" preconditioner, the n x k
		*		matrix C (column-major), and the Cholesky factor of M (k x k, column-major, the lower triangle is used) unless
		*		'version' is the version of the copies on the device, and forms B^T on the device. W is set with SetDiagW()
		*/
		bool SetVIFPrecisionOperator(int n,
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
			int64_t version);

		/*! \brief Uploads the diagonal (n entries) of A: W of the Vecchia-Laplace matrices, W^-1 of the first VIF-Laplace matrix */
		bool SetDiagW(const double* diag_W);

		/*! \brief A given as a symmetric matrix with both triangles in CSR format, uploaded unless 'version' is the version on the device */
		bool SetSparseOperator(int n,
			const int* row_ptr,
			const int* col_idx,
			const double* values,
			int nnz,
			int64_t version);

		/*!
		* \brief Prepares AssembleSparseOperatorSSOR() unless 'pattern_version' is the version on the device: uploads the sparsity
		*		pattern of A = Sigma^-1 + Z^T W Z (n x n, both triangles, CSR) and of its lower triangle L, the positions of the
		*		diagonal in the rows of A, the contributions of the observations to the entries of A (sorted by the entries,
		*		'contrib_start' with nnz + 1 entries, and for every contribution its observation and the positions of its two
		*		factors in 'Zt_values'), the values of Z^T, and the positions of the entries of Sigma^-1 in the values of A
		*/
		bool SetSparseOperatorAssembly(int n,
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
			int64_t pattern_version);

		/*!
		* \brief A = Sigma^-1 + Z^T W Z and its SSOR preconditioner P = L D^-1 L^T, with L the lower triangle of A and D its
		*		diagonal, on the device for the diagonal 'W' of W (num_obs entries) and the values of Sigma^-1 in the order of
		*		SetSparseOperatorAssembly(). The entries of A are sums in the order of the contributions without fused
		*		multiply-adds, so that they are those of the CPU. A and P get the version 'version', and the values of A, of
		*		L D^(-1/2), and of D^-1 (n entries) are copied to the host
		*/
		bool AssembleSparseOperatorSSOR(const double* W,
			const double* SigmaI_values,
			int64_t version,
			double* A_values,
			double* L_D_inv_sqrt_values,
			double* D_inv);

		/*!
		* \brief P = B^T (D^-1 + W) B for the Vecchia-Laplace matrix: uploads the values of (D^-1 + W) B, which has the
		*		sparsity pattern of B, unless 'version' is the version on the device
		*/
		bool SetVecchiaPreconditioner(const double* values,
			int nnz,
			int64_t version);

		/*! \brief P = L L^T for a lower triangular L in CSR format, uploaded unless 'version' is the version on the device */
		bool SetLowerFactorPreconditioner(const int* row_ptr,
			const int* col_idx,
			const double* values,
			int nnz,
			int64_t version);

		/*!
		* \brief P = diag(d) + A M^-1 A^T, applied with the Woodbury identity as P^-1 = diag(d)^-1 - diag(d)^-1 A M_W^-1 A^T diag(d)^-1
		*		with M_W = M + A^T diag(d)^-1 A: uploads diag(d)^-1 (n entries) and the Cholesky factor of M_W (k x k, column-major,
		*		the lower triangle is used) unless 'version' is the version on the device, and the n x k matrix A (column-major)
		*		unless 'A_version' is the version of its copy on the device (see FITCProduct())
		*/
		bool SetFITCPreconditioner(const double* inverse_diagonal,
			const double* A,
			int k,
			int64_t A_version,
			const double* chol_M_W,
			int64_t version);

		/*!
		* \brief C = X^T diag(d) A (m x k, column-major) for the n x k matrix A of the FITC preconditioner (column-major) and an n x m
		*		matrix X (column-major), or X = A and m = k if 'X' is nullptr. A is uploaded unless 'A_version' is the version of its
		*		copy on the device, which SetFITCPreconditioner() also uses. The product is computed as matmul_AtDB() of GP_utils
		*		computes it on the GPU, i.e., with the same rounding
		*/
		bool FITCProduct(int n,
			const double* A,
			int k,
			int64_t A_version,
			const double* d,
			const double* X,
			int m,
			double* C);

		/*!
		* \brief The "vifdu" preconditioner of the operator of SetVIFPrecisionOperator(), applied as
		*		P^-1 R = B^-1 (Q + diag(d) D^-1 B C M_P^-1 C^T B^T D^-1 Q) with Q = diag(d) B^-T R: uploads d = (W + D^-1)^-1
		*		('inverse_diagonal', n entries) and the Cholesky factor of M_P (k x k, column-major, the lower triangle is used)
		*/
		bool SetVIFDUPreconditioner(const double* inverse_diagonal,
			const double* chol_M_P);

		/*!
		* \brief G = Y^T Y (k x k, column-major) for Y = diag(s) D^-1 B C with B and C of SetVIFPrecisionOperator() and the diagonals
		*		'D_inv' and 's' (n entries each), i.e., C^T B^T D^-1 diag(s^2) D^-1 B C as in the Woodbury matrix of the "vifdu"
		*		preconditioner. Y is formed on the device with the rounding of the CPU, and G is computed as matmul_AtDA() of
		*		GP_utils computes it on the GPU
		*/
		bool VIFDUGram(const double* D_inv,
			const double* s,
			double* G);

		/*! \brief P^-1 = diag(inverse_diagonal) (n entries) */
		bool SetDiagonalPreconditioner(const double* inverse_diagonal);

		/*! \brief P = identity */
		void SetNoPreconditioner();

		/*!
		* \brief Starts a solve with the n x t right-hand sides 'rhs' (column-major): U = 'U_init' and R = rhs - A U, or U = 0 and
		*		R = rhs if 'U_init' is nullptr. A warm start is only supported for t = 1. All columns are active
		*/
		bool Begin(int t,
			const double* rhs,
			const double* U_init);

		/*! \brief Sums of squares and largest absolute values of the columns of R, copied to the host (t entries each) */
		bool ResidualNorms(double* sum_squares,
			double* max_abs);

		/*! \brief Copies column 'col' of R to 'r' (n entries) */
		bool DownloadResidualColumn(int col,
			double* r);

		/*! \brief Z = P^-1 R and H = Z */
		bool InitializeSearchDirection();

		/*! \brief Columns that are updated in the following steps (t entries, 0 or 1) */
		bool SetActiveColumns(const unsigned char* active);

		/*!
		* \brief V = A H, a = R^T Z / H^T V per column, U += H diag(a), R -= V diag(a), and the norms of the new residuals,
		*		for the active columns. If 'check_curvature', a column with a non-positive or non-finite h^T A h is not updated
		*/
		bool Step(bool check_curvature,
			CGStepCoefficients& coefficients);

		/*! \brief Z = P^-1 R, b = R^T Z / (r^T z of the last step) per column, and H = Z + H diag(b) for the active columns */
		bool UpdateSearchDirection();

		/*! \brief Copies U to 'U' (n x t, column-major) */
		bool DownloadSolution(double* U);

		/*! \brief Releases the work space of the solve */
		void End();

	private:
		struct Impl;
		std::unique_ptr<Impl> impl_;
	};

}  // namespace GPBoost

#endif  // USE_CUDA_GP
#endif  // GPB_CUDA_CG_H_
