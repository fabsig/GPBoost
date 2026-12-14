/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CG_UTILS_GPU_H_
#define GPB_CG_UTILS_GPU_H_
#ifdef USE_CUDA_GP
#include <GPBoost/CG_utils.h>
#include <GPBoost/cuda_cg.h>
#include <GPBoost/type_defs.h>

#include <cstdint>
#include <vector>

namespace GPBoost {

	/*!
	* \brief CGVecchiaLaplaceVec() with the "vadu" preconditioner and a diagonal W on the GPU. B_rm, B_t_D_inv_rm, and
	*		D_inv_plus_W_B_rm are uploaded only if their versions differ from those of the copies on the device.
	*		The other parameters are those of CGVecchiaLaplaceVec()
	* \param device Copies of the operators on the GPU and work space
	* \param factors_version Version of B_rm and B_t_D_inv_rm
	* \param preconditioner_version Version of D_inv_plus_W_B_rm
	* \return False if the GPU cannot be used (no device, a call from a parallel region, or a failed CUDA call); the outputs
	*		are then unchanged and the caller computes on the CPU
	*/
	bool CGVecchiaLaplaceVecGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		int64_t factors_version,
		const sp_mat_rm_t& D_inv_plus_W_B_rm,
		int64_t preconditioner_version,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const CGConvergenceParams& convergence_params,
		int* num_cg_steps,
		bool* cg_converged);

	/*!
	* \brief CGVecchiaLaplaceVec() with initialize_to_zero = true for each of the first 'num_columns' columns of 'rhs' on the GPU,
	*		in blocks of as many columns as fit into the memory of the device. The columns are independent systems with their own
	*		stopping rules. Operators and versions as in CGVecchiaLaplaceVecGPU()
	* \param rhs Right-hand sides (n x at least num_columns)
	* \param num_columns Number of systems
	* \param[out] U Solutions in the first 'num_columns' columns (n x at least num_columns)
	* \param[out] NA_or_Inf_found For every system, as in CGVecchiaLaplaceVec()
	* \param[out] num_cg_steps For every system, the number of conjugate gradient steps
	* \param[out] cg_converged For every system, false if the maximal number of iterations has been reached without convergence
	* \return False if the GPU cannot be used; the caller then solves the systems on the CPU
	*/
	bool CGVecchiaLaplaceVecsGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		int64_t factors_version,
		const sp_mat_rm_t& D_inv_plus_W_B_rm,
		int64_t preconditioner_version,
		const den_mat_t& rhs,
		int num_columns,
		den_mat_t& U,
		std::vector<bool>& NA_or_Inf_found,
		int p,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const CGConvergenceParams& convergence_params,
		std::vector<int>& num_cg_steps,
		std::vector<bool>& cg_converged);

	/*!
	* \brief CGTridiagVecchiaLaplace() with the "vadu" preconditioner on the GPU, for at most CGDevice::MaxColumns()
	*		right-hand sides. Parameters and return value as in CGVecchiaLaplaceVecGPU() and CGTridiagVecchiaLaplace()
	*/
	bool CGTridiagVecchiaLaplaceGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		int64_t factors_version,
		const sp_mat_rm_t& D_inv_plus_W_B_rm,
		int64_t preconditioner_version,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const CGConvergenceParams& convergence_params,
		int* num_cg_steps,
		bool* cg_converged);

	/*!
	* \brief C = X^T diag(d) A on the GPU for the cross-covariance A of the "fitc" preconditioner of the VIF-Laplace matrix, with
	*		the copy of A that CGVIFLaplaceSigmaPlusWinvVecGPU() and the related functions use, see CGDevice::FITCProduct()
	* \param A Cross-covariance of the preconditioner (n x k)
	* \param A_version Version of A, see RECompGP::SigmaVersion()
	* \param d Diagonal (n entries)
	* \param X n x m matrix, or nullptr for X = A
	* \param[out] C m x k matrix
	* \return False if the GPU cannot be used; the caller then computes C on the CPU
	*/
	bool FITCProductGPU(CGDevice& device,
		const den_mat_t& A,
		int64_t A_version,
		const vec_t& d,
		const den_mat_t* X,
		den_mat_t& C);

	/*!
	* \brief G = (D^-1 B C)^T diag(s^2) (D^-1 B C) of the Woodbury matrix of the "vifdu" preconditioner on the GPU, from the
	*		operators of CGFVIFLaplaceVecGPU(), which are uploaded as there, see CGDevice::VIFDUGram()
	* \param D_inv Diagonal of D^-1 (n entries)
	* \param s Scaling of the rows of D^-1 B C (n entries)
	* \param[out] G k x k matrix
	* \return False if the GPU cannot be used; the caller then computes G on the CPU
	*/
	bool VIFDUGramGPU(CGDevice& device,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		int64_t operator_version,
		const vec_t& D_inv,
		const vec_t& s,
		den_mat_t& G);

	/*!
	* \brief CGVIFLaplace_Version_SigmaPlusWinvVec() with the "fitc" preconditioner on the GPU. B_rm, D_inv_B_rm, and
	*		chol_ip_cross_cov are uploaded only if 'operator_version' differs from the version of the copies on the device,
	*		cross_cov_preconditioner only if 'cross_cov_preconditioner_version' differs, and FITC_W_inv and the factor of
	*		chol_fact_sigma_woodbury_preconditioner only if 'preconditioner_version' differs. The other parameters are those of
	*		CGVIFLaplace_Version_SigmaPlusWinvVec()
	* \param device Copies of the operators on the GPU and work space
	* \param operator_version Version of B_rm, D_inv_B_rm, and chol_ip_cross_cov
	* \param cross_cov_preconditioner_version Version of cross_cov_preconditioner, see RECompGP::SigmaVersion()
	* \param preconditioner_version Version of FITC_W_inv and chol_fact_sigma_woodbury_preconditioner
	* \return False if the GPU cannot be used; the outputs are then unchanged and the caller computes on the CPU
	*/
	bool CGVIFLaplaceSigmaPlusWinvVecGPU(CGDevice& device,
		const vec_t& diag_W_inv,
		const sp_mat_rm_t& D_inv_B_rm,
		const sp_mat_rm_t& B_rm,
		const den_mat_t& chol_ip_cross_cov,
		int64_t operator_version,
		const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
		const den_mat_t& cross_cov_preconditioner,
		int64_t cross_cov_preconditioner_version,
		const vec_t& FITC_W_inv,
		int64_t preconditioner_version,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief Several systems (Sigma + W^-1) u = rhs, each as CGVIFLaplaceSigmaPlusWinvVecGPU() with a starting value of 0 solves it,
	*		solved together on the GPU as in CGVecchiaLaplaceVecsGPU()
	* \param rhs Right-hand sides (n x at least num_columns)
	* \param num_columns Number of systems
	* \param[out] U Solutions in the first 'num_columns' columns (n x at least num_columns)
	* \param[out] NA_or_Inf_found For every system, as in CGVIFLaplace_Version_SigmaPlusWinvVec()
	* \return False if the GPU cannot be used; the caller then solves the systems on the CPU
	*/
	bool CGVIFLaplaceSigmaPlusWinvVecsGPU(CGDevice& device,
		const vec_t& diag_W_inv,
		const sp_mat_rm_t& D_inv_B_rm,
		const sp_mat_rm_t& B_rm,
		const den_mat_t& chol_ip_cross_cov,
		int64_t operator_version,
		const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
		const den_mat_t& cross_cov_preconditioner,
		int64_t cross_cov_preconditioner_version,
		const vec_t& FITC_W_inv,
		int64_t preconditioner_version,
		const den_mat_t& rhs,
		int num_columns,
		den_mat_t& U,
		std::vector<bool>& NA_or_Inf_found,
		int p,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief CGFVIFLaplaceVec() with the "vifdu" preconditioner or none on the GPU. B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov,
	*		and the factor of chol_fact_sigma_woodbury are uploaded only if 'operator_version' differs from the version of the
	*		copies on the device; W_D_inv_inv and the factor of chol_fact_sigma_woodbury_woodbury are uploaded in every call.
	*		The other parameters are those of CGFVIFLaplaceVec()
	* \param D_inv_B_rm D^-1 B, which has the sparsity pattern of B_rm
	* \param operator_version Version of B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, and chol_fact_sigma_woodbury
	* \return False if the GPU cannot be used; the outputs are then unchanged and the caller computes on the CPU
	*/
	bool CGFVIFLaplaceVecGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		int64_t operator_version,
		const vec_t& W_D_inv_inv,
		const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t& cg_preconditioner_type,
		const bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief Several systems (Sigma^-1 + W) u = rhs, each as CGFVIFLaplaceVecGPU() with a starting value of 0 solves it, solved
	*		together on the GPU as in CGVecchiaLaplaceVecsGPU()
	* \param rhs Right-hand sides (n x at least num_columns)
	* \param num_columns Number of systems
	* \param[out] U Solutions in the first 'num_columns' columns (n x at least num_columns)
	* \param[out] NA_or_Inf_found For every system, as in CGFVIFLaplaceVec()
	* \return False if the GPU cannot be used; the caller then solves the systems on the CPU
	*/
	bool CGFVIFLaplaceVecsGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		int64_t operator_version,
		const vec_t& W_D_inv_inv,
		const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
		const den_mat_t& rhs,
		int num_columns,
		den_mat_t& U,
		std::vector<bool>& NA_or_Inf_found,
		int p,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t& cg_preconditioner_type,
		const bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief CGTridiagVIFLaplace() with the "vifdu" preconditioner or none on the GPU, for at most CGDevice::MaxColumns()
	*		right-hand sides. Parameters and return value as in CGFVIFLaplaceVecGPU() and CGTridiagVIFLaplace()
	*/
	bool CGTridiagVIFLaplaceGPU(CGDevice& device,
		const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		int64_t operator_version,
		const vec_t& W_D_inv_inv,
		const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t& cg_preconditioner_type,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief CGTridiagVIFLaplace_Version_SigmaPlusWinv() with the "fitc" preconditioner on the GPU, for at most
	*		CGDevice::MaxColumns() right-hand sides. Parameters and return value as in CGVIFLaplaceSigmaPlusWinvVecGPU() and
	*		CGTridiagVIFLaplace_Version_SigmaPlusWinv()
	*/
	bool CGTridiagVIFLaplaceSigmaPlusWinvGPU(CGDevice& device,
		const vec_t& diag_W_inv,
		const sp_mat_rm_t& D_inv_B_rm,
		const sp_mat_rm_t& B_rm,
		const den_mat_t& chol_ip_cross_cov,
		int64_t operator_version,
		const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
		const den_mat_t& cross_cov_preconditioner,
		int64_t cross_cov_preconditioner_version,
		const vec_t& FITC_W_inv,
		int64_t preconditioner_version,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief CGRandomEffectsVec() on the GPU for the preconditioners "incomplete_cholesky", "ssor", "diagonal", and "none".
	*		Sigma^-1 + Z^T W Z and its preconditioner are uploaded only if 'version' differs from the version of the copies on
	*		the device. The other parameters are those of CGRandomEffectsVec()
	* \param device Copies of the operators on the GPU and work space
	* \param version Version of SigmaI_plus_ZtWZ_rm and of its preconditioner
	* \return False if the GPU cannot be used; the outputs are then unchanged and the caller computes on the CPU
	*/
	bool CGRandomEffectsVecGPU(CGDevice& device,
		const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
		int64_t version,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		const double delta_conv,
		bool initialize_to_zero,
		const double THRESHOLD_ZERO_RHS_CG,
		const bool run_in_parallel_do_not_report_non_convergence,
		const string_t& cg_preconditioner_type,
		const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
		const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
		const vec_t& SigmaI_plus_ZtWZ_inv_diag,
		int& num_cg_steps,
		const CGConvergenceParams& convergence_params);

	/*!
	* \brief CGTridiagRandomEffects() on the GPU, for at most CGDevice::MaxColumns() right-hand sides. Parameters and return
	*		value as in CGRandomEffectsVecGPU() and CGTridiagRandomEffects()
	*/
	bool CGTridiagRandomEffectsGPU(CGDevice& device,
		const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
		int64_t version,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_REs,
		const int t,
		int p,
		const double delta_conv,
		const string_t& cg_preconditioner_type,
		const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
		const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
		const vec_t& SigmaI_plus_ZtWZ_inv_diag,
		int& num_cg_steps,
		const CGConvergenceParams& convergence_params);

}  // namespace GPBoost

#endif  // USE_CUDA_GP
#endif  // GPB_CG_UTILS_GPU_H_
