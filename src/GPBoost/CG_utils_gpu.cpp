/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
// Conjugate gradient algorithms on the GPU. The recursions mirror those of CGVecchiaLaplaceVec(), CGTridiagVecchiaLaplace(),
//	CGVIFLaplace_Version_SigmaPlusWinvVec(), CGTridiagVIFLaplace_Version_SigmaPlusWinv(), CGRandomEffectsVec(), and
//	CGTridiagRandomEffects() in CG_utils.cpp and use the same stopping rules; the operations on the vectors run on the GPU
//	(cuda_cg.cu).
#ifdef USE_CUDA_GP
#include <GPBoost/CG_utils_gpu.h>
#include <GPBoost/gpu_operation_counts.h>
#include <GPBoost/phase_timer.h>
#include <LightGBM/utils/log.h>

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <mutex>

using LightGBM::Log;

namespace GPBoost {

	namespace {

		/*! \brief Releases the work space of a solve on the GPU at the end of the scope */
		class DeviceSolveScope {
		public:
			explicit DeviceSolveScope(CGDevice& device) : device_(device) {
			}
			~DeviceSolveScope() {
				device_.End();
			}
			DeviceSolveScope(const DeviceSolveScope&) = delete;
			DeviceSolveScope& operator=(const DeviceSolveScope&) = delete;
		private:
			CGDevice& device_;
		};

		/*! \brief How a run of a conjugate gradient algorithm has ended */
		enum class CGEnd { kConverged, kNAOrInf, kMaxIterations };

		void ReportSteps(int num_steps,
			bool converged,
			int* num_cg_steps,
			bool* cg_converged) {
			if (num_cg_steps != nullptr) {
				*num_cg_steps = num_steps;
			}
			if (cg_converged != nullptr) {
				*cg_converged = converged;
			}
		}

		/*! \brief Uploads B, B^T D^-1, and (D^-1 + W) B if their versions have changed, and the diagonal of W */
		bool UploadVecchiaOperators(CGDevice& device,
			const vec_t& diag_W,
			const sp_mat_rm_t& B_rm,
			const sp_mat_rm_t& B_t_D_inv_rm,
			int64_t factors_version,
			const sp_mat_rm_t& D_inv_plus_W_B_rm,
			int64_t preconditioner_version) {
			CHECK(B_rm.isCompressed() && B_t_D_inv_rm.isCompressed() && D_inv_plus_W_B_rm.isCompressed());
			// (D^-1 + W) B is a scaling of the rows of B, the device uses the row pointers and column indices of B for it
			CHECK(D_inv_plus_W_B_rm.nonZeros() == B_rm.nonZeros());
			CHECK(diag_W.size() == B_rm.rows());
			return device.SetVecchiaOperator((int)B_rm.rows(), B_rm.outerIndexPtr(), B_rm.innerIndexPtr(), B_rm.valuePtr(), (int)B_rm.nonZeros(),
				B_t_D_inv_rm.outerIndexPtr(), B_t_D_inv_rm.innerIndexPtr(), B_t_D_inv_rm.valuePtr(), (int)B_t_D_inv_rm.nonZeros(),
				factors_version) &&
				device.SetVecchiaPreconditioner(D_inv_plus_W_B_rm.valuePtr(), (int)D_inv_plus_W_B_rm.nonZeros(), preconditioner_version) &&
				device.SetDiagW(diag_W.data());
		}

		/*!
		* \brief Uploads B, D^-1 B, and chol_ip_cross_cov of the VIF-Laplace matrix and its FITC preconditioner if their versions
		*		have changed, and the diagonal of W^-1
		*/
		bool UploadVIFOperators(CGDevice& device,
			const vec_t& diag_W_inv,
			const sp_mat_rm_t& D_inv_B_rm,
			const sp_mat_rm_t& B_rm,
			const den_mat_t& chol_ip_cross_cov,
			int64_t operator_version,
			const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
			const den_mat_t& cross_cov_preconditioner,
			int64_t cross_cov_preconditioner_version,
			const vec_t& FITC_W_inv,
			int64_t preconditioner_version) {
			CHECK(B_rm.isCompressed() && D_inv_B_rm.isCompressed());
			// D^-1 B is a scaling of the rows of B, the device uses the row pointers and column indices of B for it
			CHECK(D_inv_B_rm.nonZeros() == B_rm.nonZeros());
			const int n = (int)B_rm.rows();
			CHECK(chol_ip_cross_cov.cols() == n && diag_W_inv.size() == n);
			CHECK(cross_cov_preconditioner.rows() == n && FITC_W_inv.size() == n);
			// the Cholesky factor of the Woodbury matrix of the preconditioner is in the lower triangle
			const den_mat_t& chol_woodbury = chol_fact_sigma_woodbury_preconditioner.matrixLLT();
			CHECK(chol_woodbury.rows() == cross_cov_preconditioner.cols());
			return device.SetVIFOperator(n, B_rm.outerIndexPtr(), B_rm.innerIndexPtr(), B_rm.valuePtr(), (int)B_rm.nonZeros(),
				D_inv_B_rm.valuePtr(), chol_ip_cross_cov.data(), (int)chol_ip_cross_cov.rows(), operator_version) &&
				device.SetDiagW(diag_W_inv.data()) &&
				device.SetFITCPreconditioner(FITC_W_inv.data(), cross_cov_preconditioner.data(), (int)cross_cov_preconditioner.cols(),
					cross_cov_preconditioner_version, chol_woodbury.data(), preconditioner_version);
		}

		/*!
		* \brief Uploads B, B^T D^-1, D^-1 B, the cross-covariance, and the Cholesky factor of the Woodbury matrix of the VIF-Laplace
		*		matrix Sigma^-1 + W if their version has changed
		*/
		bool UploadVIFPrecisionOperator(CGDevice& device,
			const sp_mat_rm_t& B_rm,
			const sp_mat_rm_t& B_t_D_inv_rm,
			const sp_mat_rm_t& D_inv_B_rm,
			const den_mat_t& cross_cov,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			int64_t operator_version) {
			CHECK(B_rm.isCompressed() && B_t_D_inv_rm.isCompressed() && D_inv_B_rm.isCompressed());
			// D^-1 B is a scaling of the rows of B, the device uses the row pointers and column indices of B for it
			CHECK(D_inv_B_rm.nonZeros() == B_rm.nonZeros());
			const int n = (int)B_rm.rows();
			// the Cholesky factor of the Woodbury matrix is in the lower triangle
			const den_mat_t& chol_woodbury = chol_fact_sigma_woodbury.matrixLLT();
			CHECK(cross_cov.rows() == n && chol_woodbury.rows() == cross_cov.cols());
			return device.SetVIFPrecisionOperator(n, B_rm.outerIndexPtr(), B_rm.innerIndexPtr(), B_rm.valuePtr(), (int)B_rm.nonZeros(),
				B_t_D_inv_rm.outerIndexPtr(), B_t_D_inv_rm.innerIndexPtr(), B_t_D_inv_rm.valuePtr(), (int)B_t_D_inv_rm.nonZeros(),
				D_inv_B_rm.valuePtr(), cross_cov.data(), (int)cross_cov.cols(), chol_woodbury.data(), operator_version);
		}

		/*!
		* \brief UploadVIFPrecisionOperator(), the diagonal of W, and the "vifdu" preconditioner or none
		*/
		bool UploadVIFPrecisionOperators(CGDevice& device,
			const vec_t& diag_W,
			const sp_mat_rm_t& B_rm,
			const sp_mat_rm_t& B_t_D_inv_rm,
			const sp_mat_rm_t& D_inv_B_rm,
			const den_mat_t& cross_cov,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			int64_t operator_version,
			const vec_t& W_D_inv_inv,
			const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			const string_t& cg_preconditioner_type) {
			const int n = (int)B_rm.rows();
			CHECK(diag_W.size() == n);
			if (!UploadVIFPrecisionOperator(device, B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, chol_fact_sigma_woodbury, operator_version) ||
				!device.SetDiagW(diag_W.data())) {
				return false;
			}
			if (cg_preconditioner_type == "vifdu") {
				// the Cholesky factor of the Woodbury matrix is in the lower triangle
				const den_mat_t& chol_woodbury_preconditioner = chol_fact_sigma_woodbury_woodbury.matrixLLT();
				CHECK(W_D_inv_inv.size() == n && chol_woodbury_preconditioner.rows() == cross_cov.cols());
				return device.SetVIFDUPreconditioner(W_D_inv_inv.data(), chol_woodbury_preconditioner.data());
			}
			CHECK(cg_preconditioner_type == "none");
			device.SetNoPreconditioner();
			return true;
		}

		/*! \brief Uploads Sigma^-1 + Z^T W Z and its preconditioner if their version has changed */
		bool UploadRandomEffectsOperators(CGDevice& device,
			const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
			int64_t version,
			const string_t& cg_preconditioner_type,
			const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
			const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
			const vec_t& SigmaI_plus_ZtWZ_inv_diag) {
			CHECK(SigmaI_plus_ZtWZ_rm.isCompressed());
			if (!device.SetSparseOperator((int)SigmaI_plus_ZtWZ_rm.rows(), SigmaI_plus_ZtWZ_rm.outerIndexPtr(),
				SigmaI_plus_ZtWZ_rm.innerIndexPtr(), SigmaI_plus_ZtWZ_rm.valuePtr(), (int)SigmaI_plus_ZtWZ_rm.nonZeros(), version)) {
				return false;
			}
			if (cg_preconditioner_type == "incomplete_cholesky" || cg_preconditioner_type == "ssor") {
				// P = L L^T with L the zero fill-in incomplete Cholesky factor, or L D^(-1/2) for SSOR (P = L D^(-1) L^T)
				const sp_mat_rm_t& L = (cg_preconditioner_type == "ssor") ? P_SSOR_L_D_sqrt_inv_rm : L_SigmaI_plus_ZtWZ_rm;
				CHECK(L.isCompressed() && L.rows() == SigmaI_plus_ZtWZ_rm.rows());
				return device.SetLowerFactorPreconditioner(L.outerIndexPtr(), L.innerIndexPtr(), L.valuePtr(), (int)L.nonZeros(), version);
			}
			if (cg_preconditioner_type == "diagonal") {
				CHECK(SigmaI_plus_ZtWZ_inv_diag.size() == SigmaI_plus_ZtWZ_rm.rows());
				return device.SetDiagonalPreconditioner(SigmaI_plus_ZtWZ_inv_diag.data());
			}
			CHECK(cg_preconditioner_type == "none");
			device.SetNoPreconditioner();
			return true;
		}

		/*!
		* \brief Norms of the columns of the residuals on the device, as SafeColwiseNorm() computes them: from the sums of
		*		squares, or, if these have overflowed or underflowed, with stableNorm() of the column copied to the host
		*/
		bool ResidualColumnNorms(CGDevice& device,
			int n,
			int t,
			const double* sum_squares,
			const double* max_abs,
			vec_t& norms) {
			norms.resize(t);
			for (int i = 0; i < t; ++i) {
				norms[i] = std::sqrt(sum_squares[i]);
				if (!(std::isfinite(norms[i]) && (norms[i] > 0. || max_abs[i] == 0.))) {
					vec_t column(n);
					if (!device.DownloadResidualColumn(i, column.data())) {
						return false;
					}
					norms[i] = column.stableNorm();
				}
			}
			return true;
		}

		/*! \brief Uploads the columns that are still iterated on if they have changed since the last upload */
		bool UploadActiveColumns(CGDevice& device,
			const CGMultiRHSConvergence& conv,
			std::vector<unsigned char>& active) {
			bool changed = false;
			for (int i = 0; i < (int)active.size(); ++i) {
				const unsigned char is_active = conv.IsActive(i) ? 1 : 0;
				if (active[i] != is_active) {
					active[i] = is_active;
					changed = true;
				}
			}
			return !changed || device.SetActiveColumns(active.data());
		}

		/*!
		* \brief The checks of the right-hand side of the single-vector algorithms, which do not need the GPU
		* \return True if the conjugate gradient algorithm has to run; otherwise the solution is 0, and 'NA_or_Inf_found' is set
		*		if the rhs is not finite or too small for the requested tolerance
		*/
		bool RhsNeedsCG(const vec_t& rhs,
			double rhs_norm,
			const CGConvergenceParams& conv_params,
			double THRESHOLD_ZERO_RHS_CG,
			bool& NA_or_Inf_found) {
			if (!std::isfinite(rhs_norm)) {
				NA_or_Inf_found = true;
				return false;
			}
			if (conv_params.IsRelative() ? conv_params.ZeroSolutionIsAccurateEnough(rhs_norm)
				: (rhs.cwiseAbs().sum() < THRESHOLD_ZERO_RHS_CG)) {
				return false;
			}
			if (CGConvergenceParams::RhsIsDegenerate(rhs_norm)) {
				NA_or_Inf_found = true;
				return false;
			}
			return true;
		}

		/*!
		* \brief Iterations of a single-vector conjugate gradient algorithm on the device, whose operators have been uploaded: the
		*		part of CGVecchiaLaplaceVec() and CGRandomEffectsVec() after the checks of the right-hand side
		* \param rhs Right-hand side
		* \param rhs_norm Norm of rhs
		* \param[in,out] u Starting value (unless initialize_to_zero) and solution
		* \param initialize_to_zero If true, the starting value is 0
		* \param p Maximal number of iterations
		* \param conv_params Stopping rule
		* \param[out] num_steps Number of iterations that have been started
		* \param[out] end How the run has ended
		* \return False if the GPU has failed; 'u' is then the starting value
		*/
		bool RunOneRHS(CGDevice& device,
			const vec_t& rhs,
			double rhs_norm,
			vec_t& u,
			bool initialize_to_zero,
			int p,
			const CGConvergenceParams& conv_params,
			int& num_steps,
			CGEnd& end) {
			const int n = (int)rhs.size();
			const bool warm_start = !initialize_to_zero && !u.isZero(0);
			num_steps = 0;
			// r = rhs - A u
			if (!device.Begin(1, rhs.data(), warm_start ? u.data() : nullptr)) {
				return false;
			}
			if (initialize_to_zero) {
				u.setZero();
			}
			double r_norm_initial = rhs_norm;
			if (warm_start) {
				double sum_squares = 0.;
				double max_abs = 0.;
				vec_t norm;
				if (!device.ResidualNorms(&sum_squares, &max_abs) || !ResidualColumnNorms(device, n, 1, &sum_squares, &max_abs, norm)) {
					return false;
				}
				r_norm_initial = norm[0];
			}
			// A warm start can already satisfy the tolerance; u is then unchanged
			if (CGConvergenceParams::RhsIsDegenerate(r_norm_initial)) {
				end = conv_params.HasConverged(r_norm_initial, rhs_norm) ? CGEnd::kConverged : CGEnd::kNAOrInf;
				return true;
			}
			if (conv_params.IsRelative() && conv_params.HasConverged(r_norm_initial, rhs_norm)) {
				end = CGEnd::kConverged;
				return true;
			}
			if (!device.InitializeSearchDirection()) {
				return false;
			}
			CGStepCoefficients coefficients;
			end = CGEnd::kMaxIterations;
			for (int j = 0; j < p; ++j) {
				num_steps = j + 1;
				// u is not updated in a step with a non-positive h^T A h, as on the CPU
				if (!device.Step(true, coefficients)) {
					return false;
				}
				const double h_A_h = coefficients.h_A_h[0];
				const double r_norm = std::sqrt(coefficients.r_sum_squares[0]);
				if (!(h_A_h > 0. && std::isfinite(h_A_h)) || std::isnan(r_norm) || std::isinf(r_norm)) {
					end = CGEnd::kNAOrInf;
					break;
				}
				if (conv_params.HasConverged(r_norm, rhs_norm)) {
					end = CGEnd::kConverged;
					break;
				}
				if (!device.UpdateSearchDirection()) {
					return false;
				}
			}
			// u is the starting value of a CPU run if the GPU fails, so it is only overwritten after a successful copy
			vec_t u_device(n);
			if (!device.DownloadSolution(u_device.data())) {
				return false;
			}
			u = u_device;
			return true;
		}

		/*!
		* \brief Iterations of CGTridiagVecchiaLaplace(), CGTridiagVIFLaplace_Version_SigmaPlusWinv(), and CGTridiagRandomEffects()
		*		on the device, whose operators have been uploaded
		* \param rhs Right-hand sides (n x t)
		* \param conv Stopping rules, constructed for 'rhs'
		* \param[out] Tdiags Diagonals of the tridiagonal matrices; written only if the GPU has not failed
		* \param[out] Tsubdiags Subdiagonals of the tridiagonal matrices; written only if the GPU has not failed
		* \param[out] U Solutions (n x t)
		* \param p Maximal number of iterations
		* \param name Name of the CPU function for the diagnostics
		* \param[out] num_steps Number of iterations that have been started
		* \param[out] end How the run has ended (kConverged: the stopping rule has stopped it)
		* \return False if the GPU has failed
		*/
		bool RunTridiag(CGDevice& device,
			const den_mat_t& rhs,
			CGMultiRHSConvergence& conv,
			std::vector<vec_t>& Tdiags,
			std::vector<vec_t>& Tsubdiags,
			den_mat_t& U,
			int p,
			const char* name,
			int& num_steps,
			CGEnd& end) {
			const int n = (int)rhs.rows();
			const int t = (int)rhs.cols();
			// R = rhs (U = 0), Z = P^(-1) R, H = Z
			if (!device.Begin(t, rhs.data(), nullptr) || !device.InitializeSearchDirection()) {
				return false;
			}
			// The tridiagonal matrices are filled in copies, so that the outputs are unchanged if the GPU fails
			std::vector<vec_t> Tdiags_device = Tdiags;
			std::vector<vec_t> Tsubdiags_device = Tsubdiags;
			std::vector<unsigned char> active(t, 1);
			vec_t a_old = vec_t::Ones(t);
			vec_t r_norms;
			CGStepCoefficients coefficients;
			num_steps = 0;
			end = CGEnd::kMaxIterations;
			if (!UploadActiveColumns(device, conv, active)) {
				return false;
			}
			for (int j = 0; j < p; ++j) {
				num_steps = j + 1;
				if (!device.Step(false, coefficients) ||
					!ResidualColumnNorms(device, n, t, coefficients.r_sum_squares, coefficients.r_max_abs, r_norms)) {
					return false;
				}
				const bool early_stop_alg = conv.CheckConvergenceGivenNorms(r_norms);
				const double mean_R_norm = conv.MeanResidualNorm();
				if (std::isnan(mean_R_norm) || std::isinf(mean_R_norm)) {
					end = CGEnd::kNAOrInf;
					conv.ShrinkTridiagonals(Tdiags_device, Tsubdiags_device, j);
					break;
				}
				// b_previous and a_old are the coefficients of the previous iteration
				for (int i = 0; i < t; ++i) {
					if (!conv.IsActive(i)) {
						continue;
					}
					Tdiags_device[i][j] = 1 / coefficients.a[i] + coefficients.b_previous[i] / a_old[i];
					if (j > 0) {
						Tsubdiags_device[i][j - 1] = sqrt(coefficients.b_previous[i]) / a_old[i];
					}
					a_old[i] = coefficients.a[i];
				}
				conv.DeactivateConvergedColumns(j);
				if (early_stop_alg) {
					end = CGEnd::kConverged;
					conv.ShrinkTridiagonals(Tdiags_device, Tsubdiags_device, j + 1);
					conv.LogDiagnostics(name);
					break;
				}
				// the columns that are still active are those that need a new search direction
				if (!UploadActiveColumns(device, conv, active) || !device.UpdateSearchDirection()) {
					return false;
				}
			}
			if (end == CGEnd::kMaxIterations) {
				conv.ShrinkTridiagonals(Tdiags_device, Tsubdiags_device, p);
				conv.LogDiagnostics(name);
			}
			if (!device.DownloadSolution(U.data())) {
				return false;
			}
			Tdiags = std::move(Tdiags_device);
			Tsubdiags = std::move(Tsubdiags_device);
			return true;
		}

		/*!
		* \brief Iterations of single-vector conjugate gradient algorithms for several right-hand sides on the device, whose operators
		*		have been uploaded: the systems are solved together in blocks of as many columns as fit into the memory of the device,
		*		every system with the checks and the stopping rule of the single-vector algorithm, and starting from 0
		* \param rhs Right-hand sides (n x at least num_columns)
		* \param num_columns Number of systems
		* \param[out] U Solutions in the first 'num_columns' columns (n x at least num_columns)
		* \param p Maximal number of iterations
		* \param conv_params Stopping rule
		* \param THRESHOLD_ZERO_RHS_CG Threshold for a right-hand side that is treated as 0
		* \param[out] NA_or_Inf Whether NA or Inf has occurred in a system
		* \param[out] converged Whether a system has met the stopping rule within p iterations
		* \param[out] steps Number of iterations of a system
		* \return False if the GPU has failed
		*/
		bool RunSeveralRHS(CGDevice& device,
			const den_mat_t& rhs,
			int num_columns,
			den_mat_t& U,
			int p,
			const CGConvergenceParams& conv_params,
			const double THRESHOLD_ZERO_RHS_CG,
			std::vector<bool>& NA_or_Inf,
			std::vector<bool>& converged,
			std::vector<int>& steps) {
			const int n = (int)rhs.rows();
			// with the memory that is free after the operators have been uploaded
			int max_columns = CGDevice::NumColumnsThatFit(n);
			if (max_columns == 0) {
				return false;
			}
			int first = 0;
			while (first < num_columns) {
				int t = std::min(max_columns, num_columns - first);
				// u = 0 and r = rhs. NumColumnsThatFit() does not include the buffers of the triangular solves of cuSPARSE, which
				//	are allocated here, so that the solve is started with half the columns if it cannot be started
				while (!device.Begin(t, rhs.data() + (int64_t)first * n, nullptr)) {
					if (t == 1) {
						return false;
					}
					t /= 2;
					max_columns = t;
				}
				// The checks of the right-hand sides of the single-vector algorithm. A column that is not iterated on keeps the solution 0
				std::vector<unsigned char> active(t, 1);
				vec_t rhs_norms(t);
				int num_active = 0;
				for (int i = 0; i < t; ++i) {
					const int col = first + i;
					const vec_t rhs_col = rhs.col(col);
					rhs_norms[i] = SafeNorm(rhs_col);
					bool NA_or_Inf_col = false;
					if (!RhsNeedsCG(rhs_col, rhs_norms[i], conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf_col)) {
						active[i] = 0;
					}
					NA_or_Inf[col] = NA_or_Inf_col;
					num_active += active[i];
				}
				// z = P^(-1) r, h = z
				if (!device.InitializeSearchDirection() || !device.SetActiveColumns(active.data())) {
					return false;
				}
				CGStepCoefficients coefficients;
				for (int j = 0; j < p && num_active > 0; ++j) {
					// u is not updated in a step with a non-positive h^T A h, as on the CPU
					if (!device.Step(true, coefficients)) {
						return false;
					}
					const int num_active_before = num_active;
					for (int i = 0; i < t; ++i) {
						if (!active[i]) {
							continue;
						}
						const int col = first + i;
						steps[col] = j + 1;
						const double h_A_h = coefficients.h_A_h[i];
						const double r_norm = std::sqrt(coefficients.r_sum_squares[i]);
						if (!(h_A_h > 0. && std::isfinite(h_A_h)) || std::isnan(r_norm) || std::isinf(r_norm)) {
							NA_or_Inf[col] = true;
							active[i] = 0;
							--num_active;
						}
						else if (conv_params.HasConverged(r_norm, rhs_norms[i])) {
							active[i] = 0;
							--num_active;
						}
					}
					if (num_active == 0) {
						break;
					}
					if (num_active < num_active_before && !device.SetActiveColumns(active.data())) {
						return false;
					}
					if (!device.UpdateSearchDirection()) {
						return false;
					}
				}
				for (int i = 0; i < t; ++i) {
					if (active[i]) {
						converged[first + i] = false;
					}
				}
				if (!device.DownloadSolution(U.data() + (int64_t)first * n)) {
					return false;
				}
				first += t;
			}
			return true;
		}
	}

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
		bool* cg_converged) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_one_rhs");
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		const double rhs_norm = SafeNorm(rhs);
		if (!RhsNeedsCG(rhs, rhs_norm, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf_found)) {
			u.setZero();
			ReportSteps(0, true, num_cg_steps, cg_converged);
			return true;
		}
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVecchiaOperators(device, diag_W, B_rm, B_t_D_inv_rm, factors_version, D_inv_plus_W_B_rm, preconditioner_version) ||
			!RunOneRHS(device, rhs, rhs_norm, u, initialize_to_zero, p, conv_params, num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf) {
			NA_or_Inf_found = true;
		}
		ReportSteps(num_steps, end != CGEnd::kMaxIterations, num_cg_steps, cg_converged);
		if (end == CGEnd::kMaxIterations) {
			Log::REDebug("CGVecchiaLaplaceVecGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large in a line search phase. Otherwise you might increase 'cg_max_num_it' ", p);
		}
		return attempt.Completed();
	} // end CGVecchiaLaplaceVecGPU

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
		std::vector<bool>& cg_converged) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_several_rhs");
		const int n = (int)B_rm.rows();
		CHECK(rhs.rows() == n && U.rows() == n && num_columns <= rhs.cols() && num_columns <= U.cols());
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		std::vector<bool> NA_or_Inf(num_columns, false);
		std::vector<bool> converged(num_columns, true);
		std::vector<int> steps(num_columns, 0);
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		if (!UploadVecchiaOperators(device, diag_W, B_rm, B_t_D_inv_rm, factors_version, D_inv_plus_W_B_rm, preconditioner_version) ||
			!RunSeveralRHS(device, rhs, num_columns, U, p, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf, converged, steps)) {
			return false;
		}
		NA_or_Inf_found = NA_or_Inf;
		num_cg_steps = steps;
		cg_converged = converged;
		if (std::find(converged.begin(), converged.end(), false) != converged.end()) {
			Log::REDebug("CGVecchiaLaplaceVecsGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i) "
				"for some right-hand sides. You might increase 'cg_max_num_it' ", p);
		}
		return attempt.Completed();
	} // end CGVecchiaLaplaceVecsGPU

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
		bool* cg_converged) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kSLQ);
		if (t > CGDevice::MaxColumns()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_tridiag");
		CHECK(rhs.rows() == num_data && rhs.cols() == t && U.rows() == num_data && U.cols() == t);
		p = std::min(p, (int)num_data);
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs, /*for_lanczos=*/true);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVecchiaOperators(device, diag_W, B_rm, B_t_D_inv_rm, factors_version, D_inv_plus_W_B_rm, preconditioner_version) ||
			!RunTridiag(device, rhs, conv, Tdiags, Tsubdiags, U, p, "CGTridiagVecchiaLaplaceGPU", num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf || conv.HasUnmetTolerance()) {
			NA_or_Inf_found = true;
		}
		// as on the CPU: a run that has stopped because of NA or Inf counts as converged, since it is reported as NA or Inf
		ReportSteps(num_steps, end == CGEnd::kNAOrInf || (end == CGEnd::kConverged && !conv.HasUnmetTolerance()), num_cg_steps, cg_converged);
		if (end == CGEnd::kMaxIterations) {
			Log::REDebug("CGTridiagVecchiaLaplaceGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it_tridiag' ", p);
		}
		return attempt.Completed();
	} // end CGTridiagVecchiaLaplaceGPU

	bool FITCProductGPU(CGDevice& device,
		const den_mat_t& A,
		int64_t A_version,
		const vec_t& d,
		const den_mat_t* X,
		den_mat_t& C) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_fitc_products");
		const int n = (int)A.rows();
		const int k = (int)A.cols();
		CHECK(d.size() == n);
		int m = k;
		const double* X_data = nullptr;
		if (X != nullptr) {
			CHECK(X->rows() == n);
			m = (int)X->cols();
			X_data = X->data();
		}
		C.resize(m, k);
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		return device.FITCProduct(n, A.data(), k, A_version, d.data(), X_data, m, C.data()) && attempt.Completed();
	} // end FITCProductGPU

	bool VIFDUGramGPU(CGDevice& device,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		int64_t operator_version,
		const vec_t& D_inv,
		const vec_t& s,
		den_mat_t& G) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_vifdu_gram");
		CHECK(D_inv.size() == B_rm.rows() && s.size() == B_rm.rows());
		const int k = (int)cross_cov.cols();
		G.resize(k, k);
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		return UploadVIFPrecisionOperator(device, B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, chol_fact_sigma_woodbury, operator_version) &&
			device.VIFDUGram(D_inv.data(), s.data(), G.data()) && attempt.Completed();
	} // end VIFDUGramGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_one_rhs");
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		const double rhs_norm = SafeNorm(rhs);
		if (!RhsNeedsCG(rhs, rhs_norm, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf_found)) {
			u.setZero();
			return true;
		}
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVIFOperators(device, diag_W_inv, D_inv_B_rm, B_rm, chol_ip_cross_cov, operator_version,
			chol_fact_sigma_woodbury_preconditioner, cross_cov_preconditioner, cross_cov_preconditioner_version, FITC_W_inv,
			preconditioner_version) ||
			!RunOneRHS(device, rhs, rhs_norm, u, initialize_to_zero, p, conv_params, num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf) {
			NA_or_Inf_found = true;
		}
		if (end == CGEnd::kMaxIterations && !run_in_parallel_do_not_report_non_convergence) {
			Log::REDebug("CGVIFLaplaceSigmaPlusWinvVecGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it'.", p);
		}
		return attempt.Completed();
	} // end CGVIFLaplaceSigmaPlusWinvVecGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_several_rhs");
		const int n = (int)B_rm.rows();
		CHECK(rhs.rows() == n && U.rows() == n && num_columns <= rhs.cols() && num_columns <= U.cols());
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		std::vector<bool> NA_or_Inf(num_columns, false);
		std::vector<bool> converged(num_columns, true);
		std::vector<int> steps(num_columns, 0);
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		if (!UploadVIFOperators(device, diag_W_inv, D_inv_B_rm, B_rm, chol_ip_cross_cov, operator_version,
			chol_fact_sigma_woodbury_preconditioner, cross_cov_preconditioner, cross_cov_preconditioner_version, FITC_W_inv,
			preconditioner_version) ||
			!RunSeveralRHS(device, rhs, num_columns, U, p, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf, converged, steps)) {
			return false;
		}
		NA_or_Inf_found = NA_or_Inf;
		if (!run_in_parallel_do_not_report_non_convergence && std::find(converged.begin(), converged.end(), false) != converged.end()) {
			Log::REDebug("CGVIFLaplaceSigmaPlusWinvVecsGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i) "
				"for some right-hand sides. This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it'.", p);
		}
		return attempt.Completed();
	} // end CGVIFLaplaceSigmaPlusWinvVecsGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kSLQ);
		if (t > CGDevice::MaxColumns()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_tridiag");
		CHECK(rhs.rows() == num_data && rhs.cols() == t && U.rows() == num_data && U.cols() == t);
		p = std::min(p, (int)num_data);
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs, /*for_lanczos=*/true);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVIFOperators(device, diag_W_inv, D_inv_B_rm, B_rm, chol_ip_cross_cov, operator_version,
			chol_fact_sigma_woodbury_preconditioner, cross_cov_preconditioner, cross_cov_preconditioner_version, FITC_W_inv,
			preconditioner_version) ||
			!RunTridiag(device, rhs, conv, Tdiags, Tsubdiags, U, p, "CGTridiagVIFLaplaceSigmaPlusWinvGPU", num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf || conv.HasUnmetTolerance()) {
			NA_or_Inf_found = true;
		}
		if (end == CGEnd::kMaxIterations) {
			Log::REDebug("CGTridiagVIFLaplaceSigmaPlusWinvGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it_tridiag'.", p);
		}
		return attempt.Completed();
	} // end CGTridiagVIFLaplaceSigmaPlusWinvGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_one_rhs");
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		const double rhs_norm = SafeNorm(rhs);
		if (!RhsNeedsCG(rhs, rhs_norm, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf_found)) {
			u.setZero();
			return true;
		}
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVIFPrecisionOperators(device, diag_W, B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, chol_fact_sigma_woodbury, operator_version,
			W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, cg_preconditioner_type) ||
			!RunOneRHS(device, rhs, rhs_norm, u, initialize_to_zero, p, conv_params, num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf) {
			NA_or_Inf_found = true;
		}
		if (end == CGEnd::kMaxIterations && !run_in_parallel_do_not_report_non_convergence) {
			Log::REDebug("CGFVIFLaplaceVecGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it'.", p);
		}
		return attempt.Completed();
	} // end CGFVIFLaplaceVecGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_several_rhs");
		const int n = (int)B_rm.rows();
		CHECK(rhs.rows() == n && U.rows() == n && num_columns <= rhs.cols() && num_columns <= U.cols());
		p = std::min(p, (int)B_rm.cols());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		std::vector<bool> NA_or_Inf(num_columns, false);
		std::vector<bool> converged(num_columns, true);
		std::vector<int> steps(num_columns, 0);
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		if (!UploadVIFPrecisionOperators(device, diag_W, B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, chol_fact_sigma_woodbury, operator_version,
			W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, cg_preconditioner_type) ||
			!RunSeveralRHS(device, rhs, num_columns, U, p, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf, converged, steps)) {
			return false;
		}
		NA_or_Inf_found = NA_or_Inf;
		if (!run_in_parallel_do_not_report_non_convergence && std::find(converged.begin(), converged.end(), false) != converged.end()) {
			Log::REDebug("CGFVIFLaplaceVecsGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i) "
				"for some right-hand sides. This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it'.", p);
		}
		return attempt.Completed();
	} // end CGFVIFLaplaceVecsGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kSLQ);
		if (t > CGDevice::MaxColumns()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_tridiag");
		CHECK(rhs.rows() == num_data && rhs.cols() == t && U.rows() == num_data && U.cols() == t);
		p = std::min(p, (int)num_data);
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs, /*for_lanczos=*/true);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadVIFPrecisionOperators(device, diag_W, B_rm, B_t_D_inv_rm, D_inv_B_rm, cross_cov, chol_fact_sigma_woodbury, operator_version,
			W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, cg_preconditioner_type) ||
			!RunTridiag(device, rhs, conv, Tdiags, Tsubdiags, U, p, "CGTridiagVIFLaplaceGPU", num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf || conv.HasUnmetTolerance()) {
			NA_or_Inf_found = true;
		}
		if (end == CGEnd::kMaxIterations) {
			Log::REDebug("CGTridiagVIFLaplaceGPU: Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise increase 'cg_max_num_it_tridiag'.", p);
		}
		return attempt.Completed();
	} // end CGTridiagVIFLaplaceGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_one_rhs");
		p = std::min(p, (int)rhs.size());
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		const double rhs_norm = SafeNorm(rhs);
		if (!RhsNeedsCG(rhs, rhs_norm, conv_params, THRESHOLD_ZERO_RHS_CG, NA_or_Inf_found)) {
			u.setZero();
			num_cg_steps = 0;
			return true;
		}
		GPUOperationAttempt attempt(GPUOperation::kCG);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadRandomEffectsOperators(device, SigmaI_plus_ZtWZ_rm, version, cg_preconditioner_type, L_SigmaI_plus_ZtWZ_rm,
			P_SSOR_L_D_sqrt_inv_rm, SigmaI_plus_ZtWZ_inv_diag) ||
			!RunOneRHS(device, rhs, rhs_norm, u, initialize_to_zero, p, conv_params, num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf) {
			NA_or_Inf_found = true;
		}
		num_cg_steps = num_steps;
		if (end == CGEnd::kMaxIterations && !run_in_parallel_do_not_report_non_convergence) {
			Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it' ", p);
		}
		return attempt.Completed();
	} // end CGRandomEffectsVecGPU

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
		const CGConvergenceParams& convergence_params) {
		if (omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kSLQ);
		if (t > CGDevice::MaxColumns()) {
			return false;
		}
		GPB_PHASE_TIMER("gpu_cg_tridiag");
		CHECK(rhs.rows() == num_REs && rhs.cols() == t && U.rows() == num_REs && U.cols() == t);
		p = std::min(p, (int)num_REs);
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs, /*for_lanczos=*/true);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		DeviceSolveScope solve_scope(device);
		int num_steps = 0;
		CGEnd end = CGEnd::kConverged;
		if (!UploadRandomEffectsOperators(device, SigmaI_plus_ZtWZ_rm, version, cg_preconditioner_type, L_SigmaI_plus_ZtWZ_rm,
			P_SSOR_L_D_sqrt_inv_rm, SigmaI_plus_ZtWZ_inv_diag) ||
			!RunTridiag(device, rhs, conv, Tdiags, Tsubdiags, U, p, "CGTridiagRandomEffectsGPU", num_steps, end)) {
			return false;
		}
		if (end == CGEnd::kNAOrInf || conv.HasUnmetTolerance()) {
			NA_or_Inf_found = true;
		}
		// as on the CPU: the iterations that have been completed
		num_cg_steps = (end == CGEnd::kNAOrInf) ? num_steps - 1 : num_steps;
		if (end == CGEnd::kMaxIterations) {
			Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
				"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it_tridiag' ", p);
		}
		return attempt.Completed();
	} // end CGTridiagRandomEffectsGPU

}  // namespace GPBoost

#endif  // USE_CUDA_GP
