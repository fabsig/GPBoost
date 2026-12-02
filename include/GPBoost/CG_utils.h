/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2022 - 2025 Tim Gyger, Pascal Kuendig, and Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CG_UTILS_
#define GPB_CG_UTILS_

#include <GPBoost/type_defs.h>
#include <GPBoost/re_comp.h>
#include <GPBoost/phase_timer.h>

#include <LightGBM/utils/log.h>
#include <chrono>
#include <thread> //temp

using LightGBM::Log;

namespace GPBoost {
	/*! \brief Stopping parameters shared by all CG implementations. The defaults reproduce the historic absolute-residual rule */
	struct CGConvergenceParams {
		CGConvergenceParams(double delta = 1e-2)
			: criterion("absolute"), delta_conv(delta), rel_tol(1e-6), abs_tol(1e-8), multi_rhs_convergence("average") {}
		/*! \brief "absolute" (||r||_2 < delta_conv) or "relative" (||r||_2 <= max(abs_tol, rel_tol * ||b||_2)) */
		string_t criterion;
		/*! \brief Tolerance of the "absolute" criterion */
		double delta_conv;
		/*! \brief Relative tolerance of the "relative" criterion */
		double rel_tol;
		/*! \brief Absolute floor of the "relative" criterion. Makes the rule robust for zero and very small right-hand sides.
		*		  Independent of 'delta_conv', so that the two criteria can be varied separately */
		double abs_tol;
		/*! \brief Aggregation over the columns of a multi-rhs system: "average", "max" or "per_rhs" */
		string_t multi_rhs_convergence;
		bool IsRelative() const {
			return criterion == "relative";
		}
		bool IsPerRHS() const {
			return multi_rhs_convergence == "per_rhs";
		}
		bool IsAverage() const {
			return multi_rhs_convergence == "average";
		}
		/*! \brief Tolerance for a right-hand side with L2 norm 'rhs_norm' */
		double Tolerance(const double rhs_norm) const {
			return IsRelative() ? std::max(abs_tol, rel_tol * rhs_norm) : delta_conv;
		}
		/*! \brief Convergence check for a single residual. The "absolute" rule keeps the historic strict inequality */
		bool HasConverged(const double r_norm, const double rhs_norm) const {
			return IsRelative() ? (r_norm <= Tolerance(rhs_norm)) : (r_norm < delta_conv);
		}
		/*!
		* \brief True if returning the zero vector already satisfies the stopping rule for this rhs, so that
		*		 the system does not need to be solved at all. Note that the residual of the zero solution is
		*		 the rhs itself, which is why this is 'HasConverged' evaluated at ||b||_2
		*/
		bool ZeroSolutionIsAccurateEnough(const double rhs_norm) const {
			return std::isfinite(rhs_norm) && HasConverged(rhs_norm, rhs_norm);
		}
		/*!
		* \brief True if the rhs is so small that the conjugate gradient recursion cannot be started at all:
		*		 the step size a = (r^T z) / (h^T A h) would be 0/0 and produce a NaN.
		*		 A rhs containing NaN or Inf is deliberately not degenerate: it has to be reported rather than
		*		 silently answered with a zero solution
		*/
		static bool RhsIsDegenerate(const double rhs_norm) {
			return std::isfinite(rhs_norm) && rhs_norm <= THRESHOLD_DEGENERATE_RHS;
		}
		/*! \brief Below this L2 norm a rhs is treated as exactly zero, see 'RhsIsDegenerate' */
		static const double THRESHOLD_DEGENERATE_RHS;
	};

	/*! \brief Number of runs of a conjugate gradient algorithm, how many of them reached the maximal number of iterations, and their total number of iterations */
	struct CGStatistics {
		int num_runs = 0;
		int num_runs_not_converged = 0;
		int num_runs_NA_or_Inf = 0;
		double num_steps = 0.;
		/*!
		* \brief Add a run
		* \param steps Number of iterations of the run
		* \param not_converged True if the run has not converged
		* \param NA_or_Inf True if NA or Inf has occurred in the run
		*/
		void Add(int steps, bool not_converged, bool NA_or_Inf) {
			++num_runs;
			num_steps += steps;
			if (not_converged) {
				++num_runs_not_converged;
			}
			if (NA_or_Inf) {
				++num_runs_NA_or_Inf;
			}
		}
		void Add(const CGStatistics& other) {
			num_runs += other.num_runs;
			num_runs_not_converged += other.num_runs_not_converged;
			num_runs_NA_or_Inf += other.num_runs_NA_or_Inf;
			num_steps += other.num_steps;
		}
		void Subtract(const CGStatistics& other) {
			num_runs -= other.num_runs;
			num_runs_not_converged -= other.num_runs_not_converged;
			num_runs_NA_or_Inf -= other.num_runs_NA_or_Inf;
			num_steps -= other.num_steps;
		}
		double MeanSteps() const {
			return num_runs > 0 ? num_steps / num_runs : 0.;
		}
	};

	/*!
	* \brief L2 norm that also works when the plain norm is not usable. Eigen computes it from the sum of
	*		 squares, which overflows to Inf for very large entries and underflows to 0 for very small ones.
	*		 Only in those two cases the slower but robust 'stableNorm' is used
	* \param v Vector or matrix column
	* \return The L2 norm of 'v'
	*/
	template <class T_vec>
	inline double SafeNorm(const T_vec& v) {
		const double norm = v.norm();
		if (std::isfinite(norm) && (norm > 0. || v.isZero(0))) {
			return norm;
		}
		return v.stableNorm();
	}

	/*!
	* \brief L2 norms of the columns of 'M', see 'SafeNorm'
	* \param M Matrix
	* \return Vector with the norm of every column of 'M'
	*/
	inline vec_t SafeColwiseNorm(const den_mat_t& M) {
		vec_t norms = M.colwise().norm();
		for (int i = 0; i < (int)M.cols(); ++i) {
			if (!(std::isfinite(norms[i]) && (norms[i] > 0. || M.col(i).isZero(0)))) {
				norms[i] = M.col(i).stableNorm();
			}
		}
		return norms;
	}

	/*!
	* \brief Copy the given columns of 'M' into a compact matrix. Lets a preconditioner that is most efficient
	*		 as a matrix-matrix operation be applied to the columns that are still being iterated on only
	* \param M Matrix to read from
	* \param cols Indices of the columns to copy
	* \return Matrix with 'cols.size()' columns
	*/
	inline den_mat_t GatherColumns(const den_mat_t& M,
		const std::vector<int>& cols) {
		den_mat_t compact(M.rows(), (Eigen::Index)cols.size());
#pragma omp parallel for schedule(static)
		for (int k = 0; k < (int)cols.size(); ++k) {
			compact.col(k) = M.col(cols[k]);
		}
		return compact;
	}

	/*!
	* \brief Inverse of GatherColumns(): write a compact matrix back to the given columns of 'M'
	* \param compact Matrix with 'cols.size()' columns
	* \param cols Indices of the columns to write to
	* \param[out] M Matrix to write to
	*/
	inline void ScatterColumns(const den_mat_t& compact,
		const std::vector<int>& cols,
		den_mat_t& M) {
#pragma omp parallel for schedule(static)
		for (int k = 0; k < (int)cols.size(); ++k) {
			M.col(cols[k]) = compact.col(k);
		}
	}

	/*!
	* \brief Bookkeeping for the stopping rules of the multi-rhs CG / Lanczos implementations.
	*		 Tracks per-column residual norms, which columns are still being iterated on, and how many
	*		 iterations each column received, and shrinks the Lanczos tridiagonalizations accordingly.
	*		 The combination "absolute" + "average" evaluates the historic rule verbatim.
	*/
	class CGMultiRHSConvergence {
	public:
		/*!
		* \brief Constructor
		* \param params Stopping rule and tolerances
		* \param rhs The right-hand sides of the linear system
		* \param for_lanczos True when the caller also builds Lanczos tridiagonalizations for a stochastic
		*		 quadrature. Such a rhs is a probe vector of an estimator that averages over all columns, so a
		*		 column must not be dropped just because the zero vector happens to satisfy the solver tolerance:
		*		 it still carries information about the matrix function and receives at least one Lanczos step.
		*		 Only a degenerate rhs, for which the recursion cannot be started at all, is skipped
		*/
		CGMultiRHSConvergence(const CGConvergenceParams& params,
			const den_mat_t& rhs,
			const bool for_lanczos = false)
			: params_(params), t_((int)rhs.cols()), active_((size_t)rhs.cols(), true),
			converged_now_((size_t)rhs.cols(), false), num_it_((size_t)rhs.cols(), 0) {
			rhs_norms_ = SafeColwiseNorm(rhs);
			r_norms_ = rhs_norms_;
			for (int i = 0; i < t_; ++i) {
				if (!std::isfinite(rhs_norms_[i])) {
					//has to be reported by the caller, it must not be mistaken for a negligible column
					has_unmet_tolerance_ = true;
					continue;
				}
				//a Lanczos probe is only dropped when the recursion cannot be started at all, see the
				//	constructor documentation. A plain solve is skipped as soon as the zero vector is
				//	accurate enough, which is the whole point of the relative rule.
				//	"absolute" together with "average" is excluded: there the block average alone decides
				//	when to stop, and skipping a column by its own norm would change that historic rule
				const bool skip_by_tolerance = !for_lanczos && !(!params_.IsRelative() && params_.IsAverage()) &&
					params_.ZeroSolutionIsAccurateEnough(rhs_norms_[i]);
				if (skip_by_tolerance) {
					active_[i] = false;
					needs_masking_ = true;
				}
				else if (CGConvergenceParams::RhsIsDegenerate(rhs_norms_[i])) {
					//too small to start the recursion. That is only a failure when the zero vector does
					//	not satisfy the requested tolerance either, which is not the case for a rhs that
					//	is far below an absolute tolerance
					active_[i] = false;
					needs_masking_ = true;
					if (!params_.ZeroSolutionIsAccurateEnough(rhs_norms_[i])) {
						has_unmet_tolerance_ = true;
					}
				}
			}
			RefreshColumnsNeedingUpdate();
		}
		/*!
		* \brief True if a rhs is not finite, or if a rhs or a residual is too small to continue the
		*		 recursion while the requested tolerance is not met. The caller has to report this as a failure
		*/
		bool HasUnmetTolerance() const {
			return has_unmet_tolerance_;
		}
		/*! \brief True if some columns are not iterated on anymore and the vectorized updates need to be masked */
		bool NeedsMasking() const {
			return needs_masking_;
		}
		/*! \brief True if column 'i' is still being iterated on */
		bool IsActive(const int i) const {
			return active_[i];
		}
		/*! \brief True if column 'i' still needs a preconditioner solve and a search-direction update */
		bool NeedsUpdate(const int i) const {
			return active_[i] && !converged_now_[i];
		}
		/*! \brief Mean residual norm of the last call to CheckConvergence() */
		double MeanResidualNorm() const {
			return mean_r_norm_;
		}
		/*!
		* \brief Indices of the columns for which NeedsUpdate() is true, i.e. those that still need a
		*		 preconditioner solve and a search-direction update. Lets a preconditioner that is most
		*		 efficient as a matrix-matrix operation gather them into a compact matrix instead of
		*		 working on all columns
		*/
		const std::vector<int>& ColumnsNeedingUpdate() const {
			return columns_needing_update_;
		}
		/*!
		* \brief Update the residual norms and evaluate the stopping rule
		* \param R Current residual matrix
		* \return True if the algorithm can stop
		*/
		bool CheckConvergence(const den_mat_t& R) {
			return CheckConvergenceGivenNorms(SafeColwiseNorm(R));
		}
		/*!
		* \brief Same as CheckConvergence() for the column norms of the residual matrix, which are computed where the residuals are (e.g., on the GPU)
		* \param r_norms L2 norms of the columns of the current residual matrix, as computed by SafeColwiseNorm()
		* \return True if the algorithm can stop
		*/
		bool CheckConvergenceGivenNorms(const vec_t& r_norms) {
			r_norms_ = r_norms;
			mean_r_norm_ = r_norms_.mean();
			std::fill(converged_now_.begin(), converged_now_.end(), false);
			if (std::isnan(mean_r_norm_) || std::isinf(mean_r_norm_)) {
				return false;
			}
			//A column whose residual has become too small to continue the recursion has to stop being
			//	updated under every aggregation rule, not just under "per_rhs". Otherwise its next step size
			//	a = (r^T z) / (h^T A h) is a 0/0, which turns that column, and through the aggregated norms
			//	the whole iteration, into NaNs. Being unable to continue is not the same as having
			//	converged, so a column that is frozen without meeting the tolerance is reported
			bool any_converged = false;
			for (int i = 0; i < t_; ++i) {
				if (active_[i] && CGConvergenceParams::RhsIsDegenerate(r_norms_[i])) {
					converged_now_[i] = true;
					needs_masking_ = true;
					any_converged = true;
					if (!params_.HasConverged(r_norms_[i], rhs_norms_[i])) {
						has_unmet_tolerance_ = true;
					}
				}
			}
			bool stop;
			if (params_.IsPerRHS()) {
				stop = true;
				for (int i = 0; i < t_; ++i) {
					if (!active_[i] || converged_now_[i]) {
						stop = stop && (!active_[i] || converged_now_[i]);
						continue;
					}
					converged_now_[i] = params_.HasConverged(r_norms_[i], rhs_norms_[i]);
					stop = stop && converged_now_[i];
					if (converged_now_[i]) {
						//from here on the updates must be masked: the search direction of a column that
						//	converged in this iteration is not updated anymore, and its preconditioned
						//	residual is not recomputed, so the vectorized updates would read stale values
						needs_masking_ = true;
						any_converged = true;
					}
				}
			}
			else if (params_.multi_rhs_convergence == "max") {
				stop = true;
				for (int i = 0; i < t_; ++i) {
					if (active_[i] && !params_.HasConverged(r_norms_[i], rhs_norms_[i])) {
						stop = false;
						break;
					}
				}
			}
			else if (!params_.IsRelative()) {
				//the historic rule. The mean is taken over the materialized column norms, which can differ
				//	in the last bit from the expression form that earlier versions used
				stop = mean_r_norm_ < params_.delta_conv;
			}
			else {
				double sum_scaled_r_norm = 0.;
				for (int i = 0; i < t_; ++i) {
					sum_scaled_r_norm += r_norms_[i] / params_.Tolerance(rhs_norms_[i]);
				}
				stop = sum_scaled_r_norm <= (double)t_;
			}
			if (any_converged) {
				RefreshColumnsNeedingUpdate();
			}
			return stop;
		}
		/*! \brief Stop iterating on the columns that converged in the current iteration ("per_rhs" rule) */
		void DeactivateConvergedColumns(const int j) {
			for (int i = 0; i < t_; ++i) {
				if (converged_now_[i]) {
					active_[i] = false;
					num_it_[i] = j + 1;
					needs_masking_ = true;
				}
			}
		}
		/*!
		* \brief Record the number of iterations that the columns which are still active received.
		*		 Must be called on every exit path, otherwise the diagnostics are incomplete
		* \param num_it Number of iterations that were carried out
		*/
		void FinalizeIterations(const int num_it) {
			for (int i = 0; i < t_; ++i) {
				if (active_[i]) {
					num_it_[i] = num_it;
				}
			}
		}
		/*!
		* \brief Shrink the Lanczos tridiagonalizations to the number of iterations that were actually carried out for every rhs
		* \param[out] Tdiags Diagonals of the tridiagonalizations
		* \param[out] Tsubdiags Subdiagonals of the tridiagonalizations
		* \param num_it Number of iterations carried out for the columns that are still active
		*/
		void ShrinkTridiagonals(std::vector<vec_t>& Tdiags,
			std::vector<vec_t>& Tsubdiags,
			const int num_it) {
			FinalizeIterations(num_it);
			for (int i = 0; i < t_; ++i) {
				const int it = num_it_[i];
				Tdiags[i].conservativeResize(it, 1);
				Tsubdiags[i].conservativeResize(it > 0 ? (it - 1) : 0, 1);
			}
		}
		/*! \brief Number of iterations that every rhs received */
		const std::vector<int>& IterationsPerRHS() const {
			return num_it_;
		}
		/*! \brief Final L2 norm of the residual of every rhs */
		const vec_t& ResidualNormsPerRHS() const {
			return r_norms_;
		}
		/*! \brief Final residual of every rhs scaled by its own tolerance, i.e. q_j = ||r_j||_2 / tol_j */
		vec_t ScaledResidualNormsPerRHS() const {
			vec_t scaled(t_);
			for (int i = 0; i < t_; ++i) {
				scaled[i] = r_norms_[i] / params_.Tolerance(rhs_norms_[i]);
			}
			return scaled;
		}
		/*! \brief Report iterations and residuals per rhs. Only emitted at the debug log level, i.e., never printed unconditionally */
		void LogDiagnostics(const char* caller) const;
	private:
		/*! \brief Rebuild the compact list of the columns for which NeedsUpdate() is true */
		void RefreshColumnsNeedingUpdate() {
			columns_needing_update_.clear();
			columns_needing_update_.reserve((size_t)t_);
			for (int i = 0; i < t_; ++i) {
				if (NeedsUpdate(i)) {
					columns_needing_update_.push_back(i);
				}
			}
		}
		const CGConvergenceParams& params_;
		int t_;
		std::vector<bool> active_;
		std::vector<bool> converged_now_;
		std::vector<int> num_it_;
		std::vector<int> columns_needing_update_;
		vec_t rhs_norms_;
		vec_t r_norms_;
		double mean_r_norm_ = 0.;
		bool needs_masking_ = false;
		bool has_unmet_tolerance_ = false;
	};

	// Updates of the n x t blocks of the conjugate gradient algorithms with several right-hand sides. They work on every column
	//	separately and in parallel over the columns, so the results do not depend on the number of threads

	/*! \brief Inner products of the columns of R and Z, i.e., the diagonal of R^T Z */
	inline vec_t ColumnwiseInnerProducts(const den_mat_t& R,
		const den_mat_t& Z) {
		vec_t inner_products(R.cols());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)R.cols(); ++i) {
			inner_products[i] = R.col(i).dot(Z.col(i));
		}
		return inner_products;
	}

	/*!
	* \brief Step along the search directions: a = (R^T Z) / (H^T V), U += H diag(a), and R -= V diag(a) for the columns that are
	*		still being iterated on, and a = 0 for the others
	* \param conv Stopping rule
	* \param r_z Inner products of the columns of R and of the preconditioned residuals Z
	* \param H Search directions
	* \param V A H
	* \param[out] a Step sizes
	* \param[in,out] U Solutions
	* \param[in,out] R Residuals
	*/
	inline void UpdateSolutionAndResidual(const CGMultiRHSConvergence& conv,
		const vec_t& r_z,
		const den_mat_t& H,
		const den_mat_t& V,
		vec_t& a,
		den_mat_t& U,
		den_mat_t& R) {
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)a.size(); ++i) {
			if (!conv.IsActive(i)) {
				a[i] = 0.;
				continue;
			}
			a[i] = r_z[i] / H.col(i).dot(V.col(i));
			U.col(i) += a[i] * H.col(i);
			R.col(i) -= a[i] * V.col(i);
		}
	}

	/*!
	* \brief New search directions H = Z + H diag(b) with b = (R^T Z) / (R_old^T Z_old) for the columns that still need an update,
	*		and b = 0 for the others
	* \param conv Stopping rule
	* \param R Residuals
	* \param Z Preconditioned residuals
	* \param[out] b Coefficients of the previous search directions
	* \param[in,out] r_z Inner products of the columns of the residuals and the preconditioned residuals of the previous iteration
	*		(R_old^T Z_old) on input, of R and Z on output
	* \param[in,out] H Search directions
	*/
	inline void UpdateSearchDirection(const CGMultiRHSConvergence& conv,
		const den_mat_t& R,
		const den_mat_t& Z,
		vec_t& b,
		vec_t& r_z,
		den_mat_t& H) {
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)b.size(); ++i) {
			if (!conv.NeedsUpdate(i)) {
				b[i] = 0.;
				continue;
			}
			const double r_z_new = R.col(i).dot(Z.col(i));
			b[i] = r_z_new / r_z[i];
			r_z[i] = r_z_new;
			H.col(i) = Z.col(i) + b[i] * H.col(i);
		}
	}

	/*!
	* \brief Preconditioned conjugate gradient descent to solve A u = rhs when rhs is a vector
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn, a Vecchia approximation for Sigma^-1,
	*		 Sigma^-1 = B^T D^-1 B, is given, and W is a diagonal matrix, optionally plus a sparse matrix without diagonal
	*		 ('off_diag_W_rm'). The preconditioners only use the diagonal of W.
	*		 "Sigma_inv_plus_BtWB" (P = B^T (D^-1 + W) B)  or "zero_infill_incomplete_cholesky" (P = L^T L) is used as preconditioner.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^(-1) B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param initialize_to_zero If true, u is set to zero at the beginning of the algorithm (cold-start)
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param D_inv_plus_W_B_rm Row-major matrix that contains the product (D^(-1) + W) B used for the preconditioner "Sigma_inv_plus_BtWB".
	* \param L_SigmaI_plus_W_rm Row-major matrix that contains sparse cholesky factor L of matrix L^T L =  B^T D^(-1) B + W used for the preconditioner "zero_infill_incomplete_cholesky".
	* \param run_in_parallel_do_not_report_non_convergence If true, potential non-convergence is not reported since running this in parallel can lead to crashes
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	* \param off_diag_W_rm Off-diagonal part of W as a symmetric row-major matrix with a zero diagonal, or nullptr if W is diagonal
	* \param[out] num_cg_steps If not nullptr, the number of conjugate gradient steps that have been carried out
	* \param[out] cg_converged If not nullptr, false if the maximal number of iterations has been reached without convergence (NA or Inf is reported in 'NA_or_Inf_found')
	*/
	void CGVecchiaLaplaceVec(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t cg_preconditioner_type,
		const sp_mat_rm_t& D_inv_plus_W_B_rm,
		const sp_mat_rm_t& L_SigmaI_plus_W_rm,
		bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params = CGConvergenceParams(),
		const sp_mat_rm_t* off_diag_W_rm = nullptr,
		int* num_cg_steps = nullptr,
		bool* cg_converged = nullptr);

	/*!
	* \brief Preconditioned conjugate gradient descent in combination with the Lanczos algorithm.
	*		 A linear system A U = rhs is solved, where the rhs is a matrix of dimension nxt of t random column-vectors and
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn.
	*		 "Sigma_inv_plus_BtWB" (P = B^T (D^-1 + W) B)  or "zero_infill_incomplete_cholesky" (P = L^T L) is used as preconditioner.
	*		 Further, a Vecchia approximation for Sigma^-1 = B^T D^-1 B is given, and W is a diagonal matrix.
	*		 The function returns t approximative tridiagonalizations T of the symmetric matrix P^(-0.5) A P^(-0.5) = Q T Q^T in vector form (diagonal + subdiagonal of T)
	*		 and an approximative solution of the linear system.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param rhs Matrix of dimension nxt that contains random vectors z_1, ..., z_t with Cov(z_i) = P
	* \param[out] Tdiags The diagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] Tsubdiags The subdiagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct nxt dimensions)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param num_data n-Dimension of the linear system
	* \param t t-Dimension of the linear system
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param D_inv_plus_W_B_rm Row-major matrix that contains the product (D^(-1) + W) B used for the preconditioner "Sigma_inv_plus_BtWB".
	* \param L_SigmaI_plus_W_rm Row-major matrix that contains sparse cholesky factor L of matrix L^T L =  B^T D^(-1) B + W used for the preconditioner "zero_infill_incomplete_cholesky".
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	* \param[out] num_cg_steps If not nullptr, the number of conjugate gradient steps that have been carried out
	* \param[out] cg_converged If not nullptr, false if the maximal number of iterations has been reached without convergence (NA or Inf is reported in 'NA_or_Inf_found')
	*/
	void CGTridiagVecchiaLaplace(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const sp_mat_rm_t& D_inv_plus_W_B_rm,
		const sp_mat_rm_t& L_SigmaI_plus_W_rm,
		const CGConvergenceParams& convergence_params = CGConvergenceParams(),
		int* num_cg_steps = nullptr,
		bool* cg_converged = nullptr);

	/*!
	* \brief Version of CGVecchiaLaplaceVec() that solves (Sigma^-1 + W) u = rhs by u = W^(-1) (W^(-1) + Sigma)^(-1) Sigma rhs where the preconditioned conjugate
	*		 gradient descent algorithm is used to approximately solve for (W^(-1) + Sigma)^(-1) Sigma rhs.
	*        P = (W^(-1) + Sigma_L_k Sigma_L_k^T) is used as preconditioner where Sigma_L_k results from a rank(Sigma_L_k) = k (k << n)
	*		 pivoted Cholseky decomposition of the nonapproximated covariance matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
	* \param D_inv_B_rm Row-major matrix that contains the product D^-1 B. Outsourced in order to reduce the overhead of the function.
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param initialize_to_zero If true, u is set to zero at the beginning of the algorithm (cold-start)
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used
	* \param chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia Cholesky factor E of matrix EE^T = (I_k + Sigma_L_k^T W^(-1) Sigma_L_k)
	* \param Sigma_L_k Matrix of dimension nxk: Pivoted Cholseky decomposition of the nonapproximated covariance matrix, generated in re_model_template.h
	* \param chol_fact_woodbury_preconditioner Cholesky factor of Matrix C_m + C_mn*D^(-1)*C_nm
	* \param cross_cov Cross-covariance between inducing points and observations
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_s
	* \param B_vecchia_pc B for the Vecchia preconditioner
	* \param D_inv_vecchia_pc D^(-1) for the Vecchia preconditioner
	* \param run_in_parallel_do_not_report_non_convergence If true, potential non-convergence is not reported since running this in parallel can lead to crashes
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	* \param[out] num_cg_steps If not nullptr, the number of conjugate gradient steps that have been carried out
	* \param[out] cg_converged If not nullptr, false if the maximal number of iterations has been reached without convergence (NA or Inf is reported in 'NA_or_Inf_found')
	*/
	void CGVecchiaLaplace_Version_SigmaPlusWinvVec(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t cg_preconditioner_type,
		const chol_den_mat_t& chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia,
		const den_mat_t& Sigma_L_k,
		const chol_den_mat_t& chol_fact_woodbury_preconditioner,
		const den_mat_t* cross_cov,
		const vec_t& diagonal_approx_inv_preconditioner,
		const sp_mat_rm_t& B_vecchia_pc,
		const sp_mat_t& D_inv_vecchia_pc,
		bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params = CGConvergenceParams(),
		int* num_cg_steps = nullptr,
		bool* cg_converged = nullptr);

	/*!
	* \brief Version of CGTridiagVecchiaLaplace() where A = (W^(-1) + Sigma).
	*		 The linear system is solved with P = (W^(-1) + Sigma_L_k Sigma_L_k^T) as preconditioner, where Sigma_L_k results from a
	*        rank(Sigma_L_k) = k (k << n) pivoted Cholseky decomposition of the nonapproximated covariance matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
	* \param D_inv_B_rm Row-major matrix that contains the product D^-1 B. Outsourced in order to reduce the overhead of the function.
	* \param rhs Matrix of dimension nxt that contains random vectors z_1, ..., z_t with Cov(z_i) = P
	* \param[out] Tdiags The diagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] Tsubdiags The subdiagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct nxt dimensions)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param num_data n-Dimension of the linear system
	* \param t t-Dimension of the linear system
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param cg_preconditioner_type Type of preconditioner used
	* \param chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia Cholesky factor E of matrix EE^T = (I_k + Sigma_L_k^T W^(-1) Sigma_L_k)
	* \param Sigma_L_k Matrix of dimension nxk: Pivoted Cholseky decomposition of the nonapproximated covariance matrix, generated in re_model_template.h
	* \param chol_fact_woodbury_preconditioner Cholesky factor of Matrix C_m + C_mn*D^(-1)*C_nm
	* \param cross_cov Cross-covariance between inducing points and observations
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_
	* \param B_vecchia_pc B for the Vecchia preconditioner
	* \param D_inv_vecchia_pc D^(-1) for the Vecchia preconditioner
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	* \param[out] num_cg_steps If not nullptr, the number of conjugate gradient steps that have been carried out
	* \param[out] cg_converged If not nullptr, false if the maximal number of iterations has been reached without convergence (NA or Inf is reported in 'NA_or_Inf_found')
	*/
	void CGTridiagVecchiaLaplace_Version_SigmaPlusWinv(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& D_inv_B_rm,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const chol_den_mat_t& chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia,
		const den_mat_t& Sigma_L_k,
		const chol_den_mat_t& chol_fact_woodbury_preconditioner,
		const den_mat_t* cross_cov,
		const vec_t& diagonal_approx_inv_preconditioner,
		const sp_mat_rm_t& B_vecchia_pc,
		const sp_mat_t& D_inv_vecchia_pc,
		const CGConvergenceParams& convergence_params = CGConvergenceParams(),
		int* num_cg_steps = nullptr,
		bool* cg_converged = nullptr);

	/*!
	* \brief Preconditioned conjugate gradient descent to solve A u = rhs when rhs is a vector
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn, a Full-scale-Vecchia approximation for Sigma^-1,
	*		 Sigma^-1, is given, and W is a diagonal matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^(-1) B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
	* \param cross_cov Cross-covariance matrix between inducing points and all data points
	* \param chol_fact_sigma_woodbury_woodbury Cholesky factor of 'sigma_ip - sigma_cross_cov_T * B_t * D_inv * B * (W + D_inv)^-1 * B * D_inv * B * sigma_cross_cov'
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param initialize_to_zero If true, u is set to zero at the beginning of the algorithm (cold-start)
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param run_in_parallel_do_not_report_non_convergence If true, potential non-convergence is not reported since running this in parallel can lead to crashes
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	void CGFVIFLaplaceVec(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t* cross_cov,
		const vec_t& W_D_inv_inv,
		const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t cg_preconditioner_type,
		bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params = CGConvergenceParams());

	/*!
	* \brief Preconditioned conjugate gradient descent in combination with the Lanczos algorithm.
	*		 A linear system A U = rhs is solved, where the rhs is a matrix of dimension nxt of t random column-vectors and
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn, a Full-scale-Vecchia approximation for Sigma^-1,
	*		 Sigma^-1, is given, and W is a diagonal matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^(-1) B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
	* \param cross_cov Cross-covariance matrix between inducing points and all data points
	* \param chol_fact_sigma_woodbury_woodbury Cholesky factor of 'sigma_ip - sigma_cross_cov_T * B_t * D_inv * B * (W + D_inv)^-1 * B * D_inv * B * sigma_cross_cov'
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	void CGTridiagVIFLaplace(const vec_t& diag_W,
		const sp_mat_rm_t& B_rm,
		const sp_mat_rm_t& B_t_D_inv_rm,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t* cross_cov,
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
		const string_t cg_preconditioner_type,
		const CGConvergenceParams& convergence_params = CGConvergenceParams());

	/*!
	* \brief Preconditioned conjugate gradient descent to solve A u = rhs when rhs is a vector
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn, a Full-scale-Vecchia approximation for Sigma^-1,
	*		 Sigma^-1, is given, and W is a diagonal matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^(-1) B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
	* \param cross_cov Cross-covariance matrix between inducing points and all data points
	* \param chol_fact_sigma_woodbury_woodbury Cholesky factor of 'sigma_ip - sigma_cross_cov_T * B_t * D_inv * B * (W + D_inv)^-1 * B * D_inv * B * sigma_cross_cov'
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param initialize_to_zero If true, u is set to zero at the beginning of the algorithm (cold-start)
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param run_in_parallel_do_not_report_non_convergence If true, potential non-convergence is not reported since running this in parallel can lead to crashes
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	void CGVIFLaplace_Version_SigmaPlusWinvVec(const vec_t& diag_W_inv,
		const sp_mat_rm_t& D_inv_B_rm_,
		const sp_mat_rm_t& B_rm,
		const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t* cross_cov_preconditioner,
		const vec_t& FITC_W_inv,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		bool initialize_to_zero,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t cg_preconditioner_type,
		bool run_in_parallel_do_not_report_non_convergence,
		const CGConvergenceParams& convergence_params = CGConvergenceParams());

	/*!
	* \brief Preconditioned conjugate gradient descent in combination with the Lanczos algorithm.
	*		 A linear system A U = rhs is solved, where the rhs is a matrix of dimension nxt of t random column-vectors and
	*		 A = (Sigma^-1 + W) is a symmetric matrix of dimension nxn, a Full-scale-Vecchia approximation for Sigma^-1,
	*		 Sigma^-1, is given, and W is a diagonal matrix.
	* \param diag_W Diagonal of matrix W
	* \param B_rm Row-major matrix B in Vecchia approximation Sigma^-1 = B^T D^(-1) B ("=" Cholesky factor)
	* \param B_t_D_inv_rm Row-major matrix that contains the product B^T D^-1. Outsourced in order to reduce the overhead of the function.
	* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
	* \param cross_cov Cross-covariance matrix between inducing points and all data points
	* \param chol_fact_sigma_woodbury_woodbury Cholesky factor of 'sigma_ip - sigma_cross_cov_T * B_t * D_inv * B * (W + D_inv)^-1 * B * D_inv * B * sigma_cross_cov'
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	void CGTridiagVIFLaplace_Version_SigmaPlusWinv(const vec_t& diag_W_inv,
		const sp_mat_rm_t& D_inv_B_rm_,
		const sp_mat_rm_t& B_rm,
		const chol_den_mat_t& chol_fact_sigma_woodbury_preconditioner,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t* cross_cov_preconditioner,
		const vec_t& FITC_W_inv,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const CGConvergenceParams& convergence_params = CGConvergenceParams());

	// Old non-parallel version
	///*!
	//* \brief Fills a given matrix with standard normal RV's.
	//* \param generator Random number generator
	//* \param[out] R Matrix of random vectors (r_1, r_2, r_3, ...), where r_i is of dimension n & Cov(r_i) = I (must have been declared with the correct dimensions)
	//*/
	//void GenRandVecNormal(RNG_t& generator,
	//	den_mat_t& R);

	/*!
	* \brief Fills a given matrix with standard normal RV's in parallel
	* \param base_seed Random number generator seed
	* \param run_id Counter for seeding
	* \param[out] R Matrix of random vectors (r_1, r_2, r_3, ...), where r_i is of dimension n & Cov(r_i) = I (must have been declared with the correct dimensions)
	*/
	void GenRandVecNormalParallel(int base_seed,
		uint64_t& run_id,
		den_mat_t& R);

	/*!
	* \brief Random number generator for the i-th posterior sample of a prediction. It depends only on the seed, the run,
	*		and i, and not on the thread that uses it. Its numbers differ from those of 'GenRandVecNormalParallel()' for the
	*		same seed, run, and column index
	* \param base_seed Random number generator seed
	* \param run_id Counter for seeding
	* \param sample_i Index of the posterior sample
	*/
	RNG_t RNGForPosteriorSample(int base_seed,
		uint64_t run_id,
		int sample_i);

	/*!
	* \brief Random number generator for the i-th simulated vector of predictive (co-)variances. It depends only on the seed
	*		and i, and not on the thread that uses it, so that the (co-)variances do not depend on the number of threads and
	*		repeated predictions with the same model give the same result. Its numbers differ from those of
	*		'GenRandVecNormalParallel()' and 'RNGForPosteriorSample()' for the same seed and index
	* \param base_seed Random number generator seed
	* \param sim_i Index of the simulated vector
	*/
	RNG_t RNGForPredictiveVarianceSimulation(int base_seed,
		int sim_i);

	// Old non-parallel version
	///*!
	//* \brief Fills a given matrix with Rademacher RV's.
	//* \param generator Random number generator
	//* \param[out] R Matrix of random vectors (r_1, r_2, r_3, ...), where r_i is of dimension n & Cov(r_i) = I (must have been declared with the correct dimensions)
	//*/
	//void GenRandVecRademacher(RNG_t& generator,
	//	den_mat_t& R);

	/*!
	* \brief Fills a given matrix with Rademacher RV's in parallel
	* \param base_seed Random number generator seed
	* \param run_id Counter for seeding
	* \param[out] R Matrix of random vectors (r_1, r_2, r_3, ...), where r_i is of dimension n & Cov(r_i) = I (must have been declared with the correct dimensions)
	*/
	void GenRandVecRademacherParallel(int base_seed,
		uint64_t& run_id,
		den_mat_t& R);

	/*!
	* \brief Stochastic estimation of log(det(A)) given t approximative Lanczos tridiagonalizations T of a symmetric matrix A = Q T Q^T of dimension nxn,
	*		 where T is given in vector form (diagonal + subdiagonal of T).
	*		 Lanczos was previously run t-times based on t random vectors r_1, ..., r_t with r_i ~ N(0,I).
	* \param Tdiags The diagonals of the t approximative tridiagonalizations of A in vector form
	* \param Tsubdiags The subdiagonals of the t approximative tridiagonalizations of A in vector form
	* \param ldet[out] Estimation of log(det(A)) (solution written on input)
	* \param num_data n-Dimension
	* \param t Number of tridiagonalization matrices T
	*/
	void LogDetStochTridiag(const std::vector<vec_t>& Tdiags,
		const std::vector<vec_t>& Tsubdiags,
		double& ldet,
		const data_size_t num_data,
		const int t);

	/*! \brief The variance of a control variate is treated as zero, and its optimal coefficient as one, if the variance is at most this
	*		factor times the mean of the squared samples */
	const double CONTROL_VARIATE_REL_ZERO_VAR = 1e-10;

	/*!
	* \brief Calculate c_opt = Cov(z_i^T (A^(-1) dA P^(-1)) z_i, z_i^T (B^(-1) dB P^(-1)) z_i) / Var(z_i^T (B^(-1) dB P^(-1)) z_i) according to StochSim_script_AS20.pdf on p.39.
	*		 c_opt is used to weight the variance reduction when calculating the gradients. The covariance and the variance are calculated with
	*		 both quadratic forms centered at their sample means, also if the trace tr(B^(-1) dB) is known, so that c_opt = 1 if the quadratic forms
	*		 are equal. The known trace is used only in the variance reduction itself, tr(A^(-1) dA) + c_opt * (tr(B^(-1) dB) - mean of the quadratic forms of B)
	* \param zt_AI_A_deriv_PI_z Vector of dimension t, where each entry is a quadratic form z_i^T (A^(-1) dA P^(-1)) z_i with a random vectors z_1, ..., z_t with Cov(z_i) = P.
	* \param zt_BI_B_deriv_PI_z Vector of dimension t, where each entry is a quadratic form z_i^T (B^(-1) dB P^(-1)) z_i with a random vectors z_1, ..., z_t with Cov(z_i) = P.
	* \param c_opt[out] Evaluation of Cov(z_i^T (A^(-1) dA P^(-1)) z_i, z_i^T (B^(-1) dB P^(-1)) z_i) / Var(z_i^T (B^(-1) dB P^(-1)) z_i), 1 if the variance is zero
	*/
	void CalcOptimalC(const vec_t& zt_AI_A_deriv_PI_z,
		const vec_t& zt_BI_B_deriv_PI_z,
		double& c_opt);

	/*!
	* \brief Vectorized version of CalcOptimalC where c_opt is calculated for all dA/db_i, respectively dB/db_i, with i in 1, ..., n.
	* \param Z_AI_A_deriv_PI_Z Matrix of dimension nxt, where each entry is a quadratic form z_i^T (A^(-1) dA/db_i P^(-1)) z_i, where z_i changes columnwise and dA/db_i changes rowwise.
	* \param Z_BI_B_deriv_PI_Z Matrix of dimension nxt, where each entry is a quadratic form z_i^T (B^(-1) dB/db_i P^(-1)) z_i, where z_i changes columnwise and dB/db_i changes rowwise.
	* \param c_opt[out] Vector of dimension n, that contains the rowwise evaluation of c_opt.
	*/
	void CalcOptimalCVectorized(const den_mat_t& Z_AI_A_deriv_PI_Z,
		const den_mat_t& Z_BI_B_deriv_PI_Z,
		vec_t& c_opt);

	/*!
	* \brief Reverse incomplete Cholesky factorization L^T L = A under the constrain that L has the same sparcity pattern as A or B.
	* \param A Column-major matrix to factorize.
	* \param B Column-major matrix providing the sparcity pattern.
	* \param L_rm[out] Row-major matrix containing the sparse lower triangular factor L.
	*/
	void ReverseIncompleteCholeskyFactorization(sp_mat_t& A,
		const sp_mat_t& B,
		sp_mat_rm_t& L_rm);

	/*!
	* \brief Pivoted Cholesky factorization according to Habrecht et al. (2012) for the original (nonapproximated) covariance matrix (Sigma)
	* \param cov_f Pointer to function which accesses elements of Sigma (see https://www.geeksforgeeks.org/passing-a-function-as-a-parameter-in-cpp)
	* \param var_f Pointer to fuction which accesses the diagonal of Sigma which equals the marginal variance and is the same for all entries (i,i)
	* \param Sigma_L_k[out] Matrix of dimension nxmax_it such that Sigma_L_k Sigma_L_k^T ~ Sigma and rank(Sigma_L_k) <= max_it (solution written on input)
	* \param max_it Max rank of Sigma_L_k
	* \param err_tol Error tolerance - stop the algorithm if the sum of the diagonal elements of the Schur complement is smaller than err_tol
	*/
	template<typename T_mat>
	void PivotedCholsekyFactorizationSigma(
		RECompBase<T_mat>* re_comp,
		den_mat_t& Sigma_L_k,
		int max_it,
		const double err_tol) {

		int m = 0;
		int i, pi_m_old;
		double err, L_jm;
		data_size_t num_re = re_comp->GetNumUniqueREs();//number of random effects, usually this equals num_data, but it can be smaller if there are duplicates
		vec_t diag(num_re), L_row_m;
		vec_int_t pi(num_re);
		max_it = std::min(max_it, num_re);
		Sigma_L_k.resize(num_re, max_it);
		Sigma_L_k.setZero();
		for (int h = 0; h < num_re; ++h) {
			pi(h) = h;
			diag(h) = re_comp->GetZSigmaZtij(h, h);
		}
		err = diag.lpNorm<1>();
		while (m == 0 || (m < max_it && err > err_tol)) {
			diag(pi.tail(num_re - m)).maxCoeff(&i);
			i += m;
			pi_m_old = pi(m);
			pi(m) = pi(i);
			pi(i) = pi_m_old;
			//L[(m+1):n,m]
			if ((m + 1) < num_re) {
				if (m > 0) {
					L_row_m = Sigma_L_k.row(pi(m)).transpose();
				}
				for (int j = m + 1; j < num_re; ++j) {
					L_jm = re_comp->GetZSigmaZtij(pi(j), pi(m));
					if (m > 0) { //need previous columns
						L_jm -= Sigma_L_k.row(pi(j)).dot(L_row_m);
					}
					if (!(fabs(L_jm) < 1e-12)) {
						L_jm /= sqrt(diag(pi(m)));
						Sigma_L_k(pi(j), m) = L_jm;
					}
					diag(pi(j)) -= L_jm * L_jm;
				}
				err = diag(pi.tail(num_re - (m + 1))).lpNorm<1>();
			}
			//L[m,m] - Update post L[(m+1):n,m] to be able to multiply with L[m,] beforehand
			Sigma_L_k(pi(m), m) = sqrt(diag(pi(m)));
			m = m + 1;
		}
	}//end PivotedCholsekyFactorizationSigma

	/*!
	* \brief Preconditioned conjugate gradient descent to solve Au=rhs when rhs is a vector  for FSA with tapering
	*		 A = (C_s + C_nm*(C_m)^(-1)*C_mn) is a symmetric matrix of dimension nxn and a full-scale-approximation for Sigma
	*		 P = diag(C_s) + C_nm*(C_m)^(-1)*C_mn is used as preconditioner.
	* \param sigma_resid Residual Matrix C_s
	* \param chol_ip_cross_cov Cholesky Factor of C_m, the inducing point matrix, times cross-covariance
	* \param rhs Vector of dimension nx1 on the rhs
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NaN_found Is set to true, if NaN is found in the residual of conjugate gradient algorithm
	* \param p Number of conjugate gradient steps
	* \param delta_conv tolerance for checking convergence
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned
	* \param cg_preconditioner_type Type of preconditoner used for the conjugate gradient algorithm
	* \param chol_fact_woodbury_preconditioner Cholesky factor of Matrix C_m + C_mn*D^(-1)*C_nm
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_s
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	template <class T_mat>
	void CGFSA(const T_mat& sigma_resid,
		const den_mat_t& sigma_cross_cov_preconditioner,
		const den_mat_t& chol_ip_cross_cov,
		const vec_t& rhs,
		vec_t& u,
		bool& NaN_found,
		int p,
		const double delta_conv,
		const double THRESHOLD_ZERO_RHS_CG,
		const string_t cg_preconditioner_type,
		const chol_den_mat_t& chol_fact_woodbury_preconditioner,
		const vec_t& diagonal_approx_inv_preconditioner,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()) {
		GPB_PHASE_TIMER("cg_one_rhs");

		p = std::min(p, (int)rhs.size());
		vec_t r, r_old;
		vec_t z, z_old;
		vec_t h;
		vec_t v;
		vec_t diag_sigma_resid_inv_r, sigma_cross_cov_diag_sigma_resid_inv_r, mean_diag_sigma_resid_inv_r, sigma_cross_cov_mean_diag_sigma_resid_inv_r;
		bool early_stop_alg = false;
		double a = 0;
		double b = 1;
		double r_norm;
		//'delta_conv' is chosen by the caller (e.g. estimation vs. prediction) and thus takes precedence over the configured default
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		const double rhs_norm = SafeNorm(rhs);
		//Avoid numerical instabilites when rhs is de facto 0 or when the zero vector already satisfies the tolerance
		//a rhs that is not finite has to be reported, it must not be mistaken for a negligible one
		if (!std::isfinite(rhs_norm)) {
			NaN_found = true;
			u.setZero();
			return;
		}
		//the historic L1 cutoff stays the rule for the "absolute" criterion so that its behaviour is
		//	unchanged. For "relative" only the tolerance that was asked for decides
		if (conv_params.IsRelative() ? conv_params.ZeroSolutionIsAccurateEnough(rhs_norm)
			: (rhs.cwiseAbs().sum() < THRESHOLD_ZERO_RHS_CG)) {
			u.setZero();
			return;
		}
		//the rhs is too small to start the recursion, yet the zero vector does not satisfy the
		//	requested tolerance, so the accuracy that was asked for cannot be delivered
		if (CGConvergenceParams::RhsIsDegenerate(rhs_norm)) {
			NaN_found = true;
			u.setZero();
			return;
		}
		bool is_zero = u.isZero(0);
		if (is_zero) {
			r = rhs;
		}
		else {
			r = rhs - sigma_resid * u - (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * u));//r = rhs - A * u
		}
		//a warm start can already satisfy the tolerance, and one that solves the system exactly would
		//	make the first step size a = (r^T z) / (h^T A h) a 0/0. Being unable to continue is not the
		//	same as having converged, so the tolerance is checked before the recursion is given up on
		const double r_norm_initial = SafeNorm(r);
		if (CGConvergenceParams::RhsIsDegenerate(r_norm_initial)) {
			if (!conv_params.HasConverged(r_norm_initial, rhs_norm)) {
				NaN_found = true;
			}
			return;
		}
		if (conv_params.IsRelative() && conv_params.HasConverged(r_norm_initial, rhs_norm)) {
			return;
		}
		//z = P^(-1) r
		if (cg_preconditioner_type == "fitc") {
			//D^-1*r
			diag_sigma_resid_inv_r = diagonal_approx_inv_preconditioner.asDiagonal() * r; // ??? cwiseProd (TODO)
			//Cmn*D^-1*r
			sigma_cross_cov_diag_sigma_resid_inv_r = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_r;
			//P^-1*r using Woodbury Identity
			z = diag_sigma_resid_inv_r - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_r)));

		}
		else if (cg_preconditioner_type == "none") {
			z = r;
		}
		else {
			Log::REFatal("CGFSA: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
		}
		h = z;
		for (int j = 0; j < p; ++j) {
			v = sigma_resid * h + (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * h));
			a = r.transpose() * z;
			a /= h.transpose() * v;
			u += a * h;
			r_old = r;
			r -= a * v;
			r_norm = r.norm();
			if (std::isnan(r_norm) || std::isinf(r_norm)) {
				NaN_found = true;
				return;
			}
			if (conv_params.HasConverged(r_norm, rhs_norm)) {
				early_stop_alg = true;
			}
			z_old = z;
			//z = P^(-1) r
			if (cg_preconditioner_type == "fitc") {
				diag_sigma_resid_inv_r = diagonal_approx_inv_preconditioner.asDiagonal() * r; // ??? cwiseProd (TODO)
				sigma_cross_cov_diag_sigma_resid_inv_r = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_r;
				z = diag_sigma_resid_inv_r - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_r)));

			}
			else if (cg_preconditioner_type == "none") {
				z = r;
			}
			else {
				Log::REFatal("CGFSA: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
			}
			b = r.transpose() * z;
			b /= r_old.transpose() * z_old;
			h = z + b * h;
			if (early_stop_alg) {
				//Log::REInfo("CGFSA stop after %i CG-Iterations.", j + 1);//only for debugging
				return;
			}
		}
		Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
			"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it' ", p);
	}// end CGFSA

	/*!
	* \brief Preconditioned conjugate gradient descent in combination with the Lanczos algorithm for FSA with tapering
	*		 Given the linear system AU=rhs where rhs is a matrix of dimension nxt of t probe column-vectors and
	*		 A = (C_s + C_nm*(C_m)^(-1)*C_mn) is a symmetric matrix of dimension nxn and a full-fcale-approximation for Sigma
	*		 P = diag(C_s) + C_nm*(C_m)^(-1)*C_mn is used as preconditioner.
	*		 The function returns t approximative tridiagonalizations T of the symmetric matrix A=QTQ' in vector form (diagonal + subdiagonal of T).
	* \param sigma_resid Residual Matrix C_s
	* \param chol_ip_cross_cov Cholesky Factor of C_m, the inducing point matrix, times cross-covariance
	* \param rhs Matrix of dimension nxt that contains (column-)probe vectors z_1,...,z_t with Cov[z_i] = P
	* \param[out] Tdiags The diagonals of the t approximative tridiagonalizations of A in vector form (solution written on input)
	* \param[out] Tsubdiags The subdiagonals of the t approximative tridiagonalizations of A in vector form (solution written on input)
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct nxt dimensions)
	* \param[out] NaN_found Is set to true, if NaN is found in the residual of conjugate gradient algorithm
	* \param num_data n-Dimension of the linear system
	* \param t t-Dimension of the linear system
	* \param p Number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param cg_preconditioner_type Type of preconditoner used for the conjugate gradient algorithm
	* \param chol_fact_woodbury_preconditioner Cholesky factor of Matrix C_m + C_mn*D^(-1)*C_nm
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_s
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	template <class T_mat>
	void CGTridiagFSA(const T_mat& sigma_resid,
		const den_mat_t& sigma_cross_cov_preconditioner,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NaN_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const chol_den_mat_t& chol_fact_woodbury_preconditioner,
		const vec_t& diagonal_approx_inv_preconditioner,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()) {
		GPB_PHASE_TIMER("cg_tridiag");

		p = std::min(p, (int)num_data);
		den_mat_t R(num_data, t), Z(num_data, t), H, V(num_data, t), diag_sigma_resid_inv_R, sigma_cross_cov_diag_sigma_resid_inv_R;
		vec_t a(t), a_old(t);
		vec_t b(t), b_old(t);
		bool early_stop_alg = false;
		//'delta_conv' is chosen by the caller (e.g. estimation vs. prediction) and thus takes precedence over the configured default
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs, /*for_lanczos=*/true);
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		double mean_R_norm;
		U.setZero();
		a.setOnes();
		b.setZero();
		bool is_zero = U.isZero(0);
		if (is_zero) {
			R = rhs;
		}
		else {
			R = rhs - (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * U));
#pragma omp parallel for schedule(static)   
			for (int i = 0; i < t; ++i) {
				R.col(i) -= sigma_resid * U.col(i); //parallelization in for loop is much faster
			}
		}
		//Z = P^(-1) R 
		if (cg_preconditioner_type == "fitc") {
			//D^-1*R
			diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * R;
			//Cmn*D^-1*R
			sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
			//P^-1*R using Woodbury Identity
			Z = diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R)));

		}
		else if (cg_preconditioner_type == "none") {
			Z = R;
		}
		else {
			Log::REFatal("CGTridiagFSA: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
		}
		H = Z;
		vec_t r_z = ColumnwiseInnerProducts(R, Z);
		for (int j = 0; j < p; ++j) {
			if (conv.NeedsMasking()) {
				//only the columns that are still being iterated on, gathered so that the dense product
				//	stays a matrix-matrix operation
				const std::vector<int>& cols = conv.ColumnsNeedingUpdate();
				if (!cols.empty()) {
					const den_mat_t H_active = GatherColumns(H, cols);
					ScatterColumns(chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * H_active), cols, V);
				}
#pragma omp parallel for schedule(static)
				for (int k = 0; k < (int)cols.size(); ++k) {
					V.col(cols[k]) += sigma_resid * H.col(cols[k]);
				}
			}
			else {
				V = (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * H));
#pragma omp parallel for schedule(static)
				for (int i = 0; i < t; ++i) {
					V.col(i) += sigma_resid * H.col(i);
				}
			}
			a_old = a;
			UpdateSolutionAndResidual(conv, r_z, H, V, a, U, R);
			early_stop_alg = conv.CheckConvergence(R);
			mean_R_norm = conv.MeanResidualNorm();
			if (std::isnan(mean_R_norm) || std::isinf(mean_R_norm)) {
				NaN_found = true;
				return;
			}
			if (cg_preconditioner_type == "fitc") {
				if (conv.NeedsMasking()) {
					//only the columns that are still being iterated on, gathered so that the dense
					//	operations stay matrix-matrix operations
					const std::vector<int>& cols = conv.ColumnsNeedingUpdate();
					if (!cols.empty()) {
						diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * GatherColumns(R, cols);
						//Cmn*D^-1*R
						sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
						//P^-1*R using Woodbury Identity
						ScatterColumns(diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R))), cols, Z);
					}
				}
				else {
					diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * R;
					//Cmn*D^-1*R
					sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
					//P^-1*R using Woodbury Identity
					Z = diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R)));
				}
			}
			else if (cg_preconditioner_type == "none") {
				if (conv.NeedsMasking()) {
					for (int i = 0; i < t; ++i) {
						if (conv.NeedsUpdate(i)) {
							Z.col(i) = R.col(i);
						}
					}
				}
				else {
					Z = R;
				}
			}
			else {
				Log::REFatal("CGTridiagFSA: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
			}
			b_old = b;
			UpdateSearchDirection(conv, R, Z, b, r_z, H);
#pragma omp parallel for schedule(static)
			for (int i = 0; i < t; ++i) {
				if (!conv.IsActive(i)) {
					continue;
				}
				Tdiags[i][j] = 1 / a(i) + b_old(i) / a_old(i);
				if (j > 0) {
					Tsubdiags[i][j - 1] = sqrt(b_old(i)) / a_old(i);
				}
			}
			conv.DeactivateConvergedColumns(j);
			if (early_stop_alg) {
				conv.ShrinkTridiagonals(Tdiags, Tsubdiags, j + 1);
				conv.LogDiagnostics("CGTridiagFSA");
				if (conv.HasUnmetTolerance()) {
					NaN_found = true;
				}
				//Log::REInfo("CGTridiagFSA stop after %i CG-Iterations.", j + 1);
				return;
			}
		}
		conv.ShrinkTridiagonals(Tdiags, Tsubdiags, p);
		conv.LogDiagnostics("CGTridiagFSA");
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
			"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it_tridiag' ", p);
	} // end CGTridiagFSA

	/*!
	* \brief Preconditioned conjugate gradient descent to solve Au=rhs when rhs is a Matrix for FSA with tapering
	*		 A = (C_s + C_nm*(C_m)^(-1)*C_mn) is a symmetric matrix of dimension nxn and a full-scale-approximation for Sigma
	*		 P = diag(C_s) + C_nm*(C_m)^(-1)*C_mn is used as preconditioner.
	* \param sigma_resid Residual Matrix C_s
	* \param sigma_cross_cov Matrix C_mn in Predictive Process Part C_nm*(C_m)^(-1)*C_mn
	* \param chol_ip_cross_cov Cholesky Factor of C_m, the inducing point matrix, times cross-covariance
	* \param rhs Matrix of dimension nx1 on the rhs
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NaN_found Is set to true, if NaN is found in the residual of conjugate gradient algorithm
	* \param num_data n-Dimension of the linear system
	* \param t t-Dimension of the linear system
	* \param p Number of conjugate gradient steps
	* \param delta_conv tolerance for checking convergence
	* \param cg_preconditioner_type Type of preconditoner used for the conjugate gradient algorithm
	* \param chol_fact_woodbury_preconditioner Cholesky factor of Matrix C_m + C_mn*D^(-1)*C_nm
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_s
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	template <class T_mat>
	void CGFSA_MULTI_RHS(const T_mat& sigma_resid,
		const den_mat_t& sigma_cross_cov_preconditioner,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t& rhs,
		den_mat_t& U,
		bool& NaN_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const chol_den_mat_t& chol_fact_woodbury_preconditioner,
		const vec_t& diagonal_approx_inv_preconditioner,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()) {
		GPB_PHASE_TIMER("cg_multi_rhs");

		p = std::min(p, (int)num_data);
		den_mat_t R(num_data, t), Z(num_data, t), H, V(num_data, t), diag_sigma_resid_inv_R, sigma_cross_cov_diag_sigma_resid_inv_R;
		vec_t a(t), a_old(t);
		vec_t b(t), b_old(t);
		bool early_stop_alg = false;
		//'delta_conv' is chosen by the caller (e.g. estimation vs. prediction) and thus takes precedence over the configured default
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs);
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		double mean_R_norm;
		U.setZero();
		a.setOnes();
		b.setZero();
		bool is_zero = U.isZero(0);
		if (is_zero) {
			R = rhs;
		}
		else {
			R = rhs - (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * U));
#pragma omp parallel for schedule(static)   
			for (int i = 0; i < t; ++i) {
				R.col(i) -= sigma_resid * U.col(i); //parallelization in for loop is much faster
			}
		}
		//Z = P^(-1) R 
		if (cg_preconditioner_type == "fitc") {
			//D^-1*R
			diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * R;
			//Cmn*D^-1*R
			sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
			//P^-1*R using Woodbury Identity
			Z = diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R)));

		}
		else if (cg_preconditioner_type == "none") {
			Z = R;
		}
		else {
			Log::REFatal("CGFSA_MULTI_RHS: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
		}
		H = Z;
		vec_t r_z = ColumnwiseInnerProducts(R, Z);
		for (int j = 0; j < p; ++j) {
			if (conv.NeedsMasking()) {
				//only the columns that are still being iterated on, gathered so that the dense product
				//	stays a matrix-matrix operation
				const std::vector<int>& cols = conv.ColumnsNeedingUpdate();
				if (!cols.empty()) {
					const den_mat_t H_active = GatherColumns(H, cols);
					ScatterColumns(chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * H_active), cols, V);
				}
#pragma omp parallel for schedule(static)
				for (int k = 0; k < (int)cols.size(); ++k) {
					V.col(cols[k]) += sigma_resid * H.col(cols[k]);
				}
			}
			else {
				V = (chol_ip_cross_cov.transpose() * (chol_ip_cross_cov * H));
#pragma omp parallel for schedule(static)
				for (int i = 0; i < t; ++i) {
					V.col(i) += sigma_resid * H.col(i);
				}
			}
			a_old = a;
			UpdateSolutionAndResidual(conv, r_z, H, V, a, U, R);
			early_stop_alg = conv.CheckConvergence(R);
			mean_R_norm = conv.MeanResidualNorm();
			if (std::isnan(mean_R_norm) || std::isinf(mean_R_norm)) {
				NaN_found = true;
				return;
			}
			if (cg_preconditioner_type == "fitc") {
				if (conv.NeedsMasking()) {
					//only the columns that are still being iterated on, gathered so that the dense
					//	operations stay matrix-matrix operations
					const std::vector<int>& cols = conv.ColumnsNeedingUpdate();
					if (!cols.empty()) {
						diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * GatherColumns(R, cols);
						//Cmn*D^-1*R
						sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
						//P^-1*R using Woodbury Identity
						ScatterColumns(diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R))), cols, Z);
					}
				}
				else {
					diag_sigma_resid_inv_R = diagonal_approx_inv_preconditioner.asDiagonal() * R;
					//Cmn*D^-1*R
					sigma_cross_cov_diag_sigma_resid_inv_R = sigma_cross_cov_preconditioner.transpose() * diag_sigma_resid_inv_R;
					//P^-1*R using Woodbury Identity
					Z = diag_sigma_resid_inv_R - (diagonal_approx_inv_preconditioner.asDiagonal() * (sigma_cross_cov_preconditioner * chol_fact_woodbury_preconditioner.solve(sigma_cross_cov_diag_sigma_resid_inv_R)));
				}
			}
			else if (cg_preconditioner_type == "none") {
				if (conv.NeedsMasking()) {
					for (int i = 0; i < t; ++i) {
						if (conv.NeedsUpdate(i)) {
							Z.col(i) = R.col(i);
						}
					}
				}
				else {
					Z = R;
				}
			}
			else {
				Log::REFatal("CGFSA_MULTI_RHS: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
			}
			b_old = b;
			UpdateSearchDirection(conv, R, Z, b, r_z, H);
			conv.DeactivateConvergedColumns(j);
			if (early_stop_alg) {
				conv.FinalizeIterations(j + 1);
				conv.LogDiagnostics("CGFSA_MULTI_RHS");
				if (conv.HasUnmetTolerance()) {
					NaN_found = true;
				}
				return;
			}
		}
		conv.FinalizeIterations(p);
		conv.LogDiagnostics("CGFSA_MULTI_RHS");
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
			"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it_tridiag' ", p);
	} // end CGFSA_MULTI_RHS

	/*!
	* \brief Preconditioned conjugate gradient descent to solve Au=rhs when rhs is a Matrix for FSA with tapering
	*		 A = (C_s) is a symmetric matrix of dimension nxn and the residual part of the full-scale-approximation for Sigma
	*		 P = diag(C_s) is used as preconditioner.
	* \param sigma_resid Residual Matrix C_s
	* \param rhs Matrix of dimension nx1 on the rhs
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NaN_found Is set to true, if NaN is found in the residual of conjugate gradient algorithm
	* \param num_data n-Dimension of the linear system
	* \param t t-Dimension of the linear system
	* \param p Number of conjugate gradient steps
	* \param delta_conv tolerance for checking convergence
	* \param cg_preconditioner_type Type of preconditoner used for the conjugate gradient algorithm
	* \param diagonal_approx_inv_preconditioner Diagonal D of residual Matrix C_s
	* \param convergence_params Stopping rule and tolerances. The default reproduces the historic absolute-residual rule based on 'delta_conv'
	*/
	template <class T_mat>
	void CGFSA_RESID(const T_mat& sigma_resid,
		const den_mat_t& rhs,
		den_mat_t& U,
		bool& NaN_found,
		const data_size_t num_data,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const vec_t& diagonal_approx_inv_preconditioner,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()) {
		GPB_PHASE_TIMER("cg_multi_rhs");

		p = std::min(p, (int)num_data);
		den_mat_t R(num_data, t), Z(num_data, t), H, V(num_data, t);
		vec_t a(t), a_old(t);
		vec_t b(t), b_old(t);
		bool early_stop_alg = false;
		//'delta_conv' is chosen by the caller (e.g. estimation vs. prediction) and thus takes precedence over the configured default
		CGConvergenceParams conv_params(convergence_params);
		conv_params.delta_conv = delta_conv;
		CGMultiRHSConvergence conv(conv_params, rhs);
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		double mean_R_norm;
		U.setZero();
		a.setOnes();
		b.setZero();
		bool is_zero = U.isZero(0);
		if (is_zero) {
			R = rhs;
		}
		else {
			R = rhs;
#pragma omp parallel for schedule(static)   
			for (int i = 0; i < t; ++i) {
				R.col(i) -= sigma_resid * U.col(i); //parallelization in for loop is much faster
			}
		}
		//Z = P^(-1) R 
		if (cg_preconditioner_type == "fitc") {
			//D^-1*R
			Z = diagonal_approx_inv_preconditioner.asDiagonal() * R;

		}
		else if (cg_preconditioner_type == "none") {
			Z = R;
		}
		else {
			Log::REFatal("CGFSA_RESID: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
		}
		H = Z;
		vec_t r_z = ColumnwiseInnerProducts(R, Z);
		for (int j = 0; j < p; ++j) {
			V.setZero();
#pragma omp parallel for schedule(static)
			for (int i = 0; i < t; ++i) {
				if (conv.IsActive(i)) {
					V.col(i) += sigma_resid * H.col(i);
				}
			}
			a_old = a;
			UpdateSolutionAndResidual(conv, r_z, H, V, a, U, R);
			early_stop_alg = conv.CheckConvergence(R);
			mean_R_norm = conv.MeanResidualNorm();
			if (std::isnan(mean_R_norm) || std::isinf(mean_R_norm)) {
				NaN_found = true;
				return;
			}
			if (cg_preconditioner_type == "fitc") {
				if (conv.NeedsMasking()) {
					for (int i = 0; i < t; ++i) {
						if (conv.NeedsUpdate(i)) {
							Z.col(i) = diagonal_approx_inv_preconditioner.asDiagonal() * R.col(i);
						}
					}
				}
				else {
					Z = diagonal_approx_inv_preconditioner.asDiagonal() * R;
				}
			}
			else if (cg_preconditioner_type == "none") {
				if (conv.NeedsMasking()) {
					for (int i = 0; i < t; ++i) {
						if (conv.NeedsUpdate(i)) {
							Z.col(i) = R.col(i);
						}
					}
				}
				else {
					Z = R;
				}
			}
			else {
				Log::REFatal("CGFSA_RESID: Preconditioner type '%s' is not supported ", cg_preconditioner_type.c_str());
			}
			b_old = b;
			UpdateSearchDirection(conv, R, Z, b, r_z, H);
			conv.DeactivateConvergedColumns(j);
			if (early_stop_alg) {
				conv.FinalizeIterations(j + 1);
				conv.LogDiagnostics("CGFSA_RESID");
				if (conv.HasUnmetTolerance()) {
					NaN_found = true;
				}
				return;
			}
		}
		conv.FinalizeIterations(p);
		conv.LogDiagnostics("CGFSA_RESID");
		if (conv.HasUnmetTolerance()) {
			NaN_found = true;
		}
		Log::REDebug("Conjugate gradient algorithm has not converged after the maximal number of iterations (%i). "
			"This could happen if the initial learning rate is too large. Otherwise you might increase 'cg_max_num_it_tridiag' ", p);
	} // end CGFSA_RESID

	/*!
	* \brief Random Effects: Preconditioned conjugate gradient descent to solve A u = rhs, where rhs is a vector and
	*		 A = (Sigma^(-1) + Z^T W Z) is a symmetric matrix. For Gaussian likelihoods: W = (1/sigma^2) I.
	* \param SigmaI_plus_ZtWZ Matrix A = Sigma^(-1) + Z^T Z
	* \param rhs Vector on the right-hand side
	* \param[out] u Approximative solution of the linear system (solution written on input) (must have been declared with the correct n-dimension)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param initialize_to_zero If true, u is set to zero at the beginning of the algorithm (cold-start)
	* \param THRESHOLD_ZERO_RHS_CG If the L1-norm of the rhs is below this threshold the CG is not executed and a vector u of 0's is returned.
	* \param run_in_parallel_do_not_report_non_convergence If true, potential non-convergence is not reported since running this in parallel can lead to crashes.
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param L_SigmaI_plus_ZtWZ_rm ZIC preconditioner: sparse cholesky factor L of matrix L L^T = (Sigma^-1 + Z^T W Z)
	* \param P_SSOR_L_D_sqrt_inv SSOR preconditioner: lower.triangular(Sigma^-1 + Z^T W Z) times diag(Sigma^-1 + Z^T W Z)^(-0.5)
	* \param SigmaI_plus_ZtWZ_inv_diag Diagonal preconditioner: diag(Sigma^-1 + Z^T W Z)^(-1)
	* \param[out] num_cg_steps Number of CG steps
	* \param cum_num_rand_eff Cumulative number of random effects for components (used when K=2)
	* \param num_re_group_total Total number of grouped random effects components (used when K=2)
	* \param P_SSOR_D1_inv SSOR preconditioner for K=2: diag(Sigma^-1 + Z^T W Z)^(-1)[1:n_1]
	* \param P_SSOR_D2_inv SSOR preconditioner for K=2: diag(Sigma^-1 + Z^T W Z)^(-1)[(n_1+1):n_2]
	* \param P_SSOR_B_rm SSOR preconditioner for K=2: (Sigma^-1 + Z^T W Z)[(n_1+1):n_2,1:n_1]
	*/
	void CGRandomEffectsVec(const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
		const vec_t& rhs,
		vec_t& u,
		bool& NA_or_Inf_found,
		int p,
		const double delta_conv,
		bool initialize_to_zero,
		const double THRESHOLD_ZERO_RHS_CG,
		const bool run_in_parallel_do_not_report_non_convergence,
		const string_t cg_preconditioner_type,
		const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
		const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
		const vec_t& SigmaI_plus_ZtWZ_inv_diag,
		int& num_cg_steps,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()
		//const std::vector<data_size_t>& cum_num_rand_eff,
		//const data_size_t& num_re_group_total,
		//const vec_t& P_SSOR_D1_inv,
		//const vec_t& P_SSOR_D2_inv,
		//const sp_mat_rm_t& P_SSOR_B_rm
	);

	/*!
	* \brief Preconditioned conjugate gradient descent in combination with the Lanczos algorithm for random effects.
	*		 A linear system A U = rhs is solved, where the rhs is a matrix of dimension nxt of t random column-vectors and
	*		 A = (Sigma^(-1) + Z^T W Z) is a symmetric matrix. For Gaussian likelihoods: W = (1/sigma^2) I.
	*		 The function returns t approximative tridiagonalizations T of the symmetric matrix P^(-0.5) A P^(-0.5) = QTQ'
	*		 in vector form (diagonal + subdiagonal of T) and an approximative solution of the linear system.
	* \param SigmaI_plus_ZtWZ Matrix A = Sigma^(-1) + Z^T W Z
	* \param rhs Matrix of dimension [num_REs]x[t] that contains random vectors z_1, ..., z_t with Cov(z_i) = P
	* \param[out] Tdiags The diagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] Tsubdiags The subdiagonals of the t approximative tridiagonalizations of P^(-0.5) A P^(-0.5) in vector form (solution written on input)
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct [num_REs]x[t] dimensions)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param num_REs Number of rows of the linear system
	* \param t t-Dimension of the linear system
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param L_SigmaI_plus_ZtWZ_rm ZIC preconditioner: sparse cholesky factor L of matrix L L^T = (Sigma^-1 + Z^T W Z)
	* \param P_SSOR_L_D_sqrt_inv SSOR preconditioner: lower.triangular(Sigma^-1 + Z^T W Z) times diag(Sigma^-1 + Z^T W Z)^(-0.5)
	* \param SigmaI_plus_ZtWZ_inv_diag Diagonal preconditioner: diag(Sigma^-1 + Z^T W Z)^(-1)
	* \param[out] num_cg_steps Number of CG steps
	* \param cum_num_rand_eff Cumulative number of random effects for components (used when K=2)
	* \param num_re_group_total Total number of grouped random effects components (used when K=2)
	* \param P_SSOR_D1_inv SSOR preconditioner for K=2: diag(Sigma^-1 + Z^T Z)^(-1)[1:n_1]
	* \param P_SSOR_D2_inv SSOR preconditioner for K=2: diag(Sigma^-1 + Z^T Z)^(-1)[(n_1+1):n_2]
	* \param P_SSOR_B_rm SSOR preconditioner for K=2: (Sigma^-1 + Z^T Z)[(n_1+1):n_2,1:n_1]
	*/
	void CGTridiagRandomEffects(const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
		const den_mat_t& rhs,
		std::vector<vec_t>& Tdiags,
		std::vector<vec_t>& Tsubdiags,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_REs,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
		const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
		const vec_t& SigmaI_plus_ZtWZ_inv_diag,
		int& num_cg_steps,
		const CGConvergenceParams& convergence_params = CGConvergenceParams()
		//const std::vector<data_size_t>& cum_num_rand_eff,
		//const data_size_t& num_re_group_total,
		//const vec_t& P_SSOR_D1_inv,
		//const vec_t& P_SSOR_D2_inv,
		//const sp_mat_rm_t& P_SSOR_B_rm
	);

	/*!
	* \brief Random Effects: Preconditioned conjugate gradient descent to solve A u = rhs, where rhs is a matrix and
	*		 A = (Sigma^(-1) + Z^T W Z) is a symmetric matrix. For Gaussian likelihoods: W = (1/sigma^2) I.
	* \param SigmaI_plus_ZtZ Matrix A = Sigma^(-1) + Z^T W Z
	* \param rhs Matrix of dimension [num_REs]x[t] on the right-hand side
	* \param[out] U Approximative solution of the linear system (solution written on input) (must have been declared with the correct [num_REs]x[t] dimensions)
	* \param[out] NA_or_Inf_found Is set to true, if NA or Inf is found in the residual of conjugate gradient algorithm.
	* \param num_REs Number of rows of the linear system
	* \param t t-Dimension of the linear system
	* \param p Maximal number of conjugate gradient steps
	* \param delta_conv Tolerance for checking convergence of the algorithm
	* \param cg_preconditioner_type Type of preconditioner used.
	* \param L_SigmaI_plus_ZtZ_rm ZIC preconditioner: sparse cholesky factor L of matrix L L^T = (Sigma^-1 + Z^T W Z)
	* \param P_SSOR_L_D_sqrt_inv SSOR preconditioner: lower.triangular(Sigma^-1 + Z^T W Z) times diag(Sigma^-1 + Z^T W Z)^(-0.5)
	*/
	void CGRandomEffectsMat(const sp_mat_rm_t& SigmaI_plus_ZtWZ_rm,
		const den_mat_t& rhs,
		den_mat_t& U,
		bool& NA_or_Inf_found,
		const data_size_t num_REs,
		const int t,
		int p,
		const double delta_conv,
		const string_t cg_preconditioner_type,
		const sp_mat_rm_t& L_SigmaI_plus_ZtWZ_rm,
		const sp_mat_rm_t& P_SSOR_L_D_sqrt_inv_rm,
		const CGConvergenceParams& convergence_params = CGConvergenceParams());

	/*!
	* \brief Zero fill-in incomplete Cholesky factorization L L^T = A under the constrain that L has the same sparcity pattern as A.
	* \param A Matrix to factorize.
	* \param L[out] Matrix containing the sparse lower triangular factor L.
	*/
	void ZeroFillInIncompleteCholeskyFactorization(sp_mat_rm_t& A,
		sp_mat_rm_t& L);

}
#endif   // GPB_CG_UTILS_
