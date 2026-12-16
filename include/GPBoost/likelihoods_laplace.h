/*!
* This file is part of GPBoost a C++ library for combining
*   boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 - 2026 Fabio Sigrist, Tim Gyger, and Pascal Kuendig. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*
* Definitions of the member functions of the 'Likelihood' class that implement the Laplace approximation
* itself: the mode finding, the gradients of the approximate marginal log-likelihood, the predictive
* distributions, the posterior sampling, and the stochastic (iterative) log-determinant estimators, for
* every supported random effects structure / matrix approximation:
*		- "Stable": the numerically stable version of Rasmussen and Williams (2006)
*		- "GroupedRE" / "OnlyOneGroupedRECalculationsOnREScale": grouped random effects
*		- "Vecchia": a Vecchia approximated GP
*		- "FITC": a fully independent training conditional (modified predictive process) approximation
*		- "FSVA": a full-scale approximation
* The likelihood definitions themselves (the per-observation log-likelihood, its derivatives, the
* information, the normalizing constants, and the auxiliary parameters) remain in 'likelihoods.h', where
* all functions defined here are also declared and documented.
*
* NOTE: this file is included at the end of 'likelihoods.h' and cannot be compiled on its own.
*/
#ifndef GPB_LIKELIHOODS_LAPLACE_H_
#define GPB_LIKELIHOODS_LAPLACE_H_

namespace GPBoost {

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLStable(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<T_mat>& Sigma,
		double& approx_marginal_ll) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		fixed_effects_ = fixed_effects;
		// Initialize variables
		if (InitializeModeForModeFinding()) {
			SigmaI_mode_previous_value_ = SigmaI_mode_;
			mode_ = (*Sigma) * SigmaI_mode_;//initialize mode with Sigma^(t+1) * a = Sigma^(t+1) * (Sigma^t)^(-1) * mode^t, where t+1 = current iteration. Otherwise the initial approx_marginal_ll is not correct since SigmaI_mode != Sigma^(-1)mode
			// The alternative way of intializing SigmaI_mode_ = Sigma^(-1) mode_ requires an additional linear solve
			//T_mat Sigma_stable = (*Sigma);
			//Sigma_stable.diagonal().array() *= JITTER_MUL;
			//T_chol chol_fact_Sigma;
			//CalcChol<T_mat>(chol_fact_Sigma, Sigma_stable, chol_fact_pattern_analyzed_);
			//SigmaI_mode_ = chol_fact_Sigma.solve(mode_);
		}
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		const bool mode_moved_into_support = MoveModeIntoSupport(y_data, location_par_ptr);
		T_chol chol_fact_Sigma;
		if (kink_cliping_ || mode_moved_into_support) {
			T_mat Sigma_stable = (*Sigma);
			Sigma_stable.diagonal().array() *= JITTER_MUL;
			bool chol_fact_Sigma_pattern_analyzed = false;// 'chol_fact_pattern_analyzed_' belongs to 'chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_'
			CalcChol<T_mat>(chol_fact_Sigma, Sigma_stable, chol_fact_Sigma_pattern_analyzed);
		}
		if (mode_moved_into_support) {
			SigmaI_mode_ = chol_fact_Sigma.solve(mode_);
			mode_ = (*Sigma) * SigmaI_mode_;// so that the initial approx_marginal_ll is exact
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr);
		}
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		approx_marginal_ll = -0.5 * (SigmaI_mode_.dot(mode_)) + LogLikelihood(y_data, y_data_int, location_par_ptr);
		double approx_marginal_ll_new = approx_marginal_ll;
		vec_t rhs(dim_mode_), rhs2(dim_mode_), mode_new, SigmaI_mode_new, mode_update, SigmaI_mode_update;//auxiliary variables for updating mode
		vec_t diag_Wsqrt(dim_mode_);//diagonal of matrix sqrt(ZtWZ) if use_random_effects_indices_of_data_ or sqrt(W) if !use_random_effects_indices_of_data_ with square root of negative second derivatives of log-likelihood
		T_mat Id_plus_Wsqrt_Sigma_Wsqrt(dim_mode_, dim_mode_);// = Id_plus_ZtWZsqrt_Sigma_ZtWZsqrt if use_random_effects_indices_of_data_ or Id_plus_Wsqrt_ZSigmaZt_Wsqrt if !use_random_effects_indices_of_data_
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);
			// Calculate Cholesky factor of matrix B = (Id + ZtWZsqrt * Sigma * ZtWZsqrt) if use_random_effects_indices_of_data_ or B = (Id + Wsqrt * Z*Sigma*Zt * Wsqrt) if !use_random_effects_indices_of_data_
			if (it == 0 || information_changes_during_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
				if (HasNegativeValueInformationLogLik()) {
					LogFatalWithPotentialFisherLaplaceHint(__func__, "Negative values found in the (diagonal) Hessian (or Fisher information) "
						"of the negative log-likelihood. Cannot have negative values when using the numerically stable "
						"version of Rasmussen and Williams(2006) for mode finding ");
				}
				diag_Wsqrt.array() = information_ll_.array().sqrt();
				Id_plus_Wsqrt_Sigma_Wsqrt.setIdentity();
				Id_plus_Wsqrt_Sigma_Wsqrt += (diag_Wsqrt.asDiagonal() * (*Sigma) * diag_Wsqrt.asDiagonal());
				if (!TryCalcChol<T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, Id_plus_Wsqrt_Sigma_Wsqrt, chol_fact_pattern_analyzed_)) {//this is the bottleneck (for large data and sparse matrices)
					SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of I + W^(1/2) Sigma W^(1/2) failed in the mode update. ",
						approx_marginal_ll, has_NA_or_Inf);
					break;
				}
			}
			// Calculate right hand side for mode update
			rhs.array() = information_ll_.array() * mode_.array() + first_deriv_ll_.array();
			// Update mode and SigmaI_mode_
			rhs2 = (*Sigma) * rhs;//rhs2 = sqrt(W) * Sigma * rhs
			rhs2.array() *= diag_Wsqrt.array();
			// Backtracking line search
			SigmaI_mode_update = -chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_.solve(rhs2);//SigmaI_mode_ = rhs - sqrt(W) * Id_plus_Wsqrt_Sigma_Wsqrt^-1 * rhs2
			SigmaI_mode_update.array() *= diag_Wsqrt.array();
			SigmaI_mode_update.array() += rhs.array();
			mode_update = (*Sigma) * SigmaI_mode_update;
			double lr_mode = 1.;
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				vec_t direction = mode_update - mode_;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode)) -> direction = mode_update - mode_
				grad_dot_direction = direction.dot(SigmaI_mode_update - SigmaI_mode_ + information_ll_.asDiagonal() * direction); // gradient = (Sigma^-1 + W) * direction, SigmaI_mode_update - SigmaI_mode_ = Sigma^-1 direction
			}
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				if (ih == 0) {
					SigmaI_mode_new = SigmaI_mode_update;
					mode_new = mode_update;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				}
				else {
					SigmaI_mode_new = (1 - lr_mode) * SigmaI_mode_ + lr_mode * SigmaI_mode_update;
					mode_new = (1 - lr_mode) * mode_ + lr_mode * mode_update;
				}
				if (kink_cliping_) {
					bool clipped = ApplyKinkClippingAsymLaplace(y_data, fixed_effects, mode_, mode_new);
					if (clipped) SigmaI_mode_new = chol_fact_Sigma.solve(mode_new);// Recompute Sigma^{-1} mode_new so the quadratic term is consistent
				}
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr); // Update location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
				approx_marginal_ll_new = -0.5 * (SigmaI_mode_new.dot(mode_new)) + LogLikelihood(y_data, y_data_int, location_par_ptr);// Calculate new objective function
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			SigmaI_mode_ = SigmaI_mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			//Log::REInfo("it = %d, mode_[0:2] = %g, %g, %g, LogLikelihood = %g", it, mode_[0], mode_[1], mode_[2], LogLikelihood(y_data, y_data_int, location_par_ptr));//for debugging
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		}
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			T_mat Id_plus_Wsqrt_Sigma_Wsqrt_ssn(dim_mode_, dim_mode_);
			T_chol chol_fact_ssn;
			bool chol_fact_ssn_pattern_analyzed = false;
			vec_t W_ssn_prev, Wsqrt_ssn;
			// (Sigma^-1 + W)^-1 = Sigma - Sigma W^0.5 (I + W^0.5 Sigma W^0.5)^-1 W^0.5 Sigma, which is zero-safe in W
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				// The generalized Hessian only changes when the active set or the penalty 'rho' change. Its factorization
				//	is the dominant cost of a semismooth Newton step and is reused whenever 'W_ssn' is unchanged, which
				//	happens as soon as the active set has settled (usually after a few steps)
				if (W_ssn_prev.size() != W_ssn.size() || (W_ssn_prev.array() != W_ssn.array()).any()) {
					Wsqrt_ssn = W_ssn.cwiseSqrt();
					Id_plus_Wsqrt_Sigma_Wsqrt_ssn.setIdentity();
					Id_plus_Wsqrt_Sigma_Wsqrt_ssn += (Wsqrt_ssn.asDiagonal() * (*Sigma) * Wsqrt_ssn.asDiagonal());
					if (!TryCalcChol<T_mat>(chol_fact_ssn, Id_plus_Wsqrt_Sigma_Wsqrt_ssn, chol_fact_ssn_pattern_analyzed)) {
						return false;
					}
					W_ssn_prev = W_ssn;
				}
				const vec_t Sigma_rhs = (*Sigma) * rhs_H;
				const vec_t Wsqrt_aux = Wsqrt_ssn.cwiseProduct(chol_fact_ssn.solve(Wsqrt_ssn.cwiseProduct(Sigma_rhs)));
				sol = Sigma_rhs - (*Sigma) * Wsqrt_aux;
				return sol.allFinite();
			};
			// Sigma^-1 is not available cheaply here, so 'SigmaI_mode_' is only maintained incrementally (as it also is
			//	in the Newton loop above)
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, nullptr, SigmaI_mode_, location_par, &location_par_ptr, approx_marginal_ll);
		}
		if (!has_NA_or_Inf) {//calculate determinant
			if (sample_from_posterior_after_mode_finding_) {
				Sample_Posterior_LaplaceApprox_Stable(Sigma);
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			if (information_changes_after_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, false);
				if (HasNegativeValueInformationLogLik()) {
					LogFatalWithPotentialFisherLaplaceHint(__func__, "Negative values found in the (diagonal) Hessian (or Fisher information) "
						"of the negative log-likelihood. Cannot have negative values when using the numerically stable "
						"version of Rasmussen and Williams (2006) for calculating the log-determinant in the log-marginal likelihood "
						"");
				}
				diag_Wsqrt.array() = information_ll_.array().sqrt();
				Id_plus_Wsqrt_Sigma_Wsqrt.setIdentity();
				Id_plus_Wsqrt_Sigma_Wsqrt += (diag_Wsqrt.asDiagonal() * (*Sigma) * diag_Wsqrt.asDiagonal());
				if (!TryCalcChol<T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, Id_plus_Wsqrt_Sigma_Wsqrt, chol_fact_pattern_analyzed_)) {
					SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of I + W^(1/2) Sigma W^(1/2) failed when "
						"calculating the Laplace determinant. ", approx_marginal_ll, has_NA_or_Inf);
				}
			}
			if (!has_NA_or_Inf) {
				approx_marginal_ll -= LogDetCholFactor(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_);
				mode_has_been_calculated_ = true;
				na_or_inf_during_last_call_to_find_mode_ = false;
			}
		}
		FinalizeModeFinding(it);
		//Log::REInfo("FindModePostRandEffCalcMLLStable: finished after %d iterations ", it);//for debugging
		//Log::REInfo("mode_[0:2] = %g, %g, %g, LogLikelihood = %g", mode_[0], mode_[1], mode_[2], LogLikelihood(y_data, y_data_int, location_par_ptr));//for debugging
		//Log::REInfo("it = %d, first_deriv_ll_[0:2] = %g, %g, %g, information_ll_[0:2] = %g, %g, %g", it,
		//	first_deriv_ll_[0], first_deriv_ll_[1], first_deriv_ll_[2], information_ll_[0], information_ll_[1], information_ll_[2]);//for debugging
	}//end FindModePostRandEffCalcMLLStable

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::UpdatePatternSigmaIPlusZtWZ(const sp_mat_t& SigmaI) {
		const sp_mat_t& Zt = *Zt_;
		// The pattern and the contributions are determined again if the pattern of Sigma^-1 has changed (e.g., the
		//	neighbors of a Vecchia GP) or if Z has changed
		std::vector<int> SigmaI_outer(SigmaI.outerSize() + 1, 0);
		std::vector<int> SigmaI_inner;
		SigmaI_inner.reserve(SigmaI.nonZeros());
		for (int l = 0; l < (int)SigmaI.outerSize(); ++l) {
			for (sp_mat_t::InnerIterator it(SigmaI, l); it; ++it) {
				SigmaI_inner.push_back((int)it.row());
			}
			SigmaI_outer[l + 1] = (int)SigmaI_inner.size();
		}
		if (Zt_of_SigmaI_plus_ZtWZ_pattern_ != Zt_ || num_entries_Zt_of_pattern_ != (int)Zt.nonZeros() ||
			SigmaI_outer != SigmaI_pattern_outer_ || SigmaI_inner != SigmaI_pattern_inner_) {
			SigmaI_pattern_outer_ = SigmaI_outer;
			SigmaI_pattern_inner_ = SigmaI_inner;
			Zt_of_SigmaI_plus_ZtWZ_pattern_ = Zt_;
			num_entries_Zt_of_pattern_ = (int)Zt.nonZeros();
			// An observation with k nonzero entries in Z contributes to k^2 entries. The contributions are stored only if there
			//	are at most 8 per nonzero entry of Z. For a dense Z with d columns (e.g., a linear kernel), they need 12 n d^2
			//	bytes, and the sparse matrix product is about as fast for d = 16 and faster for larger d
			const int64_t max_contrib_per_nonzero = 8;
			int64_t num_contrib = 0;
			for (int i = 0; i < (int)Zt.outerSize(); ++i) {
				const int64_t num_nonzeros = Zt.innerVector(i).nonZeros();
				num_contrib += num_nonzeros * num_nonzeros;
			}
			use_ZtWZ_contrib_ = num_contrib <= max_contrib_per_nonzero * Zt.nonZeros() &&
				num_contrib <= std::numeric_limits<int>::max();
			if (use_ZtWZ_contrib_) {
				CHECK(SigmaI.rows() == Zt.rows());
				const int num_rows = (int)Zt.rows();
				// The observations i with Z^T(l, i) != 0 for every row l of Z^T, in increasing order, and the positions of these
				//	entries in the values of Z^T (counting sort of the entries by their rows). Column l of Z^T W Z only depends on
				//	these observations, so that the columns of the pattern and their contributions are determined in parallel
				std::vector<int> row_start(num_rows + 1, 0);
				for (int i = 0; i < (int)Zt.outerSize(); ++i) {
					for (sp_mat_t::InnerIterator it(Zt, i); it; ++it) {
						row_start[it.row() + 1]++;
					}
				}
				for (int l = 0; l < num_rows; ++l) {
					row_start[l + 1] += row_start[l];
				}
				std::vector<int> row_obs(row_start[num_rows]);
				std::vector<int> row_pos(row_start[num_rows]);
				std::vector<int> next_in_row(row_start.begin(), row_start.end() - 1);
				for (int i = 0; i < (int)Zt.outerSize(); ++i) {
					for (sp_mat_t::InnerIterator it(Zt, i); it; ++it) {
						const int r = next_in_row[it.row()]++;
						row_obs[r] = i;
						row_pos[r] = (int)(&it.value() - Zt.valuePtr());
					}
				}
				// Rows of the entries of column l of Sigma^-1 + Z^T Z, in increasing order
				auto rows_of_column = [&](int l, std::vector<int>& rows) {
					rows.assign(SigmaI_inner.begin() + SigmaI_outer[l], SigmaI_inner.begin() + SigmaI_outer[l + 1]);
					for (int r = row_start[l]; r < row_start[l + 1]; ++r) {
						for (sp_mat_t::InnerIterator a(Zt, row_obs[r]); a; ++a) {
							rows.push_back((int)a.row());
						}
					}
					std::sort(rows.begin(), rows.end());
					rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
				};
				// The columns differ in their numbers of observations, hence the dynamic schedules below
				SigmaI_plus_ZtWZ_pattern_.resize(num_rows, num_rows);
				int* outer = SigmaI_plus_ZtWZ_pattern_.outerIndexPtr();// zero after resize()
#pragma omp parallel
				{
					std::vector<int> rows;
#pragma omp for schedule(dynamic, 64)
					for (int l = 0; l < num_rows; ++l) {
						rows_of_column(l, rows);
						outer[l + 1] = (int)rows.size();
					}
				}
				for (int l = 0; l < num_rows; ++l) {
					outer[l + 1] += outer[l];
				}
				const int num_entries = outer[num_rows];
				SigmaI_plus_ZtWZ_pattern_.resizeNonZeros(num_entries);
				int* inner = SigmaI_plus_ZtWZ_pattern_.innerIndexPtr();
				std::fill(SigmaI_plus_ZtWZ_pattern_.valuePtr(), SigmaI_plus_ZtWZ_pattern_.valuePtr() + num_entries, 0.);
				auto position = [outer, inner](int row, int col) {
					return (int)(std::lower_bound(inner + outer[col], inner + outer[col + 1], row) - inner);
				};
				// Contributions Z^T(k, i) W_i Z(i, l) of observation i to the entry (k, l), sorted by the entries and, within an
				//	entry, by the observations (counting sort in two passes over the columns, each of which only writes the counts
				//	and the contributions of its own entries)
				ZtWZ_contrib_start_.assign(num_entries + 1, 0);
#pragma omp parallel
				{
					std::vector<int> rows;
#pragma omp for schedule(dynamic, 64)
					for (int l = 0; l < num_rows; ++l) {
						rows_of_column(l, rows);
						std::copy(rows.begin(), rows.end(), inner + outer[l]);
						for (int r = row_start[l]; r < row_start[l + 1]; ++r) {
							for (sp_mat_t::InnerIterator a(Zt, row_obs[r]); a; ++a) {
								ZtWZ_contrib_start_[position((int)a.row(), l) + 1]++;
							}
						}
					}
				}
				for (int p = 0; p < num_entries; ++p) {
					ZtWZ_contrib_start_[p + 1] += ZtWZ_contrib_start_[p];
				}
				ZtWZ_contrib_obs_.resize(num_contrib);
				ZtWZ_contrib_pos_row_.resize(num_contrib);
				ZtWZ_contrib_pos_col_.resize(num_contrib);
				std::vector<int> next_in_entry(ZtWZ_contrib_start_.begin(), ZtWZ_contrib_start_.end() - 1);
#pragma omp parallel for schedule(dynamic, 64)
				for (int l = 0; l < num_rows; ++l) {
					for (int r = row_start[l]; r < row_start[l + 1]; ++r) {
						for (sp_mat_t::InnerIterator a(Zt, row_obs[r]); a; ++a) {
							const int k = next_in_entry[position((int)a.row(), l)]++;
							ZtWZ_contrib_obs_[k] = row_obs[r];
							ZtWZ_contrib_pos_row_[k] = (int)(&a.value() - Zt.valuePtr());
							ZtWZ_contrib_pos_col_[k] = row_pos[r];
						}
					}
				}
				// Since the pattern is symmetric, its row-major storage has the same arrays, and position p there is the
				//	entry (l, k) if it is the entry (k, l) in the column-major storage
				SigmaI_pos_in_pattern_.resize(SigmaI_inner.size());
				SigmaI_pos_in_pattern_rm_.resize(SigmaI_inner.size());
#pragma omp parallel for schedule(static)
				for (int l = 0; l < (int)SigmaI.outerSize(); ++l) {
					for (int q = SigmaI_outer[l]; q < SigmaI_outer[l + 1]; ++q) {
						SigmaI_pos_in_pattern_[q] = position(SigmaI_inner[q], l);
						SigmaI_pos_in_pattern_rm_[q] = position(l, SigmaI_inner[q]);
					}
				}
			}
			else {
				SigmaI_plus_ZtWZ_pattern_ = sp_mat_t();
				std::vector<int>().swap(ZtWZ_contrib_start_);
				std::vector<int>().swap(ZtWZ_contrib_obs_);
				std::vector<int>().swap(ZtWZ_contrib_pos_row_);
				std::vector<int>().swap(ZtWZ_contrib_pos_col_);
				std::vector<int>().swap(SigmaI_pos_in_pattern_);
				std::vector<int>().swap(SigmaI_pos_in_pattern_rm_);
			}
			++SigmaI_plus_ZtWZ_pattern_version_;
		}
	}//end UpdatePatternSigmaIPlusZtWZ

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::SumContributionsSigmaIPlusZtWZ(const sp_mat_t& SigmaI,
		bool row_major,
		double* values) {
		// Entry (k, l) is the sum of (Z^T(k, i) W_i) Z(i, l). Position p of the row-major storage is the transpose of the entry at
		//	position p of the column-major storage, so that the two factors of Z are exchanged there
		const int* pos_first = ZtWZ_contrib_pos_row_.data();
		const int* pos_second = ZtWZ_contrib_pos_col_.data();
		const int* SigmaI_pos = SigmaI_pos_in_pattern_.data();
		if (row_major) {
			pos_first = ZtWZ_contrib_pos_col_.data();
			pos_second = ZtWZ_contrib_pos_row_.data();
			SigmaI_pos = SigmaI_pos_in_pattern_rm_.data();
		}
		const double* Zt_values = (*Zt_).valuePtr();
		const int num_entries = (int)SigmaI_plus_ZtWZ_pattern_.nonZeros();
		// summed over i in increasing order, as in the sparse matrix product
#pragma omp parallel for schedule(static)
		for (int p = 0; p < num_entries; ++p) {
			double sum = 0.;
			for (int k = ZtWZ_contrib_start_[p]; k < ZtWZ_contrib_start_[p + 1]; ++k) {
				sum += (Zt_values[pos_first[k]] * information_ll_[ZtWZ_contrib_obs_[k]]) * Zt_values[pos_second[k]];
			}
			values[p] = sum;
		}
		// every entry of Sigma^-1 has its own position
#pragma omp parallel for schedule(static)
		for (int l = 0; l < (int)SigmaI.outerSize(); ++l) {
			int q = SigmaI_pattern_outer_[l];
			for (sp_mat_t::InnerIterator it(SigmaI, l); it; ++it) {
				values[SigmaI_pos[q++]] += it.value();
			}
		}
	}//end SumContributionsSigmaIPlusZtWZ

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcSigmaIPlusZtWZ(const sp_mat_t& SigmaI,
		sp_mat_t& SigmaI_plus_ZtWZ) {
		UpdatePatternSigmaIPlusZtWZ(SigmaI);
		if (!use_ZtWZ_contrib_) {
			SigmaI_plus_ZtWZ = SigmaI + (sp_mat_t)((*Zt_) * information_ll_.asDiagonal() * (*Zt_).transpose());
			SigmaI_plus_ZtWZ.makeCompressed();
			return;
		}
		SigmaI_plus_ZtWZ = SigmaI_plus_ZtWZ_pattern_;
		SumContributionsSigmaIPlusZtWZ(SigmaI, false, SigmaI_plus_ZtWZ.valuePtr());
	}//end CalcSigmaIPlusZtWZ

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcSigmaIPlusZtWZRowMajor(const sp_mat_t& SigmaI) {
		UpdatePatternSigmaIPlusZtWZ(SigmaI);
		if (!use_ZtWZ_contrib_) {
			sp_mat_t SigmaI_plus_ZtWZ;
			CalcSigmaIPlusZtWZ(SigmaI, SigmaI_plus_ZtWZ);
			SigmaI_plus_ZtWZ_rm_ = sp_mat_rm_t(SigmaI_plus_ZtWZ);
			SigmaI_plus_ZtWZ_rm_pattern_version_ = -1;
			return;
		}
		UpdateRowMajorPatternSigmaIPlusZtWZ();
		SumContributionsSigmaIPlusZtWZ(SigmaI, true, SigmaI_plus_ZtWZ_rm_.valuePtr());
	}//end CalcSigmaIPlusZtWZRowMajor

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::UpdateRowMajorPatternSigmaIPlusZtWZ() {
		if (SigmaI_plus_ZtWZ_rm_pattern_version_ == SigmaI_plus_ZtWZ_pattern_version_) {
			return;
		}
		SigmaI_plus_ZtWZ_rm_ = sp_mat_rm_t(SigmaI_plus_ZtWZ_pattern_);
		// SumContributionsSigmaIPlusZtWZ() relies on the pattern being symmetric, i.e., on the same arrays in both storages
		const int num_rows = (int)SigmaI_plus_ZtWZ_pattern_.rows();
		const int num_entries = (int)SigmaI_plus_ZtWZ_pattern_.nonZeros();
		CHECK(SigmaI_plus_ZtWZ_rm_.isCompressed() && (int)SigmaI_plus_ZtWZ_rm_.nonZeros() == num_entries);
		CHECK(std::equal(SigmaI_plus_ZtWZ_rm_.outerIndexPtr(), SigmaI_plus_ZtWZ_rm_.outerIndexPtr() + num_rows + 1,
			SigmaI_plus_ZtWZ_pattern_.outerIndexPtr()));
		CHECK(std::equal(SigmaI_plus_ZtWZ_rm_.innerIndexPtr(), SigmaI_plus_ZtWZ_rm_.innerIndexPtr() + num_entries,
			SigmaI_plus_ZtWZ_pattern_.innerIndexPtr()));
		SigmaI_plus_ZtWZ_rm_pattern_version_ = SigmaI_plus_ZtWZ_pattern_version_;
	}//end UpdateRowMajorPatternSigmaIPlusZtWZ

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcSSORPreconditionerSigmaIPlusZtWZ() {
		if (SigmaI_plus_ZtWZ_rm_pattern_version_ < 0) {
			P_SSOR_D_inv_ = SigmaI_plus_ZtWZ_rm_.diagonal().cwiseInverse();
			vec_t P_SSOR_D_inv_sqrt = P_SSOR_D_inv_.cwiseSqrt(); //need to store this, otherwise slow!
			sp_mat_rm_t P_SSOR_L_rm = SigmaI_plus_ZtWZ_rm_.triangularView<Eigen::Lower>();
			P_SSOR_L_D_sqrt_inv_rm_ = P_SSOR_L_rm * P_SSOR_D_inv_sqrt.asDiagonal();
			P_SSOR_pattern_version_ = -1;
			return;
		}
		UpdatePatternSSORPreconditioner();
		const int num_rows = (int)SigmaI_plus_ZtWZ_rm_.rows();
		const int* outer = SigmaI_plus_ZtWZ_rm_.outerIndexPtr();
		const int* inner = SigmaI_plus_ZtWZ_rm_.innerIndexPtr();
		const double* values = SigmaI_plus_ZtWZ_rm_.valuePtr();
		P_SSOR_D_inv_.resize(num_rows);
		vec_t P_SSOR_D_inv_sqrt(num_rows);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_rows; ++i) {
			P_SSOR_D_inv_[i] = 1. / values[P_SSOR_diag_pos_[i]];
			P_SSOR_D_inv_sqrt[i] = std::sqrt(P_SSOR_D_inv_[i]);
		}
		const int* L_outer = P_SSOR_L_D_sqrt_inv_rm_.outerIndexPtr();
		double* L_values = P_SSOR_L_D_sqrt_inv_rm_.valuePtr();
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_rows; ++i) {
			for (int q = outer[i]; q <= P_SSOR_diag_pos_[i]; ++q) {
				L_values[L_outer[i] + q - outer[i]] = values[q] * P_SSOR_D_inv_sqrt[inner[q]];
			}
		}
	}//end CalcSSORPreconditionerSigmaIPlusZtWZ

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::UpdatePatternSSORPreconditioner() {
		if (P_SSOR_pattern_version_ == SigmaI_plus_ZtWZ_rm_pattern_version_) {
			return;
		}
		const int num_rows = (int)SigmaI_plus_ZtWZ_rm_.rows();
		const int* outer = SigmaI_plus_ZtWZ_rm_.outerIndexPtr();
		const int* inner = SigmaI_plus_ZtWZ_rm_.innerIndexPtr();
		P_SSOR_L_D_sqrt_inv_rm_ = SigmaI_plus_ZtWZ_rm_.triangularView<Eigen::Lower>();
		CHECK(P_SSOR_L_D_sqrt_inv_rm_.isCompressed());
		const int* L_outer = P_SSOR_L_D_sqrt_inv_rm_.outerIndexPtr();
		// the columns of a row are sorted, so that its entries in the lower triangle are those up to the diagonal
		P_SSOR_diag_pos_.resize(num_rows);
		for (int i = 0; i < num_rows; ++i) {
			P_SSOR_diag_pos_[i] = (int)(std::lower_bound(inner + outer[i], inner + outer[i + 1], i) - inner);
			CHECK(P_SSOR_diag_pos_[i] < outer[i + 1] && inner[P_SSOR_diag_pos_[i]] == i);
			CHECK(L_outer[i + 1] - L_outer[i] == P_SSOR_diag_pos_[i] - outer[i] + 1);
		}
		P_SSOR_pattern_version_ = SigmaI_plus_ZtWZ_rm_pattern_version_;
	}//end UpdatePatternSSORPreconditioner

	template <typename T_mat, typename T_chol>
	bool Likelihood<T_mat, T_chol>::CalcSigmaIPlusZtWZAndSSORPreconditionerGPU([[maybe_unused]] const sp_mat_t& SigmaI) {
#ifdef USE_CUDA_GP
		// the values of Sigma^-1 and the positions of the contributions refer to the value arrays of compressed matrices
		if (!use_gpu_ || cg_preconditioner_type_ != "ssor" || !SigmaI.isCompressed() || !(*Zt_).isCompressed() ||
			omp_in_parallel() || !CGDevice::Available()) {
			return false;
		}
		UpdatePatternSigmaIPlusZtWZ(SigmaI);
		if (!use_ZtWZ_contrib_) {
			return false;
		}
		UpdateRowMajorPatternSigmaIPlusZtWZ();
		UpdatePatternSSORPreconditioner();
		GPB_PHASE_TIMER("gpu_re_system_and_preconditioner");
		const sp_mat_t& Zt = *Zt_;
		const int num_rows = (int)SigmaI_plus_ZtWZ_rm_.rows();
		P_SSOR_D_inv_.resize(num_rows);
		GPUOperationAttempt attempt(GPUOperation::kSparseOperatorAssembly);
		std::unique_lock<std::mutex> lock = CGDevice::Lock();
		// the row-major storage exchanges the two factors of a contribution, see SumContributionsSigmaIPlusZtWZ()
		return cg_device_.SetSparseOperatorAssembly(num_rows, SigmaI_plus_ZtWZ_rm_.outerIndexPtr(), SigmaI_plus_ZtWZ_rm_.innerIndexPtr(),
			(int)SigmaI_plus_ZtWZ_rm_.nonZeros(), P_SSOR_diag_pos_.data(), P_SSOR_L_D_sqrt_inv_rm_.outerIndexPtr(),
			P_SSOR_L_D_sqrt_inv_rm_.innerIndexPtr(), (int)P_SSOR_L_D_sqrt_inv_rm_.nonZeros(), ZtWZ_contrib_start_.data(),
			ZtWZ_contrib_obs_.data(), ZtWZ_contrib_pos_col_.data(), ZtWZ_contrib_pos_row_.data(), (int)ZtWZ_contrib_obs_.size(),
			Zt.valuePtr(), (int)Zt.nonZeros(), (int)information_ll_.size(), SigmaI_pos_in_pattern_rm_.data(), (int)SigmaI.nonZeros(),
			SigmaI_plus_ZtWZ_pattern_version_) &&
			cg_device_.AssembleSparseOperatorSSOR(information_ll_.data(), SigmaI.valuePtr(), re_system_version_,
				SigmaI_plus_ZtWZ_rm_.valuePtr(), P_SSOR_L_D_sqrt_inv_rm_.valuePtr(), P_SSOR_D_inv_.data()) &&
			attempt.Completed();
#else
		return false;
#endif
	}//end CalcSigmaIPlusZtWZAndSSORPreconditionerGPU

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLGroupedRE(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const sp_mat_t& SigmaI,
		bool has_vecchia_gp,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const bool first_update,
		bool calc_mll,
		double& approx_marginal_ll) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		CHECK(!kink_cliping_);
		fixed_effects_ = fixed_effects;
		// Initialize variables
		InitializeModeForModeFinding();
		vec_t location_par;
		double* location_par_ptr_dummy;//not used
		UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		if (MoveModeIntoSupport(y_data, location_par.data())) {
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		}
		const sp_mat_t* SigmaI_ptr = &SigmaI;
		sp_mat_t SigmaI_re_gp;//precision for grouped REs + Vecchia GP
		if (has_vecchia_gp) {
			sp_mat_t SigmaI_gp = B.transpose() * D_inv * B;
			GPBoost::MakeBlockDiag_D_B<sp_mat_t>(SigmaI, SigmaI_gp, SigmaI_re_gp);
			SigmaI_ptr = &SigmaI_re_gp;
		}
		CHECK((*SigmaI_ptr).rows() == dim_mode_);
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		approx_marginal_ll = -0.5 * (mode_.dot((*SigmaI_ptr) * mode_)) + LogLikelihood(y_data, y_data_int, location_par.data());
		double approx_marginal_ll_new = approx_marginal_ll;
		sp_mat_t SigmaI_plus_ZtWZ;
		vec_t rhs, mode_update(dim_mode_), mode_new;
		// Variables when using iterative methods
		int cg_max_num_it = cg_max_num_it_;
		int cg_max_num_it_tridiag = cg_max_num_it_tridiag_;
		//Reduce max. number of iterations for the CG in first update
		if (matrix_inversion_method_ == "iterative" && first_update && reduce_cg_max_num_it_first_optim_step_) {
			cg_max_num_it = (int)round(cg_max_num_it_ / 3);
			cg_max_num_it_tridiag = (int)round(cg_max_num_it_tridiag_ / 3);
		}
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		if (save_SigmaI_mode_) {
			SigmaI_mode_ = (*Zt_).transpose() * ((*SigmaI_ptr) * mode_);
		}
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par.data());
			rhs = (*Zt_) * first_deriv_ll_ - (*SigmaI_ptr) * mode_;//right hand side for updating mode
			if (matrix_inversion_method_ == "iterative") {
				if (it == 0 || information_changes_during_mode_finding_) {
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), true);
					GPB_PHASE_TIMER("re_system_and_preconditioner");
					// the preconditioner changes together with the matrix
					++re_system_version_;
					if (!CalcSigmaIPlusZtWZAndSSORPreconditionerGPU(*SigmaI_ptr)) {
						CalcSigmaIPlusZtWZRowMajor(*SigmaI_ptr);
						if (cg_preconditioner_type_ == "incomplete_cholesky") {
							ZeroFillInIncompleteCholeskyFactorization(SigmaI_plus_ZtWZ_rm_, L_SigmaI_plus_ZtWZ_rm_);
						}
						else if (cg_preconditioner_type_ == "ssor") {
							CalcSSORPreconditionerSigmaIPlusZtWZ();
						}
						else if (cg_preconditioner_type_ == "diagonal") {
							SigmaI_plus_ZtWZ_inv_diag_ = SigmaI_plus_ZtWZ_rm_.diagonal().cwiseInverse();
						}
					}
				}
				int num_cg_steps;
				if (!TryCGRandomEffectsVecGPU(rhs, mode_update, has_NA_or_Inf, cg_max_num_it, cg_delta_conv_, it == 0, false,
					num_cg_steps, cg_convergence_params_)) {
					CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rhs, mode_update, has_NA_or_Inf,
						cg_max_num_it, cg_delta_conv_, it == 0, ZERO_RHS_CG_THRESHOLD, false, cg_preconditioner_type_,
						L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps,
						cg_convergence_params_);
				}
				if (it == 0) {
					num_cg_steps_last_ = num_cg_steps;
				}
				if (has_NA_or_Inf) {
					//'mode_update' has not (fully) been calculated and must not be used, and the marginal likelihood is not defined
					approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
					na_or_inf_during_last_call_to_find_mode_ = true;
					Log::REDebug(NA_OR_INF_WARNING_);
					break;
				}
			} //end iterative
			else if (matrix_inversion_method_ == "cholesky") { // start Cholesky 
				// Calculate Cholesky factor
				if (it == 0 || information_changes_during_mode_finding_) {
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), true);
					CalcSigmaIPlusZtWZ(*SigmaI_ptr, SigmaI_plus_ZtWZ);
					if (!chol_fact_pattern_analyzed_) {
						GPB_PHASE_TIMER("sparse_chol_analyze");
						chol_fact_SigmaI_plus_ZtWZ_grouped_.analyzePattern(SigmaI_plus_ZtWZ);
						chol_fact_pattern_analyzed_ = true;
					}
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_grouped_re", SigmaI_plus_ZtWZ);
					{
						GPB_PHASE_TIMER("sparse_chol_factorize");
						chol_fact_SigmaI_plus_ZtWZ_grouped_.factorize(SigmaI_plus_ZtWZ);
					}
					if (chol_fact_SigmaI_plus_ZtWZ_grouped_.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of Sigma^(-1) + Z^T W Z failed. "
							"The complete mode-finding curvature matrix is not positive definite ", approx_marginal_ll, has_NA_or_Inf);
						break;
					}
				}
				// Update mode and do backtracking line search
				mode_update = chol_fact_SigmaI_plus_ZtWZ_grouped_.solve(rhs);
			} // end Cholesky
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				grad_dot_direction = mode_update.dot(rhs);//rhs = gradient of objective
			}
			// Backtracking line search
			double lr_mode = 1.;
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				mode_new = mode_ + lr_mode * mode_update;
				// Update location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr_dummy);
				approx_marginal_ll_new = -0.5 * (mode_new.dot((*SigmaI_ptr) * mode_new)) + LogLikelihood(y_data, y_data_int, location_par.data());// Calculate new objective function
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		}//end mode finding algorithm
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			vec_t Qmode = (*SigmaI_ptr) * mode_;
			chol_cholmod_sp_mat_t chol_fact_ssn;
			bool chol_fact_ssn_pattern_analyzed = false;
			vec_t W_ssn_prev;
			// The SSN system 'Sigma^-1 + Z^T (rho A) Z' has the same structure as the Newton system of the mode finding
			//	loop, but it must use its own factorization / operator so that the Laplace approximation is not corrupted
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				if (matrix_inversion_method_ == "iterative") {
					vec_t diag_H = (*SigmaI_ptr).diagonal();
					for (int j = 0; j < (int)(*Zt_).outerSize(); ++j) {
						for (sp_mat_t::InnerIterator it_z(*Zt_, j); it_z; ++it_z) {
							diag_H[it_z.row()] += W_ssn[j] * it_z.value() * it_z.value();
						}
					}
					auto apply_H = [&](const vec_t& x, vec_t& out) {
						vec_t ZtWZ_x;
						ApplyZtWZToModeVector(W_ssn, x, ZtWZ_x);
						out = (*SigmaI_ptr) * x + ZtWZ_x;
					};
					const vec_t P_inv = diag_H.cwiseInverse();
					auto apply_P_inv = [&](const vec_t& v_in, vec_t& v_out) { v_out = P_inv.cwiseProduct(v_in); };
					return SolveSSNALMCG(apply_H, apply_P_inv, rhs_H, sol);
				}
				// The generalized Hessian only changes when the active set or the penalty 'rho' change. Its factorization
				//	is the dominant cost of a semismooth Newton step and is reused whenever 'W_ssn' is unchanged, which
				//	happens as soon as the active set has settled (usually after a few steps)
				if (W_ssn_prev.size() != W_ssn.size() || (W_ssn_prev.array() != W_ssn.array()).any()) {
					sp_mat_t SigmaI_plus_ZtAZ = (*SigmaI_ptr) + (sp_mat_t)((*Zt_) * W_ssn.asDiagonal() * (*Zt_).transpose());
					SigmaI_plus_ZtAZ.makeCompressed();
					if (!chol_fact_ssn_pattern_analyzed) {
						chol_fact_ssn.analyzePattern(SigmaI_plus_ZtAZ);
						chol_fact_ssn_pattern_analyzed = true;
					}
					chol_fact_ssn.factorize(SigmaI_plus_ZtAZ);
					if (chol_fact_ssn.info() != Eigen::Success) {
						return false;
					}
					W_ssn_prev = W_ssn;
				}
				sol = chol_fact_ssn.solve(rhs_H);
				return sol.allFinite();
			};
			auto apply_Q = [&](const vec_t& x, vec_t& out) { out = (*SigmaI_ptr) * x; };
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, apply_Q, Qmode, location_par, &location_par_ptr_dummy, approx_marginal_ll);
			if (save_SigmaI_mode_) {
				SigmaI_mode_ = (*Zt_).transpose() * Qmode;
			}
		}
		if (!has_NA_or_Inf) {//calculate determinant
			if (sample_from_posterior_after_mode_finding_) {
				Sample_Posterior_LaplaceApprox_GroupedRE(SigmaI, has_vecchia_gp, B, D_inv);
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par.data());//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			if (matrix_inversion_method_ == "iterative") {
				if (information_changes_after_mode_finding_) {
					//update with latest W, also when the marginal likelihood is not calculated, since predictions and gradients use
					//	this W and the matrices and preconditioners calculated from it
					information_ll_mode_finding_ = information_ll_;// see 'InformationForPreconditioner()'
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), false);
					GPB_PHASE_TIMER("re_system_and_preconditioner");
					// the preconditioner changes together with the matrix
					++re_system_version_;
					const bool system_and_ssor_on_gpu = CalcSigmaIPlusZtWZAndSSORPreconditionerGPU(*SigmaI_ptr);
					if (!system_and_ssor_on_gpu) {
						CalcSigmaIPlusZtWZRowMajor(*SigmaI_ptr);
					}
					// If the observed Hessian W has negative values, Sigma^-1 + Z^T W Z is only positive definite if the mode is a
					//	local maximum of the approximated posterior. Its diagonal then has to be positive, and the 'ssor' and
					//	'diagonal' preconditioners, which are calculated from it, are positive definite
					if (HasNegativeValueInformationLogLikOnDataScale() && HasNonPositiveOrNonFiniteValue(SigmaI_plus_ZtWZ_rm_.diagonal())) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Sigma^(-1) + Z^T W Z is not positive definite (it has a non-positive "
							"diagonal entry) ", approx_marginal_ll, has_NA_or_Inf);
					}
					else if (cg_preconditioner_type_ == "incomplete_cholesky") {
						if (HasNegativeValueInformationLogLik()) {
							// a zero fill-in incomplete Cholesky factorization of Sigma^-1 + Z^T W Z can break down if W has negative
							//	values, also if the matrix is positive definite
							sp_mat_rm_t SigmaI_plus_ZtWZ_preconditioner_rm = sp_mat_rm_t((*SigmaI_ptr)) +
								sp_mat_rm_t((*Zt_) * InformationForPreconditioner().asDiagonal() * (*Zt_).transpose());
							ZeroFillInIncompleteCholeskyFactorization(SigmaI_plus_ZtWZ_preconditioner_rm, L_SigmaI_plus_ZtWZ_rm_);
						}
						else {
							ZeroFillInIncompleteCholeskyFactorization(SigmaI_plus_ZtWZ_rm_, L_SigmaI_plus_ZtWZ_rm_);
						}
					}
					else if (cg_preconditioner_type_ == "ssor" && !system_and_ssor_on_gpu) {
						CalcSSORPreconditionerSigmaIPlusZtWZ();
					}
					else if (cg_preconditioner_type_ == "diagonal") {
						SigmaI_plus_ZtWZ_inv_diag_ = SigmaI_plus_ZtWZ_rm_.diagonal().cwiseInverse();
					}
				}
				// A positive diagonal does not imply that Sigma^-1 + Z^T W Z is positive definite. The stochastic Lanczos quadrature for
				//	the marginal likelihood shows this, and otherwise (e.g., for predictions) it is checked with the conjugate gradient
				//	algorithm, as the Cholesky factorization of the 'cholesky' method does
				if (!calc_mll && !has_NA_or_Inf && HasNegativeValueInformationLogLikOnDataScale()) {
					vec_t SigmaI_plus_ZtWZ_inv_rand_vec(dim_mode_);
					bool not_positive_definite = false;
					int num_cg_steps_check;
					if (!TryCGRandomEffectsVecGPU(RandomVectorPositiveDefinitenessCheck(), SigmaI_plus_ZtWZ_inv_rand_vec, not_positive_definite,
						cg_max_num_it_, cg_delta_conv_pred_, true, true, num_cg_steps_check, cg_convergence_params_pred_)) {
						CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, RandomVectorPositiveDefinitenessCheck(), SigmaI_plus_ZtWZ_inv_rand_vec, not_positive_definite,
							cg_max_num_it_, cg_delta_conv_pred_, true, ZERO_RHS_CG_THRESHOLD, true, cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_,
							P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_check, cg_convergence_params_pred_);
					}
					if (not_positive_definite) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, MessageNotPositiveDefiniteCG(), approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (calc_mll && !has_NA_or_Inf) {//calculate determinant term for approx_marginal_ll
					//Generate random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I
					if (!saved_rand_vec_trace_) {
						//Generate t (= num_rand_vec_trace_) random vectors
						rand_vec_trace_I_.resize(dim_mode_, num_rand_vec_trace_);
						GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I_);
						if (reuse_rand_vec_trace_) {
							saved_rand_vec_trace_ = true;
						}
						rand_vec_trace_P_.resize(dim_mode_, num_rand_vec_trace_);
						SigmaI_plus_ZtWZ_inv_RV_.resize(dim_mode_, num_rand_vec_trace_);
					}
					double log_det_SigmaI_plus_ZtWZ = 0.;
					//Stochastic Lanczos quadrature
					CHECK(rand_vec_trace_I_.cols() == num_rand_vec_trace_);
					CHECK(rand_vec_trace_P_.cols() == num_rand_vec_trace_);
					CHECK(rand_vec_trace_I_.rows() == dim_mode_);
					CHECK(rand_vec_trace_P_.rows() == dim_mode_);
					//Get random vectors (z_1, ..., z_t) with Cov(z_i) = P:
					if (cg_preconditioner_type_ == "incomplete_cholesky") {
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							rand_vec_trace_P_.col(i) = L_SigmaI_plus_ZtWZ_rm_ * rand_vec_trace_I_.col(i);
						}
					}
					else if (cg_preconditioner_type_ == "ssor") {
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							rand_vec_trace_P_.col(i) = P_SSOR_L_D_sqrt_inv_rm_ * rand_vec_trace_I_.col(i);
						}
					}
					else if (cg_preconditioner_type_ == "diagonal") {
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							rand_vec_trace_P_.col(i) = SigmaI_plus_ZtWZ_inv_diag_.cwiseInverse().cwiseSqrt().asDiagonal() * rand_vec_trace_I_.col(i);
						}
					}
					else if (cg_preconditioner_type_ == "none") {
						rand_vec_trace_P_ = rand_vec_trace_I_;
					}
					else {
						Log::REFatal("FindModePostRandEffCalcMLLGroupedRE: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
					}
					std::vector<vec_t> Tdiags_PI_SigmaI_plus_ZtWZ(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag));
					std::vector<vec_t> Tsubdiags_PI_SigmaI_plus_ZtWZ(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag - 1));
					if (!TryCGTridiagRandomEffectsGPU(Tdiags_PI_SigmaI_plus_ZtWZ, Tsubdiags_PI_SigmaI_plus_ZtWZ, has_NA_or_Inf,
						cg_max_num_it_tridiag, num_cg_steps_tridiag_last_)) {
						CGTridiagRandomEffects(SigmaI_plus_ZtWZ_rm_, rand_vec_trace_P_, Tdiags_PI_SigmaI_plus_ZtWZ, Tsubdiags_PI_SigmaI_plus_ZtWZ,
							SigmaI_plus_ZtWZ_inv_RV_, has_NA_or_Inf, dim_mode_, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_, cg_preconditioner_type_,
							L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_tridiag_last_,
							cg_convergence_params_);
					}
					if (!has_NA_or_Inf) {
						LogDetStochTridiag(Tdiags_PI_SigmaI_plus_ZtWZ, Tsubdiags_PI_SigmaI_plus_ZtWZ, log_det_SigmaI_plus_ZtWZ, dim_mode_, num_rand_vec_trace_);
						// a non-positive eigenvalue of a Lanczos tridiagonal matrix shows that Sigma^-1 + Z^T W Z is not positive definite,
						//	which can happen if W has negative values (observed Hessian) and the mode is not a local maximum
						if (!std::isfinite(log_det_SigmaI_plus_ZtWZ)) {
							has_NA_or_Inf = true;
						}
					}
					if (!has_NA_or_Inf) {
						approx_marginal_ll += 0.5 * (SigmaI.diagonal().array().log().sum() - log_det_SigmaI_plus_ZtWZ);
						if (has_vecchia_gp) {
							approx_marginal_ll += 0.5 * D_inv.diagonal().array().log().sum();
						}
						// Correction for preconditioner
						if (cg_preconditioner_type_ == "incomplete_cholesky") {
							approx_marginal_ll -= L_SigmaI_plus_ZtWZ_rm_.diagonal().array().log().sum();//log|P| = log|L| + log|L^T|
						}
						else if (cg_preconditioner_type_ == "ssor") {
							approx_marginal_ll -= P_SSOR_L_D_sqrt_inv_rm_.diagonal().array().log().sum();//log|P| = log|L| + log|D^-1| + log|L^T|
						}
						else if (cg_preconditioner_type_ == "diagonal") {
							approx_marginal_ll += 0.5 * SigmaI_plus_ZtWZ_inv_diag_.array().log().sum();//log|P| = - log|diag(Sigma^-1 + Z^T W Z)^(-1)|
						}
					}
					else {
						approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
						Log::REDebug(NA_OR_INF_WARNING_);
						na_or_inf_during_last_call_to_find_mode_ = true;
					}
				}//end calculate determinant term for approx_marginal_ll               
			}//end iterative
			else {
				if (information_changes_after_mode_finding_) {
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), false);
					CalcSigmaIPlusZtWZ(*SigmaI_ptr, SigmaI_plus_ZtWZ);
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_grouped_re", SigmaI_plus_ZtWZ);
					{
						GPB_PHASE_TIMER("sparse_chol_factorize");
						chol_fact_SigmaI_plus_ZtWZ_grouped_.factorize(SigmaI_plus_ZtWZ);
					}
					if (chol_fact_SigmaI_plus_ZtWZ_grouped_.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of Sigma^(-1) + Z^T W Z failed when "
							"calculating the Laplace determinant. The observed-Hessian matrix is not positive definite (negative "
							"individual entries of W are permitted) ", approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (!has_NA_or_Inf) {
					approx_marginal_ll += -LogDetCholFactor(chol_fact_SigmaI_plus_ZtWZ_grouped_) + 0.5 * SigmaI.diagonal().array().log().sum();
					if (has_vecchia_gp) {
						approx_marginal_ll += 0.5 * D_inv.diagonal().array().log().sum();
					}
				}
			}//end cholesky
			if (!has_NA_or_Inf) {
				mode_has_been_calculated_ = true;
				na_or_inf_during_last_call_to_find_mode_ = false;
			}
		}
		FinalizeModeFinding(it);
	}//end FindModePostRandEffCalcMLLGroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const double sigma2,
		double& approx_marginal_ll) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		fixed_effects_ = fixed_effects;
		// Initialize variables
		InitializeModeForModeFinding();
		vec_t location_par(dim_location_par_);//location parameter = mode of random effects + fixed effects (+ possibly additional fixed-effects-only blocks)
		double* location_par_ptr_dummy;//not used
		UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		if (MoveModeIntoSupport(y_data, location_par.data())) {
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		}
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		if (iid_model_) {
			approx_marginal_ll = LogLikelihood(y_data, y_data_int, location_par.data());
		}
		else {
			approx_marginal_ll = -0.5 / sigma2 * (mode_.dot(mode_)) + LogLikelihood(y_data, y_data_int, location_par.data());
		}
		double approx_marginal_ll_new = approx_marginal_ll;
		vec_t rhs, mode_update, mode_new;
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		if (iid_model_) CHECK(maxit_mode_newton_ == 0);
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par.data());
			if (it == 0 || information_changes_during_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par.data(), true);
				diag_SigmaI_plus_ZtWZ_ = (information_ll_.array() + 1. / sigma2).matrix();
			}
			//Log::REInfo("it = %d, first_deriv_ll_[0:2] = %g, %g, %g, information_ll_[0:2] = %g, %g, %g", it, 
			//	first_deriv_ll_[0], first_deriv_ll_[1], first_deriv_ll_[2], information_ll_[0], information_ll_[1], information_ll_[2]);//for debugging
			// Calculate rhs for mode update
			rhs = first_deriv_ll_ - mode_ / sigma2;//right hand side for updating mode
			// Update mode and do backtracking line search
			mode_update = (rhs.array() / diag_SigmaI_plus_ZtWZ_.array()).matrix();
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				grad_dot_direction = mode_update.dot(rhs);//rhs = gradient of objective
			}
			double lr_mode = 1.;
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				mode_new = mode_ + lr_mode * mode_update;
				if (kink_cliping_) {
					ApplyKinkClippingAsymLaplace(y_data, fixed_effects, mode_, mode_new);
				}
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr_dummy);
				approx_marginal_ll_new = -0.5 / sigma2 * (mode_new.dot(mode_new)) + LogLikelihood(y_data, y_data_int, location_par.data());// Calculate new objective function
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			//Log::REInfo("it = %d, mode_[0:2] = %g, %g, %g, LogLikelihood = %g", it, mode_[0], mode_[1], mode_[2], LogLikelihood(y_data, y_data_int, location_par.data()));//for debugging
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		}//end mode finding algorithm
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			vec_t Qmode = mode_ / sigma2;
			// Z^T A Z is diagonal for a single grouped random effect, so the SSN system is solved in O(n) without any
			//	factorization: d_j = -g_j / (1 / sigma2 + rho * sum_{i: g(i) = j} A_i)
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				sol = (rhs_H.array() / (W_ssn.array() + 1. / sigma2)).matrix();
				return sol.allFinite();
			};
			auto apply_Q = [&](const vec_t& x, vec_t& out) { out = x / sigma2; };
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, apply_Q, Qmode, location_par, &location_par_ptr_dummy, approx_marginal_ll);
		}
		if (!has_NA_or_Inf) {//calculate determinant
			if (sample_from_posterior_after_mode_finding_ && !iid_model_) {
				Sample_Posterior_LaplaceApprox_OnlyOneGroupedRE();
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par.data());//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			if (!iid_model_) {
				if (information_changes_after_mode_finding_) {
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), false);
					diag_SigmaI_plus_ZtWZ_ = (information_ll_.array() + 1. / sigma2).matrix();
					if ((diag_SigmaI_plus_ZtWZ_.array() <= 0.).any()) {
						LogFatalWithPotentialFisherLaplaceHint(__func__, "negative values found in diag_SigmaI_plus_ZtWZ, must be positive for log-determinant ");
					}
				}
				approx_marginal_ll -= 0.5 * diag_SigmaI_plus_ZtWZ_.array().log().sum() + 0.5 * dim_mode_ * std::log(sigma2);
			}
			mode_has_been_calculated_ = true;
			na_or_inf_during_last_call_to_find_mode_ = false;
		}
		FinalizeModeFinding(it);
		//Log::REInfo("FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale: finished after %d iterations ", it);//for debugging
		//Log::REInfo("mode_[0:2] = %g, %g, %g, LogLikelihood = %g", mode_[0], mode_[1], mode_[2], LogLikelihood(y_data, y_data_int, location_par.data()));//for debugging
	}//end FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLFSVA(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const den_mat_t& sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t& chol_ip_cross_cov,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const den_mat_t& sigma_woodbury,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const den_mat_t& Bt_D_inv_B_cross_cov,
		const den_mat_t& D_inv_B_cross_cov,
		const bool first_update,
		bool calc_mll,
		double& approx_marginal_ll,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
		const den_mat_t& chol_ip_cross_cov_preconditioner,
		const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		fixed_effects_ = fixed_effects;
		const den_mat_t* cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
		int num_ip = (int)((sigma_ip).rows());
		int num_ip_preconditioner = 0;
		CHECK((int)((*cross_cov).rows()) == dim_mode_);
		CHECK((int)((*cross_cov).cols()) == num_ip);
		den_mat_t sigma_ip_stable = sigma_ip;
		sigma_ip_stable.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
		// Initialize variables
		InitializeModeForModeFinding();
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		vec_t rhs, B_mode, D_inv_B_mode, B_t_D_inv_B_mode, cross_cov_B_t_D_inv_B_mode,
			wood_inv_cross_cov_B_t_D_inv_B_mode, mode_new, mode_update(dim_mode_), mode_update_part(dim_mode_);
		//Convert to row-major for parallelization
		D_inv_rm_ = sp_mat_rm_t(D_inv);
		CalcRowMajorBAndBtD({ &B }, D_inv_rm_.diagonal(), B_rm_, B_t_D_inv_rm_);
		ScaleRows(D_inv_rm_.diagonal(), B_rm_, D_inv_B_rm_);
		++vecchia_factors_version_;
		// Variables when using Cholesky factorization
		sp_mat_t SigmaI, SigmaI_plus_W;
		den_mat_t woodbury_cross_cov_Bt_D_inv_B;
		// Variables when using iterative methods
		int cg_max_num_it = cg_max_num_it_;
		int cg_max_num_it_tridiag = cg_max_num_it_tridiag_;
		den_mat_t sigma_woodbury_woodbury;
		chol_den_mat_t chol_fact_sigma_woodbury_woodbury;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		if (MoveModeIntoSupport(y_data, location_par_ptr)) {
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr);
		}
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		B_mode = B_rm_ * mode_;
		D_inv_B_mode = D_inv_rm_.diagonal().asDiagonal() * B_mode;
		cross_cov_B_t_D_inv_B_mode = Bt_D_inv_B_cross_cov.transpose() * mode_;
		wood_inv_cross_cov_B_t_D_inv_B_mode = chol_fact_sigma_woodbury.solve(cross_cov_B_t_D_inv_B_mode);
		approx_marginal_ll = -0.5 * ((B_mode.dot(D_inv_B_mode)) - cross_cov_B_t_D_inv_B_mode.dot(wood_inv_cross_cov_B_t_D_inv_B_mode)) + LogLikelihood(y_data, y_data_int, location_par_ptr);
		double approx_marginal_ll_new = approx_marginal_ll;
		vec_t W_D_inv, W_D_inv_inv, W_D_inv_sqrt;
		if (matrix_inversion_method_ == "iterative") {
			//Reduce max. number of iterations for the CG in first update
			if (first_update && reduce_cg_max_num_it_first_optim_step_) {
				cg_max_num_it = (int)round(cg_max_num_it_ / 3);
				cg_max_num_it_tridiag = (int)round(cg_max_num_it_tridiag_ / 3);
			}
		}
		if (matrix_inversion_method_ != "iterative") {
			SigmaI = B.transpose() * D_inv * B;
		}
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		vec_t rhs_part, rhs_part1, rhs_part2, W_rhs, information_ll_inv(dim_mode_);
		den_mat_t sigma_woodbury_2;
		chol_den_mat_t chol_fact_sigma_woodbury_2;
		den_mat_t sigma_resid_plus_W_inv_cross_cov;
		D_inv_B_cross_cov_ = D_inv_B_cross_cov;
		den_mat_t chol_fact_SigmaI_plus_ZtWZ_vecchia_cross_cov;
		vec_t diagonal_approx_preconditioner_vecchia(dim_mode_);
		den_mat_t sigma_ip_preconditioner;
		if (matrix_inversion_method_ == "iterative") {
			if (cg_preconditioner_type_ == "fitc") {
				diagonal_approx_preconditioner_.resize(dim_mode_);
				sigma_ip_preconditioner = *(re_comps_ip_preconditioner_cluster_i[0]->GetZSigmaZt());
				sigma_ip_preconditioner.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
				num_ip_preconditioner = (int)((sigma_ip_preconditioner).rows());
				diagonal_approx_preconditioner_vecchia.setZero();
				AddFITCResidualDiagonal(*(re_comps_cross_cov_preconditioner_cluster_i[0]), sigma_ip_preconditioner,
					chol_ip_cross_cov_preconditioner, diagonal_approx_preconditioner_vecchia);
			}
		}
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);
			if (it == 0 || information_changes_during_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
			}
			// Calculate Cholesky factor and update mode
			rhs.array() = information_ll_.array() * mode_.array() + first_deriv_ll_.array();//right hand side for updating mode
			if (matrix_inversion_method_ == "iterative") {
				//Reduce max. number of iterations for the CG in first update
				if (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") {
					if (it == 0 || information_changes_during_mode_finding_) {
						W_D_inv = (InformationForPreconditioner() + D_inv_rm_.diagonal());
						W_D_inv_inv = W_D_inv.cwiseInverse();
						W_D_inv_sqrt = W_D_inv_inv.cwiseSqrt();
						if (cg_preconditioner_type_ == "vifdu") {
							CalcVIFDUWoodbury(sigma_woodbury, cross_cov, chol_fact_sigma_woodbury, W_D_inv_sqrt, GPU_use, sigma_woodbury_woodbury,
								chol_fact_sigma_woodbury_woodbury, "FindModePostRandEffCalcMLLFSVA iterative VIF preconditioner");
						}
					}
					if ((information_ll_.array() > 1e10).any()) {
						has_NA_or_Inf = true;// the inversion of the preconditioner with the Woodbury identity can be numerically unstable when information_ll_ is very large
					}
					else if (!TryCGFVIFLaplaceVecGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, rhs,
						mode_update, has_NA_or_Inf, cg_max_num_it, it == 0, cg_delta_conv_, false, cg_convergence_params_)) {
						CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
							chol_fact_sigma_woodbury_woodbury, rhs, mode_update, has_NA_or_Inf, cg_max_num_it, it == 0, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
							cg_convergence_params_);
					}
				}
				else if (cg_preconditioner_type_ == "fitc") {
					const den_mat_t* cross_cov_preconditioner = re_comps_cross_cov_preconditioner_cluster_i[0]->GetSigmaPtr();
					const int64_t cross_cov_preconditioner_version = re_comps_cross_cov_preconditioner_cluster_i[0]->SigmaVersion();
					if (it == 0 || information_changes_during_mode_finding_) {
						if (HasNegativeValueInformationLogLik()) {
							LogFatalWithPotentialFisherLaplaceHint(__func__, "Negative values found in W (the diagonal Hessian or Fisher "
								"information of the negative log-likelihood). The iterative FITC preconditioner is based on the "
								"positive-definite W^(-1) formulation. Try another preconditioner or the Cholesky decomposition ");
						}
						if (HasZeroValueInformationLogLik()) {
							Log::REFatal("FindModePostRandEffCalcMLLFSVA: 0's found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
								"The iterative FITC preconditioner requires W to be invertible. Try using another preconditioner or the Cholesky decomposition ");
						}
						information_ll_inv.array() = information_ll_.array().inverse();
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < dim_mode_; ++i) {
							diagonal_approx_preconditioner_[i] = diagonal_approx_preconditioner_vecchia[i] + information_ll_inv[i];
						}
						diagonal_approx_inv_preconditioner_ = diagonal_approx_preconditioner_.cwiseInverse();
						den_mat_t sigma_woodbury_preconditioner;
						if (!TryFITCPreconditionerProductGPU(*cross_cov_preconditioner, cross_cov_preconditioner_version,
							diagonal_approx_inv_preconditioner_, nullptr, sigma_woodbury_preconditioner)) {
							GPBoost::matmul_AtDA(*cross_cov_preconditioner, &diagonal_approx_inv_preconditioner_, sigma_woodbury_preconditioner, GPU_use);
						}
						sigma_woodbury_preconditioner += (sigma_ip_preconditioner);
						chol_fact_woodbury_preconditioner_.compute(sigma_woodbury_preconditioner);
						CheckCholeskyFactorization(chol_fact_woodbury_preconditioner_, "FindModePostRandEffCalcMLLFSVA iterative FITC preconditioner");
						++fitc_preconditioner_version_;
					}
					rhs_part1 = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rhs);
					rhs_part = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve(rhs_part1);
					rhs_part2 = (*cross_cov) * (chol_fact_sigma_ip.solve((*cross_cov).transpose() * rhs));
					rhs = rhs_part + rhs_part2;
					if (!TryCGVIFLaplaceSigmaPlusWinvVecGPU(information_ll_inv, chol_ip_cross_cov, cross_cov_preconditioner,
						cross_cov_preconditioner_version, rhs, mode_update_part, has_NA_or_Inf, cg_max_num_it, it == 0)) {
						CGVIFLaplace_Version_SigmaPlusWinvVec(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
							chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, rhs, mode_update_part, has_NA_or_Inf,
							cg_max_num_it, it == 0, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
							cg_convergence_params_);
					}
					mode_update = information_ll_inv.asDiagonal() * mode_update_part;
				}
				if (has_NA_or_Inf) {
					//'mode_update' has not (fully) been calculated and must not be used, and the marginal likelihood is not defined
					approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
					na_or_inf_during_last_call_to_find_mode_ = true;
					Log::REDebug(NA_OR_INF_WARNING_);
					break;
				}
			}//end iterative
			else { // start Cholesky
				information_ll_inv.array() = information_ll_.array().inverse();
				if (it == 0 || information_changes_during_mode_finding_) {
					SigmaI_plus_W = SigmaI;
					SigmaI_plus_W.diagonal().array() += information_ll_.array();
					SigmaI_plus_W.makeCompressed();
					//Calculation of the Cholesky factor is the bottleneck
					if (!chol_fact_pattern_analyzed_) {
						GPB_PHASE_TIMER("sparse_chol_analyze");
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.analyzePattern(SigmaI_plus_W);
						chol_fact_pattern_analyzed_ = true;
					}
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_vecchia_laplace", SigmaI_plus_W);
					{
						GPB_PHASE_TIMER("sparse_chol_factorize");
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.factorize(SigmaI_plus_W);//This is the bottleneck for large data
					}
					if (chol_fact_SigmaI_plus_ZtWZ_vecchia_.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of Sigma^(-1) + W failed in the mode update. ",
							approx_marginal_ll, has_NA_or_Inf);
						break;
					}
					// 'sigma_woodbury_2' depends on the mode only through 'chol_fact_SigmaI_plus_ZtWZ_vecchia_', so it is
					//	calculated under the same condition. Its solve has 'num_ip' right-hand sides and was previously
					//	repeated in every iteration of the mode finding even when W does not change
					sigma_woodbury_2 = (sigma_woodbury) - Bt_D_inv_B_cross_cov.transpose() * chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(Bt_D_inv_B_cross_cov);
					chol_fact_sigma_woodbury_2.compute(sigma_woodbury_2);
					if (chol_fact_sigma_woodbury_2.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of the Woodbury matrix failed in the mode update. ",
							approx_marginal_ll, has_NA_or_Inf);
						break;
					}
				}
				vec_t Sigma_I_rhs = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(rhs);
				vec_t Bt_D_inv_B_cross_cov_T_Sigma_I_rhs = Bt_D_inv_B_cross_cov.transpose() * Sigma_I_rhs;
				vec_t woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs = chol_fact_sigma_woodbury_2.solve(Bt_D_inv_B_cross_cov_T_Sigma_I_rhs);
				vec_t Bt_D_inv_B_cross_cov_woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs = Bt_D_inv_B_cross_cov * woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs;
				vec_t SigmaI_Bt_D_inv_B_cross_cov_woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(Bt_D_inv_B_cross_cov_woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs);
				mode_update = Sigma_I_rhs + SigmaI_Bt_D_inv_B_cross_cov_woodI_Bt_D_inv_B_cross_cov_T_Sigma_I_rhs;
			} // end Cholesky
			// Backtracking line search
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				if (num_sets_re_ > 1) {
					Log::REFatal("The Armijo condition check is currently not implemented when num_sets_re_ > 1 (=multiple parameters related to GPs) ");
				}
				vec_t direction = mode_update - mode_;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				vec_t gradient = B.transpose() * (D_inv * (B * direction)) -
					Bt_D_inv_B_cross_cov * (chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * direction)) +
					information_ll_.asDiagonal() * direction;//gradient = (Sigma^-1 + W) * direction (Sigma^-1 calculated with Woodbury), direction = (Sigma^-1 + W)^-1 * gradient
				grad_dot_direction = direction.dot(gradient);
			}
			double lr_mode = 1.;
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				if (ih == 0) {
					mode_new = mode_update;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				}
				else {
					mode_new = (1 - lr_mode) * mode_ + lr_mode * mode_update;
				}
				if (kink_cliping_) {
					ApplyKinkClippingAsymLaplace(y_data, fixed_effects, mode_, mode_new);
				}
				CapChangeModeUpdateNewton(mode_new);
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr); // Update location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
				B_mode = B * mode_new;
				cross_cov_B_t_D_inv_B_mode = Bt_D_inv_B_cross_cov.transpose() * mode_new;
				wood_inv_cross_cov_B_t_D_inv_B_mode = chol_fact_sigma_woodbury.solve(cross_cov_B_t_D_inv_B_mode);
				approx_marginal_ll_new = -0.5 * ((B_mode.dot(D_inv * B_mode)) - cross_cov_B_t_D_inv_B_mode.dot(wood_inv_cross_cov_B_t_D_inv_B_mode)) + LogLikelihood(y_data, y_data_int, location_par_ptr);
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		} // end loop for mode finding
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			// Sigma^-1 = B^T D^-1 B - (B^T D^-1 B Sigma_nm) sigma_woodbury^-1 (B^T D^-1 B Sigma_nm)^T
			auto apply_Q = [&](const vec_t& x, vec_t& out) {
				out = B_t_D_inv_rm_ * (B_rm_ * x) -
					Bt_D_inv_B_cross_cov * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * x);
			};
			vec_t Qmode;
			apply_Q(mode_, Qmode);
			chol_cholmod_sp_mat_t chol_fact_ssn;
			chol_den_mat_t chol_fact_sigma_woodbury_ssn;
			bool chol_fact_ssn_pattern_analyzed = false;
			vec_t W_ssn_prev;
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				if (matrix_inversion_method_ == "iterative") {
					auto apply_H = [&](const vec_t& x, vec_t& out) {
						apply_Q(x, out);
						out += W_ssn.cwiseProduct(x);
					};
					// VADU preconditioner, see the identical block of 'FindModePostRandEffCalcMLLVecchia'. The low-rank
					//	correction of the full-scale approximation is dropped here, so that 'P = B^T (D^-1 + W) B'; the
					//	FITC preconditioner of the Laplace approximation cannot be used at all, since it relies on W^-1
					//	and the active-set curvature contains exact zeros
					sp_mat_rm_t D_inv_plus_W_B_rm;
					ScaleRows(D_inv_rm_.diagonal() + W_ssn, B_rm_, D_inv_plus_W_B_rm);
					auto apply_P_inv = [&](const vec_t& v_in, vec_t& v_out) {
						const vec_t Bt_inv_v = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(v_in);
						v_out = D_inv_plus_W_B_rm.template triangularView<Eigen::UpLoType::Lower>().solve(Bt_inv_v);
					};
					return SolveSSNALMCG(apply_H, apply_P_inv, rhs_H, sol);
				}
				// The generalized Hessian only changes when the active set or the penalty 'rho' change. Its factorization
				//	is the dominant cost of a semismooth Newton step and is reused whenever 'W_ssn' is unchanged, which
				//	happens as soon as the active set has settled (usually after a few steps)
				if (W_ssn_prev.size() != W_ssn.size() || (W_ssn_prev.array() != W_ssn.array()).any()) {
					sp_mat_t SigmaI_plus_A = SigmaI;
					SigmaI_plus_A.diagonal().array() += W_ssn.array();
					SigmaI_plus_A.makeCompressed();
					if (!chol_fact_ssn_pattern_analyzed) {
						chol_fact_ssn.analyzePattern(SigmaI_plus_A);
						chol_fact_ssn_pattern_analyzed = true;
					}
					chol_fact_ssn.factorize(SigmaI_plus_A);
					if (chol_fact_ssn.info() != Eigen::Success) {
						return false;
					}
					// (B^T D^-1 B + W - C W_wood^-1 C^T)^-1 with C = Bt_D_inv_B_cross_cov, by the Woodbury identity
					den_mat_t sigma_woodbury_ssn = sigma_woodbury - Bt_D_inv_B_cross_cov.transpose() * chol_fact_ssn.solve(Bt_D_inv_B_cross_cov);
					chol_fact_sigma_woodbury_ssn.compute(sigma_woodbury_ssn);
					if (chol_fact_sigma_woodbury_ssn.info() != Eigen::Success) {
						return false;
					}
					W_ssn_prev = W_ssn;
				}
				const vec_t aux = chol_fact_ssn.solve(rhs_H);
				sol = aux + chol_fact_ssn.solve(Bt_D_inv_B_cross_cov *
					chol_fact_sigma_woodbury_ssn.solve(Bt_D_inv_B_cross_cov.transpose() * aux));
				return sol.allFinite();
			};
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, apply_Q, Qmode, location_par, &location_par_ptr, approx_marginal_ll);
		}
		if (!has_NA_or_Inf) {//calculate determinant
			mode_has_been_calculated_ = true;
			na_or_inf_during_last_call_to_find_mode_ = false;
			if (sample_from_posterior_after_mode_finding_) {
				Sample_Posterior_LaplaceApprox_FSVA(cross_cov, Bt_D_inv_B_cross_cov, sigma_woodbury, chol_fact_sigma_woodbury,
					chol_fact_sigma_ip, chol_fact_sigma_woodbury_2, chol_ip_cross_cov, re_comps_cross_cov_preconditioner_cluster_i);
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			if (information_changes_after_mode_finding_) {
				if (matrix_inversion_method_ == "iterative") {
					information_ll_mode_finding_ = information_ll_;// see 'InformationForPreconditioner()'
				}
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, false);
			}
			if (matrix_inversion_method_ == "iterative") {
				// The preconditioners that work with Sigma^-1 + W and not with W^-1 can be used when the observed Hessian W has
				//	negative values, see 'PreconditionerRequiresPositiveInformation()' and 'InformationForPreconditioner()'.
				//	Sigma^-1 + W is then only positive definite if the mode is a local maximum of the approximated posterior
				if (PreconditionerRequiresPositiveInformation() && HasNegativeValueInformationLogLikOnDataScale()) {
					LogFatalWithPotentialFisherLaplaceHint(__func__, MessageNegativeInformationPreconditioner().c_str());
				}
				if (!PreconditionerRequiresPositiveInformation() && HasNegativeValueInformationLogLik()) {
					// diag(Sigma^-1) = diag(B^T D^-1 B) - diag(B^T D^-1 B Sigma_nm sigma_woodbury^-1 Sigma_mn B^T D^-1 B)
					den_mat_t L_inv_cross_cov_T_Bt_D_inv_B;
					TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury,
						Bt_D_inv_B_cross_cov.transpose(), L_inv_cross_cov_T_Bt_D_inv_B, false);
					const vec_t D_inv_diag = D_inv_rm_.diagonal();// a copy, see 'SigmaIPlusWVecchiaHasNonPositiveDiagonal()'
					const vec_t diag_SigmaI_plus_W = sp_mat_rm_t(B_rm_.cwiseAbs2()).transpose() * D_inv_diag -
						L_inv_cross_cov_T_Bt_D_inv_B.colwise().squaredNorm().transpose() + information_ll_;
					if (HasNonPositiveOrNonFiniteValue(diag_SigmaI_plus_W)) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Sigma^(-1) + W is not positive definite (it has a non-positive "
							"diagonal entry) ", approx_marginal_ll, has_NA_or_Inf);
					}
					// A positive diagonal does not imply that Sigma^-1 + W is positive definite. The stochastic Lanczos quadrature for
					//	the marginal likelihood shows this, and otherwise (e.g., for predictions) it is checked with the conjugate
					//	gradient algorithm, as the Cholesky factorization of the 'cholesky' method does
					if (!calc_mll && !has_NA_or_Inf) {
						vec_t SigmaI_plus_W_inv_rand_vec(dim_mode_);
						bool not_positive_definite = false;
						if (!TryCGFVIFLaplaceVecGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury,
							RandomVectorPositiveDefinitenessCheck(), SigmaI_plus_W_inv_rand_vec, not_positive_definite, cg_max_num_it_, true,
							cg_delta_conv_pred_, true, cg_convergence_params_pred_)) {
							CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
								chol_fact_sigma_woodbury_woodbury, RandomVectorPositiveDefinitenessCheck(), SigmaI_plus_W_inv_rand_vec, not_positive_definite,
								cg_max_num_it_, true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true, cg_convergence_params_pred_);
						}
						if (not_positive_definite) {
							SetNAOrInfFailedCholeskyModeFinding(__func__, MessageNotPositiveDefiniteCG(), approx_marginal_ll, has_NA_or_Inf);
						}
					}
				}
				if (calc_mll && !has_NA_or_Inf) {//calculate determinant term for approx_marginal_ll
					//Generate random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I
					if (!saved_rand_vec_trace_) {
						rand_vec_trace_I2_.resize(dim_mode_, num_rand_vec_trace_);
						rand_vec_trace_I_.resize(dim_mode_, num_rand_vec_trace_);
						GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I2_);
						SigmaI_plus_W_inv_Z_.resize(dim_mode_, num_rand_vec_trace_);
						if (cg_preconditioner_type_ == "vifdu") {
							rand_vec_trace_P_.resize(num_ip, num_rand_vec_trace_);
							rand_vec_trace_I3_.resize(dim_mode_, num_rand_vec_trace_);
							GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_P_);
							GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I3_);
						}
						else if (cg_preconditioner_type_ == "fitc") {
							rand_vec_trace_P_.resize(num_ip_preconditioner, num_rand_vec_trace_);
							GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_P_);
						}
						if (reuse_rand_vec_trace_) {
							saved_rand_vec_trace_ = true;
						}
					}
					else {
						// the inducing points can have been redetermined and their number can have changed (cover tree)
						const int rank_low_rank_probes = (cg_preconditioner_type_ == "vifdu") ? num_ip :
							((cg_preconditioner_type_ == "fitc") ? num_ip_preconditioner : 0);
						if (rank_low_rank_probes > 0 && (int)rand_vec_trace_P_.rows() != rank_low_rank_probes) {
							rand_vec_trace_P_.resize(rank_low_rank_probes, num_rand_vec_trace_);
							GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_P_);
						}
					}
					if (cg_preconditioner_type_ == "vifdu") {
						// B^T * W^1/2 * rand_vec, W of the preconditioner, see 'InformationForPreconditioner()'
						den_mat_t Bt_W_sqrt_rand_vec_trace(dim_mode_, num_rand_vec_trace_);
						vec_t information_ll_sqrt = InformationForPreconditioner().cwiseSqrt();
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							Bt_W_sqrt_rand_vec_trace.col(i) = B_rm_.transpose() * information_ll_sqrt.cwiseProduct(rand_vec_trace_I2_.col(i));
						}
						// Sigma^1/2 * rand_vec
						den_mat_t Sigma_sqrt_rand_vec = chol_ip_cross_cov.transpose() * rand_vec_trace_P_;
						vec_t D_sqrt = D_inv_rm_.diagonal().cwiseInverse().cwiseSqrt();
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							Sigma_sqrt_rand_vec.col(i) += B_rm_.triangularView<Eigen::UpLoType::UnitLower>().solve(D_sqrt.cwiseProduct(rand_vec_trace_I3_.col(i)));
						}
						// Sigma^-1 * Sigma^1/2 * rand_vec
						den_mat_t Bt_D_inv_Sigma_sqrt_rand_vec(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							Bt_D_inv_Sigma_sqrt_rand_vec.col(i) = B_t_D_inv_rm_ * (B_rm_ * Sigma_sqrt_rand_vec.col(i));
						}
						den_mat_t Sigma_inv_Sigma_sqrt_rand_vec = Bt_D_inv_Sigma_sqrt_rand_vec - Bt_D_inv_B_cross_cov * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * Bt_D_inv_Sigma_sqrt_rand_vec);
						Bt_D_inv_Sigma_sqrt_rand_vec.resize(0, 0);
						// P^1/2 * rand_vec
						rand_vec_trace_I_ = Bt_W_sqrt_rand_vec_trace + Sigma_inv_Sigma_sqrt_rand_vec;
						Bt_W_sqrt_rand_vec_trace.resize(0, 0);
						Sigma_inv_Sigma_sqrt_rand_vec.resize(0, 0);
					}
					else if (cg_preconditioner_type_ == "fitc") {
						rand_vec_trace_I_ = diagonal_approx_preconditioner_.cwiseSqrt().asDiagonal() * rand_vec_trace_I2_ + chol_ip_cross_cov_preconditioner.transpose() * rand_vec_trace_P_;
					}
					else {
						rand_vec_trace_I_ = rand_vec_trace_I2_;
					}
					if (information_changes_after_mode_finding_) {
						W_D_inv = (InformationForPreconditioner() + D_inv_rm_.diagonal());
						W_D_inv_inv = W_D_inv.cwiseInverse();
						W_D_inv_sqrt = W_D_inv_inv.cwiseSqrt();
						if (cg_preconditioner_type_ == "vifdu") {
							CalcVIFDUWoodbury(sigma_woodbury, cross_cov, chol_fact_sigma_woodbury, W_D_inv_sqrt, GPU_use, sigma_woodbury_woodbury_,
								chol_fact_sigma_woodbury_woodbury_, "FindModePostRandEffCalcMLLFSVA iterative determinant preconditioner");
						}
					}
					else if (cg_preconditioner_type_ == "vifdu") {
						// W is the same as in the last mode update, and so is the Woodbury matrix of the preconditioner
						sigma_woodbury_woodbury_ = sigma_woodbury_woodbury;
						chol_fact_sigma_woodbury_woodbury_ = chol_fact_sigma_woodbury_woodbury;
					}
					double log_det_Sigma_W_plus_I;
					CalcLogDetStochFSVA(dim_mode_, cg_max_num_it_tridiag, chol_fact_sigma_woodbury, chol_ip_cross_cov, chol_fact_sigma_ip, chol_fact_sigma_ip_preconditioner,
						cross_cov, re_comps_cross_cov_preconditioner_cluster_i, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_, W_D_inv,
						has_NA_or_Inf, log_det_Sigma_W_plus_I);
					if (has_NA_or_Inf) {
						approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
						Log::REDebug(NA_OR_INF_WARNING_);
						na_or_inf_during_last_call_to_find_mode_ = true;
					}
					else {
						approx_marginal_ll -= 0.5 * log_det_Sigma_W_plus_I;
					}
				}//end calculate determinant term for approx_marginal_ll
			}//end iterative
			else {
				if (information_changes_after_mode_finding_) {
					SigmaI_plus_W = SigmaI;
					SigmaI_plus_W.diagonal().array() += information_ll_.array();
					SigmaI_plus_W.makeCompressed();
					if (!chol_fact_pattern_analyzed_) {
						GPB_PHASE_TIMER("sparse_chol_analyze");
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.analyzePattern(SigmaI_plus_W);
						chol_fact_pattern_analyzed_ = true;
					}
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_vecchia_laplace", SigmaI_plus_W);
					{
						GPB_PHASE_TIMER("sparse_chol_factorize");
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.factorize(SigmaI_plus_W);
					}
					if (chol_fact_SigmaI_plus_ZtWZ_vecchia_.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization failed because the matrix is not positive "
							"definite or contains non-finite values ", approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (!has_NA_or_Inf) {
					TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, den_mat_t, den_mat_t>(chol_fact_SigmaI_plus_ZtWZ_vecchia_,
						Bt_D_inv_B_cross_cov, chol_fact_SigmaI_plus_ZtWZ_vecchia_cross_cov, false);
					den_mat_t cross_cov_gram;
					CalcAtDA(chol_fact_SigmaI_plus_ZtWZ_vecchia_cross_cov, nullptr, cross_cov_gram);
					sigma_woodbury_woodbury_ = sigma_woodbury - cross_cov_gram;
					chol_fact_sigma_woodbury_woodbury_.compute(sigma_woodbury_woodbury_);
					if (chol_fact_sigma_woodbury_woodbury_.info() != Eigen::Success) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of the Woodbury matrix of the determinant failed. ",
							approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (!has_NA_or_Inf) {
					approx_marginal_ll += -LogDetCholFactor(chol_fact_SigmaI_plus_ZtWZ_vecchia_) + 0.5 * D_inv.diagonal().array().log().sum();
					approx_marginal_ll += LogDetCholFactor(chol_fact_sigma_ip);
					approx_marginal_ll -= LogDetCholFactor(chol_fact_sigma_woodbury_woodbury_);
				}
			}
		}
		FinalizeModeFinding(it);
		//Log::REInfo("FindModePostRandEffCalcMLLFSVA: finished after %d iterations, mode_[0:2] = %g, %g, %g ", it, mode_[0], mode_[1], mode_[2]);//for debugging
	}//end FindModePostRandEffCalcMLLFSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLVecchia(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		std::map<int, sp_mat_t>& B,
		std::map<int, sp_mat_t>& D_inv,
		const bool first_update,
		const den_mat_t& Sigma_L_k,
		bool calc_mll,
		double& approx_marginal_ll,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const den_mat_t& chol_ip_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_ip,
		data_size_t cluster_i,
		REModelTemplate<T_mat, T_chol>* re_model) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		fixed_effects_ = fixed_effects;
		// Initialize variables
		InitializeModeForModeFinding();
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		vec_t rhs, B_mode, mode_new, mode_update(dim_mode_);
		// Variables when using Cholesky factorization
		sp_mat_t SigmaI, SigmaI_plus_W;
		// Variables when using iterative methods
		int cg_max_num_it = cg_max_num_it_;
		int cg_max_num_it_tridiag = cg_max_num_it_tridiag_;
		den_mat_t I_k_plus_Sigma_L_kt_W_Sigma_L_k;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		if (MoveModeIntoSupport(y_data, location_par_ptr)) {
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr);
		}
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		approx_marginal_ll = LogLikelihood(y_data, y_data_int, location_par_ptr);
		if (num_sets_re_ == 1) {
			B_mode = B[0] * mode_;
			approx_marginal_ll += -0.5 * (B_mode.dot(D_inv[0] * B_mode));
		}
		else {
			CHECK((int)B.size() == num_sets_re_);
			CHECK(dim_mode_ == num_sets_re_ * dim_mode_per_set_re_);
			B_mode = vec_t(dim_mode_);
			for (int igp = 0; igp < num_sets_re_; ++igp) {
				B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_) = B[igp] * (mode_.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_));
				approx_marginal_ll += -0.5 * ((B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_)).dot(D_inv[igp] * (B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_))));
			}
		}
		double approx_marginal_ll_new = approx_marginal_ll;
		if (matrix_inversion_method_ == "iterative") {
			if (num_sets_re_ > 1) {
				if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" ||
					cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "vecchia_response") {
					Log::REFatal("'iterative' methods with the '%s' preconditioner are currently not implemented for a '%s' likleihood ",
						cg_preconditioner_type_.c_str(), likelihood_type_.c_str());
				}
			}
			//Reduce max. number of iterations for the CG in first update
			if (first_update && reduce_cg_max_num_it_first_optim_step_) {
				cg_max_num_it = (int)round(cg_max_num_it_ / 3);
				cg_max_num_it_tridiag = (int)round(cg_max_num_it_tridiag_ / 3);
			}
			//Convert to row-major for parallelization, with B and D^-1 block-diagonal for several sets of random effects
			{
				GPB_PHASE_TIMER("vecchia_laplace_row_major_factors");
				std::vector<const sp_mat_t*> B_blocks(num_sets_re_);
				vec_t D_inv_diag(dim_mode_);
				for (int igp = 0; igp < num_sets_re_; ++igp) {
					B_blocks[igp] = &B[igp];
					D_inv_diag.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_) = D_inv[igp].diagonal();
				}
				D_inv_rm_ = D_inv_diag.asDiagonal();
				CalcRowMajorBAndBtD(B_blocks, D_inv_diag, B_rm_, B_t_D_inv_rm_);
			}
			++vecchia_factors_version_;
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				//Store as class variable
				Sigma_L_k_ = Sigma_L_k;
				I_k_plus_Sigma_L_kt_W_Sigma_L_k.resize(Sigma_L_k_.cols(), Sigma_L_k_.cols());
			}
			else if (cg_preconditioner_type_ == "fitc") {
				chol_fact_sigma_ip_ = chol_fact_sigma_ip;
				chol_ip_cross_cov_ = chol_ip_cross_cov;
				sigma_ip_stable_ = *(re_comps_ip_cluster_i[0]->GetZSigmaZt());
				sigma_ip_stable_.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
			}
		}
		if (matrix_inversion_method_ != "iterative" ||
			(matrix_inversion_method_ == "iterative" && cg_preconditioner_type_ == "incomplete_cholesky")) {
			if (num_sets_re_ == 1) {
				SigmaI = B[0].transpose() * D_inv[0] * B[0];
			}
			else {
				sp_mat_t SigmaI_1 = B[0].transpose() * D_inv[0] * B[0];
				sp_mat_t SigmaI_2 = B[1].transpose() * D_inv[1] * B[1];
				GPBoost::CreatSparseBlockDiagonalMartix<sp_mat_t>(SigmaI_1, SigmaI_2, SigmaI);
				CHECK(SigmaI.cols() == dim_mode_);
				CHECK(SigmaI.rows() == dim_mode_);
			}
		}
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);
			if (it == 0 || information_changes_during_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
			}
			// Calculate Cholesky factor and update mode
			if (information_has_off_diagonal_) {
				rhs = information_ll_mat_ * mode_ + first_deriv_ll_;//right hand side for updating mode
			}
			else {
				rhs.array() = information_ll_.array() * mode_.array() + first_deriv_ll_.array();//right hand side for updating mode
			}
			if (matrix_inversion_method_ == "iterative") {
				bool calculate_preconditioners = it == 0 || information_changes_during_mode_finding_;
				cg_runs_for_newton_step_ = true;// see 'RecordCGRun()'
				Inv_SigmaI_plus_ZtWZ_Vecchia_iterative(cg_max_num_it, I_k_plus_Sigma_L_kt_W_Sigma_L_k, SigmaI, SigmaI_plus_W, B[0], has_NA_or_Inf,
					re_comps_cross_cov_cluster_i, cluster_i, re_model, rhs, mode_update, it == 0, calculate_preconditioners);
				cg_runs_for_newton_step_ = false;
				if (has_NA_or_Inf) {
					//'mode_update' has not (fully) been calculated and must not be used, and the marginal likelihood is not defined
					approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
					na_or_inf_during_last_call_to_find_mode_ = true;
					Log::REDebug(NA_OR_INF_WARNING_);
					break;
				}
			} //end iterative
			else { // start Cholesky 
				if (it == 0 || information_changes_during_mode_finding_) {
					SigmaI_plus_W = SigmaI;
					if (information_has_off_diagonal_) {
						SigmaI_plus_W += information_ll_mat_;
					}
					else {
						SigmaI_plus_W.diagonal().array() += information_ll_.array();
					}
					SigmaI_plus_W.makeCompressed();
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_vecchia_laplace", SigmaI_plus_W);
					//Calculation of the Cholesky factor is the bottleneck
					if (!FactorizeSigmaIPlusWVecchia(SigmaI_plus_W)) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of Sigma^(-1) + W failed in the mode update. ",
							approx_marginal_ll, has_NA_or_Inf);
						break;
					}
				}
				//Log::REInfo("SigmaI_plus_W: number non zeros = %d", (int)SigmaI_plus_W.nonZeros());//only for debugging
				//Log::REInfo("chol_fact_SigmaI_plus_ZtWZ: Number non zeros = %d", (int)((sp_mat_t)chol_fact_SigmaI_plus_ZtWZ_vecchia_.matrixL()).nonZeros());//only for debugging
				mode_update = SolveSigmaIPlusWVecchia(SigmaI_plus_W, rhs);
			} // end Cholesky
			// Backtracking line search
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				if (num_sets_re_ > 1) {
					Log::REFatal("The Armijo condition check is currently not implemented when num_sets_re_ > 1 (=multiple parameters related to GPs) ");
				}
				vec_t direction = mode_update - mode_;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				vec_t gradient = B[0].transpose() * (D_inv[0] * (B[0] * direction)) + information_ll_.asDiagonal() * direction;//gradient = (Sigma^-1 + W) * direction, direction = (Sigma^-1 + W)^-1 * gradient
				grad_dot_direction = direction.dot(gradient);
			}
			double lr_mode = 1.;
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				if (ih == 0) {
					mode_new = mode_update;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				}
				else {
					mode_new = (1 - lr_mode) * mode_ + lr_mode * mode_update;
				}
				if (kink_cliping_) {
					ApplyKinkClippingAsymLaplace(y_data, fixed_effects, mode_, mode_new);
				}
				CapChangeModeUpdateNewton(mode_new);
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr); // Update location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
				approx_marginal_ll_new = LogLikelihood(y_data, y_data_int, location_par_ptr);
				if (num_sets_re_ == 1) {
					B_mode = B[0] * mode_new;
					approx_marginal_ll_new += -0.5 * (B_mode.dot(D_inv[0] * B_mode));
				}
				else {
					for (int igp = 0; igp < num_sets_re_; ++igp) {
						B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_) = B[igp] * (mode_new.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_));
						approx_marginal_ll_new += -0.5 * ((B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_)).dot(D_inv[igp] * (B_mode.segment(dim_mode_per_set_re_ * igp, dim_mode_per_set_re_))));
					}
				}
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		} // end loop for mode finding
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			const bool ssn_has_SigmaI = ((int)SigmaI.rows() == dim_mode_);// 'SigmaI' is not formed for most iterative variants
			auto apply_Q = [&](const vec_t& x, vec_t& out) {
				if (ssn_has_SigmaI) {
					out = SigmaI * x;
				}
				else {
					out = B_t_D_inv_rm_ * (B_rm_ * x);// Sigma^-1 = B^T D^-1 B
				}
			};
			vec_t Qmode;
			apply_Q(mode_, Qmode);
			chol_cholmod_sp_mat_t chol_fact_ssn;
			bool chol_fact_ssn_pattern_analyzed = false;
			vec_t W_ssn_prev;
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				if (matrix_inversion_method_ == "iterative") {
					auto apply_H = [&](const vec_t& x, vec_t& out) {
						apply_Q(x, out);
						out += W_ssn.cwiseProduct(x);
					};
					// VADU preconditioner 'P = B^T (D^-1 + W) B', applied as 'P^-1 r = B^-1 (D^-1 + W)^-1 B^-T r'.
					//	It only needs 'D^-1 + W > 0', which holds even where the active-set curvature is exactly zero,
					//	and unlike the diagonal of the system it keeps the Vecchia structure of the prior precision.
					//	'(D^-1 + W) B' is rebuilt for every solve because W changes at every semismooth Newton step;
					//	that is one sparse scaling, of the same order as a single conjugate gradient iteration.
					//	Two alternatives were implemented and measured against it and are not used. An SSOR factor of
					//	'Sigma^-1 + rho I' needs 331 conjugate gradient iterations per solve at n = 2000 and does not
					//	converge at all at n = 20000. A zero fill-in incomplete Cholesky of the same matrix is a much
					//	better preconditioner in iteration count, 2 to 4 iterations per solve against 29 to 65 for VADU,
					//	but its factor lives on the sparsity pattern of 'Sigma^-1 = B^T D^-1 B', which is about an order
					//	of magnitude denser than that of B, so each application costs proportionally more and the 43 to
					//	48 percent saving in iterations does not translate into time (1.63 against 1.60 seconds at
					//	n = 2000, 39.5 against 45.2 at n = 20000, and there with a mode that failed to certify).
					//	Both were only ever candidates for the ADMM phase, whose penalty is fixed so that a factor could
					//	be built once; for the semismooth Newton phase the curvature changes at every step
					//	An exact sparse Cholesky solve of the ADMM system was also measured at n = 5000. It followed the
					//	same KKT trajectory as VADU-CG at relative tolerance 1e-6 and took 1.28 instead of 5.69 seconds,
					//	including assembly and factorization. It is not used on this branch because explicitly forming
					//	'Sigma^-1 = B^T D^-1 B' and its factor can have much larger fill and memory consumption, which
					//	would violate the scalability expected from 'matrix_inversion_method = iterative'. The VADU solve
					//	therefore uses a phase-specific relative tolerance: the previous 1e-2 stalled at KKT 2.1e-2,
					//	whereas 'CG_REL_TOL_ADMM_ALONE_ = 1e-6' matched Cholesky at KKT 1.5e-5 after 200 iterations. When
					//	the phase only warm starts the semismooth Newton iterations it does not need to converge on its
					//	own and uses the looser 'CG_REL_TOL_ADMM_WARM_START_'
					sp_mat_rm_t D_inv_plus_W_B_rm;
					ScaleRows(D_inv_rm_.diagonal() + W_ssn, B_rm_, D_inv_plus_W_B_rm);
					auto apply_P_inv = [&](const vec_t& v_in, vec_t& v_out) {
						const vec_t Bt_inv_v = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(v_in);
						v_out = D_inv_plus_W_B_rm.template triangularView<Eigen::UpLoType::Lower>().solve(Bt_inv_v);
					};
					return SolveSSNALMCG(apply_H, apply_P_inv, rhs_H, sol);
				}
				// The generalized Hessian only changes when the active set or the penalty 'rho' change. Its factorization
				//	is the dominant cost of a semismooth Newton step and is reused whenever 'W_ssn' is unchanged, which
				//	happens as soon as the active set has settled (usually after a few steps)
				if (W_ssn_prev.size() != W_ssn.size() || (W_ssn_prev.array() != W_ssn.array()).any()) {
					sp_mat_t SigmaI_plus_A = SigmaI;
					SigmaI_plus_A.diagonal().array() += W_ssn.array();//the sparsity pattern is unchanged, so the symbolic analysis can be reused
					SigmaI_plus_A.makeCompressed();
					if (!chol_fact_ssn_pattern_analyzed) {
						chol_fact_ssn.analyzePattern(SigmaI_plus_A);
						chol_fact_ssn_pattern_analyzed = true;
					}
					chol_fact_ssn.factorize(SigmaI_plus_A);
					if (chol_fact_ssn.info() != Eigen::Success) {
						return false;
					}
					W_ssn_prev = W_ssn;
				}
				sol = chol_fact_ssn.solve(rhs_H);
				return sol.allFinite();
			};
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, apply_Q, Qmode, location_par, &location_par_ptr, approx_marginal_ll);
		}
		if (!has_NA_or_Inf) {//calculate determinant
			mode_has_been_calculated_ = true;
			na_or_inf_during_last_call_to_find_mode_ = false;
			if (sample_from_posterior_after_mode_finding_) {
				Sample_Posterior_LaplaceApprox_Vecchia(re_comps_cross_cov_cluster_i);
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			if (information_changes_after_mode_finding_) {
				if (matrix_inversion_method_ == "iterative") {
					information_ll_mode_finding_ = information_ll_;// see 'InformationForPreconditioner()'
				}
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, false);
			}
			if (matrix_inversion_method_ == "iterative") {
				// The preconditioners that work with Sigma^-1 + W and not with W^-1 can be used when the observed Hessian W has
				//	negative values, see 'PreconditionerRequiresPositiveInformation()' and 'InformationForPreconditioner()'.
				//	Sigma^-1 + W is then only positive definite if the mode is a local maximum of the approximated posterior
				if (PreconditionerRequiresPositiveInformation() && HasNegativeValueInformationLogLikOnDataScale()) {
					LogFatalWithPotentialFisherLaplaceHint(__func__, MessageNegativeInformationPreconditioner().c_str());
				}
				if (!PreconditionerRequiresPositiveInformation() && SigmaIPlusWVecchiaHasNonPositiveDiagonal()) {
					SetNAOrInfFailedCholeskyModeFinding(__func__, "Sigma^(-1) + W is not positive definite (it has a non-positive "
						"diagonal entry) ", approx_marginal_ll, has_NA_or_Inf);
				}
				// W at the mode is used with W^(-1) for the determinant, the gradient, and predictions
				if (PreconditionerRequiresPositiveInformation() && InformationLogLikHasNonInvertibleValue()) {
					SetNAOrInfFailedCholeskyModeFinding(__func__, MessageNonInvertibleInformationPreconditioner().c_str(),
						approx_marginal_ll, has_NA_or_Inf);
				}
				// A positive diagonal does not imply that Sigma^-1 + W is positive definite. The stochastic Lanczos quadrature for the
				//	marginal likelihood shows this, and otherwise (e.g., for predictions) it is checked with the conjugate gradient
				//	algorithm, as the Cholesky factorization of the 'cholesky' method does
				if (!calc_mll && !has_NA_or_Inf && HasNegativeValueInformationLogLik()) {
					vec_t SigmaI_plus_W_inv_rand_vec(dim_mode_);
					bool not_positive_definite = false;
					Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, RandomVectorPositiveDefinitenessCheck(),
						SigmaI_plus_W_inv_rand_vec, true, not_positive_definite, /*for_prediction=*/true);
					if (not_positive_definite) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, MessageNotPositiveDefiniteCG(), approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (calc_mll && !has_NA_or_Inf) {//calculate determinant term for approx_marginal_ll
					//Generate random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I
					// The rank of the preconditioner can differ from 'fitc_piv_chol_preconditioner_rank_' since the method for
					//	selecting the inducing points can determine their number itself (cover tree), and it can change when the
					//	inducing points are redetermined
					int rank_preconditioner = 0;
					if (cg_preconditioner_type_ == "fitc") {
						rank_preconditioner = (int)chol_ip_cross_cov_.rows();
					}
					else if (cg_preconditioner_type_ == "pivoted_cholesky") {
						rank_preconditioner = (int)Sigma_L_k_.cols();
					}
					if (!saved_rand_vec_trace_) {
						//Dependent on the preconditioner: Generate t (= num_rand_vec_trace_) or 2*t random vectors
						if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
							rand_vec_trace_I_.resize(dim_mode_, num_rand_vec_trace_);
							if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc") {
								rand_vec_trace_I2_.resize(rank_preconditioner, num_rand_vec_trace_);
								GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I2_);
							}
							WI_plus_Sigma_inv_Z_.resize(dim_mode_, num_rand_vec_trace_);
						}
						else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
							rand_vec_trace_I_.resize(dim_mode_, num_rand_vec_trace_);
							SigmaI_plus_W_inv_Z_.resize(dim_mode_, num_rand_vec_trace_);
						}
						else {
							Log::REFatal("FindModePostRandEffCalcMLLVecchia: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
						}
						GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I_);
						if (reuse_rand_vec_trace_) {
							saved_rand_vec_trace_ = true;
						}
						rand_vec_trace_P_.resize(dim_mode_, num_rand_vec_trace_);
					}
					else if (rank_preconditioner > 0 && (int)rand_vec_trace_I2_.rows() != rank_preconditioner) {
						// the inducing points of the preconditioner have been redetermined and their number has changed
						rand_vec_trace_I2_.resize(rank_preconditioner, num_rand_vec_trace_);
						GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_trace_I2_);
					}
					double log_det_Sigma_W_plus_I;
					CalcLogDetStochVecchia(dim_mode_, cg_max_num_it_tridiag, I_k_plus_Sigma_L_kt_W_Sigma_L_k, SigmaI, SigmaI_plus_W, B[0], has_NA_or_Inf, log_det_Sigma_W_plus_I,
						re_comps_cross_cov_cluster_i, cluster_i, re_model);
					if (has_NA_or_Inf) {
						approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
						Log::REDebug(NA_OR_INF_WARNING_);
						na_or_inf_during_last_call_to_find_mode_ = true;
					}
					else {
						approx_marginal_ll -= 0.5 * log_det_Sigma_W_plus_I;
					}
				}//end calculate determinant term for approx_marginal_ll
			}//end iterative
			else {
				if (information_changes_after_mode_finding_) {
					SigmaI_plus_W = SigmaI;
					if (information_has_off_diagonal_) {
						SigmaI_plus_W += information_ll_mat_;
					}
					else {
						SigmaI_plus_W.diagonal().array() += information_ll_.array();
					}
					SigmaI_plus_W.makeCompressed();
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_vecchia_laplace", SigmaI_plus_W);
					if (!FactorizeSigmaIPlusWVecchia(SigmaI_plus_W)) {
						SetNAOrInfFailedCholeskyModeFinding(__func__, " (determinant) Cholesky factorization failed because the matrix is "
							"not positive definite or contains non-finite values ", approx_marginal_ll, has_NA_or_Inf);
					}
				}
				if (!has_NA_or_Inf) {
					approx_marginal_ll += -LogDetCholFactSigmaIPlusWVecchia(SigmaI_plus_W);
					for (int igp = 0; igp < num_sets_re_; ++igp) {
						approx_marginal_ll += 0.5 * D_inv[igp].diagonal().array().log().sum();
					}
				}
			}
		}
#ifdef USE_CUDSS
		if (chol_fact_vecchia_on_gpu_only_) {
			SigmaI_plus_W_vecchia_.swap(SigmaI_plus_W);
		}
#endif
		FinalizeModeFinding(it);
		//Log::REInfo("FindModePostRandEffCalcMLLVecchia: finished after %d iterations ", it);//for debugging
		//Log::REInfo("mode_[0:1,(last-1):last] = %g, %g, %g, %g, LogLikelihood = %g", mode_[0], mode_[1], mode_[dim_mode_ - 2], mode_[dim_mode_-1], LogLikelihood(y_data, y_data_int, location_par_ptr));//for debugging
		//Log::REInfo("it = %d, first_deriv_ll_[0:2] = %g, %g, %g, information_ll_[0:2] = %g, %g, %g", it,
		//	first_deriv_ll_[0], first_deriv_ll_[1], first_deriv_ll_[2], information_ll_[0], information_ll_[1], information_ll_[2]);//for debugging
	}//end FindModePostRandEffCalcMLLVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::FindModePostRandEffCalcMLLFITC(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<den_mat_t> sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const den_mat_t* cross_cov,
		const vec_t& fitc_resid_diag,
		double& approx_marginal_ll,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_find_mode");
		ChecksBeforeModeFinding();
		fixed_effects_ = fixed_effects;
		int num_ip = (int)((*sigma_ip).rows());
		CHECK((int)((*cross_cov).rows()) == dim_mode_);
		CHECK((int)((*cross_cov).cols()) == num_ip);
		CHECK((int)fitc_resid_diag.size() == dim_mode_);
		// Initialize variables
		if (InitializeModeForModeFinding()) {
			SigmaI_mode_previous_value_ = SigmaI_mode_;
			vec_t v_aux_mode = chol_fact_sigma_ip.solve((*cross_cov).transpose() * SigmaI_mode_);
			mode_ = ((*cross_cov) * v_aux_mode) + (fitc_resid_diag.asDiagonal() * SigmaI_mode_);//initialize mode with Sigma^(t+1) * a = Sigma^(t+1) * (Sigma^t)^(-1) * mode^t, where t+1 = current iteration. Otherwise the initial approx_marginal_ll is not correct since SigmaI_mode != Sigma^(-1)mode
			// Note: avoid the inversion of Sigma = (cross_cov * sigma_ip^-1 * cross_cov^T + fitc_resid_diag) with the Woodbury formula since fitc_resid_diag can be zero.
			//       This is also the reason why we initilize with mode_ = Sigma * SigmaI_mode_ and not SigmaI_mode_ = Sigma^-1 mode_
		}
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		const bool mode_moved_into_support = MoveModeIntoSupport(y_data, location_par_ptr);
		chol_den_mat_t chol_M_woodbury;
		vec_t Dinv;
		if (kink_cliping_ || mode_moved_into_support) {
			//CHECK((fitc_resid_diag.array() > 0.0).all());
			const double jitter_D = 1e-12 * (1.0 + fitc_resid_diag.cwiseAbs().maxCoeff());
			vec_t D_safe = fitc_resid_diag.array() + jitter_D;
			Dinv = D_safe.array().inverse().matrix();
			den_mat_t M(num_ip, num_ip);
			M = *sigma_ip;
			M.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
			den_mat_t cross_cov_T_Dinv_cross_cov;
			CalcAtDA(*cross_cov, &Dinv, cross_cov_T_Dinv_cross_cov);
			M += cross_cov_T_Dinv_cross_cov;
			chol_M_woodbury.compute(M);
			CheckCholeskyFactorization(chol_M_woodbury, "FindModePostRandEffCalcMLLFITC covariance Woodbury matrix");
		}
		if (mode_moved_into_support) {
			// Sigma^-1 mode with the Woodbury formula, and then mode = Sigma * SigmaI_mode_ so that the initial approx_marginal_ll is exact
			vec_t Dinv_mode = Dinv.array() * mode_.array();
			SigmaI_mode_ = Dinv_mode - Dinv.asDiagonal() * ((*cross_cov) * chol_M_woodbury.solve((*cross_cov).transpose() * Dinv_mode));
			mode_ = ((*cross_cov) * chol_fact_sigma_ip.solve((*cross_cov).transpose() * SigmaI_mode_)) + (fitc_resid_diag.asDiagonal() * SigmaI_mode_);
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr);
		}
		// Initialize objective function (LA approx. marginal likelihood) for use as convergence criterion
		approx_marginal_ll = -0.5 * (SigmaI_mode_.dot(mode_)) + LogLikelihood(y_data, y_data_int, location_par_ptr);
		double approx_marginal_ll_new = approx_marginal_ll;
		vec_t Wsqrt_diag(dim_mode_), sigma_ip_inv_cross_cov_T_rhs(num_ip), rhs(dim_mode_), Wsqrt_Sigma_rhs(dim_mode_), vaux(num_ip), vaux2(num_ip), vaux3(dim_mode_),
			mode_new(dim_mode_), SigmaI_mode_new, DW_plus_I_inv_diag(dim_mode_), SigmaI_mode_update, mode_update, W_times_DW_plus_I_inv_diag;//auxiliary variables for updating mode
		den_mat_t M_aux_Woodbury(num_ip, num_ip); // = sigma_ip + (*cross_cov).transpose() * D_plus_WI_inv_diag.asDiagonal() * (*cross_cov)
		// Start finding mode 
		int it;
		bool terminate_optim = false;
		bool has_NA_or_Inf = false;
		for (it = 0; it < maxit_mode_newton_; ++it) {
			// Calculate first and second derivative of log-likelihood
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);
			if (it == 0 || information_changes_during_mode_finding_) {
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
				if (HasNegativeValueInformationLogLik()) {
					LogFatalWithPotentialFisherLaplaceHint(__func__, "Negative values found in the (diagonal) Hessian (or Fisher "
						"information) of the negative log-likelihood. Cannot have negative values when using the numerically stable "
						"version of Rasmussen and Williams (2006) for mode finding ");
				}
				Wsqrt_diag.array() = information_ll_.array().sqrt();
				DW_plus_I_inv_diag = (information_ll_.array() * fitc_resid_diag.array() + 1.).matrix().cwiseInverse();
				// Calculate Cholesky factor of sigma_ip + Sigma_nm^T * Wsqrt * DW_plus_I_inv_diag * Wsqrt * Sigma_nm
				M_aux_Woodbury = *sigma_ip;
				M_aux_Woodbury.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
				W_times_DW_plus_I_inv_diag = Wsqrt_diag;
				W_times_DW_plus_I_inv_diag.array() *= W_times_DW_plus_I_inv_diag.array();
				W_times_DW_plus_I_inv_diag.array() *= DW_plus_I_inv_diag.array();
				den_mat_t cross_cov_t_W_times_DW_plus_I_inv_diag_cross_cov;
				GPBoost::matmul_AtDA(*cross_cov, &W_times_DW_plus_I_inv_diag, cross_cov_t_W_times_DW_plus_I_inv_diag_cross_cov, GPU_use);
				M_aux_Woodbury += cross_cov_t_W_times_DW_plus_I_inv_diag_cross_cov;
				chol_fact_dense_Newton_.compute(M_aux_Woodbury);//Cholesky factor of sigma_ip + Sigma_nm^T * Wsqrt * DW_plus_I_inv_diag * Wsqrt * Sigma_nm
				if (chol_fact_dense_Newton_.info() != Eigen::Success) {
					SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of the Woodbury matrix failed in the mode update. ",
						approx_marginal_ll, has_NA_or_Inf);
					break;
				}
			}
			rhs.array() = information_ll_.array() * mode_.array() + first_deriv_ll_.array();
			// Update mode and SigmaI_mode_
			sigma_ip_inv_cross_cov_T_rhs = chol_fact_sigma_ip.solve((*cross_cov).transpose() * rhs);
			Wsqrt_Sigma_rhs = ((*cross_cov) * sigma_ip_inv_cross_cov_T_rhs) + (fitc_resid_diag.asDiagonal() * rhs);//Sigma * rhs
			vaux = (*cross_cov).transpose() * (W_times_DW_plus_I_inv_diag.asDiagonal() * Wsqrt_Sigma_rhs);
			vaux2 = chol_fact_dense_Newton_.solve(vaux);
			Wsqrt_Sigma_rhs.array() *= Wsqrt_diag.array();//Wsqrt_Sigma_rhs = sqrt(W) * Sigma * rhs
			// Backtracking line search
			SigmaI_mode_update = DW_plus_I_inv_diag.asDiagonal() * (Wsqrt_Sigma_rhs - Wsqrt_diag.asDiagonal() * ((*cross_cov) * vaux2));
			SigmaI_mode_update.array() *= Wsqrt_diag.array();
			SigmaI_mode_update.array() *= -1.;
			SigmaI_mode_update.array() += rhs.array();//SigmaI_mode_ = rhs - sqrt(W) * Id_plus_Wsqrt_Sigma_Wsqrt^-1 * rhs2
			vaux3 = chol_fact_sigma_ip.solve((*cross_cov).transpose() * SigmaI_mode_update);
			mode_update = ((*cross_cov) * vaux3) + (fitc_resid_diag.asDiagonal() * SigmaI_mode_update);//mode_ = Sigma * SigmaI_mode_
			double grad_dot_direction = 0.;//for Armijo check
			if (armijo_condition_) {
				vec_t direction = mode_update - mode_;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				grad_dot_direction = direction.dot(SigmaI_mode_update - SigmaI_mode_ + information_ll_.asDiagonal() * direction);
			}
			double lr_mode = 1.;
			for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
				if (ih == 0) {
					SigmaI_mode_new = SigmaI_mode_update;
					mode_new = mode_update;//mode_update = "new mode" = (Sigma^-1 + W)^-1 (W * mode + grad p(y|mode))
				}
				else {
					SigmaI_mode_new = (1 - lr_mode) * SigmaI_mode_ + lr_mode * SigmaI_mode_update;
					mode_new = (1 - lr_mode) * mode_ + lr_mode * mode_update;
				}
				if (kink_cliping_) {
					bool clipped = ApplyKinkClippingAsymLaplace(y_data, fixed_effects, mode_, mode_new);
					if (clipped) {// Recompute Sigma^{-1} mode_new so the quadratic term is consistent
						vec_t Dinv_x = Dinv.array() * mode_new.array(); // D^{-1} x							
						vec_t u = (*cross_cov).transpose() * Dinv_x;// u = cross_cov^T * D^{-1} x
						vec_t v = chol_M_woodbury.solve(u);
						SigmaI_mode_new = Dinv_x - (Dinv.asDiagonal() * ((*cross_cov) * v));// Sigma^{-1} x = D^{-1} x - D^{-1} cross_cov v
					}
				}
				//CapChangeModeUpdateNewton(mode_new);//not done since SigmaI_mode would also have to be modified accordingly. TODO: implement this?
				UpdateLocationParNewMode(mode_new, fixed_effects, location_par, &location_par_ptr); // Update location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
				approx_marginal_ll_new = -0.5 * (SigmaI_mode_new.dot(mode_new)) + LogLikelihood(y_data, y_data_int, location_par_ptr);// Calculate new objective function
				if (AcceptModeUpdate(approx_marginal_ll_new, approx_marginal_ll, grad_dot_direction, lr_mode)) {
					break;
				}
			}// end loop over learnig rate halving procedure
			mode_ = mode_new;
			SigmaI_mode_ = SigmaI_mode_new;
			CheckConvergenceModeFinding(it, approx_marginal_ll_new, approx_marginal_ll, terminate_optim, has_NA_or_Inf);
			if (terminate_optim || has_NA_or_Inf) {
				break;
			}
		}//end for loop Newton's method
		if (!has_NA_or_Inf && UseSSNALMRefinement()) {//exact non-smooth refinement of the mode for 'asymmetric_laplace'
			// The Woodbury form used below is zero-safe in W: an inactive observation simply has 1 + D_i W_i = 1
			chol_den_mat_t chol_fact_ssn;
			vec_t W_ssn_prev, W_times_DW_plus_I_inv_ssn;
			auto solve_H = [&](const vec_t& W_ssn, const vec_t& rhs_H, vec_t& sol) -> bool {
				// The generalized Hessian only changes when the active set or the penalty 'rho' change. Its factorization
				//	is the dominant cost of a semismooth Newton step and is reused whenever 'W_ssn' is unchanged, which
				//	happens as soon as the active set has settled (usually after a few steps)
				if (W_ssn_prev.size() != W_ssn.size() || (W_ssn_prev.array() != W_ssn.array()).any()) {
					const vec_t DW_plus_I_inv = (W_ssn.array() * fitc_resid_diag.array() + 1.).matrix().cwiseInverse();
					W_times_DW_plus_I_inv_ssn = W_ssn.cwiseProduct(DW_plus_I_inv);
					den_mat_t M_ssn = *sigma_ip;
					M_ssn.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
					den_mat_t cross_cov_t_W_times_DW_plus_I_inv_cross_cov;
					CalcAtDA(*cross_cov, &W_times_DW_plus_I_inv_ssn, cross_cov_t_W_times_DW_plus_I_inv_cross_cov);
					M_ssn += cross_cov_t_W_times_DW_plus_I_inv_cross_cov;
					chol_fact_ssn.compute(M_ssn);
					if (chol_fact_ssn.info() != Eigen::Success) {
						return false;
					}
					W_ssn_prev = W_ssn;
				}
				const vec_t Sigma_rhs = ((*cross_cov) * chol_fact_sigma_ip.solve((*cross_cov).transpose() * rhs_H)) + (fitc_resid_diag.asDiagonal() * rhs_H);
				const vec_t vaux_H = chol_fact_ssn.solve((*cross_cov).transpose() * (W_times_DW_plus_I_inv_ssn.asDiagonal() * Sigma_rhs));
				const vec_t SigmaI_sol = rhs_H - W_times_DW_plus_I_inv_ssn.cwiseProduct(Sigma_rhs - (*cross_cov) * vaux_H);
				sol = ((*cross_cov) * chol_fact_sigma_ip.solve((*cross_cov).transpose() * SigmaI_sol)) + (fitc_resid_diag.asDiagonal() * SigmaI_sol);
				return sol.allFinite();
			};
			// Sigma^-1 is not available cheaply here either (the FITC residual diagonal can contain zeros), so
			//	'SigmaI_mode_' is only maintained incrementally
			RefineModeAsymLaplaceSSNALM(y_data, y_data_int, fixed_effects, solve_H, nullptr, SigmaI_mode_, location_par, &location_par_ptr, approx_marginal_ll);
		}
		if (!has_NA_or_Inf) {//calculate determinant
			mode_has_been_calculated_ = true;
			na_or_inf_during_last_call_to_find_mode_ = false;
			if (sample_from_posterior_after_mode_finding_) {
				Sample_Posterior_LaplaceApprox_FITC(cross_cov, fitc_resid_diag);
			}
			CalcFirstDerivLogLik(y_data, y_data_int, location_par_ptr);//first derivative is not used here anymore but since it is reused in gradient calculation and in prediction, we calculate it once more
			vec_t D_plus_WI_inv_diag;
			if (information_changes_after_mode_finding_) CalcInformationLogLik(y_data, y_data_int, location_par_ptr, false);
			if (HasNegativeValueInformationLogLikOnDataScale()) {
				LogFatalWithPotentialFisherLaplaceHint(__func__, "Negative values found in W (the diagonal Hessian or Fisher "
					"information of the negative log-likelihood). This is not permitted when using the FITC approximation ");
			}
			if (HasZeroValueInformationLogLik()) {
				Log::REFatal("FindModePostRandEffCalcMLLFITC: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
					"This is not permitted when using the FITC approximation ");
			}
			if (information_changes_after_mode_finding_) {
				D_plus_WI_inv_diag = (fitc_resid_diag + information_ll_.cwiseInverse()).cwiseInverse();
				M_aux_Woodbury = *sigma_ip;
				M_aux_Woodbury.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
				den_mat_t cross_cov_t_D_plus_WI_inv_diag_cross_cov;
				GPBoost::matmul_AtDA(*cross_cov, &D_plus_WI_inv_diag, cross_cov_t_D_plus_WI_inv_diag_cross_cov, GPU_use);
				M_aux_Woodbury += cross_cov_t_D_plus_WI_inv_diag_cross_cov;
				chol_fact_dense_Newton_.compute(M_aux_Woodbury);//Cholesky factor of (sigma_ip + Sigma_nm^T * D_plus_WI_inv_diag * Sigma_nm)
				if (chol_fact_dense_Newton_.info() != Eigen::Success) {
					SetNAOrInfFailedCholeskyModeFinding(__func__, "Cholesky factorization of the Woodbury matrix of the determinant failed. ",
						approx_marginal_ll, has_NA_or_Inf);
				}
			}
			else {
				D_plus_WI_inv_diag = (fitc_resid_diag + information_ll_.cwiseInverse()).cwiseInverse();
			}
			if (!has_NA_or_Inf) {
				approx_marginal_ll -= LogDetCholFactor(chol_fact_dense_Newton_);
				approx_marginal_ll += LogDetCholFactor(chol_fact_sigma_ip);
				approx_marginal_ll += 0.5 * D_plus_WI_inv_diag.array().log().sum();
				approx_marginal_ll -= 0.5 * information_ll_.array().log().sum();
			}
		}
		FinalizeModeFinding(it);
	}//end FindModePostRandEffCalcMLLFITC

	template <typename T_mat, typename T_chol>
	bool Likelihood<T_mat, T_chol>::SolveSSNALMCG(const std::function<void(const vec_t&, vec_t&)>& apply_H,
		const std::function<void(const vec_t&, vec_t&)>& apply_P_inv,
		const vec_t& rhs,
		vec_t& sol) const {
		const double rhs_norm = rhs.norm();
		sol = vec_t::Zero(rhs.size());
		if (!(rhs_norm > 0.)) {
			return true;
		}
		vec_t r = rhs, p(rhs.size()), H_p(rhs.size()), z(rhs.size());
		apply_P_inv(r, p);
		if (!p.allFinite()) {
			return false;
		}
		double r_dot_z = r.dot(p);
		if (!(r_dot_z > 0.) || !std::isfinite(r_dot_z)) {
			return false;
		}
		double relative_tol = cg_delta_conv_;
		if (ssn_alm_in_admm_phase_) {
			relative_tol = ModeRefinementUsesSSNALM() ? CG_REL_TOL_ADMM_WARM_START_ : CG_REL_TOL_ADMM_ALONE_;
		}
		const double tol = relative_tol * rhs_norm;
		bool converged = false;
		for (int k = 0; k < cg_max_num_it_; ++k) {
			++num_cg_it_mode_refinement_;
			apply_H(p, H_p);
			const double p_dot_H_p = p.dot(H_p);
			if (!(p_dot_H_p > 0.) || !std::isfinite(p_dot_H_p)) {
				return false;// the generalized Hessian is not positive definite (numerically)
			}
			const double step = r_dot_z / p_dot_H_p;
			sol += step * p;
			r -= step * H_p;
			if (r.norm() <= tol) {
				converged = true;
				break;
			}
			apply_P_inv(r, z);
			const double r_dot_z_new = r.dot(z);
			if (!(r_dot_z_new > 0.) || !std::isfinite(r_dot_z_new)) {
				return false;
			}
			p = z + (r_dot_z_new / r_dot_z) * p;// the divisor 'r_dot_z' has been checked before the previous iteration
			r_dot_z = r_dot_z_new;
		}
		// An inaccurate Newton direction must not be reported as a successful solve, the caller would otherwise trust a
		//	step that has not been computed to the requested accuracy
		return converged && sol.allFinite();
	}//end SolveSSNALMCG

	template <typename T_mat, typename T_chol>
	bool Likelihood<T_mat, T_chol>::RefineModeAsymLaplaceSSNALM(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::function<bool(const vec_t&, const vec_t&, vec_t&)>& solve_H,
		const std::function<void(const vec_t&, vec_t&)>& apply_Q,
		vec_t& Qmode,
		vec_t& location_par,
		double** location_par_ptr,
		double& approx_marginal_ll) {
		CHECK(likelihood_type_ == "asymmetric_laplace");
		CHECK(num_sets_re_ == 1);
		CHECK((int)Qmode.size() == dim_mode_);
		// The Laplace curvature must not become stale when the mode is changed after the mode finding loop: this holds
		//	either because the information does not depend on the mode (the Fisher information of the asymmetric Laplace
		//	likelihood is the constant tau (1 - tau) / sigma^2) or because the calling routine rebuilds it afterwards
		CHECK(approximation_type_ == "fisher_laplace" || information_changes_after_mode_finding_);
		num_it_mode_finding_ssn_alm_outer_ = 0;
		num_it_mode_finding_ssn_ = 0;
		num_it_mode_finding_admm_ = 0;
		num_cg_it_mode_refinement_ = 0;
		ssn_alm_was_needed_ = false;
		vec_t resid;
		CalcAsymLaplaceResidual(y_data, *location_par_ptr, resid);
		// KKT gate: return the quasi-Newton mode if it already satisfies the exact non-smooth optimality conditions
		vec_t alpha_gate;
		const double kkt_initial = CalcAsymLaplaceKKTResidual(Qmode, resid, alpha_gate);
		ssn_alm_initial_kkt_resid_ = kkt_initial;
		ssn_alm_final_kkt_resid_ = kkt_initial;
		if (ModeRefinementIsGated() && kkt_initial <= DELTA_KKT_GATE_SSN_ALM_) {
			// The mode is certified, but the score must still be replaced by the dual that certifies it: at an
			//	observation whose residual is exactly zero the mode is only stationary for an interior subgradient, which
			//	the endpoint convention of 'FirstDerivLogLikAsymLaplace' does not produce (for a general Z the two
			//	coincide by construction, so this is a no-op there)
			ssn_alm_exact_subgradient_ = alpha_gate;
			ssn_alm_exact_subgradient_valid_ = true;
			SetFirstDerivLogLikFromDataScale(ssn_alm_exact_subgradient_);
			return false;
		}
		ssn_alm_was_needed_ = true;
		// Quasi-Newton warm start of the multiplier. lambda_0 = -Pi_B(Q b + r) is the exact optimal multiplier at an exact
		//	MAP for Z = I; the endpoint subgradient is dual feasible by construction for a general Z.
		//	Note: the multiplier is deliberately not warm-started across calls, even though it could be. The MAP problem is
		//	convex, so a converged SSN-ALM returns the same mode for any starting point, and re-initializing here makes the
		//	returned approximate marginal likelihood a reproducible function of the parameters. Carrying a multiplier over
		//	from a previous covariance parameter evaluation would make the result depend on the optimizer's path again,
		//	which is exactly the pathology that this refinement is meant to remove
		vec_t lower, upper;
		CalcAsymLaplaceALMDualBounds(lower, upper);
		ssn_alm_lambda_was_warm_started_ = (data_size_t)ssn_alm_lambda_.size() == num_data_ && ssn_alm_lambda_.allFinite();
		if (ssn_alm_lambda_was_warm_started_) {
			// Warm start from the multiplier of the previous mode finding call, projected onto the current dual box.
			//	The score lies in '[w (tau - 1) / sigma, w tau / sigma]' and the multiplier is its negative, so the box
			//	scales with 1 / sigma and a multiplier carried over from a different value of the scale is in general not
			//	dual feasible. The projection restores feasibility in O(n). This makes the refinement path dependent,
			//	which is admissible because the mode is only published as exact when it is certified against the KKT
			//	conditions of the original non-smooth problem, and because the mode itself is already warm started
			//	across calls. Measured on a Gaussian process fit, this reduces the cost of a mode finding call by
			//	roughly a fifth to a third
			ssn_alm_lambda_ = ssn_alm_lambda_.cwiseMax(-upper).cwiseMin(-lower);
		}
		else if (HasIdentityZ()) {
			ssn_alm_lambda_ = -((Qmode + resid).cwiseMax(lower).cwiseMin(upper));
		}
		else {
			ssn_alm_lambda_.resize(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				ssn_alm_lambda_[i] = (resid[i] > 0.) ? -upper[i] : -lower[i];
			}
		}
		// The mean Fisher information is the natural scale of the penalty: 'Q + rho A' is then comparable to the
		//	well-conditioned Fisher system 'Q + W' of the quasi-Newton iteration, and rho adapts automatically to sigma
		double rho = FisherInformationOneSampleAsymLaplace() * (has_weights_ ? SumOfWeights() / num_data_ : 1.);
		if (!(rho > 0.) || !std::isfinite(rho)) {
			rho = 1.;
		}
		const double rho_max = SSN_ALM_RHO_MAX_MULT_ * rho;
		const double approx_marginal_ll_entry = approx_marginal_ll;
		// The best iterate seen so far, measured with the exact non-smooth MAP objective. The augmented Lagrangian is not
		//	monotone in that objective, so the best iterate is tracked explicitly; this also guarantees that the refinement
		//	can never return a worse mode than the quasi-Newton iteration
		vec_t mode_best = mode_, Qmode_best = Qmode, alpha_best;
		double approx_marginal_ll_best = approx_marginal_ll;
		double kkt_best = std::numeric_limits<double>::infinity();// KKT residual of 'mode_best', not of the last iterate
		vec_t v(num_data_), z(num_data_), lambda_plus(num_data_), active(num_data_),
			z_trial(num_data_), lambda_plus_trial(num_data_), active_trial(num_data_),
			Zt_lambda_plus, g, d, Qd, W_ssn, ZtWZ_d, mode_new, Qmode_new, resid_new, v_trial;
		bool solve_failed = false;
		// Diagnostics of the augmented Lagrangian ladder. Every branch factorizes its generalized Hessian exactly when
		//	'W_ssn' differs from the one of the previous solve, so the number of factorizations can be counted here
		//	without instrumenting the six branches separately. The comparison is O(n) and negligible next to a
		//	factorization, and it does not change what is computed
		struct SSNALMTrajectoryPoint {
			int it_outer; double rho; double eps_inner; double g_norm; double kkt;
			int num_inner; int num_fact; int num_active; bool inner_converged;
		};
		std::vector<SSNALMTrajectoryPoint> ssn_alm_trajectory;
		vec_t W_ssn_prev_diagnostics;
		int num_fact_total_diagnostics = 0, num_fact_outer_diagnostics = 0, num_inner_outer_diagnostics = 0;
		double eps_inner_diagnostics = 0., g_norm_diagnostics = 0.;
		bool inner_converged = false;
		// The best-iterate bookkeeping is shared by the ADMM warm start and by the semismooth Newton iterations. Neither
		//	method is monotone in the exact non-smooth MAP objective, which is why the best iterate is tracked explicitly;
		//	this is also what guarantees that the refinement can never return a mode that is worse than the quasi-Newton one
		auto update_best_iterate = [&](const vec_t& lambda_plus_it, double kkt_it) {
			const double approx_marginal_ll_it = -0.5 * (mode_.dot(Qmode)) + LogLikelihood(y_data, y_data_int, *location_par_ptr);
			// A converged iterate is also taken over when it only ties the best objective and the best iterate is not
			//	certified yet. Without this, a refinement that merely reconfirms an already exact mode (which happens on
			//	a repeated evaluation at unchanged parameters) would produce no dual at all, and the certification below
			//	would fall back to the endpoint dual, which cannot certify an interior subgradient for a general Z
			const bool improves_objective = approx_marginal_ll_it > approx_marginal_ll_best;
			const bool ties_and_certifies = !(approx_marginal_ll_it < approx_marginal_ll_best) &&
				kkt_it <= DELTA_CONV_SSN_ALM_ && !(kkt_best <= DELTA_CONV_SSN_ALM_);
			if (std::isfinite(approx_marginal_ll_it) && (improves_objective || ties_and_certifies)) {
				approx_marginal_ll_best = approx_marginal_ll_it;
				mode_best = mode_;
				Qmode_best = Qmode;
				alpha_best = -lambda_plus_it;// candidate KKT subgradient of the check loss at this mode
				kkt_best = kkt_it;
			}
		};
		// -----------------------------------------------------------------------------------------------------------------
		// Warm start with an alternating direction method of multipliers (ADMM) at a fixed penalty, written in the variables
		// of the augmented Lagrangian: the residual variable 'z', the multiplier 'lambda', and 'v = r - lambda / rho' (the
		// scaled dual of the usual ADMM notation is 'lambda / rho'). Both methods use the same splitting 'z = r = y - eta'
		// and the same multiplier update 'lambda <- rho (z - v) = lambda + rho (z - r)', so the multiplier is handed over
		// to the semismooth Newton phase unchanged.
		// The reason for the warm start is the cost of a factorization: the penalty is held fixed here, so the system
		// 'Q + rho Z^T Z' of the b-update is the same in every ADMM iteration and the 'W_ssn' guard inside every 'solve_H'
		// factorizes it exactly once, whereas the semismooth Newton iterations below change both the penalty and the active
		// set at every step and therefore pay one factorization per step. ADMM converges at a first-order rate: it removes
		// most of the residual of the quasi-Newton mode in a few iterations but has a long tail, which is why it is stopped
		// when it stalls or runs out of its budget. Certifying the mode, which is what makes the exact subgradient
		// available, is left to the semismooth Newton phase
		// -----------------------------------------------------------------------------------------------------------------
		double kkt_admm = std::numeric_limits<double>::infinity();
		if (ModeRefinementUsesADMM()) {
			const bool admm_alone = !ModeRefinementUsesSSNALM();
			const int maxit_admm = admm_alone ? MAXIT_ADMM_ALONE_ : MAXIT_ADMM_WARM_START_;
			const double rho_admm = rho;// the penalty of the ADMM iterations, which is held fixed and may be raised afterwards
			double kkt_admm_first = std::numeric_limits<double>::infinity(), kkt_admm_previous = kkt_admm;
			int num_stall_admm = 0;
			struct ADMMTrajectoryPoint {
				int it; double kkt; double resid_primal; double resid_dual; int num_active;
			};
			std::vector<ADMMTrajectoryPoint> admm_trajectory;
			vec_t W_admm, Zt_rhs, rhs_admm, ZtWZ_mode, rhs_data, z_previous;
			bool admm_solve_failed = false;
			// A fully active set gives the curvature 'rho * 1', so the b-update is solved through exactly the interface
			//	that the semismooth Newton steps use, on all six branches and for every kind of Z
			AggregateActiveSetToInformationScale(vec_t::Ones(num_data_), rho, W_admm);
			v = resid - ssn_alm_lambda_ / rho;
			CalcAsymLaplaceALMProx(v, rho, z, lambda_plus, active);
			ssn_alm_in_admm_phase_ = true;
			for (int it_admm = 0; it_admm < maxit_admm; ++it_admm) {
				// b-update: '(Q + rho Z^T Z) b = Z^T (rho (y - F - z) - lambda)'. The right hand side is expressed through
				//	the current residual, 'y - F - z = r + Z b - z', so that neither the fixed effects nor 'Z b' are needed
				//	explicitly, and 'Q b' is recovered from the equation itself instead of applying Q a second time
				rhs_data = rho * (resid - z) - ssn_alm_lambda_;
				ApplyZtToDataVector(rhs_data, Zt_rhs);
				ApplyZtWZToModeVector(W_admm, mode_, ZtWZ_mode);
				rhs_admm = Zt_rhs + ZtWZ_mode;
				if (!solve_H(W_admm, rhs_admm, mode_new)) {
					admm_solve_failed = true;// the mode has not been changed yet, the semismooth Newton phase can still run
					break;
				}
				mode_ = mode_new;
				ApplyZtWZToModeVector(W_admm, mode_, ZtWZ_mode);
				Qmode = rhs_admm - ZtWZ_mode;
				if (apply_Q) {
					apply_Q(mode_, Qmode);// exact on the branches on which Q is available cheaply
				}
				UpdateLocationParNewMode(mode_, fixed_effects, location_par, location_par_ptr);
				CalcAsymLaplaceResidual(y_data, *location_par_ptr, resid);
				z_previous = z;
				v = resid - ssn_alm_lambda_ / rho;
				CalcAsymLaplaceALMProx(v, rho, z, lambda_plus, active);
				ssn_alm_lambda_ = lambda_plus;
				++num_it_mode_finding_admm_;
				// The KKT residual is checked in every iteration and not only every few of them: it costs a handful of
				//	O(n) norms, which is nothing next to the linear solve, and it is what the budget is settled with
				kkt_admm = CalcAsymLaplaceKKTResidualDual(Qmode, resid, z, lambda_plus);
				admm_trajectory.push_back({ it_admm, kkt_admm, (z - resid).norm(), rho * (z - z_previous).norm(),
					(int)(active.array() != 0.).count() });
				update_best_iterate(lambda_plus, kkt_admm);
				if (it_admm == 0) {
					kkt_admm_first = kkt_admm;
				}
				if (kkt_admm <= DELTA_CONV_SSN_ALM_) {
					break;
				}
				num_stall_admm = (kkt_admm > STALL_FACTOR_ADMM_ * kkt_admm_previous) ? (num_stall_admm + 1) : 0;
				kkt_admm_previous = kkt_admm;
				if (num_stall_admm >= NUM_STALL_ITER_ADMM_) {
					break;
				}
			}// end ADMM iterations
			ssn_alm_in_admm_phase_ = false;
			// The semismooth Newton phase below starts its penalty ladder at the value that produced the accuracy the ADMM
			//	iterations have already reached, instead of restarting it at the initial penalty. Along the ladder the KKT
			//	residual falls roughly as one over the square of the penalty, so the accuracy gained here corresponds to
			//	'sqrt(kkt_first / kkt_last)' penalty doublings, and repeating them would only reproduce a mode that is
			//	already available
			if (!admm_alone && kkt_admm > DELTA_CONV_SSN_ALM_ && std::isfinite(kkt_admm_first) && kkt_admm > 0.) {
				rho = std::min(rho * std::max(1., std::sqrt(kkt_admm_first / kkt_admm)), rho_max);
			}
			for (const auto& p : admm_trajectory) {
				Log::REDebug("ADMM_TRAJ it=%d rho=%.6g kkt=%.6g r_primal=%.6g r_dual=%.6g active=%d of %d",
					p.it, rho_admm, p.kkt, p.resid_primal, p.resid_dual, p.num_active, (int)num_data_);
			}
			Log::REDebug("ADMM_TOTAL it=%d rho=%.6g kkt=%.6g -> %.6g rho_handover=%.6g cg_it=%d solve_failed=%d",
				num_it_mode_finding_admm_, rho_admm, kkt_admm_first, kkt_admm, rho, num_cg_it_mode_refinement_,
				(int)admm_solve_failed);
		}// end ADMM warm start
		// The semismooth Newton phase is skipped when the warm start has already certified the mode
		const int maxit_outer = (ModeRefinementUsesSSNALM() && kkt_admm > DELTA_CONV_SSN_ALM_) ? MAXIT_SSN_ALM_OUTER_ : 0;
		for (int it_outer = 0; it_outer < maxit_outer && !solve_failed; ++it_outer) {
			num_it_mode_finding_ssn_alm_outer_ = it_outer + 1;
			num_fact_outer_diagnostics = 0;
			num_inner_outer_diagnostics = 0;
			inner_converged = false;
			g_norm_diagnostics = 0.;
			// The inner tolerance is tightened as the outer iteration proceeds so that early subproblems are not oversolved
			const double eps_inner = std::max(DELTA_CONV_SSN_ALM_, 1e-2 * std::pow(0.25, (double)it_outer)) * (1. + Qmode.norm());
			for (int it_inner = 0; it_inner < MAXIT_SSN_ALM_INNER_; ++it_inner) {
				v = resid - ssn_alm_lambda_ / rho;
				CalcAsymLaplaceALMProx(v, rho, z, lambda_plus, active);
				ApplyZtToDataVector(lambda_plus, Zt_lambda_plus);
				g = Qmode + Zt_lambda_plus;// gradient of the reduced augmented Lagrangian with respect to the mode
				const double g_norm = g.norm();
				g_norm_diagnostics = g_norm;
				eps_inner_diagnostics = eps_inner;
				if (g_norm <= eps_inner) {
					inner_converged = true;
					break;
				}
				AggregateActiveSetToInformationScale(active, rho, W_ssn);
				if (W_ssn_prev_diagnostics.size() != W_ssn.size() ||
					(W_ssn_prev_diagnostics.array() != W_ssn.array()).any()) {
					++num_fact_total_diagnostics;
					++num_fact_outer_diagnostics;
					W_ssn_prev_diagnostics = W_ssn;
				}
				if (!solve_H(W_ssn, -g, d)) {
					solve_failed = true;
					break;
				}
				ApplyZtWZToModeVector(W_ssn, d, ZtWZ_d);
				Qd = -g - ZtWZ_d;// avoids a second application of Q, which is expensive on the covariance-side branches
				const double phi = CalcAsymLaplaceReducedALMObjective(mode_, Qmode, v, z, rho);
				const double grad_dot_direction = g.dot(d);
				double lr_mode = 1.;
				bool accepted = false;
				for (int ih = 0; ih < max_number_lr_shrinkage_steps_newton_; ++ih) {
					mode_new = mode_ + lr_mode * d;
					Qmode_new = Qmode + lr_mode * Qd;
					UpdateLocationParNewMode(mode_new, fixed_effects, location_par, location_par_ptr);
					CalcAsymLaplaceResidual(y_data, *location_par_ptr, resid_new);
					v_trial = resid_new - ssn_alm_lambda_ / rho;
					CalcAsymLaplaceALMProx(v_trial, rho, z_trial, lambda_plus_trial, active_trial);
					const double phi_new = CalcAsymLaplaceReducedALMObjective(mode_new, Qmode_new, v_trial, z_trial, rho);
					if (std::isfinite(phi_new) && phi_new <= phi + c_armijo_ * lr_mode * grad_dot_direction) {
						accepted = true;
						break;
					}
					lr_mode *= 0.5;
				}// end backtracking line search on the reduced augmented Lagrangian
				if (!accepted) {
					UpdateLocationParNewMode(mode_, fixed_effects, location_par, location_par_ptr);// restore the location parameter of the current mode
					break;
				}
				mode_ = mode_new;
				Qmode = Qmode_new;
				resid = resid_new;
				++num_it_mode_finding_ssn_;
				++num_inner_outer_diagnostics;
			}// end inner semismooth Newton iterations
			// Multiplier update and check of the exact KKT residuals of the original non-smooth problem
			if (apply_Q) {
				apply_Q(mode_, Qmode);// undo the drift of the incrementally maintained 'Q b'
			}
			v = resid - ssn_alm_lambda_ / rho;
			CalcAsymLaplaceALMProx(v, rho, z, lambda_plus, active);
			const double kkt_it = CalcAsymLaplaceKKTResidualDual(Qmode, resid, z, lambda_plus);
			ssn_alm_trajectory.push_back({ it_outer, rho, eps_inner_diagnostics, g_norm_diagnostics, kkt_it,
				num_inner_outer_diagnostics, num_fact_outer_diagnostics,
				(int)(active.array() != 0.).count(), inner_converged });
			update_best_iterate(lambda_plus, kkt_it);
			ssn_alm_lambda_ = lambda_plus;
			if (kkt_it <= DELTA_CONV_SSN_ALM_) {
				break;
			}
			// The penalty is increased unconditionally. Increasing it only after a subproblem that reached its inner
			//	tolerance is what the convergence theory of the augmented Lagrangian method asks for, but it was tried
			//	and measured worse: on the iterative branches the Newton direction is inexact by construction, so
			//	'inner_converged' also reports how accurate the conjugate gradient solve happened to be, and gating on
			//	it holds the penalty back exactly where the subproblems are solved least accurately. The refined mode
			//	became worse for the two iterative regression tests (negative log-likelihood +1.8e-4 and +6.1e-5) and
			//	nothing became faster, since the inner iteration always reaches its tolerance on the direct branches
			rho = std::min(SSN_ALM_RHO_GROWTH_ * rho, rho_max);
		}// end outer augmented Lagrangian iterations
		for (const auto& p : ssn_alm_trajectory) {
			Log::REDebug("SSNALM_TRAJ outer=%d rho=%.6g eps_inner=%.6g g_norm=%.6g kkt=%.6g inner=%d fact=%d "
				"active=%d of %d inner_converged=%d", p.it_outer, p.rho, p.eps_inner, p.g_norm, p.kkt,
				p.num_inner, p.num_fact, p.num_active, (int)num_data_, (int)p.inner_converged);
		}
		Log::REDebug("SSNALM_TOTAL outer=%d inner=%d fact=%d cg_it=%d warm_started=%d",
			num_it_mode_finding_ssn_alm_outer_, num_it_mode_finding_ssn_, num_fact_total_diagnostics,
			num_cg_it_mode_refinement_, (int)ssn_alm_lambda_was_warm_started_);
		mode_ = mode_best;
		Qmode = Qmode_best;
		UpdateLocationParNewMode(mode_, fixed_effects, location_par, location_par_ptr);
		// The augmented Lagrangian can also stop because it ran out of iterations or because an inner solve or a line
		//	search failed. The subgradient is therefore only published if the returned mode is certified, which is
		//	checked for 'mode_best' and not for the last iterate. This also covers the case in which the refinement
		//	confirmed the quasi-Newton mode without improving its objective
		CalcAsymLaplaceResidual(y_data, *location_par_ptr, resid);
		ssn_alm_final_kkt_resid_ = CertifyAsymLaplaceSubgradient(Qmode, resid, alpha_best);
		Log::REDebug("RefineModeAsymLaplaceSSNALM: %d ADMM, %d outer, %d semismooth Newton iterations, warm started multiplier "
			"= %d, KKT residual %g -> %g (certified = %d), log-posterior at the mode %.10g -> %.10g ",
			num_it_mode_finding_admm_, num_it_mode_finding_ssn_alm_outer_, num_it_mode_finding_ssn_, (int)ssn_alm_lambda_was_warm_started_,
			ssn_alm_initial_kkt_resid_, ssn_alm_final_kkt_resid_, (int)ssn_alm_exact_subgradient_valid_,
			approx_marginal_ll_entry, approx_marginal_ll_best);
		approx_marginal_ll = approx_marginal_ll_best;// never below the value of the quasi-Newton mode, by construction
		if (approx_marginal_ll_best <= approx_marginal_ll_entry && !ssn_alm_exact_subgradient_valid_) {
			return false;// neither the mode nor the score was improved, the quasi-Newton result has been kept
		}
		// Refresh the score for the new mode. 'CertifyAsymLaplaceSubgradient' above has already set the score
		//	to the certifying subgradient wherever the mode could be certified, so that 'Q b = Z^T first_deriv_ll_' holds;
		//	the gradients of the approximate marginal likelihood are derived under that stationarity condition and would
		//	otherwise be inconsistent with the refined mode. If the mode could not be certified, the ordinary endpoint
		//	score of an improved but approximate mode is used. The information is not recalculated here: it is either
		//	constant or recalculated by the calling routine (see the CHECK above), which also rebuilds the matrix
		//	'Q + Z^T W_Laplace Z'. Until then, 'information_ll_' matches the factorizations of the mode finding, which the
		//	posterior samplers use. The SSN active-set matrix is unrelated to 'Q + Z^T W_Laplace Z' and is never used there
		if (!ssn_alm_exact_subgradient_valid_) {
			CalcFirstDerivLogLik(y_data, y_data_int, *location_par_ptr);
		}
		//Log::REInfo("RefineModeAsymLaplaceSSNALM: %d outer, %d SSN iterations, KKT residual %g -> %g ",
		//	num_it_mode_finding_ssn_alm_outer_, num_it_mode_finding_ssn_, ssn_alm_initial_kkt_resid_, ssn_alm_final_kkt_resid_);//for debugging
		return true;
	}//end RefineModeAsymLaplaceSSNALM

	template <typename T_mat, typename T_chol>
	vec_t Likelihood<T_mat, T_chol>::CalcStochDataScaleDiagSigmaIPlusZtWZInv() const {
		CHECK(rand_vec_trace_I_.rows() == dim_mode_);
		CHECK(rand_vec_trace_I_.cols() == num_rand_vec_trace_);
		den_mat_t SigmaI_plus_ZtWZ_inv_RV_I(dim_mode_, num_rand_vec_trace_);
		bool has_NA_or_Inf_stoch_diag = false;
		CGRandomEffectsMat(SigmaI_plus_ZtWZ_rm_, rand_vec_trace_I_, SigmaI_plus_ZtWZ_inv_RV_I, has_NA_or_Inf_stoch_diag,
			dim_mode_, num_rand_vec_trace_, cg_max_num_it_, cg_delta_conv_, cg_preconditioner_type_,
			L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_,
			cg_convergence_params_);
		if (has_NA_or_Inf_stoch_diag) {
			Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
		}
		den_mat_t Z_SigmaI_plus_ZtWZ_inv_RV_I(num_data_, num_rand_vec_trace_), Z_RV_I(num_data_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_rand_vec_trace_; ++i) {
			Z_SigmaI_plus_ZtWZ_inv_RV_I.col(i) = (*Zt_).transpose() * SigmaI_plus_ZtWZ_inv_RV_I.col(i);
			Z_RV_I.col(i) = (*Zt_).transpose() * rand_vec_trace_I_.col(i);
		}
		return (Z_SigmaI_plus_ZtWZ_inv_RV_I.cwiseProduct(Z_RV_I)).rowwise().mean();
	}//end CalcStochDataScaleDiagSigmaIPlusZtWZInv

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcExtraFEBlocksFixedEffectGrad(const double* y_data,
		const int* y_data_int,
		const double* location_par,
		const vec_t& information_data_scale,
		const vec_t& diag,
		const vec_t& impl,
		const data_size_t* index_map,
		bool include_coupled_zi_terms,
		vec_t& fixed_effect_grad) const {
		CHECK(HasExtraFEBlocks());
		// 'fixed_effect_grad' was sized to num_data_ by the caller's 'fixed_effect_grad = -first_deriv_ll_' (first_deriv_ll_
		// is not aware of the extra fixed-effects-only block); grow it back to dim_location_par_, preserving the eta block
		if (fixed_effect_grad.size() < dim_location_par_) {
			fixed_effect_grad.conservativeResize(dim_location_par_);
		}
		// For an iid model there is no random effect / mode at all, so both the log-determinant and the
		// implicit-through-the-mode term vanish and neither 'diag' / 'impl' nor 'index_map' is read (see
		// 'ExtraFEBlocksGradNeedDiag'). 'iid_model_' is false for every approximation other than the
		// only-one-grouped-RE one, so this is a no-op there
		const bool has_mode = !iid_model_;
		if (likelihood_type_ == "gaussian_heteroscedastic") {
			// Gradient wrt the fixed effects of the log-error variance. There is no random effect / mode for this block,
			// so there is no implicit derivative (through the mode) here, i.e. l_eta_zeta = 0
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				double dummy_mean_deriv, deriv_log_var;
				FirstDerivLogLikGaussianHeteroscedastic(y_data[i], location_par[i], location_par[i + num_data_], dummy_mean_deriv, deriv_log_var);
				double log_det_term = 0.;
				if (has_mode) {
					log_det_term = 0.5 * information_data_scale[i] * diag[index_map == nullptr ? i : index_map[i]];
				}
				fixed_effect_grad[i + num_data_] = -w * deriv_log_var - log_det_term;
			}
		}
		else if (IsZeroCensPowNormHetero()) {
			// log(sigma) block (zeta): direct score + log-det (dJ_eta/dzeta) + implicit-through-mode (l_eta_zeta)
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				double diag_i = 0., impl_i = 0.;
				if (has_mode) {
					const data_size_t idx = index_map == nullptr ? i : index_map[i];
					diag_i = diag[idx];
					impl_i = impl[idx];
				}
				fixed_effect_grad[i + num_data_] = ZeroCensPowNormHeteroZetaGrad(y_data[i], location_par[i], location_par[i + num_data_],
					w, diag_i, impl_i);
			}
		}
		else if (IsGammaVaryingShape()) {
			// log(shape) block: direct score + log-det (dJ_eta/dzeta) + implicit-through-mode (l_eta_zeta). For
			// 'hurdle_regression_gamma_varying_shape' the structural-zero block (block 1) is filled here as well; it
			// decouples from eta exactly, so it only gets the direct score
			const data_size_t off_s = ShapeBlockOffset();
			const bool has_zero_block = (likelihood_type_ == "hurdle_regression_gamma_varying_shape");
			CHECK(!has_mode || (diag.size() > 0 && impl.size() > 0));// the caller must supply both correction terms (see 'ExtraFEBlocksNeedEtaBlockDiag')
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				double diag_i = 0., impl_i = 0.;
				if (has_mode) {
					const data_size_t idx = index_map == nullptr ? i : index_map[i];
					diag_i = diag[idx];
					impl_i = impl[idx];
				}
				fixed_effect_grad[i + off_s] = GammaVarShapeZetaGrad(y_data[i], location_par[i], location_par[i + off_s], w, diag_i, impl_i);
				if (has_zero_block) {
					fixed_effect_grad[i + num_data_] = -w * HurdleRegression_dZeta(y_data[i], location_par[i + num_data_]);
				}
			}
		}
		else if (IsZeroCensShiftedGammaVaryingShape()) {
			// log(shape) block: direct score + log-det (dJ_eta/dzeta) + implicit-through-mode (l_eta_zeta)
			CHECK(!has_mode || (diag.size() > 0 && impl.size() > 0));// the caller must supply both correction terms (see 'ExtraFEBlocksNeedEtaBlockDiag')
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				double diag_i = 0., impl_i = 0.;
				if (has_mode) {
					const data_size_t idx = index_map == nullptr ? i : index_map[i];
					diag_i = diag[idx];
					impl_i = impl[idx];
				}
				fixed_effect_grad[i + num_data_] = ZeroCensGammaVarShapeZetaGrad(y_data[i], location_par[i], location_par[i + num_data_], w, diag_i, impl_i);
			}
		}
		else if (IsTweedieVaryingDispersion()) {
			// log(phi) block: direct score + log-det (dJ_eta/dzeta = -J_eta) + implicit-through-mode (l_eta_zeta = -l_eta)
			CHECK(!has_mode || (diag.size() > 0 && impl.size() > 0));// the caller must supply both correction terms (see 'ExtraFEBlocksNeedEtaBlockDiag')
			UpdateTweedieVaryingDispersionNormalizer(y_data, location_par);
			const double p = GetTweediePower();
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				double diag_i = 0., impl_i = 0.;
				if (has_mode) {
					const data_size_t idx = index_map == nullptr ? i : index_map[i];
					diag_i = diag[idx];
					impl_i = impl[idx];
				}
				fixed_effect_grad[i + num_data_] = TweedieVaryingDispersionZetaGrad(y_data[i], i, location_par[i], location_par[i + num_data_], p, w, diag_i, impl_i);
			}
		}
		else {//IsRegressionZeroModel()
			// Structural-zero block (zeta). Hurdle decouples from eta (dJ_eta/dzeta = l_eta_zeta = 0) -> direct score only.
			// Zero-inflated counts COUPLE at zero counts, so the log-determinant and implicit terms are added as well
			if (IsHurdleRegression()) {
#pragma omp parallel for schedule(static)
				for (data_size_t i = 0; i < num_data_; ++i) {
					const double w = has_weights_ ? weights_[i] : 1.0;
					fixed_effect_grad[i + num_data_] = -w * HurdleRegression_dZeta(y_data[i], location_par[i + num_data_]);
				}
			}
			else if (!include_coupled_zi_terms || !has_mode) {
#pragma omp parallel for schedule(static)
				for (data_size_t i = 0; i < num_data_; ++i) {
					const double w = has_weights_ ? weights_[i] : 1.0;
					ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[i], location_par[i], location_par[i + num_data_], o);
					fixed_effect_grad[i + num_data_] = -w * o.dZeta;
				}
			}
			else {
#pragma omp parallel for schedule(static)
				for (data_size_t i = 0; i < num_data_; ++i) {
					const double w = has_weights_ ? weights_[i] : 1.0;
					const data_size_t idx = index_map == nullptr ? i : index_map[i];
					ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[i], location_par[i], location_par[i + num_data_], o);
					fixed_effect_grad[i + num_data_] = -w * o.dZeta +
						0.5 * (w * RegressionZeroModel_dInfodZeta(location_par[i], location_par[i + num_data_], o)) * diag[idx] +
						(w * o.lEtaZeta) * impl[idx];
				}
			}
		}
	}//end CalcExtraFEBlocksFixedEffectGrad

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::AccumulateAuxParGradTerms(const vec_t& deriv_information_aux_par,
		const vec_t& second_deriv_loc_aux_par,
		const vec_t& SigmaI_plus_W_inv_diag,
		const vec_t& SigmaI_plus_W_inv_d_mll_d_mode,
		bool accumulate_log_det,
		double& d_detmll_d_aux_par,
		double& implicit_derivative) const {
		double d_detmll = 0., implicit_deriv = 0.;
		if (use_random_effects_indices_of_data_) {
			ParallelSum(num_data_, [&](data_size_t i, double& d_detmll, double& implicit_deriv) {
				const data_size_t idx = random_effects_indices_of_data_[i];
				if (accumulate_log_det) {
					d_detmll += deriv_information_aux_par[i] * SigmaI_plus_W_inv_diag[idx];
				}
				if (grad_information_wrt_mode_non_zero_) {
					implicit_deriv += second_deriv_loc_aux_par[i] * SigmaI_plus_W_inv_d_mll_d_mode[idx];
				}
			}, d_detmll, implicit_deriv);
		}
		else {
			ParallelSum(num_data_, [&](data_size_t i, double& d_detmll, double& implicit_deriv) {
				if (accumulate_log_det) {
					d_detmll += deriv_information_aux_par[i] * SigmaI_plus_W_inv_diag[i];
				}
				if (grad_information_wrt_mode_non_zero_) {
					implicit_deriv += second_deriv_loc_aux_par[i] * SigmaI_plus_W_inv_d_mll_d_mode[i];
				}
			}, d_detmll, implicit_deriv);
		}
		d_detmll_d_aux_par += d_detmll;
		implicit_derivative += implicit_deriv;
	}//end AccumulateAuxParGradTerms

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcAuxParGradLaplaceExactDiag(const double* y_data,
		const int* y_data_int,
		const double* location_par,
		const vec_t& SigmaI_plus_W_inv_diag,
		const vec_t& SigmaI_plus_W_inv_d_mll_d_mode,
		double* aux_par_grad) {// not const: 'CalcGradNegLogLikAuxPars' is non-const
		vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
		vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
		vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
		CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par, neg_likelihood_deriv.data());
		for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
			CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par, ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
			double d_detmll_d_aux_par = 0., implicit_derivative = 0.;
			AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
				SigmaI_plus_W_inv_d_mll_d_mode, true, d_detmll_d_aux_par, implicit_derivative);
			aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par + implicit_derivative;
		}
		SetGradAuxParsNotEstimated(aux_par_grad);
	}//end CalcAuxParGradLaplaceExactDiag

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxStable(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<T_mat>& Sigma,
		const std::vector<std::shared_ptr<RECompBase<T_mat>>>& re_comps_cluster_i,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		bool call_for_std_dev_coef,
		const std::vector<int>& estimate_cov_par_index) {
		GPB_PHASE_TIMER("laplace_gradient");
		CheckModeJacobianIsImplemented(__func__);
		if (calc_mode) {// Calculate mode and Cholesky factor of B = (Id + Wsqrt * Sigma * Wsqrt) at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLStable(y_data, y_data_int, fixed_effects, Sigma, mll);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		CHECK(mode_has_been_calculated_);
		// Initialize variables
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		vec_t deriv_information_diag_loc_par;//first derivative of the diagonal of the Fisher information wrt the location parameter (= usually negative third derivatives of the log-likelihood wrt the locatin parameter)
		vec_t deriv_information_diag_loc_par_data_scale;//first derivative of the diagonal of the Fisher information wrt the location parameter on the data-scale (only used if use_random_effects_indices_of_data_), the vector 'deriv_information_diag_loc_par' actually contains diag_ZtDerivInformationZ if use_random_effects_indices_of_data_
		CHECK(num_sets_re_ == 1);
		if (grad_information_wrt_mode_non_zero_) {
			CalcFirstDerivInformationLocPar(y_data, y_data_int, location_par_ptr, deriv_information_diag_loc_par, deriv_information_diag_loc_par_data_scale);
		}
		if (HasNegativeValueInformationLogLik()) {
			Log::REFatal("CalcGradNegMargLikelihoodLaplaceApproxStable: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
				"This gradient calculation requires the square root of W ");
		}
		// W refers to ZtWZ if use_random_effects_indices_of_data_. L is the Cholesky factor of B = Id + Wsqrt * Sigma * Wsqrt.
		//	For a dense L, L^-1 * Wsqrt is calculated once and used in matrix products, which is faster than triangular solves.
		//	For a sparse L, it is not formed since it is not sparse: solves with L and entries of B^-1 on sparsity patterns are used instead
		const vec_t Wsqrt = information_ll_.cwiseSqrt();
		const bool dense_chol = std::is_same<T_chol, chol_den_mat_t>::value;
		T_mat L_inv_Wsqrt;
		if (dense_chol) {
			L_inv_Wsqrt = T_mat(dim_mode_, dim_mode_);
			L_inv_Wsqrt.setIdentity();
			L_inv_Wsqrt.diagonal().array() = Wsqrt.array();
			TriangularSolveGivenCholesky<T_chol, T_mat, T_mat, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, L_inv_Wsqrt, L_inv_Wsqrt, false);//L_inv_Wsqrt = L\Wsqrt
		}
		// (Sigma^-1 + W)^-1 * v = Sigma * v - Sigma * Wsqrt * B^-1 * Wsqrt * Sigma * v
		auto SigmaI_plus_W_inv_times = [&](const vec_t& v) -> vec_t {
			const vec_t Sigma_v = (*Sigma) * v;
			const vec_t B_inv_Wsqrt_Sigma_v = chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_.solve(Wsqrt.cwiseProduct(Sigma_v));
			return Sigma_v - (*Sigma) * Wsqrt.cwiseProduct(B_inv_Wsqrt_Sigma_v);
		};
		vec_t SigmaI_plus_W_inv_diag, d_mll_d_mode;
		if (grad_information_wrt_mode_non_zero_ || calc_aux_par_grad || (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad)) {
			// Calculate gradient of approx. marginal log-likelihood wrt the mode
			//      Note: use (i) (Sigma^-1 + W)^-1 = Sigma - Sigma*(W^-1 + Sigma)^-1*Sigma = Sigma - (L^-1 * Wsqrt * Sigma)^T * (L^-1 * Wsqrt * Sigma) and (ii) "Z=Id"
			vec_t L_inv_Wsqrt_Sigma_col_squaredNorm;
			if (dense_chol) {
				T_mat L_inv_Wsqrt_Sigma = L_inv_Wsqrt * (*Sigma);
				L_inv_Wsqrt_Sigma_col_squaredNorm = L_inv_Wsqrt_Sigma.cwiseProduct(L_inv_Wsqrt_Sigma).transpose() * vec_t::Ones(dim_mode_);
			}
			else {
				CalcColSquaredNormsCholFactorInvPR<T_chol, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, (T_mat)(Wsqrt.asDiagonal() * (*Sigma)), L_inv_Wsqrt_Sigma_col_squaredNorm);
			}
			SigmaI_plus_W_inv_diag = (*Sigma).diagonal() - L_inv_Wsqrt_Sigma_col_squaredNorm;// diagonal of (Sigma^-1 + ZtWZ) ^ -1 if use_random_effects_indices_of_data_ or of (ZSigmaZt^-1 + W)^-1 if !use_random_effects_indices_of_data_
		}
		if (grad_information_wrt_mode_non_zero_) {
			CHECK(first_deriv_information_loc_par_caluclated_);
			d_mll_d_mode = (0.5 * SigmaI_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array()).matrix();// gradient of approx. marginal likelihood wrt the mode
		}
		// Calculate gradient wrt covariance parameters
		bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
		if (calc_cov_grad && some_cov_par_estimated) {
			T_mat WI_plus_Sigma_inv;//WI_plus_Sigma_inv = ZtWZsqrt * L^T\(L\ZtWZsqrt) = ((ZtWZ)^-1 + Sigma)^-1 if use_random_effects_indices_of_data_ or Wsqrt * L^T\(L\Wsqrt) = (W^-1 + ZSigmaZt)^-1 if !use_random_effects_indices_of_data_
			vec_t d_mode_d_par, SigmaDeriv_first_deriv_ll; //auxiliary variable for caclulating d_mode_d_par
			int par_count = 0;
			for (int j = 0; j < (int)re_comps_cluster_i.size(); ++j) {
				for (int ipar = 0; ipar < re_comps_cluster_i[j]->NumCovPar(); ++ipar) {
					std::shared_ptr<T_mat> SigmaDeriv;
					if (estimate_cov_par_index[par_count] > 0 || ipar == 0) {
						SigmaDeriv = re_comps_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 1.);
					}
					if (ipar == 0) {
						// (W^-1 + Sigma)^-1 = Wsqrt * B^-1 * Wsqrt on the sparsity pattern of SigmaDeriv
						WI_plus_Sigma_inv = *SigmaDeriv;
						if (dense_chol) {
							CalcLtLGivenSparsityPattern<T_mat>(L_inv_Wsqrt, WI_plus_Sigma_inv, true);
						}
						else {
							CalcInverseOnSparsityPattern<T_chol, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, WI_plus_Sigma_inv);
							WI_plus_Sigma_inv = Wsqrt.asDiagonal() * WI_plus_Sigma_inv * Wsqrt.asDiagonal();
						}
						//TODO (low-prio): calculate WI_plus_Sigma_inv only once for all relevant non-zero entries as in Gaussian case (see 'CalcPsiInv')
						//                  This is only relevant for multiple random effects and/or GPs
					}
					if (estimate_cov_par_index[par_count] > 0) {
						// Calculate explicit derivative of approx. mariginal log-likelihood
						double explicit_derivative = -0.5 * (double)(SigmaI_mode_.transpose() * (*SigmaDeriv) * SigmaI_mode_) +
							0.5 * (WI_plus_Sigma_inv.cwiseProduct(*SigmaDeriv)).sum();
						cov_grad[par_count] = explicit_derivative;
						if (grad_information_wrt_mode_non_zero_) {
							// Calculate implicit derivative (through mode) of approx. mariginal log-likelihood
							SigmaDeriv_first_deriv_ll = (*SigmaDeriv) * first_deriv_ll_;
							d_mode_d_par = SigmaDeriv_first_deriv_ll;//derivative of mode wrt to a covariance parameter
							d_mode_d_par -= (*Sigma) * Wsqrt.cwiseProduct(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_.solve(Wsqrt.cwiseProduct(SigmaDeriv_first_deriv_ll)));
							cov_grad[par_count] += d_mll_d_mode.dot(d_mode_d_par);
						}
					}
					par_count++;
				}
			}
		}//end calc_cov_grad
		// calculate gradient wrt fixed effects
		vec_t SigmaI_plus_W_inv_d_mll_d_mode;// for implicit derivative
		if (grad_information_wrt_mode_non_zero_ && (calc_F_grad || calc_aux_par_grad)) {
			SigmaI_plus_W_inv_d_mll_d_mode = SigmaI_plus_W_inv_times(d_mll_d_mode);
		}
		if (calc_F_grad) {
			if (use_random_effects_indices_of_data_) {
				fixed_effect_grad = -first_deriv_ll_data_scale_;
				if (grad_information_wrt_mode_non_zero_) {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
							information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
					}
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
						SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode, random_effects_indices_of_data_, true, fixed_effect_grad);
				}
			}//end use_random_effects_indices_of_data_
			else {
				fixed_effect_grad = -first_deriv_ll_;
				if (grad_information_wrt_mode_non_zero_) {
					vec_t d_mll_d_F_implicit = (SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix();// implicit derivative
					fixed_effect_grad += d_mll_d_mode - d_mll_d_F_implicit;
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
						SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode, nullptr, true, fixed_effect_grad);
				}
			}//end !use_random_effects_indices_of_data_
		}//end calc_F_grad
		// calculate gradient wrt additional likelihood parameters
		if (calc_aux_par_grad) {
			CalcAuxParGradLaplaceExactDiag(y_data, y_data_int, location_par_ptr, SigmaI_plus_W_inv_diag,
				SigmaI_plus_W_inv_d_mll_d_mode, aux_par_grad);
		}//end calc_aux_par_grad
	}//end CalcGradNegMargLikelihoodLaplaceApproxStable

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxGroupedRE(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const sp_mat_t& SigmaI,
		bool has_vecchia_gp,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const std::vector<sp_mat_t>& B_grad,
		const std::vector<sp_mat_t>& D_grad,
		const std::vector<data_size_t>& cum_num_rand_eff_cluster_i,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		bool call_for_std_dev_coef,
		const std::vector<int>& estimate_cov_par_index) {
		GPB_PHASE_TIMER("laplace_gradient");
		CheckModeJacobianIsImplemented(__func__);
		CHECK(cum_num_rand_eff_cluster_i.back() == dim_mode_);
		const data_size_t num_grouped_RE = has_vecchia_gp ? (data_size_t)cum_num_rand_eff_cluster_i.size() - 2 : (data_size_t)cum_num_rand_eff_cluster_i.size() - 1;//number of different grouped random effect components
		const data_size_t dim_re_group = cum_num_rand_eff_cluster_i[num_grouped_RE];//number of grouped random effects
		CHECK(SigmaI.cols() == dim_re_group);
		data_size_t dim_gp = 0;//number of GP random effects
		if (has_vecchia_gp) {
			dim_gp = cum_num_rand_eff_cluster_i[num_grouped_RE + 1] - cum_num_rand_eff_cluster_i[num_grouped_RE];
			CHECK(B.rows() == dim_gp);
			CHECK(B.cols() == dim_gp);
			CHECK(D_inv.rows() == dim_gp);
			CHECK(dim_gp > 0);
		}
		CHECK(dim_re_group + dim_gp == dim_mode_);
		if (calc_mode) {// Calculate mode and Cholesky factor of Sigma^-1 + W at mode
			double mll_dummy;
			FindModePostRandEffCalcMLLGroupedRE(y_data, y_data_int, fixed_effects, SigmaI, has_vecchia_gp, B, D_inv, false, true, mll_dummy);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		CHECK(mode_has_been_calculated_);
		// Initialize variables
		vec_t location_par;
		double* location_par_ptr_dummy;//not used
		UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		if (matrix_inversion_method_ == "iterative") {
			// calculate P^(-1) RV
			den_mat_t PI_RV(dim_mode_, num_rand_vec_trace_), L_inv_Z, DI_L_plus_D_t_PI_RV;
			if (cg_preconditioner_type_ == "incomplete_cholesky") {
				L_inv_Z.resize(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					L_inv_Z.col(i) = L_SigmaI_plus_ZtWZ_rm_.triangularView<Eigen::Lower>().solve(rand_vec_trace_P_.col(i));
				}
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					PI_RV.col(i) = (L_SigmaI_plus_ZtWZ_rm_.transpose().template triangularView<Eigen::Upper>()).solve(L_inv_Z.col(i));
				}
			}
			else if (cg_preconditioner_type_ == "ssor") {
				L_inv_Z.resize(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					L_inv_Z.col(i) = P_SSOR_L_D_sqrt_inv_rm_.triangularView<Eigen::Lower>().solve(rand_vec_trace_P_.col(i));
				}
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					PI_RV.col(i) = (P_SSOR_L_D_sqrt_inv_rm_.transpose().template triangularView<Eigen::Upper>()).solve(L_inv_Z.col(i));
				}
				//For variance reduction
				DI_L_plus_D_t_PI_RV.resize(dim_mode_, num_rand_vec_trace_);
				den_mat_t L_plus_D_t_PI_RV(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					L_plus_D_t_PI_RV.col(i) = SigmaI_plus_ZtWZ_rm_.triangularView<Eigen::Upper>() * PI_RV.col(i);
				}
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					DI_L_plus_D_t_PI_RV.col(i) = P_SSOR_D_inv_.asDiagonal() * L_plus_D_t_PI_RV.col(i);
				}
			}
			else {
				Log::REFatal("Preconditioner type '%s' is not supported for calculating gradients ", cg_preconditioner_type_.c_str());
			}
			CHECK(SigmaI_plus_ZtWZ_inv_RV_.rows() == dim_mode_);
			CHECK(SigmaI_plus_ZtWZ_inv_RV_.cols() == num_rand_vec_trace_);
			// Z (Sigma^-1 + Z^T W Z)^-1 z_i and Z P^-1 z_i as n x t matrices, only needed for the additional likelihood parameters
			den_mat_t Z_SigmaI_plus_ZtWZ_inv_RV, Z_PI_RV;
			if (calc_aux_par_grad) {
				Z_SigmaI_plus_ZtWZ_inv_RV.resize(num_data_, num_rand_vec_trace_);
				Z_PI_RV.resize(num_data_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					Z_SigmaI_plus_ZtWZ_inv_RV.col(i) = (*Zt_).transpose() * SigmaI_plus_ZtWZ_inv_RV_.col(i);
					Z_PI_RV.col(i) = (*Zt_).transpose() * PI_RV.col(i);
				}
			}
			//calculate gradient of approx. marginal likelihood wrt the mode
			vec_t trace_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z;
			vec_t Z_SigmaI_plus_ZtWZ_inv_d_mll_d_mode;
			vec_t SigmaI_plus_ZtWZ_inv_d_mll_d_mode;
			if (grad_information_wrt_mode_non_zero_) {
				vec_t deriv_information_diag_loc_par(num_data_);//usually vector of negative third derivatives of log-likelihood
				CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par.data(), deriv_information_diag_loc_par);
				// Stochastic trace: tr((Sigma^(-1) + Z^T W Z)^(-1) Z^T dW/dloc_par Z) per observation, i.e., the row means of
				//	(Z (Sigma^-1 + Z^T W Z)^-1 RV) * dW/dloc_par * (Z P^-1 RV). It is calculated in blocks of rows so that no n x t
				//	matrices are formed. The block size is a multiple of every packet size of Eigen, so that every row is summed in
				//	the same order as without blocks
				const data_size_t block_size = 1024;
				const data_size_t num_blocks = (num_data_ + block_size - 1) / block_size;
				trace_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z.resize(num_data_);
#pragma omp parallel
				{
					den_mat_t Z_SigmaI_plus_ZtWZ_inv_RV_block, Z_PI_RV_block, W_deriv_loc_par_rep, RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z_PI_RV;
#pragma omp for schedule(static)
					for (data_size_t block = 0; block < num_blocks; ++block) {
						const data_size_t first = block * block_size;
						const data_size_t num_rows = std::min(block_size, num_data_ - first);
						Z_SigmaI_plus_ZtWZ_inv_RV_block.noalias() = (*Zt_).middleCols(first, num_rows).transpose() * SigmaI_plus_ZtWZ_inv_RV_;
						Z_PI_RV_block.noalias() = (*Zt_).middleCols(first, num_rows).transpose() * PI_RV;
						W_deriv_loc_par_rep = deriv_information_diag_loc_par.segment(first, num_rows).replicate(1, num_rand_vec_trace_);
						RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z_PI_RV = (Z_SigmaI_plus_ZtWZ_inv_RV_block.array() * W_deriv_loc_par_rep.array() * Z_PI_RV_block.array()).matrix();
						trace_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z.segment(first, num_rows) = RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z_PI_RV.rowwise().mean();
					}
				}
				//Stochastic trace: tr((Sigma^(-1) + Z^T W Z)^(-1) Z^T dW/db_j Z)
				vec_t d_mll_d_mode = (*Zt_) * trace_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z;
				d_mll_d_mode *= 0.5;
				//For implicit derivatives: calculate (Sigma^(-1) + Z^T W Z)^(-1) d_mll_d_mode
				bool has_NA_or_Inf = false;
				SigmaI_plus_ZtWZ_inv_d_mll_d_mode = vec_t(dim_mode_);
				int num_cg_steps_dummy;
				if (!TryCGRandomEffectsVecGPU(d_mll_d_mode, SigmaI_plus_ZtWZ_inv_d_mll_d_mode, has_NA_or_Inf, cg_max_num_it_,
					CgDeltaConvImplicitDeriv(), true, false, num_cg_steps_dummy, cg_convergence_params_)) {
					CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, d_mll_d_mode, SigmaI_plus_ZtWZ_inv_d_mll_d_mode, has_NA_or_Inf,
						cg_max_num_it_, CgDeltaConvImplicitDeriv(), true, ZERO_RHS_CG_THRESHOLD, false, cg_preconditioner_type_,
						L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
						cg_convergence_params_);
				}
				if (has_NA_or_Inf) {
					Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
				}
				if (calc_F_grad || calc_aux_par_grad) {
					Z_SigmaI_plus_ZtWZ_inv_d_mll_d_mode = (*Zt_).transpose() * SigmaI_plus_ZtWZ_inv_d_mll_d_mode;
				}
			}
			// calculate gradient wrt covariance parameters
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			if (calc_cov_grad && some_cov_par_estimated) {
				vec_t SigmaI_mode;
				if (has_vecchia_gp) {
					SigmaI_mode = vec_t(dim_mode_);
					SigmaI_mode.segment(0, dim_re_group) = SigmaI * mode_.segment(0, dim_re_group);
					SigmaI_mode.segment(dim_re_group, dim_gp) = B.transpose() * (D_inv * (B * (mode_.segment(dim_re_group, dim_gp))));
				}
				else {
					SigmaI_mode = SigmaI * mode_;
				}
				sp_mat_t I_j(dim_mode_, dim_mode_);
				for (int j = 0; j < num_grouped_RE; ++j) {
					if (estimate_cov_par_index[j] > 0) {
						// calculate explicit derivative of approx. mariginal log-likelihood
						const int first_re = cum_num_rand_eff_cluster_i[j];
						const int num_re_j = cum_num_rand_eff_cluster_i[j + 1] - first_re;
						std::vector<Triplet_t> triplets(num_re_j);
						double explicit_derivative = 0.;
						ParallelSum(num_re_j, [&](int k, double& explicit_derivative) {
							const int i = first_re + k;
							triplets[k] = Triplet_t(i, i, 1.);
							explicit_derivative += SigmaI_mode[i] * mode_[i];
						}, explicit_derivative);
						explicit_derivative *= -0.5;
						I_j.setFromTriplets(triplets.begin(), triplets.end());
						double cov_par_inv = SigmaI.coeff(cum_num_rand_eff_cluster_i[j], cum_num_rand_eff_cluster_i[j]);
						//Stochastic trace: tr((Sigma^(-1) + Z^T W Z)^(-1) dSigma^(-1)/dtheta_j)
						vec_t RVt_SigmaI_plus_ZtWZ_inv_SigmaI_deriv_PI_RV = -cov_par_inv * ((SigmaI_plus_ZtWZ_inv_RV_.cwiseProduct(I_j * PI_RV)).colwise().sum()).transpose(); //old: -1. * ((SigmaI_plus_ZtWZ_inv_RV_.cwiseProduct((I_j * SigmaI.coeff(cum_num_rand_eff_cluster_i[j], cum_num_rand_eff_cluster_i[j])) * PI_RV)).colwise().sum()).transpose();
						double trace_SigmaI_plus_ZtWZ_inv_SigmaI_deriv = RVt_SigmaI_plus_ZtWZ_inv_SigmaI_deriv_PI_RV.mean();
						if (cg_preconditioner_type_ == "ssor" && !has_vecchia_gp) {//Variance reduction								
							//deterministic tr(D^(-1) dSigma^(-1)/dtheta_j)
							double tr_D_inv_SigmaI_deriv = -cov_par_inv * (P_SSOR_D_inv_.cwiseProduct(I_j.diagonal())).sum();
							//stochastic tr(P^(-1) dP/dtheta_j)
							den_mat_t neg_SigmaI_deriv_DI_L_plus_D_t_PI_RV = cov_par_inv * (I_j * DI_L_plus_D_t_PI_RV);
							vec_t RVt_PI_P_deriv_PI_RV = -2. * ((PI_RV.cwiseProduct(neg_SigmaI_deriv_DI_L_plus_D_t_PI_RV)).colwise().sum()).transpose();
							RVt_PI_P_deriv_PI_RV += ((DI_L_plus_D_t_PI_RV.cwiseProduct(neg_SigmaI_deriv_DI_L_plus_D_t_PI_RV)).colwise().sum()).transpose();
							double tr_PI_P_deriv = RVt_PI_P_deriv_PI_RV.mean();								
							double c_opt;//optimal c
							CalcOptimalC(RVt_SigmaI_plus_ZtWZ_inv_SigmaI_deriv_PI_RV, RVt_PI_P_deriv_PI_RV, c_opt);
							trace_SigmaI_plus_ZtWZ_inv_SigmaI_deriv += c_opt * (tr_D_inv_SigmaI_deriv - tr_PI_P_deriv);
						}
						explicit_derivative += 0.5 * (trace_SigmaI_plus_ZtWZ_inv_SigmaI_deriv + cum_num_rand_eff_cluster_i[j + 1] - cum_num_rand_eff_cluster_i[j]);
						cov_grad[j] = explicit_derivative;
						if (grad_information_wrt_mode_non_zero_) {
							// calculate implicit derivative (through mode) of approx. mariginal log-likelihood
							cov_grad[j] += SigmaI_plus_ZtWZ_inv_d_mll_d_mode.dot(I_j * ((*Zt_) * first_deriv_ll_));
						}
					}
				}//end loop j < num_grouped_RE
				if (has_vecchia_gp) {
					CHECK(num_sets_re_ == 1);
					const int num_par_gp = (int)B_grad.size();
					CHECK((int)D_grad.size() == num_par_gp);
					// The derivatives of the precision matrix B^T D^-1 B of the GP are applied without forming them, see
					//	'VecchiaPrecisionDerivative'. They are zero outside the GP block, which consists of the last dim_gp random effects
					const sp_mat_rm_t B_rm(B);
					const vec_t D_inv_diag = D_inv.diagonal();
					const vec_t mode_gp = mode_.segment(dim_re_group, dim_gp);
					// GP blocks of the stochastic trace estimator mean_j(y_j^T dSigma^-1 x_j) of tr(A^-1 dSigma^-1) with Y = A^-1 RV and
					//	X = P^-1 RV, and B Y and B X, which do not depend on the parameter
					const Eigen::Ref<const den_mat_t> trace_Y = SigmaI_plus_ZtWZ_inv_RV_.bottomRows(dim_gp);
					const Eigen::Ref<const den_mat_t> trace_X = PI_RV.bottomRows(dim_gp);
					den_mat_t B_trace_Y, B_trace_X, B_grad_trace_Y, B_grad_trace_X;
					MultiplyColumnsInParallel(B_rm, trace_Y, B_trace_Y);
					MultiplyColumnsInParallel(B_rm, trace_X, B_trace_X);
					// For the implicit term: differentiating the stationarity condition Z^T * l'(mode) = SigmaI * mode
					//	gives d mode / dtheta = -A^{-1} * SigmaI_deriv * mode, i.e. the right-hand side below is
					//	-SigmaI_deriv * mode, which is non-zero on the GP block only
					vec_t rhs(dim_mode_);
					rhs.setZero();
					for (int p = 0; p < num_par_gp; ++p) {
						const int cov_ind = (int)num_grouped_RE + p;
						if (cov_ind >= (int)estimate_cov_par_index.size()) {
							Log::REFatal("estimate_cov_par_index too short for Vecchia GP params in CalcGradNegMargLikelihoodLaplaceApproxGroupedRE");
						}
						if (estimate_cov_par_index[cov_ind] <= 0) {
							continue;
						}
						// The first parameter is the variance: dSigma^-1 = -Sigma^-1, i.e., B_grad = 0 and D_grad = D
						const sp_mat_t* B_grad_p = nullptr;
						vec_t D_inv_D_grad_D_inv = D_inv_diag;
						if (p > 0) {
							B_grad_p = &B_grad[p];
							const vec_t D_grad_diag = D_grad[p].diagonal();
							D_inv_D_grad_D_inv = D_inv_diag.cwiseProduct(D_grad_diag).cwiseProduct(D_inv_diag);
						}
						const VecchiaPrecisionDerivative SigmaI_deriv(B_rm, D_inv_diag, B_grad_p, D_inv_D_grad_D_inv);
						// Explicit term: 0.5 * mode^T SigmaI_deriv mode
						const vec_t SigmaI_deriv_mode_gp = SigmaI_deriv.Apply(mode_gp);
						double explicit_derivative = 0.5 * mode_gp.dot(SigmaI_deriv_mode_gp);
						// Trace term: 0.5 * tr(A^{-1} SigmaI_deriv)
						SigmaI_deriv.MultiplyBGrad(trace_Y, B_grad_trace_Y);
						SigmaI_deriv.MultiplyBGrad(trace_X, B_grad_trace_X);
						explicit_derivative += 0.5 * SigmaI_deriv.BilinearForms(B_trace_Y, B_grad_trace_Y, B_trace_X, B_grad_trace_X).mean();
						//  Log-determinant term for +0.5 log|Sigma|
						if (p == 0) {
							explicit_derivative += 0.5 * dim_gp;
						}
						else {
							explicit_derivative += 0.5 * (D_inv.diagonal().array() * D_grad[p].diagonal().array()).sum();
						}
						cov_grad[cov_ind] = explicit_derivative;
						// Implicit term through mode
						// Iterative: we already computed A^{-1} d_mll_d_mode as SigmaI_plus_ZtWZ_inv_d_mll_d_mode
						if (grad_information_wrt_mode_non_zero_) {
							rhs.setZero();
							rhs.segment(dim_re_group, dim_gp) = -SigmaI_deriv_mode_gp;
							cov_grad[cov_ind] += SigmaI_plus_ZtWZ_inv_d_mll_d_mode.dot(rhs);
						}
					} // end loop over GP params
				} // end has_vecchia_gp
			}//end calc_cov_grad
			// calculate gradient wrt fixed effects
			if (calc_F_grad) {
				fixed_effect_grad = -first_deriv_ll_;
				if (grad_information_wrt_mode_non_zero_) {
					fixed_effect_grad += 0.5 * trace_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_loc_par_Z - Z_SigmaI_plus_ZtWZ_inv_d_mll_d_mode.cwiseProduct(information_ll_);
				}
				// Second (zeta) block on the ITERATIVE grouped-RE path, calculated separately from the eta block above. Its
				// log-determinant term needs the DATA-scale diagonal of (Sigma^-1+ZtWZ)^-1, which is only available as a
				// stochastic estimate here (the ratio trick used for the eta block is not applicable since dJ_eta/deta
				// vanishes at the observations that matter for these likelihoods). Note that 'gaussian_heteroscedastic'
				// only reaches this point with grad_information_wrt_mode_non_zero_ == false (its information does not
				// depend on the mode), which is why the eta-block branch above and this one are mutually exclusive for it
				if (HasExtraFEBlocks()) {
					// This branch is entered unconditionally, whereas the zeta block of 'gaussian_heteroscedastic' used to be
					// calculated only when the eta-block branch above was NOT entered. The two are equivalent only as long as
					// that likelihood's information does not depend on the mode, which is asserted here
					CHECK(likelihood_type_ != "gaussian_heteroscedastic" || !grad_information_wrt_mode_non_zero_);
					vec_t diag_data;
					if (ExtraFEBlocksGradNeedDiag(grad_information_wrt_mode_non_zero_)) {
						diag_data = CalcStochDataScaleDiagSigmaIPlusZtWZInv();
					}
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par.data(), information_ll_, diag_data,
						Z_SigmaI_plus_ZtWZ_inv_d_mll_d_mode, nullptr, grad_information_wrt_mode_non_zero_, fixed_effect_grad);
				}
			}//end calc_F_grad
			// calculate gradient wrt additional likelihood parameters
			if (calc_aux_par_grad) {
				vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
				vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
				vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
				vec_t d_mode_d_aux_par;
				CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par.data(), neg_likelihood_deriv.data());
				for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
					CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par.data(), ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
					//stochastic tr((Sigma^(-1) + Z^T W Z)^(-1) Z^T dW/daux Z)
					vec_t RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_aux_Z_PI_RV = ((Z_SigmaI_plus_ZtWZ_inv_RV.cwiseProduct(deriv_information_aux_par.asDiagonal() * Z_PI_RV)).colwise().sum()).transpose();
					double tr_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_aux_Z = RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_aux_Z_PI_RV.mean();
					double d_detmll_d_aux_par = tr_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_aux_Z;
					if (cg_preconditioner_type_ == "ssor") {
						//Variance reduction
						sp_mat_t ZtdWZ = (*Zt_) * deriv_information_aux_par.asDiagonal() * (*Zt_).transpose();
						//deterministic tr(D^(-1) diag(Z^T dW/daux Z))
						double tr_D_inv_diag_Zt_W_deriv_aux_Z = (P_SSOR_D_inv_.cwiseProduct(ZtdWZ.diagonal())).sum();
						//stochastic tr(P^(-1) dP/daux)
						den_mat_t Ltriang_Zt_W_deriv_aux_Z_DI_L_plus_D_t_PI_RV = ZtdWZ.triangularView<Eigen::Lower>() * DI_L_plus_D_t_PI_RV;
						vec_t RVt_PI_P_deriv_PI_RV = 2. * ((PI_RV.cwiseProduct(Ltriang_Zt_W_deriv_aux_Z_DI_L_plus_D_t_PI_RV)).colwise().sum()).transpose();
						RVt_PI_P_deriv_PI_RV -= ((DI_L_plus_D_t_PI_RV.cwiseProduct(Ltriang_Zt_W_deriv_aux_Z_DI_L_plus_D_t_PI_RV)).colwise().sum()).transpose();
						double tr_PI_P_deriv = RVt_PI_P_deriv_PI_RV.mean();
						//optimal c
						double c_opt;
						CalcOptimalC(RVt_SigmaI_plus_ZtWZ_inv_Zt_W_deriv_aux_Z_PI_RV, RVt_PI_P_deriv_PI_RV, c_opt);
						d_detmll_d_aux_par += c_opt * (tr_D_inv_diag_Zt_W_deriv_aux_Z - tr_PI_P_deriv);
					}
					aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par;
					if (grad_information_wrt_mode_non_zero_) {
						aux_par_grad[ind_ap] += Z_SigmaI_plus_ZtWZ_inv_d_mll_d_mode.dot(second_deriv_loc_aux_par);
					}
				}
				SetGradAuxParsNotEstimated(aux_par_grad);
			}//end calc_aux_par_grad
		}//end iterative
		else {//Cholesky decomposition
			// Entries of (Sigma^-1 + Zt*W*Z)^-1 on the sparsity pattern of its Cholesky factor (selected inversion). Products with
			//	(Sigma^-1 + Zt*W*Z)^-1 are calculated with solves, the inverse of the Cholesky factor is not sparse
			const SparseInverseEntries SigmaI_plus_ZtWZ_inv_entries(chol_fact_SigmaI_plus_ZtWZ_grouped_.CholFactMatrix(),
				chol_fact_SigmaI_plus_ZtWZ_grouped_.permutationP().indices());
			sp_mat_t SigmaI_plus_ZtWZ_inv;
			// Data-scale diagonal of (Sigma^-1 + Zt*W*Z)^-1, i.e. diag(Z (Sigma^-1 + Zt*W*Z)^-1 Z^T)
			vec_t Z_SigmaI_plus_ZtWZ_inv_Zt_diag;
			if (grad_information_wrt_mode_non_zero_ || (calc_F_grad && HasExtraFEBlocks() && ExtraFEBlocksGradNeedDiag(true))) {
				Z_SigmaI_plus_ZtWZ_inv_Zt_diag = SigmaI_plus_ZtWZ_inv_entries.DiagZAinvZt(*Zt_);
			}
			// calculate gradient of approx. marginal likelihood wrt the mode
			vec_t deriv_information_diag_loc_par;//usually vector of negative third derivatives of log-likelihood
			vec_t d_mll_d_mode;
			if (grad_information_wrt_mode_non_zero_) {
				deriv_information_diag_loc_par = vec_t(num_data_);
				CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par.data(), deriv_information_diag_loc_par);
				sp_mat_t Zt_deriv_information_loc_par = (*Zt_) * deriv_information_diag_loc_par.asDiagonal();//every column of Z multiplied elementwise by deriv_information_diag_loc_par
				// Note: Z^T * diag(diag_d_W_d_mode_i) * Z = Z^T * diag(Z.col(i) * deriv_information_diag_loc_par) * Z
				d_mll_d_mode = 0.5 * (Zt_deriv_information_loc_par * Z_SigmaI_plus_ZtWZ_inv_Zt_diag);
			}
			// old equivalent code
//				if (grad_information_wrt_mode_non_zero_) {
//					deriv_information_diag_loc_par = vec_t(num_data_);
//					CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par.data(), deriv_information_diag_loc_par);
//					d_mll_d_mode = vec_t(dim_mode_);
//					sp_mat_t Zt_deriv_information_loc_par = (*Zt_) * deriv_information_diag_loc_par.asDiagonal();//every column of Z multiplied elementwise by deriv_information_diag_loc_par
//#pragma omp parallel for schedule(static)
//					for (int ire = 0; ire < dim_mode_; ++ire) {
//						//calculate Z^T * diag(diag_d_W_d_mode_i) * Z = Z^T * diag(Z.col(i) * deriv_information_diag_loc_par) * Z
//						d_mll_d_mode[ire] = 0.;
//						double entry_ij;
//						for (data_size_t i = 0; i < num_data_; ++i) {
//							entry_ij = Zt_deriv_information_loc_par.coeff(ire, i);
//							if (std::abs(entry_ij) > EPSILON_NUMBERS) {
//								vec_t L_inv_Zt_col_i = L_inv * (*Zt_).col(i);
//								d_mll_d_mode[ire] += entry_ij * (L_inv_Zt_col_i.squaredNorm());
//							}
//						}
//						d_mll_d_mode[ire] *= 0.5;
//					}
//				}
			// calculate gradient wrt covariance parameters
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			if (calc_cov_grad && some_cov_par_estimated) {
				sp_mat_t ZtWZ = (*Zt_) * information_ll_.asDiagonal() * (*Zt_).transpose();
				vec_t d_mode_d_par;//derivative of mode wrt to a covariance parameter
				vec_t v_aux;//auxiliary variable for caclulating d_mode_d_par
				vec_t SigmaI_mode;
				if (has_vecchia_gp) {
					SigmaI_mode = vec_t(dim_mode_);
					SigmaI_mode.segment(0, dim_re_group) = SigmaI * mode_.segment(0, dim_re_group);
					SigmaI_mode.segment(dim_re_group, dim_gp) = B.transpose() * (D_inv * (B * (mode_.segment(dim_re_group, dim_gp))));
				}
				else {
					SigmaI_mode = SigmaI * mode_;
				}
				sp_mat_t I_j(dim_mode_, dim_mode_);//Diagonal matrix with 1 on the diagonal for all random effects of component j and 0's otherwise
				sp_mat_t I_j_ZtWZ;
				for (int j = 0; j < num_grouped_RE; ++j) {
					if (estimate_cov_par_index[j] > 0) {
						// calculate explicit derivative of approx. mariginal log-likelihood
						const int first_re = cum_num_rand_eff_cluster_i[j];
						const int num_re_j = cum_num_rand_eff_cluster_i[j + 1] - first_re;
						std::vector<Triplet_t> triplets(num_re_j);//for constructing I_j
						double explicit_derivative = 0.;
						ParallelSum(num_re_j, [&](int k, double& explicit_derivative) {
							const int i = first_re + k;
							triplets[k] = Triplet_t(i, i, 1.);
							explicit_derivative += SigmaI_mode[i] * mode_[i];
						}, explicit_derivative);
						explicit_derivative *= -0.5;
						I_j.setFromTriplets(triplets.begin(), triplets.end());
						I_j_ZtWZ = I_j * ZtWZ;
						SigmaI_plus_ZtWZ_inv = I_j_ZtWZ;
						SigmaI_plus_ZtWZ_inv_entries.OnSparsityPattern(SigmaI_plus_ZtWZ_inv);
						explicit_derivative += 0.5 * (SigmaI_plus_ZtWZ_inv.cwiseProduct(I_j_ZtWZ)).sum();
						SigmaI_plus_ZtWZ_inv.resize(0, 0);
						cov_grad[j] = explicit_derivative;
						if (grad_information_wrt_mode_non_zero_) {
							// calculate implicit derivative (through mode) of approx. mariginal log-likelihood
							d_mode_d_par = chol_fact_SigmaI_plus_ZtWZ_grouped_.solve(I_j * ((*Zt_) * first_deriv_ll_));
							cov_grad[j] += d_mll_d_mode.dot(d_mode_d_par);
						}
					}
				}
				if (has_vecchia_gp) {
					CHECK(num_sets_re_ == 1);
					const int num_par_gp = (int)B_grad.size();
					CHECK((int)D_grad.size() == num_par_gp);						
					sp_mat_t SigmaI_plus_ZtWZ_inv_on_pattern;// (SigmaI_plus_ZtWZ)^-1 on the sparsity pattern of SigmaI_deriv (GP block), computing the full inverse is too expensive
					sp_mat_t D_inv_B = D_inv * B;// D_inv_B for GP block
					sp_mat_t SigmaI_deriv_gp; // dim_gp x dim_gp
					sp_mat_t SigmaI_deriv_full;// dim_mode_ x dim_mode_ (embedded gp block)
					sp_mat_t Bt_Dinv_Bgrad, BgradT_Dinv_B;
					for (int p = 0; p < num_par_gp; ++p) {
						const int cov_ind = num_grouped_RE + p;
						if (cov_ind >= (int)estimate_cov_par_index.size()) {
							Log::REFatal("estimate_cov_par_index too short for Vecchia GP params in CalcGradNegMargLikelihoodLaplaceApproxGroupedRE");
						}
						if (estimate_cov_par_index[cov_ind] <= 0) {
							continue;
						}
						// Build SigmaI_deriv_gp for GP precision: d(B^T D^{-1} B)/dtheta = B_grad^T D^{-1} B + B^T D^{-1} B_grad - (D^{-1}B)^T D_grad (D^{-1}B)
						if (p == 0) {
							SigmaI_deriv_gp = -B.transpose() * D_inv_B;  // Special case: if p==0 is the variance parameter: SigmaI_deriv_gp = -SigmaI_gp
						}
						else {
							BgradT_Dinv_B = B_grad[p].transpose() * D_inv_B;
							Bt_Dinv_Bgrad = BgradT_Dinv_B.transpose();
							SigmaI_deriv_gp = BgradT_Dinv_B + Bt_Dinv_Bgrad - D_inv_B.transpose() * D_grad[p] * D_inv_B;
							Bt_Dinv_Bgrad.resize(0, 0);
							BgradT_Dinv_B.resize(0, 0);
						}
						//  Embed into full precision derivative (block-diagonal): SigmaI_deriv_full has zeros on grouped RE block and SigmaI_deriv_gp on GP block
						GPBoost::MakeBlockDiag_I_B(SigmaI_deriv_gp, dim_re_group, SigmaI_deriv_full, true);
						const vec_t SigmaI_deriv_mode = SigmaI_deriv_full * mode_;
						// Compute inverse-on-pattern for trace term:
						SigmaI_plus_ZtWZ_inv_on_pattern = SigmaI_deriv_full;
						SigmaI_plus_ZtWZ_inv_entries.OnSparsityPattern(SigmaI_plus_ZtWZ_inv_on_pattern);
						double explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode) +
							(SigmaI_deriv_full.cwiseProduct(SigmaI_plus_ZtWZ_inv_on_pattern)).sum());
						// Add derivative of +0.5*log|Sigma| term (equivalently -0.5*log|Sigma^{-1}|)
						if (p == 0) {								
							explicit_derivative += 0.5 * dim_gp;// variance parameter
						}
						else {
							explicit_derivative += 0.5 * (D_inv.diagonal().array() * D_grad[p].diagonal().array()).sum();
						}
						cov_grad[cov_ind] = explicit_derivative;
						// Implicit derivative via mode: differentiating the stationarity condition Z^T * l'(mode) = SigmaI * mode
						//	gives d mode / dtheta = -(SigmaI_plus_ZtWZ)^-1 * SigmaI_deriv * mode
						if (grad_information_wrt_mode_non_zero_) {
							d_mode_d_par = chol_fact_SigmaI_plus_ZtWZ_grouped_.solve(SigmaI_deriv_mode);
							d_mode_d_par *= -1.;
							cov_grad[cov_ind] += d_mll_d_mode.dot(d_mode_d_par);
						}
						SigmaI_deriv_gp.resize(0, 0);
						SigmaI_deriv_full.resize(0, 0);
						SigmaI_plus_ZtWZ_inv_on_pattern.resize(0, 0);
					} // end loop over GP parameters p
				} // end has_vecchia_gp
			}//end calc_cov_grad
			// calculate gradient wrt fixed effects
			if (calc_F_grad) {
				fixed_effect_grad = -first_deriv_ll_;
				if (grad_information_wrt_mode_non_zero_) {
					CHECK(first_deriv_information_loc_par_caluclated_);
					vec_t d_detmll_d_F = 0.5 * deriv_information_diag_loc_par.cwiseProduct(Z_SigmaI_plus_ZtWZ_inv_Zt_diag);
					vec_t SigmaI_plus_ZtWZ_inv_d_mll_d_mode = chol_fact_SigmaI_plus_ZtWZ_grouped_.solve(d_mll_d_mode);
					vec_t d_mll_d_modeT_SigmaI_plus_ZtWZ_inv_Zt_W = ((*Zt_).transpose() * SigmaI_plus_ZtWZ_inv_d_mll_d_mode).cwiseProduct(information_ll_);
					fixed_effect_grad += d_detmll_d_F - d_mll_d_modeT_SigmaI_plus_ZtWZ_inv_Zt_W;
				}//end grad_information_wrt_mode_non_zero_
				if (HasExtraFEBlocks()) {
					vec_t diag_data, Z_Ainv_d_mll_d_mode;
					if (ExtraFEBlocksGradNeedDiag(true)) {
						diag_data = Z_SigmaI_plus_ZtWZ_inv_Zt_diag;// data-scale diagonal of (Sigma^-1 + Zt*W*Z)^-1
					}
					if (ExtraFEBlocksGradNeedImpl(true)) {
						Z_Ainv_d_mll_d_mode = (*Zt_).transpose() * chol_fact_SigmaI_plus_ZtWZ_grouped_.solve(d_mll_d_mode);// = Z (Sigma^-1+ZtWZ)^-1 d_mll_d_mode (data scale)
					}
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par.data(), information_ll_, diag_data,
						Z_Ainv_d_mll_d_mode, nullptr, true, fixed_effect_grad);
				}
			}//end calc_F_grad
			// calculate gradient wrt additional likelihood parameters
			if (calc_aux_par_grad) {
				vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
				vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
				vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
				vec_t d_mode_d_aux_par;
				CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par.data(), neg_likelihood_deriv.data());
				for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
					CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par.data(), ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
					sp_mat_t ZtdWZ = (*Zt_) * deriv_information_aux_par.asDiagonal() * (*Zt_).transpose();
					SigmaI_plus_ZtWZ_inv = ZtdWZ;
					SigmaI_plus_ZtWZ_inv_entries.OnSparsityPattern(SigmaI_plus_ZtWZ_inv);
					double d_detmll_d_aux_par = (SigmaI_plus_ZtWZ_inv.cwiseProduct(ZtdWZ)).sum();
					aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par;
					if (grad_information_wrt_mode_non_zero_) {
						d_mode_d_aux_par = chol_fact_SigmaI_plus_ZtWZ_grouped_.solve((*Zt_) * second_deriv_loc_aux_par);
						aux_par_grad[ind_ap] += d_mll_d_mode.dot(d_mode_d_aux_par);
					}
				}
				SetGradAuxParsNotEstimated(aux_par_grad);
			}//end calc_aux_par_grad
		}//end Cholesky decomposition
	}//end CalcGradNegMargLikelihoodLaplaceApproxGroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const double sigma2,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		bool call_for_std_dev_coef,
		const std::vector<int>& estimate_cov_par_index) {
		GPB_PHASE_TIMER("laplace_gradient");
		CheckModeJacobianIsImplemented(__func__);
		if (calc_mode) {// Calculate mode and Cholesky factor of Sigma^-1 + W at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale(y_data, y_data_int, fixed_effects, sigma2, mll);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		CHECK(mode_has_been_calculated_);
		// Initialize variables
		vec_t location_par(dim_location_par_);//location parameter = mode of random effects + fixed effects (+ possibly additional fixed-effects-only blocks)
		double* location_par_ptr_dummy;//not used
		UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
		// calculate gradient of approx. marginal likelihood wrt the mode
		vec_t deriv_information_diag_loc_par;//usually vector of negative third derivatives of log-likelihood
		vec_t d_mll_d_mode;
		if (grad_information_wrt_mode_non_zero_ && !iid_model_) {
			d_mll_d_mode = vec_t(dim_mode_);
			deriv_information_diag_loc_par = vec_t(num_data_);
			CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par.data(), deriv_information_diag_loc_par);
			CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_diag_loc_par.data(), d_mll_d_mode.data(), true);
			d_mll_d_mode.array() /= 2. * diag_SigmaI_plus_ZtWZ_.array();
		}
		// calculate gradient wrt covariance parameters
		if (calc_cov_grad && estimate_cov_par_index[0]) {
			double explicit_derivative = -0.5 * (mode_.array() * mode_.array()).sum() / sigma2 +
				0.5 * (information_ll_.array() / diag_SigmaI_plus_ZtWZ_.array()).sum();
			cov_grad[0] = explicit_derivative;
			if (grad_information_wrt_mode_non_zero_ && !iid_model_) {
				CHECK(first_deriv_information_loc_par_caluclated_);
				// calculate implicit derivative (through mode) of approx. mariginal log-likelihood
				vec_t d_mode_d_par = first_deriv_ll_;
				d_mode_d_par.array() /= diag_SigmaI_plus_ZtWZ_.array();
				cov_grad[0] += d_mll_d_mode.dot(d_mode_d_par);
			}
		}//end calc_cov_grad
		// calculate gradient wrt fixed effects
		if (calc_F_grad) {
#pragma omp parallel for schedule(static)
			for (int i = 0; i < num_data_; ++i) {
				//fixed_effect_grad[i] = -first_deriv_ll_[i];
				fixed_effect_grad[i] = -first_deriv_ll_data_scale_[i];
				if (grad_information_wrt_mode_non_zero_ && !iid_model_) {
					fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par[i] / diag_SigmaI_plus_ZtWZ_[random_effects_indices_of_data_[i]] - //=d_detmll_d_F
						d_mll_d_mode[random_effects_indices_of_data_[i]] * information_ll_data_scale_[i] / diag_SigmaI_plus_ZtWZ_[random_effects_indices_of_data_[i]];//=implicit derivative = d_mll_d_mode * d_mode_d_F
				}
			}
			if (HasExtraFEBlocks()) {
				// NOTE: unlike the other approximations, this one stores the DIAGONAL OF (Sigma^-1+ZtWZ) ITSELF rather than
				// of its inverse, so the reciprocal has to be formed here to match the convention of the gradient function
				vec_t zeta_diag, zeta_impl;
				if (ExtraFEBlocksGradNeedDiag(true)) {
					zeta_diag = diag_SigmaI_plus_ZtWZ_.cwiseInverse();
					if (ExtraFEBlocksGradNeedImpl(true)) {
						zeta_impl = d_mll_d_mode.cwiseProduct(zeta_diag);
					}
				}
				CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par.data(), information_ll_data_scale_,
					zeta_diag, zeta_impl, random_effects_indices_of_data_, true, fixed_effect_grad);
			}
		}//end calc_F_grad
		// calculate gradient wrt additional likelihood parameters
		if (calc_aux_par_grad) {
			vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
			vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
			vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
			CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par.data(), neg_likelihood_deriv.data());
			for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
				CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par.data(), ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
				double d_detmll_d_aux_par = 0., implicit_derivative = 0.;// = implicit derivative = d_mll_d_mode * d_mode_d_aux_par
				if (!iid_model_) {
					ParallelSum(num_data_, [&](int i, double& d_detmll_d_aux_par, double& implicit_derivative) {
						d_detmll_d_aux_par += deriv_information_aux_par[i] / diag_SigmaI_plus_ZtWZ_[random_effects_indices_of_data_[i]];
						if (grad_information_wrt_mode_non_zero_) {
							implicit_derivative += d_mll_d_mode[random_effects_indices_of_data_[i]] * second_deriv_loc_aux_par[i] / diag_SigmaI_plus_ZtWZ_[random_effects_indices_of_data_[i]];
						}
					}, d_detmll_d_aux_par, implicit_derivative);
				}
				aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par + implicit_derivative;
				//Equivalent code:
				//vec_t Zt_second_deriv_loc_aux_par, diag_Zt_deriv_information_loc_par_Z;
				//CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, second_deriv_loc_aux_par, Zt_second_deriv_loc_aux_par, true);
				//CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par, diag_Zt_deriv_information_loc_par_Z, true);
				//double d_detmll_d_aux_par = (diag_Zt_deriv_information_loc_par_Z.array() / diag_SigmaI_plus_ZtWZ_.array()).sum();
				//double implicit_derivative = (d_mll_d_mode.array() * Zt_second_deriv_loc_aux_par.array() / diag_SigmaI_plus_ZtWZ_.array()).sum();
			}
			SetGradAuxParsNotEstimated(aux_par_grad);
		}//end calc_aux_par_grad
	}//end CalcGradNegMargLikelihoodLaplaceApproxOnlyOneGroupedRECalculationsOnREScale

	template <typename T_mat, typename T_chol>
	VecchiaPrecisionDerivative Likelihood<T_mat, T_chol>::PrecisionDerivativeFSVA(int num_comps_total,
		int ipar,
		const std::vector<sp_mat_t>& B_grad,
		const std::vector<sp_mat_t>& D_grad,
		const vec_t& D_inv_diag) const {
		if (UseFirstCovParScalingShortcut(num_comps_total, ipar)) {
			// dSigma^-1 = -Sigma^-1 for variance parameters if there is only one GP, i.e., B_grad = 0 and D_grad = D
			return VecchiaPrecisionDerivative(B_rm_, D_inv_diag, nullptr, D_inv_diag);
		}
		const vec_t D_grad_diag = D_grad[ipar].diagonal();
		return VecchiaPrecisionDerivative(B_rm_, D_inv_diag, &B_grad[ipar], D_inv_diag.cwiseProduct(D_grad_diag).cwiseProduct(D_inv_diag));
	}//end PrecisionDerivativeFSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcPrecisionDerivativeFSVATimes(const VecchiaPrecisionDerivative& SigmaI_deriv,
		const den_mat_t& cross_cov,
		const den_mat_t& cross_cov_grad,
		const den_mat_t& Bt_D_inv_B_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t& sigma_woodbury_grad,
		const Eigen::Ref<const den_mat_t>& X,
		den_mat_t& SigmaI_deriv_X) const {
		// dSigma^-1 X = dP X - P C V - P dC U - dP C U with U = M^-1 C^T P X and V = M^-1 (C^T dP X + dC^T P X - dM U)
		const int num_cols = (int)X.cols();
		den_mat_t dP_X(X.rows(), num_cols);
#pragma omp parallel for schedule(static) if (num_cols > 1)
		for (int i = 0; i < num_cols; ++i) {
			dP_X.col(i) = SigmaI_deriv.Apply(X.col(i));
		}
		const den_mat_t P_X = B_t_D_inv_rm_ * (B_rm_ * X);
		den_mat_t Ct_P_X, Ct_dP_X, dCt_P_X;
		GPBoost::matmul(cross_cov.transpose(), P_X, Ct_P_X, false);
		GPBoost::matmul(cross_cov.transpose(), dP_X, Ct_dP_X, false);
		GPBoost::matmul(cross_cov_grad.transpose(), P_X, dCt_P_X, false);
		const den_mat_t U = chol_fact_sigma_woodbury.solve(Ct_P_X);
		const den_mat_t V = chol_fact_sigma_woodbury.solve(Ct_dP_X + dCt_P_X - sigma_woodbury_grad * U);
		den_mat_t C_U, dC_U, P_C_V;
		GPBoost::matmul(cross_cov, U, C_U, false);
		GPBoost::matmul(cross_cov_grad, U, dC_U, false);
		GPBoost::matmul(Bt_D_inv_B_cross_cov, V, P_C_V, false);
		SigmaI_deriv_X = dP_X - P_C_V - B_t_D_inv_rm_ * (B_rm_ * dC_U);
#pragma omp parallel for schedule(static) if (num_cols > 1)
		for (int i = 0; i < num_cols; ++i) {
			SigmaI_deriv_X.col(i) -= SigmaI_deriv.Apply(C_U.col(i));
		}
	}//end CalcPrecisionDerivativeFSVATimes

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLowRankDerivativeTimes(const den_mat_t& cross_cov_grad,
		const den_mat_t& sigma_ip_inv_cross_cov_T,
		const den_mat_t& sigma_ip_grad,
		const den_mat_t& sigma_ip_inv_cross_cov_T_X,
		const den_mat_t& X,
		den_mat_t& low_rank_deriv_X) const {
		// d(C Sigma_ip^-1 C^T) X = dC Y + (Sigma_ip^-1 C^T)^T (dC^T X - dSigma_ip Y) with Y = Sigma_ip^-1 C^T X
		den_mat_t dCt_X, second_term;
		GPBoost::matmul(cross_cov_grad.transpose(), X, dCt_X, false);
		GPBoost::matmul(cross_cov_grad, sigma_ip_inv_cross_cov_T_X, low_rank_deriv_X, false);
		GPBoost::matmul(sigma_ip_inv_cross_cov_T.transpose(), dCt_X - sigma_ip_grad * sigma_ip_inv_cross_cov_T_X, second_term, false);
		low_rank_deriv_X += second_term;
	}//end CalcLowRankDerivativeTimes

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::AddFITCResidualDiagonal(const RECompGP<den_mat_t>& re_comp_cross_cov,
		const den_mat_t& sigma_ip_stable,
		const den_mat_t& chol_ip_cross_cov,
		vec_t& fitc_diag) const {
		CHECK(re_comp_cross_cov.GetNumUniqueREs() == (data_size_t)fitc_diag.size());
		CHECK(chol_ip_cross_cov.cols() == fitc_diag.size());
		const bool variance_on_diagonal = re_comp_cross_cov.VarianceOnDiagonal();
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)fitc_diag.size(); ++i) {
			if (variance_on_diagonal) {
				fitc_diag[i] += sigma_ip_stable.coeff(0, 0);
			}
			else {
				// Marginal variance at the location of data point i (e.g., for the 'hurst' covariance function)
				fitc_diag[i] += re_comp_cross_cov.GetZSigmaZtij(i, i);
			}
			fitc_diag[i] -= chol_ip_cross_cov.col(i).array().square().sum();
		}
	}//end AddFITCResidualDiagonal

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxFSVA(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t& sigma_woodbury,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const den_mat_t& Bt_D_inv_B_cross_cov,
		const den_mat_t& D_inv_B_cross_cov,
		const den_mat_t& sigma_ip_inv_cross_cov_T_cluster_i,
		const std::vector<sp_mat_t>& B_grad,
		const std::vector<sp_mat_t>& D_grad,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		bool call_for_std_dev_coef,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
		const den_mat_t& chol_ip_cross_cov_preconditioner,
		const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
		const std::vector<int>& estimate_cov_par_index,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_gradient");
		CheckModeJacobianIsImplemented(__func__);
		const den_mat_t* cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
		den_mat_t sigma_ip = *(re_comps_ip_cluster_i[0]->GetZSigmaZt());
		int num_ip = (int)(sigma_ip.rows());
		CHECK((int)((*cross_cov).rows()) == dim_mode_);
		CHECK((int)((*cross_cov).cols()) == num_ip);
		if (calc_mode) {// Calculate mode and Cholesky factor 
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLFSVA(y_data, y_data_int, fixed_effects, sigma_ip, chol_fact_sigma_ip,
				chol_fact_sigma_woodbury, chol_ip_cross_cov, re_comps_cross_cov_cluster_i, sigma_woodbury, B, D_inv, Bt_D_inv_B_cross_cov, D_inv_B_cross_cov, false, true, mll,
				re_comps_ip_preconditioner_cluster_i, re_comps_cross_cov_preconditioner_cluster_i, chol_ip_cross_cov_preconditioner,
				chol_fact_sigma_ip_preconditioner, GPU_use);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		den_mat_t sigma_ip_stable = sigma_ip;
		sigma_ip_stable.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
		CHECK(mode_has_been_calculated_);
		// Initialize variables
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		vec_t deriv_information_diag_loc_par;//first derivative of the diagonal of the Fisher information wrt the location parameter (= usually negative third derivatives of the log-likelihood wrt the locatin parameter)
		vec_t deriv_information_diag_loc_par_data_scale;//first derivative of the diagonal of the Fisher information wrt the location parameter on the data-scale (only used if use_random_effects_indices_of_data_), the vector 'deriv_information_diag_loc_par' actually contains diag_ZtDerivInformationZ if use_random_effects_indices_of_data_
		if (grad_information_wrt_mode_non_zero_) {
			CalcFirstDerivInformationLocPar(y_data, y_data_int, location_par_ptr, deriv_information_diag_loc_par, deriv_information_diag_loc_par_data_scale);
		}
		vec_t W_D_inv = InformationForPreconditioner() + D_inv_rm_.diagonal();// for the 'vifdu' preconditioner
		vec_t W_D_inv_inv = W_D_inv.cwiseInverse();
		vec_t d_mll_d_mode;
		if (matrix_inversion_method_ == "iterative" && PreconditionerRequiresPositiveInformation() && HasZeroValueInformationLogLik()) {
			Log::REFatal("CalcGradNegMargLikelihoodLaplaceApproxFSVA: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
				"This is not permitted when using the VIF approximation and gradient-based optimization with the '%s' preconditioner. Try using the "
				"'vifdu' preconditioner or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
		}
		if (matrix_inversion_method_ == "iterative") {
			if (PreconditionerRequiresPositiveInformation() && HasNegativeValueInformationLogLik()) {
				Log::REFatal("CalcGradNegMargLikelihoodLaplaceApproxFSVA: %s", MessageNegativeInformationPreconditioner().c_str());
			}
			double c_opt;
			vec_t SigmaI_deriv_mode;
			vec_t d_log_det_Sigma_W_plus_I_d_mode, SigmaI_plus_W_inv_d_mll_d_mode(dim_mode_);
			den_mat_t W_deriv_rep;
			vec_t tr_SigmaI_plus_W_inv_W_deriv, tr_PI_P_deriv_vec(dim_mode_), c_opt_vec;
			den_mat_t Z_SigmaI_plus_W_inv_W_deriv_PI_Z, PI_Z(dim_mode_, num_rand_vec_trace_),
				Z_PI_P_deriv_PI_Z;
			vec_t deriv_information_replaced;
			const vec_t& deriv_for_stoch_trace = DerivInformationForStochTrace(deriv_information_diag_loc_par, deriv_information_replaced);
			if (grad_information_wrt_mode_non_zero_) {
				W_deriv_rep = deriv_for_stoch_trace.replicate(1, num_rand_vec_trace_);
			}
			vec_t diag_WI = information_ll_.cwiseInverse();
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			if (cg_preconditioner_type_ == "fitc") {
				const den_mat_t* cross_cov_preconditioner = re_comps_cross_cov_preconditioner_cluster_i[0]->GetSigmaPtr();
				const int64_t cross_cov_preconditioner_version = re_comps_cross_cov_preconditioner_cluster_i[0]->SigmaVersion();
				den_mat_t cross_cov_preconditioner_t;
				CalcTranspose(*cross_cov_preconditioner, cross_cov_preconditioner_t);
				// P^-1 rand_vec
				den_mat_t WI_SigmaI_plus_W_inv_Z = diag_WI.asDiagonal() * SigmaI_plus_W_inv_Z_;
				den_mat_t P_diag_inv_rand_vect = diagonal_approx_inv_preconditioner_.asDiagonal() * rand_vec_trace_I_;
				PI_Z = P_diag_inv_rand_vect - diagonal_approx_inv_preconditioner_.asDiagonal() * (*cross_cov_preconditioner) * chol_fact_woodbury_preconditioner_.solve(cross_cov_preconditioner_t * P_diag_inv_rand_vect);
				den_mat_t WI_PI_Z = diag_WI.asDiagonal() * PI_Z;
				if (grad_information_wrt_mode_non_zero_) {
					Z_SigmaI_plus_W_inv_W_deriv_PI_Z = -1 * (WI_SigmaI_plus_W_inv_Z.array() * W_deriv_rep.array() * WI_PI_Z.array()).matrix();
					tr_SigmaI_plus_W_inv_W_deriv = Z_SigmaI_plus_W_inv_W_deriv_PI_Z.rowwise().mean();

					vec_t tr_WI_W_deriv = diag_WI.cwiseProduct(deriv_for_stoch_trace);
					d_log_det_Sigma_W_plus_I_d_mode = tr_SigmaI_plus_W_inv_W_deriv + tr_WI_W_deriv;
					//variance reduction
					//-tr(W^-1P^-1W^(-1) dW/db_i)
					vec_t tr_WI_DI_WI_W_deriv = diag_WI.cwiseProduct(tr_WI_W_deriv.cwiseProduct(diagonal_approx_inv_preconditioner_));
					vec_t tr_WI_DI_WI_DI_W_deriv = diagonal_approx_inv_preconditioner_.cwiseProduct(tr_WI_DI_WI_W_deriv);
					den_mat_t chol_wood_cross_cov((*cross_cov_preconditioner).cols(), dim_mode_);
					//TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_woodbury_preconditioner_, cross_cov_preconditioner_t, chol_wood_cross_cov, false);
					GPBoost::solve_lower_triangular(chol_fact_woodbury_preconditioner_, cross_cov_preconditioner_t, chol_wood_cross_cov, GPU_use);
#pragma omp parallel for schedule(static)  
					for (int i = 0; i < dim_mode_; ++i) {
						tr_PI_P_deriv_vec[i] = chol_wood_cross_cov.col(i).array().square().sum() * tr_WI_DI_WI_DI_W_deriv[i];
					}
					tr_PI_P_deriv_vec -= tr_WI_DI_WI_W_deriv;
					//stochastic tr(P^(-1) dP/db_i), where dP/db_i = - W^(-1) dW/db_i W^(-1)
					Z_PI_P_deriv_PI_Z = -1 * (WI_PI_Z.array() * W_deriv_rep.array() * WI_PI_Z.array()).matrix();
					vec_t tr_PI_inv_W_deriv = Z_PI_P_deriv_PI_Z.rowwise().mean();
					//optimal c
					CalcOptimalCVectorized(Z_SigmaI_plus_W_inv_W_deriv_PI_Z, Z_PI_P_deriv_PI_Z, c_opt_vec);
					d_log_det_Sigma_W_plus_I_d_mode += c_opt_vec.cwiseProduct(tr_PI_P_deriv_vec - tr_PI_inv_W_deriv);
				}
				//For implicit derivatives: calculate (Sigma^(-1) + W)^(-1) d_mll_d_mode
				bool has_NA_or_Inf = false;
				if (grad_information_wrt_mode_non_zero_) {
					d_mll_d_mode = 0.5 * d_log_det_Sigma_W_plus_I_d_mode;
					RescaleToDerivInformation(deriv_information_diag_loc_par, d_mll_d_mode);
					vec_t Sigma_d_mll_d_mode = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve((B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(d_mll_d_mode)) +
						(*cross_cov) * (chol_fact_sigma_ip.solve((*cross_cov).transpose() * d_mll_d_mode));
					vec_t W_SigmaI_plus_W_inv_d_mll_d_mode(dim_mode_);
					const vec_t information_ll_inv = information_ll_.cwiseInverse();
					if (!TryCGVIFLaplaceSigmaPlusWinvVecGPU(information_ll_inv, chol_ip_cross_cov, cross_cov_preconditioner, cross_cov_preconditioner_version,
						Sigma_d_mll_d_mode, W_SigmaI_plus_W_inv_d_mll_d_mode, has_NA_or_Inf, cg_max_num_it_, true)) {
						CGVIFLaplace_Version_SigmaPlusWinvVec(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
							chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, Sigma_d_mll_d_mode, W_SigmaI_plus_W_inv_d_mll_d_mode, has_NA_or_Inf,
							cg_max_num_it_, true, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
							cg_convergence_params_);
					}
					SigmaI_plus_W_inv_d_mll_d_mode = information_ll_.cwiseInverse().asDiagonal() * W_SigmaI_plus_W_inv_d_mll_d_mode;
					if (has_NA_or_Inf) {
						Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
					}
				}
				// Calculate gradient wrt covariance parameters
				if (calc_cov_grad && some_cov_par_estimated) {
					GPB_PHASE_TIMER("laplace_grad_cov_pars");
					double explicit_derivative, d_log_det_Sigma_W_plus_I_d_cov_pars;
					int num_par = (int)B_grad.size();
					const vec_t D_inv_diag = D_inv_rm_.diagonal();
					//den_mat_t sigma_ip_inv_sigma_cross_cov_preconditioner = chol_fact_sigma_ip_preconditioner.solve((*cross_cov_preconditioner).transpose());
					den_mat_t sigma_ip_inv_sigma_cross_cov_preconditioner;
					GPBoost::solve_linear_sys(chol_fact_sigma_ip_preconditioner, cross_cov_preconditioner_t, sigma_ip_inv_sigma_cross_cov_preconditioner, GPU_use);
					den_mat_t sigma_ip_inv_cross_cov_preconditioner_PI_Z, sigma_ip_inv_cross_cov_PI_Z;
					GPBoost::matmul(sigma_ip_inv_sigma_cross_cov_preconditioner, PI_Z, sigma_ip_inv_cross_cov_preconditioner_PI_Z, false);
					GPBoost::matmul(sigma_ip_inv_cross_cov_T_cluster_i, PI_Z, sigma_ip_inv_cross_cov_PI_Z, false);
					CHECK(re_comps_ip_cluster_i.size() == 1);
					for (int j = 0; j < (int)re_comps_ip_cluster_i.size(); ++j) {
						for (int ipar = 0; ipar < num_par; ++ipar) {
							if (estimate_cov_par_index[ipar] > 0) {
								std::shared_ptr<den_mat_t> cross_cov_grad = re_comps_cross_cov_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.);
								den_mat_t sigma_ip_grad = *(re_comps_ip_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.));
								JitterInducingPointsGrad(*(re_comps_ip_cluster_i[j]->GetZSigmaZt()), false, sigma_ip_grad);// the factorization has the jitter of 'JitterMultInducingPoints()'
								const VecchiaPrecisionDerivative SigmaI_deriv = PrecisionDerivativeFSVA((int)re_comps_ip_cluster_i.size(), ipar, B_grad, D_grad, D_inv_diag);
								// Derivative of Woodbury matrix
								den_mat_t sigma_woodbury_grad = sigma_ip_grad;
								den_mat_t cross_cov_dot;
								SigmaI_deriv.MultiplyFromBothSides(*cross_cov, D_inv_B_cross_cov, GPU_use, cross_cov_dot);
								sigma_woodbury_grad += cross_cov_dot;
								//den_mat_t cross_cov_Bt_D_inv_B_cross_cov_grad = Bt_D_inv_B_cross_cov.transpose() * (*cross_cov_grad);
								den_mat_t cross_cov_Bt_D_inv_B_cross_cov_grad;
								GPBoost::matmul(Bt_D_inv_B_cross_cov.transpose(), (*cross_cov_grad), cross_cov_Bt_D_inv_B_cross_cov_grad, GPU_use);
								sigma_woodbury_grad += cross_cov_Bt_D_inv_B_cross_cov_grad + cross_cov_Bt_D_inv_B_cross_cov_grad.transpose();

								den_mat_t SigmaI_deriv_mode_mat;
								CalcPrecisionDerivativeFSVATimes(SigmaI_deriv, *cross_cov, *cross_cov_grad, Bt_D_inv_B_cross_cov, chol_fact_sigma_woodbury,
									sigma_woodbury_grad, mode_, SigmaI_deriv_mode_mat);
								SigmaI_deriv_mode = SigmaI_deriv_mode_mat.col(0);
								explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode));
								den_mat_t SigmaI_deriv_sample_vec;
								CalcLowRankDerivativeTimes(*cross_cov_grad, sigma_ip_inv_cross_cov_T_cluster_i, sigma_ip_grad, sigma_ip_inv_cross_cov_PI_Z,
									PI_Z, SigmaI_deriv_sample_vec);
#pragma omp parallel for schedule(static)  
								for (int ii = 0; ii < num_rand_vec_trace_; ii++) {
									SigmaI_deriv_sample_vec.col(ii) -= D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve((B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(SigmaI_deriv.Apply(D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve((B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(PI_Z.col(ii))))));
								}
								vec_t sample_Sigma = (SigmaI_plus_W_inv_Z_.cwiseProduct(SigmaI_deriv_sample_vec)).colwise().sum();
								double stoch_tr = sample_Sigma.mean();
								d_log_det_Sigma_W_plus_I_d_cov_pars = stoch_tr;

								// the derivatives of the model are used if the preconditioner has the inducing points of the model
								std::shared_ptr<den_mat_t> cross_cov_preconditioner_grad = cross_cov_grad;
								den_mat_t sigma_ip_preconditioner_grad = sigma_ip_grad;
								if (re_comps_cross_cov_preconditioner_cluster_i[j] != re_comps_cross_cov_cluster_i[j] ||
									re_comps_ip_preconditioner_cluster_i[j] != re_comps_ip_cluster_i[j]) {
									cross_cov_preconditioner_grad = re_comps_cross_cov_preconditioner_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.);
									sigma_ip_preconditioner_grad = *(re_comps_ip_preconditioner_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.));
									JitterInducingPointsGrad(*(re_comps_ip_preconditioner_cluster_i[j]->GetZSigmaZt()), false, sigma_ip_preconditioner_grad);// the factorization has the jitter of 'JitterMultInducingPoints()'
								}
								// Variance reduction
								den_mat_t P_grad_PI_Z;
								CalcLowRankDerivativeTimes(*cross_cov_preconditioner_grad, sigma_ip_inv_sigma_cross_cov_preconditioner, sigma_ip_preconditioner_grad,
									sigma_ip_inv_cross_cov_preconditioner_PI_Z, PI_Z, P_grad_PI_Z);
								vec_t diagonal_approx_preconditioner_grad_ = vec_t::Zero(dim_mode_);
								if (re_comps_cross_cov_preconditioner_cluster_i[j]->VarianceOnDiagonal()) {
									diagonal_approx_preconditioner_grad_.array() += sigma_ip_preconditioner_grad.coeffRef(0, 0);
								}
								else {
									CHECK(dim_mode_ == re_comps_cross_cov_preconditioner_cluster_i[j]->GetNumUniqueREs());
#pragma omp parallel for schedule(static)
									for (int ii = 0; ii < dim_mode_; ++ii) {
										diagonal_approx_preconditioner_grad_[ii] += re_comps_cross_cov_preconditioner_cluster_i[j]->GetZSigmaZtGradDiagonal_ii(ii, ipar, true, 0.);
									}
								}
								//den_mat_t sigma_ip_grad_inv_sigma_cross_cov_preconditioner = sigma_ip_preconditioner_grad * sigma_ip_inv_sigma_cross_cov_preconditioner;
								den_mat_t sigma_ip_grad_inv_sigma_cross_cov_preconditioner;
								GPBoost::matmul(sigma_ip_preconditioner_grad, sigma_ip_inv_sigma_cross_cov_preconditioner, sigma_ip_grad_inv_sigma_cross_cov_preconditioner, GPU_use);
#pragma omp parallel for schedule(static)
								for (int ii = 0; ii < dim_mode_; ++ii) {
									diagonal_approx_preconditioner_grad_[ii] -= 2 * sigma_ip_inv_sigma_cross_cov_preconditioner.col(ii).dot((*cross_cov_preconditioner_grad).row(ii))
										- sigma_ip_inv_sigma_cross_cov_preconditioner.col(ii).dot(sigma_ip_grad_inv_sigma_cross_cov_preconditioner.col(ii));
								}
								P_grad_PI_Z += diagonal_approx_preconditioner_grad_.asDiagonal() * PI_Z;
								double tr_PI_P_grad = (diagonal_approx_preconditioner_grad_.array() * diagonal_approx_inv_preconditioner_.array()).sum();
								tr_PI_P_grad -= (chol_fact_sigma_ip_preconditioner.solve(sigma_ip_preconditioner_grad)).trace();
								// Derivative of Woodbury matrix
								den_mat_t sigma_woodbury_grad_preconditioner = sigma_ip_preconditioner_grad;
								den_mat_t cross_cov_grad_D_inv_cross_cov;
								if (!TryFITCPreconditionerProductGPU(*cross_cov_preconditioner, cross_cov_preconditioner_version,
									diagonal_approx_inv_preconditioner_, cross_cov_preconditioner_grad.get(), cross_cov_grad_D_inv_cross_cov)) {
									GPBoost::matmul_AtDB(*cross_cov_preconditioner_grad, diagonal_approx_inv_preconditioner_, *cross_cov_preconditioner, cross_cov_grad_D_inv_cross_cov, GPU_use);
								}
								sigma_woodbury_grad_preconditioner += cross_cov_grad_D_inv_cross_cov + cross_cov_grad_D_inv_cross_cov.transpose();
								const vec_t D_inv_D_grad_D_inv_preconditioner = diagonal_approx_inv_preconditioner_.cwiseProduct(diagonal_approx_preconditioner_grad_).cwiseProduct(diagonal_approx_inv_preconditioner_);
								den_mat_t cross_cov_D_inv_cross_cov;
								if (!TryFITCPreconditionerProductGPU(*cross_cov_preconditioner, cross_cov_preconditioner_version,
									D_inv_D_grad_D_inv_preconditioner, nullptr, cross_cov_D_inv_cross_cov)) {
									GPBoost::matmul_AtDA(*cross_cov_preconditioner, &D_inv_D_grad_D_inv_preconditioner, cross_cov_D_inv_cross_cov, GPU_use);
								}
								sigma_woodbury_grad_preconditioner -= cross_cov_D_inv_cross_cov;
								tr_PI_P_grad += (chol_fact_woodbury_preconditioner_.solve(sigma_woodbury_grad_preconditioner)).trace();
								vec_t sample_P = (PI_Z.cwiseProduct(P_grad_PI_Z)).colwise().sum();
								CalcOptimalC(sample_Sigma, sample_P, c_opt);
								d_log_det_Sigma_W_plus_I_d_cov_pars -= c_opt * (sample_P.mean() - tr_PI_P_grad);

								//Log::REInfo("tr final %g", d_log_det_Sigma_W_plus_I_d_cov_pars);
								explicit_derivative += 0.5 * d_log_det_Sigma_W_plus_I_d_cov_pars;
								//Log::REInfo("explicit_derivative %g", explicit_derivative);
								cov_grad[ipar] = explicit_derivative;
								if (grad_information_wrt_mode_non_zero_) {
									cov_grad[ipar] -= SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode);
								}
								//Log::REInfo("SigmaI_plus_W_inv_d_mll_d_mode %g", SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode));
							}//end estimate_cov_par_index[ipar] > 0
						}//end loop ipar
					}//end loop j
				}//end calc_cov_grad
				//Calculate gradient wrt fixed effects
				vec_t SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block;
				if (grad_information_wrt_mode_non_zero_ && (((use_random_effects_indices_of_data_ || ExtraFEBlocksNeedEtaBlockDiag(false)) && calc_F_grad) || calc_aux_par_grad)) {
					//Stochastic Trace: Calculate diagonal of SigmaI_plus_W_inv for gradient of approx. marginal likelihood wrt. F
					SigmaI_plus_W_inv_diag = d_log_det_Sigma_W_plus_I_d_mode;
					SigmaI_plus_W_inv_diag.array() /= deriv_for_stoch_trace.array();
				}
				if (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad) {
					// Stochastic (Hutchinson) estimate of diag((Sigma^-1+W)^-1), needed for the second, fixed-effects-only
					// block's gradient below. The ratio used just above is not available for 'gaussian_heteroscedastic', whose
					// information does not depend on the mode (deriv_information_diag_loc_par is identically zero).
					// Note: rand_vec_trace_I_ is Cov = P (the 'fitc' preconditioner) here, not Cov = I (see
					// FindModePostRandEffCalcMLLFSVA); the raw (Cov = I) vectors are rand_vec_trace_I2_. Solve
					// (Sigma^-1+W) x_k = r_k for each column r_k via the push-through identity
					// (Sigma^-1+W)^-1 = W^-1 (Sigma+W^-1)^-1 Sigma (same recipe as the implicit-derivative solve above),
					// then diag ~= mean_k(x_k * r_k)
					CHECK(num_sets_re_ == 1);
					// Sigma R = B^-1 D B^-T R + C Sigma_ip^-1 C^T R for the random vectors R
					den_mat_t Ct_RV, C_Sigma_ip_inv_Ct_RV;
					GPBoost::matmul((*cross_cov).transpose(), rand_vec_trace_I2_, Ct_RV, false);
					GPBoost::matmul(*cross_cov, chol_fact_sigma_ip.solve(Ct_RV), C_Sigma_ip_inv_Ct_RV, false);
					den_mat_t Sigma_RV(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)
					for (int k = 0; k < num_rand_vec_trace_; ++k) {
						Sigma_RV.col(k) = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve((B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rand_vec_trace_I2_.col(k))) +
							C_Sigma_ip_inv_Ct_RV.col(k);
					}
					den_mat_t W_SigmaI_plus_W_inv_RV_I(dim_mode_, num_rand_vec_trace_);
					bool has_NA_or_Inf_stoch_diag = false;
					if (!TryCGVIFLaplaceSigmaPlusWinvVecsGPU(diag_WI, chol_ip_cross_cov, cross_cov_preconditioner, cross_cov_preconditioner_version,
						Sigma_RV, num_rand_vec_trace_, W_SigmaI_plus_W_inv_RV_I, has_NA_or_Inf_stoch_diag, cg_delta_conv_, false, cg_convergence_params_)) {
						for (int k = 0; k < num_rand_vec_trace_; ++k) {
							vec_t W_result(dim_mode_);
							bool has_NA_or_Inf_k = false;
							CGVIFLaplace_Version_SigmaPlusWinvVec(diag_WI, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
								chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, Sigma_RV.col(k), W_result, has_NA_or_Inf_k,
								cg_max_num_it_, true, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
								cg_convergence_params_);
							W_SigmaI_plus_W_inv_RV_I.col(k) = W_result;
							if (has_NA_or_Inf_k) {
								has_NA_or_Inf_stoch_diag = true;
							}
						}
					}
					const den_mat_t SigmaI_plus_W_inv_RV_I = diag_WI.asDiagonal() * W_SigmaI_plus_W_inv_RV_I;
					if (has_NA_or_Inf_stoch_diag) {
						Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
					}
					SigmaI_plus_W_inv_diag_2nd_block = (SigmaI_plus_W_inv_RV_I.cwiseProduct(rand_vec_trace_I2_)).rowwise().mean();
					if (likelihood_type_ == "gaussian_heteroscedastic") {
						SigmaI_plus_W_inv_diag = SigmaI_plus_W_inv_diag_2nd_block;// there is no eta-block version for this likelihood
					}
				}
				if (calc_F_grad) {
					if (use_random_effects_indices_of_data_) {
						fixed_effect_grad = -first_deriv_ll_data_scale_;
						if (grad_information_wrt_mode_non_zero_) {
#pragma omp parallel for schedule(static)
							for (data_size_t i = 0; i < num_data_; ++i) {
								fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
									information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
							}
						}
						if (HasExtraFEBlocks()) {
							// 'include_coupled_zi_terms' is false: for a zero-inflated count regression the coupled log-determinant
							// term would need the data-scale diagonal of (Sigma^-1+W)^-1, which is only a stochastic estimate here,
							// so those terms are omitted -> the alpha gradient is approximate for ZI counts on this approximation.
							// 'ExtraFEBlocksDiag' picks the stochastic diagonal estimated above for the heteroscedastic likelihoods
							// and the eta block's (ratio-trick) diagonal for the varying-shape gamma likelihoods
							CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
								ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block), SigmaI_plus_W_inv_d_mll_d_mode,
									random_effects_indices_of_data_, false, fixed_effect_grad);
						}
					}
					else {
						fixed_effect_grad = -first_deriv_ll_;
						if (grad_information_wrt_mode_non_zero_) {
							vec_t d_mll_d_F_implicit = -(SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix();// implicit derivative
							fixed_effect_grad += d_mll_d_mode + d_mll_d_F_implicit;
						}
						if (HasExtraFEBlocks()) {
							CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
								ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block), SigmaI_plus_W_inv_d_mll_d_mode, nullptr, false, fixed_effect_grad);
						}
					}
				}
				//Calculate gradient wrt additional likelihood parameters
				if (calc_aux_par_grad) {
					vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
					vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
					vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
					vec_t d_mode_d_aux_par;
					CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par_ptr, neg_likelihood_deriv.data());
					den_mat_t Preconditioner_PP_inv;
					//TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_woodbury_preconditioner_,
					//	(diagonal_approx_inv_preconditioner_.asDiagonal() * (*cross_cov_preconditioner)).transpose(), Preconditioner_PP_inv, false);
					GPBoost::solve_lower_triangular(chol_fact_woodbury_preconditioner_,
						(diagonal_approx_inv_preconditioner_.asDiagonal() * (*cross_cov_preconditioner)).transpose(), Preconditioner_PP_inv, GPU_use);
					if (grad_information_wrt_mode_non_zero_) {
						tr_PI_P_deriv_vec = -diagonal_approx_inv_preconditioner_.cwiseProduct(W_deriv_rep.col(0));
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < dim_mode_; ++i) {
							tr_PI_P_deriv_vec[i] += Preconditioner_PP_inv.col(i).array().square().sum() * W_deriv_rep.col(0)[i];
						}
					}
					for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
						CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par_ptr, ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
						double d_detmll_d_aux_par = 0., implicit_derivative = 0.;
						if (grad_information_wrt_mode_non_zero_) {
							bool deriv_information_loc_par_has_zero = false;
							if (grad_information_wrt_mode_can_be_zero_for_some_points_) {
								deriv_information_loc_par_has_zero = GPBoost::HasZero<double>(deriv_information_diag_loc_par.data(), (data_size_t)deriv_information_diag_loc_par.size());
							}
							if (deriv_information_loc_par_has_zero) {//deriv_information_diag_loc_par has some zeros
								if (use_random_effects_indices_of_data_) {
									vec_t Zt_deriv_information_aux_par(dim_mode_);
									CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par.data(), Zt_deriv_information_aux_par.data(), true);
									//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
									vec_t W_inv_d_W_W_inv = -1. * Zt_deriv_information_aux_par.cwiseProduct((information_ll_.cwiseInverse().cwiseProduct(information_ll_.cwiseInverse())));
									vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
									d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
									//variance reduction
									//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
									double tr_D_inv_plus_W_inv_W_deriv = (diagonal_approx_inv_preconditioner_.array() * W_inv_d_W_W_inv.array()).sum();
									for (int ii = 0; ii < dim_mode_; ii++) {
										tr_D_inv_plus_W_inv_W_deriv -= Preconditioner_PP_inv.col(ii).array().square().sum() * W_inv_d_W_W_inv[ii];
									}
									vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
									//optimal 
									CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
									d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
									d_detmll_d_aux_par += (Zt_deriv_information_aux_par.array() * information_ll_.cwiseInverse().array()).sum();
								}
								else {
									//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
									vec_t W_inv_d_W_W_inv = -1. * deriv_information_aux_par.cwiseProduct((information_ll_.cwiseInverse().cwiseProduct(information_ll_.cwiseInverse())));
									vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
									d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
									//variance reduction
									//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
									double tr_D_inv_plus_W_inv_W_deriv = (diagonal_approx_inv_preconditioner_.array() * W_inv_d_W_W_inv.array()).sum();
									for (int ii = 0; ii < dim_mode_; ii++) {
										tr_D_inv_plus_W_inv_W_deriv -= Preconditioner_PP_inv.col(ii).array().square().sum() * W_inv_d_W_W_inv[ii];
									}
									vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
									//optimal 
									CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
									d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
									d_detmll_d_aux_par += (deriv_information_aux_par.array() * information_ll_.cwiseInverse().array()).sum();
								}
								// the log-determinant term is obtained from the stochastic trace estimator above, only the implicit derivative is summed here
								AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
									SigmaI_plus_W_inv_d_mll_d_mode, false, d_detmll_d_aux_par, implicit_derivative);
							}
							else {//deriv_information_diag_loc_par is non-zero everywhere (!deriv_information_loc_par_has_zero )
								AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
									SigmaI_plus_W_inv_d_mll_d_mode, true, d_detmll_d_aux_par, implicit_derivative);
							}
						}//end if grad_information_wrt_mode_non_zero_
						else {// grad_information_wrt_mode is zero
							if (use_random_effects_indices_of_data_) {
								vec_t Zt_deriv_information_aux_par;
								CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par.data(), Zt_deriv_information_aux_par.data(), true);
								vec_t W_inv_d_W_W_inv = -1. * Zt_deriv_information_aux_par.cwiseProduct((information_ll_.cwiseInverse().cwiseProduct(information_ll_.cwiseInverse())));
								//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
								vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
								double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
								d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
								//variance reduction
								//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
								double tr_D_inv_plus_W_inv_W_deriv = (diagonal_approx_inv_preconditioner_.array() * W_inv_d_W_W_inv.array()).sum();
								for (int ii = 0; ii < dim_mode_; ii++) {
									tr_D_inv_plus_W_inv_W_deriv -= Preconditioner_PP_inv.col(ii).array().square().sum() * W_inv_d_W_W_inv[ii];
								}
								vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
								double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
								//optimal 
								CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
								d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
								d_detmll_d_aux_par += (Zt_deriv_information_aux_par.array() * information_ll_.cwiseInverse().array()).sum();
							}
							else {
								//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
								vec_t W_inv_d_W_W_inv = -1. * deriv_information_aux_par.cwiseProduct((information_ll_.cwiseInverse().cwiseProduct(information_ll_.cwiseInverse())));
								vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
								double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
								d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
								//variance reduction
								//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
								double tr_D_inv_plus_W_inv_W_deriv = (diagonal_approx_inv_preconditioner_.array() * W_inv_d_W_W_inv.array()).sum();
								for (int ii = 0; ii < dim_mode_; ii++) {
									tr_D_inv_plus_W_inv_W_deriv -= Preconditioner_PP_inv.col(ii).array().square().sum() * W_inv_d_W_W_inv[ii];
								}
								vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(W_inv_d_W_W_inv.asDiagonal() * PI_Z)).colwise().sum()).transpose();
								double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
								//optimal 
								CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
								d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
								d_detmll_d_aux_par += (deriv_information_aux_par.array() * information_ll_.cwiseInverse().array()).sum();
							}
						}
						aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par + implicit_derivative;
					}
					SetGradAuxParsNotEstimated(aux_par_grad);
				}//end calc_aux_par_grad
			}//end cg_preconditioner_type_ == "fitc"
			else {//cg_preconditioner_type_ != "fitc"
				if (cg_preconditioner_type_ == "vifdu") {
					den_mat_t W_D_inv_inv_B_invt_rand_vec_trace_I(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
					for (int i = 0; i < num_rand_vec_trace_; ++i) {
						W_D_inv_inv_B_invt_rand_vec_trace_I.col(i) = W_D_inv_inv.cwiseProduct((B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rand_vec_trace_I_.col(i)));
					}
					den_mat_t sigma_woodbury_woodbury_cross_cov_B_t_D_inv_W_D_inv_inv_B_invt_rand_vec_trace_I = (chol_fact_sigma_woodbury_woodbury_.solve(D_inv_B_cross_cov.transpose() * W_D_inv_inv_B_invt_rand_vec_trace_I));
					den_mat_t vecchia_cross_cov_sigma_woodbury_woodbury_inv_cross_cov_vecchia(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
					for (int i = 0; i < num_rand_vec_trace_; ++i) {
						vecchia_cross_cov_sigma_woodbury_woodbury_inv_cross_cov_vecchia.col(i) = W_D_inv_inv.cwiseProduct(D_inv_B_cross_cov * sigma_woodbury_woodbury_cross_cov_B_t_D_inv_W_D_inv_inv_B_invt_rand_vec_trace_I.col(i));
					}
					den_mat_t W_D_inv_inv_plus_vecchia_woodbury_woodbury_B_invt_rand_vec_trace_I = W_D_inv_inv_B_invt_rand_vec_trace_I + vecchia_cross_cov_sigma_woodbury_woodbury_inv_cross_cov_vecchia;
#pragma omp parallel for schedule(static)   
					for (int i = 0; i < num_rand_vec_trace_; ++i) {
						PI_Z.col(i) = B_rm_.triangularView<Eigen::UpLoType::UnitLower>().solve(W_D_inv_inv_plus_vecchia_woodbury_woodbury_B_invt_rand_vec_trace_I.col(i));
					}
					if (grad_information_wrt_mode_non_zero_) {
						//Z_SigmaI_plus_W_inv_W_deriv_PI_Z = -1 * (SigmaI_plus_W_inv_Z_.cwiseProduct(PI_Z)).cwiseProduct(W_deriv_rep);
						Z_SigmaI_plus_W_inv_W_deriv_PI_Z = (SigmaI_plus_W_inv_Z_.cwiseProduct(PI_Z)).cwiseProduct(W_deriv_rep);
						tr_SigmaI_plus_W_inv_W_deriv = Z_SigmaI_plus_W_inv_W_deriv_PI_Z.rowwise().mean();

						den_mat_t B_PI_Z(dim_mode_, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < num_rand_vec_trace_; ++i) {
							B_PI_Z.col(i) = B_rm_ * PI_Z.col(i);
						}
						//den_mat_t B_PI_Z = B_rm_ * PI_Z;
						Z_PI_P_deriv_PI_Z = (B_PI_Z.array() * W_deriv_rep.array() * B_PI_Z.array()).matrix();
						//Z_PI_P_deriv_PI_Z = -1 *(B_PI_Z.cwiseProduct(B_PI_Z)).cwiseProduct(W_deriv_rep);
						vec_t tr_PI_inv_W_deriv = Z_PI_P_deriv_PI_Z.rowwise().mean();
						d_log_det_Sigma_W_plus_I_d_mode = tr_SigmaI_plus_W_inv_W_deriv;
						//tr_PI_P_deriv_vec = -1. * W_D_inv_inv.cwiseProduct(deriv_information_diag_loc_par);
						tr_PI_P_deriv_vec = W_D_inv_inv.cwiseProduct(deriv_for_stoch_trace);
						den_mat_t chol_fact_sigma_woodbury_woodbury_D_inv_B_cross_cov;
						//TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_woodbury_,
						//	D_inv_B_cross_cov.transpose() * W_D_inv_inv.asDiagonal(), chol_fact_sigma_woodbury_woodbury_D_inv_B_cross_cov, false);
						GPBoost::solve_lower_triangular(chol_fact_sigma_woodbury_woodbury_,
							D_inv_B_cross_cov.transpose() * W_D_inv_inv.asDiagonal(), chol_fact_sigma_woodbury_woodbury_D_inv_B_cross_cov, GPU_use);
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < dim_mode_; ++i) {
							tr_PI_P_deriv_vec[i] += chol_fact_sigma_woodbury_woodbury_D_inv_B_cross_cov.col(i).array().square().sum() * deriv_for_stoch_trace[i];
						}
						CalcOptimalCVectorized(Z_SigmaI_plus_W_inv_W_deriv_PI_Z, Z_PI_P_deriv_PI_Z, c_opt_vec);
						d_log_det_Sigma_W_plus_I_d_mode += c_opt_vec.cwiseProduct(tr_PI_P_deriv_vec - tr_PI_inv_W_deriv);
					}
				}
				else {
					PI_Z = rand_vec_trace_I_;// no preconditioner, P = I
					if (grad_information_wrt_mode_non_zero_) {
						Z_SigmaI_plus_W_inv_W_deriv_PI_Z = SigmaI_plus_W_inv_Z_.cwiseProduct(rand_vec_trace_I_);
						d_log_det_Sigma_W_plus_I_d_mode = Z_SigmaI_plus_W_inv_W_deriv_PI_Z.rowwise().mean().cwiseProduct(deriv_for_stoch_trace);
					}
				}
				//For implicit derivatives: calculate (Sigma^(-1) + W)^(-1) d_mll_d_mode
				bool has_NA_or_Inf = false;
				if (grad_information_wrt_mode_non_zero_) {
					d_mll_d_mode = 0.5 * d_log_det_Sigma_W_plus_I_d_mode;
					RescaleToDerivInformation(deriv_information_diag_loc_par, d_mll_d_mode);
					//For implicit derivatives: calculate (Sigma^(-1) + W)^(-1) d_mll_d_mode
					if (!TryCGFVIFLaplaceVecGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_, d_mll_d_mode,
						SigmaI_plus_W_inv_d_mll_d_mode, has_NA_or_Inf, cg_max_num_it_, true, cg_delta_conv_, false, cg_convergence_params_)) {
						CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov,
							W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_, d_mll_d_mode, SigmaI_plus_W_inv_d_mll_d_mode, has_NA_or_Inf,
							cg_max_num_it_, true, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
							cg_convergence_params_);
					}
					if (has_NA_or_Inf) {
						Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
					}
				}
				// Calculate gradient wrt covariance parameters
				if (calc_cov_grad && some_cov_par_estimated) {
					GPB_PHASE_TIMER("laplace_grad_cov_pars");
					double explicit_derivative, d_log_det_Sigma_W_plus_I_d_cov_pars;
					int num_par = (int)B_grad.size();
					const vec_t D_inv_diag = D_inv_rm_.diagonal();
					CHECK(re_comps_ip_cluster_i.size() == 1);
					for (int j = 0; j < (int)re_comps_ip_cluster_i.size(); ++j) {
						for (int ipar = 0; ipar < num_par; ++ipar) {
							if (estimate_cov_par_index[ipar] > 0) {
								std::shared_ptr<den_mat_t> cross_cov_grad = re_comps_cross_cov_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.);
								den_mat_t sigma_ip_grad = *(re_comps_ip_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.));
								JitterInducingPointsGrad(*(re_comps_ip_cluster_i[j]->GetZSigmaZt()), false, sigma_ip_grad);// the factorization has the jitter of 'JitterMultInducingPoints()'
								den_mat_t sigma_ip_inv_sigma_ip_grad = chol_fact_sigma_ip.solve(sigma_ip_grad);
								const VecchiaPrecisionDerivative SigmaI_deriv = PrecisionDerivativeFSVA((int)re_comps_ip_cluster_i.size(), ipar, B_grad, D_grad, D_inv_diag);
								// Derivative of Woodbury matrix
								den_mat_t sigma_woodbury_grad = sigma_ip_grad;
								den_mat_t cross_cov_SigmaI_deriv_cross_cov;
								SigmaI_deriv.MultiplyFromBothSides(*cross_cov, D_inv_B_cross_cov, GPU_use, cross_cov_SigmaI_deriv_cross_cov);
								sigma_woodbury_grad += cross_cov_SigmaI_deriv_cross_cov;
								//den_mat_t cross_cov_Bt_D_inv_B_cross_cov_grad = Bt_D_inv_B_cross_cov.transpose() * (*cross_cov_grad);
								den_mat_t cross_cov_Bt_D_inv_B_cross_cov_grad;
								GPBoost::matmul(Bt_D_inv_B_cross_cov.transpose(), (*cross_cov_grad), cross_cov_Bt_D_inv_B_cross_cov_grad, GPU_use);
								sigma_woodbury_grad += cross_cov_Bt_D_inv_B_cross_cov_grad + cross_cov_Bt_D_inv_B_cross_cov_grad.transpose();

								den_mat_t SigmaI_deriv_mode_mat;
								CalcPrecisionDerivativeFSVATimes(SigmaI_deriv, *cross_cov, *cross_cov_grad, Bt_D_inv_B_cross_cov, chol_fact_sigma_woodbury,
									sigma_woodbury_grad, mode_, SigmaI_deriv_mode_mat);
								SigmaI_deriv_mode = SigmaI_deriv_mode_mat.col(0);
								explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode));
								d_log_det_Sigma_W_plus_I_d_cov_pars = 0;
								//if (num_comps_total == 1 && ipar == 0) {
								//	d_log_det_Sigma_W_plus_I_d_cov_pars += dim_mode_;
								//}
								//else {
								d_log_det_Sigma_W_plus_I_d_cov_pars += (D_inv.diagonal().array() * D_grad[ipar].diagonal().array()).sum();
								//}
								d_log_det_Sigma_W_plus_I_d_cov_pars -= sigma_ip_inv_sigma_ip_grad.trace();
								d_log_det_Sigma_W_plus_I_d_cov_pars += (chol_fact_sigma_woodbury.solve(sigma_woodbury_grad)).trace();
								den_mat_t sample_vec_final;
								if (cg_preconditioner_type_ == "vifdu") {
									sample_vec_final = PI_Z;
								}
								else {
									sample_vec_final = rand_vec_trace_I_;
								}
								den_mat_t SigmaI_deriv_sample_vec;
								CalcPrecisionDerivativeFSVATimes(SigmaI_deriv, *cross_cov, *cross_cov_grad, Bt_D_inv_B_cross_cov, chol_fact_sigma_woodbury,
									sigma_woodbury_grad, sample_vec_final, SigmaI_deriv_sample_vec);
								vec_t sample_Sigma = (SigmaI_plus_W_inv_Z_.cwiseProduct(SigmaI_deriv_sample_vec)).colwise().sum();
								double stoch_tr = sample_Sigma.mean();
								d_log_det_Sigma_W_plus_I_d_cov_pars += stoch_tr;
								//Log::REInfo("stoch_tr %g", stoch_tr);
								//Log::REInfo("d_log_det_Sigma_W_plus_I_d_cov_pars %g", d_log_det_Sigma_W_plus_I_d_cov_pars);
								if (cg_preconditioner_type_ == "vifdu") {
									sp_mat_rm_t B_grad_rm = sp_mat_rm_t(B_grad[ipar]);
									den_mat_t P_grad_PI_Z = SigmaI_deriv_sample_vec;
									const vec_t information_preconditioner = InformationForPreconditioner();
									//if (!(num_comps_total == 1 && ipar == 0)) {
#pragma omp parallel for schedule(static)  
									for (int ii = 0; ii < num_rand_vec_trace_; ii++) {
										P_grad_PI_Z.col(ii) += B_grad_rm.transpose() * (information_preconditioner.cwiseProduct(B_rm_ * PI_Z.col(ii))) +
											B_rm_.transpose() * (information_preconditioner.cwiseProduct(B_grad_rm * PI_Z.col(ii)));
									}
									//}
									// derivative of D^-1 B Sigma_nm
									const vec_t D_inv_D_grad_D_inv = (D_inv_rm_.diagonal().array().square() * D_grad[ipar].diagonal().array()).matrix();
									den_mat_t D_inv_B_cross_cov_deriv(dim_mode_, num_ip);
#pragma omp parallel for schedule(static)
									for (int ii = 0; ii < num_ip; ii++) {
										D_inv_B_cross_cov_deriv.col(ii) = D_inv_rm_ * (B_rm_ * (*cross_cov_grad).col(ii)) + D_inv_rm_ * (B_grad_rm * (*cross_cov).col(ii)) -
											D_inv_D_grad_D_inv.cwiseProduct(B_rm_ * (*cross_cov).col(ii));
									}
									// (D^-1 B Sigma_nm)^T (W + D^-1)^-1 (derivative of D^-1 B Sigma_nm)
									den_mat_t D_inv_B_cross_cov_W_D_inv_inv_deriv;
									GPBoost::matmul_AtDB(D_inv_B_cross_cov_, W_D_inv_inv, D_inv_B_cross_cov_deriv, D_inv_B_cross_cov_W_D_inv_inv_deriv, GPU_use);
									const vec_t W_D_inv_inv_squared_D_inv_D_grad_D_inv = (W_D_inv_inv.array().square() * D_inv_D_grad_D_inv.array()).matrix();
									den_mat_t D_inv_B_cross_cov_t_dDiag_D_inv_B_cross_cov;
									GPBoost::matmul_AtDA(D_inv_B_cross_cov_, &W_D_inv_inv_squared_D_inv_D_grad_D_inv, D_inv_B_cross_cov_t_dDiag_D_inv_B_cross_cov, GPU_use);
									den_mat_t sigma_woodbury_woodbury_grad = sigma_woodbury_grad - D_inv_B_cross_cov_W_D_inv_inv_deriv -
										D_inv_B_cross_cov_W_D_inv_inv_deriv.transpose() - D_inv_B_cross_cov_t_dDiag_D_inv_B_cross_cov;
									double tr_PI_P_grad = -(W_D_inv_inv.array() * D_inv_D_grad_D_inv.array()).sum() -
										(chol_fact_sigma_woodbury.solve(sigma_woodbury_grad)).trace() +
										(chol_fact_sigma_woodbury_woodbury_.solve(sigma_woodbury_woodbury_grad)).trace();
									vec_t sample_P = (PI_Z.cwiseProduct(P_grad_PI_Z)).colwise().sum();
									CalcOptimalC(sample_Sigma, sample_P, c_opt);
									d_log_det_Sigma_W_plus_I_d_cov_pars -= c_opt * (sample_P.mean() - tr_PI_P_grad);
								}
								explicit_derivative += 0.5 * d_log_det_Sigma_W_plus_I_d_cov_pars;
								cov_grad[ipar] = explicit_derivative;
								if (grad_information_wrt_mode_non_zero_) {
									cov_grad[ipar] -= SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode); //add implicit derivative
								}
							}//end estimate_cov_par_index[ipar] > 0
						}//end loop ipar
					}//end loop j
				}//end calc_cov_grad
				//Calculate gradient wrt fixed effects
				vec_t SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block;
				if (grad_information_wrt_mode_non_zero_ && (((use_random_effects_indices_of_data_ || ExtraFEBlocksNeedEtaBlockDiag(false)) && calc_F_grad) || calc_aux_par_grad)) {
					//Stochastic Trace: Calculate diagonal of SigmaI_plus_W_inv for gradient of approx. marginal likelihood wrt. F
					SigmaI_plus_W_inv_diag = d_log_det_Sigma_W_plus_I_d_mode;
					SigmaI_plus_W_inv_diag.array() /= deriv_for_stoch_trace.array();
				}
				if (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad) {
					// Stochastic (Hutchinson) estimate of diag((Sigma^-1+W)^-1) for the second, fixed-effects-only block, using the raw (Cov = I) random vectors
					// rand_vec_trace_I2_ (for 'vifdu', rand_vec_trace_I_ is Cov = P, not I; for 'none' the two coincide,
					// see FindModePostRandEffCalcMLLFSVA). CGFVIFLaplaceVec solves (Sigma^-1+W) directly here (no
					// push-through needed, unlike the 'fitc' preconditioner case above)
					CHECK(num_sets_re_ == 1);
					den_mat_t SigmaI_plus_W_inv_RV_I(dim_mode_, num_rand_vec_trace_);
					bool has_NA_or_Inf_stoch_diag = false;
					if (!TryCGFVIFLaplaceVecsGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_,
						rand_vec_trace_I2_, num_rand_vec_trace_, SigmaI_plus_W_inv_RV_I, has_NA_or_Inf_stoch_diag, cg_delta_conv_, false,
						cg_convergence_params_)) {
						for (int k = 0; k < num_rand_vec_trace_; ++k) {
							vec_t SigmaI_plus_W_inv_RV_I_col(dim_mode_);
							bool has_NA_or_Inf_k = false;
							CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov,
								W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_, rand_vec_trace_I2_.col(k), SigmaI_plus_W_inv_RV_I_col, has_NA_or_Inf_k,
								cg_max_num_it_, true, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, false,
								cg_convergence_params_);
							SigmaI_plus_W_inv_RV_I.col(k) = SigmaI_plus_W_inv_RV_I_col;
							if (has_NA_or_Inf_k) {
								has_NA_or_Inf_stoch_diag = true;
							}
						}
					}
					if (has_NA_or_Inf_stoch_diag) {
						Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
					}
					SigmaI_plus_W_inv_diag_2nd_block = (SigmaI_plus_W_inv_RV_I.cwiseProduct(rand_vec_trace_I2_)).rowwise().mean();
					if (likelihood_type_ == "gaussian_heteroscedastic") {
						SigmaI_plus_W_inv_diag = SigmaI_plus_W_inv_diag_2nd_block;// there is no eta-block version for this likelihood
					}
				}
				if (calc_F_grad) {
					if (use_random_effects_indices_of_data_) {
						fixed_effect_grad = -first_deriv_ll_data_scale_;
						if (grad_information_wrt_mode_non_zero_) {
#pragma omp parallel for schedule(static)
							for (data_size_t i = 0; i < num_data_; ++i) {
								fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
									information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
							}
						}
						if (HasExtraFEBlocks()) {
							// 'include_coupled_zi_terms' is false: for a zero-inflated count regression the coupled log-determinant
							// term would need the data-scale diagonal of (Sigma^-1+W)^-1, which is only a stochastic estimate here,
							// so those terms are omitted -> the alpha gradient is approximate for ZI counts on this approximation.
							// 'ExtraFEBlocksDiag' picks the stochastic diagonal estimated above for the heteroscedastic likelihoods
							// and the eta block's (ratio-trick) diagonal for the varying-shape gamma likelihoods
							CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
								ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block), SigmaI_plus_W_inv_d_mll_d_mode,
									random_effects_indices_of_data_, false, fixed_effect_grad);
						}
					}
					else {
						fixed_effect_grad = -first_deriv_ll_;
						if (grad_information_wrt_mode_non_zero_) {
							vec_t d_mll_d_F_implicit = -(SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix();// implicit derivative
							fixed_effect_grad += d_mll_d_mode + d_mll_d_F_implicit;
						}
						if (HasExtraFEBlocks()) {
							CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
								ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block), SigmaI_plus_W_inv_d_mll_d_mode, nullptr, false, fixed_effect_grad);
						}
					}
				}
				//Calculate gradient wrt additional likelihood parameters
				if (calc_aux_par_grad) {
					vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
					vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
					vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
					vec_t d_mode_d_aux_par;
					CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par_ptr, neg_likelihood_deriv.data());
					for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
						CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par_ptr, ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
						double d_detmll_d_aux_par = 0., implicit_derivative = 0.;
						if (grad_information_wrt_mode_non_zero_) {
							bool deriv_information_loc_par_has_zero = false;
							if (grad_information_wrt_mode_can_be_zero_for_some_points_) {
								deriv_information_loc_par_has_zero = GPBoost::HasZero<double>(deriv_information_diag_loc_par.data(), (data_size_t)deriv_information_diag_loc_par.size());
							}
							if (deriv_information_loc_par_has_zero) {//deriv_information_diag_loc_par has some zeros
								if (use_random_effects_indices_of_data_) {
									vec_t Zt_deriv_information_aux_par(dim_mode_);
									CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par.data(), Zt_deriv_information_aux_par.data(), true);
									if (cg_preconditioner_type_ == "vifdu") {
										//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
										vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(Zt_deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum()).transpose();
										double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
										d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
										//variance reduction
										//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
										sp_mat_rm_t P_deriv_rm = B_rm_.transpose() * Zt_deriv_information_aux_par.asDiagonal() * B_rm_;
										vec_t W_D_inv_inv_neg_third_deriv_W_D_inv_inv = (W_D_inv_inv.array().square() * Zt_deriv_information_aux_par.array()).matrix();
										double tr_D_inv_plus_W_inv_W_deriv = (W_D_inv_inv.cwiseProduct(Zt_deriv_information_aux_par)).sum() +
											(chol_fact_sigma_woodbury_woodbury_.solve(D_inv_B_cross_cov_.transpose() * (W_D_inv_inv_neg_third_deriv_W_D_inv_inv.asDiagonal() * D_inv_B_cross_cov_))).trace();
										vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(P_deriv_rm * PI_Z)).colwise().sum()).transpose();
										double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
										//optimal 
										CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
										d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
									}
									else {
										d_detmll_d_aux_par = (SigmaI_plus_W_inv_Z_.cwiseProduct(Zt_deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum().mean();
									}
								}
								else {
									if (cg_preconditioner_type_ == "vifdu") {
										//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
										vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum()).transpose();
										double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
										d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
										//variance reduction
										//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
										sp_mat_rm_t P_deriv_rm = B_rm_.transpose() * deriv_information_aux_par.asDiagonal() * B_rm_;
										vec_t W_D_inv_inv_neg_third_deriv_W_D_inv_inv = (W_D_inv_inv.array().square() * deriv_information_aux_par.array()).matrix();
										double tr_D_inv_plus_W_inv_W_deriv = (W_D_inv_inv.cwiseProduct(deriv_information_aux_par)).sum() +
											(chol_fact_sigma_woodbury_woodbury_.solve(D_inv_B_cross_cov_.transpose() * (W_D_inv_inv_neg_third_deriv_W_D_inv_inv.asDiagonal() * D_inv_B_cross_cov_))).trace();
										vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(P_deriv_rm * PI_Z)).colwise().sum()).transpose();
										double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
										//optimal 
										CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
										d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
									}
									else {
										d_detmll_d_aux_par = (SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum().mean();
									}
								}
								// the log-determinant term is obtained from the stochastic trace estimator above, only the implicit derivative is summed here
								AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
									SigmaI_plus_W_inv_d_mll_d_mode, false, d_detmll_d_aux_par, implicit_derivative);
							}
							else {//deriv_information_diag_loc_par is non-zero everywhere (!deriv_information_loc_par_has_zero )
								AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
									SigmaI_plus_W_inv_d_mll_d_mode, true, d_detmll_d_aux_par, implicit_derivative);
							}
						}//end if grad_information_wrt_mode_non_zero_
						else {// grad_information_wrt_mode is zero
							if (use_random_effects_indices_of_data_) {
								if (cg_preconditioner_type_ == "vifdu") {
									//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
									vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
									d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
									//variance reduction
									//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
									sp_mat_rm_t P_deriv_rm = B_rm_.transpose() * deriv_information_aux_par.asDiagonal() * B_rm_;
									vec_t W_D_inv_inv_neg_third_deriv_W_D_inv_inv = (W_D_inv_inv.array().square() * deriv_information_aux_par.array()).matrix();
									double tr_D_inv_plus_W_inv_W_deriv = (W_D_inv_inv.cwiseProduct(deriv_information_aux_par)).sum() +
										(chol_fact_sigma_woodbury_woodbury_.solve(D_inv_B_cross_cov_.transpose() * (W_D_inv_inv_neg_third_deriv_W_D_inv_inv.asDiagonal() * D_inv_B_cross_cov_))).trace();
									vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(P_deriv_rm * PI_Z)).colwise().sum()).transpose();
									double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
									//optimal 
									CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
									d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
								}
								else {
									d_detmll_d_aux_par = (SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum().mean();
								}
							}
							else {
								if (cg_preconditioner_type_ == "vifdu") {
									//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
									vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum()).transpose();
									double tr_SigmaI_plus_W_inv_W_deriv_d = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
									d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv_d;
									//variance reduction
									//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
									sp_mat_rm_t P_deriv_rm = B_rm_.transpose() * deriv_information_aux_par.asDiagonal() * B_rm_;
									vec_t W_D_inv_inv_neg_third_deriv_W_D_inv_inv = (W_D_inv_inv.array().square() * deriv_information_aux_par.array()).matrix();
									double tr_D_inv_plus_W_inv_W_deriv = (W_D_inv_inv.cwiseProduct(deriv_information_aux_par)).sum() +
										(chol_fact_sigma_woodbury_woodbury_.solve(D_inv_B_cross_cov_.transpose() * (W_D_inv_inv_neg_third_deriv_W_D_inv_inv.asDiagonal() * D_inv_B_cross_cov_))).trace();
									vec_t zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(P_deriv_rm * PI_Z)).colwise().sum()).transpose();
									double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
									//optimal 
									CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
									d_detmll_d_aux_par -= c_opt * (tr_PI_P_deriv - tr_D_inv_plus_W_inv_W_deriv);
								}
								else {
									d_detmll_d_aux_par = (SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum().mean();
								}
							}
						}
						aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par + implicit_derivative;
					}
					SetGradAuxParsNotEstimated(aux_par_grad);
				}//end calc_aux_par_grad
			}//end cg_preconditioner_type_ != "fitc"
		}//end matrix_inversion_method_ == "iterative"
		else {// matrix_inversion_method_ == "cholesky"
			// Entries of (Sigma^-1 + W)^-1 on the sparsity pattern of its Cholesky factor (selected inversion)
			const SparseInverseEntries SigmaI_plus_W_inv_entries(chol_fact_SigmaI_plus_ZtWZ_vecchia_.CholFactMatrix(),
				chol_fact_SigmaI_plus_ZtWZ_vecchia_.permutationP().indices());
			vec_t SigmaI_plus_W_inv_d_mll_d_mode, SigmaI_plus_W_inv_diag;
			sp_mat_t SigmaI_plus_W_inv, SigmaI;
			// Calculate gradient wrt covariance parameters
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			bool calc_cov_grad_internal = calc_cov_grad && some_cov_par_estimated;
			if (calc_cov_grad_internal) {
				double explicit_derivative;
				sp_mat_t SigmaI_deriv, BgradT_Dinv_B, Bt_Dinv_Bgrad;
				sp_mat_t D_inv_B;
				D_inv_B = D_inv * B;
				SigmaI = B.transpose() * D_inv * B;
				// (Sigma^-1 + W)^-1 Sigma^-1 cross_cov, calculated for the first parameter: since (Sigma^-1 + W)^-1 is symmetric,
				//	all products of the form (Sigma^-1 cross_cov)^T (Sigma^-1 + W)^-1 M below are products with it and need no solves
				den_mat_t SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov;
				int par_count = 0;
				int num_par = (int)B_grad.size();
				CHECK(re_comps_ip_cluster_i.size() == 1);
				for (int j = 0; j < (int)re_comps_ip_cluster_i.size(); ++j) {
					for (int ipar = 0; ipar < num_par; ++ipar) {
						std::shared_ptr<den_mat_t> cross_cov_grad;
						den_mat_t sigma_woodbury_grad, sigma_ip_grad, sigma_ip_inv_sigma_ip_grad, SigmaI_deriv_rm_cross_cov, cross_cov_Bt_D_inv_B_cross_cov_grad;
						sp_mat_rm_t SigmaI_deriv_rm;
						if (estimate_cov_par_index[par_count] > 0 || ipar == 0) {
							cross_cov_grad = re_comps_cross_cov_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.);
							sigma_ip_grad = *(re_comps_ip_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.));
							JitterInducingPointsGrad(*(re_comps_ip_cluster_i[j]->GetZSigmaZt()), false, sigma_ip_grad);// the factorization has the jitter of 'JitterMultInducingPoints()'
							sigma_ip_inv_sigma_ip_grad = chol_fact_sigma_ip.solve(sigma_ip_grad);
							// Calculate SigmaI_deriv
							if (UseFirstCovParScalingShortcut((int)re_comps_ip_cluster_i.size(), ipar)) {
								SigmaI_deriv = -B.transpose() * D_inv_B;//SigmaI_deriv = -SigmaI for variance parameters if there is only one GP
							}
							else if (estimate_cov_par_index[par_count] == 0) {
								SigmaI_deriv = -B.transpose() * D_inv_B;//this is not a derivative, only the sparsity pattern of Sigma^-1 is used for 'SigmaI_plus_W_inv' below
							}
							else {
								SigmaI_deriv = B_grad[ipar].transpose() * D_inv_B;
								Bt_Dinv_Bgrad = SigmaI_deriv.transpose();
								SigmaI_deriv += Bt_Dinv_Bgrad - D_inv_B.transpose() * D_grad[ipar] * D_inv_B;
								Bt_Dinv_Bgrad.resize(0, 0);
							}
							// Derivative of Woodbury matrix
							sigma_woodbury_grad = sigma_ip_grad;
							SigmaI_deriv_rm = sp_mat_rm_t(SigmaI_deriv);
							SigmaI_deriv_rm_cross_cov = den_mat_t(dim_mode_, num_ip);
#pragma omp parallel for schedule(static)  
							for (int ii = 0; ii < num_ip; ii++) {
								SigmaI_deriv_rm_cross_cov.col(ii) = SigmaI_deriv_rm * (*cross_cov).col(ii);
							}
							den_mat_t cross_cov_SigmaI_deriv_cross_cov;
							CalcAtDB(*cross_cov, nullptr, SigmaI_deriv_rm_cross_cov, cross_cov_SigmaI_deriv_cross_cov);
							sigma_woodbury_grad += cross_cov_SigmaI_deriv_cross_cov;
							CalcAtDB(Bt_D_inv_B_cross_cov, nullptr, *cross_cov_grad, cross_cov_Bt_D_inv_B_cross_cov_grad);
							sigma_woodbury_grad += cross_cov_Bt_D_inv_B_cross_cov_grad + cross_cov_Bt_D_inv_B_cross_cov_grad.transpose();
						}
						if (ipar == 0) {
							// Calculate SigmaI_plus_W_inv = (Sigma^-1 + W)^-1 at non-zero entries of SigmaI_deriv
							SigmaI_plus_W_inv = SigmaI_deriv;
							SigmaI_plus_W_inv_entries.OnSparsityPattern(SigmaI_plus_W_inv);
							SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(Bt_D_inv_B_cross_cov);
							den_mat_t woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t;
							TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_woodbury_,
								SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov.transpose(), woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t, false);
							vec_t SigmaI_plus_W_inv_diag_part = (woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t.cwiseProduct(woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t)).colwise().sum();
							SigmaI_plus_W_inv_diag = (SigmaI_plus_W_inv.diagonal().array() + SigmaI_plus_W_inv_diag_part.array()).matrix();
							if (grad_information_wrt_mode_non_zero_) {
								d_mll_d_mode = 0.5 * (SigmaI_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array()).matrix();
								SigmaI_plus_W_inv_d_mll_d_mode = SigmaIPlusWInvVecFSVACholesky(SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov, d_mll_d_mode);
							}
						}//end if ipar == 0
						if (estimate_cov_par_index[par_count] > 0) {
							vec_t SigmaI_deriv_mode_part = SigmaI_deriv * mode_;
							vec_t SigmaI_mode = SigmaI * mode_;
							vec_t SigmaI_deriv_mode = SigmaI_deriv_mode_part - SigmaI * ((*cross_cov) * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * SigmaI_deriv_mode_part)) -
								SigmaI_deriv * ((*cross_cov) * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * SigmaI_mode)) -
								SigmaI * ((*cross_cov_grad) * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * SigmaI_mode)) -
								SigmaI * ((*cross_cov) * chol_fact_sigma_woodbury.solve((*cross_cov_grad).transpose() * SigmaI_mode)) +
								SigmaI * ((*cross_cov) * chol_fact_sigma_woodbury.solve(sigma_woodbury_grad * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * SigmaI_mode)));
							explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode) +
								(SigmaI_deriv.cwiseProduct(SigmaI_plus_W_inv)).sum());
							explicit_derivative += 0.5 * (D_inv.diagonal().array() * D_grad[ipar].diagonal().array()).sum();
							explicit_derivative -= 0.5 * sigma_ip_inv_sigma_ip_grad.trace();
							den_mat_t sigma_woodbury_woodbury_grad = sigma_woodbury_grad;
							// derivative of Sigma^-1 Sigma_nm
							den_mat_t SigmaI_cross_cov_deriv(dim_mode_, num_ip);
#pragma omp parallel for schedule(static)
							for (int ii = 0; ii < num_ip; ii++) {
								SigmaI_cross_cov_deriv.col(ii) = B_t_D_inv_rm_ * (B_rm_ * (*cross_cov_grad).col(ii)) + SigmaI_deriv_rm_cross_cov.col(ii);
							}
							den_mat_t Sigma_I_cross_cov_SigmaI_plus_W_inv_SigmaI_cross_cov_deriv;
							CalcAtDB(SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov, nullptr, SigmaI_cross_cov_deriv, Sigma_I_cross_cov_SigmaI_plus_W_inv_SigmaI_cross_cov_deriv);
							sigma_woodbury_woodbury_grad -= Sigma_I_cross_cov_SigmaI_plus_W_inv_SigmaI_cross_cov_deriv + Sigma_I_cross_cov_SigmaI_plus_W_inv_SigmaI_cross_cov_deriv.transpose();
							den_mat_t SigmaI_deriv_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov(dim_mode_, num_ip);
#pragma omp parallel for schedule(static)
							for (int ii = 0; ii < num_ip; ii++) {
								SigmaI_deriv_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov.col(ii) = SigmaI_deriv_rm * SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov.col(ii);
							}
							den_mat_t cross_cov_SigmaI_SigmaI_plus_W_inv_SigmaI_deriv_SigmaI_plus_W_inv_SigmaI_cross_cov;
							CalcAtDB(SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov, nullptr, SigmaI_deriv_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov, cross_cov_SigmaI_SigmaI_plus_W_inv_SigmaI_deriv_SigmaI_plus_W_inv_SigmaI_cross_cov);
							sigma_woodbury_woodbury_grad += cross_cov_SigmaI_SigmaI_plus_W_inv_SigmaI_deriv_SigmaI_plus_W_inv_SigmaI_cross_cov;
							explicit_derivative += 0.5 * (chol_fact_sigma_woodbury_woodbury_.solve(sigma_woodbury_woodbury_grad)).trace();
							cov_grad[par_count] = explicit_derivative;
							if (grad_information_wrt_mode_non_zero_) {
								cov_grad[par_count] -= SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode);//add implicit derivative
							}
						}//end estimate_cov_par_index[ipar]
						par_count++;
					}//end loop ipar
				}//end loop j
			}//end calc_cov_grad_internal
			// Calcul
			if (calc_F_grad || calc_aux_par_grad) {
				if (!calc_cov_grad_internal) {
					den_mat_t SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov;
					if (calc_aux_par_grad || grad_information_wrt_mode_non_zero_ || (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad)) {
						SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(Bt_D_inv_B_cross_cov);
						den_mat_t woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t;
						TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_woodbury_,
							SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov.transpose(), woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t, false);
						SigmaI_plus_W_inv_diag = (woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t.cwiseProduct(woodbury_SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov_t)).colwise().sum();
						SigmaI_plus_W_inv_diag += SigmaI_plus_W_inv_entries.Diagonal();
					}
					if (grad_information_wrt_mode_non_zero_) {
						d_mll_d_mode = 0.5 * (SigmaI_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array()).matrix();
						SigmaI_plus_W_inv_d_mll_d_mode = SigmaIPlusWInvVecFSVACholesky(SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov, d_mll_d_mode);
					}
				}
				// Otherwise, the complete diagonal of (Sigma^-1 + W)^-1 has been calculated together with the gradient wrt the covariance parameters
			}
			// Calculate gradient wrt fixed effects
			if (calc_F_grad) {
				if (use_random_effects_indices_of_data_) {
					fixed_effect_grad = -first_deriv_ll_data_scale_;
					if (grad_information_wrt_mode_non_zero_) {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
								information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
						}
					}
					if (HasExtraFEBlocks()) {
						// 'include_coupled_zi_terms' is false: for a zero-inflated count regression the coupled log-determinant
						// term would need the FSVA data-scale diagonal of (Sigma^-1+W)^-1, which is only a stochastic estimate
						// here, so those terms are omitted -> the alpha gradient is approximate for ZI counts on FSVA
						CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
							SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode,
									random_effects_indices_of_data_, false, fixed_effect_grad);
					}
				}
				else {
					fixed_effect_grad = -first_deriv_ll_;
					if (grad_information_wrt_mode_non_zero_) {
						vec_t d_mll_d_F_implicit = -(SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix();// implicit derivative
						fixed_effect_grad += d_mll_d_mode + d_mll_d_F_implicit;
					}
					if (HasExtraFEBlocks()) {
						CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
							SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode, nullptr, false, fixed_effect_grad);
					}
				}
			}//end calc_F_grad
			// calculate gradient wrt additional likelihood parameters
			if (calc_aux_par_grad) {
				CalcAuxParGradLaplaceExactDiag(y_data, y_data_int, location_par_ptr, SigmaI_plus_W_inv_diag,
					SigmaI_plus_W_inv_d_mll_d_mode, aux_par_grad);
			}//end calc_aux_par_grad
		}
	}//end CalcGradNegMargLikelihoodLaplaceApproxFSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxVecchia(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		std::map<int, sp_mat_t>& B,
		std::map<int, sp_mat_t>& D_inv,
		std::map<int, std::vector<sp_mat_t>>& B_grad,
		std::map<int, std::vector<sp_mat_t>>& D_grad,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		int num_comps_total,
		bool call_for_std_dev_coef,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const den_mat_t& chol_ip_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_ip,
		data_size_t cluster_i,
		REModelTemplate<T_mat, T_chol>* re_model,
		const std::vector<int>& estimate_cov_par_index,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_gradient");
		if (calc_mode) {// Calculate mode and Cholesky factor of Sigma^-1 + W at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLVecchia(y_data, y_data_int, fixed_effects, B, D_inv, false, Sigma_L_k_, true, mll,
				re_comps_ip_cluster_i, re_comps_cross_cov_cluster_i, chol_ip_cross_cov, chol_fact_sigma_ip, cluster_i, re_model);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		CHECK(mode_has_been_calculated_);
		CholFactSigmaIPlusWVecchiaOnCPU();
		// Initialize variables
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		vec_t deriv_information_diag_loc_par;//first derivative of the diagonal of the Fisher information wrt the location parameter (= usually negative third derivatives of the log-likelihood wrt the locatin parameter)
		vec_t deriv_information_diag_loc_par_data_scale;//first derivative of the diagonal of the Fisher information wrt the location parameter on the data-scale (only used if use_random_effects_indices_of_data_), the vector 'deriv_information_diag_loc_par' actually contains diag_ZtDerivInformationZ if use_random_effects_indices_of_data_
		if (grad_information_wrt_mode_non_zero_) {
			CalcFirstDerivInformationLocPar(y_data, y_data_int, location_par_ptr, deriv_information_diag_loc_par, deriv_information_diag_loc_par_data_scale);
		}
		vec_t d_mll_d_mode, SigmaI_plus_W_inv_d_mll_d_mode, SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block, SigmaI_plus_W_inv_off_diag;
		// The derivatives through the mode are governed by the Jacobian of the score whose root is the mode, which
		//	contains the observed Hessian of the negative log-likelihood and not the matrix "W" of the approximation,
		//	see 'ModeJacobianDiffersFromInformation'. If they differ, Sigma^-1 + observed Hessian is assembled here and
		//	used for all derivatives through the mode below. It is not guaranteed to be positive definite, the branches
		//	below therefore verify their solve and fall back to "W" if it fails
		bool use_observed_hessian_for_mode_jacobian = false;
		sp_mat_t mode_jacobian;
		if (ModeJacobianDiffersFromInformation() && grad_information_wrt_mode_non_zero_ &&
			(calc_cov_grad || calc_F_grad || calc_aux_par_grad)) {
			CalcObservedHessianLogLik(y_data, location_par_ptr);
			mode_jacobian = sp_mat_t(dim_mode_, dim_mode_);
			std::vector<Triplet_t> triplets_SigmaI;
			for (int igp = 0; igp < num_sets_re_; ++igp) {
				sp_mat_t SigmaI_igp = B[igp].transpose() * (D_inv[igp] * B[igp]);
				const int offset = igp * (int)dim_mode_per_set_re_;
				triplets_SigmaI.reserve(triplets_SigmaI.size() + (size_t)SigmaI_igp.nonZeros());
				for (int k = 0; k < SigmaI_igp.outerSize(); ++k) {
					for (sp_mat_t::InnerIterator it(SigmaI_igp, k); it; ++it) {
						triplets_SigmaI.emplace_back((int)it.row() + offset, (int)it.col() + offset, it.value());
					}
				}
			}
			mode_jacobian.setFromTriplets(triplets_SigmaI.begin(), triplets_SigmaI.end());
			mode_jacobian += observed_hessian_ll_mat_;
			mode_jacobian.makeCompressed();
			use_observed_hessian_for_mode_jacobian = true;
		}
		if (matrix_inversion_method_ == "iterative") {
			if (cg_preconditioner_type_ == "vecchia_response") {
				Log::REFatal("Calculation of gradients is currently not correctly implemented for the '%s' preconditioner ", cg_preconditioner_type_.c_str());
			}
			if ((cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc") && HasNegativeValueInformationLogLik()) {
				Log::REFatal("CalcGradNegMargLikelihoodLaplaceApproxVecchia: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"The stochastic gradient calculation with the '%s' preconditioner requires W to be nonnegative ", cg_preconditioner_type_.c_str());
			}
			vec_t d_log_det_Sigma_W_plus_I_d_mode;
			vec_t deriv_information_replaced;
			const vec_t& deriv_for_stoch_trace = DerivInformationForStochTrace(deriv_information_diag_loc_par, deriv_information_replaced);
			//Declarations for preconditioner "piv_chol_on_Sigma"
			vec_t diag_WI;
			den_mat_t WI_PI_Z, WI_WI_plus_Sigma_inv_Z;
			//Declarations for preconditioner "Sigma_inv_plus_BtWB"
			vec_t D_inv_plus_W_inv_diag;
			den_mat_t PI_Z; //also used for preconditioner "zero_infill_incomplete_cholesky"
			//Stochastic Trace: Calculate gradient of approx. marginal likelihood wrt. the mode (and thus also F here if !use_random_effects_indices_of_data_)
			if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
				vec_t deriv_information_diag_loc_par_all = vec_t::Zero(dim_mode_);
				deriv_information_diag_loc_par_all.segment(0, dim_mode_per_set_re_) = deriv_information_diag_loc_par;
				vec_t d_log_det_Sigma_W_plus_I_d_mode_temp;
				CalcLogDetStochDerivModeVecchia(deriv_information_diag_loc_par_all, dim_mode_, d_log_det_Sigma_W_plus_I_d_mode_temp, D_inv_plus_W_inv_diag, diag_WI,
					PI_Z, WI_PI_Z, WI_WI_plus_Sigma_inv_Z, re_comps_cross_cov_cluster_i, GPU_use);
				d_log_det_Sigma_W_plus_I_d_mode = vec_t::Zero(dim_mode_);
				d_log_det_Sigma_W_plus_I_d_mode.segment(dim_mode_per_set_re_, dim_mode_per_set_re_) =
					d_log_det_Sigma_W_plus_I_d_mode_temp.segment(0, dim_mode_per_set_re_);
			}
			else {
				CalcLogDetStochDerivModeVecchia(deriv_for_stoch_trace, dim_mode_, d_log_det_Sigma_W_plus_I_d_mode, D_inv_plus_W_inv_diag, diag_WI, PI_Z, WI_PI_Z,
					WI_WI_plus_Sigma_inv_Z, re_comps_cross_cov_cluster_i, GPU_use);
			}
			//For implicit derivatives: calculate (Sigma^(-1) + W)^(-1) d_mll_d_mode
			if (grad_information_wrt_mode_non_zero_) {
				d_mll_d_mode = 0.5 * d_log_det_Sigma_W_plus_I_d_mode;
				if (likelihood_type_ != "gaussian_heteroscedastic_fixed_and_random") {
					RescaleToDerivInformation(deriv_information_diag_loc_par, d_mll_d_mode);
				}
				SigmaI_plus_W_inv_d_mll_d_mode = vec_t(dim_mode_);
				if (use_observed_hessian_for_mode_jacobian) {
					// Solve with the Jacobian of the score whose root is the mode, see above. The conjugate gradient
					//	algorithm requires a positive definite matrix, which Sigma^-1 + observed Hessian is only at a
					//	local maximum of the approximated posterior -> the solution is verified through its residual
					//	and "W" is used instead if the solve did not succeed. The preconditioner is the "vadu"
					//	preconditioner B^T (D^-1 + diag(observed Hessian)) B, a diagonal preconditioner does not
					//	cope with the conditioning of Sigma^-1 for smooth covariance functions
					sp_mat_rm_t mode_jacobian_rm = sp_mat_rm_t(mode_jacobian);
					vec_t observed_hessian_diag = observed_hessian_ll_mat_.diagonal();
					sp_mat_rm_t observed_hessian_off_diag_rm = sp_mat_rm_t(observed_hessian_ll_mat_);
					observed_hessian_off_diag_rm.prune([](const Eigen::Index& row, const Eigen::Index& col, const double&) { return row != col; });
					vec_t D_inv_plus_observed_hessian_diag = D_inv_rm_.diagonal() + observed_hessian_diag.cwiseMax(0.);
					vec_t mode_jacobian_inv_d_mll_d_mode(dim_mode_);
					bool has_NA_or_Inf_mode_jacobian = false;
					if ((D_inv_plus_observed_hessian_diag.array() <= 0.).any() || !D_inv_plus_observed_hessian_diag.allFinite()) {
						has_NA_or_Inf_mode_jacobian = true;
					}
					else {
						sp_mat_rm_t D_inv_plus_observed_hessian_diag_B_rm;
						ScaleRows(D_inv_plus_observed_hessian_diag, B_rm_, D_inv_plus_observed_hessian_diag_B_rm);
						sp_mat_rm_t not_used_rm;
						int num_cg_steps_mode_jacobian = 0;
						bool cg_converged_mode_jacobian = true;
						CGVecchiaLaplaceVec(observed_hessian_diag, B_rm_, B_t_D_inv_rm_, d_mll_d_mode, mode_jacobian_inv_d_mll_d_mode,
							has_NA_or_Inf_mode_jacobian, cg_max_num_it_, true, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, "vadu",
							D_inv_plus_observed_hessian_diag_B_rm, not_used_rm, true, cg_convergence_params_, &observed_hessian_off_diag_rm, &num_cg_steps_mode_jacobian, &cg_converged_mode_jacobian);
						RecordCGRun(num_cg_steps_mode_jacobian, cg_converged_mode_jacobian, has_NA_or_Inf_mode_jacobian, false);
					}
					const double rhs_norm = d_mll_d_mode.norm();
					const double residual_norm = has_NA_or_Inf_mode_jacobian ? std::numeric_limits<double>::infinity() :
						(mode_jacobian_rm * mode_jacobian_inv_d_mll_d_mode - d_mll_d_mode).norm();
					if (!has_NA_or_Inf_mode_jacobian && mode_jacobian_inv_d_mll_d_mode.allFinite() &&
						residual_norm <= MODE_JACOBIAN_CG_RESIDUAL_TOL_ * rhs_norm) {
						SigmaI_plus_W_inv_d_mll_d_mode = mode_jacobian_inv_d_mll_d_mode;
					}
					else {
						use_observed_hessian_for_mode_jacobian = false;
						Log::REDebug("CalcGradNegMargLikelihoodLaplaceApproxVecchia: the conjugate gradient algorithm did not solve with "
							"Sigma^-1 + observed Hessian, i.e. the mode is likely not a local maximum of the approximated posterior. The "
							"derivatives through the mode are calculated with the matrix 'W' of the approximation instead, which makes "
							"them approximate ");
					}
				}
				if (!use_observed_hessian_for_mode_jacobian) {
					bool has_NA_or_Inf = false;
					Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, d_mll_d_mode, SigmaI_plus_W_inv_d_mll_d_mode, true, has_NA_or_Inf);
					if (has_NA_or_Inf) {
						Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
					}
				}
			}
			// Calculate gradient wrt covariance parameters
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			if (calc_cov_grad && some_cov_par_estimated) {
				GPB_PHASE_TIMER("laplace_grad_cov_pars");
				const vec_t D_inv_diag = D_inv_rm_.diagonal();
				// Blocks Y and X of the stochastic trace estimators in 'CalcLogDetStochDerivCovParVecchia()' and B Y and B X, which
				//	do not depend on the parameter
				den_mat_t Sigma_WI_plus_Sigma_inv_Z, Sigma_PI_Z, B_trace_Y, B_trace_X;
				const den_mat_t* trace_Y = &SigmaI_plus_W_inv_Z_;
				const den_mat_t* trace_X = &PI_Z;
				if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
					// Sigma (Sigma + W^(-1))^(-1) Z and Sigma P^(-1) Z
					Sigma_WI_plus_Sigma_inv_Z.resize(dim_mode_, num_rand_vec_trace_);
					Sigma_PI_Z.resize(dim_mode_, num_rand_vec_trace_);
					const den_mat_t PI_Z_local = information_ll_.asDiagonal() * WI_PI_Z;
#pragma omp parallel for schedule(static)
					for (int i = 0; i < num_rand_vec_trace_; ++i) {
						vec_t B_invt_WI_plus_Sigma_inv_Z = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(WI_plus_Sigma_inv_Z_.col(i));
						Sigma_WI_plus_Sigma_inv_Z.col(i) = (B_t_D_inv_rm_.transpose().template triangularView<Eigen::UpLoType::Lower>()).solve(B_invt_WI_plus_Sigma_inv_Z);
						vec_t B_invt_PI_Z = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(PI_Z_local.col(i));
						Sigma_PI_Z.col(i) = (B_t_D_inv_rm_.transpose().template triangularView<Eigen::UpLoType::Lower>()).solve(B_invt_PI_Z);
					}
					trace_Y = &Sigma_WI_plus_Sigma_inv_Z;
					trace_X = &Sigma_PI_Z;
				}
				MultiplyColumnsInParallel(B_rm_, *trace_Y, B_trace_Y);
				MultiplyColumnsInParallel(B_rm_, *trace_X, B_trace_X);
				vec_t SigmaI_deriv_mode;
				double explicit_derivative, d_log_det_Sigma_W_plus_I_d_cov_pars;
				int num_par = (int)B_grad[0].size();
				for (int igp = 0; igp < num_sets_re_; ++igp) {
					const data_size_t offset_set_re = igp * dim_mode_per_set_re_;
					for (int j = 0; j < num_par; ++j) {
						if (estimate_cov_par_index[j + igp * num_par] > 0) {
							// Derivative of Sigma^-1, applied without forming it
							vec_t D_inv_D_grad_D_inv = vec_t::Zero(dim_mode_);
							sp_mat_t B_grad_all, D_grad_all;// derivatives for all sets of random effects, which are zero for the sets other than igp
							const sp_mat_t* B_grad_j = nullptr;
							const sp_mat_t* D_grad_j = &D_grad[igp][j];
							if (UseFirstCovParScalingShortcut(num_comps_total, j)) {
								// dSigma^-1 = -Sigma^-1 on the block of the set of random effects of this parameter, i.e., B_grad = 0 and D_grad = D
								D_inv_D_grad_D_inv.segment(offset_set_re, dim_mode_per_set_re_) = D_inv_diag.segment(offset_set_re, dim_mode_per_set_re_);
							}
							else {
								B_grad_j = &B_grad[igp][j];
								if (num_sets_re_ > 1) {
									CHECK(num_sets_re_ == 2);
									sp_mat_t grad_1(dim_mode_per_set_re_, dim_mode_per_set_re_), grad_2(dim_mode_per_set_re_, dim_mode_per_set_re_);
									if (igp == 0) {
										grad_1 = B_grad[0][j];
									}
									else {
										grad_2 = B_grad[1][j];
									}
									GPBoost::CreatSparseBlockDiagonalMartix<sp_mat_t>(grad_1, grad_2, B_grad_all);
									if (igp == 0) {
										grad_1 = D_grad[0][j];
									}
									else {
										grad_2 = D_grad[1][j];
									}
									GPBoost::CreatSparseBlockDiagonalMartix<sp_mat_t>(grad_1, grad_2, D_grad_all);
									B_grad_j = &B_grad_all;
									D_grad_j = &D_grad_all;
								}
								const vec_t D_grad_diag = D_grad_j->diagonal();
								D_inv_D_grad_D_inv = D_inv_diag.cwiseProduct(D_grad_diag).cwiseProduct(D_inv_diag);
							}
							const VecchiaPrecisionDerivative SigmaI_deriv(B_rm_, D_inv_diag, B_grad_j, D_inv_D_grad_D_inv);
							CalcLogDetStochDerivCovParVecchia(num_comps_total, j, SigmaI_deriv, *D_grad_j, D_inv_plus_W_inv_diag, *trace_Y, B_trace_Y,
								*trace_X, B_trace_X, d_log_det_Sigma_W_plus_I_d_cov_pars);
							SigmaI_deriv_mode = SigmaI_deriv.Apply(mode_);
							explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode) + d_log_det_Sigma_W_plus_I_d_cov_pars);
							cov_grad[j + igp * num_par] = explicit_derivative;
							if (grad_information_wrt_mode_non_zero_) {
								cov_grad[j + igp * num_par] -= SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode); //add implicit derivative
							}
						}//end estimate_cov_par_index[j + igp * num_par] > 0)
					}//end loop parameters j
				}//end loop num_sets_re_
			}
			//Calculate gradient wrt fixed effects
			if (grad_information_wrt_mode_non_zero_ && ((use_random_effects_indices_of_data_ && calc_F_grad) || calc_aux_par_grad ||
				(ExtraFEBlocksNeedEtaBlockDiag(true) && calc_F_grad))) {// the extra blocks of a zero-inflated count regression and of a varying-shape gamma need diag((Sigma^-1+W)^-1) for their log-det term whether or not use_random_effects_indices_of_data_
				if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
					vec_t ones = vec_t::Ones(dim_mode_);
					vec_t diag_WI_dummy, D_inv_plus_W_inv_dia_dummy;
					den_mat_t PI_Z_dummy, WI_PI_Z_dummy, WI_WI_plus_Sigma_inv_Z_dummy;
					CalcLogDetStochDerivModeVecchia(ones, dim_mode_, SigmaI_plus_W_inv_diag, D_inv_plus_W_inv_dia_dummy, diag_WI_dummy, PI_Z_dummy, WI_PI_Z_dummy,
						WI_WI_plus_Sigma_inv_Z_dummy, re_comps_cross_cov_cluster_i, GPU_use);
				}
				else {
					CHECK(num_sets_re_ == 1);
					//Stochastic Trace: Calculate diagonal of SigmaI_plus_W_inv for gradient of approx. marginal likelihood wrt. F
					SigmaI_plus_W_inv_diag = d_log_det_Sigma_W_plus_I_d_mode;
					SigmaI_plus_W_inv_diag.array() /= deriv_for_stoch_trace.array();
				}
			}
			if (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad) {
				// Stochastic (Hutchinson) estimate of diag((Sigma^-1+W)^-1) (RE/mode-scale, dimension dim_mode_), needed for the
				// second, fixed-effects-only block's gradient below. The ratio used just above
				// (d_log_det_Sigma_W_plus_I_d_mode / deriv_for_stoch_trace) is not available for 'gaussian_heteroscedastic', whose
				// deriv_information_diag_loc_par is identically zero (the mean's Fisher information exp(-log-error-variance) does
				// not depend on the mode). Instead, solve
				// (Sigma^-1+W) x_k = r_k for each column r_k of the raw (Cov = I) random vectors rand_vec_trace_I_ (already
				// generated above for the log-determinant's stochastic trace estimation) using the existing,
				// preconditioner-agnostic single-vector solver (it internally performs the required push-through for
				// preconditioners where (Sigma^-1+W) is not solved for directly), then diag ~= mean_k(x_k * r_k)
				CHECK(num_sets_re_ == 1);
				den_mat_t SigmaI_plus_W_inv_RV_I(dim_mode_, num_rand_vec_trace_);
				bool has_NA_or_Inf_stoch_diag = false;
				for (int k = 0; k < num_rand_vec_trace_; ++k) {
					vec_t SigmaI_plus_W_inv_RV_I_col(dim_mode_);
					bool has_NA_or_Inf_k = false;
					Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i,
						rand_vec_trace_I_.col(k), SigmaI_plus_W_inv_RV_I_col, true, has_NA_or_Inf_k);
					SigmaI_plus_W_inv_RV_I.col(k) = SigmaI_plus_W_inv_RV_I_col;
					if (has_NA_or_Inf_k) {
						has_NA_or_Inf_stoch_diag = true;
					}
				}
				if (has_NA_or_Inf_stoch_diag) {
					Log::REDebug(CG_NA_OR_INF_WARNING_GRADIENT_);
				}
				SigmaI_plus_W_inv_diag_2nd_block = (SigmaI_plus_W_inv_RV_I.cwiseProduct(rand_vec_trace_I_)).rowwise().mean();
				if (likelihood_type_ == "gaussian_heteroscedastic") {
					SigmaI_plus_W_inv_diag = SigmaI_plus_W_inv_diag_2nd_block;// there is no eta-block version for this likelihood
				}
			}
			//Calculate gradient wrt additional likelihood parameters
			if (calc_aux_par_grad) {
				vec_t neg_likelihood_deriv(num_aux_pars_estim_);//derivative of the negative log-likelihood wrt additional parameters of the likelihood
				vec_t second_deriv_loc_aux_par(num_data_);//second derivative of the log-likelihood with respect to (i) the location parameter and (ii) an additional parameter of the likelihood
				vec_t deriv_information_aux_par(num_data_);//negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
				vec_t d_mode_d_aux_par;
				CalcGradNegLogLikAuxPars(y_data, y_data_int, location_par_ptr, neg_likelihood_deriv.data());
				for (int ind_ap = 0; ind_ap < num_aux_pars_estim_; ++ind_ap) {
					CalcSecondDerivLogLikFirstDerivInformationAuxPar(y_data, y_data_int, location_par_ptr, ind_ap, second_deriv_loc_aux_par.data(), deriv_information_aux_par.data());
					double d_detmll_d_aux_par = 0., implicit_derivative = 0.;
					if (grad_information_wrt_mode_non_zero_) {
						bool deriv_information_loc_par_has_zero = false;
						if (grad_information_wrt_mode_can_be_zero_for_some_points_) {
							deriv_information_loc_par_has_zero = GPBoost::HasZero<double>(deriv_information_diag_loc_par.data(), (data_size_t)deriv_information_diag_loc_par.size());
						}
						if (deriv_information_loc_par_has_zero) {//deriv_information_diag_loc_par has some zeros
							if (use_random_effects_indices_of_data_) {
								vec_t Zt_deriv_information_aux_par(dim_mode_);
								CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par.data(), Zt_deriv_information_aux_par.data(), true);
								CalcLogDetStochDerivAuxParVecchia(Zt_deriv_information_aux_par, D_inv_plus_W_inv_diag, diag_WI, PI_Z, WI_PI_Z, WI_WI_plus_Sigma_inv_Z, d_detmll_d_aux_par, re_comps_cross_cov_cluster_i);
							}
							else {
								CalcLogDetStochDerivAuxParVecchia(deriv_information_aux_par, D_inv_plus_W_inv_diag, diag_WI, PI_Z, WI_PI_Z, WI_WI_plus_Sigma_inv_Z, d_detmll_d_aux_par, re_comps_cross_cov_cluster_i);
							}
							// the log-determinant term is obtained from the stochastic trace estimator above, only the implicit derivative is summed here
							AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
								SigmaI_plus_W_inv_d_mll_d_mode, false, d_detmll_d_aux_par, implicit_derivative);
						}
						else {//deriv_information_diag_loc_par is non-zero everywhere (!deriv_information_loc_par_has_zero )
							AccumulateAuxParGradTerms(deriv_information_aux_par, second_deriv_loc_aux_par, SigmaI_plus_W_inv_diag,
								SigmaI_plus_W_inv_d_mll_d_mode, true, d_detmll_d_aux_par, implicit_derivative);
						}
					}//end if grad_information_wrt_mode_non_zero_
					else {// grad_information_wrt_mode is zero
						if (use_random_effects_indices_of_data_) {
							vec_t Zt_deriv_information_aux_par(dim_mode_);
							CalcZtVGivenIndices(num_data_, dim_mode_, random_effects_indices_of_data_, deriv_information_aux_par.data(), Zt_deriv_information_aux_par.data(), true);
							CalcLogDetStochDerivAuxParVecchia(Zt_deriv_information_aux_par, D_inv_plus_W_inv_diag, diag_WI, PI_Z, WI_PI_Z, WI_WI_plus_Sigma_inv_Z, d_detmll_d_aux_par, re_comps_cross_cov_cluster_i);
						}
						else {
							CalcLogDetStochDerivAuxParVecchia(deriv_information_aux_par, D_inv_plus_W_inv_diag, diag_WI, PI_Z, WI_PI_Z, WI_WI_plus_Sigma_inv_Z, d_detmll_d_aux_par, re_comps_cross_cov_cluster_i);
						}
					}
					aux_par_grad[ind_ap] = neg_likelihood_deriv[ind_ap] + 0.5 * d_detmll_d_aux_par + implicit_derivative;
				}
				SetGradAuxParsNotEstimated(aux_par_grad);
			}//end calc_aux_par_grad
		}//end iterative
		else {//Cholesky decomposition
			// Entries of (Sigma^-1 + W)^-1 on the sparsity pattern of its Cholesky factor (selected inversion)
			const SparseInverseEntries SigmaI_plus_W_inv_entries(chol_fact_SigmaI_plus_ZtWZ_vecchia_.CholFactMatrix(),
				chol_fact_SigmaI_plus_ZtWZ_vecchia_.permutationP().indices());
			sp_mat_t SigmaI_plus_W_inv;
			if (use_observed_hessian_for_mode_jacobian) {
				if (!chol_fact_mode_jacobian_pattern_analyzed_) {
					chol_fact_mode_jacobian_vecchia_.analyzePattern(mode_jacobian);
					chol_fact_mode_jacobian_pattern_analyzed_ = true;
				}
				chol_fact_mode_jacobian_vecchia_.factorize(mode_jacobian);
				use_observed_hessian_for_mode_jacobian = chol_fact_mode_jacobian_vecchia_.info() == Eigen::Success;
				if (!use_observed_hessian_for_mode_jacobian) {
					Log::REDebug("CalcGradNegMargLikelihoodLaplaceApproxVecchia: Sigma^-1 + observed Hessian is not positive definite at the mode, "
						"i.e. the mode is not a local maximum of the approximated posterior. The derivatives through the mode are calculated "
						"with the matrix 'W' of the approximation instead, which makes them approximate ");
				}
			}
			// Solve with the Jacobian of the score whose root is the mode, see above
			auto SolveModeJacobian = [&](const vec_t& rhs) {
				return use_observed_hessian_for_mode_jacobian ? (vec_t)chol_fact_mode_jacobian_vecchia_.solve(rhs) :
					(vec_t)chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(rhs);
			};
			// Calculate gradient wrt covariance parameters
			bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
			bool calc_cov_grad_internal = calc_cov_grad && some_cov_par_estimated;
			if (calc_cov_grad_internal) {
				double explicit_derivative;
				int num_par = (int)B_grad[0].size();
				sp_mat_t SigmaI_deriv, BgradT_Dinv_B, Bt_Dinv_Bgrad;
				for (int igp = 0; igp < num_sets_re_; ++igp) {
					sp_mat_t D_inv_B = D_inv[igp] * B[igp];
					for (int j = 0; j < num_par; ++j) {
						// Calculate SigmaI_deriv
						if (UseFirstCovParScalingShortcut(num_comps_total, j)) {
							SigmaI_deriv = -B[igp].transpose() * D_inv_B;//SigmaI_deriv = -SigmaI for variance parameters if there is only one GP
						}
						else if (estimate_cov_par_index[j + igp * num_par] > 0) {
							SigmaI_deriv = B_grad[igp][j].transpose() * D_inv_B;
							Bt_Dinv_Bgrad = SigmaI_deriv.transpose();
							SigmaI_deriv += Bt_Dinv_Bgrad - D_inv_B.transpose() * D_grad[igp][j] * D_inv_B;
							Bt_Dinv_Bgrad.resize(0, 0);
						}
						else if (j == 0) {
							SigmaI_deriv = -B[igp].transpose() * D_inv_B;//this is not a derivative, only the sparsity pattern of Sigma^-1 is used for 'SigmaI_plus_W_inv' below
						}
						if (num_sets_re_ > 1) {
							CHECK(num_sets_re_ == 2);
							sp_mat_t SigmaI_deriv_1(dim_mode_per_set_re_, dim_mode_per_set_re_), SigmaI_deriv_2(dim_mode_per_set_re_, dim_mode_per_set_re_);
							if (igp == 0) {
								SigmaI_deriv_1 = SigmaI_deriv;
							}
							else {
								SigmaI_deriv_2 = SigmaI_deriv;
							}
							GPBoost::CreatSparseBlockDiagonalMartix<sp_mat_t>(SigmaI_deriv_1, SigmaI_deriv_2, SigmaI_deriv);
						}
						if (j == 0) {
							// Calculate SigmaI_plus_W_inv = (Sigma^-1 + W)^-1 at non-zero entries of SigmaI_deriv
							SigmaI_plus_W_inv = SigmaI_deriv;
							SigmaI_plus_W_inv_entries.OnSparsityPattern(SigmaI_plus_W_inv);
							if (grad_information_wrt_mode_non_zero_ && igp == 0) {
								CHECK(first_deriv_information_loc_par_caluclated_);
								if (num_sets_re_ > 1) {
									CHECK(likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random");
								}
								if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
									d_mll_d_mode = vec_t::Zero(dim_mode_);
									d_mll_d_mode.segment(dim_mode_per_set_re_, dim_mode_per_set_re_) = 0.5 * (SigmaI_plus_W_inv.diagonal().segment(0, dim_mode_per_set_re_).array() * deriv_information_diag_loc_par.array()).matrix();
								}
								else {
									d_mll_d_mode = 0.5 * (SigmaI_plus_W_inv.diagonal().array() * deriv_information_diag_loc_par.array()).matrix();
								}
								SigmaI_plus_W_inv_d_mll_d_mode = SolveModeJacobian(d_mll_d_mode);
							}
						}//end if j == 0
						if (estimate_cov_par_index[j + igp * num_par] > 0) {
							vec_t SigmaI_deriv_mode = SigmaI_deriv * mode_;
							explicit_derivative = 0.5 * (mode_.dot(SigmaI_deriv_mode) + (SigmaI_deriv.cwiseProduct(SigmaI_plus_W_inv)).sum());
							if (UseFirstCovParScalingShortcut(num_comps_total, j)) {
								explicit_derivative += 0.5 * dim_mode_per_set_re_;
							}
							else {
								explicit_derivative += 0.5 * (D_inv[igp].diagonal().array() * D_grad[igp][j].diagonal().array()).sum();
							}
							cov_grad[j + igp * num_par] = explicit_derivative;
							if (grad_information_wrt_mode_non_zero_) {
								cov_grad[j + igp * num_par] -= SigmaI_plus_W_inv_d_mll_d_mode.dot(SigmaI_deriv_mode);//add implicit derivative
							}
						}
					}//end loop over num_par
				}// end loop over num_sets_re_
			}//end calc_cov_grad_internal
			if (calc_F_grad || calc_aux_par_grad) {
				if (!calc_cov_grad_internal) {
					if (calc_aux_par_grad || grad_information_wrt_mode_non_zero_ || (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad)) {
						SigmaI_plus_W_inv_diag = SigmaI_plus_W_inv_entries.Diagonal();// diagonal of (Sigma^-1 + W) ^ -1
					SigmaI_plus_W_inv_diag_2nd_block = SigmaI_plus_W_inv_diag;
					}
					if (grad_information_wrt_mode_non_zero_) {
						if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
							d_mll_d_mode = vec_t::Zero(dim_mode_);
							d_mll_d_mode.segment(dim_mode_per_set_re_, dim_mode_per_set_re_) = (0.5 * SigmaI_plus_W_inv_diag.segment(0, dim_mode_per_set_re_).array() * deriv_information_diag_loc_par.array()).matrix();// gradient of approx. marginal likelihood wrt the mode and thus also F here
							// note: deriv_information_diag_loc_par is of length dim_mode_per_set_re_ here since only the non-zero derivatives are saved
						}
						else {
							d_mll_d_mode = (0.5 * SigmaI_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array()).matrix();// gradient of approx. marginal likelihood wrt the mode and thus also F here
						}
						SigmaI_plus_W_inv_d_mll_d_mode = SolveModeJacobian(d_mll_d_mode);
					}
				}
				else if (calc_aux_par_grad || (use_random_effects_indices_of_data_ && grad_information_wrt_mode_non_zero_) || (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad) ||
					(ExtraFEBlocksNeedEtaBlockDiag(true) && grad_information_wrt_mode_non_zero_ && calc_F_grad)) {// the extra blocks' log-det term reads the eta block's diagonal of (Sigma^-1+W)^-1 for a zero-inflated count regression and for the varying-shape gamma likelihoods
					// 'SigmaI_plus_W_inv' contains only the block of the last set of random effects if num_sets_re_ > 1, the selected
					//	inverse, which has been calculated for it, contains the diagonal of all blocks
					SigmaI_plus_W_inv_diag = SigmaI_plus_W_inv_entries.Diagonal();
				SigmaI_plus_W_inv_diag_2nd_block = SigmaI_plus_W_inv_diag;
				}
			}//end calc_F_grad || calc_aux_par_grad
			// calculate gradient wrt additional likelihood parameters
			if (calc_aux_par_grad) {
				CHECK(num_sets_re_ == 1);
				CalcAuxParGradLaplaceExactDiag(y_data, y_data_int, location_par_ptr, SigmaI_plus_W_inv_diag,
					SigmaI_plus_W_inv_d_mll_d_mode, aux_par_grad);
			}//end calc_aux_par_grad
		}//end Cholesky decomposition
		// Calculate gradient wrt fixed effects
		if (calc_F_grad) {
			if (use_random_effects_indices_of_data_) {
				fixed_effect_grad = -first_deriv_ll_data_scale_;
				if (grad_information_wrt_mode_non_zero_) {
					if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
						// The implicit derivative is -(d mode / dF)^T * d_mll_d_mode with d mode / dF = -J^-1 * H, where J is the
						//	Jacobian of the score and H the observed Hessian of the negative log-likelihood. If the latter differs
						//	from the matrix "W" of the approximation, H couples the mean and the log-variance block
						const bool has_cross_terms = use_observed_hessian_for_mode_jacobian;
						const vec_t& information_mean_block = has_cross_terms ? observed_hessian_ll_data_scale_ : information_ll_data_scale_;
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							fixed_effect_grad[i] -= information_mean_block[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
							if (has_cross_terms) {
								fixed_effect_grad[i] -= observed_hessian_off_diag_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i] + dim_mode_per_set_re_];
							}
						}
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							fixed_effect_grad[i + num_data_] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
								information_mean_block[i + num_data_] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i] + dim_mode_per_set_re_];// implicit derivative
							if (has_cross_terms) {
								fixed_effect_grad[i + num_data_] -= observed_hessian_off_diag_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];
							}
						}
					}
					else {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
								information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
						}
					}
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
						ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block),
						SigmaI_plus_W_inv_d_mll_d_mode, random_effects_indices_of_data_, true, fixed_effect_grad);
				}
			}
			else {
				fixed_effect_grad = -first_deriv_ll_;
				if (grad_information_wrt_mode_non_zero_) {
					// The observed Hessian couples the blocks if it differs from the matrix "W" of the approximation, see above
					vec_t d_mll_d_F_implicit = use_observed_hessian_for_mode_jacobian ?
						(vec_t)(-(observed_hessian_ll_mat_ * SigmaI_plus_W_inv_d_mll_d_mode)) :
						(vec_t)(-(SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix());// implicit derivative
					fixed_effect_grad += d_mll_d_mode + d_mll_d_F_implicit;
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
						ExtraFEBlocksDiag(SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_diag_2nd_block),
						SigmaI_plus_W_inv_d_mll_d_mode, nullptr, true, fixed_effect_grad);
				}
			}
		}//end calc_F_grad
	}//end CalcGradNegMargLikelihoodLaplaceApproxVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcGradNegMargLikelihoodLaplaceApproxFITC(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<den_mat_t> sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const den_mat_t* cross_cov,
		const vec_t& fitc_resid_diag,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		bool calc_cov_grad,
		bool calc_F_grad,
		bool calc_aux_par_grad,
		double* cov_grad,
		vec_t& fixed_effect_grad,
		double* aux_par_grad,
		bool calc_mode,
		bool call_for_std_dev_coef,
		const std::vector<int>& estimate_cov_par_index,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_gradient");
		CheckModeJacobianIsImplemented(__func__);
		int num_ip = (int)((*sigma_ip).rows());
		CHECK((int)((*cross_cov).rows()) == dim_mode_);
		CHECK((int)((*cross_cov).cols()) == num_ip);
		CHECK((int)fitc_resid_diag.size() == dim_mode_);
		if (calc_mode) {// Calculate mode and Cholesky factor 
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLFITC(y_data, y_data_int, fixed_effects, sigma_ip, chol_fact_sigma_ip,
				cross_cov, fitc_resid_diag, mll, GPU_use);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			if (call_for_std_dev_coef) {
				Log::REFatal(CANNOT_CALC_STDEV_ERROR_);
			}
			else {
				LogFatalNAOrInfModeFinding();
			}
		}
		CHECK(mode_has_been_calculated_);
		// Initialize variables
		vec_t location_par;//location parameter = mode of random effects + fixed effects
		double* location_par_ptr;
		InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
		vec_t deriv_information_diag_loc_par;//first derivative of the diagonal of the Fisher information wrt the location parameter (= usually negative third derivatives of the log-likelihood wrt the locatin parameter)
		vec_t deriv_information_diag_loc_par_data_scale;//first derivative of the diagonal of the Fisher information wrt the location parameter on the data-scale (only used if use_random_effects_indices_of_data_), the vector 'deriv_information_diag_loc_par' actually contains diag_ZtDerivInformationZ if use_random_effects_indices_of_data_
		CHECK(num_sets_re_ == 1);
		if (grad_information_wrt_mode_non_zero_) {
			CalcFirstDerivInformationLocPar(y_data, y_data_int, location_par_ptr, deriv_information_diag_loc_par, deriv_information_diag_loc_par_data_scale);
		}
		if (HasZeroValueInformationLogLik()) {
			Log::REFatal("CalcGradNegMargLikelihoodLaplaceApproxFITC: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
				"This is not permitted when using the FITC approximation and gradient-based optimization ");
		}
		vec_t WI = information_ll_.cwiseInverse();
		vec_t DW_plus_I_inv_diag, SigmaI_plus_W_inv_diag, d_mll_d_mode;
		den_mat_t L_inv_cross_cov_T_DW_plus_I_inv;
		if (grad_information_wrt_mode_non_zero_ || calc_aux_par_grad || (ExtraFEBlocksNeedSigmaIPlusWInvDiag() && calc_F_grad)) {
			DW_plus_I_inv_diag = (information_ll_.array() * fitc_resid_diag.array() + 1.).matrix().cwiseInverse();
			L_inv_cross_cov_T_DW_plus_I_inv = (*cross_cov).transpose() * (DW_plus_I_inv_diag.asDiagonal());
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_dense_Newton_, L_inv_cross_cov_T_DW_plus_I_inv, L_inv_cross_cov_T_DW_plus_I_inv, false);
			SigmaI_plus_W_inv_diag = (L_inv_cross_cov_T_DW_plus_I_inv.cwiseProduct(L_inv_cross_cov_T_DW_plus_I_inv)).colwise().sum();// SigmaI_plus_W_inv_diag = diagonal of (Sigma^-1 + ZtWZ)^-1
			if (!calc_F_grad && !calc_aux_par_grad) {
				L_inv_cross_cov_T_DW_plus_I_inv.resize(0, 0);
			}
			SigmaI_plus_W_inv_diag += WI;
			SigmaI_plus_W_inv_diag.array() -= (DW_plus_I_inv_diag.array() * WI.array());
		}
		if (grad_information_wrt_mode_non_zero_) {
			CHECK(first_deriv_information_loc_par_caluclated_);
			d_mll_d_mode = (0.5 * SigmaI_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array()).matrix();// gradient of approx. marginal likelihood wrt the mode
		}
		// Calculate gradient wrt covariance parameters
		bool some_cov_par_estimated = std::any_of(estimate_cov_par_index.begin(), estimate_cov_par_index.end(), [](int x) { return x > 0; });
		if (calc_cov_grad && some_cov_par_estimated) {
			vec_t sigma_ip_inv_cross_cov_T_SigmaI_mode = chol_fact_sigma_ip.solve((*cross_cov).transpose() * SigmaI_mode_);// sigma_ip^-1 * cross_cov^T * sigma^-1 * mode
			// sigma_ip^-1 * cross_cov^T, the same for all parameters; CalcTranspose() copies the transpose in parallel
			den_mat_t sigma_ip_inv_cross_cov_T;
			CalcTranspose(*cross_cov, sigma_ip_inv_cross_cov_T);
			sigma_ip_inv_cross_cov_T = chol_fact_sigma_ip.solve(sigma_ip_inv_cross_cov_T);
			vec_t D_plus_WI_inv_diag = (fitc_resid_diag + WI).cwiseInverse();
			int par_count = 0;
			double explicit_derivative;
			for (int j = 0; j < (int)re_comps_ip_cluster_i.size(); ++j) {
				for (int ipar = 0; ipar < re_comps_ip_cluster_i[j]->NumCovPar(); ++ipar) {
					if (estimate_cov_par_index[par_count] > 0) {
						std::shared_ptr<den_mat_t> cross_cov_grad = re_comps_cross_cov_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.);
						den_mat_t sigma_ip_grad = *(re_comps_ip_cluster_i[j]->GetZSigmaZtGrad(ipar, true, 0.));
						JitterInducingPointsGrad(*(re_comps_ip_cluster_i[j]->GetZSigmaZt()), false, sigma_ip_grad);// the factorization has the jitter of 'JitterMultInducingPoints()'
						den_mat_t sigma_ip_inv_sigma_ip_grad = chol_fact_sigma_ip.solve(sigma_ip_grad);
						vec_t fitc_diag_grad = vec_t::Zero(dim_mode_);
						if (re_comps_cross_cov_cluster_i[j]->VarianceOnDiagonal()) {
							fitc_diag_grad.array() += sigma_ip_grad.coeffRef(0, 0);
						}
						else {
							CHECK(dim_mode_ == re_comps_cross_cov_cluster_i[j]->GetNumUniqueREs());
#pragma omp parallel for schedule(static)
							for (int ii = 0; ii < dim_mode_; ++ii) {
								fitc_diag_grad[ii] += re_comps_cross_cov_cluster_i[j]->GetZSigmaZtGradDiagonal_ii(ii, ipar, true, 0.);//uses the coordinates of all data points to calculate Sigma[ii,ii]
							}
						}
						den_mat_t sigma_ip_grad_sigma_ip_inv_cross_cov_T = sigma_ip_grad * sigma_ip_inv_cross_cov_T;
						fitc_diag_grad -= 2 * (sigma_ip_inv_cross_cov_T.cwiseProduct((*cross_cov_grad).transpose())).colwise().sum();
						fitc_diag_grad += (sigma_ip_inv_cross_cov_T.cwiseProduct(sigma_ip_grad_sigma_ip_inv_cross_cov_T)).colwise().sum();
						// Derivative of Woodbury matrix
						den_mat_t sigma_woodbury_grad = sigma_ip_grad;
						den_mat_t cross_cov_T_fitc_diag_plus_WI_inv_cross_cov_grad;
						CalcAtDB(*cross_cov, &D_plus_WI_inv_diag, *cross_cov_grad, cross_cov_T_fitc_diag_plus_WI_inv_cross_cov_grad);
						sigma_woodbury_grad += cross_cov_T_fitc_diag_plus_WI_inv_cross_cov_grad + cross_cov_T_fitc_diag_plus_WI_inv_cross_cov_grad.transpose();
						cross_cov_T_fitc_diag_plus_WI_inv_cross_cov_grad.resize(0, 0);
						vec_t v_aux_grad = D_plus_WI_inv_diag;
						v_aux_grad.array() *= v_aux_grad.array();
						v_aux_grad.array() *= fitc_diag_grad.array();
						den_mat_t cross_cov_T_v_aux_grad_cross_cov;
						CalcAtDA(*cross_cov, &v_aux_grad, cross_cov_T_v_aux_grad_cross_cov);
						sigma_woodbury_grad -= cross_cov_T_v_aux_grad_cross_cov;
						den_mat_t sigma_woodbury_inv_sigma_woodbury_grad = chol_fact_dense_Newton_.solve(sigma_woodbury_grad);
						// Calculate explicit derivative of approx. mariginal log-likelihood
						explicit_derivative = -((*cross_cov_grad).transpose() * SigmaI_mode_).dot(sigma_ip_inv_cross_cov_T_SigmaI_mode) +
							0.5 * sigma_ip_inv_cross_cov_T_SigmaI_mode.dot(sigma_ip_grad * sigma_ip_inv_cross_cov_T_SigmaI_mode) -
							0.5 * SigmaI_mode_.dot(fitc_diag_grad.asDiagonal() * SigmaI_mode_);//derivative of mode^T Sigma^-1 mode
						explicit_derivative += 0.5 * sigma_woodbury_inv_sigma_woodbury_grad.trace() -
							0.5 * sigma_ip_inv_sigma_ip_grad.trace() +
							0.5 * fitc_diag_grad.dot(D_plus_WI_inv_diag);//derivative of log determinant
						cov_grad[par_count] = explicit_derivative;
						if (grad_information_wrt_mode_non_zero_) {
							// Calculate implicit derivative (through mode) of approx. mariginal log-likelihood
							vec_t SigmaDeriv_first_deriv_ll = (*cross_cov_grad) * (sigma_ip_inv_cross_cov_T * first_deriv_ll_);
							SigmaDeriv_first_deriv_ll += sigma_ip_inv_cross_cov_T.transpose() * ((*cross_cov_grad).transpose() * first_deriv_ll_);
							SigmaDeriv_first_deriv_ll -= sigma_ip_inv_cross_cov_T.transpose() * (sigma_ip_grad_sigma_ip_inv_cross_cov_T * first_deriv_ll_);
							SigmaDeriv_first_deriv_ll += fitc_diag_grad.asDiagonal() * first_deriv_ll_;
							vec_t rhs = (*cross_cov).transpose() * (D_plus_WI_inv_diag.asDiagonal() * SigmaDeriv_first_deriv_ll);
							vec_t vaux = chol_fact_dense_Newton_.solve(rhs);
							vec_t d_mode_d_par = WI.asDiagonal() *
								(D_plus_WI_inv_diag.asDiagonal() * SigmaDeriv_first_deriv_ll - D_plus_WI_inv_diag.asDiagonal() * ((*cross_cov) * vaux));
							cov_grad[par_count] += d_mll_d_mode.dot(d_mode_d_par);
							////for debugging
							//if (ipar == 0) {
							//  Log::REInfo("mode_[0:4] = %g, %g, %g, %g, %g ", mode_[0], mode_[1], mode_[2], mode_[3], mode_[4]);
							//  Log::REInfo("SigmaI_mode_[0:4] = %g, %g, %g, %g, %g ", SigmaI_mode_[0], SigmaI_mode_[1], SigmaI_mode_[2], SigmaI_mode_[3], SigmaI_mode_[4]);
							//  Log::REInfo("d_mll_d_mode[0:2] = %g, %g, %g ", d_mll_d_mode[0], d_mll_d_mode[1], d_mll_d_mode[2]);
							//}
							//Log::REInfo("d_mode_d_par[0:2] = %g, %g, %g ", d_mode_d_par[0], d_mode_d_par[1], d_mode_d_par[2]);
							//double ed1 = -((*cross_cov_grad).transpose() * SigmaI_mode_).dot(sigma_ip_inv_cross_cov_T_SigmaI_mode);
							//ed1 += 0.5 * sigma_ip_inv_cross_cov_T_SigmaI_mode.dot(sigma_ip_grad * sigma_ip_inv_cross_cov_T_SigmaI_mode);
							//ed1 -= 0.5 * SigmaI_mode_.dot(fitc_diag_grad.asDiagonal() * SigmaI_mode_);
							//double ed2 = 0.5 * sigma_woodbury_inv_sigma_woodbury_grad.trace() -
							//  0.5 * sigma_ip_inv_sigma_ip_grad.trace() +
							//  0.5 * fitc_diag_grad.dot(D_plus_WI_inv_diag);
							//Log::REInfo("explicit_derivative = %g (%g + %g), d_mll_d_mode.dot(d_mode_d_par) = %g, cov_grad = %g ", 
							//  explicit_derivative, ed1, ed2, d_mll_d_mode.dot(d_mode_d_par), cov_grad[par_count]);
						}//end grad_information_wrt_mode_non_zero_
					}//end estimate_cov_par_index[par_count] > 0
					par_count++;
				}//end loop over ipar
			}//end loop over j
		}//end calc_cov_grad
		// calculate gradient wrt fixed effects
		vec_t SigmaI_plus_W_inv_d_mll_d_mode;// for implicit derivative
		if (grad_information_wrt_mode_non_zero_ && (calc_F_grad || calc_aux_par_grad)) {
			// (Sigma^-1 + W)^-1 = W^-1 - W^-1*A^-1*W^-1 + W^-1*A^-1*Sigma_nm*(sigma_ip + Sigma_nm^T*A^-1*Sigma_nm)^-1*Sigma_nm^T*A^-1*W^-1
			// with A = fitc_resid_diag + W^-1, so that W^-1*A^-1 = DW_plus_I_inv_diag = 1 / (W*fitc_resid_diag + 1).
			// The middle factor must therefore be DW_plus_I_inv_diag itself (as in the diagonal above), not its inverse
			SigmaI_plus_W_inv_d_mll_d_mode = WI.asDiagonal() * d_mll_d_mode -
				DW_plus_I_inv_diag.asDiagonal() * (WI.asDiagonal() * d_mll_d_mode) +
				L_inv_cross_cov_T_DW_plus_I_inv.transpose() * (L_inv_cross_cov_T_DW_plus_I_inv * d_mll_d_mode);
		}
		if (calc_F_grad) {
			if (use_random_effects_indices_of_data_) {
				fixed_effect_grad = -first_deriv_ll_data_scale_;
				if (grad_information_wrt_mode_non_zero_) {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						fixed_effect_grad[i] += 0.5 * deriv_information_diag_loc_par_data_scale[i] * SigmaI_plus_W_inv_diag[random_effects_indices_of_data_[i]] -
							information_ll_data_scale_[i] * SigmaI_plus_W_inv_d_mll_d_mode[random_effects_indices_of_data_[i]];// implicit derivative
					}
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_data_scale_,
						SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode, random_effects_indices_of_data_, true, fixed_effect_grad);
				}
			}
			else {
				fixed_effect_grad = -first_deriv_ll_;
				if (grad_information_wrt_mode_non_zero_) {
					vec_t d_mll_d_F_implicit = (SigmaI_plus_W_inv_d_mll_d_mode.array() * information_ll_.array()).matrix();// implicit derivative
					fixed_effect_grad += d_mll_d_mode - d_mll_d_F_implicit;
				}
				if (HasExtraFEBlocks()) {
					CalcExtraFEBlocksFixedEffectGrad(y_data, y_data_int, location_par_ptr, information_ll_,
						SigmaI_plus_W_inv_diag, SigmaI_plus_W_inv_d_mll_d_mode, nullptr, true, fixed_effect_grad);
				}
			}
		}//end calc_F_grad
		// calculate gradient wrt additional likelihood parameters
		if (calc_aux_par_grad) {
			CalcAuxParGradLaplaceExactDiag(y_data, y_data_int, location_par_ptr, SigmaI_plus_W_inv_diag,
				SigmaI_plus_W_inv_d_mll_d_mode, aux_par_grad);
		}//end calc_aux_par_grad
	}//end CalcGradNegMargLikelihoodLaplaceApproxFITC

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxStable(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<T_mat>& ZSigmaZt,
		const T_mat& Cross_Cov,
		vec_t& pred_mean,
		T_mat& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode) {
		GPB_PHASE_TIMER("laplace_predict");
		if (calc_mode) {// Calculate mode and Cholesky factor of B = (Id + Wsqrt * ZSigmaZt * Wsqrt) at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLStable(y_data, y_data_int, fixed_effects, ZSigmaZt, mll);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		if (can_use_first_deriv_log_like_for_pred_mean_) {
			pred_mean = Cross_Cov * first_deriv_ll_;
		}
		else {
			T_mat ZSigmaZt_stable = (*ZSigmaZt);
			ZSigmaZt_stable.diagonal().array() *= JITTER_MUL;
			T_chol chol_fact_ZSigmaZt;
			bool chol_fact_pattern_analyzed = false;
			CalcChol<T_mat>(chol_fact_ZSigmaZt, ZSigmaZt_stable, chol_fact_pattern_analyzed);
			vec_t SigmaI_mode = chol_fact_ZSigmaZt.solve(mode_);
			pred_mean = Cross_Cov * SigmaI_mode;
		}
		if (calc_pred_cov || calc_pred_var) {
			vec_t Wsqrt(dim_mode_);//diagonal of matrix sqrt(ZtWZ) if use_random_effects_indices_of_data_ or sqrt(W) if !use_random_effects_indices_of_data_
			if (use_variance_correction_for_prediction_) {
				diag_information_variance_correction_for_prediction_ = true;
				vec_t location_par;//location parameter = mode of random effects + fixed effects
				double* location_par_ptr;
				InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
				if (HasNegativeValueInformationLogLik()) {
					Log::REFatal("PredictLaplaceApproxStable: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
						"Predictive covariance and variance calculations in the stable Laplace approximation require the square root of W ");
				}
				Wsqrt.array() = information_ll_.array().sqrt();
				T_mat Id_plus_Wsqrt_Sigma_Wsqrt(dim_mode_, dim_mode_);
				Id_plus_Wsqrt_Sigma_Wsqrt.setIdentity();
				Id_plus_Wsqrt_Sigma_Wsqrt += (Wsqrt.asDiagonal() * (*ZSigmaZt) * Wsqrt.asDiagonal());
				CalcChol<T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, Id_plus_Wsqrt_Sigma_Wsqrt, chol_fact_pattern_analyzed_);//this is the bottleneck (for large data and sparse matrices)
				diag_information_variance_correction_for_prediction_ = false;
			}
			else {
				if (HasNegativeValueInformationLogLik()) {
					Log::REFatal("PredictLaplaceApproxStable: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
						"Predictive covariance and variance calculations in the stable Laplace approximation require the square root of W ");
				}
				Wsqrt.array() = information_ll_.array().sqrt();
			}
			T_mat Maux = Wsqrt.asDiagonal() * Cross_Cov.transpose();
			TriangularSolveGivenCholesky<T_chol, T_mat, T_mat, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, Maux, Maux, false);//Maux = L\(ZtWZsqrt * Cross_Cov^T)
			if (calc_pred_cov) {
				pred_cov -= (T_mat)(Maux.transpose() * Maux);
			}
			if (calc_pred_var) {
				Maux = Maux.cwiseProduct(Maux);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < (int)pred_mean.size(); ++i) {
					pred_var[i] -= Maux.col(i).sum();
				}
			}
		}
	}//end PredictLaplaceApproxStable

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxGroupedRE(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const sp_mat_t& SigmaI,
		bool has_vecchia_gp,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const sp_mat_t& Bpo,
		sp_mat_t& Bp,
		const vec_t& Dp,
		bool VecchiaCondObsOnly,
		const sp_mat_t& Ztilde,
		const sp_mat_t& Sigma,
		vec_t& pred_mean,
		T_mat& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode) {
		GPB_PHASE_TIMER("laplace_predict");
		if (calc_mode) {// Calculate mode and Cholesky factor of B = (Id + Wsqrt * ZSigmaZt * Wsqrt) at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLGroupedRE(y_data, y_data_int, fixed_effects, SigmaI, has_vecchia_gp, B, D_inv, false, false, mll);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		const data_size_t dim_re_group = (data_size_t)SigmaI.cols();
		CHECK(SigmaI.cols() == SigmaI.rows());
		CHECK(Ztilde.cols() == dim_re_group);
		CHECK(Ztilde.rows() == pred_mean.size());
		if (calc_pred_var) {
			CHECK(Ztilde.rows() == pred_var.size());
		}
		const data_size_t dim_gp = has_vecchia_gp ? (data_size_t)B.rows() : 0;
		CHECK(dim_gp + dim_re_group == dim_mode_);
		if (has_vecchia_gp) {
			CHECK(dim_gp > 0);
			CHECK(Ztilde.rows() == Bpo.rows());
			CHECK(Bpo.cols() == dim_gp);
			pred_mean = Ztilde * mode_.segment(0, dim_re_group);
			if (VecchiaCondObsOnly) {
				pred_mean += -Bpo * mode_.segment(dim_re_group, dim_gp);
			}
			else {
				vec_t Bpo_mode = Bpo * mode_.segment(dim_re_group, dim_gp);
				pred_mean -= Bp.triangularView<Eigen::UpLoType::UnitLower>().solve(Bpo_mode);
			}
		}
		else {
			CHECK(dim_gp == 0);
			pred_mean = Ztilde * mode_;
			//pred_mean = Ztilde * (Sigma * (Zt * first_deriv_ll_));//equivalent version
		}
		if (calc_pred_cov || calc_pred_var) {
			if (use_variance_correction_for_prediction_) {
				Log::REFatal("The variance correction is not yet implemented when having multiple grouped random effects ");
			}
			if (matrix_inversion_method_ == "iterative") {
				if (calc_pred_var) {
					int n_pred = (int)pred_mean.size();
					vec_t pred_var_global = vec_t::Zero(n_pred);
					// 'A' maps the mode to the prediction points: for grouped random effects only, this is Z_po = Ztilde, and the
					//	predictive variances are diag(A * (SigmaI_plus_ZtWZ)^-1 * A^T). With an additional Vecchia-approximated GP,
					//	the predictions are A * b with A = [Z_po, -Bp^-1 * Bpo] and the (approximate) posterior
					//	b ~ N(mode, (SigmaI_plus_ZtWZ)^-1). The grouped random effects and the GP are correlated a posteriori,
					//	so the whole matrix A has to be used for the stochastic estimate; calculating the grouped and the GP block
					//	separately would omit their cross-covariance. Only Bp^-1 * Dp * Bp^-T is added separately below, since it
					//	is the conditional covariance of the Vecchia prediction and does not involve the posterior.
					//	A is not formed since Bp^-1 * Bpo is not sparse: products with A and A^T are calculated with triangular
					//	solves with Bp
					if (has_vecchia_gp) {
						CHECK(Bp.rows() == n_pred);
						CHECK(Bp.cols() == n_pred);
					}
					const sp_mat_t Ztilde_t = Ztilde.transpose();
					sp_mat_rm_t Bpo_rm;
					if (has_vecchia_gp) {
						Bpo_rm = sp_mat_rm_t(Bpo);
					}
					// A * b
					auto A_times = [&](const vec_t& b) -> vec_t {
						vec_t out = Ztilde * b.head(dim_re_group);
						if (has_vecchia_gp) {
							vec_t Bp_inv_Bpo_b = Bpo * b.tail(dim_gp);
							if (!VecchiaCondObsOnly) {
								TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, Bp_inv_Bpo_b, Bp_inv_Bpo_b, false);
							}
							out -= Bp_inv_Bpo_b;
						}
						return out;
					};
					// A^T * r
					auto A_t_times = [&](const vec_t& r) -> vec_t {
						vec_t out(dim_mode_);
						out.head(dim_re_group) = Ztilde_t * r;
						if (has_vecchia_gp) {
							vec_t Bp_inv_t_r = r;
							if (!VecchiaCondObsOnly) {
								TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, Bp_inv_t_r, Bp_inv_t_r, true);
							}
							out.tail(dim_gp) = Bpo.transpose() * Bp_inv_t_r;
							out.tail(dim_gp) *= -1.;
						}
						return out;
					};
					//Variance reduction with the preconditioner P = P_sqrt * P_sqrt^T, P_sqrt is lower triangular
					const sp_mat_rm_t* P_sqrt_rm = nullptr;
					vec_t varred_global, c_cov, c_var, varred_determ;
					if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
						varred_global = vec_t::Zero(n_pred);
						c_cov = vec_t::Zero(n_pred);
						c_var = vec_t::Zero(n_pred);
						P_sqrt_rm = (cg_preconditioner_type_ == "incomplete_cholesky") ? &L_SigmaI_plus_ZtWZ_rm_ : &P_SSOR_L_D_sqrt_inv_rm_;
						//Deterministic: diag(A P^(-1) A^T), i.e. the squared norms of the columns of P_sqrt^(-1) A^T, which are
						//	calculated one after another. Inverting P_sqrt explicitly would need one right-hand side per random
						//	effect instead of one per prediction point
						const sp_mat_t P_sqrt = sp_mat_t(*P_sqrt_rm);
						if (has_vecchia_gp) {
							CheckArgumentsCalcColumnRtLInvT(VecchiaCondObsOnly ? nullptr : &Bp, Bpo_rm, n_pred);
						}
						CalcColSquaredNormsLInvPRColumnwise(P_sqrt, Eigen::VectorXi(), n_pred, [&](int i, vec_t& column) {
							// column i of A^T: column i of Z_po^T and -Bpo^T * Bp^-T * e_i
							column.setZero();
							for (sp_mat_t::InnerIterator it(Ztilde_t, i); it; ++it) {
								column[it.row()] = it.value();
							}
							if (has_vecchia_gp) {
								vec_t column_gp;
								CalcColumnRtLInvT(VecchiaCondObsOnly ? nullptr : &Bp, Bpo_rm, i, column_gp);
								column.tail(dim_gp) = -column_gp;
							}
							}, varred_determ);
					}
					int num_threads;
#ifdef _OPENMP
					num_threads = omp_get_max_threads();
#else
					num_threads = 1;
#endif
					bool na_inf_flag_1 = false;
					std::vector<vec_t> pred_var_of_thread(num_threads), varred_of_thread(num_threads), c_cov_of_thread(num_threads), c_var_of_thread(num_threads);
#pragma omp parallel
					{
						int thread_nb;
#ifdef _OPENMP
						thread_nb = omp_get_thread_num();
#else
						thread_nb = 0;
#endif
						vec_t& pred_var_private = pred_var_of_thread[thread_nb];
						vec_t& varred_private = varred_of_thread[thread_nb];
						vec_t& c_cov_private = c_cov_of_thread[thread_nb];
						vec_t& c_var_private = c_var_of_thread[thread_nb];
						pred_var_private = vec_t::Zero(n_pred);
						//Variance reduction
						if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
							varred_private = vec_t::Zero(n_pred);
							c_cov_private = vec_t::Zero(n_pred);
							c_var_private = vec_t::Zero(n_pred);
						}
#pragma omp for schedule(static) reduction(||:na_inf_flag_1)
						for (int i = 0; i < nsim_var_pred_; ++i) {
							//RV - Rademacher
							RNG_t rng = RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
							std::uniform_real_distribution<double> udist(0.0, 1.0);
							vec_t rand_vec_init(n_pred);
							double u;
							for (int j = 0; j < n_pred; j++) {
								u = udist(rng);
								if (u > 0.5) {
									rand_vec_init(j) = 1.;
								}
								else {
									rand_vec_init(j) = -1.;
								}
							}
							//A^T RV
							vec_t Z_tilde_t_RV = A_t_times(rand_vec_init);
							//Part 2: (Sigma^(-1) + Z^T W Z)^(-1) Z_po^T RV
							vec_t MInv_Ztilde_t_RV(dim_mode_);
							bool has_NA_or_Inf = false;
							int num_cg_steps_dummy;
							CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, Z_tilde_t_RV, MInv_Ztilde_t_RV, has_NA_or_Inf,
								cg_max_num_it_, cg_delta_conv_pred_, true, ZERO_RHS_CG_THRESHOLD, true, cg_preconditioner_type_,
								L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
								cg_convergence_params_pred_);
							if (has_NA_or_Inf) {
								na_inf_flag_1 = true;
							}
							//Part 2: A (Sigma^(-1) + Z^T W Z)^(-1) A^T RV
							vec_t rand_vec_final = A_times(MInv_Ztilde_t_RV);
							vec_t pred_var_iter = rand_vec_final.cwiseProduct(rand_vec_init);
							pred_var_private += pred_var_iter;
							//Variance reduction
							if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
								//Stochastic: A P_sqrt^(-T) P_sqrt^(-1) A^T RV
								vec_t P_sqrt_inv_A_t_RV = P_sqrt_rm->triangularView<Eigen::Lower>().solve(Z_tilde_t_RV);
								vec_t P_sqrt_inv_t_P_sqrt_inv_A_t_RV = P_sqrt_rm->transpose().template triangularView<Eigen::Upper>().solve(P_sqrt_inv_A_t_RV);
								vec_t rand_vec_varred = A_times(P_sqrt_inv_t_P_sqrt_inv_A_t_RV);
								vec_t varred_iter = rand_vec_varred.cwiseProduct(rand_vec_init);
								varred_private += varred_iter;
								c_cov_private += varred_iter.cwiseProduct(pred_var_iter);
								c_var_private += varred_iter.cwiseProduct(varred_iter);
							}
						} //end for loop
					} //end #pragma omp parallel
					AddPartialSumsOfThreads(pred_var_of_thread, pred_var_global);
					//Variance reduction
					if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
						AddPartialSumsOfThreads(varred_of_thread, varred_global);
						AddPartialSumsOfThreads(c_cov_of_thread, c_cov);
						AddPartialSumsOfThreads(c_var_of_thread, c_var);
					}
					HandleNAOrInfCGSimulation(na_inf_flag_1, __func__);
					pred_var_global /= nsim_var_pred_;
					pred_var += pred_var_global;
					//Variance reduction
					if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
						varred_global /= nsim_var_pred_;
						c_cov /= nsim_var_pred_;
						c_var /= nsim_var_pred_;
						//optimal c
						c_cov -= varred_global.cwiseProduct(pred_var_global);
						c_var -= varred_global.cwiseProduct(varred_global);
						vec_t c_opt = c_cov.array() / c_var.array();
#pragma omp parallel for schedule(static)   
						for (int i = 0; i < c_opt.size(); ++i) {
							if (c_var.coeffRef(i) == 0) {
								c_opt[i] = 1;
							}
						}
						pred_var += c_opt.cwiseProduct(varred_determ - varred_global);
					}
					if (has_vecchia_gp) {
						// The posterior contribution of the GP is already contained in the estimate above, which uses the
						//	entire matrix A. What remains is the conditional covariance Bp^-1 * Dp * Bp^-T of the Vecchia
						//	prediction, which does not involve the posterior and is calculated exactly
						if (VecchiaCondObsOnly) {
							pred_var += Dp;
						}
						else {
							vec_t diag_Bp_inv_Dp_Bp_inv_t;
							CalcDiagLInvDLInvT(Bp, Dp, diag_Bp_inv_Dp_Bp_inv_t);
							pred_var += diag_Bp_inv_Dp_Bp_inv_t;
						}
					}//end has_vecchia_gp adding GP variance
				} //end calc_pred_var
				else if (calc_pred_cov) {
					if (has_vecchia_gp) {
						Log::REFatal("Predictive covariances are not implemented for grouped random effects and a Vecchia-approximated GP ");
					}
					int n_pred = (int)pred_mean.size();
					den_mat_t pred_cov_global = den_mat_t::Zero(n_pred, n_pred);
					vec_t SigmaI_diag_sqrt = SigmaI.diagonal().cwiseSqrt();
					// If W has negative values (observed Hessian), the predictive covariance is estimated as the difference of two
					//	sample covariances, see 'PredictLaplaceApproxVecchia()'
					const bool information_has_negative_values = HasNegativeValueInformationLogLik();
					sp_mat_rm_t Zt_W_sqrt_rm = sp_mat_rm_t((*Zt_) * information_ll_.cwiseMax(0.).cwiseSqrt().asDiagonal());
					sp_mat_rm_t Zt_W_neg_sqrt_rm;
					if (information_has_negative_values) {
						Zt_W_neg_sqrt_rm = sp_mat_rm_t((*Zt_) * (-information_ll_).cwiseMax(0.).cwiseSqrt().asDiagonal());
					}
					int num_threads;
#ifdef _OPENMP
					num_threads = omp_get_max_threads();
#else
					num_threads = 1;
#endif
					bool na_inf_flag_3 = false;
					// If W has negative values, the simulated vectors are stored, see 'CovarianceEstimateDifferenceProjectedOnPSD()'
					den_mat_t sim_pred_cov_pos, sim_pred_cov_neg;
					if (information_has_negative_values) {
						sim_pred_cov_pos.resize(n_pred, nsim_var_pred_);
						sim_pred_cov_neg.resize(n_pred, nsim_var_pred_);
					}
					// Otherwise, they are stored in batches of 16 vectors per thread, see 'PredictLaplaceApproxFSVA()'
					int batch_size = nsim_var_pred_;
					den_mat_t sim_pred_cov_batch;
					if (!information_has_negative_values) {
						batch_size = 16 * num_threads;
						sim_pred_cov_batch.resize(n_pred, std::min(batch_size, nsim_var_pred_));
					}
#pragma omp parallel
					{
						for (int batch_start = 0; batch_start < nsim_var_pred_; batch_start += batch_size) {
							const int batch_end = std::min(batch_start + batch_size, nsim_var_pred_);
#pragma omp for schedule(static) reduction(||:na_inf_flag_3)
							for (int i = batch_start; i < batch_end; ++i) {
								//z_i ~ N(0,I)
								RNG_t rng = RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
								std::normal_distribution<double> ndist(0.0, 1.0);
								vec_t rand_vec_pred_I_1(dim_mode_), rand_vec_pred_I_2(num_data_);
								for (int j = 0; j < dim_mode_; j++) {
									rand_vec_pred_I_1(j) = ndist(rng);
								}
								for (int j = 0; j < num_data_; j++) {
									rand_vec_pred_I_2(j) = ndist(rng);
								}
								//z_i ~ N(0,(Sigma^(-1) + Z^T W Z))
								vec_t rand_vec_pred_SigmaI_plus_ZtWZ = SigmaI_diag_sqrt.asDiagonal() * rand_vec_pred_I_1 + Zt_W_sqrt_rm * rand_vec_pred_I_2;
								vec_t rand_vec_pred_SigmaI_plus_ZtWZ_inv(dim_mode_);
								//z_i ~ N(0,(Sigma^(-1) + Z^T W Z)^(-1))
								bool has_NA_or_Inf = false;
								int num_cg_steps_dummy;
								CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rand_vec_pred_SigmaI_plus_ZtWZ, rand_vec_pred_SigmaI_plus_ZtWZ_inv, has_NA_or_Inf, cg_max_num_it_, cg_delta_conv_pred_,
									true, ZERO_RHS_CG_THRESHOLD, true, cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
									cg_convergence_params_pred_);
								if (has_NA_or_Inf) {
									na_inf_flag_3 = true;
								}
								//z_i ~ N(0, Z_p (Sigma^(-1) + Z^T W Z)^(-1) Z_p^T)
								vec_t rand_vec_pred = Ztilde * rand_vec_pred_SigmaI_plus_ZtWZ_inv;
								if (information_has_negative_values) {
									sim_pred_cov_pos.col(i) = rand_vec_pred;
								}
								else {
									sim_pred_cov_batch.col(i - batch_start) = rand_vec_pred;
								}
								if (information_has_negative_values) {
									//z_i ~ N(0, Z_p (Sigma^(-1) + Z^T W Z)^(-1) Z^T W_- Z (Sigma^(-1) + Z^T W Z)^(-1) Z_p^T)
									for (int j = 0; j < num_data_; j++) {
										rand_vec_pred_I_2(j) = ndist(rng);
									}
									vec_t rand_vec_pred_W_neg = Zt_W_neg_sqrt_rm * rand_vec_pred_I_2;
									CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rand_vec_pred_W_neg, rand_vec_pred_SigmaI_plus_ZtWZ_inv, has_NA_or_Inf, cg_max_num_it_, cg_delta_conv_pred_,
										true, ZERO_RHS_CG_THRESHOLD, true, cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
										cg_convergence_params_pred_);
									if (has_NA_or_Inf) {
										na_inf_flag_3 = true;
									}
									sim_pred_cov_neg.col(i) = Ztilde * rand_vec_pred_SigmaI_plus_ZtWZ_inv;
								}
							} //end for loop
							if (!information_has_negative_values) {
								AddOuterProductsInParallelRegion(sim_pred_cov_batch, batch_end - batch_start, pred_cov_global);
							}
						}//end loop over batches
					} //end #pragma omp parallel
					HandleNAOrInfCGSimulation(na_inf_flag_3, __func__);
					if (na_inf_flag_3) { Log::REFatal("There was Nan or Inf value generated in the Conjugate Gradient Method!"); }
					if (information_has_negative_values) {
						CovarianceEstimateDifferenceProjectedOnPSD(sim_pred_cov_pos, sim_pred_cov_neg, pred_cov_global, "PredictLaplaceApproxGroupedRE");
					}
					else {
						pred_cov_global /= nsim_var_pred_;
					}
					T_mat pred_cov_T_mat;
					ConvertTo_T_mat_FromDense<T_mat>(pred_cov_global, pred_cov_T_mat);
					pred_cov -= (T_mat)(Ztilde * Sigma * Ztilde.transpose()); //TODO: create and call AddPredCovMatrices only for new groups and remove this line.
					pred_cov += pred_cov_T_mat;
				} //end calc_pred_cov
			}
			else if (matrix_inversion_method_ == "cholesky") { //begin cholesky
				if (has_vecchia_gp) {
					if (calc_pred_cov) {
						Log::REFatal("Predictive covariances are not implemented for grouped random effects and a Vecchia-approximated GP ");
						// Note: the code below is correct, but the corresponding code in re_model_template would have to be changed to add only uconditional covariancs
						//		for new groups and not for all groups (see re_comp->AddPredCovMatrices)
					}
					// With an additional Vecchia-approximated GP, the predictions are A * b with A = [Z_po, -Bp^-1 * Bpo],
					//	Z_po = Ztilde, and the (approximate) posterior b = (b_group, b_gp) ~ N(mode, (SigmaI_plus_ZtWZ)^-1).
					//	The predictive covariance is therefore
					//	A * (SigmaI_plus_ZtWZ)^-1 * A^T + Bp^-1 * Dp * Bp^-T. The grouped random effects and the GP are
					//	correlated a posteriori, i.e. their contributions cannot be calculated separately, and the triangular
					//	solve has to be applied to the entire matrix A^T of dimension dim_mode_ x number of prediction points.
					//	Bp^-1 is not formed since it is not sparse: for the predictive variances, the columns of A^T are calculated
					//	one after another with triangular solves and are not stored
					const int num_pred = (int)pred_mean.size();
					const sp_mat_t Ztilde_T = Ztilde.transpose();
					const sp_mat_rm_t Bpo_rm = sp_mat_rm_t(Bpo);
					if (calc_pred_cov) {
						sp_mat_t Bpo_T_Bp_inv_T; //Bpo_T_Bp_inv_T = Bpo^T * Bp^-T
						if (VecchiaCondObsOnly) {
							Bpo_T_Bp_inv_T = Bpo.transpose();//Bp = Id
						}
						else {
							sp_mat_t Bp_inv_Bpo;
							TriangularSolve<sp_mat_t, sp_mat_t, sp_mat_t>(Bp, Bpo, Bp_inv_Bpo, false);
							Bpo_T_Bp_inv_T = Bp_inv_Bpo.transpose();
						}
						sp_mat_t A_T(dim_mode_, num_pred);
						std::vector<Triplet_t> triplets;
						triplets.reserve((size_t)(Ztilde_T.nonZeros() + Bpo_T_Bp_inv_T.nonZeros()));
						for (int k = 0; k < Ztilde_T.outerSize(); ++k) {
							for (sp_mat_t::InnerIterator it(Ztilde_T, k); it; ++it) {
								triplets.emplace_back((int)it.row(), (int)it.col(), it.value());
							}
						}
						for (int k = 0; k < Bpo_T_Bp_inv_T.outerSize(); ++k) {
							for (sp_mat_t::InnerIterator it(Bpo_T_Bp_inv_T, k); it; ++it) {
								triplets.emplace_back((int)it.row() + (int)dim_re_group, (int)it.col(), -it.value());
							}
						}
						A_T.setFromTriplets(triplets.begin(), triplets.end());
						Bpo_T_Bp_inv_T.resize(0, 0);
						TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, A_T, A_T, false);
						pred_cov += (T_mat)(A_T.transpose() * A_T);
						if (VecchiaCondObsOnly) {
							pred_cov.diagonal().array() += Dp.array();
						}
						else {
							den_mat_t Bp_inv_Dp_Bp_inv_t;
							CalcLInvDLInvT(Bp, Dp, Bp_inv_Dp_Bp_inv_t);
							T_mat Bp_inv_Dp_Bp_inv_t_T_mat;
							ConvertTo_T_mat_FromDense<T_mat>(Bp_inv_Dp_Bp_inv_t, Bp_inv_Dp_Bp_inv_t_T_mat);
							pred_cov += Bp_inv_Dp_Bp_inv_t_T_mat;
						}
					}//end calc_pred_cov
					if (calc_pred_var) {
						// Squared norms of the columns of L^-1 * P * A^T for the Cholesky factorization L L^T = P * SigmaI_plus_ZtWZ * P^T,
						//	i.e. the diagonal of A * (SigmaI_plus_ZtWZ)^-1 * A^T
						vec_t norms;
						CheckArgumentsCalcColumnRtLInvT(VecchiaCondObsOnly ? nullptr : &Bp, Bpo_rm, num_pred);
						CalcColSquaredNormsLInvPRColumnwise(chol_fact_SigmaI_plus_ZtWZ_grouped_.CholFactMatrix(),
							chol_fact_SigmaI_plus_ZtWZ_grouped_.permutationP().indices(), num_pred, [&](int i, vec_t& column) {
								column.setZero();
								for (sp_mat_t::InnerIterator it(Ztilde_T, i); it; ++it) {
									column[it.row()] = it.value();
								}
								vec_t column_gp;
								CalcColumnRtLInvT(VecchiaCondObsOnly ? nullptr : &Bp, Bpo_rm, i, column_gp);
								column.tail(dim_gp) = -column_gp;
							}, norms);
						pred_var += norms;
						if (VecchiaCondObsOnly) {
							pred_var += Dp;
						}
						else {
							vec_t diag_Bp_inv_Dp_Bp_inv_t;
							CalcDiagLInvDLInvT(Bp, Dp, diag_Bp_inv_Dp_Bp_inv_t);
							pred_var += diag_Bp_inv_Dp_Bp_inv_t;
						}
					}//end calc_pred_var
				}//end has_vecchia_gp
				else {//!has_vecchia_gp
					//VERSION 1: pred_cov = Z_po * Σ * Z_po^T + Z_pp * Σ_p * Z_pp^T - Z_po * Σ * Z_po^T * (SigmaI_plus_ZtWZ)^-1 * Z * Σ * Z_po^T, Z_po = Ztilde
					// This VERSION 1 seems slightly faster than VERSION 2 below for predictive covariances (two randomly crossed REs, m = 1000, n = 10 * m) (24.02.2026)
					if (calc_pred_cov) {
						sp_mat_t SigmaI_plus_ZtWZ_I(dim_re_group, dim_re_group);
						SigmaI_plus_ZtWZ_I.setIdentity();
						TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, SigmaI_plus_ZtWZ_I, SigmaI_plus_ZtWZ_I, false);
						TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, SigmaI_plus_ZtWZ_I, SigmaI_plus_ZtWZ_I, true);
						sp_mat_t Sigma_Zt_W_Z_SigmaI_plus_ZtWZ_I = (Sigma * ((*Zt_) * information_ll_.asDiagonal() * (*Zt_).transpose())) * SigmaI_plus_ZtWZ_I;
						pred_cov -= (T_mat)(Ztilde * Sigma_Zt_W_Z_SigmaI_plus_ZtWZ_I * Ztilde.transpose());
					}
					if (calc_pred_var) {
						// Sigma * Z^T W Z * (SigmaI_plus_ZtWZ)^-1 = Sigma - (SigmaI_plus_ZtWZ)^-1, i.e. only the entries of (SigmaI_plus_ZtWZ)^-1 for
						//	the pairs of random effects in the rows of Ztilde are needed. Most of them are on the sparsity pattern of the
						//	Cholesky factor (selected inversion), the remaining ones are calculated with solves
						const SparseInverseEntries SigmaI_plus_ZtWZ_inv_entries(chol_fact_SigmaI_plus_ZtWZ_grouped_.CholFactMatrix(),
							chol_fact_SigmaI_plus_ZtWZ_grouped_.permutationP().indices());
						const vec_t diag_Ztilde_SigmaI_plus_ZtWZ_inv_Ztilde_t = SigmaI_plus_ZtWZ_inv_entries.DiagZAinvZt(sp_mat_t(Ztilde.transpose()));
						const vec_t diag_Ztilde_Sigma_Ztilde_t = (Ztilde * Sigma).cwiseProduct(Ztilde) * vec_t::Ones(Ztilde.cols());
						pred_var -= diag_Ztilde_Sigma_Ztilde_t - diag_Ztilde_SigmaI_plus_ZtWZ_inv_Ztilde_t;
					}
					//					//VERSION 2: pred_cov = Z_pp * Σ_p * Z_pp^T + Z_po * (SigmaI_plus_ZtWZ)^-1 * Z_po^T, Z_po = Ztilde
					//					//sp_mat_t SigmaI_plus_ZtWZ_I_Ztilde(dim_mode_, dim_re_group);
					//					sp_mat_t SigmaI_plus_ZtWZ_Isqrt_Ztilde = Ztilde.transpose();
					//					TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, SigmaI_plus_ZtWZ_Isqrt_Ztilde, SigmaI_plus_ZtWZ_Isqrt_Ztilde, false);
					//					if (calc_pred_cov) {
					//						pred_cov += (T_mat)(SigmaI_plus_ZtWZ_Isqrt_Ztilde.transpose() * SigmaI_plus_ZtWZ_Isqrt_Ztilde);
					//					}
					//					if (calc_pred_var) {
					//#pragma omp parallel for schedule(static)
					//						for (int i = 0; i < (int)pred_mean.size(); ++i) {
					//							pred_var[i] += (SigmaI_plus_ZtWZ_Isqrt_Ztilde.col(i)).dot(SigmaI_plus_ZtWZ_Isqrt_Ztilde.col(i));
					//						}
					//					}
										//Old code for VERSION 1(not used anymore)
						//              // calculate Maux = L\(Z^T * information_ll_.asDiagonal() * Cross_Cov^T)
						//              sp_mat_t Cross_Cov = Ztilde * Sigma * (*Zt_);
						//              sp_mat_t Maux = (*Zt_) * information_ll_.asDiagonal() * Cross_Cov.transpose();
						//              TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, Maux, Maux, false);
						//              if (calc_pred_cov) {
						//                  pred_cov += (T_mat)(Maux.transpose() * Maux);
						//                  pred_cov -= (T_mat)(Cross_Cov * information_ll_.asDiagonal() * Cross_Cov.transpose());
						//              }
						//              if (calc_pred_var) {
						//                  sp_mat_t Maux3 = Cross_Cov.cwiseProduct(Cross_Cov * information_ll_.asDiagonal());
						//                  Maux = Maux.cwiseProduct(Maux);
						//#pragma omp parallel for schedule(static)
						//                  for (int i = 0; i < (int)pred_mean.size(); ++i) {
						//                      pred_var[i] += Maux.col(i).sum() - Maux3.row(i).sum();
						//                  }
						//              }
				}//end !has_vecchia_gp			
			} //end cholesky
		}//end calc_pred_cov || calc_pred_var
	}//end PredictLaplaceApproxGroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const double sigma2,
		const data_size_t* const random_effects_indices_of_pred,
		const data_size_t num_data_pred,
		const T_mat& Cross_Cov,
		vec_t& pred_mean,
		T_mat& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode) {
		GPB_PHASE_TIMER("laplace_predict");
		if (calc_mode) {// Calculate mode and Cholesky factor of B = (Id + Wsqrt * ZSigmaZt * Wsqrt) at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale(y_data, y_data_int, fixed_effects, sigma2, mll);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		pred_mean = vec_t::Zero(num_data_pred);
		if (!iid_model_) {
#pragma omp parallel for schedule(static)
			for (int i = 0; i < (int)pred_mean.size(); ++i) {
				if (random_effects_indices_of_pred[i] >= 0) {
					pred_mean[i] = mode_[random_effects_indices_of_pred[i]];
				}
			}
			if (calc_pred_cov || calc_pred_var) {
				if (use_variance_correction_for_prediction_) {
					diag_information_variance_correction_for_prediction_ = true;
					vec_t location_par(dim_location_par_);//location parameter = mode of random effects + fixed effects (+ possibly additional fixed-effects-only blocks)
					double* location_par_ptr_dummy;//not used
					UpdateLocationParNewMode(mode_, fixed_effects, location_par, &location_par_ptr_dummy);
					CalcInformationLogLik(y_data, y_data_int, location_par.data(), true);
					diag_SigmaI_plus_ZtWZ_ = (information_ll_.array() + 1. / sigma2).matrix();
					diag_information_variance_correction_for_prediction_ = false;
				}
				vec_t minus_diag_Sigma_plus_ZtWZI_inv(dim_mode_);
				minus_diag_Sigma_plus_ZtWZI_inv.array() = 1. / diag_SigmaI_plus_ZtWZ_.array();
				minus_diag_Sigma_plus_ZtWZI_inv.array() /= sigma2;
				minus_diag_Sigma_plus_ZtWZI_inv.array() -= 1.;
				minus_diag_Sigma_plus_ZtWZI_inv.array() /= sigma2;
				if (calc_pred_cov) {
					T_mat Maux = Cross_Cov * minus_diag_Sigma_plus_ZtWZI_inv.asDiagonal() * Cross_Cov.transpose();
					pred_cov += Maux;
				}
				if (calc_pred_var) {
					double sigma4 = sigma2 * sigma2;
#pragma omp parallel for schedule(static)
					for (int i = 0; i < (int)pred_mean.size(); ++i) {
						if (random_effects_indices_of_pred[i] >= 0) {
							pred_var[i] += sigma4 * minus_diag_Sigma_plus_ZtWZI_inv[random_effects_indices_of_pred[i]];
						}
					}
				}
			}//end calc_pred_cov || calc_pred_var
		}//end !iid_model_)
	}//end PredictLaplaceApproxOnlyOneGroupedRECalculationsOnREScale

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxFSVA(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const sp_mat_t& B,
		const sp_mat_t& D_inv,
		const sp_mat_t& Bpo,
		sp_mat_t& Bp,
		const vec_t& Dp,
		const std::shared_ptr<den_mat_t> sigma_ip,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
		const den_mat_t& sigma_woodbury,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t& chol_ip_cross_cov,
		const den_mat_t& chol_ip_cross_cov_preconditioner,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const den_mat_t& cross_cov_pred_ip,
		const den_mat_t& Bt_D_inv_B_cross_cov,
		const den_mat_t& D_inv_B_cross_cov,
		bool sample_posterior,
		int num_post_samples,
		den_mat_t& post_samples_id,
		int base_seed,
		uint64_t& run_id,
		vec_t& pred_mean,
		den_mat_t& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode,
		bool CondObsOnly,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_predict");
		const den_mat_t* cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
		if (calc_mode) {// Calculate mode and Cholesky factor of Sigma^-1 + W at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLFSVA(y_data, y_data_int, fixed_effects, *sigma_ip, chol_fact_sigma_ip,
				chol_fact_sigma_woodbury, chol_ip_cross_cov, re_comps_cross_cov_cluster_i, sigma_woodbury, B, D_inv, Bt_D_inv_B_cross_cov,
				D_inv_B_cross_cov, false, false, mll, re_comps_ip_preconditioner_cluster_i, re_comps_cross_cov_preconditioner_cluster_i,
				chol_ip_cross_cov_preconditioner, chol_fact_sigma_ip_preconditioner, GPU_use);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		// Compute predictive mean
		den_mat_t sigma_ip_stable = *sigma_ip;
		sigma_ip_stable.diagonal().array() *= JITTER_MULT_IP_FITC_FSA;
		CHECK(mode_has_been_calculated_);
		int num_pred = (int)Bp.cols();
		CHECK((int)Dp.size() == num_pred);
		sp_mat_t Bt_D_inv = B.transpose() * D_inv;
		vec_t sigma_inv_mode = mode_ - (*cross_cov) * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * mode_);
		if (CondObsOnly) {
			pred_mean = -Bpo * sigma_inv_mode;
		}
		else {
			vec_t Bpo_mode = Bpo * sigma_inv_mode;
			pred_mean = -Bp.triangularView<Eigen::UpLoType::UnitLower>().solve(Bpo_mode);
		}
		pred_mean += cross_cov_pred_ip * chol_fact_sigma_ip.solve(Bt_D_inv_B_cross_cov.transpose() * sigma_inv_mode);
		// Compute predictive (co-)variances
		if (calc_pred_cov || calc_pred_var || sample_posterior) {
			if (use_variance_correction_for_prediction_) {
				Log::REFatal("PredictLaplaceApproxFSVA: The variance correction is not yet implemented ");
			}
			den_mat_t chol_ip_cross_cov_pred;
			den_mat_t sigma_ip_inv_sigma_cross_cov_pred = chol_fact_sigma_ip.solve(cross_cov_pred_ip.transpose());
			//TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_ip,
			//	cross_cov_pred_ip.transpose(), chol_ip_cross_cov_pred, false);
			GPBoost::solve_lower_triangular(chol_fact_sigma_ip, cross_cov_pred_ip.transpose(), chol_ip_cross_cov_pred, GPU_use);
			sp_mat_rm_t Bpo_rm = sp_mat_rm_t(Bpo);
			//Version Simulation
			if (matrix_inversion_method_ == "iterative") {
				if (!sample_posterior) {
					num_post_samples = 0;
				}
				int num_sim_var_pred = nsim_var_pred_;
				if (!calc_pred_cov && !calc_pred_var) {
					num_sim_var_pred = 0;
				}
				den_mat_t cross_cov_PP_Vecchia = chol_ip_cross_cov_pred.transpose() * (chol_ip_cross_cov * Bt_D_inv_B_cross_cov);
				den_mat_t cross_cov_pred_obs_pred_inv;
				den_mat_t B_po_cross_cov(pred_mean.size(), (*cross_cov).cols());
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < (*cross_cov).cols(); ++i) {
					B_po_cross_cov.col(i) = Bpo_rm * (*cross_cov).col(i);
				}
				den_mat_t cross_cov_PP_Vecchia_woodbury = chol_fact_sigma_woodbury.solve(cross_cov_PP_Vecchia.transpose());
				// Products with Bp^-1, which is not sparse, are calculated with triangular solves
				if (calc_pred_cov) {
					pred_cov = den_mat_t::Zero(num_pred, num_pred);
				}
				vec_t pred_var_prec;
				vec_t pred_var_prec_sq;
				vec_t pred_var_prec_diff;
				vec_t pred_var_prec_prod;
				if (calc_pred_var) {
					pred_var = vec_t::Zero(num_pred);
					pred_var_prec = vec_t::Zero(num_pred);
					pred_var_prec_sq = vec_t::Zero(num_pred);
					pred_var_prec_diff = vec_t::Zero(num_pred);
					pred_var_prec_prod = vec_t::Zero(num_pred);
				}
				// If W has negative values (observed Hessian), the predictive (co-)variances are estimated as the difference of two
				//	sample (co-)variances, see 'PredictLaplaceApproxVecchia()'
				const bool information_has_negative_values = HasNegativeValueInformationLogLik();
				if (information_has_negative_values) {
					if (PreconditionerRequiresPositiveInformation()) {
						Log::REFatal("PredictLaplaceApproxFSVA: %s", MessageNegativeInformationPreconditioner().c_str());
					}
					if (num_post_samples > 0) {
						Log::REFatal("PredictLaplaceApproxFSVA: Negative values found in the (diagonal) Hessian of the negative log-likelihood. "
							"Posterior samples cannot be generated with 'iterative' methods in this case ");
					}
				}
				if (PreconditionerRequiresPositiveInformation() && HasZeroValueInformationLogLik()) {
					Log::REFatal("PredictLaplaceApproxFSVA: 0's found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
						"Predictive variance calculations with the '%s' preconditioner require W to be invertible. Try using the 'vifdu' preconditioner ", cg_preconditioner_type_.c_str());
				}
				const den_mat_t* cross_cov_preconditioner;
				int64_t cross_cov_preconditioner_version = -1;
				vec_t information_ll_inv;
				information_ll_inv.resize(dim_mode_);
				information_ll_inv.array() = information_ll_.array().inverse();
				if (cg_preconditioner_type_ == "fitc") {
					cross_cov_preconditioner = re_comps_cross_cov_preconditioner_cluster_i[0]->GetSigmaPtr();
					cross_cov_preconditioner_version = re_comps_cross_cov_preconditioner_cluster_i[0]->SigmaVersion();
				}
				else {
					cross_cov_preconditioner = nullptr;
				}
				vec_t W_diag_sqrt = information_ll_.cwiseMax(0.).cwiseSqrt();
				vec_t W_neg_diag_sqrt;
				if (information_has_negative_values) {
					W_neg_diag_sqrt = (-information_ll_).cwiseMax(0.).cwiseSqrt();
				}
				sp_mat_rm_t B_t_D_inv_sqrt_rm = B_rm_.transpose() * D_inv_rm_.cwiseSqrt();
				if (CondObsOnly) {
					cross_cov_pred_obs_pred_inv = B_po_cross_cov;
				}
				else {
					TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, B_po_cross_cov, cross_cov_pred_obs_pred_inv, false);
				}
				den_mat_t cross_cov_pred_obs_pred_inv_woodbury = chol_fact_sigma_woodbury.solve(cross_cov_pred_obs_pred_inv.transpose());

				vec_t W_D_inv, W_D_inv_inv, information_ll_inv_pluss_Diag_I_I;
				den_mat_t chol_wood_diagonal_cross_cov;
				// Implementation for Bekas approach
				/*vec_t pred_var_prec_ex;
				if (calc_pred_var) {
					information_ll_inv_pluss_Diag_I_I.resize(dim_mode_);
					den_mat_t woodbury_mat;
					if (cg_preconditioner_type_ == "fitc") {
						vec_t diagonal_approx_inv_preconditioner_vecchia = (diagonal_approx_inv_preconditioner_.cwiseInverse() - information_ll_inv).cwiseInverse();
						information_ll_inv_pluss_Diag_I_I.array() = (diagonal_approx_inv_preconditioner_vecchia + information_ll_).array().inverse();
						den_mat_t diagonal_with_cross_cov_preconditioner = diagonal_approx_inv_preconditioner_vecchia.asDiagonal() * (*cross_cov_preconditioner);
						den_mat_t diagonal_cross_cov_preconditioner = information_ll_inv_pluss_Diag_I_I.asDiagonal() * diagonal_with_cross_cov_preconditioner;
						den_mat_t sigma_ip_preconditioner = *(re_comps_ip_preconditioner_cluster_i[0]->GetZSigmaZt());

						den_mat_t sigma_woodbury_preconditioner = sigma_ip_preconditioner +
							((*cross_cov_preconditioner).transpose() * diagonal_approx_inv_preconditioner_vecchia.asDiagonal()) * (*cross_cov_preconditioner);
						woodbury_mat = sigma_woodbury_preconditioner - diagonal_with_cross_cov_preconditioner.transpose() * diagonal_cross_cov_preconditioner;
						chol_den_mat_t chol_fact_woodbury_mat;
						chol_fact_woodbury_mat.compute(woodbury_mat);
						CheckCholeskyFactorization(chol_fact_woodbury_mat, "Laplace prediction Woodbury matrix");
						chol_wood_diagonal_cross_cov.resize((*cross_cov_preconditioner).cols(), dim_mode_);
						TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_woodbury_mat, diagonal_cross_cov_preconditioner.transpose(), chol_wood_diagonal_cross_cov, false);
					}
					else {
						W_D_inv = (information_ll_ + D_inv_rm_.diagonal());
						W_D_inv_inv = W_D_inv.cwiseInverse();
						information_ll_inv_pluss_Diag_I_I = W_D_inv_inv;
						chol_wood_diagonal_cross_cov.resize((*cross_cov).cols(), dim_mode_);
						den_mat_t B_invt_cross_cov = B_rm_.triangularView<Eigen::UpLoType::UnitLower>().solve((((*cross_cov).transpose() * B_t_D_inv_rm_) * W_D_inv_inv.asDiagonal()).transpose());
						den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov = W_D_inv_inv.cwiseSqrt().asDiagonal() * D_inv_B_cross_cov_;
						den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
						CalcAtDA(B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov, nullptr, B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram);
						sigma_woodbury_woodbury_ = sigma_woodbury - B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
						chol_fact_sigma_woodbury_woodbury_.compute(sigma_woodbury_woodbury_);
						CheckCholeskyFactorization(chol_fact_sigma_woodbury_woodbury_, "Laplace prediction VIF Woodbury matrix");
						TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_woodbury_, B_invt_cross_cov.transpose(), chol_wood_diagonal_cross_cov, false);
					}
					den_mat_t Bt_D_inv_B_cross_cov_T_WI = Bt_D_inv_B_cross_cov.transpose() * information_ll_inv_pluss_Diag_I_I.asDiagonal();
					den_mat_t Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov = Bt_D_inv_B_cross_cov_T_WI * Bt_D_inv_B_cross_cov;
					den_mat_t Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T = Bt_D_inv_B_cross_cov_T_WI * Bp_inv_Bpo_rm.transpose();
					den_mat_t Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * cross_cov_pred_obs_pred_inv_woodbury;
					den_mat_t Bt_D_inv_B_cross_cov_T_WI_sigma_ip_inv_sigma_cross_cov_pred = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * sigma_ip_inv_sigma_cross_cov_pred;
					den_mat_t Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * cross_cov_PP_Vecchia_woodbury;
					pred_var_prec_ex = vec_t::Zero(num_pred);
					den_mat_t Bp_inv_Bpo_wood_T = (Bp_inv_Bpo_rm * information_ll_inv_pluss_Diag_I_I.cwiseSqrt().asDiagonal()).transpose();
#pragma omp parallel for schedule(static)
					for (int i = 0; i < num_pred; ++i) {
						pred_var_prec_ex[i] += sigma_ip_inv_sigma_cross_cov_pred.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_sigma_ip_inv_sigma_cross_cov_pred.col(i) -
							2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury.col(i) - 2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i) +
							2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i)) +
							cross_cov_PP_Vecchia_woodbury.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury.col(i) -
								2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i) +
								2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i)) +
							cross_cov_pred_obs_pred_inv_woodbury.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i)) -
							2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i).dot(cross_cov_pred_obs_pred_inv_woodbury.col(i)) +
							Bp_inv_Bpo_wood_T.col(i).array().square().sum();
					}
					Bt_D_inv_B_cross_cov_T_WI = (Bt_D_inv_B_cross_cov.transpose() * chol_wood_diagonal_cross_cov.transpose()) * chol_wood_diagonal_cross_cov;
					Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov = Bt_D_inv_B_cross_cov_T_WI * Bt_D_inv_B_cross_cov;
					Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T = Bt_D_inv_B_cross_cov_T_WI * Bp_inv_Bpo_rm.transpose();
					Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * cross_cov_pred_obs_pred_inv_woodbury;
					Bt_D_inv_B_cross_cov_T_WI_sigma_ip_inv_sigma_cross_cov_pred = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * sigma_ip_inv_sigma_cross_cov_pred;
					Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury = Bt_D_inv_B_cross_cov_T_WI_Bt_D_inv_B_cross_cov * cross_cov_PP_Vecchia_woodbury;
					Bp_inv_Bpo_wood_T = (Bp_inv_Bpo_rm * chol_wood_diagonal_cross_cov.transpose()).transpose();
#pragma omp parallel for schedule(static)
					for (int i = 0; i < num_pred; ++i) {
						pred_var_prec_ex[i] += sigma_ip_inv_sigma_cross_cov_pred.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_sigma_ip_inv_sigma_cross_cov_pred.col(i) -
							2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury.col(i) - 2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i) +
							2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i)) +
							cross_cov_PP_Vecchia_woodbury.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_cross_cov_PP_Vecchia_woodbury.col(i) -
								2 * Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i) +
								2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i)) +
							cross_cov_pred_obs_pred_inv_woodbury.col(i).dot(Bt_D_inv_B_cross_cov_T_WI_cross_cov_pred_obs_pred_inv_woodbury.col(i)) -
							2 * Bt_D_inv_B_cross_cov_T_WI_Bp_inv_Bpo_rm_T.col(i).dot(cross_cov_pred_obs_pred_inv_woodbury.col(i)) +
							Bp_inv_Bpo_wood_T.col(i).array().square().sum();
					}
				}*/
				// Hoisted out of the stochastic prediction-variance sampling loop below: the VIF Woodbury factorization
				// used by the 'vifdu'/'none' preconditioner is identical for every sample. Computing it inside the
				// parallel loop wrote to the shared members W_D_inv(_inv)/sigma_woodbury_woodbury_/
				// chol_fact_sigma_woodbury_woodbury_ from all threads (a data race that intermittently corrupted the
				// factorization -> Cholesky failure/segfault) and called the non-thread-safe Log::REFatal().
				if ((cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") && std::max(num_sim_var_pred, num_post_samples) > 0) {
					W_D_inv = (InformationForPreconditioner() + D_inv_rm_.diagonal());
					W_D_inv_inv = W_D_inv.cwiseInverse();
					den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov = W_D_inv_inv.cwiseSqrt().asDiagonal() * D_inv_B_cross_cov_;
					den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
					CalcAtDA(B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov, nullptr, B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram);
					sigma_woodbury_woodbury_ = sigma_woodbury - B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
					chol_fact_sigma_woodbury_woodbury_.compute(sigma_woodbury_woodbury_);
					CheckCholeskyFactorization(chol_fact_sigma_woodbury_woodbury_, "Laplace prediction VIF Woodbury matrix");
				}
				int num_threads;
#ifdef _OPENMP
				num_threads = omp_get_max_threads();
#else
				num_threads = 1;
#endif
				bool na_inf_flag_4 = false;
				// If W has negative values, the simulated vectors are stored for the predictive covariance matrix, see
				//	'CovarianceEstimateDifferenceProjectedOnPSD()'
				const bool store_sim_pred_cov = calc_pred_cov && information_has_negative_values;
				den_mat_t sim_pred_cov_pos, sim_pred_cov_neg;
				if (store_sim_pred_cov) {
					sim_pred_cov_pos.resize(num_pred, num_sim_var_pred);
					sim_pred_cov_neg.resize(num_pred, num_sim_var_pred);
				}
				// The first num_sim_var_pred simulated vectors are used for the predictive covariance matrix and the predictive
				//	variances, and the following num_post_samples vectors are posterior samples. On the CPU, the vectors are simulated
				//	in batches of 16 vectors per thread, and the vectors of a batch are assigned to the threads in turn
				//	(schedule(static, 1)); on the GPU, the systems of a batch of NumColumnsCGVIFLaplaceGPU() vectors are solved together.
				//	Every vector has its own random number generator, so that the vectors do not depend on the number of threads.
				//	For the (co-)variances, it depends on the seed of the model and the index of the vector, so that repeated
				//	predictions give the same result, independently of whether posterior samples are requested. For a posterior
				//	sample, it depends on the seed of the model, the index of the sample, and a counter that the model advances with
				//	every use, so that every call and every cluster draws new samples.
				//	For the covariance matrix, the vectors of a batch are stored, and the sum of their outer products is updated after
				//	each batch with a matrix product. This needs one dense num_pred x num_pred matrix instead of one per thread, and
				//	it does not depend on the order in which the threads finish. 'Predict()' limits num_sim such that the ends of
				//	the batches cannot overflow
				const int num_sim = num_sim_var_pred + num_post_samples;
				const bool sum_sim_pred_cov_in_batches = calc_pred_cov && !store_sim_pred_cov;
				den_mat_t sim_pred_cov_batch;
				// The sums of the squares of the threads are allocated at their first vector, so that threads without vectors
				//	need no memory ('AddPartialSumsOfThreads()' skips empty sums)
				std::vector<vec_t> pred_var_of_thread(num_threads);
				// Simulates z_i ~ N(0, Sigma^-1 + W) of simulation i and, if W has negative values, z_2 ~ N(0, W_-) with the following
				//	draws of the random number generator of the simulation
				auto simulate_rhs = [&](int i, vec_t& rand_vec_pred_SigmaI_plus_W, vec_t& rand_vec_pred_W_neg) {
					const bool is_post_sample = i >= num_sim_var_pred;
					RNG_t rng = is_post_sample ? RNGForPosteriorSample(base_seed, run_id, i - num_sim_var_pred) :
						RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
					//z_i ~ N(0,I)
					vec_t rand_vec_pred_I_1(dim_mode_), rand_vec_pred_I_2(dim_mode_), rand_vec_pred_I_3((*cross_cov).cols());
					std::normal_distribution<double> ndist(0.0, 1.0);
					for (int j = 0; j < dim_mode_; j++) {
						rand_vec_pred_I_1(j) = ndist(rng);
						rand_vec_pred_I_2(j) = ndist(rng);
					}
					for (int j = 0; j < (*cross_cov).cols(); j++) {
						rand_vec_pred_I_3(j) = ndist(rng);
					}
					//z_i ~ N(0,Sigma) (not possible to sample directly from Sigma^{-1})
					vec_t Sigma_sqrt_rand_vec = chol_ip_cross_cov.transpose() * rand_vec_pred_I_3;
					vec_t D_sqrt = D_inv_rm_.diagonal().cwiseInverse().cwiseSqrt();
					Sigma_sqrt_rand_vec += B_rm_.triangularView<Eigen::UpLoType::UnitLower>().solve(D_sqrt.cwiseProduct(rand_vec_pred_I_1));
					//z_i ~ N(0,Sigma^{-1})
					vec_t Bt_D_inv_Sigma_sqrt_rand_vec = B_t_D_inv_rm_ * (B_rm_ * Sigma_sqrt_rand_vec);
					vec_t Sigma_inv_Sigma_sqrt_rand_vec = Bt_D_inv_Sigma_sqrt_rand_vec - Bt_D_inv_B_cross_cov * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * Bt_D_inv_Sigma_sqrt_rand_vec);
					//z_i ~ N(0,(Sigma^{-1} + W))
					rand_vec_pred_SigmaI_plus_W = Sigma_inv_Sigma_sqrt_rand_vec + W_diag_sqrt.cwiseProduct(rand_vec_pred_I_2);
					if (information_has_negative_values && i < num_sim_var_pred) {
						//z_2 ~ N(0, W_-): the sample (co-)variance of the corresponding predictions is subtracted, see above
						for (int j = 0; j < dim_mode_; j++) {
							rand_vec_pred_I_2(j) = ndist(rng);
						}
						rand_vec_pred_W_neg = W_neg_diag_sqrt.cwiseProduct(rand_vec_pred_I_2);
					}
				};
				// Sigma z, the right-hand side of (Sigma + W^-1) u = Sigma z, whose solution gives (Sigma^-1 + W)^-1 z = W^-1 u, for the
				//	"fitc" preconditioner
				auto Sigma_times = [&](const vec_t& z) {
					vec_t rhs_part1 = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(z);
					vec_t rhs_part = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve(rhs_part1);
					vec_t rhs_part2 = (*cross_cov) * (chol_fact_sigma_ip.solve((*cross_cov).transpose() * z));
					return (vec_t)(rhs_part + rhs_part2);
				};
				// (Sigma + W^-1) u = rhs on the CPU with the "fitc" preconditioner
				auto solve_fitc_system_on_cpu = [&](const vec_t& rhs, vec_t& u, bool& has_NA_or_Inf) {
					CGVIFLaplace_Version_SigmaPlusWinvVec(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
						chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, rhs, u, has_NA_or_Inf,
						cg_max_num_it_, true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true,
						cg_convergence_params_pred_);
				};
				// (Sigma^-1 + W)^-1 z on the CPU
				auto solve_on_cpu = [&](const vec_t& z, vec_t& rand_vec_pred_SigmaI_plus_W_inv, bool& has_NA_or_Inf) {
					if (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") {
						// W_D_inv_inv and chol_fact_sigma_woodbury_woodbury_ are computed once before the parallel regions, since this
						//	lambda runs in several threads, which must not write to these shared members, and since
						//	CheckCholeskyFactorization() calls Log::REFatal(), which is not thread-safe
						CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
							chol_fact_sigma_woodbury_woodbury_, z, rand_vec_pred_SigmaI_plus_W_inv, has_NA_or_Inf, cg_max_num_it_,
							true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true,
							cg_convergence_params_pred_);
					}
					else if (cg_preconditioner_type_ == "fitc") {
						vec_t rand_vec_pred_SigmaI_plus_W_inv_interim(dim_mode_);
						solve_fitc_system_on_cpu(Sigma_times(z), rand_vec_pred_SigmaI_plus_W_inv_interim, has_NA_or_Inf);
						rand_vec_pred_SigmaI_plus_W_inv = information_ll_inv.asDiagonal() * rand_vec_pred_SigmaI_plus_W_inv_interim;
					}
				};
				// Adds the predictions of simulation i with (Sigma^-1 + W)^-1 z_i to the (co-)variances and the posterior samples, and
				//	those with (Sigma^-1 + W)^-1 z_2 if W has negative values
				auto add_simulation = [&](int i, int batch_start, const vec_t& rand_vec_pred_SigmaI_plus_W_inv, const vec_t& rand_vec_pred_W_neg_inv,
					vec_t& pred_var_private) {
					vec_t sigma_woodbury_vec = (*cross_cov) * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * rand_vec_pred_SigmaI_plus_W_inv);
					//z_i ~ N(0, (Sigma_pm Sigma_ip^-1 Sigma_mn - B_p^-1 B_po (B_o^T D_o^-1 B_o)^-1) Sigma^{-1} (Sigma^{-1} + W)^{-1} Sigma^{-1} (Sigma_nm Sigma_ip^-1 Sigma_mp - (B_o^T D_o^-1 B_o)^-1 B_po^T B_p^-1 ))
					vec_t sigma_pred_sigma_inv_vec = cross_cov_pred_ip * chol_fact_sigma_ip.solve(Bt_D_inv_B_cross_cov.transpose() * (rand_vec_pred_SigmaI_plus_W_inv - sigma_woodbury_vec));
					vec_t sigmSigmaI_modechiSigmaI_mode = Bpo_rm * (rand_vec_pred_SigmaI_plus_W_inv - sigma_woodbury_vec);
					if (!CondObsOnly) {
						TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, sigmSigmaI_modechiSigmaI_mode, sigmSigmaI_modechiSigmaI_mode, false);
					}
					vec_t rand_vec_pred = sigma_pred_sigma_inv_vec - sigmSigmaI_modechiSigmaI_mode;
					if (calc_pred_cov) {
						if (i < num_sim_var_pred) {
							if (store_sim_pred_cov) {
								sim_pred_cov_pos.col(i) = rand_vec_pred;
							}
							else {
								sim_pred_cov_batch.col(i - batch_start) = rand_vec_pred;
							}
						}
					}
					if (calc_pred_var) {
						if (i < num_sim_var_pred) {
							if (pred_var_private.size() == 0) {
								pred_var_private = vec_t::Zero(num_pred);
							}
							pred_var_private += rand_vec_pred.cwiseProduct(rand_vec_pred);
						}
					}
					if (i >= num_sim_var_pred) {
						post_samples_id.col(i - num_sim_var_pred) += rand_vec_pred;
					}
					if (information_has_negative_values && i < num_sim_var_pred) {
						sigma_woodbury_vec = (*cross_cov) * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * rand_vec_pred_W_neg_inv);
						sigma_pred_sigma_inv_vec = cross_cov_pred_ip * chol_fact_sigma_ip.solve(Bt_D_inv_B_cross_cov.transpose() * (rand_vec_pred_W_neg_inv - sigma_woodbury_vec));
						sigmSigmaI_modechiSigmaI_mode = Bpo_rm * (rand_vec_pred_W_neg_inv - sigma_woodbury_vec);
						if (!CondObsOnly) {
							TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, sigmSigmaI_modechiSigmaI_mode, sigmSigmaI_modechiSigmaI_mode, false);
						}
						rand_vec_pred = sigma_pred_sigma_inv_vec - sigmSigmaI_modechiSigmaI_mode;
						if (calc_pred_cov) {
							sim_pred_cov_neg.col(i) = rand_vec_pred;
						}
						if (calc_pred_var) {
							pred_var_private -= rand_vec_pred.cwiseProduct(rand_vec_pred);
						}
					}
							// Implementation for Bekas approach
//							rand_vec_pred_I_1.resize(num_pred);
//							std::uniform_real_distribution<double> udist(0.0, 1.0);
//							for (int j = 0; j < num_pred; j++) {
//								// Map uniform [0,1) to Rademacher -1 or 1
//								rand_vec_pred_I_1(j) = (udist(parallel_rngs[thread_nb]) < 0.5) ? -1.0 : 1.0;
//							}
//							vec_t vecchia_rand_vec_pred_I_1 = Bp_inv_Bpo_rm.transpose()* rand_vec_pred_I_1;
//							vec_t pred_proc_rand_vec_pred_I_1 = (Bt_D_inv_B_cross_cov)*chol_fact_sigma_ip.solve((cross_cov_pred_ip).transpose() * rand_vec_pred_I_1);
//							vec_t sigma_woodbury_vec = (Bt_D_inv_B_cross_cov) * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * (vecchia_rand_vec_pred_I_1 - pred_proc_rand_vec_pred_I_1));
//							vec_t rand_vec_pred_interim = pred_proc_rand_vec_pred_I_1 - vecchia_rand_vec_pred_I_1 + sigma_woodbury_vec;
//							vec_t rand_vec_pred, rand_vec_pred_prec, sigma_pred_sigma_inv_vec, sigmSigmaI_modechiSigmaI_mode;
//							vec_t WI_rand_vec_pred_prec_interim = information_ll_inv_pluss_Diag_I_I.asDiagonal() * rand_vec_pred_interim + chol_wood_diagonal_cross_cov.transpose() * (chol_wood_diagonal_cross_cov * rand_vec_pred_interim);
//							if (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") {
//								vec_t W_D_inv = (information_ll_ + D_inv_rm_.diagonal());
//								vec_t W_D_inv_inv = W_D_inv.cwiseInverse();
//								CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
//									chol_fact_sigma_woodbury_woodbury_, rand_vec_pred_interim, rand_vec_pred_SigmaI_plus_W_inv, has_NA_or_Inf, cg_max_num_it_,
//									true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true);
//
//								sigma_woodbury_vec = (*cross_cov) * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * rand_vec_pred_SigmaI_plus_W_inv);
//								sigma_pred_sigma_inv_vec = cross_cov_pred_ip * chol_fact_sigma_ip.solve(Bt_D_inv_B_cross_cov.transpose() * (rand_vec_pred_SigmaI_plus_W_inv - sigma_woodbury_vec));
//								sigmSigmaI_modechiSigmaI_mode = Bp_inv_Bpo_rm * (rand_vec_pred_SigmaI_plus_W_inv - sigma_woodbury_vec);
//								rand_vec_pred = sigma_pred_sigma_inv_vec - sigmSigmaI_modechiSigmaI_mode;
//							}
//							else if (cg_preconditioner_type_ == "fitc") {
//								vec_t WI_rand_vec_pred_interim = information_ll_inv.asDiagonal() * rand_vec_pred_interim;
//								CGVIFLaplace_Version_SigmaPlusWinvVec(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
//									chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, WI_rand_vec_pred_interim, rand_vec_pred_SigmaI_plus_W_inv, has_NA_or_Inf,
//									cg_max_num_it_, true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true);
//								vec_t rhs_part1 = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rand_vec_pred_SigmaI_plus_W_inv);
//								vec_t rhs_part = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve(rhs_part1);
//								rand_vec_pred = cross_cov_pred_ip * chol_fact_sigma_ip.solve((*cross_cov).transpose() * rand_vec_pred_SigmaI_plus_W_inv) - Bp_inv_Bpo_rm * rhs_part;
//							}
//							sigma_woodbury_vec = (*cross_cov) * chol_fact_sigma_woodbury.solve(Bt_D_inv_B_cross_cov.transpose() * WI_rand_vec_pred_prec_interim);
//							sigma_pred_sigma_inv_vec = cross_cov_pred_ip * chol_fact_sigma_ip.solve(Bt_D_inv_B_cross_cov.transpose() * (WI_rand_vec_pred_prec_interim - sigma_woodbury_vec));
//							sigmSigmaI_modechiSigmaI_mode = Bp_inv_Bpo_rm * (WI_rand_vec_pred_prec_interim - sigma_woodbury_vec);
//							rand_vec_pred_prec = sigma_pred_sigma_inv_vec - sigmSigmaI_modechiSigmaI_mode;
//							if (calc_pred_cov) {
//								den_mat_t pred_cov_private = rand_vec_pred_I_1 * rand_vec_pred.transpose();
//#pragma omp critical			
//								{
//									pred_cov += pred_cov_private;
//								}
//							}
//							if (calc_pred_var) {
//								vec_t pred_var_private = rand_vec_pred_I_1.cwiseProduct(rand_vec_pred);
//								vec_t pred_var_private_prec = rand_vec_pred_I_1.cwiseProduct(rand_vec_pred_prec);
//#pragma omp critical
//								{
//									pred_var += pred_var_private;
//									pred_var_prec += pred_var_private_prec;
//									pred_var_prec_diff += (pred_var_private_prec - pred_var_prec_ex);
//									pred_var_prec_sq.array() += (pred_var_private_prec- pred_var_prec_ex).array().square();
//									pred_var_prec_prod += (pred_var_private_prec - pred_var_prec_ex).cwiseProduct(pred_var_private);
//								}
//							}
				};
				const int num_columns_gpu = NumColumnsCGVIFLaplaceGPU();
				if (num_columns_gpu > 0) {
					// The systems of a batch are solved together on the GPU: (Sigma + W^-1) u = Sigma z, whose solution gives
					//	(Sigma^-1 + W)^-1 z = W^-1 u, for the "fitc" preconditioner, and (Sigma^-1 + W) u = z otherwise. After a failure
					//	of the GPU, the later batches are solved on the CPU
					const bool solve_Sigma_plus_W_inv = cg_preconditioner_type_ == "fitc";
					const int batch_size = num_columns_gpu;
					if (sum_sim_pred_cov_in_batches) {
						sim_pred_cov_batch.resize(num_pred, std::min(batch_size, num_sim_var_pred));
					}
					den_mat_t rhs_batch(dim_mode_, batch_size), solutions_batch(dim_mode_, batch_size);
					// z_2 and (Sigma^-1 + W)^-1 z_2 of the simulations of a batch if W has negative values
					den_mat_t rhs_W_neg_batch, solutions_W_neg_batch;
					if (information_has_negative_values) {
						rhs_W_neg_batch.resize(dim_mode_, batch_size);
						solutions_W_neg_batch.resize(dim_mode_, batch_size);
					}
					bool try_gpu = true;
					for (int batch_start = 0; batch_start < num_sim; batch_start += batch_size) {
						const int batch_end = std::min(batch_start + batch_size, num_sim);
#pragma omp parallel for schedule(static)
						for (int i = batch_start; i < batch_end; ++i) {
							vec_t rand_vec_pred_SigmaI_plus_W, rand_vec_pred_W_neg;
							simulate_rhs(i, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_W_neg);
							if (solve_Sigma_plus_W_inv) {
								rhs_batch.col(i - batch_start) = Sigma_times(rand_vec_pred_SigmaI_plus_W);
							}
							else {
								rhs_batch.col(i - batch_start) = rand_vec_pred_SigmaI_plus_W;
							}
							if (information_has_negative_values && i < num_sim_var_pred) {
								rhs_W_neg_batch.col(i - batch_start) = rand_vec_pred_W_neg;
							}
						}
						const int num_columns = batch_end - batch_start;
						bool has_NA_or_Inf = false;
						bool solved_on_gpu = false;
						if (try_gpu) {
							if (solve_Sigma_plus_W_inv) {
								solved_on_gpu = TryCGVIFLaplaceSigmaPlusWinvVecsGPU(information_ll_inv, chol_ip_cross_cov, cross_cov_preconditioner,
									cross_cov_preconditioner_version, rhs_batch, num_columns, solutions_batch, has_NA_or_Inf, cg_delta_conv_pred_, true,
									cg_convergence_params_pred_);
							}
							else {
								solved_on_gpu = TryCGFVIFLaplaceVecsGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury_,
									rhs_batch, num_columns, solutions_batch, has_NA_or_Inf, cg_delta_conv_pred_, true, cg_convergence_params_pred_);
							}
							try_gpu = solved_on_gpu;
						}
						if (!solved_on_gpu) {
#pragma omp parallel for schedule(static) reduction(||:has_NA_or_Inf)
							for (int i = batch_start; i < batch_end; ++i) {
								vec_t solution(dim_mode_);
								bool has_NA_or_Inf_i = false;
								if (solve_Sigma_plus_W_inv) {
									solve_fitc_system_on_cpu(rhs_batch.col(i - batch_start), solution, has_NA_or_Inf_i);
								}
								else {
									solve_on_cpu(rhs_batch.col(i - batch_start), solution, has_NA_or_Inf_i);
								}
								solutions_batch.col(i - batch_start) = solution;
								has_NA_or_Inf = has_NA_or_Inf || has_NA_or_Inf_i;
							}
						}
						// W has negative values only with the "vifdu" preconditioner or none
						const int num_columns_W_neg = std::min(batch_end, num_sim_var_pred) - batch_start;
						bool has_NA_or_Inf_W_neg = false;
						if (information_has_negative_values && num_columns_W_neg > 0) {
							bool solved_W_neg_on_gpu = false;
							if (try_gpu) {
								solved_W_neg_on_gpu = TryCGFVIFLaplaceVecsGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
									chol_fact_sigma_woodbury_woodbury_, rhs_W_neg_batch, num_columns_W_neg, solutions_W_neg_batch, has_NA_or_Inf_W_neg,
									cg_delta_conv_pred_, true, cg_convergence_params_pred_);
								try_gpu = solved_W_neg_on_gpu;
							}
							if (!solved_W_neg_on_gpu) {
#pragma omp parallel for schedule(static) reduction(||:has_NA_or_Inf_W_neg)
								for (int i = batch_start; i < batch_start + num_columns_W_neg; ++i) {
									vec_t solution(dim_mode_);
									bool has_NA_or_Inf_i = false;
									solve_on_cpu(rhs_W_neg_batch.col(i - batch_start), solution, has_NA_or_Inf_i);
									solutions_W_neg_batch.col(i - batch_start) = solution;
									has_NA_or_Inf_W_neg = has_NA_or_Inf_W_neg || has_NA_or_Inf_i;
								}
							}
						}
						if (has_NA_or_Inf || has_NA_or_Inf_W_neg) {
							na_inf_flag_4 = true;
						}
#pragma omp parallel
						{
							int thread_nb;
#ifdef _OPENMP
							thread_nb = omp_get_thread_num();
#else
							thread_nb = 0;
#endif
#pragma omp for schedule(static, 1)
							for (int i = batch_start; i < batch_end; ++i) {
								vec_t rand_vec_pred_SigmaI_plus_W_inv = solutions_batch.col(i - batch_start);
								if (solve_Sigma_plus_W_inv) {
									rand_vec_pred_SigmaI_plus_W_inv = information_ll_inv.asDiagonal() * rand_vec_pred_SigmaI_plus_W_inv;
								}
								vec_t rand_vec_pred_W_neg_inv;
								if (information_has_negative_values && i < num_sim_var_pred) {
									rand_vec_pred_W_neg_inv = solutions_W_neg_batch.col(i - batch_start);
								}
								add_simulation(i, batch_start, rand_vec_pred_SigmaI_plus_W_inv, rand_vec_pred_W_neg_inv, pred_var_of_thread[thread_nb]);
							}
							const int num_sim_pred_cov_batch = std::min(batch_end, num_sim_var_pred) - batch_start;
							if (sum_sim_pred_cov_in_batches && num_sim_pred_cov_batch > 0) {
								AddOuterProductsInParallelRegion(sim_pred_cov_batch, num_sim_pred_cov_batch, pred_cov);
							}
						}
					}//end loop over batches
				}
				else {
					const int batch_size = 16 * num_threads;
					if (sum_sim_pred_cov_in_batches) {
						sim_pred_cov_batch.resize(num_pred, std::min(batch_size, num_sim_var_pred));
					}
#pragma omp parallel
					{
						int thread_nb;
#ifdef _OPENMP
						thread_nb = omp_get_thread_num();
#else
						thread_nb = 0;
#endif
						vec_t& pred_var_private = pred_var_of_thread[thread_nb];
						for (int batch_start = 0; batch_start < num_sim; batch_start += batch_size) {
							const int batch_end = std::min(batch_start + batch_size, num_sim);
#pragma omp for schedule(static, 1) reduction(||:na_inf_flag_4)
							for (int i = batch_start; i < batch_end; ++i) {
								vec_t rand_vec_pred_SigmaI_plus_W, rand_vec_pred_W_neg;
								simulate_rhs(i, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_W_neg);
								//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
								vec_t rand_vec_pred_SigmaI_plus_W_inv(dim_mode_);
								bool has_NA_or_Inf = false;
								solve_on_cpu(rand_vec_pred_SigmaI_plus_W, rand_vec_pred_SigmaI_plus_W_inv, has_NA_or_Inf);
								vec_t rand_vec_pred_W_neg_inv;
								if (information_has_negative_values && i < num_sim_var_pred) {
									rand_vec_pred_W_neg_inv.resize(dim_mode_);
									bool has_NA_or_Inf_W_neg = false;
									solve_on_cpu(rand_vec_pred_W_neg, rand_vec_pred_W_neg_inv, has_NA_or_Inf_W_neg);
									has_NA_or_Inf = has_NA_or_Inf || has_NA_or_Inf_W_neg;
								}
								add_simulation(i, batch_start, rand_vec_pred_SigmaI_plus_W_inv, rand_vec_pred_W_neg_inv, pred_var_private);
								if (has_NA_or_Inf) {
									na_inf_flag_4 = true;
								}
							}
							const int num_sim_pred_cov_batch = std::min(batch_end, num_sim_var_pred) - batch_start;
							if (sum_sim_pred_cov_in_batches && num_sim_pred_cov_batch > 0) {
								AddOuterProductsInParallelRegion(sim_pred_cov_batch, num_sim_pred_cov_batch, pred_cov);
							}
						}//end loop over batches
					}
				}
				if (num_post_samples > 0) {
					++run_id;
				}
				if (calc_pred_var) {
					AddPartialSumsOfThreads(pred_var_of_thread, pred_var);
				}
				HandleNAOrInfCGSimulation(na_inf_flag_4, __func__);
				if (calc_pred_cov) {
					if (store_sim_pred_cov) {
						CovarianceEstimateDifferenceProjectedOnPSD(sim_pred_cov_pos, sim_pred_cov_neg, pred_cov, "PredictLaplaceApproxFSVA");
					}
					else {
						pred_cov /= num_sim_var_pred;
					}
					// Deterministic part
					if (CondObsOnly) {
						pred_cov.diagonal().array() += Dp.array();
					}
					else {
						den_mat_t Bp_inv_Dp_Bp_inv_t;
						CalcLInvDLInvT(Bp, Dp, Bp_inv_Dp_Bp_inv_t);
						pred_cov += Bp_inv_Dp_Bp_inv_t;
					}
					if (pred_mean.size() > 10000) {
						Log::REInfo("The computational complexity and the storage of the predictive covariance martix heavily depend on the number of prediction location. "
							"Therefore, if this number is large we recommend only computing the predictive variances ");
					}
					T_mat PP_Part;
					ConvertTo_T_mat_FromDense<T_mat>(chol_ip_cross_cov_pred.transpose() * chol_ip_cross_cov_pred, PP_Part);
					T_mat PP_V_Part;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_PP_Vecchia * sigma_ip_inv_sigma_cross_cov_pred, PP_V_Part);
					T_mat V_Part;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_pred_obs_pred_inv * sigma_ip_inv_sigma_cross_cov_pred, V_Part);
					T_mat V_Part_t;
					ConvertTo_T_mat_FromDense<T_mat>(sigma_ip_inv_sigma_cross_cov_pred.transpose() * cross_cov_pred_obs_pred_inv.transpose(), V_Part_t);
					T_mat PP_V_PP_Part;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_pred_obs_pred_inv * cross_cov_PP_Vecchia_woodbury, PP_V_PP_Part);
					T_mat PP_V_PP_Part_t;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_PP_Vecchia_woodbury.transpose() * cross_cov_pred_obs_pred_inv.transpose(), PP_V_PP_Part_t);
					T_mat PP_V_V_Part;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_PP_Vecchia * cross_cov_PP_Vecchia_woodbury, PP_V_V_Part);
					T_mat V_V_Part;
					ConvertTo_T_mat_FromDense<T_mat>(cross_cov_pred_obs_pred_inv * cross_cov_pred_obs_pred_inv_woodbury, V_V_Part);
					pred_cov += PP_Part - PP_V_Part + V_Part + V_Part_t - PP_V_PP_Part + PP_V_V_Part - PP_V_PP_Part_t + V_V_Part;
				}
				if (calc_pred_var) {
					pred_var /= num_sim_var_pred;
					if (information_has_negative_values) SetNegativeVarianceEstimatesToZero(pred_var, "PredictLaplaceApproxFSVA");
					// Implementation for Bekas approach
//						pred_var_prec /= nsim_var_pred_;
//						pred_var_prec_prod /= nsim_var_pred_;
//						pred_var_prec_sq /= nsim_var_pred_;
//						pred_var_prec_diff /= nsim_var_pred_;
//
//						vec_t c_cov = pred_var_prec_prod - pred_var.cwiseProduct(pred_var_prec_diff);
//						// Optimal c
//						vec_t c_opt = c_cov.array() / pred_var_prec_sq.array();
//						// Correction if c_opt_i = inf
//#pragma omp parallel for schedule(static)   
//						for (int i = 0; i < c_opt.size(); ++i) {
//							if (pred_var_prec_sq.coeffRef(i) == 0) {
//								c_opt[i] = 1;
//							}
//						}
//						pred_var += c_opt.cwiseProduct(pred_var_prec_ex - pred_var_prec);

					// Deterministic part
					if (CondObsOnly) {
						pred_var += Dp;
					}
					else {
						vec_t diag_Bp_inv_Dp_Bp_inv_t;
						CalcDiagLInvDLInvT(Bp, Dp, diag_Bp_inv_Dp_Bp_inv_t);
						pred_var += diag_Bp_inv_Dp_Bp_inv_t;
					}
#pragma omp parallel for schedule(static)
					for (int i = 0; i < num_pred; ++i) {
						pred_var[i] += (cross_cov_pred_ip.row(i) - cross_cov_PP_Vecchia.row(i) +
							2 * cross_cov_pred_obs_pred_inv.row(i)).dot(sigma_ip_inv_sigma_cross_cov_pred.col(i)) +
							(cross_cov_PP_Vecchia.row(i) - 2 * cross_cov_pred_obs_pred_inv.row(i)).dot(cross_cov_PP_Vecchia_woodbury.col(i)) +
							(cross_cov_pred_obs_pred_inv.row(i)).dot(cross_cov_pred_obs_pred_inv_woodbury.col(i));
					}
				}
			} //end iterative methods using simulation
			else {//using Cholesky decomposition
				if (sample_posterior) {
					Log::REFatal("Posterior sampling is not implemented for the VIF approximation using Cholesky decomposition.");
				}
				den_mat_t sigma_resid_plus_W_inv_cross_cov = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(information_ll_.asDiagonal() * (*cross_cov));
				den_mat_t sigma_woodbury_2 = (sigma_ip_stable)+Bt_D_inv_B_cross_cov.transpose() * sigma_resid_plus_W_inv_cross_cov;
				chol_den_mat_t chol_fact_sigma_woodbury_2;
				chol_fact_sigma_woodbury_2.compute(sigma_woodbury_2);
				CheckCholeskyFactorization(chol_fact_sigma_woodbury_2, "Laplace prediction Woodbury matrix");

				den_mat_t M_aux_1 = sigma_ip_inv_sigma_cross_cov_pred.transpose() * (Bt_D_inv_B_cross_cov.transpose() * sigma_resid_plus_W_inv_cross_cov);
				den_mat_t M_aux_2 = chol_fact_sigma_woodbury_2.solve(M_aux_1.transpose());
				// M_aux_3 = Bp^-1 * Bpo * (Sigma^-1 + W)^-1 * Sigma_nm. Bp^-1 is not formed since it is not sparse
				den_mat_t M_aux_3 = Bpo * sigma_resid_plus_W_inv_cross_cov;
				if (!CondObsOnly) {
					TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, M_aux_3, M_aux_3, false);
				}
				den_mat_t M_aux_4 = chol_fact_sigma_woodbury_2.solve(M_aux_3.transpose());
				if (calc_pred_cov) {
					sp_mat_t Maux; //Maux = L^-1 * P * Bpo^T * Bp^-T for the Cholesky factorization L L^T = P * (Sigma^-1 + W) * P^T
					if (CondObsOnly) {
						Maux = Bpo.transpose();//Bp = Id
					}
					else {
						sp_mat_t Bp_inv_Bpo;
						TriangularSolve<sp_mat_t, sp_mat_t, sp_mat_t>(Bp, Bpo, Bp_inv_Bpo, false);
						Maux = Bp_inv_Bpo.transpose();
					}
					TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_vecchia_, Maux, Maux, false);
					if (CondObsOnly) {
						pred_cov = Maux.transpose() * Maux;
						pred_cov.diagonal().array() += Dp.array();
					}
					else {
						CalcLInvDLInvT(Bp, Dp, pred_cov);
						pred_cov += Maux.transpose() * Maux;
					}
					T_mat PP_Part, PP_Part1, PP_Part2, PP_Part3, PP_Part3_t, PP_Part4, PP_Part4_t, PP_Part5;
					ConvertTo_T_mat_FromDense<T_mat>(chol_ip_cross_cov_pred.transpose() * chol_ip_cross_cov_pred, PP_Part);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_1 * sigma_ip_inv_sigma_cross_cov_pred, PP_Part1);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_1 * M_aux_2, PP_Part2);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_3 * sigma_ip_inv_sigma_cross_cov_pred, PP_Part3);
					ConvertTo_T_mat_FromDense<T_mat>(sigma_ip_inv_sigma_cross_cov_pred.transpose() * M_aux_3.transpose(), PP_Part3_t);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_3 * M_aux_2, PP_Part4);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_2.transpose() * M_aux_3.transpose(), PP_Part4_t);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_3 * M_aux_4, PP_Part5);
					ConvertTo_T_mat_FromDense<T_mat>(M_aux_3 * M_aux_4, PP_Part5);
					pred_cov += PP_Part - PP_Part1 + PP_Part2 + PP_Part3 + PP_Part3_t - PP_Part4 - PP_Part4_t + PP_Part5;
				}
				if (calc_pred_var) {
					if (CondObsOnly) {
						pred_var = Dp;
					}
					else {
						CalcDiagLInvDLInvT(Bp, Dp, pred_var);
					}
					// Squared norms of the columns of L^-1 * P * Bpo^T * Bp^-T for the Cholesky factorization L L^T = P * (Sigma^-1 + W) * P^T,
					//	i.e. the diagonal of Bp^-1 * Bpo * (Sigma^-1 + W)^-1 * Bpo^T * Bp^-T. The columns are calculated one after another
					vec_t norms;
					CheckArgumentsCalcColumnRtLInvT(CondObsOnly ? nullptr : &Bp, Bpo_rm, num_pred);
					CalcColSquaredNormsLInvPRColumnwise(chol_fact_SigmaI_plus_ZtWZ_vecchia_.CholFactMatrix(),
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.permutationP().indices(), num_pred, [&](int i, vec_t& column) {
							CalcColumnRtLInvT(CondObsOnly ? nullptr : &Bp, Bpo_rm, i, column);
						}, norms);
#pragma omp parallel for schedule(static)
					for (int i = 0; i < num_pred; ++i) {
						pred_var[i] += norms[i] + chol_ip_cross_cov_pred.col(i).array().square().sum() - sigma_ip_inv_sigma_cross_cov_pred.col(i).dot(M_aux_1.row(i)) +
							M_aux_2.col(i).dot(M_aux_1.row(i)) + 2 * sigma_ip_inv_sigma_cross_cov_pred.col(i).dot(M_aux_3.row(i)) - 2 * M_aux_2.col(i).dot(M_aux_3.row(i)) +
							M_aux_4.col(i).dot(M_aux_3.row(i));
					}
				}
			}
		}//end calc_pred_cov || calc_pred_var || sample_posterior
		//if (sample_posterior) {
		//	Log::REInfo("Test %g %g %g %g %g", post_samples_id.mean(), post_samples_id.coeffRef(0, 0), post_samples_id.coeffRef(1, 0),
		//		post_samples_id.coeffRef(0, 1), post_samples_id.coeffRef(1, 1));
		//}
	}//end PredictLaplaceApproxFSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxVecchia(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		std::map<int, sp_mat_t>& B,
		std::map<int, sp_mat_t>& D_inv,
		const sp_mat_t& Bpo,
		sp_mat_t& Bp,
		const vec_t& Dp,
		bool sample_posterior,
		int num_post_samples,
		den_mat_t& post_samples_id,
		int base_seed,
		uint64_t& run_id,
		vec_t& pred_mean,
		den_mat_t& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode,
		bool CondObsOnly,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const den_mat_t& chol_ip_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_ip,
		int num_gp,
		data_size_t cluster_i,
		REModelTemplate<T_mat, T_chol>* re_model) {
		GPB_PHASE_TIMER("laplace_predict");
		CHECK(num_gp <= num_sets_re_);
		if (calc_mode) {// Calculate mode and Cholesky factor of Sigma^-1 + W at mode
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLVecchia(y_data, y_data_int, fixed_effects, B, D_inv, false, Sigma_L_k_, false, mll,
				re_comps_ip_cluster_i, re_comps_cross_cov_cluster_i, chol_ip_cross_cov, chol_fact_sigma_ip, cluster_i, re_model);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		int num_pred = (int)Bp.cols();
		CHECK((int)Dp.size() == num_pred);
		if (CondObsOnly) {
			pred_mean = -Bpo * mode_.segment(num_gp * dim_mode_per_set_re_, dim_mode_per_set_re_);
		}
		else {
			vec_t Bpo_mode = Bpo * mode_.segment(num_gp * dim_mode_per_set_re_, dim_mode_per_set_re_);
			pred_mean = -Bp.triangularView<Eigen::UpLoType::UnitLower>().solve(Bpo_mode);
		}
		if (calc_pred_cov || calc_pred_var || sample_posterior) {
			CholFactSigmaIPlusWVecchiaOnCPU();
			if (use_variance_correction_for_prediction_) {
				CHECK(num_sets_re_ == 1);
				diag_information_variance_correction_for_prediction_ = true;
				vec_t location_par;//location parameter = mode of random effects + fixed effects
				double* location_par_ptr;
				InitializeLocationPar(fixed_effects, location_par, &location_par_ptr);
				CalcInformationLogLik(y_data, y_data_int, location_par_ptr, true);
				if (matrix_inversion_method_ != "iterative") {
					sp_mat_t SigmaI_plus_W = B[0].transpose() * D_inv[0] * B[0];
					SigmaI_plus_W.diagonal().array() += information_ll_.array();
					SigmaI_plus_W.makeCompressed();
					GPB_EXPORT_SPARSE_MATRIX("sparse_chol_vecchia_laplace", SigmaI_plus_W);
					{
						GPB_PHASE_TIMER("sparse_chol_factorize");
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.factorize(SigmaI_plus_W);//This is the bottleneck for large data
					}
					CheckCholeskyFactorization(chol_fact_SigmaI_plus_ZtWZ_vecchia_, "PredictLaplaceApproxVecchia");
				}
				diag_information_variance_correction_for_prediction_ = false;
			}
			//Version Simulation
			if (matrix_inversion_method_ == "iterative") {
				if (!sample_posterior) {
					num_post_samples = 0;
				}
				int num_sim_var_pred = nsim_var_pred_;
				if (!calc_pred_cov && !calc_pred_var) {
					num_sim_var_pred = 0;
				}
				sp_mat_rm_t Bpo_rm = sp_mat_rm_t(Bpo);
				// Products with Bp^-1, which is not sparse, are calculated with triangular solves
				if (calc_pred_cov) {
					pred_cov = den_mat_t::Zero(num_pred, num_pred);
				}
				if (calc_pred_var) {
					pred_var = vec_t::Zero(num_pred);
				}
				// If W has negative values (observed Hessian), random vectors with covariance Sigma^-1 + W cannot be generated
				//	with W^(1/2). With W = W_+ - W_- (positive and negative part), (Sigma^-1 + W)^-1 is the difference of the
				//	covariances of (Sigma^-1 + W)^-1 z_1 and (Sigma^-1 + W)^-1 z_2 for z_1 ~ N(0, Sigma^-1 + W_+) and z_2 ~ N(0, W_-),
				//	and the predictive (co-)variances are estimated as the difference of the two sample (co-)variances. This
				//	requires a preconditioner that works with Sigma^-1 + W, and it does not give samples from the approximate posterior
				const bool information_has_negative_values = HasNegativeValueInformationLogLik();
				if (information_has_negative_values) {
					if (PreconditionerRequiresPositiveInformation()) {
						Log::REFatal("PredictLaplaceApproxVecchia: %s", MessageNegativeInformationPreconditioner().c_str());
					}
					if (num_post_samples > 0) {
						Log::REFatal("PredictLaplaceApproxVecchia: Negative values found in the (diagonal) Hessian of the negative log-likelihood. "
							"Posterior samples cannot be generated with 'iterative' methods in this case ");
					}
				}
				vec_t W_diag_sqrt = information_ll_.cwiseMax(0.).cwiseSqrt();
				vec_t W_neg_diag_sqrt;
				if (information_has_negative_values) {
					W_neg_diag_sqrt = (-information_ll_).cwiseMax(0.).cwiseSqrt();
				}
				sp_mat_rm_t B_t_D_inv_sqrt_rm = B_rm_.transpose() * (D_inv_rm_.cwiseSqrt());
				int num_threads;
#ifdef _OPENMP
				num_threads = omp_get_max_threads();
#else
				num_threads = 1;
#endif
				bool na_inf_flag_5 = false;
				// If W has negative values, the simulated vectors are stored for the predictive covariance matrix, see
				//	'CovarianceEstimateDifferenceProjectedOnPSD()'
				const bool store_sim_pred_cov = calc_pred_cov && information_has_negative_values;
				den_mat_t sim_pred_cov_pos, sim_pred_cov_neg;
				if (store_sim_pred_cov) {
					sim_pred_cov_pos.resize(num_pred, num_sim_var_pred);
					sim_pred_cov_neg.resize(num_pred, num_sim_var_pred);
				}
				// The vectors for the (co-)variances are followed by the posterior samples, which have their own random number
				//	generators, see 'PredictLaplaceApproxFSVA()'
				const int num_sim = num_sim_var_pred + num_post_samples;
				const bool sum_sim_pred_cov_in_batches = calc_pred_cov && !store_sim_pred_cov;
				den_mat_t sim_pred_cov_batch;
				// allocated at the first vector of a thread, see 'PredictLaplaceApproxFSVA()'
				std::vector<vec_t> pred_var_of_thread(num_threads);
				// One simulation: the right-hand side z_i ~ N(0, Sigma^-1 + W) and, if W has negative values, z_2 ~ N(0, W_-) (see
				//	above), drawn with the random number generator of the vector. Both are drawn before the systems are solved
				auto simulate_rhs = [&](int i, vec_t& rhs, vec_t& rhs_W_neg) {
					const bool is_post_sample = i >= num_sim_var_pred;
					RNG_t rng = is_post_sample ? RNGForPosteriorSample(base_seed, run_id, i - num_sim_var_pred) :
						RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
					//z_i ~ N(0,I)
					std::normal_distribution<double> ndist(0.0, 1.0);
					vec_t rand_vec_pred_I_1(dim_mode_), rand_vec_pred_I_2(dim_mode_);
					for (int j = 0; j < dim_mode_; j++) {
						rand_vec_pred_I_1(j) = ndist(rng);
						rand_vec_pred_I_2(j) = ndist(rng);
					}
					//z_i ~ N(0,(Sigma^{-1} + W))
					rhs = B_t_D_inv_sqrt_rm * rand_vec_pred_I_1 + W_diag_sqrt.cwiseProduct(rand_vec_pred_I_2);
					if (information_has_negative_values && !is_post_sample) {
						//z_2 ~ N(0, W_-)
						rhs_W_neg.resize(dim_mode_);
						for (int j = 0; j < dim_mode_; j++) {
							rhs_W_neg(j) = W_neg_diag_sqrt[j] * ndist(rng);
						}
					}
				};
				// Adds the solutions (Sigma^-1 + W)^-1 z_i and (Sigma^-1 + W)^-1 z_2 of a simulation to the (co-)variances and the posterior samples
				auto add_simulation = [&](int i, int batch_start, vec_t& solution, vec_t& solution_W_neg, vec_t& pred_var_private) {
					if (num_sets_re_ > 1) {
						solution = solution.segment(num_gp * dim_mode_per_set_re_, dim_mode_per_set_re_).eval();// this could be done much more efficiently avoiding double calculations...
					}
					//z_i ~ N(0, Bp^{-1} Bpo (Sigma^{-1} + W)^{-1} Bpo^T Bp^{-1})
					vec_t rand_vec_pred = Bpo_rm * solution;
					if (!CondObsOnly) {
						TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, rand_vec_pred, rand_vec_pred, false);
					}
					if (calc_pred_cov) {
						if (i < num_sim_var_pred) {
							if (store_sim_pred_cov) {
								sim_pred_cov_pos.col(i) = rand_vec_pred;
							}
							else {
								sim_pred_cov_batch.col(i - batch_start) = rand_vec_pred;
							}
						}
					}
					if (calc_pred_var) {
						if (i < num_sim_var_pred) {
							if (pred_var_private.size() == 0) {
								pred_var_private = vec_t::Zero(num_pred);
							}
							pred_var_private += rand_vec_pred.cwiseProduct(rand_vec_pred);
						}
					}
					if (i >= num_sim_var_pred) {
						post_samples_id.col(i - num_sim_var_pred) += rand_vec_pred;
					}
					if (information_has_negative_values && i < num_sim_var_pred) {
						if (num_sets_re_ > 1) {
							solution_W_neg = solution_W_neg.segment(num_gp * dim_mode_per_set_re_, dim_mode_per_set_re_).eval();
						}
						vec_t rand_vec_pred_2 = Bpo_rm * solution_W_neg;
						if (!CondObsOnly) {
							TriangularSolve<sp_mat_t, vec_t, vec_t>(Bp, rand_vec_pred_2, rand_vec_pred_2, false);
						}
						if (calc_pred_cov) {
							sim_pred_cov_neg.col(i) = rand_vec_pred_2;
						}
						if (calc_pred_var) {
							pred_var_private -= rand_vec_pred_2.cwiseProduct(rand_vec_pred_2);
						}
					}
				};
				const int num_columns_gpu = NumColumnsCGVecchiaLaplaceGPU();
				if (num_columns_gpu > 0) {
					// The systems of a batch are solved together on the GPU. After a failure of the GPU, the later batches are solved on
					//	the CPU
					const int batch_size = num_columns_gpu;
					if (sum_sim_pred_cov_in_batches) {
						sim_pred_cov_batch.resize(num_pred, std::min(batch_size, num_sim_var_pred));
					}
					den_mat_t rhs_batch(dim_mode_, batch_size), solutions_batch(dim_mode_, batch_size);
					den_mat_t rhs_W_neg_batch, solutions_W_neg_batch;
					if (information_has_negative_values) {
						rhs_W_neg_batch.resize(dim_mode_, batch_size);
						solutions_W_neg_batch.resize(dim_mode_, batch_size);
					}
					bool try_gpu = true;
					for (int batch_start = 0; batch_start < num_sim; batch_start += batch_size) {
						const int batch_end = std::min(batch_start + batch_size, num_sim);
						// the simulations of the batch that have a vector z_2, see 'simulate_rhs'
						int num_W_neg = 0;
						if (information_has_negative_values) {
							num_W_neg = std::max(0, std::min(batch_end, num_sim_var_pred) - batch_start);
						}
#pragma omp parallel for schedule(static)
						for (int i = batch_start; i < batch_end; ++i) {
							vec_t rhs, rhs_W_neg;
							simulate_rhs(i, rhs, rhs_W_neg);
							rhs_batch.col(i - batch_start) = rhs;
							if (i - batch_start < num_W_neg) {
								rhs_W_neg_batch.col(i - batch_start) = rhs_W_neg;
							}
						}
						if (SolveVecchiaLaplacePredictionSystems(rhs_batch, batch_end - batch_start, solutions_batch, re_comps_cross_cov_cluster_i,
							try_gpu)) {
							na_inf_flag_5 = true;
						}
						if (num_W_neg > 0 && SolveVecchiaLaplacePredictionSystems(rhs_W_neg_batch, num_W_neg, solutions_W_neg_batch,
							re_comps_cross_cov_cluster_i, try_gpu)) {
							na_inf_flag_5 = true;
						}
#pragma omp parallel
						{
							int thread_nb;
#ifdef _OPENMP
							thread_nb = omp_get_thread_num();
#else
							thread_nb = 0;
#endif
#pragma omp for schedule(static, 1)
							for (int i = batch_start; i < batch_end; ++i) {
								vec_t solution = solutions_batch.col(i - batch_start);
								vec_t solution_W_neg;
								if (i - batch_start < num_W_neg) {
									solution_W_neg = solutions_W_neg_batch.col(i - batch_start);
								}
								add_simulation(i, batch_start, solution, solution_W_neg, pred_var_of_thread[thread_nb]);
							}
							const int num_sim_pred_cov_batch = std::min(batch_end, num_sim_var_pred) - batch_start;
							if (sum_sim_pred_cov_in_batches && num_sim_pred_cov_batch > 0) {
								AddOuterProductsInParallelRegion(sim_pred_cov_batch, num_sim_pred_cov_batch, pred_cov);
							}
						}
					}//end loop over batches
				}
				else {
					const int batch_size = 16 * num_threads;
					if (sum_sim_pred_cov_in_batches) {
						sim_pred_cov_batch.resize(num_pred, std::min(batch_size, num_sim_var_pred));
					}
#pragma omp parallel
					{
						int thread_nb;
#ifdef _OPENMP
						thread_nb = omp_get_thread_num();
#else
						thread_nb = 0;
#endif
						vec_t& pred_var_private = pred_var_of_thread[thread_nb];
						for (int batch_start = 0; batch_start < num_sim; batch_start += batch_size) {
							const int batch_end = std::min(batch_start + batch_size, num_sim);
#pragma omp for schedule(static, 1) reduction(||:na_inf_flag_5)
							for (int i = batch_start; i < batch_end; ++i) {
								vec_t rhs, rhs_W_neg;
								simulate_rhs(i, rhs, rhs_W_neg);
								//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
								vec_t solution(dim_mode_);
								bool has_NA_or_Inf = false;
								Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rhs, solution, true, has_NA_or_Inf, /*for_prediction=*/true);
								vec_t solution_W_neg;
								if (rhs_W_neg.size() > 0) {
									solution_W_neg.resize(dim_mode_);
									bool has_NA_or_Inf_W_neg = false;
									Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rhs_W_neg, solution_W_neg, true, has_NA_or_Inf_W_neg, /*for_prediction=*/true);
									has_NA_or_Inf = has_NA_or_Inf || has_NA_or_Inf_W_neg;
								}
								if (has_NA_or_Inf) {
									na_inf_flag_5 = true;
								}
								add_simulation(i, batch_start, solution, solution_W_neg, pred_var_private);
							}//end for loop
							const int num_sim_pred_cov_batch = std::min(batch_end, num_sim_var_pred) - batch_start;
							if (sum_sim_pred_cov_in_batches && num_sim_pred_cov_batch > 0) {
								AddOuterProductsInParallelRegion(sim_pred_cov_batch, num_sim_pred_cov_batch, pred_cov);
							}
						}//end loop over batches
					} // end #pragma omp parallel
				}
				if (num_post_samples > 0) {
					++run_id;
				}
				if (calc_pred_var) {
					AddPartialSumsOfThreads(pred_var_of_thread, pred_var);
				}
				HandleNAOrInfCGSimulation(na_inf_flag_5, __func__);
				if (calc_pred_cov) {
					if (store_sim_pred_cov) {
						CovarianceEstimateDifferenceProjectedOnPSD(sim_pred_cov_pos, sim_pred_cov_neg, pred_cov, "PredictLaplaceApproxVecchia");
					}
					else {
						pred_cov /= num_sim_var_pred;
					}
					if (CondObsOnly) {
						pred_cov.diagonal().array() += Dp.array();
					}
					else {
						den_mat_t Bp_inv_Dp_Bp_inv_t;
						CalcLInvDLInvT(Bp, Dp, Bp_inv_Dp_Bp_inv_t);
						pred_cov += Bp_inv_Dp_Bp_inv_t;
					}
				}
				if (calc_pred_var) {
					pred_var /= num_sim_var_pred;
					if (information_has_negative_values) SetNegativeVarianceEstimatesToZero(pred_var, "PredictLaplaceApproxVecchia");
					if (CondObsOnly) {
						pred_var += Dp;
					}
					else {
						vec_t diag_Bp_inv_Dp_Bp_inv_t;
						CalcDiagLInvDLInvT(Bp, Dp, diag_Bp_inv_Dp_Bp_inv_t);
						pred_var += diag_Bp_inv_Dp_Bp_inv_t;
					}
				}
			} //end iterative methods using simulation
			else {//using Cholesky decomposition
				if (sample_posterior) {
					Log::REFatal("Posterior sampling is not implemented for the Vecchia approximation using Cholesky decomposition.");
				}
				// Bp^-1 is not formed since it is not sparse. For the predictive variances, the columns of Bpo^T * Bp^-T are
				//	calculated one after another with triangular solves and are not stored
				const sp_mat_rm_t Bpo_rm = sp_mat_rm_t(Bpo);
				if (calc_pred_cov) {
					sp_mat_t Maux; //Maux = L^-1 * P * Bpo^T * Bp^-T for the Cholesky factorization L L^T = P * (Sigma^-1 + W) * P^T
					if (CondObsOnly) {
						Maux = Bpo.transpose();//Bp = Id
					}
					else {
						sp_mat_t Bp_inv_Bpo;
						TriangularSolve<sp_mat_t, sp_mat_t, sp_mat_t>(Bp, Bpo, Bp_inv_Bpo, false);
						Maux = Bp_inv_Bpo.transpose();
					}
					if (num_sets_re_ > 1) {
						// The posterior covariance of the set 'num_gp' is the corresponding diagonal block of (Sigma^-1 + W)^-1. The columns
						//	are embedded in the block of this set, and all rows of the solution are used since the factorization can mix the sets
						CHECK(num_sets_re_ == 2);
						sp_mat_t Maux_all(dim_mode_, num_pred);
						std::vector<Triplet_t> triplets;
						triplets.reserve((size_t)Maux.nonZeros());
						for (int k = 0; k < Maux.outerSize(); ++k) {
							for (sp_mat_t::InnerIterator it(Maux, k); it; ++it) {
								triplets.emplace_back((int)it.row() + num_gp * dim_mode_per_set_re_, (int)it.col(), it.value());
							}
						}
						Maux_all.setFromTriplets(triplets.begin(), triplets.end());
						Maux = Maux_all;
					}
					TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(chol_fact_SigmaI_plus_ZtWZ_vecchia_, Maux, Maux, false);
					if (CondObsOnly) {
						pred_cov = Maux.transpose() * Maux;
						pred_cov.diagonal().array() += Dp.array();
					}
					else {
						CalcLInvDLInvT(Bp, Dp, pred_cov);
						pred_cov += Maux.transpose() * Maux;
					}
				}
				if (calc_pred_var) {
					if (CondObsOnly) {
						pred_var = Dp;
					}
					else {
						CalcDiagLInvDLInvT(Bp, Dp, pred_var);
					}
					// Squared norms of the columns of L^-1 * P * Bpo^T * Bp^-T for the Cholesky factorization L L^T = P * (Sigma^-1 + W) * P^T,
					//	i.e. the diagonal of Bp^-1 * Bpo * (Sigma^-1 + W)^-1 * Bpo^T * Bp^-T. With two sets of random effects, the columns
					//	are embedded in the block of the set 'num_gp', see above
					vec_t norms;
					CheckArgumentsCalcColumnRtLInvT(CondObsOnly ? nullptr : &Bp, Bpo_rm, num_pred);
					CalcColSquaredNormsLInvPRColumnwise(chol_fact_SigmaI_plus_ZtWZ_vecchia_.CholFactMatrix(),
						chol_fact_SigmaI_plus_ZtWZ_vecchia_.permutationP().indices(), num_pred, [&](int i, vec_t& column) {
							vec_t column_block;
							CalcColumnRtLInvT(CondObsOnly ? nullptr : &Bp, Bpo_rm, i, column_block);
							column.setZero();
							column.segment(num_gp * dim_mode_per_set_re_, dim_mode_per_set_re_) = column_block;
						}, norms);
					pred_var += norms;
				}
			}
		}//end calc_pred_cov || calc_pred_var || sample_posterior
	}//end PredictLaplaceApproxVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_Stable(const std::shared_ptr<T_mat>& Sigma) {
		CHECK(num_sets_re_ == 1);
		CHECK(Sigma != nullptr);
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_I_2_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_2_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_I_2_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_2_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
		// Matheron's rule: x = f - Sigma W^(1/2) (I + W^(1/2) Sigma W^(1/2))^-1 (W^(1/2) f + z) with f ~ N(0, Sigma) and z ~ N(0, I)
		//	has covariance (Sigma^-1 + W)^-1. Sigma^-1 is not needed, it is not sparse for a sparse Sigma
		den_mat_t f;
		{
			T_mat Sigma_stable = (*Sigma);
			Sigma_stable.diagonal().array() *= JITTER_MUL;
			T_chol chol_fact_Sigma;
			bool chol_fact_pattern_analyzed = false;
			CalcChol<T_mat>(chol_fact_Sigma, Sigma_stable, chol_fact_pattern_analyzed);
			MultiplyCholeskyFactor<T_chol>(chol_fact_Sigma, rand_vec_I_sim_post_, f);
		} // Sigma_stable and chol_fact_Sigma are destroyed here
		// 'chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_' is the factorization of I + W^(1/2) Sigma W^(1/2) with W = 'information_ll_' from the mode finding.
		//	This function is therefore called before the information is recalculated for the final approximation, see 'FindModePostRandEffCalcMLLStable'
		const vec_t W_sqrt = information_ll_.cwiseSqrt();
		const den_mat_t rhs = W_sqrt.asDiagonal() * f + rand_vec_I_2_sim_post_;
		const den_mat_t B_inv_rhs = chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_.solve(rhs);
		rand_vec_sim_post_ = f - (*Sigma) * (W_sqrt.asDiagonal() * B_inv_rhs);
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end Sample_Posterior_LaplaceApprox_Stable

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_GroupedRE(const sp_mat_t& SigmaI,
		bool has_vecchia_gp,
		const sp_mat_t& B,
		const sp_mat_t& D_inv) {
		CHECK(num_sets_re_ == 1);
		const data_size_t dim_re_group = (data_size_t)SigmaI.cols();
		data_size_t dim_gp = 0;
		if (has_vecchia_gp){
			dim_gp = (data_size_t)B.cols();
		}
		CHECK(dim_gp + dim_re_group == dim_mode_);
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			if (matrix_inversion_method_ == "iterative") {
				rand_vec_I_2_sim_post_.resize(num_data_, num_rand_vec_sim_post_);
				GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_2_sim_post_);
			}
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
		if (matrix_inversion_method_ == "cholesky") {
			TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, den_mat_t, den_mat_t>(chol_fact_SigmaI_plus_ZtWZ_grouped_, rand_vec_I_sim_post_, rand_vec_sim_post_, true);
		}
		else if (matrix_inversion_method_ == "iterative") {
			CHECK(rand_vec_I_2_sim_post_.cols() == num_rand_vec_sim_post_);
			CHECK(rand_vec_I_2_sim_post_.rows() == num_data_);
			if (HasNegativeValueInformationLogLik()) {
				Log::REFatal("Sample_Posterior_LaplaceApprox_GroupedRE: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"Posterior sampling with iterative matrix inversion requires the square root of W ");
			}
			vec_t SigmaI_diag_sqrt;
			sp_mat_t B_t_D_inv_sqrt;
			if (has_vecchia_gp) {
				B_t_D_inv_sqrt = B.transpose() * (D_inv.cwiseSqrt());
			}
			else {
				SigmaI_diag_sqrt = SigmaI.diagonal().cwiseSqrt();
			}
			sp_mat_rm_t Zt_W_sqrt_rm = sp_mat_rm_t((*Zt_) * information_ll_.cwiseSqrt().asDiagonal());
			bool na_inf_flag_6 = false;
#pragma omp parallel
			{
				vec_t rand_vec_pred_SigmaI_plus_ZtWZ(dim_mode_); // allocated once per thread
				vec_t rand_vec_pred_SigmaI_plus_ZtWZ_inv(dim_mode_);
#pragma omp for schedule(static) reduction(||:na_inf_flag_6)
				for (int i = 0; i < num_rand_vec_sim_post_; ++i) {
					//z_i ~ N(0,(Sigma^(-1) + Z^T W Z))
					if (has_vecchia_gp) {
						rand_vec_pred_SigmaI_plus_ZtWZ.segment(0, dim_re_group) = SigmaI_diag_sqrt.asDiagonal() * rand_vec_I_sim_post_.col(i).segment(0, dim_re_group);
						rand_vec_pred_SigmaI_plus_ZtWZ.segment(dim_re_group, dim_gp) = B_t_D_inv_sqrt * rand_vec_I_sim_post_.col(i).segment(dim_re_group, dim_gp);
						rand_vec_pred_SigmaI_plus_ZtWZ.noalias() += Zt_W_sqrt_rm * rand_vec_I_2_sim_post_.col(i);
					}
					else {
						rand_vec_pred_SigmaI_plus_ZtWZ = SigmaI_diag_sqrt.asDiagonal() * rand_vec_I_sim_post_.col(i) + Zt_W_sqrt_rm * rand_vec_I_2_sim_post_.col(i);
					}
					if (rand_vec_sim_post_calculated_ && reuse_rand_vec_I_sim_post_) {
						rand_vec_pred_SigmaI_plus_ZtWZ_inv = rand_vec_sim_post_.col(i);
					}
					else {
						rand_vec_pred_SigmaI_plus_ZtWZ_inv.setZero();
					}
					//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
					bool has_NA_or_Inf = false;
					int num_cg_steps_dummy;
					CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rand_vec_pred_SigmaI_plus_ZtWZ, rand_vec_pred_SigmaI_plus_ZtWZ_inv, has_NA_or_Inf, cg_max_num_it_, cg_delta_conv_pred_,
						true, ZERO_RHS_CG_THRESHOLD, false, cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
						cg_convergence_params_pred_);
					if (has_NA_or_Inf) {
						na_inf_flag_6 = true;
					}
					rand_vec_sim_post_.col(i) = rand_vec_pred_SigmaI_plus_ZtWZ_inv;
				}//end parallel loop
			}
			HandleNAOrInfCGSimulation(na_inf_flag_6, __func__);
//				//alernative version with multiple memory allocation
//#pragma omp parallel for schedule(static)
//				for (int i = 0; i < num_rand_vec_sim_post_; ++i) {
//					//z_i ~ N(0,(Sigma^(-1) + Z^T W Z))
//					vec_t rand_vec_pred_SigmaI_plus_ZtWZ;
//					if (has_vecchia_gp) {
//						rand_vec_pred_SigmaI_plus_ZtWZ = vec_t(dim_mode_);
//						rand_vec_pred_SigmaI_plus_ZtWZ.segment(0, dim_re_group) = SigmaI_diag_sqrt.asDiagonal() * rand_vec_I_sim_post_.col(i).segment(0, dim_re_group);
//						rand_vec_pred_SigmaI_plus_ZtWZ.segment(dim_re_group, dim_gp) = B_t_D_inv_sqrt * rand_vec_I_sim_post_.col(i).segment(dim_re_group, dim_gp);
//						rand_vec_pred_SigmaI_plus_ZtWZ.noalias() += Zt_W_sqrt_rm * rand_vec_I_2_sim_post_.col(i);
//					}
//					else {
//						rand_vec_pred_SigmaI_plus_ZtWZ = SigmaI_diag_sqrt.asDiagonal() * rand_vec_I_sim_post_.col(i) + Zt_W_sqrt_rm * rand_vec_I_2_sim_post_.col(i);
//					}
//					vec_t rand_vec_pred_SigmaI_plus_ZtWZ_inv;
//					if (rand_vec_sim_post_calculated_ && reuse_rand_vec_I_sim_post_) {
//						rand_vec_pred_SigmaI_plus_ZtWZ_inv = rand_vec_sim_post_.col(i);
//					}
//					else {
//						rand_vec_pred_SigmaI_plus_ZtWZ_inv = vec_t(dim_mode_);
//						rand_vec_pred_SigmaI_plus_ZtWZ_inv.setZero();
//					}
//					//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
//					bool has_NA_or_Inf = false;
//					int num_cg_steps_dummy;
//					CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rand_vec_pred_SigmaI_plus_ZtWZ, rand_vec_pred_SigmaI_plus_ZtWZ_inv, has_NA_or_Inf, cg_max_num_it_, cg_delta_conv_pred_,
//						true, ZERO_RHS_CG_THRESHOLD, false, cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy);
//					if (has_NA_or_Inf) {
//						Log::REDebug(CG_NA_OR_INF_WARNING_SAMPLE_POSTERIOR_);
//					}
//					rand_vec_sim_post_.col(i) = rand_vec_pred_SigmaI_plus_ZtWZ_inv;
//				}//end parallel loop
		}//end matrix_inversion_method_ == "iterative"
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end Sample_Posterior_LaplaceApprox_GroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_OnlyOneGroupedRE() {
		CHECK(num_sets_re_ == 1);
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_rand_vec_sim_post_; ++i) {
			rand_vec_sim_post_.col(i) = (rand_vec_I_sim_post_.col(i).array() / diag_SigmaI_plus_ZtWZ_.array().sqrt()).matrix();
		}
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end Sample_Posterior_LaplaceApprox_OnlyOneGroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_Vecchia(const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i) {
		CHECK(num_sets_re_ == 1);
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			if (matrix_inversion_method_ == "iterative") {
				rand_vec_I_2_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
				GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_2_sim_post_);
			}
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
		if (matrix_inversion_method_ == "cholesky") {
			CholFactSigmaIPlusWVecchiaOnCPU();
			TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, den_mat_t, den_mat_t>(chol_fact_SigmaI_plus_ZtWZ_vecchia_, rand_vec_I_sim_post_, rand_vec_sim_post_, true);
		}
		else if (matrix_inversion_method_ == "iterative") {
			CHECK(rand_vec_I_2_sim_post_.cols() == num_rand_vec_sim_post_);
			CHECK(rand_vec_I_2_sim_post_.rows() == dim_mode_);
			if (HasNegativeValueInformationLogLik()) {
				Log::REFatal("Sample_Posterior_LaplaceApprox_Vecchia: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"Posterior sampling with iterative matrix inversion requires the square root of W ");
			}
			vec_t W_diag_sqrt = information_ll_.cwiseSqrt();
			sp_mat_rm_t B_t_D_inv_sqrt_rm = B_rm_.transpose() * (D_inv_rm_.cwiseSqrt());
			bool na_inf_flag_7 = false;
#pragma omp parallel for schedule(static) reduction(||:na_inf_flag_7)
			for (int i = 0; i < num_rand_vec_sim_post_; ++i) {
				//z_i ~ N(0,(Sigma^{-1} + W))
				vec_t rand_vec_pred_SigmaI_plus_W = B_t_D_inv_sqrt_rm * rand_vec_I_sim_post_.col(i) + W_diag_sqrt.cwiseProduct(rand_vec_I_2_sim_post_.col(i));
				vec_t rand_vec_pred_SigmaI_plus_W_inv;
				if (rand_vec_sim_post_calculated_ && reuse_rand_vec_I_sim_post_) {
					rand_vec_pred_SigmaI_plus_W_inv = rand_vec_sim_post_.col(i);
				}
				else {
					rand_vec_pred_SigmaI_plus_W_inv = vec_t(dim_mode_);
					rand_vec_pred_SigmaI_plus_W_inv.setZero();
				}
				//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
				bool has_NA_or_Inf = false;
				Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_SigmaI_plus_W_inv, false, has_NA_or_Inf, /*for_prediction=*/true);
				if (has_NA_or_Inf) {
					na_inf_flag_7 = true;
				}
				rand_vec_sim_post_.col(i) = rand_vec_pred_SigmaI_plus_W_inv;
			}//end parallel loop
			HandleNAOrInfCGSimulation(na_inf_flag_7, __func__);
		}//end matrix_inversion_method_ == "iterative"
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end SamplePosterior_LaplaceApprox_Vecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_FSVA(const den_mat_t* cross_cov,
		const den_mat_t& Bt_D_inv_B_cross_cov,
		const den_mat_t& sigma_woodbury,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_woodbury_2,
		const den_mat_t& chol_ip_cross_cov,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i) {
		CHECK(num_sets_re_ == 1);
		int num_ip = (int)(*cross_cov).cols();
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			rand_vec_I_2_sim_post_.resize(num_ip, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_2_sim_post_);
			if (matrix_inversion_method_ == "iterative") {
				rand_vec_I_3_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
				GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_3_sim_post_);
			}
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_I_2_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_2_sim_post_.rows() == num_ip);
		if (matrix_inversion_method_ == "cholesky") {
			TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, den_mat_t, den_mat_t>(chol_fact_SigmaI_plus_ZtWZ_vecchia_, rand_vec_I_sim_post_, rand_vec_sim_post_, true);
			den_mat_t rand_vec_aux(num_ip, num_rand_vec_sim_post_);
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_2, rand_vec_I_2_sim_post_, rand_vec_aux, true);
			den_mat_t rand_vec_aux_2 = Bt_D_inv_B_cross_cov * rand_vec_aux;
			den_mat_t rand_vec_aux_3 = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(rand_vec_aux_2);
			rand_vec_sim_post_ += rand_vec_aux_3;
		}
		else if (matrix_inversion_method_ == "iterative") {
			CHECK(rand_vec_I_3_sim_post_.cols() == num_rand_vec_sim_post_);
			CHECK(rand_vec_I_3_sim_post_.rows() == dim_mode_);
			if (HasNegativeValueInformationLogLik()) {
				Log::REFatal("Sample_Posterior_LaplaceApprox_FSVA: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"Posterior sampling with iterative matrix inversion requires the square root of W ");
			}
			vec_t W_diag_sqrt = information_ll_.cwiseSqrt();
			vec_t D_sqrt = D_inv_rm_.diagonal().cwiseInverse().cwiseSqrt();
			vec_t W_D_inv, W_D_inv_inv, information_ll_inv;
			const den_mat_t* cross_cov_preconditioner = nullptr;
			if (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") {
				W_D_inv = (information_ll_ + D_inv_rm_.diagonal());
				W_D_inv_inv = W_D_inv.cwiseInverse();
				den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov = W_D_inv_inv.cwiseSqrt().asDiagonal() * D_inv_B_cross_cov_;
				den_mat_t B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
				CalcAtDA(B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov, nullptr, B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram);
				sigma_woodbury_woodbury_ = sigma_woodbury - B_t_D_inv_W_D_inv_inv_D_inv_B_cross_cov_gram;
				chol_fact_sigma_woodbury_woodbury_.compute(sigma_woodbury_woodbury_);
				CheckCholeskyFactorization(chol_fact_sigma_woodbury_woodbury_, "Laplace posterior-sampling Woodbury matrix");
				cross_cov_preconditioner = nullptr;
			}
			else if (cg_preconditioner_type_ == "fitc") {
				if (HasZeroValueInformationLogLik()) {
					Log::REFatal("Sample_Posterior_LaplaceApprox_FSVA: 0's found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
						"Posterior sampling with the iterative FITC preconditioner requires W to be invertible. Try using another preconditioner or the Cholesky decomposition ");
				}
				information_ll_inv.resize(dim_mode_);
				information_ll_inv.array() = information_ll_.array().inverse();
				cross_cov_preconditioner = re_comps_cross_cov_preconditioner_cluster_i[0]->GetSigmaPtr();
			}
			bool na_inf_flag_8 = false;
#pragma omp parallel for schedule(static) reduction(||:na_inf_flag_8)
			for (int i = 0; i < num_rand_vec_sim_post_; ++i) {
				vec_t rand_vec_pred_SigmaI_plus_W_inv;
				//z_i ~ N(0,Sigma) (not possible to sample directly from Sigma^{-1})
				vec_t Sigma_sqrt_rand_vec = chol_ip_cross_cov.transpose() * rand_vec_I_2_sim_post_.col(i);
				Sigma_sqrt_rand_vec += B_rm_.triangularView<Eigen::UpLoType::UnitLower>().solve(D_sqrt.cwiseProduct(rand_vec_I_sim_post_.col(i)));
				//z_i ~ N(0,Sigma^{-1})
				vec_t Bt_D_inv_Sigma_sqrt_rand_vec = B_t_D_inv_rm_ * (B_rm_ * Sigma_sqrt_rand_vec);
				vec_t Sigma_inv_Sigma_sqrt_rand_vec = Bt_D_inv_Sigma_sqrt_rand_vec - Bt_D_inv_B_cross_cov * chol_fact_sigma_woodbury.solve((*cross_cov).transpose() * Bt_D_inv_Sigma_sqrt_rand_vec);
				//z_i ~ N(0,(Sigma^{-1} + W))
				vec_t rand_vec_pred_SigmaI_plus_W = Sigma_inv_Sigma_sqrt_rand_vec + W_diag_sqrt.cwiseProduct(rand_vec_I_3_sim_post_.col(i));
				//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
				bool has_NA_or_Inf = false;
				if (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none") {
					CGFVIFLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv,
						chol_fact_sigma_woodbury_woodbury_, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_SigmaI_plus_W_inv, has_NA_or_Inf, cg_max_num_it_,
						true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true,
						cg_convergence_params_pred_);
				}
				else if (cg_preconditioner_type_ == "fitc") {
					vec_t rand_vec_pred_SigmaI_plus_W_inv_interim(dim_mode_);
					vec_t rhs_part1 = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rand_vec_pred_SigmaI_plus_W);
					vec_t rhs_part = D_inv_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve(rhs_part1);
					vec_t rhs_part2 = (*cross_cov) * (chol_fact_sigma_ip.solve((*cross_cov).transpose() * rand_vec_pred_SigmaI_plus_W));
					rand_vec_pred_SigmaI_plus_W = rhs_part + rhs_part2;
					CGVIFLaplace_Version_SigmaPlusWinvVec(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
						chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_SigmaI_plus_W_inv_interim, has_NA_or_Inf,
						cg_max_num_it_, true, cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, true,
						cg_convergence_params_pred_);
					rand_vec_pred_SigmaI_plus_W_inv = information_ll_inv.asDiagonal() * rand_vec_pred_SigmaI_plus_W_inv_interim;
				}
				if (has_NA_or_Inf) {
					na_inf_flag_8 = true;
				}
				rand_vec_sim_post_.col(i) = rand_vec_pred_SigmaI_plus_W_inv;
			}//end parallel loop
			HandleNAOrInfCGSimulation(na_inf_flag_8, __func__);
		}//end matrix_inversion_method_ == "iterative"
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end SamplePosterior_LaplaceApprox_FSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Sample_Posterior_LaplaceApprox_FITC(const den_mat_t* cross_cov,
		const vec_t& fitc_resid_diag) {
		CHECK(num_sets_re_ == 1);
		vec_t DW_plus_I_inv_diag = (information_ll_.array() * fitc_resid_diag.array() + 1.).matrix().cwiseInverse();
		vec_t D_div_DW_plus_I_sqrt = (DW_plus_I_inv_diag.array() * fitc_resid_diag.array()).sqrt().matrix();// = W^-1*(1-1/(DW+1))
		int num_ip = (int)(*cross_cov).cols();
		//sample iid normal random vectors
		if (!sampled_rand_vec_I_sim_post_) {
			rand_vec_I_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_sim_post_);
			rand_vec_I_2_sim_post_.resize(num_ip, num_rand_vec_sim_post_);
			GenRandVecNormalParallel(seed_rand_vec_trace_, cg_generator_counter_, rand_vec_I_2_sim_post_);
			rand_vec_sim_post_.resize(dim_mode_, num_rand_vec_sim_post_);
			if (reuse_rand_vec_I_sim_post_) {
				sampled_rand_vec_I_sim_post_ = true;
			}
		}//end !sampled_rand_vec_I_sim_post_
		CHECK(rand_vec_I_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_sim_post_.rows() == dim_mode_);
		CHECK(rand_vec_I_2_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_I_2_sim_post_.rows() == num_ip);
		CHECK(rand_vec_sim_post_.cols() == num_rand_vec_sim_post_);
		CHECK(rand_vec_sim_post_.rows() == dim_mode_);
		den_mat_t rand_vec_aux(num_ip, num_rand_vec_sim_post_);
		TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_dense_Newton_, rand_vec_I_2_sim_post_, rand_vec_aux, true);// ~ sigma_ip + Sigma_nm^T * D_plus_WI_inv_diag * Sigma_nm
		rand_vec_sim_post_ = D_div_DW_plus_I_sqrt.asDiagonal() * rand_vec_I_sim_post_ + DW_plus_I_inv_diag.asDiagonal() * ((*cross_cov) * rand_vec_aux);
		SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();
		rand_vec_sim_post_calculated_ = true;
	}//end Sample_Posterior_LaplaceApprox_FITC

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean() {
		if (!TwoNumbersAreEqual<double>(c_mult_sim_post_, 1.)) {
#pragma omp parallel for schedule(static)
			for (int j = 0; j < num_rand_vec_sim_post_; ++j) {
				rand_vec_sim_post_.col(j) *= c_mult_sim_post_;
			}
		}
		// Add mean
		if (add_mean_sim_post_) {
#pragma omp parallel for schedule(static)
			for (int j = 0; j < num_rand_vec_sim_post_; ++j) {
				rand_vec_sim_post_.col(j) += mode_;
			}
		}
	}//end SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::PredictLaplaceApproxFITC(const double* y_data,
		const int* y_data_int,
		const double* fixed_effects,
		const std::shared_ptr<den_mat_t> sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const den_mat_t* cross_cov,
		const vec_t& fitc_resid_diag,
		const den_mat_t& cross_cov_pred_ip,
		bool has_fitc_correction,
		const sp_mat_t& fitc_resid_pred_obs,
		vec_t& pred_mean,
		T_mat& pred_cov,
		vec_t& pred_var,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool calc_mode,
		bool GPU_use) {
		GPB_PHASE_TIMER("laplace_predict");
		if (calc_mode) {// Calculate mode and Cholesky factor 
			double mll;//approximate marginal likelihood. This is a by-product that is not used here.
			FindModePostRandEffCalcMLLFITC(y_data, y_data_int, fixed_effects, sigma_ip, chol_fact_sigma_ip,
				cross_cov, fitc_resid_diag, mll, GPU_use);
		}
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		if (can_use_first_deriv_log_like_for_pred_mean_) {
			pred_mean = cross_cov_pred_ip * (chol_fact_sigma_ip.solve((*cross_cov).transpose() * first_deriv_ll_));
			if (has_fitc_correction) {
				pred_mean += fitc_resid_pred_obs * first_deriv_ll_;
			}
		}
		else {
			Log::REFatal("PredictLaplaceApproxFITC: prediction is not yet implemented for the 'fitc' approximation for the likelihood '%s' ", likelihood_type_.c_str());
		}

		if (calc_pred_cov || calc_pred_var) {
			if (use_variance_correction_for_prediction_) {
				Log::REFatal("PredictLaplaceApproxFITC: The variance correction is not yet implemented ");
			}
			den_mat_t woodburry_part_sqrt = cross_cov_pred_ip.transpose();
			sp_mat_t resid_obs_inv_resid_pred_obs_t;
			if (has_fitc_correction) {
				if (HasZeroValueInformationLogLik()) {
					Log::REFatal("PredictLaplaceApproxFITC: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood ");
				}
				vec_t D_plus_WI_inv_diag = (fitc_resid_diag + information_ll_.cwiseInverse()).cwiseInverse();
				resid_obs_inv_resid_pred_obs_t = D_plus_WI_inv_diag.asDiagonal() * (fitc_resid_pred_obs.transpose());
				woodburry_part_sqrt -= (*cross_cov).transpose() * resid_obs_inv_resid_pred_obs_t;
			}
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_dense_Newton_, woodburry_part_sqrt, woodburry_part_sqrt, false);
			if (calc_pred_cov) {
				T_mat Maux;
				ConvertTo_T_mat_FromDense<T_mat>(woodburry_part_sqrt.transpose() * woodburry_part_sqrt, Maux);
				pred_cov += Maux;
				if (has_fitc_correction) {
					den_mat_t diag_correction = fitc_resid_pred_obs * resid_obs_inv_resid_pred_obs_t;
					T_mat diag_correction_T_mat;
					ConvertTo_T_mat_FromDense<T_mat>(diag_correction, diag_correction_T_mat);
					pred_cov -= diag_correction_T_mat;
				}
			}//end calc_pred_cov
			if (calc_pred_var) {
#pragma omp parallel for schedule(static)
				for (int i = 0; i < (int)pred_mean.size(); ++i) {
					pred_var[i] += woodburry_part_sqrt.col(i).array().square().sum();
				}
				if (has_fitc_correction) {
#pragma omp parallel for schedule(static)
					for (int i = 0; i < (int)pred_mean.size(); ++i) {
						pred_var[i] -= fitc_resid_pred_obs.row(i).dot(resid_obs_inv_resid_pred_obs_t.col(i));
					}
				}
			}//end calc_pred_var
		}//end calc_pred_cov || calc_pred_var
	}//end PredictLaplaceApproxFITC

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcVarLaplaceApproxOnlyOneGPCalculationsOnREScale(const std::shared_ptr<T_mat>& Sigma,
		vec_t& pred_var) {
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		pred_var = vec_t(dim_mode_);
		vec_t diag_ZtWZ_sqrt(information_ll_.size());
		if (HasNegativeValueInformationLogLik()) {
			Log::REFatal("CalcVarLaplaceApproxOnlyOneGPCalculationsOnREScale: Negative values found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
				"Cannot have negative values when using the numerically stable version of Rasmussen and Williams (2006) for mode finding ");
		}
		diag_ZtWZ_sqrt.array() = information_ll_.array().sqrt();
		T_mat L_inv_ZtWZ_sqrt_Sigma = diag_ZtWZ_sqrt.asDiagonal() * (*Sigma);
		TriangularSolveGivenCholesky<T_chol, T_mat, T_mat, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, L_inv_ZtWZ_sqrt_Sigma, L_inv_ZtWZ_sqrt_Sigma, false);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < dim_mode_; ++i) {
			pred_var[i] = (*Sigma).coeff(i, i) - L_inv_ZtWZ_sqrt_Sigma.col(i).squaredNorm();
		}
	}//end CalcVarLaplaceApproxOnlyOneGPCalculationsOnREScale

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcVarLaplaceApproxGroupedRE(vec_t& pred_var) {
		GPB_PHASE_TIMER("laplace_pred_var");
		CHECK(num_sets_re_ == 1);
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		pred_var = vec_t(dim_mode_);
		if (matrix_inversion_method_ == "iterative") {
			pred_var = vec_t::Zero(dim_mode_);
			//Variance reduction with the preconditioner P = P_sqrt * P_sqrt^T, P_sqrt is lower triangular
			const sp_mat_rm_t* P_sqrt_rm = nullptr;
			vec_t varred_global, c_cov, c_var, varred_determ;
			if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
				varred_global = vec_t::Zero(dim_mode_);
				c_cov = vec_t::Zero(dim_mode_);
				c_var = vec_t::Zero(dim_mode_);
				P_sqrt_rm = (cg_preconditioner_type_ == "incomplete_cholesky") ? &L_SigmaI_plus_ZtWZ_rm_ : &P_SSOR_L_D_sqrt_inv_rm_;
				//Deterministic: diag(P^(-1)), i.e. the squared norms of the columns of P_sqrt^(-1). P_sqrt^(-1) is not formed since it
				//	can have much more non-zeros than P_sqrt, e.g., for three or more crossed random effects
				sp_mat_rm_t Identity_rm(dim_mode_, dim_mode_);
				Identity_rm.setIdentity();
				CalcColSquaredNormsLInvRByRows(*P_sqrt_rm, Identity_rm, varred_determ);
			}
			int num_threads;
#ifdef _OPENMP
			num_threads = omp_get_max_threads();
#else
			num_threads = 1;
#endif
			bool na_inf_flag_9 = false;
			std::vector<vec_t> pred_var_of_thread(num_threads), varred_of_thread(num_threads), c_cov_of_thread(num_threads), c_var_of_thread(num_threads);
#pragma omp parallel
			{
				int thread_nb;
#ifdef _OPENMP
				thread_nb = omp_get_thread_num();
#else
				thread_nb = 0;
#endif
				vec_t& pred_var_private = pred_var_of_thread[thread_nb];
				vec_t& varred_private = varred_of_thread[thread_nb];
				vec_t& c_cov_private = c_cov_of_thread[thread_nb];
				vec_t& c_var_private = c_var_of_thread[thread_nb];
				pred_var_private = vec_t::Zero(dim_mode_);
				//Variance reduction
				if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
					varred_private = vec_t::Zero(dim_mode_);
					c_cov_private = vec_t::Zero(dim_mode_);
					c_var_private = vec_t::Zero(dim_mode_);
				}
#pragma omp for schedule(static) reduction(||:na_inf_flag_9)
				for (int i = 0; i < nsim_var_pred_; ++i) {
					//RV - Rademacher
					RNG_t rng = RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
					std::uniform_real_distribution<double> udist(0.0, 1.0);
					vec_t rand_vec_init(dim_mode_);
					double u;
					for (int j = 0; j < dim_mode_; j++) {
						u = udist(rng);
						if (u > 0.5) {
							rand_vec_init(j) = 1.;
						}
						else {
							rand_vec_init(j) = -1.;
						}
					}
					//Part 2: (Sigma^(-1) + Z^T W Z)^(-1) RV
					vec_t MInv_RV(dim_mode_);
					bool has_NA_or_Inf = false;
					int num_cg_steps_dummy;
					CGRandomEffectsVec(SigmaI_plus_ZtWZ_rm_, rand_vec_init, MInv_RV, has_NA_or_Inf,
						cg_max_num_it_, cg_delta_conv_pred_, true, ZERO_RHS_CG_THRESHOLD, true, cg_preconditioner_type_,
						L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps_dummy,
						cg_convergence_params_pred_);
					if (has_NA_or_Inf) {
						na_inf_flag_9 = true;
					}
					//Part 2: RV o (Sigma^(-1) + Z^T W Z)^(-1) RV
					vec_t pred_var_iter = MInv_RV.cwiseProduct(rand_vec_init);
					pred_var_private += pred_var_iter;
					//Variance reduction
					if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
						//Stochastic: P_sqrt^(-T) P_sqrt^(-1) RV
						vec_t P_sqrt_inv_RV = P_sqrt_rm->triangularView<Eigen::Lower>().solve(rand_vec_init);
						vec_t rand_vec_varred = P_sqrt_rm->transpose().template triangularView<Eigen::Upper>().solve(P_sqrt_inv_RV);
						vec_t varred_iter = rand_vec_varred.cwiseProduct(rand_vec_init);
						varred_private += varred_iter;
						c_cov_private += varred_iter.cwiseProduct(pred_var_iter);
						c_var_private += varred_iter.cwiseProduct(varred_iter);
					}
				} //end for loop
			} //end #pragma omp parallel
			AddPartialSumsOfThreads(pred_var_of_thread, pred_var);
			//Variance reduction
			if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
				AddPartialSumsOfThreads(varred_of_thread, varred_global);
				AddPartialSumsOfThreads(c_cov_of_thread, c_cov);
				AddPartialSumsOfThreads(c_var_of_thread, c_var);
			}
			HandleNAOrInfCGSimulation(na_inf_flag_9, __func__);
			pred_var /= nsim_var_pred_;
			//Variance reduction
			if (cg_preconditioner_type_ == "incomplete_cholesky" || cg_preconditioner_type_ == "ssor") {
				varred_global /= nsim_var_pred_;
				c_cov /= nsim_var_pred_;
				c_var /= nsim_var_pred_;
				//optimal c
				c_cov -= varred_global.cwiseProduct(pred_var);
				c_var -= varred_global.cwiseProduct(varred_global);
				vec_t c_opt = c_cov.array() / c_var.array();
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < c_opt.size(); ++i) {
					if (c_var.coeffRef(i) == 0) {
						c_opt[i] = 1;
					}
				}
				pred_var += c_opt.cwiseProduct(varred_determ - varred_global);
			}
		} //end iterative
		else { //begin Cholesky
			pred_var = SparseInverseEntries(chol_fact_SigmaI_plus_ZtWZ_grouped_.CholFactMatrix(),
				chol_fact_SigmaI_plus_ZtWZ_grouped_.permutationP().indices()).Diagonal();
		} //end Cholesky
	}//end CalcVarLaplaceApproxGroupedRE

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcVarLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(vec_t& pred_var) {
		GPB_PHASE_TIMER("laplace_pred_var");
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		pred_var = vec_t(dim_mode_);
		pred_var.array() = diag_SigmaI_plus_ZtWZ_.array().inverse();
	}//end CalcVarLaplaceApproxOnlyOneGroupedRECalculationsOnREScale

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcVarLaplaceApproxVecchia(vec_t& pred_var,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i) {
		GPB_PHASE_TIMER("laplace_pred_var");
		if (na_or_inf_during_last_call_to_find_mode_) {
			LogFatalNAOrInfModeFinding();
		}
		CHECK(mode_has_been_calculated_);
		pred_var = vec_t(dim_mode_);
		//Version Simulation
		if (matrix_inversion_method_ == "iterative") {
			CHECK(num_sets_re_ == 1);
			pred_var = vec_t::Zero(dim_mode_);
			// see 'PredictLaplaceApproxVecchia()' for the case that W has negative values
			const bool information_has_negative_values = HasNegativeValueInformationLogLik();
			if (information_has_negative_values && PreconditionerRequiresPositiveInformation()) {
				Log::REFatal("CalcVarLaplaceApproxVecchia: %s", MessageNegativeInformationPreconditioner().c_str());
			}
			vec_t W_diag_sqrt = information_ll_.cwiseMax(0.).cwiseSqrt();
			vec_t W_neg_diag_sqrt;
			if (information_has_negative_values) {
				W_neg_diag_sqrt = (-information_ll_).cwiseMax(0.).cwiseSqrt();
			}
			sp_mat_rm_t B_t_D_inv_sqrt_rm = B_rm_.transpose() * (D_inv_rm_.cwiseSqrt());
			int num_threads;
#ifdef _OPENMP
			num_threads = omp_get_max_threads();
#else
			num_threads = 1;
#endif
			bool na_inf_flag_10 = false;
			std::vector<vec_t> pred_var_of_thread(num_threads);
#pragma omp parallel
			{
				int thread_nb;
#ifdef _OPENMP
				thread_nb = omp_get_thread_num();
#else
				thread_nb = 0;
#endif
				vec_t& pred_var_private = pred_var_of_thread[thread_nb];
				pred_var_private = vec_t::Zero(dim_mode_);
#pragma omp for schedule(static) reduction(||:na_inf_flag_10)
				for (int i = 0; i < nsim_var_pred_; ++i) {
					//z_i ~ N(0,I)
					RNG_t rng = RNGForPredictiveVarianceSimulation(seed_rand_vec_trace_, i);
					std::normal_distribution<double> ndist(0.0, 1.0);
					vec_t rand_vec_pred_I_1(dim_mode_), rand_vec_pred_I_2(dim_mode_);
					for (int j = 0; j < dim_mode_; j++) {
						rand_vec_pred_I_1(j) = ndist(rng);
						rand_vec_pred_I_2(j) = ndist(rng);
					}
					//z_i ~ N(0,(Sigma^{-1} + W))
					vec_t rand_vec_pred_SigmaI_plus_W = B_t_D_inv_sqrt_rm * rand_vec_pred_I_1 + W_diag_sqrt.cwiseProduct(rand_vec_pred_I_2);
					vec_t rand_vec_pred_SigmaI_plus_W_inv(dim_mode_);
					//z_i ~ N(0,(Sigma^{-1} + W)^{-1})
					bool has_NA_or_Inf = false;
					Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rand_vec_pred_SigmaI_plus_W, rand_vec_pred_SigmaI_plus_W_inv, true, has_NA_or_Inf, /*for_prediction=*/true);
					if (has_NA_or_Inf) {
						na_inf_flag_10 = true;
					}
					pred_var_private += rand_vec_pred_SigmaI_plus_W_inv.cwiseProduct(rand_vec_pred_SigmaI_plus_W_inv);
					if (information_has_negative_values) {
						vec_t rand_vec_pred_W_neg(dim_mode_);
						for (int j = 0; j < dim_mode_; j++) {
							rand_vec_pred_W_neg(j) = W_neg_diag_sqrt[j] * ndist(rng);
						}
						vec_t rand_vec_pred_W_neg_SigmaI_plus_W_inv(dim_mode_);
						bool has_NA_or_Inf_W_neg = false;
						Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rand_vec_pred_W_neg, rand_vec_pred_W_neg_SigmaI_plus_W_inv, true, has_NA_or_Inf_W_neg, /*for_prediction=*/true);
						if (has_NA_or_Inf_W_neg) {
							na_inf_flag_10 = true;
						}
						pred_var_private -= rand_vec_pred_W_neg_SigmaI_plus_W_inv.cwiseProduct(rand_vec_pred_W_neg_SigmaI_plus_W_inv);
					}
				}// end for loop
			}// end #pragma omp parallel
			AddPartialSumsOfThreads(pred_var_of_thread, pred_var);
			HandleNAOrInfCGSimulation(na_inf_flag_10, __func__);
			pred_var /= nsim_var_pred_;
			if (information_has_negative_values) SetNegativeVarianceEstimatesToZero(pred_var, "CalcVarLaplaceApproxVecchia");
		} //end Version Simulation
		else {
			CholFactSigmaIPlusWVecchiaOnCPU();
			pred_var = SparseInverseEntries(chol_fact_SigmaI_plus_ZtWZ_vecchia_.CholFactMatrix(),
				chol_fact_SigmaI_plus_ZtWZ_vecchia_.permutationP().indices()).Diagonal();
		}
	}//end CalcVarLaplaceApproxVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLogDetStochFSVA(const data_size_t& num_data,
		const int& cg_max_num_it_tridiag,
		const chol_den_mat_t& chol_fact_sigma_woodbury,
		const den_mat_t& chol_ip_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
		const den_mat_t* cross_cov,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
		const vec_t& W_D_inv_inv,
		const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
		const vec_t& W_D_inv,
		bool& has_NA_or_Inf,
		double& log_det_Sigma_W_plus_I) {
		log_det_Sigma_W_plus_I = 0.;
		CHECK(rand_vec_trace_I_.cols() == num_rand_vec_trace_);
		std::vector<vec_t> Tdiags_W_SigmaI(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag));
		std::vector<vec_t> Tsubdiags_W_SigmaI(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag - 1));
		if (cg_preconditioner_type_ == "fitc") {
			const den_mat_t* cross_cov_preconditioner = re_comps_cross_cov_preconditioner_cluster_i[0]->GetSigmaPtr();
			const int64_t cross_cov_preconditioner_version = re_comps_cross_cov_preconditioner_cluster_i[0]->SigmaVersion();
			if (HasNegativeValueInformationLogLik()) {
				Log::REFatal("CalcLogDetStochFSVA: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"Stochastic evaluation of the Laplace determinant with the 'fitc' preconditioner requires log(W) ");
			}
			if (HasZeroValueInformationLogLik()) {
				Log::REFatal("CalcLogDetStochFSVA: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
					"This is not permitted for the VIF approximation and iterative methods with the '%s' preconditioner. Try using the 'vifdu' preconditioner or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
			}
			const vec_t information_ll_inv = information_ll_.cwiseInverse();
			if (!TryCGTridiagVIFLaplaceSigmaPlusWinvGPU(information_ll_inv, chol_ip_cross_cov, cross_cov_preconditioner, cross_cov_preconditioner_version,
				Tdiags_W_SigmaI, Tsubdiags_W_SigmaI, has_NA_or_Inf, num_data, cg_max_num_it_tridiag)) {
				CGTridiagVIFLaplace_Version_SigmaPlusWinv(information_ll_inv, D_inv_B_rm_, B_rm_, chol_fact_woodbury_preconditioner_,
					chol_ip_cross_cov, cross_cov_preconditioner, diagonal_approx_inv_preconditioner_, rand_vec_trace_I_, Tdiags_W_SigmaI, Tsubdiags_W_SigmaI, SigmaI_plus_W_inv_Z_,
					has_NA_or_Inf, num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_, cg_preconditioner_type_,
					cg_convergence_params_);
			}
		}
		else if (!TryCGTridiagVIFLaplaceGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, Tdiags_W_SigmaI,
			Tsubdiags_W_SigmaI, has_NA_or_Inf, num_data, cg_max_num_it_tridiag)) {
			CGTridiagVIFLaplace(information_ll_, B_rm_, B_t_D_inv_rm_, chol_fact_sigma_woodbury, cross_cov, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury,
				rand_vec_trace_I_, Tdiags_W_SigmaI, Tsubdiags_W_SigmaI, SigmaI_plus_W_inv_Z_, has_NA_or_Inf, num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_,
				cg_preconditioner_type_,
				cg_convergence_params_);
		}
		//'Tdiags_W_SigmaI' / 'Tsubdiags_W_SigmaI' are only fully valid if the CG did not find an
		//	NA or Inf. The caller sets the log-likelihood to NA in that case anyway
		if (!has_NA_or_Inf) {
			LogDetStochTridiag(Tdiags_W_SigmaI, Tsubdiags_W_SigmaI, log_det_Sigma_W_plus_I, num_data, num_rand_vec_trace_);
			// a non-positive eigenvalue of a Lanczos tridiagonal matrix shows that Sigma^-1 + W is not positive definite, which
			//	can happen if W has negative values (observed Hessian) and the mode is not a local maximum
			if (!std::isfinite(log_det_Sigma_W_plus_I)) {
				has_NA_or_Inf = true;
			}
		}
		if (!has_NA_or_Inf) {
			if (cg_preconditioner_type_ == "fitc") {
				log_det_Sigma_W_plus_I -= 2. * LogDetCholFactor(chol_fact_sigma_ip_preconditioner);
				log_det_Sigma_W_plus_I += information_ll_.array().log().sum();
				log_det_Sigma_W_plus_I += 2. * LogDetCholFactor(chol_fact_woodbury_preconditioner_);
				log_det_Sigma_W_plus_I += diagonal_approx_preconditioner_.array().log().sum();
			}
			else {
				log_det_Sigma_W_plus_I -= 2. * LogDetCholFactor(chol_fact_sigma_ip) + D_inv_rm_.diagonal().array().log().sum();
				if (cg_preconditioner_type_ == "vifdu") {
					log_det_Sigma_W_plus_I += W_D_inv.array().log().sum() + 2. * LogDetCholFactor(chol_fact_sigma_woodbury_woodbury);
				}
				else {
					log_det_Sigma_W_plus_I += 2. * LogDetCholFactor(chol_fact_sigma_woodbury);
				}
			}
		}
	}//end CalcLogDetStochFSVA

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Inv_SigmaI_plus_ZtWZ_Vecchia_iterative(int cg_max_num_it,
		den_mat_t& I_k_plus_Sigma_L_kt_W_Sigma_L_k,
		const sp_mat_t& SigmaI,
		sp_mat_t& SigmaI_plus_W,
		const sp_mat_t& B,
		bool& has_NA_or_Inf,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		data_size_t cluster_i,
		REModelTemplate<T_mat, T_chol>* re_model,
		const vec_t& rhs,
		vec_t& SigmaI_plus_ZtWZ_inv_rhs,
		bool initialize_to_zero,
		bool calculate_preconditioners,
		bool for_prediction) {
		const CGConvergenceParams& conv_params = for_prediction ? cg_convergence_params_pred_ : cg_convergence_params_;
		const double delta_conv = for_prediction ? cg_delta_conv_pred_ : cg_delta_conv_;
		if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
			if (calculate_preconditioners && HasNegativeValueInformationLogLik()) {
				Log::REFatal("Inv_SigmaI_plus_ZtWZ_Vecchia_iterative: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"The '%s' preconditioner is based on a positive-definite W^(-1) formulation. Try another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
			}
			if (calculate_preconditioners && HasZeroValueInformationLogLik()) {
				Log::REFatal("Inv_SigmaI_plus_ZtWZ_Vecchia_iterative: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
					"The '%s' preconditioner is based on W^(-1). Try another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
			}
			if (calculate_preconditioners && InformationLogLikHasNonInvertibleValue()) {
				// the system (W^(-1) + Sigma) u' = Sigma rhs is solved here, which requires W^(-1) to be finite
				has_NA_or_Inf = true;
				failed_cholesky_mode_finding_message_ = MessageWithPotentialFisherLaplaceHint(__func__, MessageNonInvertibleInformationPreconditioner().c_str());
			}
			else if ((information_ll_.array() > 1e10).any() && calculate_preconditioners) {
				has_NA_or_Inf = true;// the inversion of the preconditioner with the Woodbury identity can be numerically unstable when information_ll_ is very large
			}
			else {
				const den_mat_t* cross_cov = nullptr;
				if (cg_preconditioner_type_ == "fitc") {
					cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				}
				if (calculate_preconditioners) {
					if (cg_preconditioner_type_ == "pivoted_cholesky") {
						I_k_plus_Sigma_L_kt_W_Sigma_L_k.setIdentity();
						I_k_plus_Sigma_L_kt_W_Sigma_L_k += Sigma_L_k_.transpose() * information_ll_.asDiagonal() * Sigma_L_k_;
						chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_.compute(I_k_plus_Sigma_L_kt_W_Sigma_L_k);
						CheckCholeskyFactorization(chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_, "Vecchia iterative pivoted-Cholesky preconditioner");
					}
					else if (cg_preconditioner_type_ == "fitc") {
						if (HasZeroValueInformationLogLik()) {
							Log::REFatal("Inv_SigmaI_plus_ZtWZ_Vecchia_iterative: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
								"This is not permitted for the Vecchia approximation and iterative methods with the '%s' preconditioner. Try using another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
						}
						diagonal_approx_preconditioner_ = information_ll_.cwiseInverse();
						AddFITCResidualDiagonal(*(re_comps_cross_cov_cluster_i[0]), sigma_ip_stable_, chol_ip_cross_cov_, diagonal_approx_preconditioner_);
						diagonal_approx_inv_preconditioner_ = diagonal_approx_preconditioner_.cwiseInverse();
						den_mat_t sigma_woodbury;
						CalcAtDA(*cross_cov, &diagonal_approx_inv_preconditioner_, sigma_woodbury);
						sigma_woodbury += sigma_ip_stable_;
						chol_fact_woodbury_preconditioner_.compute(sigma_woodbury);
						CheckCholeskyFactorization(chol_fact_woodbury_preconditioner_, "Vecchia iterative FITC preconditioner");
						++fitc_preconditioner_version_;
					}
					else if (cg_preconditioner_type_ == "vecchia_response") {
						sp_mat_t B_vecchia;
						if (HasZeroValueInformationLogLik()) {
							Log::REFatal("Inv_SigmaI_plus_ZtWZ_Vecchia_iterative: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
								"This is not permitted for the Vecchia approximation and iterative methods with the '%s' preconditioner. Try using another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
						}
						vec_t pseudo_nugget = information_ll_.cwiseInverse();
						re_model->CalcVecchiaApproxLatentAddDiagonal(cluster_i, B_vecchia, D_inv_vecchia_pc_, pseudo_nugget.data());
						B_vecchia_pc_rm_ = sp_mat_rm_t(B_vecchia);
					}
				}//end calculate_preconditioners
				int num_cg_steps = 0;
				bool cg_converged = true;
				CGVecchiaLaplace_Version_SigmaPlusWinvVec(information_ll_, B_rm_, B_t_D_inv_rm_.transpose(), rhs, SigmaI_plus_ZtWZ_inv_rhs, has_NA_or_Inf,
					cg_max_num_it, initialize_to_zero, delta_conv, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_, Sigma_L_k_,
					chol_fact_woodbury_preconditioner_, cross_cov, diagonal_approx_inv_preconditioner_, B_vecchia_pc_rm_, D_inv_vecchia_pc_, false,
					conv_params, &num_cg_steps, &cg_converged);
				RecordCGRun(num_cg_steps, cg_converged, has_NA_or_Inf, false);
			}
		}//end cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc"
		else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
			if (calculate_preconditioners) {
				if (cg_preconditioner_type_ == "vadu") {
					GPB_PHASE_TIMER("vadu_preconditioner");
					ScaleRows(D_inv_rm_.diagonal() + InformationForPreconditioner(), B_rm_, D_inv_plus_W_B_rm_);
					++vadu_preconditioner_version_;
				}
				else if (cg_preconditioner_type_ == "incomplete_cholesky") {
					SigmaI_plus_W = SigmaI;
					SigmaI_plus_W.diagonal().array() += InformationForPreconditioner().array();
					ReverseIncompleteCholeskyFactorization(SigmaI_plus_W, B, L_SigmaI_plus_W_rm_);
				}
			}//end calculate_preconditioners
			int num_cg_steps = 0;
			bool cg_converged = true;
#ifdef GPBOOST_PHASE_TIMERS
			const vec_t u_init_for_export = SigmaI_plus_ZtWZ_inv_rhs;
#endif
			if (!TryCGVecchiaLaplaceVecGPU(rhs, SigmaI_plus_ZtWZ_inv_rhs, has_NA_or_Inf, cg_max_num_it, initialize_to_zero, delta_conv,
				conv_params, num_cg_steps, cg_converged)) {
				CGVecchiaLaplaceVec(information_ll_, B_rm_, B_t_D_inv_rm_, rhs, SigmaI_plus_ZtWZ_inv_rhs, has_NA_or_Inf,
					cg_max_num_it, initialize_to_zero, delta_conv, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, D_inv_plus_W_B_rm_, L_SigmaI_plus_W_rm_, false,
					conv_params, nullptr, &num_cg_steps, &cg_converged);
			}
			RecordCGRun(num_cg_steps, cg_converged, has_NA_or_Inf, false);
#ifdef GPBOOST_PHASE_TIMERS
			OperatorExport::ExportCGVecchiaLaplace("cg_vec_vecchia_laplace", information_ll_, B_rm_, B_t_D_inv_rm_, D_inv_rm_.diagonal(),
				rhs, initialize_to_zero ? nullptr : &u_init_for_export, cg_preconditioner_type_, D_inv_plus_W_B_rm_, L_SigmaI_plus_W_rm_,
				cg_max_num_it, delta_conv, conv_params, num_cg_steps, has_NA_or_Inf, std::numeric_limits<double>::quiet_NaN());
#endif
		}
		else {
			Log::REFatal("Inv_SigmaI_plus_ZtWZ_Vecchia_iterative: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
		}
	}//end Inv_SigmaI_plus_ZtWZ_Vecchia_iterative

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(int cg_max_num_it,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const vec_t& rhs,
		vec_t& SigmaI_plus_ZtWZ_inv_rhs,
		bool initialize_to_zero,
		bool& has_NA_or_Inf,
		bool for_prediction) {
		den_mat_t d1{};
		sp_mat_t  d2{}, d3{}, d4{};
		REModelTemplate<T_mat, T_chol>* model = nullptr;
		Inv_SigmaI_plus_ZtWZ_Vecchia_iterative(cg_max_num_it, d1, d2, d3, d4, has_NA_or_Inf,
			re_comps_cross_cov_cluster_i, 0, model, rhs, SigmaI_plus_ZtWZ_inv_rhs, initialize_to_zero, false,
			for_prediction);
	}//end Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLogDetStochVecchia(const data_size_t& num_data,
		const int& cg_max_num_it_tridiag,
		den_mat_t& I_k_plus_Sigma_L_kt_W_Sigma_L_k,
		const sp_mat_t& SigmaI,
		sp_mat_t& SigmaI_plus_W,
		const sp_mat_t& B,
		bool& has_NA_or_Inf,
		double& log_det_Sigma_W_plus_I,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		data_size_t cluster_i,
		REModelTemplate<T_mat, T_chol>* re_model) {
		CHECK(rand_vec_trace_I_.cols() == num_rand_vec_trace_);
		CHECK(rand_vec_trace_P_.cols() == num_rand_vec_trace_);
		if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
			if (HasNegativeValueInformationLogLik()) {
				Log::REFatal("CalcLogDetStochVecchia: Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). "
					"Stochastic evaluation of the Laplace determinant with the '%s' preconditioner requires W to be positive ", cg_preconditioner_type_.c_str());
			}
			if (HasZeroValueInformationLogLik()) {
				Log::REFatal("CalcLogDetStochVecchia: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
					"This is not permitted when using the Vecchia approximation and iterative methods with the '%s' preconditioner. Try using another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
			}
			const den_mat_t* cross_cov = nullptr;
			std::vector<vec_t> Tdiags_PI_WI_plus_Sigma(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag));
			std::vector<vec_t> Tsubdiags_PI_WI_plus_Sigma(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag - 1));
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				CHECK(rand_vec_trace_I2_.cols() == num_rand_vec_trace_);
				CHECK(rand_vec_trace_I2_.rows() == Sigma_L_k_.cols());
				//Get random vectors (z_1, ..., z_t) with Cov(z_i) = P:
				//For P = W^(-1) + Sigma_L_k Sigma_L_k^T: z_i = W^(-1/2) r_j + Sigma_L_k r_i, where r_i, r_j ~ N(0,I)
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					rand_vec_trace_P_.col(i) = Sigma_L_k_ * rand_vec_trace_I2_.col(i) + ((information_ll_.cwiseInverse().cwiseSqrt()).array() * rand_vec_trace_I_.col(i).array()).matrix();
				}
				if (information_changes_after_mode_finding_) {
					I_k_plus_Sigma_L_kt_W_Sigma_L_k.setIdentity();
					I_k_plus_Sigma_L_kt_W_Sigma_L_k += Sigma_L_k_.transpose() * information_ll_.asDiagonal() * Sigma_L_k_;
					chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_.compute(I_k_plus_Sigma_L_kt_W_Sigma_L_k);
					CheckCholeskyFactorization(chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_, "Vecchia iterative pivoted-Cholesky determinant preconditioner");
				}
			}
			else if (cg_preconditioner_type_ == "fitc") {
				CHECK(rand_vec_trace_I2_.cols() == num_rand_vec_trace_);
				CHECK(rand_vec_trace_I2_.rows() == chol_ip_cross_cov_.rows());
				cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				//Get random vectors (z_1, ..., z_t) with Cov(z_i) = P:
				//For P = W^(-1) + chol_ip_cross_cov^T chol_ip_cross_cov: z_i = W^(-1/2) r_j + chol_ip_cross_cov^T r_i, where r_i, r_j ~ N(0,I)
				if (information_changes_after_mode_finding_) {
					diagonal_approx_preconditioner_ = information_ll_.cwiseInverse();
					AddFITCResidualDiagonal(*(re_comps_cross_cov_cluster_i[0]), sigma_ip_stable_, chol_ip_cross_cov_, diagonal_approx_preconditioner_);
					diagonal_approx_inv_preconditioner_ = diagonal_approx_preconditioner_.cwiseInverse();
					den_mat_t sigma_woodbury;
					CalcAtDA(*cross_cov, &diagonal_approx_inv_preconditioner_, sigma_woodbury);
					sigma_woodbury += sigma_ip_stable_;
					chol_fact_woodbury_preconditioner_.compute(sigma_woodbury);
					CheckCholeskyFactorization(chol_fact_woodbury_preconditioner_, "Vecchia iterative FITC determinant preconditioner");
					++fitc_preconditioner_version_;
				}
				rand_vec_trace_P_ = chol_ip_cross_cov_.transpose() * rand_vec_trace_I2_ + diagonal_approx_preconditioner_.cwiseSqrt().asDiagonal() * rand_vec_trace_I_;
			}
			else if (cg_preconditioner_type_ == "vecchia_response") {
				//For P = B^T D^(-1) B: z_i = B^T D^(-0.5) r_i, where r_i ~ N(0,I)					
				if (information_changes_after_mode_finding_) {
					sp_mat_t B_vecchia;
					vec_t pseudo_nugget = information_ll_.cwiseInverse();
					re_model->CalcVecchiaApproxLatentAddDiagonal(cluster_i, B_vecchia, D_inv_vecchia_pc_, pseudo_nugget.data());
					B_vecchia_pc_rm_ = sp_mat_rm_t(B_vecchia);
				}
				vec_t D_sqrt_vecchia_pc = D_inv_vecchia_pc_.diagonal().cwiseInverse().cwiseSqrt();
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					rand_vec_trace_P_.col(i) = (B_vecchia_pc_rm_.template triangularView<Eigen::UpLoType::UnitLower>()).solve(D_sqrt_vecchia_pc.asDiagonal() * (rand_vec_trace_I_.col(i)));
				}
			}
			int num_cg_steps = 0;
			bool cg_converged = true;
			CGTridiagVecchiaLaplace_Version_SigmaPlusWinv(information_ll_, B_rm_, B_t_D_inv_rm_.transpose(), rand_vec_trace_P_, Tdiags_PI_WI_plus_Sigma, Tsubdiags_PI_WI_plus_Sigma,
				WI_plus_Sigma_inv_Z_, has_NA_or_Inf, num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_, cg_preconditioner_type_,
				chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_, Sigma_L_k_, chol_fact_woodbury_preconditioner_, cross_cov, diagonal_approx_inv_preconditioner_, B_vecchia_pc_rm_, D_inv_vecchia_pc_,
				cg_convergence_params_, &num_cg_steps, &cg_converged);
			RecordCGRun(num_cg_steps, cg_converged, has_NA_or_Inf, true);
			if (!has_NA_or_Inf) {
				double ldet_PI_WI_plus_Sigma;
				LogDetStochTridiag(Tdiags_PI_WI_plus_Sigma, Tsubdiags_PI_WI_plus_Sigma, ldet_PI_WI_plus_Sigma, num_data, num_rand_vec_trace_);
				//log|Sigma W + I| = log|P^(-1) (W^(-1) + Sigma)| + log|W| + log|P|
				log_det_Sigma_W_plus_I = ldet_PI_WI_plus_Sigma + information_ll_.array().log().sum();
				if (cg_preconditioner_type_ == "pivoted_cholesky") {
					// log|P| = log|I_k + Sigma_L_k^T W Sigma_L_k| + log|W^(-1)| + log|I_k|, log|I_k| = 0
					log_det_Sigma_W_plus_I += 2 * LogDetCholFactor(chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_) - information_ll_.array().log().sum();
				}
				else if (cg_preconditioner_type_ == "fitc") {
					// log|P| = log|Woodburry| - log|Sigma_m| - log|D^-1|
					log_det_Sigma_W_plus_I += 2. * LogDetCholFactor(chol_fact_woodbury_preconditioner_) -
						2. * LogDetCholFactor(chol_fact_sigma_ip_) -
						diagonal_approx_inv_preconditioner_.array().log().sum();
				}
				else if (cg_preconditioner_type_ == "vecchia_response") {
					log_det_Sigma_W_plus_I -= D_inv_vecchia_pc_.diagonal().array().log().sum();
				}
			}
		}//end cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response"
		else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
			vec_t D_inv_plus_W_diag;
			std::vector<vec_t> Tdiags_PI_SigmaI_plus_W(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag));
			std::vector<vec_t> Tsubdiags_PI_SigmaI_plus_W(num_rand_vec_trace_, vec_t(cg_max_num_it_tridiag - 1));
			//Get random vectors (z_1, ..., z_t) with Cov(z_i) = P:
			if (cg_preconditioner_type_ == "vadu") {
				GPB_PHASE_TIMER("slq_probe_vectors_and_preconditioner");
				//For P = B^T (D^(-1) + W) B: z_i = B^T (D^(-1) + W)^0.5 r_i, where r_i ~ N(0,I)
				D_inv_plus_W_diag = D_inv_rm_.diagonal() + InformationForPreconditioner();
				CalcBtDX(B_rm_, D_inv_plus_W_diag.cwiseSqrt(), rand_vec_trace_I_, rand_vec_trace_P_);
				ScaleRows(D_inv_plus_W_diag, B_rm_, D_inv_plus_W_B_rm_);
				++vadu_preconditioner_version_;
			}
			else if (cg_preconditioner_type_ == "incomplete_cholesky") {
				//Update P with latest W
				if (information_changes_after_mode_finding_) {
					SigmaI_plus_W = SigmaI;
					SigmaI_plus_W.diagonal().array() += InformationForPreconditioner().array();
					ReverseIncompleteCholeskyFactorization(SigmaI_plus_W, B, L_SigmaI_plus_W_rm_);
				}
				//For P = L^T L: z_i = L^T r_i, where r_i ~ N(0,I)
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					rand_vec_trace_P_.col(i) = L_SigmaI_plus_W_rm_.transpose() * rand_vec_trace_I_.col(i);
				}
			}
			int num_cg_steps = 0;
			bool cg_converged = true;
			if (!TryCGTridiagVecchiaLaplaceGPU(Tdiags_PI_SigmaI_plus_W, Tsubdiags_PI_SigmaI_plus_W, has_NA_or_Inf, num_data, cg_max_num_it_tridiag,
				num_cg_steps, cg_converged)) {
				CGTridiagVecchiaLaplace(information_ll_, B_rm_, B_t_D_inv_rm_, rand_vec_trace_P_, Tdiags_PI_SigmaI_plus_W, Tsubdiags_PI_SigmaI_plus_W,
					SigmaI_plus_W_inv_Z_, has_NA_or_Inf, num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_, cg_preconditioner_type_, D_inv_plus_W_B_rm_, L_SigmaI_plus_W_rm_,
					cg_convergence_params_, &num_cg_steps, &cg_converged);
			}
			RecordCGRun(num_cg_steps, cg_converged, has_NA_or_Inf, true);
			if (!has_NA_or_Inf) {
				double ldet_PI_SigmaI_plus_W;
				LogDetStochTridiag(Tdiags_PI_SigmaI_plus_W, Tsubdiags_PI_SigmaI_plus_W, ldet_PI_SigmaI_plus_W, num_data, num_rand_vec_trace_);
				// A non-positive eigenvalue of a Lanczos tridiagonal matrix shows that Sigma^-1 + W is not positive definite,
				//	which can happen if W has negative values (observed Hessian) and the mode is not a local maximum
				if (!std::isfinite(ldet_PI_SigmaI_plus_W)) {
					has_NA_or_Inf = true;
				}
				//log|Sigma W + I| = log|P^(-1) (Sigma^(-1) + W)| + log|P| + log|Sigma|
				log_det_Sigma_W_plus_I = ldet_PI_SigmaI_plus_W - D_inv_rm_.diagonal().array().log().sum();
				if (cg_preconditioner_type_ == "vadu") {
					//log|P| = log|B^T (D^(-1) + W) B| = log|(D^(-1) + W)|
					log_det_Sigma_W_plus_I += D_inv_plus_W_diag.array().log().sum();
				}
				else if (cg_preconditioner_type_ == "incomplete_cholesky") {
					//log|P| = log|L^T L|
					log_det_Sigma_W_plus_I += 2 * (L_SigmaI_plus_W_rm_.diagonal().array().log().sum());
				}
			}
#ifdef GPBOOST_PHASE_TIMERS
			OperatorExport::ExportCGVecchiaLaplace("cg_tridiag_vecchia_laplace", information_ll_, B_rm_, B_t_D_inv_rm_, D_inv_rm_.diagonal(),
				rand_vec_trace_P_, nullptr, cg_preconditioner_type_, D_inv_plus_W_B_rm_, L_SigmaI_plus_W_rm_, cg_max_num_it_tridiag,
				cg_delta_conv_, cg_convergence_params_, num_cg_steps, has_NA_or_Inf, log_det_Sigma_W_plus_I);
#endif
		}
		else {
			Log::REFatal("CalcLogDetStochVecchia: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
		}
	}//end CalcLogDetStochVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLogDetStochDerivModeVecchia(const vec_t& deriv_information_diag_loc_par,
		const data_size_t& num_data,
		vec_t& d_log_det_Sigma_W_plus_I_d_mode,
		vec_t& D_inv_plus_W_inv_diag,
		vec_t& diag_WI,
		den_mat_t& PI_Z,
		den_mat_t& WI_PI_Z,
		den_mat_t& WI_WI_plus_Sigma_inv_Z,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		bool GPU_use) const {
		den_mat_t Z_PI_P_deriv_PI_Z;
		vec_t tr_PI_P_deriv_vec, c_opt;
		den_mat_t W_deriv_rep;
		if (grad_information_wrt_mode_non_zero_) {
			W_deriv_rep = deriv_information_diag_loc_par.replicate(1, num_rand_vec_trace_);
		}
		if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
			const den_mat_t* cross_cov = nullptr;
			den_mat_t Z_WI_plus_Sigma_inv_WI_deriv_PI_Z;
			vec_t tr_WI_plus_Sigma_inv_WI_deriv;
			if (HasZeroValueInformationLogLik()) {
				Log::REFatal("CalcLogDetStochDerivModeVecchia: 0's found in the (diagonal) Hessian (or Fisher information) of the negative log-likelihood. "
					"This is not permitted when using the Vecchia approximation and iterative methods with the '%s' preconditioner. Try using another preconditioner (e.g. 'vadu') or the Cholesky decomposition ", cg_preconditioner_type_.c_str());
			}
			diag_WI = information_ll_.cwiseInverse();
			WI_WI_plus_Sigma_inv_Z = diag_WI.asDiagonal() * WI_plus_Sigma_inv_Z_;
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				//P^(-1) = (W^(-1) + Sigma_L_k Sigma_L_k^T)^(-1)
				//W^(-1) P^(-1) Z = Z - Sigma_L_k (I_k + Sigma_L_k^T W Sigma_L_k)^(-1) Sigma_L_k^T W Z
				den_mat_t Sigma_Lkt_W_Z;
				if (Sigma_L_k_.cols() < num_rand_vec_trace_) {
					Sigma_Lkt_W_Z = (Sigma_L_k_.transpose() * information_ll_.asDiagonal()) * rand_vec_trace_P_;
				}
				else {
					Sigma_Lkt_W_Z = Sigma_L_k_.transpose() * (information_ll_.asDiagonal() * rand_vec_trace_P_);
				}
				WI_PI_Z = rand_vec_trace_P_ - Sigma_L_k_ * chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_.solve(Sigma_Lkt_W_Z);
			}
			else if (cg_preconditioner_type_ == "fitc") {
				//P^(-1) = (D + Sigma_nm Sigma_m^-1 Sigma_mn)^(-1)
				//W^(-1) P^(-1) Z
				cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				den_mat_t D_rand_vec = diagonal_approx_inv_preconditioner_.asDiagonal() * rand_vec_trace_P_;
				WI_PI_Z = diag_WI.asDiagonal() * D_rand_vec -
					diag_WI.asDiagonal() * (diagonal_approx_inv_preconditioner_.asDiagonal() * ((*cross_cov) *
						chol_fact_woodbury_preconditioner_.solve((*cross_cov).transpose() * D_rand_vec)));
			}
			else if (cg_preconditioner_type_ == "vecchia_response") {
				WI_PI_Z = diag_WI.asDiagonal() * (B_vecchia_pc_rm_.transpose() * (D_inv_vecchia_pc_ * (B_vecchia_pc_rm_ * rand_vec_trace_P_)));
				//variance reduction currently not implemented
			}
			if (grad_information_wrt_mode_non_zero_) {
				CHECK(first_deriv_information_loc_par_caluclated_);
				Z_WI_plus_Sigma_inv_WI_deriv_PI_Z = -1 * (WI_WI_plus_Sigma_inv_Z.array() * W_deriv_rep.array() * WI_PI_Z.array()).matrix();
				tr_WI_plus_Sigma_inv_WI_deriv = Z_WI_plus_Sigma_inv_WI_deriv_PI_Z.rowwise().mean();
				d_log_det_Sigma_W_plus_I_d_mode = tr_WI_plus_Sigma_inv_WI_deriv;
			}
			//variance reduction
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				if (grad_information_wrt_mode_non_zero_) {
					//tr(W^(-1) dW/db_i) - do not cancel with deterministic part of variance reduction when using optimal c
					vec_t tr_WI_W_deriv = diag_WI.cwiseProduct(deriv_information_diag_loc_par);
					d_log_det_Sigma_W_plus_I_d_mode += tr_WI_W_deriv;
					//deterministic tr(Sigma_Lk (I_k + Sigma_Lk^T W Sigma_Lk)^(-1) Sigma_Lk^T dW/db_i) + tr(W dW^(-1)/db_i) (= - tr(W^(-1) dW/db_i))
					den_mat_t L_inv_Sigma_L_kt(Sigma_L_k_.cols(), num_data);
					TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_, Sigma_L_k_.transpose(), L_inv_Sigma_L_kt, false);
					den_mat_t L_inv_Sigma_L_kt_sqr = L_inv_Sigma_L_kt.cwiseProduct(L_inv_Sigma_L_kt);
					vec_t Sigma_Lk_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_Lkt_diag = L_inv_Sigma_L_kt_sqr.transpose() * vec_t::Ones(L_inv_Sigma_L_kt_sqr.rows()); //diagonal of Sigma_Lk (I_k + Sigma_Lk^T W Sigma_Lk)^(-1) Sigma_Lk^T
					vec_t tr_Sigma_Lk_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_Lkt_W_deriv = Sigma_Lk_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_Lkt_diag.array() * deriv_information_diag_loc_par.array();
					//stochastic tr(P^(-1) dP/db_i), where dP/db_i = - W^(-1) dW/db_i W^(-1)
					Z_PI_P_deriv_PI_Z = -1 * (WI_PI_Z.array() * W_deriv_rep.array() * WI_PI_Z.array()).matrix();
					tr_PI_P_deriv_vec = Z_PI_P_deriv_PI_Z.rowwise().mean();
					//optimal c
					CalcOptimalCVectorized(Z_WI_plus_Sigma_inv_WI_deriv_PI_Z, Z_PI_P_deriv_PI_Z, c_opt);
					d_log_det_Sigma_W_plus_I_d_mode += c_opt.cwiseProduct(tr_Sigma_Lk_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_Lkt_W_deriv - tr_WI_W_deriv) - c_opt.cwiseProduct(tr_PI_P_deriv_vec);
				}
			}
			else if (cg_preconditioner_type_ == "fitc") {
				if (grad_information_wrt_mode_non_zero_) {
					//tr(W^(-1) dW/db_i) - do not cancel with deterministic part of variance reduction when using optimal c
					vec_t tr_WI_W_deriv = diag_WI.cwiseProduct(deriv_information_diag_loc_par);
					d_log_det_Sigma_W_plus_I_d_mode += tr_WI_W_deriv;
					//-tr(W^-1P^-1W^(-1) dW/db_i)
					vec_t tr_WI_DI_WI_W_deriv = diag_WI.cwiseProduct(tr_WI_W_deriv.cwiseProduct(diagonal_approx_inv_preconditioner_));
					vec_t tr_WI_DI_WI_DI_W_deriv = diagonal_approx_inv_preconditioner_.cwiseProduct(tr_WI_DI_WI_W_deriv);
					den_mat_t chol_wood_cross_cov((*cross_cov).cols(), num_data);
					//TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_woodbury_preconditioner_, (*cross_cov).transpose(), chol_wood_cross_cov, false);
					GPBoost::solve_lower_triangular(chol_fact_woodbury_preconditioner_, (*cross_cov).transpose(), chol_wood_cross_cov, GPU_use);
					vec_t tr_WI_PI_WI_W_deriv(num_data);
#pragma omp parallel for schedule(static)  
					for (int i = 0; i < num_data; ++i) {
						tr_WI_PI_WI_W_deriv[i] = chol_wood_cross_cov.col(i).array().square().sum() * tr_WI_DI_WI_DI_W_deriv[i];
					}
					//stochastic tr(P^(-1) dP/db_i), where dP/db_i = - W^(-1) dW/db_i W^(-1)
					Z_PI_P_deriv_PI_Z = -1 * (WI_PI_Z.array() * W_deriv_rep.array() * WI_PI_Z.array()).matrix();
					tr_PI_P_deriv_vec = Z_PI_P_deriv_PI_Z.rowwise().mean();
					//optimal c
					CalcOptimalCVectorized(Z_WI_plus_Sigma_inv_WI_deriv_PI_Z, Z_PI_P_deriv_PI_Z, c_opt);
					d_log_det_Sigma_W_plus_I_d_mode += c_opt.cwiseProduct(tr_WI_PI_WI_W_deriv - tr_WI_DI_WI_W_deriv) - c_opt.cwiseProduct(tr_PI_P_deriv_vec);
				}
			}
		}
		else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
			//P^(-1) Z
			if (cg_preconditioner_type_ == "vadu") {
				//P^(-1) = B^(-1) (D^(-1) + W)^(-1) B^(-T)
				PI_Z.resize(num_data, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)  
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					vec_t B_invt_Z = (B_rm_.transpose().template triangularView<Eigen::UpLoType::UnitUpper>()).solve(rand_vec_trace_P_.col(i));
					PI_Z.col(i) = D_inv_plus_W_B_rm_.triangularView<Eigen::UpLoType::Lower>().solve(B_invt_Z);
				}
				//den_mat_t B_invt_Z(num_data, num_rand_vec_trace_);
				//TriangularSolve<sp_mat_rm_t, den_mat_t, den_mat_t>(B_rm_, rand_vec_trace_P_, B_invt_Z, true);//it seems that this is not faster (21.11.2024)
				//TriangularSolve<sp_mat_rm_t, den_mat_t, den_mat_t>(D_inv_plus_W_B_rm_, B_invt_Z, PI_Z, false);
			}
			else if (cg_preconditioner_type_ == "incomplete_cholesky") {
				//P^(-1) = L^(-1) L^(-T)
				PI_Z.resize(num_data, num_rand_vec_trace_);
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_rand_vec_trace_; ++i) {
					vec_t L_invt_Z = (L_SigmaI_plus_W_rm_.transpose().template triangularView<Eigen::UpLoType::Upper>()).solve(rand_vec_trace_P_.col(i));
					PI_Z.col(i) = L_SigmaI_plus_W_rm_.triangularView<Eigen::UpLoType::Lower>().solve(L_invt_Z);
				}
			}
			den_mat_t Z_SigmaI_plus_W_inv_W_deriv_PI_Z;
			vec_t tr_SigmaI_plus_W_inv_W_deriv;
			if (grad_information_wrt_mode_non_zero_) {
				CHECK(first_deriv_information_loc_par_caluclated_);
				//stochastic tr((Sigma^(-1) + W)^(-1) dW/db_i)
				Z_SigmaI_plus_W_inv_W_deriv_PI_Z = (SigmaI_plus_W_inv_Z_.array() * W_deriv_rep.array() * PI_Z.array()).matrix();
				tr_SigmaI_plus_W_inv_W_deriv = Z_SigmaI_plus_W_inv_W_deriv_PI_Z.rowwise().mean();
				d_log_det_Sigma_W_plus_I_d_mode = tr_SigmaI_plus_W_inv_W_deriv;
			}
			if (cg_preconditioner_type_ == "vadu") {
				//variance reduction
				//deterministic tr((D^(-1) + W)^(-1) dW/db_i). The control variates are the stochastic estimates of tr(P^-1 M)
				//	for M = B^T dW/db_i B (and dP/dtheta for the other parameters below), which are unbiased for any P, also if
				//	the W in P is not the information but 'InformationForPreconditioner()'
				D_inv_plus_W_inv_diag = (D_inv_rm_.diagonal() + InformationForPreconditioner()).cwiseInverse();
				if (grad_information_wrt_mode_non_zero_) {
					vec_t tr_D_inv_plus_W_inv_W_deriv = D_inv_plus_W_inv_diag.array() * deriv_information_diag_loc_par.array();
					//stochastic tr(P^(-1) dP/db_i), where dP/db_i = B^T dW/db_i B
					den_mat_t B_PI_Z = B_rm_ * PI_Z;
					Z_PI_P_deriv_PI_Z = (B_PI_Z.array() * W_deriv_rep.array() * B_PI_Z.array()).matrix();
					tr_PI_P_deriv_vec = Z_PI_P_deriv_PI_Z.rowwise().mean();
					//optimal c
					CalcOptimalCVectorized(Z_SigmaI_plus_W_inv_W_deriv_PI_Z, Z_PI_P_deriv_PI_Z, c_opt);
					d_log_det_Sigma_W_plus_I_d_mode += c_opt.cwiseProduct(tr_D_inv_plus_W_inv_W_deriv) - c_opt.cwiseProduct(tr_PI_P_deriv_vec);
				}
			}
		}
		else {
			Log::REFatal("CalcLogDetStochDerivMode: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
		}
	} //end CalcLogDetStochDerivModeVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLogDetStochDerivCovParVecchia(const int& num_comps_total,
		const int& j,
		const VecchiaPrecisionDerivative& SigmaI_deriv,
		const sp_mat_t& D_grad_j,
		const vec_t& D_inv_plus_W_inv_diag,
		const den_mat_t& trace_Y,
		const den_mat_t& B_trace_Y,
		const den_mat_t& trace_X,
		const den_mat_t& B_trace_X,
		double& d_log_det_Sigma_W_plus_I_d_cov_pars) const {
		GPB_PHASE_TIMER("laplace_grad_stoch_trace_cov_par");
		den_mat_t B_grad_X, B_grad_Y;
		SigmaI_deriv.MultiplyBGrad(trace_X, B_grad_X);
		SigmaI_deriv.MultiplyBGrad(trace_Y, B_grad_Y);
		if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
			//Stochastic Trace: Calculate tr((Sigma + W^(-1))^(-1) dSigma/dtheta_j) = -tr(Sigma (Sigma + W^(-1))^(-1) Sigma dSigma^(-1)/dtheta_j)
			d_log_det_Sigma_W_plus_I_d_cov_pars = -1 * SigmaI_deriv.BilinearForms(B_trace_Y, B_grad_Y, B_trace_X, B_grad_X).mean();
		}
		else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
			//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dSigma^(-1)/dtheta_j)
			const vec_t zt_SigmaI_plus_W_inv_SigmaI_deriv_PI_z = SigmaI_deriv.BilinearForms(B_trace_Y, B_grad_Y, B_trace_X, B_grad_X);
			double tr_SigmaI_plus_W_inv_SigmaI_deriv = zt_SigmaI_plus_W_inv_SigmaI_deriv_PI_z.mean();
			d_log_det_Sigma_W_plus_I_d_cov_pars = tr_SigmaI_plus_W_inv_SigmaI_deriv;
			//tr(Sigma^(-1) dSigma/dtheta_j)
			if (UseFirstCovParScalingShortcut(num_comps_total, j)) {
				// the parameter scales the covariance matrix of its own set of random effects only, i.e. the
				//	trace is over that block and not over the entire mode (num_sets_re_ can be larger than 1)
				d_log_det_Sigma_W_plus_I_d_cov_pars += dim_mode_per_set_re_;
			}
			else {
				d_log_det_Sigma_W_plus_I_d_cov_pars += (D_inv_rm_.diagonal().array() * D_grad_j.diagonal().array()).sum();
			}
			if (cg_preconditioner_type_ == "vadu") {
				//variance reduction
				//deterministic tr((D^(-1) + W)^(-1) dD^(-1)/dtheta_j)
				const double tr_D_inv_plus_W_inv_D_inv_deriv = -1 * D_inv_plus_W_inv_diag.dot(SigmaI_deriv.DInvDGradDInv());
				//stochastic tr(P^(-1) dP/dtheta_j) for P = B^T (D^-1 + W) B
				const vec_t zt_PI_P_deriv_PI_z = SigmaI_deriv.PreconditionerQuadraticForms(B_trace_X, B_grad_X, InformationForPreconditioner());
				const double tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
				//optimal c
				double c_opt;
				CalcOptimalC(zt_SigmaI_plus_W_inv_SigmaI_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
				d_log_det_Sigma_W_plus_I_d_cov_pars += c_opt * tr_D_inv_plus_W_inv_D_inv_deriv - c_opt * tr_PI_P_deriv;
			}
		}
		else {
			Log::REFatal("CalcLogDetStochDerivCovPar: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
		}
	} //end CalcLogDetStochDerivCovParVecchia

	template <typename T_mat, typename T_chol>
	void Likelihood<T_mat, T_chol>::CalcLogDetStochDerivAuxParVecchia(const vec_t& deriv_information_aux_par,
		const vec_t& D_inv_plus_W_inv_diag,
		const vec_t& diag_WI,
		const den_mat_t& PI_Z,
		const den_mat_t& WI_PI_Z,
		const den_mat_t& WI_WI_plus_Sigma_inv_Z,
		double& d_detmll_d_aux_par,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i) const {
		double tr_PI_P_deriv, c_opt;
		vec_t zt_PI_P_deriv_PI_z;
		if (cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response") {
			//Stochastic Trace: Calculate tr((Sigma + W^(-1))^(-1) dW^(-1)/daux)
			vec_t zt_WI_plus_Sigma_inv_WI_deriv_PI_z = -1 * ((WI_WI_plus_Sigma_inv_Z.cwiseProduct(deriv_information_aux_par.asDiagonal() * WI_PI_Z)).colwise().sum()).transpose();
			double tr_WI_plus_Sigma_inv_WI_deriv = zt_WI_plus_Sigma_inv_WI_deriv_PI_z.mean();
			d_detmll_d_aux_par = tr_WI_plus_Sigma_inv_WI_deriv;
			//variance reduction
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				//tr(W^(-1) dW/daux) - do not cancel with deterministic part of variance reduction when using optimal c
				double tr_WI_W_deriv = (diag_WI.cwiseProduct(deriv_information_aux_par)).sum();
				d_detmll_d_aux_par += tr_WI_W_deriv;
				//variance reduction
				//deterministic tr((I_k + Sigma_Lk^T W Sigma_Lk)^(-1) Sigma_Lk^T dW/daux Sigma_Lk) + tr(W dW^(-1)/daux) (= - tr(W^(-1) dW/daux))
				den_mat_t Sigma_L_kt_W_deriv_Sigma_L_k = Sigma_L_k_.transpose() * deriv_information_aux_par.asDiagonal() * Sigma_L_k_;
				double tr_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_L_kt_W_deriv_Sigma_L_k = (chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_.solve(Sigma_L_kt_W_deriv_Sigma_L_k)).diagonal().sum();
				//stochastic tr(P^(-1) dP/daux), where dP/daux = - W^(-1) dW/daux W^(-1)
				zt_PI_P_deriv_PI_z = -1 * ((WI_PI_Z.cwiseProduct(deriv_information_aux_par.asDiagonal() * WI_PI_Z)).colwise().sum()).transpose();
				tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
				//optimal c
				CalcOptimalC(zt_WI_plus_Sigma_inv_WI_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
				d_detmll_d_aux_par += c_opt * (tr_I_k_plus_Sigma_L_kt_W_Sigma_L_k_inv_Sigma_L_kt_W_deriv_Sigma_L_k - tr_WI_W_deriv) - c_opt * tr_PI_P_deriv;
			}
			else if (cg_preconditioner_type_ == "fitc") {
				const den_mat_t* cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				//tr(W^(-1) dW/daux) - do not cancel with deterministic part of variance reduction when using optimal c
				vec_t tr_WI_W_deriv_vec = diag_WI.cwiseProduct(deriv_information_aux_par);
				double tr_WI_W_deriv = tr_WI_W_deriv_vec.sum();
				d_detmll_d_aux_par += tr_WI_W_deriv;
				//-tr(W^-1P^-1W^(-1) dW/daux)
				vec_t tr_WI_DI_WI_W_deriv_vec = diag_WI.cwiseProduct(tr_WI_W_deriv_vec.cwiseProduct(diagonal_approx_inv_preconditioner_));
				double tr_WI_DI_WI_W_deriv = tr_WI_DI_WI_W_deriv_vec.sum();
				vec_t tr_WI_DI_WI_DI_W_deriv_vec = diagonal_approx_inv_preconditioner_.cwiseProduct(tr_WI_DI_WI_W_deriv_vec);
				den_mat_t woodI_cross_covT_WI_DI_WI_DI_W_deri_cross_cov = chol_fact_woodbury_preconditioner_.solve((*cross_cov).transpose() * (tr_WI_DI_WI_DI_W_deriv_vec.asDiagonal() * (*cross_cov)));
				double tr_WI_PI_WI_W_deriv = woodI_cross_covT_WI_DI_WI_DI_W_deri_cross_cov.diagonal().sum();
				//stochastic tr(P^(-1) dP/db_i), where dP/db_i = - W^(-1) dW/db_i W^(-1)
				zt_PI_P_deriv_PI_z = -1 * ((WI_PI_Z.cwiseProduct(deriv_information_aux_par.asDiagonal() * WI_PI_Z)).colwise().sum()).transpose();
				tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
				//optimal c
				CalcOptimalC(zt_WI_plus_Sigma_inv_WI_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
				d_detmll_d_aux_par += c_opt * (tr_WI_PI_WI_W_deriv - tr_WI_DI_WI_W_deriv) - c_opt * tr_PI_P_deriv;
			}
		}
		else if (cg_preconditioner_type_ == "vadu" || cg_preconditioner_type_ == "incomplete_cholesky") {
			//Stochastic Trace: Calculate tr((Sigma^(-1) + W)^(-1) dW/daux)
			vec_t zt_SigmaI_plus_W_inv_W_deriv_PI_z = ((SigmaI_plus_W_inv_Z_.cwiseProduct(deriv_information_aux_par.asDiagonal() * PI_Z)).colwise().sum()).transpose();
			double tr_SigmaI_plus_W_inv_W_deriv = zt_SigmaI_plus_W_inv_W_deriv_PI_z.mean();
			d_detmll_d_aux_par = tr_SigmaI_plus_W_inv_W_deriv;
			if (cg_preconditioner_type_ == "vadu") {
				//variance reduction
				//deterministic tr((D^(-1) + W)^(-1) dW/daux)
				double tr_D_inv_plus_W_inv_W_deriv = (D_inv_plus_W_inv_diag.array() * deriv_information_aux_par.array()).sum();
				//stochastic tr(P^(-1) dP/daux), where dP/daux = B^T dW/daux B
				sp_mat_rm_t P_deriv_rm = B_rm_.transpose() * deriv_information_aux_par.asDiagonal() * B_rm_;
				zt_PI_P_deriv_PI_z = ((PI_Z.cwiseProduct(P_deriv_rm * PI_Z)).colwise().sum()).transpose();
				tr_PI_P_deriv = zt_PI_P_deriv_PI_z.mean();
				//optimal c
				CalcOptimalC(zt_SigmaI_plus_W_inv_W_deriv_PI_z, zt_PI_P_deriv_PI_z, c_opt);
				d_detmll_d_aux_par += c_opt * tr_D_inv_plus_W_inv_W_deriv - c_opt * tr_PI_P_deriv;
			}
		}
		else {
			Log::REFatal("CalcLogDetStochDerivAuxPar: Preconditioner type '%s' is not supported ", cg_preconditioner_type_.c_str());
		}
	} //end CalcLogDetStochDerivAuxParVecchia
}  // namespace GPBoost

#endif   // GPB_LIKELIHOODS_LAPLACE_H_
