/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2022-2024 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_OPTIMLIB_UTILS_H_
#define GPB_OPTIMLIB_UTILS_H_

#define OPTIM_ENABLE_EIGEN_WRAPPERS
#include <optim.hpp>// OptimLib
#include <LBFGS.h>// LBFGSpp
#include <GPBoost/re_model_template.h>
#include <GPBoost/type_defs.h>

namespace GPBoost {

	// Forward declaration
	template<typename T_mat, typename T_chol>
	class REModelTemplate;

	// Auxiliary class for passing data to EvalLLforNMOptimLib for OpimtLib
	template<typename T_mat, typename T_chol>
	class OptDataOptimLib {
	public:
		//Constructor
		OptDataOptimLib(REModelTemplate<T_mat, T_chol>* re_model_templ,
			const double* fixed_effects,
			bool learn_cov_aux_pars,
			const vec_t& cov_pars,
			bool profile_out_error_variance,
			optim::algo_settings_t* settings,
			string_t optimizer) {
			re_model_templ_ = re_model_templ;
			fixed_effects_ = fixed_effects;
			learn_cov_aux_pars_ = learn_cov_aux_pars;
			cov_pars_ = cov_pars;
			profile_out_error_variance_ = profile_out_error_variance;
			settings_ = settings;
			optimizer_ = optimizer;
		}
		REModelTemplate<T_mat, T_chol>* re_model_templ_;
		const double* fixed_effects_;//Externally provided fixed effects component of location parameter (only used for non-Gaussian likelihoods)
		bool learn_cov_aux_pars_;//Indicates whether covariance parameters are optimized or not
		vec_t cov_pars_;//vector of covariance parameters (only used in case the covariance parameters are not estimated)
		bool profile_out_error_variance_;// If true, the error variance sigma is profiled out(= use closed - form expression for error / nugget variance)
		optim::algo_settings_t* settings_;
		string_t optimizer_;//optimizer name

	};//end EvalLLforOptim class definition

	/*!
	* \brief Auxiliary function for optimization using OptimLib
	* \param pars Parameter vector
	* \param[out] Gradient of function that is optimized
	* \param opt_data additional data passed to the function that is optimized
	*/
	template<typename T_mat, typename T_chol>
	double EvalLLforOptimLib(const vec_t& pars,
		vec_t* gradient,
		void* opt_data) {
		OptDataOptimLib<T_mat, T_chol>* objfn_data = reinterpret_cast<OptDataOptimLib<T_mat, T_chol>*>(opt_data);
		REModelTemplate<T_mat, T_chol>* re_model_templ_ = objfn_data->re_model_templ_;
		double neg_log_likelihood = 9999999999;
		bool gradient_contains_error_var = re_model_templ_->IsGaussLikelihood() && !(objfn_data->profile_out_error_variance_);//If true, the error variance parameter (=nugget effect) is also included in the gradient, otherwise not
		bool has_covariates = re_model_templ_->HasCovariates();
		bool should_print_trace = false;
		bool should_redetermine_neighbors_vecchia = false;
		if (gradient != nullptr) {//"hack" for printing nice logging information and redetermining neighbors for the Vecchia approximation
			if ((*gradient).size() == 3 || (*gradient).size() == 2) {
				if ((*gradient)[0] >= -1.00000000002e30 && (*gradient)[0] <= -1e30 && (*gradient)[1] >= 1e30 && (*gradient)[1] <= 1.00000000002e30) {
					should_print_trace = true;
				}
				else if ((*gradient)[0] >= 1e30 && (*gradient)[0] <= 1.00000000002e30 && (*gradient)[1] >= -1.00000000002e30 && (*gradient)[1] <= -1e30) {
					if (objfn_data->learn_cov_aux_pars_) {
						should_redetermine_neighbors_vecchia = true;
					}
				}
			}
		}
		bool calc_likelihood = !should_redetermine_neighbors_vecchia && !should_print_trace;
		// Determine number of covariance and linear regression coefficient parameters
		int num_cov_pars_optim = 0, num_coef = 0, num_aux_pars = 0;
		if (objfn_data->learn_cov_aux_pars_) {
			num_cov_pars_optim = re_model_templ_->GetNumCovPar();
			if (objfn_data->profile_out_error_variance_) {
				num_cov_pars_optim -= 1;
			}
			if (re_model_templ_->EstimateAuxPars()) {
				num_aux_pars = re_model_templ_->NumAuxPars();
			}
		}
		if (has_covariates) {
			num_coef = re_model_templ_->GetNumCoef();
		}
		CHECK((int)pars.size() == num_cov_pars_optim + num_coef + num_aux_pars);
		// Extract covariance parameters, regression coefficients, and additional likelihood parameters from pars vector
		vec_t cov_pars, beta, fixed_effects_vec, aux_pars;
		const double* aux_pars_ptr = nullptr;
		const double* fixed_effects_ptr = nullptr;
		if (objfn_data->learn_cov_aux_pars_) {
			if (objfn_data->profile_out_error_variance_) {
				cov_pars = vec_t(num_cov_pars_optim + 1);
				cov_pars[0] = re_model_templ_->Sigma2();//nugget effect
				cov_pars.segment(1, num_cov_pars_optim) = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
			}
			else {
				cov_pars = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
			}
			if (re_model_templ_->EstimateAuxPars()) {
				aux_pars = pars.segment(num_cov_pars_optim + num_coef, num_aux_pars).array().exp().matrix();
				aux_pars_ptr = aux_pars.data();
			}
		}
		else {
			cov_pars = objfn_data->cov_pars_;
			if (should_print_trace) {
				aux_pars_ptr = re_model_templ_->GetAuxPars();
			}
		}
		if (has_covariates) {
			if (should_print_trace || calc_likelihood) {
				beta = pars.segment(num_cov_pars_optim, num_coef);
			}
		}
		if (should_print_trace) {//print trace information
			Log::REDebug("GPModel: parameters after optimization iteration number %d: ", (int)objfn_data->settings_->opt_iter + 1);
			re_model_templ_->PrintTraceParameters(cov_pars, beta, aux_pars_ptr, objfn_data->learn_cov_aux_pars_);
			if ((*gradient).size() == 3 && std::isfinite((*gradient)[2])) {//NaN indicates that no objective function value is available (e.g., for 'bfgs')
				if (re_model_templ_->IsGaussLikelihood()) {
					Log::REDebug("Negative log-likelihood: %g", (*gradient)[2]);
				}
				else {
					Log::REDebug("Approximate negative marginal log-likelihood: %g", (*gradient)[2]);
				}
			}
		}//end should_print_trace
		else {//!should_print_trace
			if (should_redetermine_neighbors_vecchia) {
				re_model_templ_->SetNumIter((int)objfn_data->settings_->opt_iter);
				bool force_redermination = false;
				//note: the size check is required since this function also accepts a 'gradient' of length 2 (see above)
				if ((*gradient).size() == 3 && (*gradient)[2] >= 1e30 && (*gradient)[2] <= 1.00000000002e30){//hack to indicate that convergece has been achieved and nearest neighbors in Vecchia approximation should potentially been redetermined
					force_redermination = true;
				}
				if (re_model_templ_->ShouldRedetermineNearestNeighborsVecchiaInducingPointsFITC(force_redermination)) {
					re_model_templ_->RedetermineNearestNeighborsVecchiaInducingPointsFITC(force_redermination); // called only in certain iterations if gp_approx == "vecchia" and neighbors are selected based on correlations and not distances
					neg_log_likelihood = 1.00000000001e30;//hack to tell the optimizers that the neighbors have indeed been redetermined
				}
			} //end should_redetermine_neighbors_vecchia
			if (calc_likelihood) {
				if (has_covariates) {
					re_model_templ_->UpdateFixedEffects(beta, objfn_data->fixed_effects_, fixed_effects_vec);
					fixed_effects_ptr = fixed_effects_vec.data();
				}//end has_covariates
				else {//no covariates
					fixed_effects_ptr = objfn_data->fixed_effects_;
				}
				if (objfn_data->learn_cov_aux_pars_ && re_model_templ_->EstimateAuxPars()) {
					re_model_templ_->SetAuxPars(aux_pars_ptr);
				}
				// Calculate objective function
				if (objfn_data->profile_out_error_variance_) {
					if (objfn_data->learn_cov_aux_pars_) {
						re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
						re_model_templ_->ProfileOutSigma2(cov_pars);
						re_model_templ_->EvalNegLogLikelihoodOnlyUpdateNuggetVariance(cov_pars[0], neg_log_likelihood);
					}
					else {
						re_model_templ_->EvalNegLogLikelihoodOnlyUpdateFixedEffects(cov_pars[0], neg_log_likelihood);
					}
				}
				else {
					re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
					neg_log_likelihood = re_model_templ_->GetNegLogLikelihood();
				}
			}//end calc_likelihood
			// Calculate gradient
			if (gradient && !should_redetermine_neighbors_vecchia) {
				vec_t grad_cov, grad_beta;
				re_model_templ_->CalcGradPars(cov_pars, cov_pars[0], objfn_data->learn_cov_aux_pars_, has_covariates,
					grad_cov, grad_beta, gradient_contains_error_var, false, fixed_effects_ptr, false);
				if (objfn_data->learn_cov_aux_pars_) {
					(*gradient).segment(0, num_cov_pars_optim) = grad_cov.segment(0, num_cov_pars_optim);
					if (re_model_templ_->EstimateAuxPars()) {
						(*gradient).segment(num_cov_pars_optim + num_coef, num_aux_pars) = grad_cov.segment(num_cov_pars_optim, num_aux_pars);
					}
				}
				if (has_covariates) {
					(*gradient).segment(num_cov_pars_optim, num_coef) = grad_beta;
				}
			}
			if (calc_likelihood || gradient) {
				// Check for NA or Inf
				if (!(re_model_templ_->IsGaussLikelihood())) {
					if (std::isnan(neg_log_likelihood) || std::isinf(neg_log_likelihood)) {
						re_model_templ_->ResetLaplaceApproxModeToPreviousValue();
					}
					else if (gradient) {
						for (int i = 0; i < (int)((*gradient).size()); ++i) {
							if (std::isnan((*gradient)[i]) || std::isinf((*gradient)[i])) {
								re_model_templ_->ResetLaplaceApproxModeToPreviousValue();
								break;
							}
						}
					}
				}
			}//end Check for NA or Inf
		}//end !should_print_trace
		return neg_log_likelihood;
	} // end EvalLLforOptimLib

	/*! \brief Initial values of alpha and beta of the 'space_time_gneiting' covariance function are at least this far from 0 and 1 in the coordinates of 'GneitingCovParsToOptimCoords' */
	const double GNEITING_OPTIM_UNIT_MARGIN = 1e-3;

	/*!
	* \brief Coordinates in which the 'lbfgs' optimizer works on the covariance parameters q = (eta, a, c, alpha, nu, beta, delta) of a
	*		'space_time_gneiting' GP (see 'UseGneitingOptimCoords' in re_model_template.h), where eta = sigma2 / nugget for a Gaussian
	*		likelihood with a profiled-out nugget and eta = sigma2 otherwise:
	*		phi = (log(eta), log(a), log(c), asin(sqrt(alpha)), log(nu) - log(1 - nu / nu_max), asin(sqrt(beta)), log(delta)),
	*		i.e., alpha = sin(phi_3)^2 and beta = sin(phi_5)^2 in [0, 1], and nu = nu_max / (1 + nu_max * exp(-phi_4)) < nu_max, where
	*		nu_max = 'MAX_ESTIMATED_MATERN_SHAPE' (cov_fcts.h). On the log-scale, the optimizer can move alpha and beta beyond 1 and nu
	*		beyond nu_max, where these parameters are capped (see 'CapPars' in cov_fcts.h) and the likelihood does not change with them,
	*		and the line search then often fails. Since 0 and 1 are stationary points of sin^2, initial values of alpha and beta are
	*		moved into [margin, 1 - margin], and initial values of nu into (0, 0.99 * nu_max]
	* \param q Covariance parameters (eta, a, c, alpha, nu, beta, delta)
	* \param[out] phi Optimizer coordinates
	*/
	inline void GneitingCovParsToOptimCoords(const vec_t& q,
		vec_t& phi) {
		CHECK((int)q.size() == 7);
		const double alpha = std::min(std::max(q[3], GNEITING_OPTIM_UNIT_MARGIN), 1. - GNEITING_OPTIM_UNIT_MARGIN);
		const double beta = std::min(std::max(q[5], GNEITING_OPTIM_UNIT_MARGIN), 1. - GNEITING_OPTIM_UNIT_MARGIN);
		const double nu = std::min(q[4], 0.99 * MAX_ESTIMATED_MATERN_SHAPE);
		phi = vec_t(7);
		phi[0] = std::log(q[0]);
		phi[1] = std::log(q[1]);
		phi[2] = std::log(q[2]);
		phi[3] = std::asin(std::sqrt(alpha));
		phi[4] = std::log(nu) - std::log1p(-nu / MAX_ESTIMATED_MATERN_SHAPE);
		phi[5] = std::asin(std::sqrt(beta));
		phi[6] = std::log(q[6]);
	}//end GneitingCovParsToOptimCoords

	/*!
	* \brief Covariance parameters q = (eta, a, c, alpha, nu, beta, delta) of the optimizer coordinates phi of 'GneitingCovParsToOptimCoords',
	*		and the derivatives of q~ = (log(eta), log(a), log(c), alpha, log(nu), beta, delta) w.r.t. phi (the Jacobian is diagonal). The
	*		gradient w.r.t. phi is the gradient w.r.t. q~ times these derivatives. The gradients w.r.t. alpha, beta, and delta are on the
	*		natural scale (see 'SetGradNaturalScaleGneiting' in re_model_template.h) since beta can be zero
	* \param phi Optimizer coordinates
	* \param[out] q Covariance parameters
	* \param[out] jac Derivatives of q~ w.r.t. phi
	* \return False if q is not in the parameter space, i.e., if it is not finite or if eta, a, c, alpha, nu, or delta is zero
	*		(underflow)
	*/
	inline bool GneitingCovParsFromOptimCoords(const vec_t& phi,
		vec_t& q,
		vec_t& jac) {
		CHECK((int)phi.size() == 7);
		const double sin_alpha = std::sin(phi[3]), sin_beta = std::sin(phi[5]);
		const double delta = std::exp(phi[6]);
		// nu = nu_max / (1 + nu_max * exp(-phi_4)) without overflow
		const double nu = phi[4] > std::log(MAX_ESTIMATED_MATERN_SHAPE) ? MAX_ESTIMATED_MATERN_SHAPE / (1. + MAX_ESTIMATED_MATERN_SHAPE * std::exp(-phi[4])) :
			std::exp(phi[4]) / (1. + std::exp(phi[4]) / MAX_ESTIMATED_MATERN_SHAPE);
		q = vec_t(7);
		q << std::exp(phi[0]), std::exp(phi[1]), std::exp(phi[2]), sin_alpha * sin_alpha, nu, sin_beta * sin_beta, delta;
		jac = vec_t(7);
		jac << 1., 1., 1., std::sin(2. * phi[3]), 1. - nu / MAX_ESTIMATED_MATERN_SHAPE, std::sin(2. * phi[5]), delta;
		if (!q.allFinite() || !jac.allFinite()) {
			return(false);
		}
		return(q[0] > 0. && q[1] > 0. && q[2] > 0. && q[3] > 0. && q[4] > 0. && q[6] > 0.);
	}//end GneitingCovParsFromOptimCoords

	template<typename T_mat, typename T_chol>
	class EvalLLforLBFGSpp {
	public:
		REModelTemplate<T_mat, T_chol>* re_model_templ_;
		const double* fixed_effects_;//Externally provided fixed effects component of location parameter (only used for non-Gaussian likelihoods)
		bool learn_cov_aux_pars_;//Indicates whether covariance and auxiliary parameters are optimized or not
		vec_t cov_pars_;//vector of covariance parameters (only used in case the covariance parameters are not estimated)
		bool profile_out_error_variance_;// If true, the error variance sigma is profiled out (= use closed-form expression for error / nugget variance)
		bool profile_out_regression_coef_;// If true, the linear regression coefficients are profiled out (= use closed-form WLS expression)
		std::vector<vec_t> modes_lag1_, SigmaI_modes_lag1_;// modes of the Laplace approximations at the last accepted iterate of the optimizer (see 'SetLag1Modes()')
		bool modes_lag1_have_been_set_ = false;
		std::vector<vec_t> modes_lo_, SigmaI_modes_lo_;// modes of the Laplace approximations at the best point found so far in a line search (see 'SaveModesLo()')
		bool modes_lo_have_been_set_ = false;
		double sigma2_lo_;// error variance at the best point found so far in a line search (see 'SaveProfiledOutVariablesLo()')
		vec_t beta_lo_;// linear regression coefficients at the best point found so far in a line search (see 'SaveProfiledOutVariablesLo()')
		bool profiled_out_variables_lo_have_been_set_ = false;
		bool gneiting_coords_;// If true, the covariance parameters are in the coordinates of 'GneitingCovParsToOptimCoords' instead of on the log-scale

		EvalLLforLBFGSpp(REModelTemplate<T_mat, T_chol>* re_model_templ,
			const double* fixed_effects,
			bool learn_cov_aux_pars,
			const vec_t& cov_pars,
			bool profile_out_error_variance,
			bool profile_out_regression_coef,
			bool gneiting_coords = false) {
			re_model_templ_ = re_model_templ;
			fixed_effects_ = fixed_effects;
			learn_cov_aux_pars_ = learn_cov_aux_pars;
			cov_pars_ = cov_pars;
			profile_out_error_variance_ = profile_out_error_variance;
			profile_out_regression_coef_ = profile_out_regression_coef;
			gneiting_coords_ = gneiting_coords && learn_cov_aux_pars;
			if (profile_out_error_variance_) {
				CHECK(re_model_templ_->IsGaussLikelihood());
			}
			if (profile_out_regression_coef_) {
				CHECK(re_model_templ_->IsGaussLikelihood());
			}
		}
		double operator()(const vec_t& pars,
			vec_t& gradient,
			bool eval_likelihood,
			bool calc_gradient) {
			double neg_log_likelihood = 1e99;
			vec_t cov_pars, beta, fixed_effects_vec, aux_pars;
			const double* fixed_effects_ptr = nullptr;
			bool gradient_contains_error_var = re_model_templ_->IsGaussLikelihood() && !profile_out_error_variance_;//If true, the error variance parameter (=nugget effect) is also included in the gradient, otherwise not
			bool estimate_coef_using_bfgs = re_model_templ_->HasCovariates() && !profile_out_regression_coef_;
			bool estimate_coef_using_wls = re_model_templ_->HasCovariates() && profile_out_regression_coef_;
			// Determine number of covariance and linear regression coefficient parameters
			int num_cov_pars_optim = 0, num_coef = 0, num_aux_pars = 0;
			if (learn_cov_aux_pars_) {
				num_cov_pars_optim = re_model_templ_->GetNumCovPar();
				if (profile_out_error_variance_) {
					num_cov_pars_optim -= 1;
				}
				if (re_model_templ_->EstimateAuxPars()) {
					num_aux_pars = re_model_templ_->NumAuxPars();
				}
			}
			if (estimate_coef_using_bfgs) {
				num_coef = re_model_templ_->GetNumCoef();
			}
			CHECK((int)pars.size() == num_cov_pars_optim + num_coef + num_aux_pars);
			vec_t jac_gneiting;// derivatives of the covariance parameters w.r.t. the optimizer coordinates (only if 'gneiting_coords_')
			// Extract covariance parameters, regression coefficients, and additional likelihood parameters from pars vector
			if (learn_cov_aux_pars_) {
				if (gneiting_coords_) {
					vec_t cov_pars_gneiting;
					const bool in_par_space = GneitingCovParsFromOptimCoords(pars.segment(0, num_cov_pars_optim), cov_pars_gneiting, jac_gneiting);
					if (profile_out_error_variance_) {
						cov_pars = vec_t(num_cov_pars_optim + 1);
						cov_pars[0] = re_model_templ_->Sigma2();//nugget effect
						cov_pars.segment(1, num_cov_pars_optim) = cov_pars_gneiting;
					}
					else {
						cov_pars = cov_pars_gneiting;
					}
					if (!in_par_space) {// the line search backtracks; nothing is evaluated such that the modes and profiled-out variables do not change
						if (calc_gradient) {
							gradient.setConstant(std::numeric_limits<double>::quiet_NaN());
						}
						return(std::numeric_limits<double>::infinity());
					}
				}
				else if (profile_out_error_variance_) {
					cov_pars = vec_t(num_cov_pars_optim + 1);
					cov_pars[0] = re_model_templ_->Sigma2();//nugget effect
					cov_pars.segment(1, num_cov_pars_optim) = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
				}
				else {
					cov_pars = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
				}
				if (re_model_templ_->EstimateAuxPars()) {
					aux_pars = pars.segment(num_cov_pars_optim + num_coef, num_aux_pars).array().exp().matrix();
					re_model_templ_->SetAuxPars(aux_pars.data());
				}
			}
			else {
				cov_pars = cov_pars_;
			}
			if (!(re_model_templ_->HasCovariates())) {//no covariates
				fixed_effects_ptr = fixed_effects_;
			}
			else if (estimate_coef_using_bfgs) {
				beta = pars.segment(num_cov_pars_optim, num_coef);
				re_model_templ_->UpdateFixedEffects(beta, fixed_effects_, fixed_effects_vec); // set y_ to resid = y - X * beta - fixed_effcts for Gaussian likelihood or fixed_effects_vec = fixed_effects_ + X * beta for non-Gaussian likelihoods
				fixed_effects_ptr = fixed_effects_vec.data();
			}
			// Calculate objective function
			if (eval_likelihood) {
				if (re_model_templ_->IsGaussLikelihood()) {
					if (estimate_coef_using_wls) {
						re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
						re_model_templ_->ProfileOutCoef(fixed_effects_, fixed_effects_vec);//this sets y_ to resid = y - X*beta - fixed_effcts
						fixed_effects_ptr = fixed_effects_vec.data();
					}
					if(learn_cov_aux_pars_) {
						if (profile_out_error_variance_) {
							//calculate yTPsiInvy for profiling out the nugget variance below. Note that the nugget variance used here is irrelvant. The 'neg_log_likelihood' is recalculated below with the correct sigma2
							if (estimate_coef_using_wls) {
								re_model_templ_->EvalNegLogLikelihoodOnlyUpdateFixedEffects(cov_pars[0], neg_log_likelihood);
							}
							else {
								re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
							}
							re_model_templ_->ProfileOutSigma2(cov_pars);
							re_model_templ_->EvalNegLogLikelihoodOnlyUpdateNuggetVariance(cov_pars[0], neg_log_likelihood);
						}//end profile_out_error_variance_
						else {//!profile_out_error_variance_
							if (estimate_coef_using_wls) {
								re_model_templ_->EvalNegLogLikelihoodOnlyUpdateFixedEffects(cov_pars[0], neg_log_likelihood);
							}
							else {
								re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
								neg_log_likelihood = re_model_templ_->GetNegLogLikelihood();
							}
						}
					}//end learn_cov_aux_pars_
					else {// ! learn_cov_aux_pars_
						re_model_templ_->EvalNegLogLikelihoodOnlyUpdateFixedEffects(cov_pars[0], neg_log_likelihood);
					}
				}//end re_model_templ_->IsGaussLikelihood()
				else {// non-Gaussian likelihood
					re_model_templ_->CalcCovFactorOrModeAndNegLL(cov_pars, fixed_effects_ptr);
					neg_log_likelihood = re_model_templ_->GetNegLogLikelihood();
				}
			}//end eval_likelihood
			if (calc_gradient) {
				// Calculate gradient
				vec_t grad_cov, grad_beta;
				bool calc_cov_aux_par_grad = learn_cov_aux_pars_ || re_model_templ_->EstimateAuxPars();
				re_model_templ_->CalcGradPars(cov_pars, cov_pars[0], calc_cov_aux_par_grad, estimate_coef_using_bfgs,
					grad_cov, grad_beta, gradient_contains_error_var, false, fixed_effects_ptr, false);//note: fixed_effects_ptr is only used for non-Gaussian likelihood
				if (learn_cov_aux_pars_) {
					gradient.segment(0, num_cov_pars_optim) = grad_cov.segment(0, num_cov_pars_optim);
					if (gneiting_coords_) {
						gradient.segment(0, num_cov_pars_optim) = gradient.segment(0, num_cov_pars_optim).cwiseProduct(jac_gneiting);//chain rule
					}
				}
				if (estimate_coef_using_bfgs) {
					gradient.segment(num_cov_pars_optim, num_coef) = grad_beta;
				}
				if (re_model_templ_->EstimateAuxPars()) {
					gradient.segment(num_cov_pars_optim + num_coef, num_aux_pars) = grad_cov.segment(num_cov_pars_optim, num_aux_pars);
				}
			}//end calc_gradient
			// Check for NA or Inf
			if (!(re_model_templ_->IsGaussLikelihood())) {
				if (std::isnan(neg_log_likelihood) || std::isinf(neg_log_likelihood)) {
					re_model_templ_->ResetLaplaceApproxModeToPreviousValue();
				}
				else if (calc_gradient) {
					for (int i = 0; i < (int)(gradient.size()); ++i) {
						if (std::isnan(gradient[i]) || std::isinf(gradient[i])) {
							re_model_templ_->ResetLaplaceApproxModeToPreviousValue();
							break;
						}
					}
				}
			}
			return neg_log_likelihood;
		}

		bool HasCovariates() {
			return(re_model_templ_->HasCovariates());
		}

		/*!
		* \brief Set the iteration number in re_model_templ_ (e.g. for correlation-based neighbor selection in Vecchia approximations)
		* \param iter iteration number
		*/
		void SetNumIter(int iter) {
			re_model_templ_->SetNumIter(iter);
		}

		/*!
		* \brief Write the current values of profiled-out variables (if there are any such as nugget effects, regression coefficients) to their lag1 variables
		*/
		void SetLag1ProfiledOutVariables() {
			re_model_templ_->SetLag1ProfiledOutVariables(profile_out_error_variance_, profile_out_regression_coef_);
		}

		/*!
		* \brief Reset the profiled-out variables (if there are any such as nugget effects, regression coefficients) to their lag1 variables
		*/
		void ResetProfiledOutVariablesToLag1() {
			re_model_templ_->ResetProfiledOutVariablesToLag1(profile_out_error_variance_, profile_out_regression_coef_);
		}

		/*!
		* \brief Save the current modes of the Laplace approximations as lag1 modes (does nothing for a Gaussian likelihood).
		*		This is called once per accepted iterate of the optimizer. The modes are changed by every evaluation of the
		*		objective function, in particular also by the candidate points of a line search. If a line search is not
		*		successful and the optimizer thus goes back to the parameters of the previous iterate, the modes need to be
		*		reset accordingly with 'ResetModesToLag1()'. Otherwise, the modes do not correspond to the parameters of the
		*		optimizer, and the objective function value of the optimizer can then not be reproduced anymore
		*/
		void SetLag1Modes() {
			re_model_templ_->SaveModeStates(modes_lag1_, SigmaI_modes_lag1_);
			modes_lag1_have_been_set_ = true;
		}

		/*!
		* \brief Report that a line search has not been successful, i.e., that no step length satisfying the convergence
		*		criteria of the line search has been found. The optimizer then terminates without having converged
		*/
		void SetLineSearchHasNotBeenSuccessful() {
			re_model_templ_->SetLineSearchHasNotBeenSuccessful(true);
		}

		/*!
		* \brief Reset the modes of the Laplace approximations to their lag1 modes (see 'SetLag1Modes()')
		*/
		void ResetModesToLag1() {
			if (modes_lag1_have_been_set_) {
				re_model_templ_->RestoreModeStates(modes_lag1_, SigmaI_modes_lag1_);
			}
		}

		/*!
		* \brief True if the mode finding of every trial point of a line search starts at the modes of the current iterate
		*		(see 'ResetModesToLag1()'), otherwise it starts at the modes of the previous trial point
		*/
		bool ResetModesEveryTrialPoint() const {
			return re_model_templ_->ResetModesLineSearchLBFGS();
		}

		/*!
		* \brief Save the current modes of the Laplace approximations as the modes of the best point found so far in a
		*		line search ('x_lo' in 'LineSearchNocedalWright'). This function must be called whenever the current
		*		point of a line search becomes this best point, since a line search can return the best point found so
		*		far instead of the point that has been evaluated last (namely if the strong Wolfe condition is not
		*		satisfied when the maximal number of line search iterations is reached). The modes are then restored
		*		with 'RestoreModesLo()'. Otherwise, the modes correspond to a point that has been rejected by the line
		*		search and not to the point that is returned by it
		*/
		void SaveModesLo() {
			re_model_templ_->SaveModeStates(modes_lo_, SigmaI_modes_lo_);
			modes_lo_have_been_set_ = true;
		}

		/*!
		* \brief Restore the modes that have been saved with 'SaveModesLo()'. Note that all other quantities that
		*		depend on the modes (and the covariance matrices) are recalculated for the restored modes when the
		*		gradient is calculated the next time, see 'CalcGradPars()' in re_model_template.h
		*/
		void RestoreModesLo() {
			if (modes_lo_have_been_set_) {
				re_model_templ_->RestoreModeStates(modes_lo_, SigmaI_modes_lo_);
			}
		}

		/*!
		* \brief Save the current values of the profiled-out variables (if there are any such as nugget effects,
		*		regression coefficients) as the ones of the best point found so far in a line search ('x_lo' in
		*		'LineSearchNocedalWright'), see 'SaveModesLo()'. They are changed by every evaluation of the objective
		*		function, exactly like the modes, and are restored with 'RestoreProfiledOutVariablesLo()'
		*/
		void SaveProfiledOutVariablesLo() {
			re_model_templ_->SaveProfiledOutVariables(profile_out_error_variance_, profile_out_regression_coef_,
				sigma2_lo_, beta_lo_);
			profiled_out_variables_lo_have_been_set_ = true;
		}

		/*!
		* \brief Restore the profiled-out variables that have been saved with 'SaveProfiledOutVariablesLo()'
		*/
		void RestoreProfiledOutVariablesLo() {
			if (profiled_out_variables_lo_have_been_set_) {
				re_model_templ_->RestoreProfiledOutVariables(profile_out_error_variance_, profile_out_regression_coef_,
					sigma2_lo_, beta_lo_);
			}
		}

		/*!
		* \brief Indicates whether inducing points or/and correlation-based nearest neighbors for Vecchia approximation should be updated
		* \param force_redermination If true, inducing points/neighbors are redetermined if applicaple irrespective of num_iter_
		* \return True, if inducing points/nearest neighbors have been redetermined
		*/
		bool ShouldRedetermineNearestNeighborsVecchiaInducingPointsFITC(bool force_redermination) {
			return(re_model_templ_->ShouldRedetermineNearestNeighborsVecchiaInducingPointsFITC(force_redermination));
		}

		/*!
		* \brief Redetermine inducing points or/and correlation-based nearest neighbors for Vecchia approximation
		* \param force_redermination If true, inducing points/neighbors are redetermined if applicaple irrespective of num_iter_
		*/
		void RedetermineNearestNeighborsVecchiaInducingPointsFITC(bool force_redermination) {
			re_model_templ_->RedetermineNearestNeighborsVecchiaInducingPointsFITC(force_redermination);
		}

		/*!
		* \brief Indicates whether covariance and auxiliary parameters should be estimated
		* \return True, if covariance and auxiliary parameters should be estimated
		*/
		bool LearnCovarianceParameters() {
			return(learn_cov_aux_pars_);
		}

		bool IsGaussLikelihood() {
			return(re_model_templ_->IsGaussLikelihood());
		}

		bool ProfileOutRegreCoef() {
			return(re_model_templ_->IsGaussLikelihood() && re_model_templ_->HasCovariates() && profile_out_regression_coef_);
		}

		bool ProfileOutErrorVariance() {
			return(re_model_templ_->IsGaussLikelihood() && profile_out_error_variance_);
		}		

		/*!
		* \brief Print out trace information
		* \param pars Current parameters
		* \param iter iteration number
		* \param fx current objective value (negative log-lilekihood
		*/
		void Logging(const vec_t& pars,
			int iter,
			double fx) const {
			vec_t cov_pars, beta, aux_pars;
			const double* aux_pars_ptr = nullptr;
			bool estimate_coef_using_bfgs = re_model_templ_->HasCovariates() && !profile_out_regression_coef_;
			bool estimate_coef_using_wls = re_model_templ_->HasCovariates() && profile_out_regression_coef_;
			// Determine number of covariance and linear regression coefficient parameters
			int num_cov_pars_optim = 0, num_coef = 0, num_aux_pars = 0;
			if (learn_cov_aux_pars_) {
				num_cov_pars_optim = re_model_templ_->GetNumCovPar();
				if (profile_out_error_variance_) {
					num_cov_pars_optim -= 1;
				}
				if (re_model_templ_->EstimateAuxPars()) {
					num_aux_pars = re_model_templ_->NumAuxPars();
				}
			}
			if (estimate_coef_using_bfgs) {
				num_coef = re_model_templ_->GetNumCoef();
			}
			CHECK((int)pars.size() == num_cov_pars_optim + num_coef + num_aux_pars);
			// Extract covariance parameters, regression coefficients, and additional likelihood parameters from pars vector
			if (learn_cov_aux_pars_) {
				if (profile_out_error_variance_) {
					cov_pars = vec_t(num_cov_pars_optim + 1);
					cov_pars[0] = re_model_templ_->Sigma2();//nugget effect
					cov_pars.segment(1, num_cov_pars_optim) = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
				}
				else {
					cov_pars = pars.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
				}
				if (re_model_templ_->EstimateAuxPars()) {
					aux_pars = pars.segment(num_cov_pars_optim + num_coef, num_aux_pars).array().exp().matrix();
					aux_pars_ptr = aux_pars.data();
				}
			}
			else {
				cov_pars = cov_pars_;
				aux_pars_ptr = re_model_templ_->GetAuxPars();
			}
			if (gneiting_coords_) {
				vec_t cov_pars_gneiting, jac_unused;
				GneitingCovParsFromOptimCoords(pars.segment(0, num_cov_pars_optim), cov_pars_gneiting, jac_unused);
				cov_pars.segment(profile_out_error_variance_ ? 1 : 0, num_cov_pars_optim) = cov_pars_gneiting;
			}
			if (estimate_coef_using_bfgs) {
				beta = pars.segment(num_cov_pars_optim, num_coef);
			}
			else if(estimate_coef_using_wls){
				re_model_templ_->GetBeta(beta);
			}
			Log::REDebug("GPModel: parameters after optimization iteration number %d: ", iter);
			re_model_templ_->PrintTraceParameters(cov_pars, beta, aux_pars_ptr, learn_cov_aux_pars_);
			if (re_model_templ_->IsGaussLikelihood()) {
				Log::REDebug("Negative log-likelihood: %g", fx);
			}
			else {
				Log::REDebug("Approximate negative marginal log-likelihood: %g", fx);
			}
		}//end Logging

		/*!
		* \brief Get the maximal step length along a direction such that the change in the parameters is not overly large
		* \param pars Current / lag1 value of pars
		* \param neg_step_dir Negative step direction for making updates
		*/
		double GetMaximalLearningRate(const vec_t& pars,
			vec_t& neg_step_dir) const {
			bool estimate_coef_using_bfgs = re_model_templ_->HasCovariates() && !profile_out_regression_coef_;
			// Determine number of covariance and linear regression coefficient parameters
			int num_cov_pars_optim = 0, num_coef = 0, num_aux_pars = 0;
			if (learn_cov_aux_pars_) {
				num_cov_pars_optim = re_model_templ_->GetNumCovPar();
				if (profile_out_error_variance_) {
					num_cov_pars_optim -= 1;
				}
				if (re_model_templ_->EstimateAuxPars()) {
					num_aux_pars = re_model_templ_->NumAuxPars();
				}
			}
			if (estimate_coef_using_bfgs) {
				num_coef = re_model_templ_->GetNumCoef();
			}
			CHECK((int)pars.size() == num_cov_pars_optim + num_coef + num_aux_pars);
			CHECK((int)neg_step_dir.size() == num_cov_pars_optim + num_coef + num_aux_pars);
			double max_lr = 1e99;
			if (learn_cov_aux_pars_) {
				vec_t neg_step_dir_cov_aux_pars(num_cov_pars_optim + num_aux_pars);
				neg_step_dir_cov_aux_pars.segment(0, num_cov_pars_optim) = neg_step_dir.segment(0, num_cov_pars_optim);
				if (re_model_templ_->EstimateAuxPars()) {
					neg_step_dir_cov_aux_pars.segment(num_cov_pars_optim, num_aux_pars) = neg_step_dir.segment(num_cov_pars_optim + num_coef, num_aux_pars);
				}
				max_lr = re_model_templ_->MaximalLearningRateCovAuxPars(neg_step_dir_cov_aux_pars);
			}
			if (estimate_coef_using_bfgs) {
				vec_t beta = pars.segment(num_cov_pars_optim, num_coef);
				vec_t neg_step_dir_beta = neg_step_dir.segment(num_cov_pars_optim, num_coef);
				double max_lr_beta = re_model_templ_->MaximalLearningRateCoef(beta, neg_step_dir_beta);
				if (max_lr_beta < max_lr) {
					max_lr = max_lr_beta;
				}
			}
			return(max_lr);
		}//end GetMaximalLearningRate

	};//end EvalLLforLBFGSpp

	/*!
	* \brief While an object of this class exists, the gradients of the 'space_time_gneiting' covariance function w.r.t. alpha, beta, and
	*		delta are on the natural scale (see 'SetGradNaturalScaleGneiting' in re_model_template.h). The log-scale is restored when it
	*		is destroyed, also if an exception is thrown, since, e.g., standard errors assume the log-scale
	*/
	template<typename T_mat, typename T_chol>
	class GradNaturalScaleGneitingGuard {
	public:
		GradNaturalScaleGneitingGuard(REModelTemplate<T_mat, T_chol>* re_model_templ,
			bool active) : re_model_templ_(re_model_templ), active_(active) {
			if (active_) {
				re_model_templ_->SetGradNaturalScaleGneiting(true);
			}
		}
		~GradNaturalScaleGneitingGuard() {
			if (active_) {
				re_model_templ_->SetGradNaturalScaleGneiting(false);
			}
		}
		GradNaturalScaleGneitingGuard(const GradNaturalScaleGneitingGuard&) = delete;
		GradNaturalScaleGneitingGuard& operator=(const GradNaturalScaleGneitingGuard&) = delete;
	private:
		REModelTemplate<T_mat, T_chol>* re_model_templ_;
		bool active_;
	};

	/*!
	* \brief Find minimum for parameters using an external optimization library (OptimLib)
	* \param Pointer to main re_model_template.h object
	* \param cov_pars[out] Covariance parameters (initial values and output written on it). Note: any potential estimated additional likelihood parameters (aux_pars) are also written on this
	* \param beta[out] Linear regression coefficients (if there are any) (initial values and output written on it)
	* \param fixed_effects Externally provided fixed effects component of location parameter (only used for non-Gaussian likelihoods)
	* \param max_iter Maximal number of iterations
	* \param delta_rel_conv Convergence criterion: stop iteration if relative change in in parameters is below this value
	* \param convergence_criterion The convergence criterion used for terminating the optimization algorithm. Options: "relative_change_in_log_likelihood" or "relative_change_in_parameters"
	* \param num_it[out] Number of iterations
	* \param learn_cov_aux_pars If true, covariance parameters and additional likelihood parameters (aux_pars) are estimated, otherwise not
	* \param optimizer Optimizer
	* \param profile_out_error_variance If true, the error variance sigma is profiled out (=use closed-form expression for error / nugget variance)
	* \param profile_out_regression_coef If true, the linear regression coefficients are profiled out (= use closed-form WLS expression). Applies only to lbfgs and Gaussian likelihood
	* \param[out] neg_log_likelihood Value of negative log-likelihood or approximate marginal negative log-likelihood for non-Gaussian likelihoods
	* \param num_cov_par Number of covariance parameters
	* \param nb_aux_pars Number of auxiliary parameters
	* \param aux_pars Pointer to aux_pars_ in likelihoods.h
	* \param has_covariates If true, the model linearly incluses covariates
	* \param initial_step_factor Only for 'lbfgs': The initial step length in the first iteration is this factor divided by the search direction (i.e. gradient)
	* \param reuse_m_bfgs_from_previous_call If true, the approximate Hessian for the LBFGS are kept at the values from a previous call and not re-initialized (applies only to LBFGSSolver)
	* \param m_lbfgs Number of corrections to approximate the inverse Hessian matrix for the lbfgs optimizer
	* \param max_num_restarts_lbfgs Maximal number of restarts of the lbfgs optimizers after they have terminated (only for 'lbfgs' and
	*		'lbfgs_linesearch_nocedal_wright'). A restart continues from the current parameters with a re-initialized approximate Hessian.
	*		Restarts are only done as long as the objective function still decreases by more than 'delta_rel_conv' and as long as the total
	*		number of iterations is below 'max_iter'. This can help when the line search fails (e.g., for non-smooth approximate marginal
	*		likelihoods such as the one of the 'asymmetric_laplace' likelihood), since lbfgs then terminates without having converged
	* \param[out] convergence_criterion_satisfied True if the optimizer has terminated since its convergence criterion was satisfied,
	*		false if it has terminated since the maximal number of iterations was reached. This cannot be inferred from 'num_it', which
	*		is the same in both cases when the criterion is satisfied in the last allowed iteration
	*/
	template<typename T_mat, typename T_chol>
	void OptimExternal(REModelTemplate<T_mat, T_chol>* re_model_templ,
		vec_t& cov_pars,
		vec_t& beta,
		const double* fixed_effects,
		int max_iter,
		double delta_rel_conv,
		string_t convergence_criterion,
		int& num_it,
		bool learn_cov_aux_pars,
		string_t optimizer,
		bool profile_out_error_variance,
		bool profile_out_regression_coef,
		double& neg_log_likelihood,
		int num_cov_par,
		int nb_aux_pars,
		const double* aux_pars,
		bool has_covariates,
		double initial_step_factor,
		bool reuse_m_bfgs_from_previous_call,
		int m_lbfgs,
		int max_num_restarts_lbfgs,
		bool& convergence_criterion_satisfied) {
		// Some checks
		if (re_model_templ->EstimateAuxPars()) {
			CHECK(num_cov_par + nb_aux_pars == (int)cov_pars.size());
		}
		else {
			CHECK(num_cov_par == (int)cov_pars.size());
		}
		if (profile_out_regression_coef) {
			CHECK(optimizer == "lbfgs" || optimizer == "lbfgs_linesearch_nocedal_wright");
		}
		//if (has_covariates) {
		//	CHECK(beta.size() == X_.cols());
		//}
		// Determine number of covariance and linear regression coefficient parameters
		int num_cov_pars_optim = 0, num_coef = 0, num_aux_pars = 0;
		if (learn_cov_aux_pars) {
			num_cov_pars_optim = num_cov_par;
			if (profile_out_error_variance) {
				num_cov_pars_optim = num_cov_par - 1;
			}
			if (re_model_templ->EstimateAuxPars()) {
				num_aux_pars = nb_aux_pars;
			}
		}
		if (has_covariates && !profile_out_regression_coef) {
			num_coef = (int)beta.size();
		}
		// Initialization of parameters
		vec_t pars_init(num_cov_pars_optim + num_coef + num_aux_pars);//order of parameters: 1. cov_pars, 2. coefs, 3. aux_pars
		if (learn_cov_aux_pars) {
			if (profile_out_error_variance) {
				pars_init.segment(0, num_cov_pars_optim) = cov_pars.segment(1, num_cov_pars_optim).array().log().matrix();//exclude nugget and transform to log-scale
			}
			else {
				pars_init.segment(0, num_cov_pars_optim) = cov_pars.segment(0, num_cov_pars_optim).array().log().matrix();//transform to log-scale
			}
			if (re_model_templ->EstimateAuxPars()) {
				for (int i = 0; i < num_aux_pars; ++i) {
					pars_init[num_cov_pars_optim + num_coef + i] = std::log(aux_pars[i]);//transform to log-scale
				}
			}
		}
		if (has_covariates && !profile_out_regression_coef) {
			pars_init.segment(num_cov_pars_optim, num_coef) = beta;//regresion coefficients
		}
		// For a single 'space_time_gneiting' GP, 'lbfgs' works on the covariance parameters in the coordinates of 'GneitingCovParsToOptimCoords'
		const bool gneiting_coords = learn_cov_aux_pars && optimizer == "lbfgs" && re_model_templ->UseGneitingOptimCoords(profile_out_error_variance);
		if (gneiting_coords) {
			CHECK(num_cov_pars_optim == 7);
			vec_t phi_init;
			GneitingCovParsToOptimCoords(cov_pars.segment(profile_out_error_variance ? 1 : 0, num_cov_pars_optim), phi_init);
			pars_init.segment(0, num_cov_pars_optim) = phi_init;
		}
		//Do optimization
		optim::algo_settings_t settings;
		settings.iter_max = max_iter;
		OptDataOptimLib<T_mat, T_chol> opt_data = OptDataOptimLib<T_mat, T_chol>(re_model_templ, fixed_effects, learn_cov_aux_pars,
			cov_pars.segment(0, num_cov_par), profile_out_error_variance, &settings, optimizer);
		if (convergence_criterion == "relative_change_in_parameters") {
			settings.rel_sol_change_tol = delta_rel_conv;
			settings.rel_objfn_change_tol = 1e-20;
			settings.grad_err_tol = 1e-20;
		}
		else if (convergence_criterion == "relative_change_in_log_likelihood") {
			settings.rel_objfn_change_tol = delta_rel_conv;
			settings.grad_err_tol = delta_rel_conv;
			settings.rel_sol_change_tol = 1e-20;
		}
		//the optimizers of OptimLib return whether they converged ('error_reporting()' in external_libs/OptimLib),
		//	which they also do when the criterion is satisfied in the last allowed iteration. The returned value only
		//	covers the change in the objective function, though, and not the change in the parameters, see below
		if (optimizer == "nelder_mead") {
			convergence_criterion_satisfied = optim::nm(pars_init, EvalLLforOptimLib<T_mat, T_chol>, &opt_data, settings);
		}
		else if (optimizer == "bfgs_optim_lib") {
			convergence_criterion_satisfied = optim::bfgs(pars_init, EvalLLforOptimLib<T_mat, T_chol>, &opt_data, settings);
		}
		else if (optimizer == "adam") {
			settings.gd_settings.method = 6;
			settings.gd_settings.ada_max = false;
			convergence_criterion_satisfied = optim::gd(pars_init, EvalLLforOptimLib<T_mat, T_chol>, &opt_data, settings);
		}
		else if (optimizer == "lbfgs" || optimizer == "lbfgs_linesearch_nocedal_wright") {
			LBFGSpp::LBFGSParam<double> param_LBFGSpp;
			param_LBFGSpp.max_iterations = max_iter;
			param_LBFGSpp.past = 1;//convergence should be determined by checking the change in the objective function and not the norm of the gradient
			param_LBFGSpp.delta = delta_rel_conv;//tolerence for relative change in objective function as convergence chec
			param_LBFGSpp.epsilon = 1e-20;//tolerance for norm of gradient as convergence check
			param_LBFGSpp.epsilon_rel = 1e-20;//tolerance for norm of gradient relative to norm of parameters as convergence check
			param_LBFGSpp.max_linesearch = 20;
			param_LBFGSpp.m = m_lbfgs;
			param_LBFGSpp.initial_step_factor = initial_step_factor;
			EvalLLforLBFGSpp<T_mat, T_chol> ll_fun(re_model_templ, fixed_effects, learn_cov_aux_pars,
				cov_pars.segment(0, num_cov_par), profile_out_error_variance, profile_out_regression_coef, gneiting_coords);
			GradNaturalScaleGneitingGuard<T_mat, T_chol> grad_natural_scale_guard(re_model_templ, gneiting_coords);
			// A single run of lbfgs can terminate without having converged, in particular when the line search fails
			//	(this happens, e.g., for non-smooth approximate marginal likelihoods). 'max_num_restarts_lbfgs' restarts
			//	are then done from the current parameters with a re-initialized approximate Hessian (the first search
			//	direction after a restart is the steepest descent direction, which is always a descent direction). Nothing
			//	else is changed ("warm" restart), see 'cold_restart_lbfgs' in re_model_template.h for "cold" restarts.
			//	Restarting stops as soon as the objective function does not decrease by more than 'delta_rel_conv' anymore.
			//	The best point found is returned together with its modes
			num_it = 0;
			bool do_restarts = max_num_restarts_lbfgs > 0, last_point_is_best = false;
			double nll_lag1 = std::numeric_limits<double>::infinity(), nll_best = std::numeric_limits<double>::infinity();
			vec_t pars_best, grad_dummy(pars_init.size());
			std::vector<vec_t> modes_best, SigmaI_modes_best;// the modes corresponding to 'pars_best'
			for (int restart = 0; restart <= max_num_restarts_lbfgs; ++restart) {
				param_LBFGSpp.max_iterations = max_iter - num_it;//the restarts share the total budget of 'max_iter' iterations
				bool reuse_m_bfgs = reuse_m_bfgs_from_previous_call && restart == 0;//restarts use a re-initialized approximate Hessian
				int num_it_restart = 0;
				// With 'reset_modes_line_search_lbfgs', the objective function value of the optimizer is a variable of its own.
				//	Otherwise, it is 'neg_log_likelihood', the value stored in the model, which evaluations of the model can change
				//	without the optimizer noticing it, e.g., the calculation of the gradient after an unsuccessful line search, which
				//	finds the modes anew
				const bool separate_objective_value = re_model_templ->ResetModesLineSearchLBFGS();
				double nll_optimizer = neg_log_likelihood;
				double& fx_optimizer = separate_objective_value ? nll_optimizer : neg_log_likelihood;
				if (optimizer == "lbfgs") {
					param_LBFGSpp.linesearch = 1;//LBFGS_LINESEARCH_BACKTRACKING_ARMIJO
					LBFGSpp::LBFGSSolver<double, LBFGSpp::LineSearchBacktracking> solver(param_LBFGSpp);
					num_it_restart = solver.minimize(ll_fun, pars_init, fx_optimizer, reuse_m_bfgs, re_model_templ->GetMBFGS());
					convergence_criterion_satisfied = solver.CriterionSatisfied();
					if (restart == 0) {
						re_model_templ->SetConvergedFirstIterationAfterBacktracking(solver.ConvergedFirstIterationAfterBacktracking());
					}
				}
				else if (optimizer == "lbfgs_linesearch_nocedal_wright") {
					param_LBFGSpp.linesearch = 3;//LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE
					LBFGSpp::LBFGSSolver<double, LBFGSpp::LineSearchNocedalWright> solver(param_LBFGSpp);
					num_it_restart = solver.minimize(ll_fun, pars_init, fx_optimizer, reuse_m_bfgs, re_model_templ->GetMBFGS());
					convergence_criterion_satisfied = solver.CriterionSatisfied();
					if (restart == 0) {
						re_model_templ->SetConvergedFirstIterationAfterBacktracking(solver.ConvergedFirstIterationAfterBacktracking());
					}
				}
				if (separate_objective_value) {
					neg_log_likelihood = nll_optimizer;
				}
				num_it += num_it_restart;
				double nll_current = neg_log_likelihood;
				if (do_restarts) {
					// Keep track of the best restart. The modes are saved as well since mode finding can be start-dependent,
					//	and the objective function value of this restart can thus only be reproduced when restoring the modes
					//	together with the parameters below. Note: the modes correspond to the parameters returned by the
					//	optimizer also when a line search has not been successful (see 'SetLag1Modes()' in optim_utils.h)
					last_point_is_best = nll_current < nll_best;
					if (last_point_is_best) {
						nll_best = nll_current;
						pars_best = pars_init;
						re_model_templ->SaveModeStates(modes_best, SigmaI_modes_best);
					}
				}
				// Note: the improvement is checked before the maximal number of restarts, see the corresponding comment
				//	for the "cold" restarts in re_model_template.h
				if (restart > 0) {// a restart is always done after the first run since it cannot be known whether lbfgs has terminated prematurely
					double rel_improvement = (nll_lag1 - nll_current) / std::max(std::abs(nll_lag1), 1.);
					if (rel_improvement <= delta_rel_conv) {
						re_model_templ->SetRestartsHaveStoppedWithoutImprovement(true);//a restart did not improve the objective function anymore
						break;
					}
				}
				if (restart >= max_num_restarts_lbfgs || num_it >= max_iter) {
					break;
				}
				nll_lag1 = nll_current;
				string_t ll_str = re_model_templ->IsGaussLikelihood() ? "negative log-likelihood" : "approximate negative marginal log-likelihood";
				Log::REDebug(" ");
				Log::REDebug(("GPModel: the optimization is restarted ('warm' restart number %d) after %d iterations. "
					"The optimization continues from the current parameters with a re-initialized approximate Hessian. "
					"Current " + ll_str + ": %g ").c_str(),
					restart + 1, num_it, nll_current);
			}//end loop over restarts
			if (do_restarts && !last_point_is_best && pars_best.size() > 0) {//'pars_best.size() == 0' if no restart has ever been the best one (e.g., if NA or Inf occurred in all of them)
				// a restart can end at a worse point than a previous one -> return the best point found. The modes
				//	corresponding to this point are restored such that the re-evaluation below reproduces the objective
				//	function value obtained by the optimizer (mode finding is deterministic given the starting mode)
				pars_init = pars_best;
				re_model_templ->RestoreModeStates(modes_best, SigmaI_modes_best);
				neg_log_likelihood = ll_fun(pars_init, grad_dummy, true, false);//re-evaluate to also reset the profiled-out variables and all quantities depending on the mode
			}
		}
		//else if (optimizer == "adadelta") {// adadelta currently not supported as default settings do not always work
		//	settings.gd_settings.method = 5;
		//	optim::gd(pars_init, EvalLLforOptimLib<T_mat, T_chol>, &opt_data, settings);
		//}
		if (optimizer != "lbfgs" && optimizer != "lbfgs_linesearch_nocedal_wright") {//only for optimizers from OptimLib
			num_it = (int)settings.opt_iter;
			//The optimizers of OptimLib stop when the error of one of their two convergence criteria is within its
			//	tolerance or when the maximal number of iterations is reached. The value they return covers only the
			//	first criterion ('rel_objfn_change' for 'nm', 'grad_err' for 'gd'), the error of the second one is
			//	reported in 'opt_rel_sol_change'. Whichever of the two GPBoost has selected through
			//	'convergence_criterion' is the one whose tolerance is not set to 1e-20 above, so the two conditions
			//	together say whether the optimizer converged, for every criterion and also in the last iteration
			convergence_criterion_satisfied = convergence_criterion_satisfied ||
				settings.opt_rel_sol_change <= settings.rel_sol_change_tol;
			neg_log_likelihood = settings.opt_fn_value;
			if (profile_out_error_variance || profile_out_regression_coef) {
				vec_t* grad_dummy = nullptr;
				EvalLLforOptimLib<T_mat, T_chol>(pars_init, grad_dummy, &opt_data);//re-evaluate log-likelihood to make sure that the profiled-out variables are correct
			}
		}
		// Transform parameters back for export
		if (learn_cov_aux_pars) {
			if (profile_out_error_variance) {
				cov_pars[0] = re_model_templ->Sigma2();
				cov_pars.segment(1, num_cov_par - 1) = pars_init.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
			}
			else {
				cov_pars.segment(0, num_cov_par) = pars_init.segment(0, num_cov_pars_optim).array().exp().matrix();//back-transform to original scale
			}
			if (re_model_templ->EstimateAuxPars()) {
				for (int i = 0; i < num_aux_pars; ++i) {
					cov_pars[num_cov_par + i] = std::exp(pars_init[num_cov_pars_optim + num_coef + i]);//back-transform to original scale
				}
			}
			if (gneiting_coords) {
				vec_t cov_pars_gneiting, jac_unused;
				GneitingCovParsFromOptimCoords(pars_init.segment(0, num_cov_pars_optim), cov_pars_gneiting, jac_unused);
				cov_pars.segment(profile_out_error_variance ? 1 : 0, num_cov_pars_optim) = cov_pars_gneiting;
			}
		}
		if (has_covariates && !profile_out_regression_coef) {
			beta = pars_init.segment(num_cov_pars_optim, num_coef);
		}
	}//end OptimExternal

}

#endif   // GPB_OPTIMLIB_UTILS_H_
