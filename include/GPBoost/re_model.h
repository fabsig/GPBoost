/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_RE_MODEL_H_
#define GPB_RE_MODEL_H_

#include <GPBoost/type_defs.h>
#include <GPBoost/re_model_template.h>
#include <LightGBM/export.h>

#include <memory>

namespace GPBoost {

	/*!
	* \brief This class models the random effects components
	*
	*    Some details:
	*       1. It collects the different random effect components
	*		2. It allows for doing the necessary random effect related computations
	*/

	class REModel {
	public:
		/*! \brief Null costructor */
		LIGHTGBM_EXPORT REModel();

		/*!
		* \brief Costructor
		* \param num_data Number of data points
		* \param cluster_ids_data IDs / labels indicating independent realizations of random effects / Gaussian processes (same values = same process realization)
		* \param re_group_data Labels of group levels for the grouped random effects in column-major format (i.e. first the levels for the first effect, then for the second, etc.). Every group label needs to end with the null character '\0'
		* \param num_re_group Number of grouped (intercept) random effects
		* \param re_group_rand_coef_data Covariate data for grouped random coefficients
		* \param ind_effect_group_rand_coef Indices that relate every random coefficients to a "base" intercept grouped random effect. Counting start at 1.
		* \param num_re_group_rand_coef Number of grouped random coefficient
		* \param drop_intercept_group_rand_effect Indicates whether intercept random effects are dropped (only for random coefficients). If drop_intercept_group_rand_effect[k] > 0, the intercept random effect number k is dropped. Only random effects with random slopes can be dropped.
		* \param num_gp Number of (intercept) Gaussian processes
		* \param gp_coords_data Coordinates (features) for Gaussian process
		* \param dim_gp_coords Dimension of the coordinates (=number of features) for Gaussian process
		* \param gp_rand_coef_data Covariate data for Gaussian process random coefficients
		* \param num_gp_rand_coef Number of Gaussian process random coefficients
		* \param cov_fct Type of covariance function for Gaussian process (GP)
		* \param cov_fct_shape Shape parameter of covariance function (=smoothness parameter for Matern and Wendland covariance. This parameter is irrelevant for some covariance functions such as the exponential or Gaussian
		* \param cov_fct_order Order m of the 'hurst' and 'hurst_ard' covariance functions (m - 1 < H < m). This must be 1 for all other covariance functions
		* \param gp_approx Type of GP-approximation for handling large data
		* \param cov_fct_taper_range Range parameter of the Wendland covariance function and Wendland correlation taper function. We follow the notation of Bevilacqua et al. (2019, AOS)
		* \param cov_fct_taper_shape Shape parameter of the Wendland covariance function and Wendland correlation taper function. We follow the notation of Bevilacqua et al. (2019, AOS)
		* \param num_neighbors The number of neighbors used in the Vecchia approximation
		* \param vecchia_ordering Ordering used in the Vecchia approximation. "none" = no ordering, "random" = random ordering
		* \param num_ind_points Number of inducing points / knots for, e.g., a predictive process approximation
		* \param cover_tree_radius Radius (= "spatial resolution") for the cover tree algorithm
		* \param ind_points_selection Method for choosing inducing points
		* \param likelihood Likelihood function for the observed response variable
		* \param likelihood_additional_param Additional parameter for the likelihood which cannot be estimated (e.g., degrees of freedom for likelihood = "t")
		* \param matrix_inversion_method Method which is used for matrix inversion
		* \param seed Seed used for model creation (e.g., random ordering in Vecchia approximation)
		* \param num_parallel_threads Number of parallel threads for OMP
		* \param GPU_use If TRUE, GPU acceleration will be used if supported.
		* \param has_weights True, if sample weights should be used
		* \param weights Sample weights. For Gaussian likelihoods, the error variance of observation i is divided by weights[i].
		*                For non-Gaussian likelihoods, the conditional log-likelihood contribution of observation i is multiplied by weights[i].
		* \param likelihood_learning_rate Likelihood learning rate for generalized Bayesian inference (only non-Gaussian likelihoods)
		* \param num_additional_likelihood_data Number of columns of 'additional_likelihood_data' (0 = none)
		* \param additional_likelihood_data Observation-level data required by some likelihoods in addition to the response variable
		*		(column-major, num_data x num_additional_likelihood_data), e.g., the number of events for "tweedie_joint"
		*/
		LIGHTGBM_EXPORT REModel(data_size_t num_data,
			const data_size_t* cluster_ids_data,
			const char* re_group_data,
			data_size_t num_re_group,
			const double* re_group_rand_coef_data,
			const data_size_t* ind_effect_group_rand_coef,
			data_size_t num_re_group_rand_coef,
			const int* drop_intercept_group_rand_effect,
			data_size_t num_gp,
			const double* gp_coords_data,
			int dim_gp_coords,
			const double* gp_rand_coef_data,
			data_size_t num_gp_rand_coef,
			const char* cov_fct,
			double cov_fct_shape,
			int cov_fct_order,
			const char* gp_approx,
			double cov_fct_taper_range,
			double cov_fct_taper_shape,
			int num_neighbors,
			const char* vecchia_ordering,
			int num_ind_points,
			double cover_tree_radius,
			const char* ind_points_selection,
			const char* likelihood,
			double likelihood_additional_param,
			const char* matrix_inversion_method,
			int seed,
			int num_parallel_threads,
			bool GPU_use,
			bool has_weights,
			const double* weights,
			double likelihood_learning_rate,
			int num_additional_likelihood_data = 0,
			const double* additional_likelihood_data = nullptr);

		/*! \brief Destructor */
		LIGHTGBM_EXPORT ~REModel();

		/*! \brief Disable copy */
		REModel& operator=(const REModel&) = delete;

		/*! \brief Disable copy */
		REModel(const REModel&) = delete;

		/*!
		* \brief Returns true if Gaussian data false otherwise
		* \return true if Gaussian data false otherwise
		*/
		bool GaussLikelihood() const;

		/*!
		* \brief Returns the type of likelihood
		* \return Type of likelihood
		*/
		string_t GetLikelihood() const;

		/*!
		* \brief Set the type of likelihood
		* \param likelihood Likelihood name
		*/
		void SetLikelihood(const string_t& likelihood);

		/*!
		* \brief True if likelihood type is supported
		* \return True if likelihood type is supported
		*/
		bool LikelihoodSupported(const string_t& likelihood) const;

		/*!
		* \brief Number of threads that has been specified for this model
		* \return Number of threads, or a non-positive number if none has been specified
		*/
		int GetNumParallelThreads() const {
			return num_parallel_threads_;
		}

		/*!
		* \brief Sets the number of threads of the tree-boosting of the GPBoost algorithm in which this model is used.
		*		If no number of threads has been specified for this model, its operations use this number, so that both
		*		parts of the GPBoost algorithm use the same number of threads
		* \param num_threads Parameter 'num_threads' of the boosting. If it is not positive, the default number of
		*		threads is used
		*/
		void SetNumThreadsBoosting(int num_threads) {
			num_threads_boosting_ = num_threads;
		}

		/*!
		* \brief Transform from the latent to the response variable scale (often this is the inverse link function)
		*			This is only used by the 'ConvertOutput()' function in regression_objective.hpp
		*/
		double TransformToResponseScale(const double value) const;

		string_t GetOptimizerCovPars() const;

		string_t GetOptimizerCoef() const;

		string_t GetCGPreconditionerType() const;

		/*!
		* \brief Returns the number of CG steps when the CG method was last run
		*/
		int GetNumCGSteps() const;

		/*!
		* \brief Returns the number of CG steps when the CG method was last run for the SLQ method
		*/
		int GetNumCGStepsTridiag() const;

		int GetNumModeFindingSteps() const;

		/*!
		* \brief Set configuration parameters for the optimizer
		* \param init_cov_pars Initial values for covariance parameters of RE components
		* \param lr Learning rate for covariance parameters. If lr = -999, internal default values are used (0.1 for "gradient_descent" and 1. otherwise). For "lbfgs", this is not a learning rate which multiplies every update but the length of the first trial step: it is divided by the norm of the gradient in the first iteration
		* \param acc_rate_cov Acceleration rate for covariance parameters for Nesterov acceleration (only relevant if nesterov_schedule_version == 0). If acc_rate_cov = -999, internal default values are used
		* \param max_iter Maximal number of iterations. If max_iter = -999, internal default values are used
		* \param delta_rel_conv Convergence tolerance. The algorithm stops if the relative change in eiher the log-likelihood or the parameters is below this value. For "bfgs", the L2 norm of the gradient is used instead of the relative change in the log-likelihood. If delta_rel_conv = -999, internal default values are used
		* \param use_nesterov_acc Indicates whether Nesterov acceleration is used in the gradient descent for finding the covariance parameters (only used for "gradient_descent")e
		* \param nesterov_schedule_version Which version of Nesterov schedule should be used (only relevant if use_nesterov_acc). If nesterov_schedule_version = -999, internal default values are used
		* \param trace If true, the value of the gradient is printed for some iterations
		* \param optimizer_cov Optimizer for covariance parameters
		* \param momentum_offset Number of iterations for which no mometum is applied in the beginning (only relevant if use_nesterov_acc). If momentum_offset = -999, internal default values are used
		* \param convergence_criterion The convergence criterion used for terminating the optimization algorithm. Options: "relative_change_in_log_likelihood" or "relative_change_in_parameters". If convergence_criterion = "default", internal default values are used
		* \param num_covariates Number of covariates
		* \param init_coef Initial values for the regression coefficients
		* \param lr_coef Learning rate for fixed-effect linear coefficients. If lr_coef = -999, internal default values are used
		* \param acc_rate_coef Acceleration rate for coefficients for Nesterov acceleration (only relevant if nesterov_schedule_version == 0). If acc_rate_coef = -999, internal default values are used
		* \param optimizer_coef Optimizer for linear regression coefficients
		* \param cg_max_num_it Maximal number of iterations for conjugate gradient algorithm. If cg_max_num_it = -999, internal default values are used
		* \param cg_max_num_it_tridiag Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm for tridiagonalization. If cg_max_num_it_tridiag = -999, internal default values are used
		* \param cg_delta_conv Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm when being used for parameter estimation. If cg_delta_conv = -999, internal default values are used
		* \param num_rand_vec_trace Number of random vectors (e.g. Rademacher) for stochastic approximation of the trace of a matrix. If num_rand_vec_trace = -999, internal default values are used
		* \param reuse_rand_vec_trace If true, random vectors (e.g. Rademacher) for stochastic approximation of the trace of a matrix are sampled only once at the beginning and then reused in later trace approximations, otherwise they are sampled everytime a trace is calculated
		* \param cg_preconditioner_type Type of preconditioner used for the conjugate gradient algorithm
		* \param seed_rand_vec_trace Seed number to generate random vectors (e.g. Rademacher) for stochastic approximation of the trace of a matrix
		* \param piv_chol_rank Rank of the pivoted cholseky decomposition used as preconditioner of the conjugate gradient algorithm. If piv_chol_rank = -999, internal default values are used
		* \param init_aux_pars Initial values for values for aux_pars_ (e.g., shape parameter of gamma likelihood)
		* \param estimate_aux_pars If true, any additional parameters for non-Gaussian likelihoods are also estimated (e.g., shape parameter of gamma likelihood)
		* \param init_coef_aux_pars_from_iid_model If true, initialize regression coefficients and auxiliary parameters from an iid model.
		*        This option is ignored if init_coef is provided. If init_aux_pars is provided but init_coef is not,
		*        only regression coefficients are initialized from an iid model.
		* \param estimate_cov_par_index If estimate_cov_par_index[0] >= 0, some covariance parameters might not be estimated, estimate_cov_par_index[i] is then bool and indicates which ones are estimated
		* \param m_lbfgs Number of corrections to approximate the inverse Hessian matrix for the lbfgs optimizer. If m_lbfgs = -999, internal default values are used
		* \param delta_conv_mode_finding Used for checking convergence in mode finding algorithm for non-Gaussian likelihoods. If delta_conv_mode_finding = -999, internal default values are used
		* \param max_num_restarts_lbfgs Maximal number of restarts of the lbfgs optimizers after they have terminated. If max_num_restarts_lbfgs = -999, internal default values are used
		* \param cold_restart_lbfgs If true, restarts of the lbfgs optimizers are "cold" restarts, otherwise "warm" restarts (only relevant if max_num_restarts_lbfgs > 0)
		* \param cg_convergence_criterion Convergence criterion of the conjugate gradient algorithm ("absolute" or "relative")
		* \param cg_rel_tol Relative tolerance of the conjugate gradient algorithm
		* \param cg_abs_tol Absolute tolerance of the conjugate gradient algorithm
		* \param cg_multi_rhs_convergence How the stopping rule is aggregated over the columns of a linear system with several right-hand sides
		* \param reset_modes_line_search_lbfgs If true, the mode finding of every trial point of the line search of the "lbfgs" optimizers starts
		*		at the modes of the current iterate, and the objective function value of the optimizer is kept separate from the negative
		*		log-likelihood stored in the model
		*/
		void SetOptimConfig(double* init_cov_pars,
			double lr,
			double acc_rate_cov,
			int max_iter,
			double delta_rel_conv,
			bool use_nesterov_acc,
			int nesterov_schedule_version,
			bool trace,
			const char* optimizer,
			int momentum_offset,
			const char* convergence_criterion,
			int num_covariates,
			double* init_coef,
			double lr_coef,
			double acc_rate_coef,
			const char* optimizer_coef,
			int cg_max_num_it,
			int cg_max_num_it_tridiag,
			double cg_delta_conv,
			int num_rand_vec_trace,
			bool reuse_rand_vec_trace,
			const char* cg_preconditioner_type,
			int seed_rand_vec_trace,
			int piv_chol_rank,
			double* init_aux_pars,
			bool estimate_aux_pars,
			bool init_coef_aux_pars_from_iid_model,
			const int* estimate_cov_par_index,
			int m_lbfgs,
			double delta_conv_mode_finding,
			int max_num_restarts_lbfgs,
			bool cold_restart_lbfgs,
			const char* cg_convergence_criterion,
			double cg_rel_tol,
			double cg_abs_tol,
			const char* cg_multi_rhs_convergence,
			bool reset_modes_line_search_lbfgs);

		/*!
		* \brief Reset cov_pars_ (to their initial values).
		*/
		void ResetCovPars();

		/*!
		* \brief Find parameters that minimize the (approximate) negative log-ligelihood
		* \param y_data Response variable data
		*		For the GPBoost algorithm for Gaussian data, this equals F - y where F is the fitted value of the ensemble at the training data and y the response data.
		*		For the GPBoost algorithm for non-Gaussian data, this is ignored (and can be nullptr) as the response data has been set before.
		* \param fixed_effects Fixed effects component F of location parameter (only used for non-Gaussian data). For Gaussian data, this is ignored
		* \param called_in_GPBoost_algorithm If true, this function is called in the GPBoost algorithm, otherwise for the estimation of a GLMM
		* \param reuse_learning_rates_from_previous_call If true, the learning rates for the covariance and potential auxiliary parameters are kept at the values from the previous call and not re-initialized (can only be set to true if called_in_GPBoost_algorithm is true)
		*/
		void OptimCovPar(const double* y_data,
			const double* fixed_effects,
			bool called_in_GPBoost_algorithm,
			bool reuse_learning_rates_from_previous_call);

		/*!
		* \brief Find covariance parameters and linear regression coefficients (if there are any) that minimize the (approximate) negative log-ligelihood
		*		 Note: You should pre-allocate memory for optim_par and num_it. Their length equal the number of covariance parameters + number of linear regression coefficients and 1
		* \param y_data Response variable data
		* \param covariate_data Covariate data (=independent variables, features)
		* \param num_covariates Number of covariates
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset)
		*/
		void OptimLinRegrCoefCovPar(const double* y_data,
			const double* covariate_data,
			int num_covariates,
			const double* fixed_effects);

		/*!
		* \brief Find constant initial value of ensenmble for boosting (used only for non-Gaussian likelihoods)
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset, can be nullptr). This needs to be accounted for
		*		 here since otherwise the tree ensemble and random effects are initialized incorrectly when the user supplies an offset (init_score)
		*/
		void FindInitialValueBoosting(const double* fixed_effects);

		/*!
		* \brief Find constant initial value of ensenmble for boosting (used only for non-Gaussian likelihoods)
		* \return init_score Initial value for boosting ensemble (=initial score in LightGBM)
		*/
		double GetInitialValueBoosting(int num_set_fe);

		/*!
		* \brief Does a line search as, e.g., in Friedman (2001) to find the optimal step length for every boosting update (only used when has_gp_model_ == true)
		* \param score Current score
		* \param new_score Predictions of the new base learner
		* \param set_fixed_effects Index of the set of fixed effects (e.g., the location or the log-scale parameter) whose score the new base learner changes
		* \param reuse_learning_rates_from_previous_call If true, the learning rates for the covariance and potential auxiliary parameters are kept at the values from the previous call and not re-initialized (can only be set to true if called_in_GPBoost_algorithm is true)
		* \param[in,out] lr Optimal learning rate, the start value of the search on input
		*/
		void LineSearchLearningRate(const double* score,
			const double* new_score,
			int set_fixed_effects,
			bool reuse_learning_rates_from_previous_call,
			double& lr);

		/*!
		* \brief Calculate the value of the negative log-likelihood
		* \param y_data Response variable data
		* \param cov_pars Values for covariance parameters of RE components
		* \param[out] negll Negative log-likelihood
		* \param fixed_effects (only used for non-Gaussian data) Fixed effects component of location parameter
		* \param InitializeModeCovMat (only used for non-Gaussian data) If true, posterior mode is initialized to 0 and the covariance matrix is calculated. Otherwise, existing values are used
		* \param CalcModePostRandEff_already_done (only used for non-Gaussian data) If true, it is assumed that the posterior mode of the random effects has already been calculated
		* \param aux_pars Additional likelihood parameters on the original scale (nullptr if the current ones are used). They remain
		*		the current auxiliary parameters (e.g., for predictions), but they are not the initial values of a later estimation,
		*		see 'RestoreAuxParsBeforeEvaluation()'
		*/
		void EvalNegLogLikelihood(const double* y_data,
			double* cov_pars,
			double& negll,
			const double* fixed_effects,
			bool InitializeModeCovMat,
			bool CalcModePostRandEff_already_done,
			const double* aux_pars = nullptr);

		/*!
		* \brief Get the current value of the negative log-likelihood
		* \param[out] negll Negative log-likelihood
		*/
		void GetCurrentNegLogLikelihood(double& negll);

		/*!
		* \brief Calculate gradient wrt fixed effects F (for GPBoost algorithm) and write on input (for Gaussian data, the gradient is Psi^-1*y (=y_aux))
		* \param[out] y Input response data and output gradient written on it. 
		*		For the GPBoost algorithm for Gaussian data, the input is F - y where F is the fitted value of the ensemble at the training data and y the response data.
		*		For the GPBoost algorithm for non-Gaussian data, this input is ignored as the response data has been set before.
		*		The gradient (Psi^-1*y for Gaussian data) is then written on it as output. y needs to be of length num_data_
		* \param fixed_effects Fixed effects component F of location parameter (only used for non-Gaussian data). For Gaussian data, this is ignored (and can be set to nullptr)
		* \param calc_cov_factor If true, the covariance matrix is factorized, otherwise the existing factorization is used
		*/
		void CalcGradient(double* y, const double* fixed_effects, bool calc_cov_factor);

		/*!
		* \brief Set response data y
		* \param y Response data
		*/
		void SetY(const double* y) const;

		/*!
		* \brief Set response data y if data is of type floaf (used for GPBoost algorithm since labels are float)
		* \param y Response data
		*/
		void SetY(const float* y) const;

		/*!
		* \brief Return (last used) response variable data
		* \param[out] y Response variable data (memory needs to be preallocated)
		*/
		void GetY(double* y) const;

		/*!
		* \brief Return covariate data
		* \param[out] covariate_data covariate data
		*/
		void GetCovariateData(double* covariate_data) const;

		/*!
		* \brief Return offset data
		* \param[out] fixed_effects offset data
		*/
		void GetOffsetData(double* fixed_effects) const;

		/*!
		* \brief Set offset data
		* \param fixed_effects offset data
		*/
		void SetOffsetData(const double* fixed_effects);

		/*!
		* \brief Mark the model as being used in the GPBoost algorithm (see 'SetUsedInGPBoostAlgorithm' in 're_model_template.h')
		*/
		void SetUsedInGPBoostAlgorithm();

		bool CanCalculateStandardErrorsCovPars() const;

		/*!
		* \brief Get covariance parameters
		* \param[out] cov_par Covariance parameters stored in cov_pars_. This vector needs to be pre-allocated of length number of covariance parameters or twice this if calc_std_dev = true
		* \param calc_std_dev If true, standard deviations are also exported
		*/
		void GetCovPar(double* cov_par, bool calc_std_dev);

		/*!
		* \brief Get initial values for covariance parameters
		* \param[out] init_cov_par Initial covariance parameters stored in init_cov_pars_
		*/
		void GetInitCovPar(double* init_cov_par) const;

		/*!
		* \brief Get regression coefficients
		* \param[out] coef Regression coefficients stored in coef_. This vector needs to be pre-allocated of length number of covariates or twice this if calc_std_dev = true
		* \param calc_std_dev If true, standard deviations are also exported
		*/
		void GetCoef(double* coef, bool calc_std_dev);

		/*!
		* \brief Set the data used for making predictions (useful if the same data is used repeatedly, e.g., in validation of GPBoost)
		* \param num_data_pred Number of data points for which predictions are made
		* \param cluster_ids_data_pred IDs / labels indicating independent realizations of Gaussian processes (same values = same process realization) for which predictions are to be made
		* \param re_group_data_pred Labels of group levels for the grouped random effects in column-major format (i.e. first the levels for the first effect, then for the second, etc.). Every group label needs to end with the null character '\0'
		* \param re_group_rand_coef_data_pred Covariate data for grouped random coefficients
		* \param gp_coords_data_pred Coordinates (features) for Gaussian process
		* \param gp_rand_coef_data_pred Covariate data for Gaussian process random coefficients
		* \param covariate_data_pred Covariate data (=independent variables, features) for prediction
		* \param vecchia_pred_type Type of Vecchia approximation for making predictions. "order_obs_first_cond_obs_only" = observed data is ordered first and neighbors are only observed points, "order_obs_first_cond_all" = observed data is ordered first and neighbors are selected among all points (observed + predicted), "order_pred_first" = predicted data is ordered first for making predictions, "latent_order_obs_first_cond_obs_only"  = Vecchia approximation for the latent process and observed data is ordered first and neighbors are only observed points, "latent_order_obs_first_cond_all"  = Vecchia approximation for the latent process and observed data is ordered first and neighbors are selected among all points
		* \param num_neighbors_pred The number of neighbors used in the Vecchia approximation for making predictions (-1 means that the value already set at initialization is used)
		* \param cg_delta_conv_pred Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm when being used for prediction
		* \param nsim_var_pred Number of samples when simulation is used for calculating predictive variances
		* \param rank_pred_approx_matrix_lanczos Rank of the matrix for approximating predictive covariances obtained using the Lanczos algorithm
		*/
		void SetPredictionData(data_size_t num_data_pred,
			const data_size_t* cluster_ids_data_pred,
			const char* re_group_data_pred,
			const double* re_group_rand_coef_data_pred,
			double* gp_coords_data_pred,
			const double* gp_rand_coef_data_pred,
			const double* covariate_data_pred,
			const char* vecchia_pred_type,
			int num_neighbors_pred,
			double cg_delta_conv_pred,
			int nsim_var_pred,
			int rank_pred_approx_matrix_lanczos,
			const char* cg_convergence_criterion_pred,
			double cg_rel_tol_pred,
			double cg_abs_tol_pred);

		/*!
		* \brief Make predictions: calculate conditional mean and variances or covariance matrix
		*		 Note: You should pre-allocate memory for out_predict. With K = 'GetNumSetsFixedEffects()' (the number of location
		*			   parameter blocks) if predict_response==false and K = 1 otherwise, its length is
		*			   num_data_pred * K (predictive means, not if sample_prior==true)
		*			   + num_data_pred * num_data_pred (if predict_cov_mat==true) or num_data_pred * K (if predict_var==true)
		*			   + num_data_pred * num_post_samples (if sample_posterior==true) + num_data * num_prior_samples (if sample_prior==true)
		* \param y_obs Response variable for observed data
		* \param num_data_pred Number of data points for which predictions are made
		* \param[out] out_predict Predictive means at prediction points of the K blocks (one block after the other) followed by
		*				the predictive covariance matrix of the first block in column-major format (if predict_cov_mat==true) or the predictive
		*				variances of the K blocks (if predict_var==true), followed by the posterior samples of the first block (if sample_posterior==true)
		*				or the prior samples (if sample_prior==true), see above for the lengths
		* \param predict_cov_mat If true, the predictive/conditional covariance matrix is calculated (default=false) (predict_var and predict_cov_mat cannot be both true
		* \param predict_var If true, the predictive/conditional variances are calculated (default=false) (predict_var and predict_cov_mat cannot be both true)
		* \param predict_response If true, the response variable (label) is predicted, otherwise the latent random effects
		* \param sample_posterior If true, posterior samples are generated
		* \param sample_prior If true, prior samples are generated
		* \param num_post_samples Number of posterior samples
		* \param num_prior_samples Number of prior samples
		* \param cluster_ids_data_pred IDs / labels indicating independent realizations of Gaussian processes (same values = same process realization) for which predictions are to be made
		* \param re_group_data_pred Labels of group levels for the grouped random effects in column-major format (i.e. first the levels for the first effect, then for the second, etc.). Every group label needs to end with the null character '\0'
		* \param re_group_rand_coef_data_pred Covariate data for grouped random coefficients
		* \param gp_coords_data_pred Coordinates (features) for Gaussian process
		* \param gp_rand_coef_data_pred Covariate data for Gaussian process random coefficients
		* \param cov_pars_pred Covariance parameters of RE components
		* \param covariate_data_pred Covariate data (=independent variables, features) for prediction
		* \param use_saved_data If true previusly set data on groups, coordinates, and covariates are used and some arguments of this function are ignored
		* \param fixed_effects Fixed effects component of location parameter for observed data (only used for non-Gaussian data)
		* \param fixed_effects_pred Fixed effects component of location parameter for predicted data (only used for non-Gaussian data)
		* \param suppress_calc_cov_factor If true, the covariance matrix of the observed data is not factorized (default=false), otherwise it is dynamically decided whether to factorize or nor
		*/
		void Predict(const double* y_obs,
			data_size_t num_data_pred,
			double* out_predict,
			bool predict_cov_mat,
			bool predict_var,
			bool predict_response,
			bool sample_posterior,
			bool sample_prior,
			int num_post_samples,
			int num_prior_samples,
			const data_size_t* cluster_ids_data_pred,
			const char* re_group_data_pred,
			const double* re_group_rand_coef_data_pred,
			double* gp_coords_data_pred,
			const double* gp_rand_coef_data_pred,
			const double* cov_pars_pred,
			const double* covariate_data_pred,
			bool use_saved_data,
			const double* fixed_effects,
			const double* fixed_effects_pred,
			bool suppress_calc_cov_factor);

		/*!
		* \brief Fatal error if a prediction simulates too many vectors for the predictive (co-)variances and the posterior
		*		samples. 'Predict()' does the same check, and this function allows doing it before the memory for out_predict
		*		is allocated
		* \param num_data_pred Number of data points for which predictions are made
		* \param predict_cov_mat If true, the predictive/conditional covariance matrix is calculated
		* \param predict_var If true, the predictive/conditional variances are calculated
		* \param predict_response If true, the response variable (label) is predicted, otherwise the latent random effects
		* \param sample_posterior If true, posterior samples are generated
		* \param num_post_samples Number of posterior samples
		* \param cluster_ids_data_pred IDs / labels indicating independent realizations of Gaussian processes (same values = same process realization) for which predictions are to be made
		* \param use_saved_data If true, the previously set prediction data is used, and num_data_pred and cluster_ids_data_pred are ignored
		*/
		void CheckNumSimulatedVectorsPred(data_size_t num_data_pred,
			bool predict_cov_mat,
			bool predict_var,
			bool predict_response,
			bool sample_posterior,
			int num_post_samples,
			const data_size_t* cluster_ids_data_pred,
			bool use_saved_data) const;

		/*!
		* \brief Predict ("estimate") training data random effects
		* \param cov_pars_pred Covariance parameters of components
		* \param y_obs Response variable for observed data
		* \param[out] out_predict Predicted training data random effects and variances if calc_var
		* \param fixed_effects Fixed effects component of location parameter for observed data (only used for non-Gaussian data)
		* \param calc_var If true, variances are also calculated
		*/
		void PredictTrainingDataRandomEffects(const double* cov_pars_pred,
			const double* y_obs,
			double* out_predict,
			const double* fixed_effects,
			bool calc_var);

		/*!
		* \brief Replace the data on which predictions are conditioned without changing any parameter: the covariance parameters,
		*		the linear regression coefficients, and the auxiliary parameters keep their current values. The random effects are
		*		set up for the new data as by the constructor (e.g., the neighbors of a Vecchia approximation and the inducing points
		*		are determined anew), and the settings of the optimizer and of the predictions are applied again. All data is replaced,
		*		i.e., previous observations that should still be conditioned on have to be given again
		* \param num_data Number of data points
		* \param cluster_ids_data IDs / labels indicating independent realizations of random effects / Gaussian processes (same values = same process realization)
		* \param re_group_data Labels of group levels for the grouped random effects in column-major format (i.e. first the levels for the first effect, then for the second, etc.). Every group label needs to end with the null character '\0'
		* \param re_group_rand_coef_data Covariate data for grouped random coefficients
		* \param gp_coords_data Coordinates (features) for Gaussian process
		* \param gp_rand_coef_data Covariate data for Gaussian process random coefficients
		* \param weights Sample weights (nullptr if and only if the model has no weights)
		* \param num_additional_likelihood_data Number of columns of 'additional_likelihood_data' (0 = none), the same as for the constructor
		* \param additional_likelihood_data Additional likelihood data (column-major, num_data x num_additional_likelihood_data)
		* \param y_data Response variable data
		* \param covariate_data Covariate data of the linear predictor (column-major, nullptr if and only if the model has no linear predictor)
		* \param fixed_effects Offset of length num_data times the number of fixed effects sets (can be nullptr). It is required if the
		*		parameters have been estimated with an offset, except in the GPBoost algorithm, where the fixed effects of the tree ensemble
		*		are given when predicting
		*/
		void SetConditioningData(data_size_t num_data,
			const data_size_t* cluster_ids_data,
			const char* re_group_data,
			const double* re_group_rand_coef_data,
			const double* gp_coords_data,
			const double* gp_rand_coef_data,
			const double* weights,
			int num_additional_likelihood_data,
			const double* additional_likelihood_data,
			const double* y_data,
			const double* covariate_data,
			const double* fixed_effects);

		/*!
		* \brief Fatal error if the data has been replaced with 'SetConditioningData()' since the parameters have been estimated
		*		or since the model has become part of a GPBoost model: the training and the evaluation of a GPBoost model require the
		*		training data
		*/
		void CheckConditioningDataHasNotBeenSet() const;

		/*!
		* \brief Mark the data as replaced with 'SetConditioningData()' (used when a model saved after such a replacement is loaded)
		*/
		void SetConditioningDataHasBeenSet();

		int GetNumIt() const;

		/*!
		* \brief Convergence status of the last parameter estimation
		* \return 0 = converged, 1 = the maximal number of iterations has been reached, 2 = no convergence since
		*		the line search of an lbfgs optimizer has not been successful and it could not be verified that
		*		nothing more can be gained (i.e., restarts have either not been done or they still improved the
		*		objective function when the last one was done)
		*/
		int GetConvergenceStatus() const;

		int GetNumSetsFixedEffects() const;

		/*! \brief Number of sets of random effects / GPs (1 unless several location parameter blocks have random effects) */
		int GetNumSetsRE();

		int GetNumData() const;

		/*!
		* \brief Calculate the leaf values when performing a Newton update step after the tree structure has been found in tree-boosting
		*    Note: only used in GPBoost for tree-boosting (this is called from regression_objective). It is assumed that 'CalcGetYAux' has been called before.
		* \param data_leaf_index Leaf index for every data point (array of size num_data)
		* \param num_leaves Number of leaves
		* \param[out] leaf_values Leaf values when performing a Newton update step (array of size num_leaves)
		*/
		void NewtonUpdateLeafValues(const int* data_leaf_index,
			const int num_leaves,
			double* leaf_values) const;

		/*!
		* \brief If cov_pars_ is is not defined, define them as init_cov_pars_ or if init_cov_pars_ is not given, find "reasonable" default values for the intial values of the covariance parameters
		* \param y_data Response variable data used for finding intial values if cov_pars_ is not defined
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset)
		* \param covariate_data Covariate data (column-major), used by 'InitFromHomoscedasticModel()' if given
		* \param num_covariates Number of covariates
		*/
		void InitializeCovParsIfNotDefined(const double* y_data,
			const double* fixed_effects,
			const double* covariate_data = nullptr,
			int num_covariates = 0);

		/*!
		* \brief Initial covariance parameters for likelihood = 'gaussian_heteroscedastic_fixed_and_random' from a homoscedastic
		*		Gaussian process model with the same Gaussian process: the GP of the mean gets its parameters, the GP of the
		*		log-error variance its ranges and small marginal variances of 'INIT_VAR_LOG_ERROR_VAR_GP_' (with larger variances,
		*		the mode finding of the Laplace approximation can fail to converge at the initial values on large data sets). The
		*		estimates of this model are also kept for
		*		'InitCoefFromHomoscedasticModel()'. Otherwise, the default initial values explain all variation by the error
		*		variance, and the optimization can end at a local optimum at which the GP of the log-error variance explains
		*		part of the variation of the mean
		* \param y_data Response variable data. If nullptr (GPBoost algorithm), the response variable that has been set
		*		before is used, and the homoscedastic model has an intercept if there are no covariates
		* \param covariate_data Covariate data (column-major), can be nullptr
		* \param num_covariates Number of covariates
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset), can be nullptr
		* \return True if cov_pars_ has been set, false if this is not applicable (see 'HomoscedasticModelCanInitCovPars()')
		*/
		bool InitCovParsFromHomoscedasticModel(const double* y_data,
			const double* covariate_data,
			int num_covariates,
			const double* fixed_effects);

		/*!
		* \brief True if 'InitCovParsFromHomoscedasticModel()' is applicable: likelihood = 'gaussian_heteroscedastic_fixed_and_random',
		*		the arguments of the Gaussian process have been kept, and no weight is zero (a Gaussian likelihood requires positive weights)
		*/
		bool HomoscedasticModelCanInitCovPars() const;

		/*!
		* \brief Initial linear regression coefficients for likelihood = 'gaussian_heteroscedastic_fixed_and_random' from the
		*		homoscedastic model of 'InitCovParsFromHomoscedasticModel()': its coefficients for the mean and the logarithm
		*		of its error variance for the intercept of the log-error variance. This error variance is at least
		*		'MIN_SHARE_INIT_ERROR_VAR_' times the total variance of the homoscedastic model: if it is almost zero, the
		*		homoscedastic model interpolates the data, the residuals carry no information on the log-error variance, and
		*		the Laplace approximation is badly conditioned
		* \param covariate_data Covariate data (column-major)
		* \param num_covariates Number of covariates
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset), can be nullptr
		* \return True if coef_ has been set, false if this is not possible (e.g., no intercept or no such model with these covariates)
		*/
		bool InitCoefFromHomoscedasticModel(const double* covariate_data,
			int num_covariates,
			const double* fixed_effects);

		/*!
		* \brief Return true if aux_pars have been set or estimated
		*/
		bool AuxParsHaveBeenSetOrEstimated() const;

		/*!
		* \brief Return number of additional likelihood parameters (aux_pars_)
		*/
		int NumAuxPars() const;

		bool CanCalculateStandardErrorsAuxPars() const;

		/*!
		* \brief Get additional likelihood parameters (e.g., shape parameter for a gamma likelihood, on original scale)
		*		 Note: You should pre-allocate memory for aux_pars. Its length equals the number of auxiliary parameters (NumAuxPars()) or twice this if calc_std_dev = true
		* \param[out] aux_pars Additional likelihood parameters (aux_pars_). This vector needs to be pre-allocated
		* \param[out] name Name of the parameters (separated by "_SEP_" if there are multiple parameters)
		* \param calc_std_dev If true, standard deviations are also exported
		*/
		void GetAuxPars(double* aux_pars,
			string_t& name,
			bool calc_std_dev);

		/*!
		* \brief Set aux_pars_
		* \param aux_pars New values for aux_pars_
		*/
		void SetAuxPars(const double* aux_pars);

		/*!
		* \brief Initialize linear regression coefficients and auxiliary likelihood parameters from an iid model
		*/
		template <typename T_mat, typename T_chol>
		void InitCoefAuxParsFromIidModel(REModelTemplate<T_mat, T_chol>* re_model,
			const double* y_data,
			const double* covariate_data,
			int num_covariates,
			const double* fixed_effects);

		/*!
		* \brief Get initial values for additional likelihood parameters (e.g., shape parameter for a gamma likelihood)
		* \param[out] aux_pars Initial additional likelihood parameters stored in init_aux_pars_
		*/
		void GetInitAuxPars(double* aux_pars) const;

		/*!
		* \brief Set the additional likelihood parameters
		* \param aux_pars Additional likelihood parameters on the original scale (in contrast to 'SetAuxPars')
		*/
		void SetAuxParsOriginalScale(const double* aux_pars);

		/*!
		* \brief Restore the auxiliary parameters that were current before they were changed by a likelihood evaluation with
		*		given auxiliary parameters, see 'EvalNegLogLikelihood()'. This is done at the beginning of an estimation, so that it
		*		starts from the same values as without the evaluation: the given initial values, the estimates of a previous
		*		estimation, or the defaults (which are then still replaced by initial values found from the data)
		*/
		void RestoreAuxParsBeforeEvaluation();

		/*! \brief Current auxiliary parameters on the scale of 'SetAuxPars()' */
		const double* GetAuxParsInternalScale();

		/*!
		* \brief Current covariance parameters followed by the auxiliary parameters, both on their internal scales, so that
		*		they can be restored later with 'SetCovAuxPars()' (empty if the covariance parameters have not been initialized)
		*/
		std::vector<double> GetCovAuxPars();

		/*!
		* \brief Set the covariance and the auxiliary parameters to values obtained from 'GetCovAuxPars()'. The covariance
		*		matrix is factorized anew for the next prediction
		* \param pars Covariance parameters followed by the auxiliary parameters (nothing is done if this is empty)
		*/
		void SetCovAuxPars(const std::vector<double>& pars);

		/*!
		* \brief True if the factorization (or the mode) and the response variable of the model are those that 'CalcGradient()'
		*		calculated in the GPBoost algorithm for the current parameters, i.e., if they have not been changed since then (e.g.,
		*		by a prediction, a likelihood evaluation, or new parameters)
		*/
		bool BoostingStateIsCurrent() const;

		/*!
		* \brief Calculate test negative log-likelihood using adaptive GH quadrature
		* \param y_test Test response variable
		* \param pred_mean Predictive means of the location parameter blocks (num_data x number of sets of fixed effects, column-major)
		* \param pred_var Predictive variances of the location parameter blocks (num_data x number of sets of fixed effects, column-major)
		* \param num_data Number of data points
		*/
		double TestNegLogLikelihoodAdaptiveGHQuadrature(const label_t* y_test,
			const double* pred_mean,
			const double* pred_var,
			const data_size_t num_data);

	private:

		/*!
		* \brief Back-transform covariance parameters to the original scale. A parameter whose value on the transformed scale is the
		*		transformation of its initial value given by the user (e.g., a parameter that is not estimated) is set to this given
		*		value since the back-transformation can differ from it in the last digit (e.g., a fixed smoothness nu = 0.5 of the
		*		'space_time_gneiting' covariance function would be 0.49999999999999994)
		* \param cov_pars_trans Covariance parameters on the transformed scale
		* \param[out] cov_pars_orig Covariance parameters on the original scale
		*/
		void TransformBackCovParsKeepGiven(const vec_t& cov_pars_trans,
			vec_t& cov_pars_orig) const;

		/*!
		* \brief Number of threads for the operations of this model: the number that has been specified for this model,
		*		and otherwise the one of the tree-boosting in which it is used, see 'SetNumThreadsBoosting()'
		* \return Number of threads, or a non-positive number for the default number of threads
		*/
		int NumParallelThreadsOfOperations() const {
			if (num_parallel_threads_ > 0) {
				return num_parallel_threads_;
			}
			return num_threads_boosting_;
		}

		/*!
		* \brief Replace 're_model' by a model with the same arguments of the constructor and other data, see 'SetConditioningData()'
		*/
		template <typename T_mat, typename T_chol>
		void ReplaceDataREModelTemplate(std::unique_ptr<REModelTemplate<T_mat, T_chol>>& re_model,
			data_size_t num_data,
			const data_size_t* cluster_ids_data,
			const char* re_group_data,
			const double* re_group_rand_coef_data,
			const double* gp_coords_data,
			const double* gp_rand_coef_data,
			const double* weights,
			const double* additional_likelihood_data,
			const double* y_data,
			const double* covariate_data,
			const double* fixed_effects);

		/*! \brief Fatal error if the data has been replaced with 'SetConditioningData()' since the parameters have been estimated */
		void CheckStandardErrorsCanBeCalculated() const;

		/*! \brief Copy of a string argument that can be nullptr */
		struct NullableString {
			bool is_null = true;
			string_t value;
			void Set(const char* str) {
				is_null = str == nullptr;
				value = is_null ? "" : str;
			}
			const char* Get() const {
				return is_null ? nullptr : value.c_str();
			}
		};

		/*! \brief Arguments of the constructor that do not depend on the data (except those that are kept in other members), used by 'SetConditioningData()' */
		struct ConstructorArgs {
			data_size_t num_re_group = 0;
			std::vector<data_size_t> ind_effect_group_rand_coef;
			data_size_t num_re_group_rand_coef = 0;
			std::vector<int> drop_intercept_group_rand_effect;
			data_size_t num_gp = 0;
			int dim_gp_coords = 0;
			data_size_t num_gp_rand_coef = 0;
			NullableString cov_fct;
			double cov_fct_shape = 0.;
			int cov_fct_order = 1;
			NullableString gp_approx;
			double cov_fct_taper_range = 1.;
			double cov_fct_taper_shape = 1.;
			int num_neighbors = -1;
			NullableString vecchia_ordering;
			int num_ind_points = -1;
			double cover_tree_radius = 1.;
			NullableString ind_points_selection;
			NullableString matrix_inversion_method;
		};
		ConstructorArgs constructor_args_;

		/*!
		* \brief Arguments of 'SetOptimConfig()' that are passed to 'REModelTemplate::SetOptimConfig()': for every argument, the value of the
		*		last call in which it has been given. They are applied to the model for new data in 'SetConditioningData()'
		*/
		struct OptimConfigArgs {
			double lr = -999.;
			double acc_rate_cov = -999.;
			int max_iter = -999;
			double delta_rel_conv = -999.;
			bool use_nesterov_acc = false;
			int nesterov_schedule_version = -999;
			NullableString optimizer;
			int momentum_offset = -999;
			NullableString convergence_criterion;
			double lr_coef = -999.;
			double acc_rate_coef = -999.;
			NullableString optimizer_coef;
			int cg_max_num_it = -999;
			int cg_max_num_it_tridiag = -999;
			double cg_delta_conv = -999.;
			int num_rand_vec_trace = -999;
			bool reuse_rand_vec_trace = false;
			NullableString cg_preconditioner_type;
			int seed_rand_vec_trace = 0;
			int piv_chol_rank = -999;
			bool estimate_aux_pars = false;
			int m_lbfgs = -999;
			double delta_conv_mode_finding = -999.;
			int max_num_restarts_lbfgs = -999;
			bool cold_restart_lbfgs = false;
			NullableString cg_convergence_criterion;
			double cg_rel_tol = -999.;
			double cg_abs_tol = -999.;
			NullableString cg_multi_rhs_convergence;
			bool reset_modes_line_search_lbfgs = false;
		};
		OptimConfigArgs optim_config_args_;
		bool optim_config_has_been_set_ = false;

		/*!
		* \brief Settings for predictions of all calls of 'SetPredictionData()' (for every argument, the value of the last call in which
		*		it has been given). They are applied to the model for new data in 'SetConditioningData()'
		*/
		struct PredictionSettingsArgs {
			NullableString vecchia_pred_type;
			int num_neighbors_pred = -1;
			double cg_delta_conv_pred = -1.;
			int nsim_var_pred = -1;
			int rank_pred_approx_matrix_lanczos = -1;
			NullableString cg_convergence_criterion_pred;
			double cg_rel_tol_pred = -1.;
			double cg_abs_tol_pred = -1.;
		};
		PredictionSettingsArgs prediction_settings_args_;
		bool prediction_settings_have_been_set_ = false;

		/*! \brief True if the data has been replaced with 'SetConditioningData()', see 'CheckConditioningDataHasNotBeenSet()' */
		bool conditioning_data_has_been_set_ = false;

		string_t matrix_format_ = "den_mat_t";//den_mat_t, sp_mat_t, sp_mat_rm_t
		std::unique_ptr<REModelTemplate<sp_mat_t, chol_cholmod_sp_mat_t>> re_model_sp_;
		std::unique_ptr<REModelTemplate<sp_mat_rm_t, chol_cholmod_sp_mat_rm_t>> re_model_sp_rm_;
		std::unique_ptr<REModelTemplate<den_mat_t, chol_den_mat_t>> re_model_den_;
		/*! \brief List of covariance functions wtih compact support */
		const std::set<string_t> COMPACT_SUPPORT_COVS_{ "wendland", "exponential_tapered" };
		data_size_t num_data_ = 0;
		string_t likelihood_ = "gaussian";
		double likelihood_additional_param_ = -1.;
		int seed_ = 0;
		int num_parallel_threads_ = -1;
		/*! \brief Parameter 'num_threads' of the tree-boosting in which this model is used, see 'SetNumThreadsBoosting()' */
		int num_threads_boosting_ = -1;
		bool GPU_use_ = false;
		bool has_weights_ = false;
		std::vector<double> weights_;
		/*! \brief Number of columns of 'additional_likelihood_data_' */
		int num_additional_likelihood_data_ = 0;
		/*! \brief Additional likelihood data (column-major, original ordering), kept for the auxiliary iid model */
		std::vector<double> additional_likelihood_data_;
		double likelihood_learning_rate_ = 1.;
		bool trace_ = false;
		int num_it_ = 0; //Number of iterations done for covariance and linear regression parameter estimation
		// Covariance parameters related variables
		vec_t cov_pars_; //Covariance parameters on the transformed scale (except not log-transformed)
		vec_t init_cov_pars_; //Initial values for covariance parameters on the transformed scale (except not log-transformed)
		bool cov_pars_initialized_ = false; //This is true if InitializeCovParsIfNotDefined() has been called
		bool covariance_matrix_has_been_factorized_ = false; //If true, the covariance matrix Psi has been factorized for the cov_pars_ (either through OptimCovPar/OptimLinRegrCoefCovPar or EvalNegLogLikelihood) and will not be factorized anew when making predictions in Predict
		bool init_cov_pars_provided_ = false;
		vec_t init_cov_pars_given_orig_; //Initial values for covariance parameters on the original scale as given by the user (see 'TransformBackCovParsKeepGiven()')
		bool boosting_state_is_current_ = false; //See 'BoostingStateIsCurrent()'
		bool cov_pars_have_been_provided_for_prediction_ = false; //This is true if Predict() has been called once with cov_pars_pred != nullptr (saved in order to determine whether covariance matrix needs to be factorized again or not)
		vec_t std_dev_cov_pars_;
		bool std_dev_cov_pars_calculated_ = false;
		int num_cov_pars_;
		/*! \brief Number of fixed effects sets (>1 e.g. for heteroscedastic models) */
		int num_sets_fixed_effects_ = 1;
		// Linear regression coefficients related variables
		vec_t coef_;//linear regression coefficients for fixed effects (in case there are any)
		bool has_covariates_ = false;
		bool coef_estimated_ = false;
		vec_t std_dev_coef_;
		bool std_dev_coef_calculated_ = false;
		int num_covariates_;
		int num_coef_;
		bool init_coef_given_ = false;
		// Variables for additional parameters for non-Gaussian likelihoods
		vec_t init_aux_pars_; // Additional parameters for non-Gaussian likelihoods
		bool init_aux_pars_given_ = false;
		/*! \brief True if the auxiliary parameters have been changed by a likelihood evaluation, see 'RestoreAuxParsBeforeEvaluation()' */
		bool aux_pars_changed_by_evaluation_ = false;
		/*! \brief Auxiliary parameters (on the scale of 'SetAuxPars()') before they were changed by a likelihood evaluation */
		vec_t aux_pars_before_evaluation_;
		/*! \brief Whether the auxiliary parameters counted as set before they were changed by a likelihood evaluation */
		bool aux_pars_have_been_set_before_evaluation_ = false;
		vec_t std_dev_aux_pars_;
		bool std_dev_aux_pars_calculated_ = false;
		bool init_coef_aux_pars_from_iid_model_ = false;
		bool model_has_been_estimated_ = false;
		std::vector<double> init_score_boosting_;
		/*! \brief Arguments of the Gaussian process, kept for the auxiliary homoscedastic model of 'InitCovParsFromHomoscedasticModel()' */
		struct GPArgsAuxModel {
			std::vector<data_size_t> cluster_ids;
			std::vector<double> gp_coords;
			int dim_gp_coords = 0;
			string_t cov_fct;
			double cov_fct_shape = 0.;
			int cov_fct_order = 1;
			string_t gp_approx;
			double cov_fct_taper_range = 1.;
			double cov_fct_taper_shape = 1.;
			int num_neighbors = -1;
			string_t vecchia_ordering;
			int num_ind_points = -1;
			double cover_tree_radius = 1.;
			string_t ind_points_selection;
		};
		/*! \brief Only set for likelihood = 'gaussian_heteroscedastic_fixed_and_random' */
		std::unique_ptr<GPArgsAuxModel> gp_args_aux_model_;
		/*! \brief Linear regression coefficients of the homoscedastic model of 'InitCovParsFromHomoscedasticModel()' (empty if it has no
		*		covariates). This and the following two members are only set within the call of 'OptimLinRegrCoefCovPar()' that has estimated this model */
		vec_t coef_homoscedastic_model_;
		/*! \brief Intercept column of the covariates of the homoscedastic model (-1 if there is none) */
		int intercept_col_homoscedastic_model_ = -1;
		/*! \brief Error variance of the homoscedastic model (<= 0 if it has not been fitted) */
		double error_var_homoscedastic_model_ = -1.;
		/*! \brief Error variance plus the marginal variances of the homoscedastic model (<= 0 if it has not been fitted) */
		double total_var_homoscedastic_model_ = -1.;
		/*! \brief True if the initial covariance parameters of the GPBoost algorithm are obtained from the homoscedastic model in
		*		'FindInitialValueBoosting()', where the offset (initial score) is known, and not in 'InitializeCovParsIfNotDefined()' */
		bool homoscedastic_model_deferred_to_boosting_ = false;
		/*! \brief Initial variance of the GP of the log-error variance when the initial values are obtained from the homoscedastic model */
		const double INIT_VAR_LOG_ERROR_VAR_GP_ = 0.01;
		/*! \brief Lower bound for the initial error variance from the homoscedastic model, relative to its total variance */
		const double MIN_SHARE_INIT_ERROR_VAR_ = 0.01;
	};

}  // namespace GPBoost

#endif   // GPB_RE_MODEL_H_
