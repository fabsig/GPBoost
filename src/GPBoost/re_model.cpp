/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#include <GPBoost/re_model.h>
#include <GPBoost/phase_timer.h>
#include <LightGBM/utils/log.h>
#include <algorithm>
using LightGBM::Log;
using LightGBM::LogLevelRE;
#include <LightGBM/meta.h>
using LightGBM::label_t;

namespace GPBoost {

	namespace {
		/*! \brief Suppresses the trace of an auxiliary model that provides initial values, if the trace of the model is active */
		struct LogLevelREGuard {
			explicit LogLevelREGuard(bool active) : active_(active) {
				if (active_) {
					Log::ResetLogLevelRE(LogLevelRE::Info);
				}
			}
			~LogLevelREGuard() {
				if (active_) {
					Log::ResetLogLevelRE(LogLevelRE::Debug);
				}
			}
			bool active_;
		};
	}

	REModel::REModel() {
	}

	REModel::REModel(data_size_t num_data,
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
		int num_additional_likelihood_data,
		const double* additional_likelihood_data) {
		num_data_ = num_data;
		likelihood_ = likelihood == nullptr ? "gaussian" : std::string(likelihood);
		likelihood_additional_param_ = likelihood_additional_param;
		seed_ = seed;
		num_parallel_threads_ = num_parallel_threads;
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("create");
		GPU_use_ = GPU_use;
		has_weights_ = has_weights;
		if (has_weights_ && weights != nullptr) {
			weights_ = std::vector<double>(weights, weights + num_data);
		}
		likelihood_learning_rate_ = likelihood_learning_rate;
		if (num_additional_likelihood_data > 0 && additional_likelihood_data != nullptr) {
			num_additional_likelihood_data_ = num_additional_likelihood_data;
			additional_likelihood_data_ = std::vector<double>(additional_likelihood_data,
				additional_likelihood_data + (size_t)num_data * (size_t)num_additional_likelihood_data);
		}
		constructor_args_.num_re_group = num_re_group;
		if (num_re_group_rand_coef > 0) {
			constructor_args_.ind_effect_group_rand_coef.assign(ind_effect_group_rand_coef, ind_effect_group_rand_coef + num_re_group_rand_coef);
		}
		constructor_args_.num_re_group_rand_coef = num_re_group_rand_coef;
		if (drop_intercept_group_rand_effect != nullptr) {
			constructor_args_.drop_intercept_group_rand_effect.assign(drop_intercept_group_rand_effect, drop_intercept_group_rand_effect + num_re_group);
		}
		constructor_args_.num_gp = num_gp;
		constructor_args_.dim_gp_coords = dim_gp_coords;
		constructor_args_.num_gp_rand_coef = num_gp_rand_coef;
		constructor_args_.cov_fct.Set(cov_fct);
		constructor_args_.cov_fct_shape = cov_fct_shape;
		constructor_args_.cov_fct_order = cov_fct_order;
		constructor_args_.gp_approx.Set(gp_approx);
		constructor_args_.cov_fct_taper_range = cov_fct_taper_range;
		constructor_args_.cov_fct_taper_shape = cov_fct_taper_shape;
		constructor_args_.num_neighbors = num_neighbors;
		constructor_args_.vecchia_ordering.Set(vecchia_ordering);
		constructor_args_.num_ind_points = num_ind_points;
		constructor_args_.cover_tree_radius = cover_tree_radius;
		constructor_args_.ind_points_selection.Set(ind_points_selection);
		constructor_args_.matrix_inversion_method.Set(matrix_inversion_method);
		string_t cov_fct_str = "none";
		if (cov_fct != nullptr) {
			cov_fct_str = std::string(cov_fct);
		}
		string_t gp_approx_str = "none";
		if (gp_approx != nullptr) {
			gp_approx_str = std::string(gp_approx);
		}
		string_t matrix_inversion_method_str = "cholesky";
		if (matrix_inversion_method != nullptr) {
			matrix_inversion_method_str = std::string(matrix_inversion_method);
		}
		bool use_sparse_matrices = (num_gp + num_gp_rand_coef) == 0 || (COMPACT_SUPPORT_COVS_.find(cov_fct_str) != COMPACT_SUPPORT_COVS_.end()) || 
			gp_approx_str == "tapering" || gp_approx_str == "fitc" || 
			gp_approx_str == "full_scale_tapering" || gp_approx_str == "full_scale_tapering_pred_var_stochastic_stable" || gp_approx_str == "full_scale_tapering_pred_var_exact_stable" || gp_approx_str == "full_scale_tapering_pred_var_exact";
		if (use_sparse_matrices) {
			if (matrix_inversion_method_str == "iterative") {
				matrix_format_ = "sp_mat_rm_t";
			}
			else {
				matrix_format_ = "sp_mat_t";
			}
		}
		else {
			matrix_format_ = "den_mat_t";
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_ = std::unique_ptr<REModelTemplate<sp_mat_t, chol_cholmod_sp_mat_t>>(new REModelTemplate<sp_mat_t, chol_cholmod_sp_mat_t>(
				num_data, cluster_ids_data, re_group_data, num_re_group, re_group_rand_coef_data, 
				ind_effect_group_rand_coef, num_re_group_rand_coef, drop_intercept_group_rand_effect,
				num_gp, gp_coords_data, dim_gp_coords, gp_rand_coef_data, num_gp_rand_coef, cov_fct, cov_fct_shape, cov_fct_order, gp_approx,
				cov_fct_taper_range, cov_fct_taper_shape, num_neighbors, vecchia_ordering, num_ind_points, cover_tree_radius, ind_points_selection,
				likelihood, likelihood_additional_param, matrix_inversion_method, seed, num_parallel_threads, GPU_use,
				has_weights, weights, likelihood_learning_rate, num_additional_likelihood_data_,
				additional_likelihood_data_.empty() ? nullptr : additional_likelihood_data_.data()));
			num_cov_pars_ = re_model_sp_->num_cov_par_;
			num_sets_fixed_effects_ = re_model_sp_->num_sets_fixed_effects_;
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_ = std::unique_ptr<REModelTemplate<sp_mat_rm_t, chol_cholmod_sp_mat_rm_t>>(new REModelTemplate<sp_mat_rm_t, chol_cholmod_sp_mat_rm_t>(
				num_data, cluster_ids_data, re_group_data, num_re_group, re_group_rand_coef_data,
				ind_effect_group_rand_coef, num_re_group_rand_coef, drop_intercept_group_rand_effect,
				num_gp, gp_coords_data, dim_gp_coords, gp_rand_coef_data, num_gp_rand_coef, cov_fct, cov_fct_shape, cov_fct_order, gp_approx,
				cov_fct_taper_range, cov_fct_taper_shape, num_neighbors, vecchia_ordering, num_ind_points, cover_tree_radius, ind_points_selection,
				likelihood, likelihood_additional_param, matrix_inversion_method, seed, num_parallel_threads, GPU_use,
				has_weights, weights, likelihood_learning_rate, num_additional_likelihood_data_,
				additional_likelihood_data_.empty() ? nullptr : additional_likelihood_data_.data()));
			num_cov_pars_ = re_model_sp_rm_->num_cov_par_;
			num_sets_fixed_effects_ = re_model_sp_rm_->num_sets_fixed_effects_;
		}
		else {
			re_model_den_ = std::unique_ptr <REModelTemplate< den_mat_t, chol_den_mat_t>>(new REModelTemplate<den_mat_t, chol_den_mat_t>(
				num_data, cluster_ids_data, re_group_data, num_re_group, re_group_rand_coef_data,
				ind_effect_group_rand_coef, num_re_group_rand_coef, drop_intercept_group_rand_effect,
				num_gp, gp_coords_data, dim_gp_coords, gp_rand_coef_data, num_gp_rand_coef, cov_fct, cov_fct_shape, cov_fct_order, gp_approx,
				cov_fct_taper_range, cov_fct_taper_shape, num_neighbors, vecchia_ordering, num_ind_points, cover_tree_radius, ind_points_selection,
				likelihood, likelihood_additional_param, matrix_inversion_method, seed, num_parallel_threads, GPU_use,
				has_weights, weights, likelihood_learning_rate, num_additional_likelihood_data_,
				additional_likelihood_data_.empty() ? nullptr : additional_likelihood_data_.data()));
			num_cov_pars_ = re_model_den_->num_cov_par_;
			num_sets_fixed_effects_ = re_model_den_->num_sets_fixed_effects_;
		}
		if (GetLikelihood() == "gaussian_heteroscedastic_fixed_and_random" && gp_coords_data != nullptr) {
			gp_args_aux_model_ = std::unique_ptr<GPArgsAuxModel>(new GPArgsAuxModel());
			if (cluster_ids_data != nullptr) {
				gp_args_aux_model_->cluster_ids = std::vector<data_size_t>(cluster_ids_data, cluster_ids_data + num_data);
			}
			gp_args_aux_model_->gp_coords = std::vector<double>(gp_coords_data, gp_coords_data + (size_t)num_data * (size_t)dim_gp_coords);
			gp_args_aux_model_->dim_gp_coords = dim_gp_coords;
			gp_args_aux_model_->cov_fct = cov_fct_str;
			gp_args_aux_model_->cov_fct_shape = cov_fct_shape;
			gp_args_aux_model_->cov_fct_order = cov_fct_order;
			// With 'vecchia_latent', the error variance of the Gaussian model would be an auxiliary parameter and not a covariance parameter
			gp_args_aux_model_->gp_approx = gp_approx_str == "vecchia_latent" ? "vecchia" : gp_approx_str;
			gp_args_aux_model_->cov_fct_taper_range = cov_fct_taper_range;
			gp_args_aux_model_->cov_fct_taper_shape = cov_fct_taper_shape;
			gp_args_aux_model_->num_neighbors = num_neighbors;
			gp_args_aux_model_->vecchia_ordering = vecchia_ordering == nullptr ? "" : std::string(vecchia_ordering);
			gp_args_aux_model_->num_ind_points = num_ind_points;
			gp_args_aux_model_->cover_tree_radius = cover_tree_radius;
			gp_args_aux_model_->ind_points_selection = ind_points_selection == nullptr ? "" : std::string(ind_points_selection);
		}
	}

	/*! \brief Destructor */
	REModel::~REModel() {
		if (GPU_use_) {
			// the model frees its GPU memory first, so that the memory pool of GPBoost can return it to the driver
			re_model_sp_.reset();
			re_model_sp_rm_.reset();
			re_model_den_.reset();
			ReleaseUnusedGPUMemory();
		}
	}

	bool REModel::GaussLikelihood() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->gauss_likelihood_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->gauss_likelihood_);
		}
		else {
			return(re_model_den_->gauss_likelihood_);
		}
	}

	string_t REModel::GetLikelihood() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetLikelihood());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetLikelihood());
		}
		else {
			return(re_model_den_->GetLikelihood());
		}
	}

	void REModel::SetLikelihood(const string_t& likelihood) {
		if (model_has_been_estimated_) {
			if (GetLikelihood() != likelihood) {
				Log::REFatal("Cannot change likelihood after a model has been estimated ");
			}
		}
		const string_t likelihood_before = GetLikelihood();
		likelihood_ = likelihood;
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetLikelihood(likelihood);
			num_cov_pars_ = re_model_sp_->num_cov_par_;
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetLikelihood(likelihood);
			num_cov_pars_ = re_model_sp_rm_->num_cov_par_;
		}
		else {
			re_model_den_->SetLikelihood(likelihood);
			num_cov_pars_ = re_model_den_->num_cov_par_;
		}
		// The likelihood has been initialized anew with its default auxiliary parameters. Initial values given
		//	for them only apply to the same likelihood
		aux_pars_changed_by_evaluation_ = false;
		if (init_aux_pars_given_) {
			if (GetLikelihood() == likelihood_before && (int)init_aux_pars_.size() == NumAuxPars()) {
				SetAuxParsOriginalScale(init_aux_pars_.data());
			}
			else {
				init_aux_pars_given_ = false;
			}
		}
	}

	bool REModel::LikelihoodSupported(const string_t& likelihood) const {
		if (matrix_format_ == "sp_mat_t") {
			return re_model_sp_->LikelihoodSupported(likelihood);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return re_model_sp_rm_->LikelihoodSupported(likelihood);
		}
		else {
			return re_model_den_->LikelihoodSupported(likelihood);
		}
	}

	double REModel::TransformToResponseScale(const double value) const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->TransformToResponseScale(value));
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->TransformToResponseScale(value));
		}
		else {
			return(re_model_den_->TransformToResponseScale(value));
		}
	}

	string_t REModel::GetOptimizerCovPars() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->optimizer_cov_pars_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->optimizer_cov_pars_);
		}
		else {
			return(re_model_den_->optimizer_cov_pars_);
		}
	}

	string_t REModel::GetOptimizerCoef() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->optimizer_coef_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->optimizer_coef_);
		}
		else {
			return(re_model_den_->optimizer_coef_);
		}
	}

	string_t REModel::GetCGPreconditionerType() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->cg_preconditioner_type_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->cg_preconditioner_type_);
		}
		else {
			return(re_model_den_->cg_preconditioner_type_);
		}
	}

	int REModel::GetNumCGSteps() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetNumCGSteps());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetNumCGSteps());
		}
		else {
			return(re_model_den_->GetNumCGSteps());
		}
	}

	int REModel::GetNumCGStepsTridiag() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetNumCGStepsTridiag());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetNumCGStepsTridiag());
		}
		else {
			return(re_model_den_->GetNumCGStepsTridiag());
		}
	}

	int REModel::GetNumModeFindingSteps() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetNumModeFindingSteps());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetNumModeFindingSteps());
		}
		else {
			return(re_model_den_->GetNumModeFindingSteps());
		}
	}

	void REModel::SetOptimConfig(double* init_cov_pars,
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
		bool reset_modes_line_search_lbfgs) {
		// Initial covariance parameters
		if (init_cov_pars != nullptr) {
			vec_t init_cov_pars_orig = Eigen::Map<const vec_t>(init_cov_pars, num_cov_pars_);
			init_cov_pars_ = vec_t(num_cov_pars_);
			if (matrix_format_ == "sp_mat_t") {
				re_model_sp_->TransformCovPars(init_cov_pars_orig, init_cov_pars_);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				re_model_sp_rm_->TransformCovPars(init_cov_pars_orig, init_cov_pars_);
			}
			else {
				re_model_den_->TransformCovPars(init_cov_pars_orig, init_cov_pars_);
			}
			cov_pars_ = init_cov_pars_;
			cov_pars_initialized_ = true;
			init_cov_pars_provided_ = true;
			covariance_matrix_has_been_factorized_ = false;
			boosting_state_is_current_ = false;
		}
		// Initial linear regression coefficients
		if (init_coef != nullptr) {
			coef_ = Eigen::Map<const vec_t>(init_coef, num_sets_fixed_effects_ * num_covariates);
			num_covariates_ = num_covariates;
			num_coef_ = num_covariates * num_sets_fixed_effects_;
			init_coef_given_ = true;
		}
		// Initial aux_pars. As for the covariance parameters, previously given initial values are kept if none are given
		if (init_aux_pars != nullptr) {
			init_aux_pars_ = Eigen::Map<const vec_t>(init_aux_pars, NumAuxPars());
			SetAuxParsOriginalScale(init_aux_pars_.data());
			init_aux_pars_given_ = true;
			aux_pars_changed_by_evaluation_ = false;
			boosting_state_is_current_ = false;
		}
		init_coef_aux_pars_from_iid_model_ = init_coef_aux_pars_from_iid_model;
		// Logging level
		trace_ = trace;
		if (trace) {
			Log::ResetLogLevelRE(LogLevelRE::Debug);
		}
		else {
			Log::ResetLogLevelRE(LogLevelRE::Info);
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetOptimConfig(lr, acc_rate_cov, max_iter, delta_rel_conv, use_nesterov_acc, nesterov_schedule_version,
				optimizer, momentum_offset, convergence_criterion, lr_coef, acc_rate_coef, optimizer_coef,
				cg_max_num_it, cg_max_num_it_tridiag, cg_delta_conv, num_rand_vec_trace, reuse_rand_vec_trace,
				cg_preconditioner_type, seed_rand_vec_trace, piv_chol_rank, estimate_aux_pars, estimate_cov_par_index, m_lbfgs, delta_conv_mode_finding, max_num_restarts_lbfgs, cold_restart_lbfgs, cg_convergence_criterion, cg_rel_tol, cg_abs_tol, cg_multi_rhs_convergence, reset_modes_line_search_lbfgs);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetOptimConfig(lr, acc_rate_cov, max_iter, delta_rel_conv, use_nesterov_acc, nesterov_schedule_version,
				optimizer, momentum_offset, convergence_criterion, lr_coef, acc_rate_coef, optimizer_coef,
				cg_max_num_it, cg_max_num_it_tridiag, cg_delta_conv, num_rand_vec_trace, reuse_rand_vec_trace,
				cg_preconditioner_type, seed_rand_vec_trace, piv_chol_rank, estimate_aux_pars, estimate_cov_par_index, m_lbfgs, delta_conv_mode_finding, max_num_restarts_lbfgs, cold_restart_lbfgs, cg_convergence_criterion, cg_rel_tol, cg_abs_tol, cg_multi_rhs_convergence, reset_modes_line_search_lbfgs);
		}
		else {
			re_model_den_->SetOptimConfig(lr, acc_rate_cov, max_iter, delta_rel_conv, use_nesterov_acc, nesterov_schedule_version,
				optimizer, momentum_offset, convergence_criterion, lr_coef, acc_rate_coef, optimizer_coef,
				cg_max_num_it, cg_max_num_it_tridiag, cg_delta_conv, num_rand_vec_trace, reuse_rand_vec_trace,
				cg_preconditioner_type, seed_rand_vec_trace, piv_chol_rank, estimate_aux_pars, estimate_cov_par_index, m_lbfgs, delta_conv_mode_finding, max_num_restarts_lbfgs, cold_restart_lbfgs, cg_convergence_criterion, cg_rel_tol, cg_abs_tol, cg_multi_rhs_convergence, reset_modes_line_search_lbfgs);
		}
		// Keep the settings for 'SetConditioningData()'. As in 'REModelTemplate::SetOptimConfig()', a numeric argument is
		//	not given if it equals -999 and a string if it is nullptr or empty (or "default" for the convergence criterion)
		auto keep_double = [](double& kept, double given) {
			if (given != -999.) {
				kept = given;
			}
		};
		auto keep_int = [](int& kept, int given) {
			if (given != -999) {
				kept = given;
			}
		};
		auto keep_string = [](NullableString& kept, const char* given) {
			if (given != nullptr && std::string(given) != "") {
				kept.Set(given);
			}
		};
		OptimConfigArgs& args = optim_config_args_;
		keep_double(args.lr, lr);
		keep_double(args.acc_rate_cov, acc_rate_cov);
		// for 'max_iter', -999 sets the default and is kept as well
		args.max_iter = max_iter;
		keep_double(args.delta_rel_conv, delta_rel_conv);
		args.use_nesterov_acc = use_nesterov_acc;
		keep_int(args.nesterov_schedule_version, nesterov_schedule_version);
		keep_string(args.optimizer, optimizer);
		keep_int(args.momentum_offset, momentum_offset);
		if (convergence_criterion == nullptr || std::string(convergence_criterion) != "default") {
			keep_string(args.convergence_criterion, convergence_criterion);
		}
		keep_double(args.lr_coef, lr_coef);
		keep_double(args.acc_rate_coef, acc_rate_coef);
		keep_string(args.optimizer_coef, optimizer_coef);
		keep_int(args.cg_max_num_it, cg_max_num_it);
		keep_int(args.cg_max_num_it_tridiag, cg_max_num_it_tridiag);
		keep_double(args.cg_delta_conv, cg_delta_conv);
		keep_int(args.num_rand_vec_trace, num_rand_vec_trace);
		args.reuse_rand_vec_trace = reuse_rand_vec_trace;
		keep_string(args.cg_preconditioner_type, cg_preconditioner_type);
		args.seed_rand_vec_trace = seed_rand_vec_trace;
		keep_int(args.piv_chol_rank, piv_chol_rank);
		args.estimate_aux_pars = estimate_aux_pars;
		keep_int(args.m_lbfgs, m_lbfgs);
		keep_double(args.delta_conv_mode_finding, delta_conv_mode_finding);
		keep_int(args.max_num_restarts_lbfgs, max_num_restarts_lbfgs);
		args.cold_restart_lbfgs = cold_restart_lbfgs;
		keep_string(args.cg_convergence_criterion, cg_convergence_criterion);
		keep_double(args.cg_rel_tol, cg_rel_tol);
		keep_double(args.cg_abs_tol, cg_abs_tol);
		keep_string(args.cg_multi_rhs_convergence, cg_multi_rhs_convergence);
		args.reset_modes_line_search_lbfgs = reset_modes_line_search_lbfgs;
		optim_config_has_been_set_ = true;
	}//end SetOptimConfig

	void REModel::ResetCovPars() {
		cov_pars_ = vec_t(num_cov_pars_);
		cov_pars_initialized_ = false;
	}

	template <typename T_mat, typename T_chol>
	void REModel::InitCoefAuxParsFromIidModel(REModelTemplate<T_mat, T_chol>* re_model,
		const double* y_data,
		const double* covariate_data,
		int num_covariates,
		const double* fixed_effects) {
		vec_t y_data_iid_vec;
		const double* y_data_iid = y_data;
		if (y_data == nullptr) {
			y_data_iid_vec = vec_t(num_data_);
			re_model->GetY(y_data_iid_vec.data());
			y_data_iid = y_data_iid_vec.data();
		}
		std::vector<char> re_group_data_iid;
		re_group_data_iid.reserve(5 * static_cast<size_t>(num_data_));
		for (data_size_t i = 0; i < num_data_; ++i) {
			re_group_data_iid.push_back('-');
			re_group_data_iid.push_back('9');
			re_group_data_iid.push_back('9');
			re_group_data_iid.push_back('9');
			re_group_data_iid.push_back('\0');
		}
		const double* weights_ptr = (has_weights_ && !weights_.empty()) ? weights_.data() : nullptr;
		// 'gaussian_heteroscedastic_fixed_and_random' is supported only for a Vecchia approximated GP and can thus not be used
		//	for the auxiliary model. The corresponding likelihood which relates the log-error variance to fixed effects only has
		//	the same two fixed effects predictors and gives initial values for both of them
		string_t likelihood_iid = likelihood_;
		const string_t likelihood_het_fixed_and_random = "gaussian_heteroscedastic_fixed_and_random";
		size_t pos_het = likelihood_iid.find(likelihood_het_fixed_and_random);
		if (pos_het != string_t::npos) {
			likelihood_iid.replace(pos_het, likelihood_het_fixed_and_random.size(), "gaussian_heteroscedastic");
		}
		std::unique_ptr<REModelTemplate<den_mat_t, chol_den_mat_t>> re_model_iid =
			std::unique_ptr<REModelTemplate<den_mat_t, chol_den_mat_t>>(new REModelTemplate<den_mat_t, chol_den_mat_t>(
				num_data_, nullptr, re_group_data_iid.data(), 1, nullptr,
				nullptr, 0, nullptr,
				0, nullptr, 0, nullptr, 0, nullptr, 1.5, 1, "none",
				1., 1., -1, "random", -1, 1., "kmeans++",
				likelihood_iid.c_str(), likelihood_additional_param_, "cholesky", seed_, num_parallel_threads_, GPU_use_,
				weights_ptr != nullptr, weights_ptr, likelihood_learning_rate_, num_additional_likelihood_data_,
				additional_likelihood_data_.empty() ? nullptr : additional_likelihood_data_.data()));
		const bool estimate_aux_pars_iid = !init_aux_pars_given_ && re_model->estimate_aux_pars_ && re_model_iid->NumAuxPars() > 0;
		const bool learn_cov_aux_pars_iid = estimate_aux_pars_iid;
		std::vector<int> estimate_cov_par_index_iid(re_model_iid->num_cov_par_, 0);
		string_t optimizer_cov_iid = (!re_model->gauss_likelihood_ || estimate_aux_pars_iid) ? "lbfgs" : "gradient_descent";
		string_t optimizer_coef_iid = re_model->gauss_likelihood_ ? "wls" : "lbfgs";
		const int max_iter_iid = std::max(re_model->max_iter_, 1000);
		LogLevelREGuard log_level_re_guard(trace_);
		re_model_iid->SetOptimConfig(re_model->lr_cov_init_,
			re_model->acc_rate_cov_,
			max_iter_iid,
			re_model->delta_rel_conv_init_,
			re_model->use_nesterov_acc_,
			re_model->nesterov_schedule_version_,
			optimizer_cov_iid.c_str(),
			re_model->momentum_offset_,
			re_model->convergence_criterion_.c_str(),
			re_model->lr_coef_init_,
			re_model->acc_rate_coef_,
			optimizer_coef_iid.c_str(),
			re_model->cg_max_num_it_,
			re_model->cg_max_num_it_tridiag_,
			re_model->cg_delta_conv_,
			re_model->num_rand_vec_trace_,
			re_model->reuse_rand_vec_trace_,
			re_model->cg_preconditioner_type_.c_str(),
			re_model->seed_rand_vec_trace_,
			re_model->fitc_piv_chol_preconditioner_rank_,
			estimate_aux_pars_iid,
			estimate_cov_par_index_iid.data(),
			re_model->m_lbfgs_,
			re_model->delta_conv_mode_finding_,
			re_model->max_num_restarts_lbfgs_,
			re_model->cold_restart_lbfgs_,
			re_model->cg_convergence_params_.criterion.c_str(),
			re_model->cg_convergence_params_.rel_tol,
			re_model->cg_convergence_params_.abs_tol,
			re_model->cg_convergence_params_.multi_rhs_convergence.c_str(),
			re_model->reset_modes_line_search_lbfgs_);
		if (init_aux_pars_given_ && NumAuxPars() > 0) {
			CHECK(re_model_iid->NumAuxPars() == NumAuxPars());
			re_model_iid->SetAuxPars(re_model->GetAuxPars());
		}
		// The convergence status of this auxiliary model says nothing about the model of the user, its
		//	non-convergence is thus not reported as a warning. The warnings on its data repeat those of the model of the user
		re_model_iid->SetReportWarnings(false);
		vec_t init_cov_pars_iid = vec_t::Ones(re_model_iid->num_cov_par_);
		vec_t cov_pars_iid(re_model_iid->num_cov_par_);
		vec_t coef_iid(num_sets_fixed_effects_ * num_covariates);
		int num_it_iid = 0;
		re_model_iid->OptimLinRegrCoefCovPar(y_data_iid,
			covariate_data,
			num_covariates,
			cov_pars_iid.data(),
			coef_iid.data(),
			num_it_iid,
			init_cov_pars_iid.data(),
			nullptr,
			fixed_effects,
			/*learn_covariance_parameters = */ learn_cov_aux_pars_iid,
			/*called_in_GPBoost_algorithm = */ false,
			/*reuse_learning_rates_from_previous_call = */ false,
			/*only_intercept_for_GPBoost_algo = */ false,
			/*find_learning_rate_for_GPBoost_algo = */ false);
		CHECK((int)coef_iid.size() == num_sets_fixed_effects_ * num_covariates);
		coef_ = coef_iid;
		if (!init_aux_pars_given_ && NumAuxPars() > 0 && re_model_iid->AuxParsHaveBeenSetOrEstimated()) {
			CHECK(re_model_iid->NumAuxPars() == NumAuxPars());
			std::vector<double> aux_pars_iid(re_model_iid->GetAuxPars(), re_model_iid->GetAuxPars() + NumAuxPars());
			re_model->LimitInitialAuxParsFromModelWithoutRandomEffects(aux_pars_iid.data());
			SetAuxPars(aux_pars_iid.data());
		}
	}

	void REModel::OptimCovPar(const double* y_data,
		const double* fixed_effects,
		bool called_in_GPBoost_algorithm,
		bool reuse_learning_rates_from_previous_call) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("fit");
		if (called_in_GPBoost_algorithm) {
			CheckConditioningDataHasNotBeenSet();
		}
		boosting_state_is_current_ = false;
		RestoreAuxParsBeforeEvaluation();
		if (y_data != nullptr) {
			InitializeCovParsIfNotDefined(y_data, fixed_effects);
			// Note: y_data can be null_ptr for non-Gaussian data. For non-Gaussian data, the function 'InitializeCovParsIfNotDefined' is called in 'SetY'
		}
		CHECK(cov_pars_initialized_);
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->OptimLinRegrCoefCovPar(y_data,
				nullptr,
				0,
				cov_pars_.data(),
				nullptr,
				num_it_,
				cov_pars_.data(),
				nullptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ called_in_GPBoost_algorithm,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->OptimLinRegrCoefCovPar(y_data,
				nullptr,
				0,
				cov_pars_.data(),
				nullptr,
				num_it_,
				cov_pars_.data(),
				nullptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ called_in_GPBoost_algorithm,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else {
			re_model_den_->OptimLinRegrCoefCovPar(y_data,
				nullptr,
				0,
				cov_pars_.data(),
				nullptr,
				num_it_,
				cov_pars_.data(),
				nullptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ called_in_GPBoost_algorithm,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		has_covariates_ = false;
		covariance_matrix_has_been_factorized_ = MaxIter() > 0;
		cov_pars_factorized_ = cov_pars_;
		model_has_been_estimated_ = true;
		conditioning_data_has_been_set_ = false;
		std_dev_cov_pars_calculated_ = false;
		std_dev_coef_calculated_ = false;
		std_dev_aux_pars_calculated_ = false;
		if (!called_in_GPBoost_algorithm) {
			if (matrix_format_ == "sp_mat_t") re_model_sp_->WarnIfTweediePowerAtBoundary();
			else if (matrix_format_ == "sp_mat_rm_t") re_model_sp_rm_->WarnIfTweediePowerAtBoundary();
			else re_model_den_->WarnIfTweediePowerAtBoundary();
		}
	}//end OptimCovPar

	void REModel::OptimLinRegrCoefCovPar(const double* y_data,
		const double* covariate_data,
		int num_covariates,
		const double* fixed_effects) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("fit");
		boosting_state_is_current_ = false;
		RestoreAuxParsBeforeEvaluation();
		InitializeCovParsIfNotDefined(y_data, fixed_effects, covariate_data, num_covariates);
		double* init_coef_ptr;
		num_covariates_ = num_covariates;
		num_coef_ = num_covariates * num_sets_fixed_effects_;
		if (init_coef_aux_pars_from_iid_model_ && !init_coef_given_ &&
			((matrix_format_ == "sp_mat_t" && !re_model_sp_->IsIidModel()) ||
			 (matrix_format_ == "sp_mat_rm_t" && !re_model_sp_rm_->IsIidModel()) ||
			 (matrix_format_ == "den_mat_t" && !re_model_den_->IsIidModel())) &&
			!InitCoefFromHomoscedasticModel(covariate_data, num_covariates, fixed_effects)) {
			if (matrix_format_ == "sp_mat_t") {
				InitCoefAuxParsFromIidModel(re_model_sp_.get(), y_data, covariate_data, num_covariates, fixed_effects);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				InitCoefAuxParsFromIidModel(re_model_sp_rm_.get(), y_data, covariate_data, num_covariates, fixed_effects);
			}
			else {
				InitCoefAuxParsFromIidModel(re_model_den_.get(), y_data, covariate_data, num_covariates, fixed_effects);
			}
		}
		// The estimates of the homoscedastic model belong to the covariates of this call
		coef_homoscedastic_model_.resize(0);
		intercept_col_homoscedastic_model_ = -1;
		error_var_homoscedastic_model_ = -1.;
		total_var_homoscedastic_model_ = -1.;
		if ((int)coef_.size() == num_coef_) {
			init_coef_ptr = coef_.data();
		}
		else {
			init_coef_ptr = nullptr;
			coef_ = vec_t(num_sets_fixed_effects_ * num_covariates);
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->OptimLinRegrCoefCovPar(y_data,
				covariate_data,
				num_covariates,
				cov_pars_.data(),
				coef_.data(),
				num_it_,
				cov_pars_.data(),
				init_coef_ptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ false,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->OptimLinRegrCoefCovPar(y_data,
				covariate_data,
				num_covariates,
				cov_pars_.data(),
				coef_.data(),
				num_it_,
				cov_pars_.data(),
				init_coef_ptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ false,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else {
			re_model_den_->OptimLinRegrCoefCovPar(y_data,
				covariate_data,
				num_covariates,
				cov_pars_.data(),
				coef_.data(),
				num_it_,
				cov_pars_.data(),
				init_coef_ptr,
				fixed_effects,
				/*learn_covariance_parameters = */ true,
				/*called_in_GPBoost_algorithm = */ false,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		has_covariates_ = true;
		coef_estimated_ = true;
		covariance_matrix_has_been_factorized_ = MaxIter() > 0;
		cov_pars_factorized_ = cov_pars_;
		model_has_been_estimated_ = true;
		conditioning_data_has_been_set_ = false;
		std_dev_cov_pars_calculated_ = false;
		std_dev_coef_calculated_ = false;
		std_dev_aux_pars_calculated_ = false;
		if (matrix_format_ == "sp_mat_t") re_model_sp_->WarnIfTweediePowerAtBoundary();
		else if (matrix_format_ == "sp_mat_rm_t") re_model_sp_rm_->WarnIfTweediePowerAtBoundary();
		else re_model_den_->WarnIfTweediePowerAtBoundary();
	}//end OptimLinRegrCoefCovPar

	void REModel::FindInitialValueBoosting(const double* fixed_effects) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		CheckConditioningDataHasNotBeenSet();
		RestoreAuxParsBeforeEvaluation();
		CHECK(cov_pars_initialized_);
		// The homoscedastic model for the initial covariance parameters is estimated here and not in 'InitializeCovParsIfNotDefined()',
		//	since it accounts for an offset of the mean (initial score), which is only known now
		if (homoscedastic_model_deferred_to_boosting_) {
			homoscedastic_model_deferred_to_boosting_ = false;
			bool has_offset = false;
			if (fixed_effects != nullptr) {
				for (data_size_t i = 0; i < num_data_; ++i) {
					if (fixed_effects[i] != 0.) {
						has_offset = true;
						break;
					}
				}
			}
			if (InitCovParsFromHomoscedasticModel(nullptr, nullptr, 0, has_offset ? fixed_effects : nullptr)) {
				init_cov_pars_ = cov_pars_;
				covariance_matrix_has_been_factorized_ = false;
			}
		}
		vec_t covariate_data(GetNumData());
		covariate_data.setOnes();
		init_score_boosting_ = std::vector<double>(num_sets_fixed_effects_);
		for (int igp = 0; igp < num_sets_fixed_effects_; ++igp) {
			init_score_boosting_[igp] = 0.;
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->OptimLinRegrCoefCovPar(nullptr,
				covariate_data.data(),
				1,
				cov_pars_.data(),
				init_score_boosting_.data(),
				num_it_,
				cov_pars_.data(),
				init_score_boosting_.data(),
				fixed_effects,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ true,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->OptimLinRegrCoefCovPar(nullptr,
				covariate_data.data(),
				1,
				cov_pars_.data(),
				init_score_boosting_.data(),
				num_it_,
				cov_pars_.data(),
				init_score_boosting_.data(),
				fixed_effects,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ true,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
		else {
			re_model_den_->OptimLinRegrCoefCovPar(nullptr,
				covariate_data.data(),
				1,
				cov_pars_.data(),
				init_score_boosting_.data(),
				num_it_,
				cov_pars_.data(),
				init_score_boosting_.data(),
				fixed_effects,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ false,
				/*only_intercept_for_GPBoost_algo = */ true,
				/*find_learning_rate_for_GPBoost_algo = */ false);
		}
	}//end FindInitialValueBoosting

	double REModel::GetInitialValueBoosting(int num_set_fe) {
		CHECK(num_set_fe <= num_sets_fixed_effects_);
		return(init_score_boosting_[num_set_fe]);
	}

	void REModel::LineSearchLearningRate(const double* score,
		const double* new_score,
		int set_fixed_effects,
		bool reuse_learning_rates_from_previous_call,
		double& lr) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		CHECK(cov_pars_initialized_);
		// the new base learner has one coefficient per set of fixed effects, only the one of 'set_fixed_effects' is not zero
		std::vector<double> coef(num_sets_fixed_effects_, 0.);
		coef[set_fixed_effects] = lr;
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->OptimLinRegrCoefCovPar(nullptr,
				new_score,
				1,
				cov_pars_.data(),
				coef.data(),
				num_it_,
				cov_pars_.data(),
				coef.data(),
				score,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ true,
				set_fixed_effects);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->OptimLinRegrCoefCovPar(nullptr,
				new_score,
				1,
				cov_pars_.data(),
				coef.data(),
				num_it_,
				cov_pars_.data(),
				coef.data(),
				score,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ true,
				set_fixed_effects);
		}
		else {
			re_model_den_->OptimLinRegrCoefCovPar(nullptr,
				new_score,
				1,
				cov_pars_.data(),
				coef.data(),
				num_it_,
				cov_pars_.data(),
				coef.data(),
				score,
				/*learn_covariance_parameters = */ false,
				/*called_in_GPBoost_algorithm = */ true,
				/*reuse_learning_rates_from_previous_call = */ reuse_learning_rates_from_previous_call,
				/*only_intercept_for_GPBoost_algo = */ false,
				/*find_learning_rate_for_GPBoost_algo = */ true,
				set_fixed_effects);
		}
		lr = coef[set_fixed_effects];
	}//end LineSearchLearningRate

	void REModel::EvalNegLogLikelihood(const double* y_data,
		double* cov_pars,
		double& negll,
		const double* fixed_effects,
		bool InitializeModeCovMat,
		bool CalcModePostRandEff_already_done,
		const double* aux_pars) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("nll");
		if (y_data != nullptr || cov_pars != nullptr || aux_pars != nullptr) {
			boosting_state_is_current_ = false;
		}
		if (aux_pars != nullptr) {
			if (!aux_pars_changed_by_evaluation_) {
				aux_pars_before_evaluation_ = Eigen::Map<const vec_t>(GetAuxParsInternalScale(), NumAuxPars());
				aux_pars_have_been_set_before_evaluation_ = AuxParsHaveBeenSetOrEstimated();
				aux_pars_changed_by_evaluation_ = true;
			}
			SetAuxParsOriginalScale(aux_pars);
		}
		vec_t cov_pars_trafo;
		if (cov_pars == nullptr) {
			if (y_data != nullptr) {
				InitializeCovParsIfNotDefined(y_data, fixed_effects);
				// Note: y_data can be null_ptr for non-Gaussian data. For non-Gaussian data, the function 'InitializeCovParsIfNotDefined' is called in 'SetY'
			}
			CHECK(cov_pars_initialized_);
			cov_pars_trafo = cov_pars_;
		}
		else {
			vec_t cov_pars_orig = Eigen::Map<const vec_t>(cov_pars, num_cov_pars_);
			cov_pars_trafo = vec_t(num_cov_pars_);
			if (matrix_format_ == "sp_mat_t") {
				re_model_sp_->TransformCovPars(cov_pars_orig, cov_pars_trafo);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				re_model_sp_rm_->TransformCovPars(cov_pars_orig, cov_pars_trafo);
			}
			else {
				re_model_den_->TransformCovPars(cov_pars_orig, cov_pars_trafo);
			}
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->EvalNegLogLikelihood(y_data, cov_pars_trafo.data(), negll,
				fixed_effects, InitializeModeCovMat, CalcModePostRandEff_already_done);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->EvalNegLogLikelihood(y_data, cov_pars_trafo.data(), negll,
				fixed_effects, InitializeModeCovMat, CalcModePostRandEff_already_done);
		}
		else {
			re_model_den_->EvalNegLogLikelihood(y_data, cov_pars_trafo.data(), negll,
				fixed_effects, InitializeModeCovMat, CalcModePostRandEff_already_done);
		}
		covariance_matrix_has_been_factorized_ = false;
		//set to false as otherwise the covariance is not factorized for prediction for Gaussian data and this can lead to problems 
		//(e.g. fitting model with covariates, then calling likelihood without covariates, then making prediction with covariates)
	}

	void REModel::GetCurrentNegLogLikelihood(double& negll) {
		if (matrix_format_ == "sp_mat_t") {
			negll = re_model_sp_->GetCurrentNegLogLikelihood();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			negll = re_model_sp_rm_->GetCurrentNegLogLikelihood();
		}
		else {
			negll = re_model_den_->GetCurrentNegLogLikelihood();
		}
	}

	void REModel::CalcGradient(double* y, const double* fixed_effects, bool calc_cov_factor) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("gradient");
		CheckConditioningDataHasNotBeenSet();
		if (y != nullptr) {
			InitializeCovParsIfNotDefined(y, fixed_effects);
		}
		CHECK(cov_pars_initialized_);
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->CalcGradientF(y, fixed_effects, calc_cov_factor, cov_pars_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->CalcGradientF(y, fixed_effects, calc_cov_factor, cov_pars_);
		}
		else {
			re_model_den_->CalcGradientF(y, fixed_effects, calc_cov_factor, cov_pars_);
		}
		boosting_state_is_current_ = true;
	}

	void REModel::SetY(const double* y) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetY(y);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetY(y);
		}
		else {
			re_model_den_->SetY(y);
		}
	}

	void REModel::SetY(const float* y) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetY(y);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetY(y);
		}
		else {
			re_model_den_->SetY(y);
		}
	}

	void REModel::GetY(double* y) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->GetY(y);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->GetY(y);
		}
		else {
			re_model_den_->GetY(y);
		}
	}

	void REModel::GetCovariateData(double* covariate_data) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->GetCovariateData(covariate_data);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->GetCovariateData(covariate_data);
		}
		else {
			re_model_den_->GetCovariateData(covariate_data);
		}
	}

	void REModel::GetOffsetData(double* fixed_effects) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->GetOffsetData(fixed_effects);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->GetOffsetData(fixed_effects);
		}
		else {
			re_model_den_->GetOffsetData(fixed_effects);
		}
	}

	void REModel::SetOffsetData(const double* fixed_effects) {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetOffsetData(fixed_effects);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetOffsetData(fixed_effects);
		}
		else {
			re_model_den_->SetOffsetData(fixed_effects);
		}
	}

	void REModel::SetUsedInGPBoostAlgorithm() {
		//standard errors that have been calculated before the model became part of a booster do not
		//	apply to it anymore and must not be returned from the cache
		std_dev_cov_pars_calculated_ = false;
		std_dev_aux_pars_calculated_ = false;
		// The data of the model is the training data of the booster from now on
		conditioning_data_has_been_set_ = false;
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetUsedInGPBoostAlgorithm();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetUsedInGPBoostAlgorithm();
		}
		else {
			re_model_den_->SetUsedInGPBoostAlgorithm();
		}
	}

	bool REModel::CanCalculateStandardErrorsCovPars() const {
		// Standard errors depend on the data with which the parameters have been estimated
		if (conditioning_data_has_been_set_) {
			return false;
		}
		if (matrix_format_ == "sp_mat_t") {
			return re_model_sp_->CanCalculateStandardErrorsCovPars();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return re_model_sp_rm_->CanCalculateStandardErrorsCovPars();
		}
		else {
			return re_model_den_->CanCalculateStandardErrorsCovPars();
		}
	}

	bool REModel::CanCalculateStandardErrorsAuxPars() const {
		// Standard errors depend on the data with which the parameters have been estimated
		if (conditioning_data_has_been_set_) {
			return false;
		}
		if (matrix_format_ == "sp_mat_t") {
			return re_model_sp_->CanCalculateStandardErrorsAuxPars();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return re_model_sp_rm_->CanCalculateStandardErrorsAuxPars();
		}
		else {
			return re_model_den_->CanCalculateStandardErrorsAuxPars();
		}
	}

	void REModel::GetCovPar(double* cov_par, bool calc_std_dev) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if ((int)cov_pars_.size() != num_cov_pars_) {
			Log::REFatal("Covariance parameters have not been estimated or correctly set ");
		}
		//Transform covariance paramters back to original scale
		vec_t cov_pars_orig(num_cov_pars_);
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->TransformBackCovPars(cov_pars_, cov_pars_orig);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->TransformBackCovPars(cov_pars_, cov_pars_orig);
		}
		else {
			re_model_den_->TransformBackCovPars(cov_pars_, cov_pars_orig);
		}
		for (int j = 0; j < num_cov_pars_; ++j) {
			cov_par[j] = cov_pars_orig[j];
		}
		if (calc_std_dev) {
			if (!std_dev_cov_pars_calculated_) {
				CheckStandardErrorsCanBeCalculated();
				if (NumAuxPars() > 0) {
					if (!AuxParsHaveBeenSetOrEstimated()) {
						Log::REFatal("Auxiliary parameters have not been estimated or correctly set ");
					}
				}
				std_dev_cov_pars_ = vec_t(num_cov_pars_);
				if (matrix_format_ == "sp_mat_t") {
					re_model_sp_->CalculateStandardErrorsCovPars(cov_pars_.data(), std_dev_cov_pars_.data());
				}
				else if (matrix_format_ == "sp_mat_rm_t") {
					re_model_sp_rm_->CalculateStandardErrorsCovPars(cov_pars_.data(), std_dev_cov_pars_.data());
				}
				else {
					re_model_den_->CalculateStandardErrorsCovPars(cov_pars_.data(), std_dev_cov_pars_.data());
				}
				std_dev_cov_pars_calculated_ = true;
			}
			else {
				CHECK((int)std_dev_cov_pars_.size() == num_cov_pars_);
			}
			for (int j = 0; j < num_cov_pars_; ++j) {
				cov_par[j + num_cov_pars_] = std_dev_cov_pars_[j];
			}
		}
	}

	void REModel::GetInitCovPar(double* init_cov_par) const {
		vec_t init_cov_pars_orig(num_cov_pars_);
		if (init_cov_pars_provided_ || cov_pars_initialized_) {
			if (matrix_format_ == "sp_mat_t") {
				re_model_sp_->TransformBackCovPars(init_cov_pars_, init_cov_pars_orig);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				re_model_sp_rm_->TransformBackCovPars(init_cov_pars_, init_cov_pars_orig);
			}
			else {
				re_model_den_->TransformBackCovPars(init_cov_pars_, init_cov_pars_orig);
			}
			for (int j = 0; j < num_cov_pars_; ++j) {
				init_cov_par[j] = init_cov_pars_orig[j];
			}
		}
		else {
			for (int j = 0; j < num_cov_pars_; ++j) {
				init_cov_par[j] = -1.;
			}
		}
	}

	void REModel::GetCoef(double* coef, bool calc_std_dev) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if ((int)coef_.size() != num_coef_) {
			Log::REFatal("Regresion coefficients have not been estimated or correctly set ");
		}
		for (int j = 0; j < num_coef_; ++j) {
			coef[j] = coef_[j];
		}
		if (calc_std_dev) {
			if (!std_dev_coef_calculated_) {
				CheckStandardErrorsCanBeCalculated();
				if (NumAuxPars() > 0) {
					if (!AuxParsHaveBeenSetOrEstimated()) {
						Log::REFatal("Auxiliary parameters have not been estimated or correctly set ");
					}
				}
				std_dev_coef_ = vec_t(num_coef_);
				if (matrix_format_ == "sp_mat_t") {
					re_model_sp_->CalculateStandardErrorsCoefs(cov_pars_.data(), std_dev_coef_.data());
				}
				else if (matrix_format_ == "sp_mat_rm_t") {
					re_model_sp_rm_->CalculateStandardErrorsCoefs(cov_pars_.data(), std_dev_coef_.data());
				}
				else {
					re_model_den_->CalculateStandardErrorsCoefs(cov_pars_.data(), std_dev_coef_.data());
				}
				std_dev_coef_calculated_ = true;
			}
			else {
				CHECK((int)std_dev_coef_.size() == num_coef_);
			}
			for (int j = 0; j < num_coef_; ++j) {
				coef[j + num_coef_] = std_dev_coef_[j];
			}
		}
	}

	void REModel::SetPredictionData(data_size_t num_data_pred,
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
		double cg_abs_tol_pred) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetPredictionData(num_data_pred,
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				covariate_data_pred,
				vecchia_pred_type,
				num_neighbors_pred,
				cg_delta_conv_pred,
				nsim_var_pred,
				rank_pred_approx_matrix_lanczos, cg_convergence_criterion_pred, cg_rel_tol_pred, cg_abs_tol_pred);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetPredictionData(num_data_pred,
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				covariate_data_pred,
				vecchia_pred_type,
				num_neighbors_pred,
				cg_delta_conv_pred,
				nsim_var_pred,
				rank_pred_approx_matrix_lanczos, cg_convergence_criterion_pred, cg_rel_tol_pred, cg_abs_tol_pred);
		}
		else {
			re_model_den_->SetPredictionData(num_data_pred,
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				covariate_data_pred,
				vecchia_pred_type,
				num_neighbors_pred,
				cg_delta_conv_pred,
				nsim_var_pred,
				rank_pred_approx_matrix_lanczos, cg_convergence_criterion_pred, cg_rel_tol_pred, cg_abs_tol_pred);
		}
		// Keep the settings for 'SetConditioningData()'. As in 'REModelTemplate::SetPredictionData()', a numeric argument is
		//	given if it is positive and a string if it is not nullptr
		PredictionSettingsArgs& args = prediction_settings_args_;
		if (vecchia_pred_type != nullptr) {
			args.vecchia_pred_type.Set(vecchia_pred_type);
		}
		if (num_neighbors_pred > 0) {
			args.num_neighbors_pred = num_neighbors_pred;
		}
		if (cg_delta_conv_pred > 0.) {
			args.cg_delta_conv_pred = cg_delta_conv_pred;
		}
		if (nsim_var_pred > 0) {
			args.nsim_var_pred = nsim_var_pred;
		}
		if (rank_pred_approx_matrix_lanczos > 0) {
			args.rank_pred_approx_matrix_lanczos = rank_pred_approx_matrix_lanczos;
		}
		if (cg_convergence_criterion_pred != nullptr && std::string(cg_convergence_criterion_pred) != "") {
			args.cg_convergence_criterion_pred.Set(cg_convergence_criterion_pred);
		}
		if (cg_rel_tol_pred > 0.) {
			args.cg_rel_tol_pred = cg_rel_tol_pred;
		}
		if (cg_abs_tol_pred > 0.) {
			args.cg_abs_tol_pred = cg_abs_tol_pred;
		}
		prediction_settings_have_been_set_ = true;
	}

	void REModel::Predict(const double* y_obs,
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
		bool suppress_calc_cov_factor) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		GPB_PHASE_REPORT("predict");
		bool calc_cov_factor = true;
		vec_t cov_pars_pred_trans;
		if (cov_pars_pred != nullptr) {
			vec_t cov_pars_pred_orig = Eigen::Map<const vec_t>(cov_pars_pred, num_cov_pars_);
			cov_pars_pred_trans = vec_t(num_cov_pars_);
			if (matrix_format_ == "sp_mat_t") {
				re_model_sp_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				re_model_sp_rm_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
			else {
				re_model_den_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
		}//end if cov_pars_pred != nullptr
		else {// use saved cov_pars
			if (!cov_pars_initialized_) {
				Log::REFatal("Covariance parameters have not been estimated or are not given.");
			}
			// Note: cov_pars_initialized_ is set to true by InitializeCovParsIfNotDefined() which is called by OptimCovPar(), OptimLinRegrCoefCovPar(), and EvalNegLogLikelihood().
			//			It is assumed that if one of these three functions has been called, the covariance parameters have been estimated
			cov_pars_pred_trans = cov_pars_;
		}// end use saved cov_pars
		if (GaussLikelihood()) {
			// We don't factorize the covariance matrix for Gaussian data in case this has already been done for the same parameters (e.g. at the end of the estimation or by a previous prediction)
			// For non-Gaussian, we always calculate the Laplace approximation to guarantee that all calls to predict() return the same values
			//	Otherwise, there can be (very) small difference between (i) calculating predictions using an estimated a model and
			//	(ii) loading / initializing an empty a model, providing the same covariance paramters, and thus recalculating the mode.
			//	This is due to very small differences in the mode which are found differently: for an estimated model, the mode has been iteratively found during the estimation,
			//	in particular, in the last optimization round the mode has been initialized at the previous value,
			//	where as when the covariance parameters are provided here, the mode is found using these parameters but initilized from 0.
			calc_cov_factor = !CovMatrixIsFactorizedFor(cov_pars_pred_trans);
		}
		if (calc_cov_factor) {
			// The prediction can replace the factorization
			covariance_matrix_has_been_factorized_ = false;
		}
		if (has_covariates_) {
			CHECK(coef_estimated_ || init_coef_given_);
		}
		if (suppress_calc_cov_factor) {
			calc_cov_factor = false;
		}
		else {
			boosting_state_is_current_ = false;
		}
		bool cov_factor_calculated = false;
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->ResetCGStatisticsLikelihoods();
			re_model_sp_->Predict(cov_pars_pred_trans.data(),
				y_obs,
				num_data_pred,
				out_predict,
				calc_cov_factor,
				predict_cov_mat,
				predict_var,
				predict_response,
				sample_posterior,
				sample_prior,
				num_post_samples,
				num_prior_samples,
				covariate_data_pred,
				coef_.data(),
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				use_saved_data,
				fixed_effects,
				fixed_effects_pred);
			re_model_sp_->NonConvergedCGPredictionWarning();
			cov_factor_calculated = re_model_sp_->CovFactorCalculatedByLastPrediction();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->ResetCGStatisticsLikelihoods();
			re_model_sp_rm_->Predict(cov_pars_pred_trans.data(),
				y_obs,
				num_data_pred,
				out_predict,
				calc_cov_factor,
				predict_cov_mat,
				predict_var,
				predict_response,
				sample_posterior,
				sample_prior,
				num_post_samples,
				num_prior_samples,
				covariate_data_pred,
				coef_.data(),
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				use_saved_data,
				fixed_effects,
				fixed_effects_pred);
			re_model_sp_rm_->NonConvergedCGPredictionWarning();
			cov_factor_calculated = re_model_sp_rm_->CovFactorCalculatedByLastPrediction();
		}
		else {
			re_model_den_->ResetCGStatisticsLikelihoods();
			re_model_den_->Predict(cov_pars_pred_trans.data(),
				y_obs,
				num_data_pred,
				out_predict,
				calc_cov_factor,
				predict_cov_mat,
				predict_var,
				predict_response,
				sample_posterior,
				sample_prior,
				num_post_samples,
				num_prior_samples,
				covariate_data_pred,
				coef_.data(),
				cluster_ids_data_pred,
				re_group_data_pred,
				re_group_rand_coef_data_pred,
				gp_coords_data_pred,
				gp_rand_coef_data_pred,
				use_saved_data,
				fixed_effects,
				fixed_effects_pred);
			re_model_den_->NonConvergedCGPredictionWarning();
			cov_factor_calculated = re_model_den_->CovFactorCalculatedByLastPrediction();
		}
		// The factorization is reused by later predictions with the same covariance parameters
		if (GaussLikelihood() && cov_factor_calculated) {
			covariance_matrix_has_been_factorized_ = true;
			cov_pars_factorized_ = cov_pars_pred_trans;
		}
	}//end Predict

	void REModel::CheckNumSimulatedVectorsPred(data_size_t num_data_pred,
		bool predict_cov_mat,
		bool predict_var,
		bool predict_response,
		bool sample_posterior,
		int num_post_samples,
		const data_size_t* cluster_ids_data_pred,
		bool use_saved_data) const {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->CheckNumSimulatedVectorsPred(num_data_pred, predict_cov_mat, predict_var, predict_response,
				sample_posterior, num_post_samples, cluster_ids_data_pred, use_saved_data);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->CheckNumSimulatedVectorsPred(num_data_pred, predict_cov_mat, predict_var, predict_response,
				sample_posterior, num_post_samples, cluster_ids_data_pred, use_saved_data);
		}
		else {
			re_model_den_->CheckNumSimulatedVectorsPred(num_data_pred, predict_cov_mat, predict_var, predict_response,
				sample_posterior, num_post_samples, cluster_ids_data_pred, use_saved_data);
		}
	}

	void REModel::PredictTrainingDataRandomEffects(const double* cov_pars_pred,
		const double* y_obs,
		double* out_predict,
		const double* fixed_effects,
		bool calc_var) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		boosting_state_is_current_ = false;
		bool calc_cov_factor = true;
		vec_t cov_pars_pred_trans;
		if (cov_pars_pred != nullptr) {
			vec_t cov_pars_pred_orig = Eigen::Map<const vec_t>(cov_pars_pred, num_cov_pars_);
			cov_pars_pred_trans = vec_t(num_cov_pars_);
			if (matrix_format_ == "sp_mat_t") {
				re_model_sp_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
			else if (matrix_format_ == "sp_mat_rm_t") {
				re_model_sp_rm_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
			else {
				re_model_den_->TransformCovPars(cov_pars_pred_orig, cov_pars_pred_trans);
			}
		}//end if cov_pars_pred != nullptr
		else {// use saved cov_pars
			if (!cov_pars_initialized_) {
				Log::REFatal("Covariance parameters have not been estimated or are not given.");
			}
			cov_pars_pred_trans = cov_pars_;
		}// end use saved cov_pars
		if (GaussLikelihood()) {
			calc_cov_factor = !CovMatrixIsFactorizedFor(cov_pars_pred_trans);
		}
		if (calc_cov_factor) {
			covariance_matrix_has_been_factorized_ = false;
		}
		if (has_covariates_) {
			CHECK(coef_estimated_ || init_coef_given_);
		}
		bool cov_factor_calculated = false;
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->PredictTrainingDataRandomEffects(cov_pars_pred_trans.data(),
				coef_.data(),
				y_obs,
				out_predict,
				calc_cov_factor,
				fixed_effects,
				calc_var);
			cov_factor_calculated = re_model_sp_->CovFactorCalculatedByLastPrediction();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->PredictTrainingDataRandomEffects(cov_pars_pred_trans.data(),
				coef_.data(),
				y_obs,
				out_predict,
				calc_cov_factor,
				fixed_effects,
				calc_var);
			cov_factor_calculated = re_model_sp_rm_->CovFactorCalculatedByLastPrediction();
		}
		else {
			re_model_den_->PredictTrainingDataRandomEffects(cov_pars_pred_trans.data(),
				coef_.data(),
				y_obs,
				out_predict,
				calc_cov_factor,
				fixed_effects,
				calc_var);
			cov_factor_calculated = re_model_den_->CovFactorCalculatedByLastPrediction();
		}
		if (GaussLikelihood() && cov_factor_calculated) {
			covariance_matrix_has_been_factorized_ = true;
			cov_pars_factorized_ = cov_pars_pred_trans;
		}
	}//end PredictTrainingDataRandomEffects

	void REModel::SetConditioningData(data_size_t num_data,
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
		const double* fixed_effects) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if (y_data == nullptr) {
			Log::REFatal("SetConditioningData: the response variable data is missing ");
		}
		if (has_weights_ != (weights != nullptr)) {
			Log::REFatal("SetConditioningData: weights must be given if and only if the model has been created with weights ");
		}
		if (additional_likelihood_data == nullptr) {
			num_additional_likelihood_data = 0;
		}
		if (num_additional_likelihood_data != num_additional_likelihood_data_) {
			Log::REFatal("SetConditioningData: the additional likelihood data has %d columns, but the model has been created with %d ",
				num_additional_likelihood_data, num_additional_likelihood_data_);
		}
		if (has_covariates_ != (covariate_data != nullptr)) {
			Log::REFatal("SetConditioningData: covariate data must be given if and only if the model has a linear predictor ");
		}
		if (matrix_format_ == "sp_mat_t") {
			ReplaceDataREModelTemplate(re_model_sp_, num_data, cluster_ids_data, re_group_data, re_group_rand_coef_data, gp_coords_data,
				gp_rand_coef_data, weights, additional_likelihood_data, y_data, covariate_data, fixed_effects);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			ReplaceDataREModelTemplate(re_model_sp_rm_, num_data, cluster_ids_data, re_group_data, re_group_rand_coef_data, gp_coords_data,
				gp_rand_coef_data, weights, additional_likelihood_data, y_data, covariate_data, fixed_effects);
		}
		else {
			ReplaceDataREModelTemplate(re_model_den_, num_data, cluster_ids_data, re_group_data, re_group_rand_coef_data, gp_coords_data,
				gp_rand_coef_data, weights, additional_likelihood_data, y_data, covariate_data, fixed_effects);
		}
		num_data_ = num_data;
		if (has_weights_) {
			weights_.assign(weights, weights + num_data);
		}
		if (num_additional_likelihood_data_ > 0) {
			additional_likelihood_data_.assign(additional_likelihood_data,
				additional_likelihood_data + (size_t)num_data * (size_t)num_additional_likelihood_data_);
		}
		if (gp_args_aux_model_) {
			gp_args_aux_model_->cluster_ids.clear();
			if (cluster_ids_data != nullptr) {
				gp_args_aux_model_->cluster_ids.assign(cluster_ids_data, cluster_ids_data + num_data);
			}
			gp_args_aux_model_->gp_coords.assign(gp_coords_data, gp_coords_data + (size_t)num_data * (size_t)gp_args_aux_model_->dim_gp_coords);
		}
		covariance_matrix_has_been_factorized_ = false;
		boosting_state_is_current_ = false;
		conditioning_data_has_been_set_ = true;
	}//end SetConditioningData

	template <typename T_mat, typename T_chol>
	void REModel::ReplaceDataREModelTemplate(std::unique_ptr<REModelTemplate<T_mat, T_chol>>& re_model,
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
		const double* fixed_effects) {
		// In the GPBoost algorithm, the fixed effects of the tree ensemble are given when predicting. The offset of a loaded
		//	booster consists of these fixed effects for the saved data
		if (re_model->has_fixed_effects_ && fixed_effects == nullptr && !re_model->used_in_GPBoost_algorithm_) {
			Log::REFatal("SetConditioningData: the offset is missing, but the model has been estimated with an offset ");
		}
		const ConstructorArgs& cargs = constructor_args_;
		std::unique_ptr<REModelTemplate<T_mat, T_chol>> re_model_new(new REModelTemplate<T_mat, T_chol>(
			num_data, cluster_ids_data, re_group_data, cargs.num_re_group, re_group_rand_coef_data,
			cargs.ind_effect_group_rand_coef.empty() ? nullptr : cargs.ind_effect_group_rand_coef.data(),
			cargs.num_re_group_rand_coef,
			cargs.drop_intercept_group_rand_effect.empty() ? nullptr : cargs.drop_intercept_group_rand_effect.data(),
			cargs.num_gp, gp_coords_data, cargs.dim_gp_coords, gp_rand_coef_data, cargs.num_gp_rand_coef, cargs.cov_fct.Get(),
			cargs.cov_fct_shape, cargs.cov_fct_order, cargs.gp_approx.Get(), cargs.cov_fct_taper_range, cargs.cov_fct_taper_shape,
			cargs.num_neighbors, cargs.vecchia_ordering.Get(), cargs.num_ind_points, cargs.cover_tree_radius, cargs.ind_points_selection.Get(),
			likelihood_.c_str(), likelihood_additional_param_, cargs.matrix_inversion_method.Get(), seed_, num_parallel_threads_, GPU_use_,
			has_weights_, weights, likelihood_learning_rate_, num_additional_likelihood_data_, additional_likelihood_data));
		CHECK(re_model_new->num_cov_par_ == num_cov_pars_);
		CHECK(re_model_new->num_sets_fixed_effects_ == num_sets_fixed_effects_);
		if (optim_config_has_been_set_) {
			const OptimConfigArgs& args = optim_config_args_;
			// The covariance parameters that are estimated are taken from the model, since 'REModelTemplate::SetLikelihood()' adapts them
			std::vector<int> estimate_cov_par_index{ -1 };
			if (re_model->estimate_cov_par_index_has_been_set_) {
				estimate_cov_par_index = re_model->estimate_cov_par_index_;
			}
			re_model_new->SetOptimConfig(args.lr, args.acc_rate_cov, args.max_iter, args.delta_rel_conv, args.use_nesterov_acc,
				args.nesterov_schedule_version, args.optimizer.Get(), args.momentum_offset, args.convergence_criterion.Get(), args.lr_coef,
				args.acc_rate_coef, args.optimizer_coef.Get(), args.cg_max_num_it, args.cg_max_num_it_tridiag, args.cg_delta_conv,
				args.num_rand_vec_trace, args.reuse_rand_vec_trace, args.cg_preconditioner_type.Get(), args.seed_rand_vec_trace,
				args.piv_chol_rank, args.estimate_aux_pars, estimate_cov_par_index.data(), args.m_lbfgs, args.delta_conv_mode_finding,
				args.max_num_restarts_lbfgs, args.cold_restart_lbfgs, args.cg_convergence_criterion.Get(), args.cg_rel_tol, args.cg_abs_tol,
				args.cg_multi_rhs_convergence.Get(), args.reset_modes_line_search_lbfgs);
		}
		if (prediction_settings_have_been_set_) {
			const PredictionSettingsArgs& args = prediction_settings_args_;
			re_model_new->SetPredictionData(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, args.vecchia_pred_type.Get(),
				args.num_neighbors_pred, args.cg_delta_conv_pred, args.nsim_var_pred, args.rank_pred_approx_matrix_lanczos,
				args.cg_convergence_criterion_pred.Get(), args.cg_rel_tol_pred, args.cg_abs_tol_pred);
		}
		if (re_model->used_in_GPBoost_algorithm_) {
			re_model_new->SetUsedInGPBoostAlgorithm();
		}
		if (NumAuxPars() > 0) {
			re_model_new->SetAuxPars(re_model->GetAuxPars());
			re_model_new->SetAuxParsHaveBeenSet(re_model->AuxParsHaveBeenSetOrEstimated());
		}
		re_model_new->SetResponseCovariatesOffset(y_data, covariate_data, has_covariates_ ? num_covariates_ : 0, fixed_effects);
		// The data for predictions that has been set with 'SetPredictionData()' does not depend on the data of the model. It is
		//	moved only here, when nothing can fail anymore, so that the model is unchanged if an error occurs
		re_model_new->num_data_pred_ = re_model->num_data_pred_;
		re_model_new->cluster_ids_data_pred_ = std::move(re_model->cluster_ids_data_pred_);
		re_model_new->re_group_levels_pred_ = std::move(re_model->re_group_levels_pred_);
		re_model_new->re_group_rand_coef_data_pred_ = std::move(re_model->re_group_rand_coef_data_pred_);
		re_model_new->gp_coords_data_pred_ = std::move(re_model->gp_coords_data_pred_);
		re_model_new->gp_rand_coef_data_pred_ = std::move(re_model->gp_rand_coef_data_pred_);
		re_model_new->covariate_data_pred_ = std::move(re_model->covariate_data_pred_);
		re_model = std::move(re_model_new);
	}//end ReplaceDataREModelTemplate

	void REModel::CheckConditioningDataHasNotBeenSet() const {
		if (conditioning_data_has_been_set_) {
			Log::REFatal("The conditioning data of this model has been replaced with 'set_conditioning_data()'. "
				"It can therefore not be used anymore for training or evaluating a GPBoost model ");
		}
	}

	void REModel::SetConditioningDataHasBeenSet() {
		conditioning_data_has_been_set_ = true;
	}

	void REModel::CheckStandardErrorsCanBeCalculated() const {
		if (conditioning_data_has_been_set_) {
			Log::REFatal("Standard errors cannot be calculated after the conditioning data has been replaced with "
				"'set_conditioning_data()', since they depend on the data with which the parameters have been estimated ");
		}
	}

	int REModel::GetNumIt() const {
		return(num_it_);
	}

	int REModel::GetConvergenceStatus() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetConvergenceStatus());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetConvergenceStatus());
		}
		else {
			return(re_model_den_->GetConvergenceStatus());
		}
	}

	int REModel::GetNumSetsFixedEffects() const {
		return(num_sets_fixed_effects_);
	}

	int REModel::GetNumSetsRE() {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->GetNumSetsRE());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->GetNumSetsRE());
		}
		else {
			return(re_model_den_->GetNumSetsRE());
		}
	}

	int REModel::GetNumData() const {
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->num_data_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->num_data_);
		}
		else {
			return(re_model_den_->num_data_);
		}
	}

	void REModel::NewtonUpdateLeafValues(const int* data_leaf_index,
		const int num_leaves,
		double* leaf_values) const {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->NewtonUpdateLeafValues(data_leaf_index, num_leaves, leaf_values, cov_pars_[0]);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->NewtonUpdateLeafValues(data_leaf_index, num_leaves, leaf_values, cov_pars_[0]);
		}
		else {
			re_model_den_->NewtonUpdateLeafValues(data_leaf_index, num_leaves, leaf_values, cov_pars_[0]);
		}
	}

	void REModel::InitializeCovParsIfNotDefined(const double* y_data,
		const double* fixed_effects,
		const double* covariate_data,
		int num_covariates) {
		if (!cov_pars_initialized_) {
			if (init_cov_pars_provided_) {
				cov_pars_ = init_cov_pars_;
			}
			else {
				cov_pars_ = vec_t(num_cov_pars_);
				// In the GPBoost algorithm (y_data == nullptr), an offset (initial score) is only available later. The homoscedastic model
				//	is then estimated in 'FindInitialValueBoosting()', and the default initial values are used until then
				homoscedastic_model_deferred_to_boosting_ = y_data == nullptr && HomoscedasticModelCanInitCovPars();
				const bool from_homoscedastic_model = !homoscedastic_model_deferred_to_boosting_ &&
					InitCovParsFromHomoscedasticModel(y_data, covariate_data, num_covariates, fixed_effects);
				if (!from_homoscedastic_model) {
					if (matrix_format_ == "sp_mat_t") {
						re_model_sp_->FindInitCovPar(y_data, fixed_effects, cov_pars_.data());
					}
					else if (matrix_format_ == "sp_mat_rm_t") {
						re_model_sp_rm_->FindInitCovPar(y_data, fixed_effects, cov_pars_.data());
					}
					else {
						re_model_den_->FindInitCovPar(y_data, fixed_effects, cov_pars_.data());
					}
				}
				covariance_matrix_has_been_factorized_ = false;
				init_cov_pars_ = cov_pars_;
			}
			cov_pars_initialized_ = true;
		}
	}

	bool REModel::HomoscedasticModelCanInitCovPars() const {
		if (!gp_args_aux_model_ || GetLikelihood() != "gaussian_heteroscedastic_fixed_and_random") {
			return false;
		}
		if (has_weights_ && !weights_.empty() && HasZero<double>(weights_.data(), num_data_)) {
			return false;// a Gaussian likelihood requires positive weights
		}
		return true;
	}

	bool REModel::InitCovParsFromHomoscedasticModel(const double* y_data,
		const double* covariate_data,
		int num_covariates,
		const double* fixed_effects) {
		if (!HomoscedasticModelCanInitCovPars()) {
			return false;
		}
		const GPArgsAuxModel& gp_args = *gp_args_aux_model_;
		const double* weights_ptr = (has_weights_ && !weights_.empty()) ? weights_.data() : nullptr;
		// In the GPBoost algorithm, the response variable has been set before, and the tree ensemble starts at a constant
		//	initial score: the homoscedastic model then has an intercept
		vec_t y_set, intercept;
		const double* covariate_data_hom = covariate_data;
		int num_covariates_hom = num_covariates;
		if (y_data == nullptr) {
			y_set = vec_t(num_data_);
			GetY(y_set.data());
			y_data = y_set.data();
			if (covariate_data == nullptr) {
				intercept = vec_t::Ones(num_data_);
				covariate_data_hom = intercept.data();
				num_covariates_hom = 1;
			}
		}
		std::unique_ptr<REModelTemplate<den_mat_t, chol_den_mat_t>> re_model_hom =
			std::unique_ptr<REModelTemplate<den_mat_t, chol_den_mat_t>>(new REModelTemplate<den_mat_t, chol_den_mat_t>(
				num_data_, gp_args.cluster_ids.empty() ? nullptr : gp_args.cluster_ids.data(), nullptr, 0, nullptr,
				nullptr, 0, nullptr,
				1, gp_args.gp_coords.data(), gp_args.dim_gp_coords, nullptr, 0, gp_args.cov_fct.c_str(), gp_args.cov_fct_shape,
				gp_args.cov_fct_order, gp_args.gp_approx.c_str(), gp_args.cov_fct_taper_range, gp_args.cov_fct_taper_shape,
				gp_args.num_neighbors, gp_args.vecchia_ordering.empty() ? nullptr : gp_args.vecchia_ordering.c_str(),
				gp_args.num_ind_points, gp_args.cover_tree_radius,
				gp_args.ind_points_selection.empty() ? nullptr : gp_args.ind_points_selection.c_str(),
				"gaussian", likelihood_additional_param_, "cholesky", seed_, num_parallel_threads_, GPU_use_,
				weights_ptr != nullptr, weights_ptr, likelihood_learning_rate_, 0, nullptr));
		// The convergence status of this auxiliary model says nothing about the model of the user, and the warnings on its data
		//	repeat those of the model of the user
		re_model_hom->SetReportWarnings(false);
		LogLevelREGuard log_level_re_guard(trace_);
		const int num_cov_par_hom = re_model_hom->num_cov_par_;// error variance and the parameters of the GP
		CHECK(num_cov_pars_ == 2 * (num_cov_par_hom - 1));
		vec_t init_cov_pars_hom(num_cov_par_hom), cov_pars_hom(num_cov_par_hom);
		re_model_hom->FindInitCovPar(y_data, fixed_effects, init_cov_pars_hom.data());// only the first block of 'fixed_effects' (the mean) is used
		vec_t coef_hom(std::max(num_covariates_hom, 0));
		int num_it_hom = 0;
		re_model_hom->OptimLinRegrCoefCovPar(y_data,
			covariate_data_hom,
			num_covariates_hom,
			cov_pars_hom.data(),
			covariate_data_hom == nullptr ? nullptr : coef_hom.data(),
			num_it_hom,
			init_cov_pars_hom.data(),
			nullptr,
			fixed_effects,
			/*learn_covariance_parameters = */ true,
			/*called_in_GPBoost_algorithm = */ false,
			/*reuse_learning_rates_from_previous_call = */ false,
			/*only_intercept_for_GPBoost_algo = */ false,
			/*find_learning_rate_for_GPBoost_algo = */ false);
		// The parameters are combined on the original scale: on the transformed scale of a Gaussian likelihood, the
		//	variances are relative to the error variance
		vec_t cov_pars_hom_orig, cov_pars_orig(num_cov_pars_);
		re_model_hom->TransformBackCovPars(cov_pars_hom, cov_pars_hom_orig);
		const int num_par_per_set = num_cov_par_hom - 1;
		double total_var_hom = cov_pars_hom_orig[0];
		for (int ip = 0; ip < num_par_per_set; ++ip) {
			const bool is_marginal_variance = re_model_hom->IsMarginalVarianceParameter(ip + 1);
			cov_pars_orig[ip] = cov_pars_hom_orig[ip + 1];
			cov_pars_orig[num_par_per_set + ip] = is_marginal_variance ? INIT_VAR_LOG_ERROR_VAR_GP_ : cov_pars_hom_orig[ip + 1];
			if (is_marginal_variance) {
				total_var_hom += cov_pars_hom_orig[ip + 1];
			}
		}
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->TransformCovPars(cov_pars_orig, cov_pars_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->TransformCovPars(cov_pars_orig, cov_pars_);
		}
		else {
			re_model_den_->TransformCovPars(cov_pars_orig, cov_pars_);
		}
		error_var_homoscedastic_model_ = cov_pars_hom_orig[0];
		total_var_homoscedastic_model_ = total_var_hom;
		if (covariate_data != nullptr) {
			coef_homoscedastic_model_ = coef_hom;
			intercept_col_homoscedastic_model_ = re_model_hom->has_intercept_ ? re_model_hom->intercept_col_ : -1;
		}
		else {
			coef_homoscedastic_model_.resize(0);
			intercept_col_homoscedastic_model_ = -1;
		}
		return true;
	}

	bool REModel::InitCoefFromHomoscedasticModel(const double* covariate_data,
		int num_covariates,
		const double* fixed_effects) {
		if (!gp_args_aux_model_ || covariate_data == nullptr || error_var_homoscedastic_model_ <= 0. ||
			(int)coef_homoscedastic_model_.size() != num_covariates || intercept_col_homoscedastic_model_ < 0) {
			return false;
		}
		CHECK(num_sets_fixed_effects_ == 2);
		const double intercept_value = covariate_data[(size_t)intercept_col_homoscedastic_model_ * (size_t)num_data_];// the column is constant
		if (intercept_value == 0.) {
			return false;
		}
		coef_ = vec_t::Zero(num_sets_fixed_effects_ * num_covariates);
		coef_.segment(0, num_covariates) = coef_homoscedastic_model_;
		double mean_fixed_effects_log_var = 0.;
		if (fixed_effects != nullptr) {
			for (data_size_t i = 0; i < num_data_; ++i) {
				mean_fixed_effects_log_var += fixed_effects[i + num_data_];
			}
			mean_fixed_effects_log_var /= num_data_;
		}
		const double init_error_var = std::max(error_var_homoscedastic_model_, MIN_SHARE_INIT_ERROR_VAR_ * total_var_homoscedastic_model_);
		coef_[num_covariates + intercept_col_homoscedastic_model_] =
			(std::log(init_error_var) - mean_fixed_effects_log_var) / intercept_value;
		return true;
	}

	bool REModel::AuxParsHaveBeenSetOrEstimated() const {
		bool aux_pars_estimated;
		if (matrix_format_ == "sp_mat_t") {
			aux_pars_estimated = re_model_sp_->AuxParsHaveBeenSetOrEstimated();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			aux_pars_estimated = re_model_sp_rm_->AuxParsHaveBeenSetOrEstimated();
		}
		else {
			aux_pars_estimated = re_model_den_->AuxParsHaveBeenSetOrEstimated();
		}
		return aux_pars_estimated;
	}

	int REModel::NumAuxPars() const {
		int num_aux_pars;
		if (matrix_format_ == "sp_mat_t") {
			num_aux_pars = re_model_sp_->NumAuxPars();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			num_aux_pars = re_model_sp_rm_->NumAuxPars();
		}
		else {
			num_aux_pars = re_model_den_->NumAuxPars();
		}
		return num_aux_pars;
	}

	void REModel::GetAuxPars(double* aux_pars,
		string_t& name,
		bool calc_std_dev) {//only for exporting -> thus aux_pars on original scale
		const double* aux_pars_temp;
		int num_aux_pars = NumAuxPars();
		if (matrix_format_ == "sp_mat_t") {
			aux_pars_temp = re_model_sp_->GetAuxPars();
			re_model_sp_->BackTransformAuxPars(aux_pars_temp, aux_pars);
			re_model_sp_->WarnIfTweediePowerAtBoundary();
			re_model_sp_->GetNamesAuxPars(name);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			aux_pars_temp = re_model_sp_rm_->GetAuxPars();
			re_model_sp_rm_->BackTransformAuxPars(aux_pars_temp, aux_pars);
			re_model_sp_rm_->WarnIfTweediePowerAtBoundary();
			re_model_sp_rm_->GetNamesAuxPars(name);
		}
		else {
			aux_pars_temp = re_model_den_->GetAuxPars();
			re_model_den_->BackTransformAuxPars(aux_pars_temp, aux_pars);
			re_model_den_->WarnIfTweediePowerAtBoundary();
			re_model_den_->GetNamesAuxPars(name);
		}
		if (calc_std_dev) {
			if (!std_dev_aux_pars_calculated_) {
				CheckStandardErrorsCanBeCalculated();
				std_dev_aux_pars_ = vec_t(num_aux_pars);
				if (matrix_format_ == "sp_mat_t") {
					re_model_sp_->CalculateStandardErrorsAuxPars(cov_pars_.data(), std_dev_aux_pars_.data());
				}
				else if (matrix_format_ == "sp_mat_rm_t") {
					re_model_sp_rm_->CalculateStandardErrorsAuxPars(cov_pars_.data(), std_dev_aux_pars_.data());
				}
				else {
					re_model_den_->CalculateStandardErrorsAuxPars(cov_pars_.data(), std_dev_aux_pars_.data());
				}
				std_dev_aux_pars_calculated_ = true;
			}
			else {
				CHECK((int)std_dev_aux_pars_.size() == num_aux_pars);
			}
			for (int j = 0; j < num_aux_pars; ++j) {
				aux_pars[j + num_aux_pars] = std_dev_aux_pars_[j];
			}
		}
	}

	void REModel::SetAuxPars(const double* aux_pars) {
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetAuxPars(aux_pars);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetAuxPars(aux_pars);
		}
		else {
			re_model_den_->SetAuxPars(aux_pars);
		}
		std_dev_aux_pars_calculated_ = false;
	}

	void REModel::GetInitAuxPars(double* aux_pars) const {
		vec_t init_cov_pars_orig(num_cov_pars_);
		if (init_aux_pars_given_) {
			for (int j = 0; j < NumAuxPars(); ++j) {
				aux_pars[j] = init_aux_pars_[j];
			}
		}
		else {
			for (int j = 0; j < NumAuxPars(); ++j) {
				aux_pars[j] = -1.;
			}
		}
	}

	void REModel::SetAuxParsOriginalScale(const double* aux_pars) {
		vec_t aux_pars_trans(NumAuxPars());
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->TransformAuxPars(aux_pars, aux_pars_trans.data());
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->TransformAuxPars(aux_pars, aux_pars_trans.data());
		}
		else {
			re_model_den_->TransformAuxPars(aux_pars, aux_pars_trans.data());
		}
		SetAuxPars(aux_pars_trans.data());
	}

	const double* REModel::GetAuxParsInternalScale() {
		if (matrix_format_ == "sp_mat_t") {
			return re_model_sp_->GetAuxPars();
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return re_model_sp_rm_->GetAuxPars();
		}
		else {
			return re_model_den_->GetAuxPars();
		}
	}

	std::vector<double> REModel::GetCovAuxPars() {
		std::vector<double> pars;
		if (!cov_pars_initialized_ || (int)cov_pars_.size() != num_cov_pars_) {
			return pars;
		}
		pars.assign(cov_pars_.data(), cov_pars_.data() + num_cov_pars_);
		const int num_aux_pars = NumAuxPars();
		if (num_aux_pars > 0) {
			const double* aux_pars = GetAuxParsInternalScale();
			pars.insert(pars.end(), aux_pars, aux_pars + num_aux_pars);
		}
		return pars;
	}

	void REModel::SetCovAuxPars(const std::vector<double>& pars) {
		if (pars.empty()) {
			return;
		}
		const int num_aux_pars = NumAuxPars();
		CHECK((int)pars.size() == num_cov_pars_ + num_aux_pars);
		cov_pars_ = Eigen::Map<const vec_t>(pars.data(), num_cov_pars_);
		if (num_aux_pars > 0) {
			SetAuxPars(pars.data() + num_cov_pars_);
		}
		covariance_matrix_has_been_factorized_ = false;
		std_dev_cov_pars_calculated_ = false;
		boosting_state_is_current_ = false;
	}

	bool REModel::BoostingStateIsCurrent() const {
		return boosting_state_is_current_;
	}

	int REModel::MaxIter() const {
		if (matrix_format_ == "sp_mat_t") {
			return re_model_sp_->max_iter_;
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return re_model_sp_rm_->max_iter_;
		}
		return re_model_den_->max_iter_;
	}

	void REModel::RestoreAuxParsBeforeEvaluation() {
		if (!aux_pars_changed_by_evaluation_) {
			return;
		}
		aux_pars_changed_by_evaluation_ = false;
		SetAuxPars(aux_pars_before_evaluation_.data());
		if (matrix_format_ == "sp_mat_t") {
			re_model_sp_->SetAuxParsHaveBeenSet(aux_pars_have_been_set_before_evaluation_);
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			re_model_sp_rm_->SetAuxParsHaveBeenSet(aux_pars_have_been_set_before_evaluation_);
		}
		else {
			re_model_den_->SetAuxParsHaveBeenSet(aux_pars_have_been_set_before_evaluation_);
		}
	}

	/*!
	* \brief Calculate test log-likelihood using adaptive GH quadrature
	* \param y_test Test response variable
	* \param pred_mean Predictive means of the location parameter blocks (num_data x number of sets of fixed effects, column-major)
	* \param pred_var Predictive variances of the location parameter blocks (num_data x number of sets of fixed effects, column-major)
	* \param num_data Number of data points
	*/
	double REModel::TestNegLogLikelihoodAdaptiveGHQuadrature(const label_t* y_test,
		const double* pred_mean,
		const double* pred_var,
		const data_size_t num_data) {
		ParallelThreadsScope threads_scope(NumParallelThreadsOfOperations());//see the comment in the definition of 'ParallelThreadsScope' in utils.h
		if (GetLikelihood() == "gaussian") {
			double aux_par = 1. / (std::sqrt(cov_pars_[0]));
			SetAuxPars(&aux_par);
		}
		if (matrix_format_ == "sp_mat_t") {
			return(re_model_sp_->TestNegLogLikelihoodAdaptiveGHQuadrature(y_test, pred_mean, pred_var, num_data));
		}
		else if (matrix_format_ == "sp_mat_rm_t") {
			return(re_model_sp_rm_->TestNegLogLikelihoodAdaptiveGHQuadrature(y_test, pred_mean, pred_var, num_data));
		}
		else {
			return(re_model_den_->TestNegLogLikelihoodAdaptiveGHQuadrature(y_test, pred_mean, pred_var, num_data));
		}
	}

}  // namespace GPBoost
