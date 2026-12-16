if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){
  
  context("GPModel_grouped_random_effects")
  
  TOLERANCE_STRICT <- 1E-6
  TOLERANCE_MEDIUM <- 1E-3
  TOLERANCE_LOOSE <- 1E-2
  TOL_VERY_LOOSE <- 1E-1
  DEFAULT_OPTIM_PARAMS <- list(optimizer_cov = "gradient_descent",
                               lr_cov = 0.1, use_nesterov_acc = TRUE,
                               acc_rate_cov = 0.5, delta_rel_conv = 1E-6,
                               optimizer_coef = "gradient_descent", lr_coef = 0.1,
                               convergence_criterion = "relative_change_in_log_likelihood",
                               init_coef_aux_pars_from_iid_model = FALSE)
  
  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 134456 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (8121 * sim[i-1] + 28411) %% mod_lcg
    return(sim / mod_lcg)
  }
  
  # Create data
  n <- 1000 # number of samples
  # First grouped random effects model
  m <- 100 # number of categories / levels for grouping variable
  group <- rep(1,n) # grouping variable
  for(i in 1:m) group[((i-1)*n/m+1):(i*n/m)] <- i
  Z1 <- model.matrix(rep(1,n) ~ factor(group) - 1)
  b1 <- qnorm(sim_rand_unif(n=m, init_c=0.546))
  # Second random effects
  n_gr <- n/20 # number of groups
  group2 <- rep(1,n) # grouping variable
  for(i in 1:(n/n_gr)) group2[(1:n_gr)+n_gr*(i-1)] <- 1:n_gr
  Z2 <- model.matrix(rep(1,n)~factor(group2)-1)
  b2 <- qnorm(sim_rand_unif(n=length(unique(group2)), init_c=0.46))
  # Random slope / coefficient
  x <- cos((1:n-n/2)^2*5.5*pi/n) # covariate data for random slope
  Z3 <- diag(x) %*% Z1
  b3 <- qnorm(sim_rand_unif(n=m, init_c=0.69))
  # Error term
  xi <- sqrt(0.5) * qnorm(sim_rand_unif(n=n, init_c=0.1))
  # Data for linear mixed effects model
  X <- cbind(rep(1,n),sin((1:n-n/2)^2*2*pi/n)) # design matrix / covariate data for fixed effect
  beta <- c(2,2) # regression coefficients
  # cluster_ids 
  cluster_ids <- c(rep(1,0.4*n),rep(2,0.6*n))
  
  test_that("single level grouped random effects model ", {
    
    y <- as.vector(Z1 %*% b1) + xi
    # Estimation using Fisher scoring
    gp_model <- GPModel(group_data = group)
    fit(gp_model, y = y, params = list(optimizer_cov = "fisher_scoring",
                                       convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    cov_pars <- c(0.49348532, 0.02326312, 1.22299521, 0.17995161)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_equal(dim(gp_model$get_cov_pars(std_err = TRUE))[2], 2)
    expect_equal(dim(gp_model$get_cov_pars(std_err = TRUE))[1], 2)
    expect_equal(gp_model$get_num_optim_iter(), 5)
    # with weights
    weights <- rep(1.000000001, length(y))
    gp_model_w <- GPModel(group_data = group, weights=weights)
    fit(gp_model_w, y = y, params = list(optimizer_cov = "fisher_scoring",
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model_w$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_equal(gp_model_w$get_num_optim_iter(), 5)
    # Can switch between likelihoods
    gp_model <- GPModel(group_data = group)
    gp_model$set_likelihood("gamma")
    gp_model$set_likelihood("gaussian")
    fit(gp_model, y = y, params = list( optimizer_cov = "fisher_scoring",
                                        convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    # Using gradient descent instead of Fisher scoring
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "gradient_descent",
                                         lr_cov = 0.1, use_nesterov_acc = FALSE, maxit = 1000,
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    cov_pars_est <- as.vector(gp_model$get_cov_pars())
    expect_lt(sum(abs(cov_pars_est-cov_pars[c(1,3)])),1E-5)
    expect_equal(class(cov_pars_est), "numeric")
    expect_equal(length(cov_pars_est), 2)
    # Using gradient descent with Nesterov acceleration
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "gradient_descent",
                                         lr_cov = 0.2, use_nesterov_acc = TRUE,
                                         acc_rate_cov = 0.1, maxit = 1000,
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars[c(1,3)])),1E-5)
    # Using gradient descent and a too large learning rate
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "gradient_descent",
                                         lr_cov = 10, use_nesterov_acc = FALSE,
                                         maxit = 1000, convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars[c(1,3)])),TOLERANCE_STRICT)
    # Different termination criterion
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "fisher_scoring", 
                                         convergence_criterion = "relative_change_in_log_likelihood", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    # Nelder-Mead
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "nelder_mead",  delta_rel_conv=1e-6, init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 12)
    # Adam
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "adam", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 275)
    # fix some covariance parameters
    params_loc <- list(optimizer_cov = "lbfgs", 
                       estimate_cov_par_index = c(1,0), init_cov_pars=c(0.23, 0.45), init_coef_aux_pars_from_iid_model = FALSE)
    gp_model_fix <- fitGPModel(group_data = group, y = y, params = params_loc)
    nll_opt_fix <- 1258.861408
    # Parameters that are not estimated have no standard errors (NaN)
    cov_pars_fix <- c(0.50213129528, 0.023657455944, 0.45000000000, NaN)
    cov_pars_est <- as.vector(gp_model_fix$get_cov_pars(std_err = TRUE))
    expect_equal(is.nan(cov_pars_est), is.nan(cov_pars_fix))
    expect_lt(sum(abs(cov_pars_est-cov_pars_fix), na.rm = TRUE),TOLERANCE_STRICT)
    expect_lt(sum(abs(gp_model_fix$get_cov_pars(std_err = TRUE)[1,2]-params_loc$init_cov_pars[2])),TOLERANCE_STRICT)
    expect_lt(abs(gp_model_fix$get_current_neg_log_likelihood()-nll_opt_fix), TOLERANCE_STRICT)
    
    # Evaluation of likelihood
    ll <- gp_model$neg_log_likelihood(y=y,cov_pars=gp_model$get_cov_pars())
    expect_lt(abs(ll-(1228.293)),1E-2)
    
    # Prediction 
    gp_model <- GPModel(group_data = group)
    group_test <- c(1,2,m+1)
    expect_error(predict(gp_model, y=y, cov_pars = c(0.5,1.5)))# group data not provided
    pred <- predict(gp_model, y=y, group_data_pred = group_test,
                    cov_pars = c(0.5,1.5), predict_cov_mat = TRUE)
    expected_mu <- c(-0.1553877, -0.3945731, 0)
    expected_cov <- c(0.5483871, 0.0000000, 0.0000000, 0.0000000,
                      0.5483871, 0.0000000, 0.0000000, 0.0000000, 2)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    # Predict variances
    pred <- predict(gp_model, y=y, group_data_pred = group_test,
                    cov_pars = c(0.5,1.5), predict_var = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    
    # Prediction from fitted model
    gp_model <- fitGPModel(group_data = group, y = y,
                           params = list(optimizer_cov = "fisher_scoring",
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    group_test <- c(1,2,m+1)
    pred <- predict(gp_model, group_data_pred = group_test, predict_cov_mat = TRUE)
    expected_mu <- c(-0.1543396, -0.3919117, 0.0000000)
    expected_cov <- c(0.5409198 , 0.0000000000, 0.0000000000, 0.0000000000,
                      0.5409198 , 0.0000000000, 0.0000000000, 0.0000000000, 1.7164805)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    ## Cannot provide X for prediction when not provided for estimation
    expect_error(pred <- predict(gp_model, group_data_pred = group_test, X = group_test))
    
    # Predict training data random effects
    gp_model <- fitGPModel(group_data = group, y = y)
    all_training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    first_occurences <- match(unique(group), group)
    training_data_random_effects <- all_training_data_random_effects[first_occurences,] 
    group_unique <- unique(group)
    pred_random_effects <- predict(gp_model, group_data_pred = group_unique, 
                                   predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(training_data_random_effects[,1] - pred_random_effects$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(training_data_random_effects[,2] - pred_random_effects$var)),TOLERANCE_STRICT)
    
    # Evaluate negative log-likelihood
    nll <- gp_model$neg_log_likelihood(cov_pars=c(0.1,1), y=y)
    expect_lt(abs(nll-2282.073),1E-2)
    nll <- gpboost::neg_log_likelihood(gp_model, cov_pars=c(0.1,1), y=y)
    expect_lt(abs(nll-2282.073),1E-2)
    fixed_effects <- rep(1.000000001, length(y))
    nll1 <- gpboost::neg_log_likelihood(gp_model, cov_pars=c(0.1,1), y=(y-fixed_effects))
    nll2 <- gpboost::neg_log_likelihood(gp_model, cov_pars=c(0.1,1), y=y, fixed_effects=fixed_effects)
    expect_lt(abs(nll1-nll2),1E-6)
    
    # Do optimization using optim and e.g. Nelder-Mead
    gp_model <- GPModel(group_data = group)
    opt <- optim(par=c(1,1), fn=gp_model$neg_log_likelihood, y=y, method="Nelder-Mead")
    expect_lt(sum(abs(opt$par-cov_pars[c(1,3)])),TOLERANCE_MEDIUM)
    expect_lt(abs(opt$value-(1228.293)),1E-2)
    expect_equal(as.integer(opt$counts[1]), 49)
    
    # Use non-ordered grouping data
    set.seed(1)
    shuffle_ind <- sample.int(n=n,size=n,replace=FALSE)
    gp_model <- GPModel(group_data = group[shuffle_ind])
    fit(gp_model, y = y[shuffle_ind], params = list(optimizer_cov = "fisher_scoring", 
                                                    convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    
    # Inf in response variable data gives error
    y_Inf <- y
    y_Inf[1] = -Inf
    expect_error(gp_model <- fitGPModel(group_data = group, y = y_Inf))
    
    # With offset
    offset <- 20 * sim_rand_unif(n=n, init_c=0.354)
    y_o <- y + offset
    cov_pars_pred = c(0.5,1.5)
    gp_model_no_offset <- fitGPModel(group_data = group,
                                     y = y,  params = DEFAULT_OPTIM_PARAMS)
    pred_no_offset <- predict(gp_model_no_offset, group_data_pred = group_test,
                              cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    gp_model <- fitGPModel(group_data = group, y = y_o, offset = offset,
                           params = DEFAULT_OPTIM_PARAMS)
    pred <- predict(gp_model, group_data_pred = group_test, offset = offset,
                    cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    pred_offset_not_provided <- predict(gp_model, group_data_pred = group_test,
                                        cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-as.vector(gp_model_no_offset$get_cov_pars()))),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), gp_model_no_offset$get_num_optim_iter())
    expect_lt(sum(abs(pred$mu-pred_no_offset$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_no_offset$cov))),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred$mu-pred_offset_not_provided$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_offset_not_provided$cov))),TOLERANCE_STRICT)
    # Saving model to file and not providing offset for prediction
    cov_pars_before_save <- as.vector(gp_model$get_cov_pars(std_err = TRUE))
    filename <- tempfile(fileext = ".json")
    saveGPModel(gp_model, filename = filename)
    rm(gp_model)
    gp_model_loaded <- loadGPModel(filename = filename)
    pred_loaded <- predict(gp_model_loaded, group_data_pred = group_test,
                           cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    expect_lt(sum(abs(pred$mu-pred_loaded$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_loaded$cov))),TOLERANCE_STRICT)
    expect_lt(sum(abs(cov_pars_before_save - as.vector(gp_model_loaded$get_cov_pars(std_err = TRUE)))),TOLERANCE_STRICT)
    # with lbfgs and offset
    params = DEFAULT_OPTIM_PARAMS
    params$optimizer_cov = "lbfgs"
    gp_model_no_offset <- fitGPModel(group_data = group, y = y,  params = params)
    pred_no_offset <- predict(gp_model_no_offset, group_data_pred = group_test,
                              cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    gp_model <- fitGPModel(group_data = group, y = y_o, offset = offset, params = params)
    pred <- predict(gp_model,group_data_pred = group_test, offset = offset,
                    cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-as.vector(gp_model_no_offset$get_cov_pars()))),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), gp_model_no_offset$get_num_optim_iter())
    expect_lt(sum(abs(pred$mu-pred_no_offset$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_no_offset$cov))),TOLERANCE_STRICT)
    # A fit without an offset replaces the offset of a previous fit. The predictions used the previous offset.
    #   The fit starts at the previous estimates, so 'lbfgs' stops after its first iteration with a warning
    capture.output(fit(gp_model, y = y, params = params), file='NUL')
    pred <- predict(gp_model, group_data_pred = group_test, cov_pars = cov_pars_pred, predict_cov_mat = TRUE)
    expect_lt(sum(abs(pred$mu-pred_no_offset$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_no_offset$cov))),TOLERANCE_STRICT)
    expect_false(gp_model$model_to_list()$has_offset)
  })
  
  test_that("Predictive covariance matrices of a single grouped random effect with repeated groups and weights ", {

    # Prediction points in the same group share the random effect but not the error term, and the weights enter the
    #   posterior variances of the random effects. Latent and response covariance matrices for groups of the training
    #   data, repeated groups and a new group are compared with the exact values
    group_sg <- c(1, 1, 1, 2, 2, 2, 3, 3)
    weights_sg <- c(0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1, 1)
    y_sg <- qnorm(sim_rand_unif(n = length(group_sg), init_c = 0.83))
    cov_pars_sg <- c(0.7, 1.3)
    group_pred_sg <- c(1, 1, 2, 4, 4, 3)
    Z_sg <- model.matrix(~ factor(group_sg, levels = 1:4) - 1)
    Z_pred_sg <- model.matrix(~ factor(group_pred_sg, levels = 1:4) - 1)
    for (weighted in c(FALSE, TRUE)) {
      w_sg <- if (weighted) weights_sg else rep(1, length(group_sg))
      Psi_sg <- cov_pars_sg[2] * tcrossprod(Z_sg) + cov_pars_sg[1] * diag(1 / w_sg)
      cross_cov_sg <- cov_pars_sg[2] * Z_pred_sg %*% t(Z_sg)
      mu_exact_sg <- as.vector(cross_cov_sg %*% solve(Psi_sg, y_sg))
      cov_exact_sg <- cov_pars_sg[2] * tcrossprod(Z_pred_sg) - cross_cov_sg %*% solve(Psi_sg, t(cross_cov_sg))
      if (weighted) {
        gp_model_sg <- GPModel(group_data = group_sg, weights = weights_sg)
      } else {
        gp_model_sg <- GPModel(group_data = group_sg)
      }
      for (predict_response in c(FALSE, TRUE)) {
        label_sg <- paste0("(weighted = ", weighted, ", predict_response = ", predict_response, ")")
        cov_exact_response_sg <- cov_exact_sg
        if (predict_response) {
          cov_exact_response_sg <- cov_exact_sg + cov_pars_sg[1] * diag(length(group_pred_sg))
        }
        pred_sg <- predict(gp_model_sg, y = y_sg, group_data_pred = group_pred_sg, cov_pars = cov_pars_sg,
                           predict_cov_mat = TRUE, predict_response = predict_response)
        expect_lt(max(abs(pred_sg$mu - mu_exact_sg)), TOLERANCE_STRICT, label = paste("predictive mean", label_sg))
        expect_lt(max(abs(as.vector(pred_sg$cov) - as.vector(cov_exact_response_sg))), TOLERANCE_STRICT,
                  label = paste("predictive covariance matrix", label_sg))
        pred_var_sg <- predict(gp_model_sg, y = y_sg, group_data_pred = group_pred_sg, cov_pars = cov_pars_sg,
                               predict_var = TRUE, predict_response = predict_response)
        expect_lt(max(abs(pred_var_sg$var - diag(cov_exact_response_sg))), TOLERANCE_STRICT,
                  label = paste("predictive variances", label_sg))
      }
    }

  })

  test_that("Gaussian sample weights work for a single grouped random effect ", {
    
    group_w <- c(1, 1, 1, 2, 2, 3, 3, 3)
    y_w <- c(0.25, -0.40, 1.20, 0.75, -0.15, 1.45, 0.05, -0.70)
    weights_w <- c(1.0, 2.0, 3.0, 1.5, 0.7, 2.2, 1.3, 0.8)
    cov_pars_w <- c(0.6, 1.4)
    
    capture.output( gp_model_w <- GPModel(group_data = group_w, weights = weights_w) , file='NUL')
    nll_w <- gp_model_w$neg_log_likelihood(cov_pars = cov_pars_w, y = y_w)
    
    Z_w <- model.matrix(rep(1, length(group_w)) ~ factor(group_w) - 1)
    Sigma_w <- cov_pars_w[2] * tcrossprod(Z_w) + cov_pars_w[1] * diag(1 / weights_w)
    chol_Sigma_w <- chol(Sigma_w)
    nll_w_manual <- 0.5 * drop(crossprod(y_w, solve(Sigma_w, y_w))) +
      sum(log(diag(chol_Sigma_w))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(nll_w - nll_w_manual), TOLERANCE_STRICT)
    
    fixed_effects_w <- c(0.10, -0.20, 0.35, 0.50, -0.15, 0.25, 0.05, -0.30)
    nll_w_offset <- gp_model_w$neg_log_likelihood(cov_pars = cov_pars_w, y = y_w,
                                                  fixed_effects = fixed_effects_w)
    resid_w <- y_w - fixed_effects_w
    nll_w_offset_manual <- 0.5 * drop(crossprod(resid_w, solve(Sigma_w, resid_w))) +
      sum(log(diag(chol_Sigma_w))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(nll_w_offset - nll_w_offset_manual), TOLERANCE_STRICT)
    
    capture.output( gp_model_w_fit <- fitGPModel(group_data = group_w, y = y_w, weights = weights_w,
                                                 params = list(optimizer_cov = "lbfgs", init_coef_aux_pars_from_iid_model = FALSE)) , file='NUL')
    cov_pars_fit <- as.vector(gp_model_w_fit$get_cov_pars())
    cov_pars <- c(1.28736320, 0.02259642)
    expect_lt(sum(abs(cov_pars_fit-cov_pars)),TOLERANCE_STRICT)
    Sigma_fit <- cov_pars_fit[2] * tcrossprod(Z_w) + cov_pars_fit[1] * diag(1 / weights_w)
    chol_Sigma_fit <- chol(Sigma_fit)
    nll_fit_manual <- 0.5 * drop(crossprod(y_w, solve(Sigma_fit, y_w))) +
      sum(log(diag(chol_Sigma_fit))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(gp_model_w_fit$get_current_neg_log_likelihood() - nll_fit_manual), TOLERANCE_STRICT)
    
    X_w <- cbind(1, c(-1.0, -0.5, 0.2, 0.7, 1.1, -0.2, 0.4, 1.3))
    capture.output( gp_model_w_fit_X <- fitGPModel(group_data = group_w, y = y_w, X = X_w,
                                                   weights = weights_w,
                                                   params = list(optimizer_cov = "lbfgs",
                                                                 optimizer_coef = "wls", init_coef_aux_pars_from_iid_model = FALSE)) , file='NUL')
    cov_pars_fit_X <- as.vector(gp_model_w_fit_X$get_cov_pars())
    beta_fit_X <- as.vector(gp_model_w_fit_X$get_coef())
    cov_pars <- c(8.544966e-01, 1.239567e-06)
    coef <- c(0.5578933, -0.1354964)
    expect_lt(sum(abs(cov_pars_fit_X-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(beta_fit_X-coef)),TOLERANCE_STRICT)
    Sigma_fit_X <- cov_pars_fit_X[2] * tcrossprod(Z_w) + cov_pars_fit_X[1] * diag(1 / weights_w)
    Sigma_fit_X_inv_y <- solve(Sigma_fit_X, y_w)
    Sigma_fit_X_inv_X <- solve(Sigma_fit_X, X_w)
    beta_manual_X <- solve(t(X_w) %*% Sigma_fit_X_inv_X,
                           t(X_w) %*% Sigma_fit_X_inv_y)
    expect_lt(sum(abs(beta_fit_X - beta_manual_X)), TOLERANCE_STRICT)
    resid_fit_X <- y_w - X_w %*% beta_fit_X
    chol_Sigma_fit_X <- chol(Sigma_fit_X)
    nll_fit_X_manual <- 0.5 * drop(crossprod(resid_fit_X, solve(Sigma_fit_X, resid_fit_X))) +
      sum(log(diag(chol_Sigma_fit_X))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(gp_model_w_fit_X$get_current_neg_log_likelihood() - nll_fit_X_manual), TOLERANCE_STRICT)
    
    group_pred_w <- c(1, 2, 4)
    X_pred_w <- cbind(1, c(-0.25, 0.4, 0.9))
    pred_w <- predict(gp_model_w_fit_X, group_data_pred = group_pred_w, X_pred = X_pred_w,
                      predict_cov_mat = TRUE)
    Z_pred_w <- model.matrix(rep(1, length(group_pred_w)) ~
                               factor(group_pred_w, levels = c(sort(unique(group_w)), 4)) - 1)
    Z_obs_for_pred_w <- model.matrix(rep(1, length(group_w)) ~
                                       factor(group_w, levels = c(sort(unique(group_w)), 4)) - 1)
    cross_cov_w <- cov_pars_fit_X[2] * Z_pred_w %*% t(Z_obs_for_pred_w)
    pred_mean_manual_w <- as.vector(X_pred_w %*% beta_fit_X +
                                      cross_cov_w %*% solve(Sigma_fit_X, resid_fit_X))
    pred_cov_manual_w <- cov_pars_fit_X[2] * tcrossprod(Z_pred_w) +
      cov_pars_fit_X[1] * diag(length(group_pred_w)) -
      cross_cov_w %*% solve(Sigma_fit_X, t(cross_cov_w))
    expect_lt(sum(abs(pred_w$mu - pred_mean_manual_w)), TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred_w$cov) - as.vector(pred_cov_manual_w))), TOLERANCE_STRICT)
    
    pred_var_w <- predict(gp_model_w_fit_X, group_data_pred = group_pred_w, X_pred = X_pred_w,
                          predict_var = TRUE)
    expect_lt(sum(abs(pred_var_w$mu - pred_mean_manual_w)), TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred_var_w$var) - diag(pred_cov_manual_w))), TOLERANCE_STRICT)
    expect_error(predict(gp_model_w_fit_X, group_data_pred = group_pred_w))
    
    expect_error(GPModel(group_data = group_w, weights = c(weights_w[-1], 0)),
                 "strictly positive")
  })
  
  test_that("Gaussian sample weights work for multilevel grouped random effects ", {
    
    group1_w <- c(1, 1, 1, 2, 2, 3, 3, 3)
    group2_w <- c(1, 2, 1, 2, 3, 1, 3, 2)
    group_data_w <- cbind(group1_w, group2_w)
    y_w <- c(0.25, -0.40, 1.20, 0.75, -0.15, 1.45, 0.05, -0.70)
    weights_w <- c(1.0, 2.0, 3.0, 1.5, 0.7, 2.2, 1.3, 0.8)
    cov_pars_w <- c(0.6, 1.4, 0.35)
    
    capture.output( gp_model_w <- GPModel(group_data = group_data_w, weights = weights_w,
                                          matrix_inversion_method = "cholesky") , file='NUL')
    nll_w <- gp_model_w$neg_log_likelihood(cov_pars = cov_pars_w, y = y_w)
    
    Z1_w <- model.matrix(rep(1, length(group1_w)) ~ factor(group1_w) - 1)
    Z2_w <- model.matrix(rep(1, length(group2_w)) ~ factor(group2_w) - 1)
    Sigma_w <- cov_pars_w[2] * tcrossprod(Z1_w) +
      cov_pars_w[3] * tcrossprod(Z2_w) + cov_pars_w[1] * diag(1 / weights_w)
    chol_Sigma_w <- chol(Sigma_w)
    nll_w_manual <- 0.5 * drop(crossprod(y_w, solve(Sigma_w, y_w))) +
      sum(log(diag(chol_Sigma_w))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(nll_w - nll_w_manual), TOLERANCE_STRICT)
    
    group_pred_w <- cbind(c(1, 2, 4), c(1, 3, 2))
    pred_w <- predict(gp_model_w, y = y_w, group_data_pred = group_pred_w,
                      cov_pars = cov_pars_w, predict_cov_mat = TRUE)
    Z1_pred_w <- model.matrix(rep(1, nrow(group_pred_w)) ~
                                factor(group_pred_w[, 1], levels = c(sort(unique(group1_w)), 4)) - 1)
    Z1_obs_w <- model.matrix(rep(1, length(group1_w)) ~
                               factor(group1_w, levels = c(sort(unique(group1_w)), 4)) - 1)
    Z2_pred_w <- model.matrix(rep(1, nrow(group_pred_w)) ~
                                factor(group_pred_w[, 2], levels = sort(unique(group2_w))) - 1)
    Z2_obs_w <- model.matrix(rep(1, length(group2_w)) ~
                               factor(group2_w, levels = sort(unique(group2_w))) - 1)
    cross_cov_w <- cov_pars_w[2] * Z1_pred_w %*% t(Z1_obs_w) +
      cov_pars_w[3] * Z2_pred_w %*% t(Z2_obs_w)
    pred_mean_manual_w <- as.vector(cross_cov_w %*% solve(Sigma_w, y_w))
    pred_cov_manual_w <- cov_pars_w[2] * tcrossprod(Z1_pred_w) +
      cov_pars_w[3] * tcrossprod(Z2_pred_w) + cov_pars_w[1] * diag(nrow(group_pred_w)) -
      cross_cov_w %*% solve(Sigma_w, t(cross_cov_w))
    expect_lt(sum(abs(pred_w$mu - pred_mean_manual_w)), TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred_w$cov) - as.vector(pred_cov_manual_w))), TOLERANCE_STRICT)
    # The iterative methods simulate the predictive covariance matrix with random vectors whose covariance matrix
    #   is Sigma^-1 + Z^T W Z. The simulation error of the entries is about 0.006 here
    capture.output( gp_model_w_it_pred <- GPModel(group_data = group_data_w, weights = weights_w,
                                                  matrix_inversion_method = "iterative") , file='NUL')
    gp_model_w_it_pred$set_prediction_data(nsim_var_pred = 20000)
    pred_w_it <- predict(gp_model_w_it_pred, y = y_w, group_data_pred = group_pred_w,
                         cov_pars = cov_pars_w, predict_cov_mat = TRUE)
    expect_lt(max(abs(pred_w_it$mu - pred_mean_manual_w)), TOLERANCE_LOOSE)
    expect_lt(max(abs(as.vector(pred_w_it$cov) - as.vector(pred_cov_manual_w))), 0.02)

    capture.output( gp_model_w_it <- GPModel(group_data = group_data_w, weights = weights_w,
                                             matrix_inversion_method = "iterative") , file='NUL')
    gp_model_w_it$set_optim_params(params = list(num_rand_vec_trace = 500,
                                                 cg_delta_conv = 1E-8,
                                                 cg_max_num_it = 1000,
                                                 cg_max_num_it_tridiag = 1000, init_coef_aux_pars_from_iid_model = FALSE))
    nll_w_it <- gp_model_w_it$neg_log_likelihood(cov_pars = cov_pars_w, y = y_w)
    # The iterative method estimates the log-determinant stochastically. The tolerances below are
    #   deliberately not relaxed on other platforms: they have to stay well below the term that this
    #   checks for, the log-determinant of the weights, which is -0.5 * sum(log(weights_w)) = -1.33 here
    expect_lt(abs(nll_w_it - nll_w_manual), 0.05)
    
    capture.output( gp_model_w_fit_it <- fitGPModel(group_data = group_data_w, y = y_w,
                                                    weights = weights_w,
                                                    matrix_inversion_method = "iterative",
                                                    params = list(optimizer_cov = "fisher_scoring",
                                                                  maxit = 1,
                                                                  num_rand_vec_trace = 500,
                                                                  cg_delta_conv = 1E-8,
                                                                  cg_max_num_it = 1000,
                                                                  cg_max_num_it_tridiag = 1000, init_coef_aux_pars_from_iid_model = FALSE)) , file='NUL')
    # The parameters after one iteration differ between the two solvers, since the Fisher information of
    #   the iterative method is stochastic, so the fit is compared with the dense calculation at its own
    #   parameters instead of with the fit of the Cholesky solver
    cov_pars_fit_w_it <- as.vector(gp_model_w_fit_it$get_cov_pars())
    Sigma_fit_w_it <- cov_pars_fit_w_it[2] * tcrossprod(Z1_w) +
      cov_pars_fit_w_it[3] * tcrossprod(Z2_w) + cov_pars_fit_w_it[1] * diag(1 / weights_w)
    nll_fit_w_it_manual <- 0.5 * drop(crossprod(y_w, solve(Sigma_fit_w_it, y_w))) +
      sum(log(diag(chol(Sigma_fit_w_it)))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(gp_model_w_fit_it$get_current_neg_log_likelihood() - nll_fit_w_it_manual), 0.05)
    capture.output( gp_model_w_fit_chol <- fitGPModel(group_data = group_data_w, y = y_w,
                                                      weights = weights_w,
                                                      matrix_inversion_method = "cholesky",
                                                      params = list(optimizer_cov = "fisher_scoring",
                                                                    maxit = 1, init_coef_aux_pars_from_iid_model = FALSE)) , file='NUL')
    cov_pars_fit_w <- as.vector(gp_model_w_fit_chol$get_cov_pars())
    Sigma_fit_w <- cov_pars_fit_w[2] * tcrossprod(Z1_w) +
      cov_pars_fit_w[3] * tcrossprod(Z2_w) + cov_pars_fit_w[1] * diag(1 / weights_w)
    nll_fit_w_manual <- 0.5 * drop(crossprod(y_w, solve(Sigma_fit_w, y_w))) +
      sum(log(diag(chol(Sigma_fit_w)))) + length(y_w) / 2 * log(2 * pi)
    expect_lt(abs(gp_model_w_fit_chol$get_current_neg_log_likelihood() - nll_fit_w_manual), TOLERANCE_STRICT)
  })
  
  test_that("linear mixed effects model with grouped random effects ", {
    
    y <- Z1 %*% b1 + X%*%beta + xi
    # Fitting with trace = TRUE works
    expect_error( capture.output( 
      gp_model <- fitGPModel(group_data = group, y = y, X = X,
                             params = list( maxit = 1, trace = TRUE, init_coef_aux_pars_from_iid_model = FALSE))
      , file='NUL'), NA)
    # Fit model
    gp_model <- fitGPModel(group_data = group,
                           y = y, X = X,
                           params = list(optimizer_cov = "fisher_scoring",
                                         optimizer_coef = "wls", 
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    cov_pars <- c(0.49205230, 0.02319557, 1.22064076, 0.17959832)
    coef <- c(2.07499902, 0.11269252, 1.94766255, 0.03382472)
    nll <- 1226.885947
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 6)
    # Prediction
    group_test <- c(1,2,m+1)
    X_test <- cbind(rep(1,3),c(-0.5,0.2,0.4))
    expect_error(predict(gp_model,group_data_pred = group_test))# covariate data not provided
    pred <- predict(gp_model, group_data_pred = group_test,
                    X_pred = X_test, predict_cov_mat = TRUE)
    expected_mu <- c(0.886494, 2.043259, 2.854064)
    expected_cov <- c(0.5393509 , 0.0000000000, 0.0000000000, 0.0000000000,
                      0.5393509 , 0.0000000000, 0.0000000000, 0.0000000000, 1.712693)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    
    # Predict training data random effects
    all_training_data_random_effects <- predict_training_data_random_effects(gp_model)
    first_occurences <- match(unique(group), group)
    training_data_random_effects <- all_training_data_random_effects[first_occurences] 
    group_unique <- unique(group)
    X_zero <- cbind(rep(0,length(group_unique)),rep(0,length(group_unique)))
    pred_random_effects <- predict(gp_model, group_data_pred = group_unique, X_pred = X_zero)
    expect_lt(sum(abs(training_data_random_effects - pred_random_effects$mu)),TOLERANCE_STRICT)
    
    # with weights
    weights <- rep(1.000000001, length(y))
    gp_model <- fitGPModel(group_data = group, y = y, X = X, weights = weights,
                           params = list(optimizer_cov = "fisher_scoring", optimizer_coef = "wls", 
                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 6)
    pred <- predict(gp_model, group_data_pred = group_test,
                    X_pred = X_test, predict_cov_mat = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    
    # Fit model using gradient descent instead of wls for regression coefficients
    gp_model <- fitGPModel(group_data = group,
                           y = y, X = X,
                           params = list(optimizer_cov = "gradient_descent", maxit=1000, 
                                         optimizer_coef = "gradient_descent", lr_coef=1, use_nesterov_acc=TRUE, init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_LOOSE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_LOOSE)
    # Fit model using Nelder-Mead
    gp_model <- fitGPModel(group_data = group,
                           y = y, X = X,
                           params = list(optimizer_cov = "nelder_mead",
                                         optimizer_coef = "nelder_mead", delta_rel_conv=1e-6, init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars[c(1,3)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), 125)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_LOOSE)
    # Fit model using Adam
    gp_model <- fitGPModel(group_data = group,
                           y = y, X = X,
                           params = list(optimizer_cov = "adam", delta_rel_conv=1e-6, init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars[c(1,3)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), 354)
    
    # Fit model using lbfgs
    gp_model <- fitGPModel(group_data = group,
                           y = y, X = X,
                           params = list(optimizer_cov = "lbfgs", optimizer_coef = "lbfgs", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_LOOSE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_LOOSE)
    
    # Initializing coefs from iid model
    gp_model <- fitGPModel(group_data = group, y = y, X = X,
                           params = list(optimizer_cov = "lbfgs", optimizer_coef = "lbfgs",
                                         init_coef_aux_pars_from_iid_model=TRUE, maxit=1000))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_LOOSE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll), TOLERANCE_LOOSE)
    gp_model <- fitGPModel(group_data = group, y = y, X = X,
                           params = list(optimizer_cov = "lbfgs", optimizer_coef = "lbfgs",
                                         init_coef_aux_pars_from_iid_model=TRUE, maxit=0))
    gp_model_iid <- fitGPModel(y = y, X = X)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-gp_model_iid$get_coef(std_err = FALSE))),TOLERANCE_STRICT)
    
    # With offset / fixed_effects
    offset <- 20 * sim_rand_unif(n=n, init_c=0.1354)
    y_o <- y + offset
    group_test <- c(1,2,m+1)
    X_test <- cbind(rep(1,3),c(-0.5,0.2,0.4))
    gp_model_no_offset <- fitGPModel(group_data = group, y = y, X = X, params = DEFAULT_OPTIM_PARAMS)
    pred_no_offset <- predict(gp_model_no_offset, group_data_pred = group_test,
                              X_pred = X_test, predict_cov_mat = TRUE)
    gp_model <- fitGPModel(group_data = group, y = y_o, X = X, 
                           offset = offset, params = DEFAULT_OPTIM_PARAMS)
    pred <- predict(gp_model, group_data_pred = group_test, offset = offset,
                    X_pred = X_test, predict_cov_mat = TRUE)
    pred_offset_not_provided <- predict(gp_model, group_data_pred = group_test, 
                                        X_pred = X_test, predict_cov_mat = TRUE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-as.vector(gp_model_no_offset$get_cov_pars()))),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-as.vector(gp_model_no_offset$get_coef()))),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), gp_model_no_offset$get_num_optim_iter())
    expect_lt(sum(abs(pred$mu-pred_no_offset$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_no_offset$cov))),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred$mu-pred_offset_not_provided$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_offset_not_provided$cov))),TOLERANCE_STRICT)
    # Saving model to file and not providing offset for prediction
    cov_pars_before_save <- as.vector(gp_model$get_cov_pars(std_err = TRUE))
    coef_before_save <- as.vector(gp_model$get_coef(std_err = TRUE))
    filename <- tempfile(fileext = ".json")
    saveGPModel(gp_model, filename = filename)
    rm(gp_model)
    gp_model_loaded <- loadGPModel(filename = filename)
    pred_loaded <- predict(gp_model_loaded, group_data_pred = group_test, 
                           X_pred = X_test, predict_cov_mat = TRUE)
    expect_lt(sum(abs(pred_offset_not_provided$mu-pred_loaded$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred_offset_not_provided$cov)-as.vector(pred_loaded$cov))),TOLERANCE_STRICT)
    expect_lt(sum(abs(cov_pars_before_save - as.vector(gp_model_loaded$get_cov_pars(std_err = TRUE)))),TOLERANCE_STRICT)
    expect_lt(sum(abs(coef_before_save - as.vector(gp_model_loaded$get_coef(std_err = TRUE)))),TOLERANCE_STRICT)
    # with lbfgs and offset
    params = DEFAULT_OPTIM_PARAMS
    params$optimizer_cov = "lbfgs"
    params$optimizer_coef = "wls"
    gp_model_no_offset <- fitGPModel(group_data = group, y = y, X = X, params = params)
    pred_no_offset <- predict(gp_model_no_offset, group_data_pred = group_test,
                              X_pred = X_test, predict_cov_mat = TRUE)
    gp_model <- fitGPModel(group_data = group, y = y_o, X = X, offset = offset, params = params)
    pred <- predict(gp_model, group_data_pred = group_test, offset = offset,
                    X_pred = X_test, predict_cov_mat = TRUE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-as.vector(gp_model_no_offset$get_cov_pars()))),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-as.vector(gp_model_no_offset$get_coef()))),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), gp_model_no_offset$get_num_optim_iter())
    expect_lt(sum(abs(pred$mu-pred_no_offset$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-as.vector(pred_no_offset$cov))),TOLERANCE_STRICT)
    
    # Large data
    n_L <- 1e6 # number of samples
    m_L <- n_L/10 # number of categories / levels for grouping variable
    group_L <- rep(1,n_L) # grouping variable
    for(i in 1:m_L) group_L[((i-1)*n_L/m_L+1):(i*n_L/m_L)] <- i
    keps <- 1E-10
    b1_L <- qnorm(sim_rand_unif(n=m_L, init_c=0.846)*(1-keps) + keps/2)
    X_L <- cbind(rep(1,n_L),sim_rand_unif(n=n_L, init_c=0.341)) # design matrix / covariate data for fixed effect
    beta <- c(2,2) # regression coefficients
    xi_L <- sqrt(0.5) * qnorm(sim_rand_unif(n=m_L, init_c=0.321)*(1-keps) + keps/2)
    y_L <- b1_L[group_L] + X_L%*%beta + xi_L
    # Fit model using gradient descent instead of wls for regression coefficients
    gp_model <- fitGPModel(group_data = group_L,
                           y = y_L, X = X_L, params = DEFAULT_OPTIM_PARAMS)
    cov_pars <- c(0.5004967636668, 0.0007460965241, 0.9983817688906, 0.0046893215444)
    coef <- c(1.995473876130, 0.003484883983, 2.001625713274, 0.002577124175)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_lt(sum(abs(gp_model$get_current_neg_log_likelihood() - 1224957.387)),TOLERANCE_MEDIUM)
    
    gp_model <- fitGPModel(group_data = group_L, y = y_L, X = X_L,
                           params = list(optimizer_cov = "nelder_mead", maxit=1000, delta_rel_conv=1e-6, init_coef_aux_pars_from_iid_model = FALSE))
    cov_pars <- c(0.5004681, 0.9988288)
    coef <- c(2.000747, 1.999343)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-coef)),TOLERANCE_STRICT)
    expect_lt(sum(abs(gp_model$get_current_neg_log_likelihood() - 1224958.6057028)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 152)
    
  })
  
  test_that("Repeated predictions with the same model give the same result ", {

    # The predictive covariance matrix of several grouped random effects is estimated stochastically when
    # the iterative methods are used. The random number generator has to be seeded at every prediction:
    # otherwise a prediction that is repeated with unchanged arguments returns a different covariance matrix
    y_rp <- Z1 %*% b1 + Z2 %*% b2 + xi
    cov_pars_rp <- c(0.5, 1.2, 1.1)
    group_test_rp <- cbind(c(1, 2, 9999), c(1, 3, 9999))
    for (inv_method_rp in c("cholesky", "iterative")) {
      capture.output( gp_model_rp <- GPModel(group_data = cbind(group, group2),
                                             matrix_inversion_method = inv_method_rp), file = 'NUL')
      gp_model_rp$set_optim_params(params = list(num_rand_vec_trace = 100, seed_rand_vec_trace = 1))
      capture.output( pred_rp_1 <- predict(gp_model_rp, y = y_rp, group_data_pred = group_test_rp,
                                           cov_pars = cov_pars_rp, predict_cov_mat = TRUE,
                                           predict_response = FALSE), file = 'NUL')
      capture.output( pred_rp_2 <- predict(gp_model_rp, y = y_rp, group_data_pred = group_test_rp,
                                           cov_pars = cov_pars_rp, predict_cov_mat = TRUE,
                                           predict_response = FALSE), file = 'NUL')
      expect_lt(sum(abs(pred_rp_1$mu - pred_rp_2$mu)), TOLERANCE_STRICT, label = paste0("predictive mean (", inv_method_rp, ")"))
      expect_lt(sum(abs(as.vector(pred_rp_1$cov) - as.vector(pred_rp_2$cov))), TOLERANCE_STRICT,
                label = paste0("predictive covariance (", inv_method_rp, ")"))
    }

  })

  test_that("Predictive variances of crossed random effects with iterative methods ", {

    # The variance reduction of the simulated predictive variances uses the diagonal of Z_p P^(-1) Z_p^T for the
    #   preconditioner P, which is calculated differently for fewer and for more prediction points than random effects
    #   (here 150). The differences to the Cholesky calculation are simulation errors, their measured maximum over
    #   1 to 16 threads is 1.0e-2 (mean 2.6e-3) for 20 and 5.2e-2 (mean 9.3e-3) for 300 prediction points
    y_pv <- Z1 %*% b1 + Z2 %*% b2 + xi
    cov_pars_pv <- c(0.5, 1.2, 1.1)
    group_data_pred_pv <- cbind(floor(sim_rand_unif(n = 300, init_c = 0.31) * (m + 5)) + 1,
                                floor(sim_rand_unif(n = 300, init_c = 0.62) * (n_gr + 5)) + 1)
    capture.output( gp_model_pv <- GPModel(group_data = cbind(group, group2), matrix_inversion_method = "cholesky"), file = 'NUL')
    capture.output( pred_pv <- predict(gp_model_pv, y = y_pv, group_data_pred = group_data_pred_pv, cov_pars = cov_pars_pv,
                                       predict_var = TRUE, predict_response = FALSE), file = 'NUL')
    for (cg_preconditioner_type in c("ssor", "zic")) {
      capture.output( gp_model_pv_it <- GPModel(group_data = cbind(group, group2), matrix_inversion_method = "iterative"), file = 'NUL')
      gp_model_pv_it$set_optim_params(params = list(cg_preconditioner_type = cg_preconditioner_type))
      for (n_p in c(20, 300)) {
        capture.output( pred_pv_it <- predict(gp_model_pv_it, y = y_pv, group_data_pred = group_data_pred_pv[1:n_p, ],
                                              cov_pars = cov_pars_pv, predict_var = TRUE, predict_response = FALSE), file = 'NUL')
        label_pv <- paste0("(", cg_preconditioner_type, ", ", n_p, " prediction points)")
        expect_lt(max(abs(pred_pv_it$mu - pred_pv$mu[1:n_p])), TOLERANCE_MEDIUM, label = paste("predictive mean", label_pv))
        expect_lt(max(abs(pred_pv_it$var - pred_pv$var[1:n_p])), 0.15, label = paste("max. error predictive variance", label_pv))
        expect_lt(mean(abs(pred_pv_it$var - pred_pv$var[1:n_p])), 0.03, label = paste("mean error predictive variance", label_pv))
      }
    }

  })

  test_that("Predictive variances of crossed random effects whose levels form disconnected blocks ", {

    # Every observation combines two levels of the same block of three levels per random effect, so the posterior precision
    #   matrix is block-diagonal up to a permutation. Prediction points that combine levels of two different blocks need
    #   entries of its inverse that are zero and are not on the sparsity pattern of the Cholesky factor, and the levels 1
    #   and 3 of a block are never observed together (non-zero entries that are not on the sparsity pattern either)
    n_blocks_db <- 40
    block_db <- rep(1:n_blocks_db, each = 5)
    group_db <- cbind(3 * (block_db - 1) + rep(c(1, 1, 2, 2, 3), n_blocks_db),
                      3 * (block_db - 1) + rep(c(1, 2, 2, 3, 3), n_blocks_db))
    n_db <- nrow(group_db)
    cov_pars_db <- c(0.4, 1.3, 0.8)
    y_db <- qnorm(sim_rand_unif(n = n_db, init_c = 0.27))
    first_level_db <- 3 * (1:n_blocks_db - 1) + 1
    group_pred_db <- cbind(c(first_level_db, first_level_db, first_level_db[-n_blocks_db]),
                           c(first_level_db, first_level_db + 2, first_level_db[-1]))
    # Exact values
    design_matrix_db <- function(group_data) {
      cbind(model.matrix(~ factor(group_data[, 1], levels = 1:(3 * n_blocks_db)) - 1),
            model.matrix(~ factor(group_data[, 2], levels = 1:(3 * n_blocks_db)) - 1))
    }
    Z_db <- design_matrix_db(group_db)
    Ztilde_db <- design_matrix_db(group_pred_db)
    Sigma_db <- diag(rep(cov_pars_db[2:3], each = 3 * n_blocks_db))
    cross_cov_db <- Ztilde_db %*% Sigma_db %*% t(Z_db)
    Psi_inv_db <- solve(Z_db %*% Sigma_db %*% t(Z_db) + cov_pars_db[1] * diag(n_db))
    mu_exact_db <- as.vector(cross_cov_db %*% Psi_inv_db %*% y_db)
    var_exact_db <- diag(Ztilde_db %*% Sigma_db %*% t(Ztilde_db)) - rowSums((cross_cov_db %*% Psi_inv_db) * cross_cov_db)
    gp_model_db <- GPModel(group_data = group_db, matrix_inversion_method = "cholesky")
    pred_db <- predict(gp_model_db, y = y_db, group_data_pred = group_pred_db, cov_pars = cov_pars_db,
                       predict_var = TRUE, predict_response = FALSE)
    expect_lt(max(abs(pred_db$mu - mu_exact_db)), TOLERANCE_STRICT)
    expect_lt(max(abs(pred_db$var - var_exact_db)), TOLERANCE_STRICT)

  })

  test_that("Multiple grouped random effects ", {
    
    vec_chol_or_iterative <- c("cholesky","iterative")
    for (inv_method in vec_chol_or_iterative) {
      if(inv_method == "iterative") {
        tolerance_loc_1 <- TOLERANCE_LOOSE
        tolerance_loc_2 <- 1E-4
        tolerance_loc_3 <- 1E-2
        tolerance_loc_4 <- 0.5
        loop_cg_PC = c("ssor", "zic")
      } else {
        tolerance_loc_1 <- TOLERANCE_MEDIUM
        tolerance_loc_2 <- TOLERANCE_STRICT
        tolerance_loc_3 <- 1E-4
        tolerance_loc_4 <- TOLERANCE_MEDIUM
        loop_cg_PC = c("ssor")
      }
      for (cg_preconditioner_type in loop_cg_PC) {
        
        ## Two crossed random effects
        y <- Z1%*%b1 + Z2%*%b2 + xi
        
        # Fisher scoring
        gp_model <- fitGPModel(group_data = cbind(group,group2), y = y, matrix_inversion_method = inv_method,
                               params = list(optimizer_cov = "fisher_scoring",  
                                             cg_preconditioner_type=cg_preconditioner_type, num_rand_vec_trace=100, init_coef_aux_pars_from_iid_model = FALSE))
        expected_values <- c(0.49792062, 0.02408196, 1.21972166, 0.18357646, 1.06962710, 0.22567292)
        expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-expected_values)),tolerance_loc_1)
        expect_lte(gp_model$get_num_optim_iter(), 6)
        expect_gte(gp_model$get_num_optim_iter(), 4)
        # with weights
        weights <- rep(1.000000001, length(y))
        gp_model_w <- fitGPModel(group_data = cbind(group,group2), y = y, matrix_inversion_method = inv_method,
                                 weights = weights,
                                 params = list(optimizer_cov = "fisher_scoring",  
                                               cg_preconditioner_type=cg_preconditioner_type, num_rand_vec_trace=100, init_coef_aux_pars_from_iid_model = FALSE))
        expect_lt(sum(abs(as.vector(gp_model_w$get_cov_pars(std_err = TRUE))-expected_values)),tolerance_loc_1)
        
        # fix some covariance parameters
        params_loc <- list(optimizer_cov = "lbfgs",  
                           cg_preconditioner_type=cg_preconditioner_type, num_rand_vec_trace=100, 
                           init_cov_pars=c(0.23, 0.1, 0.5), estimate_cov_par_index = c(1,1,0), init_coef_aux_pars_from_iid_model = FALSE)
        invisible(capture.output( gp_model_fix <- fitGPModel(group_data = cbind(group,group2), y = y, matrix_inversion_method = inv_method,
                                                             params = params_loc) ))
        nll_opt_fix <- 1328.170316
        # Parameters that are not estimated have no standard errors (NaN)
        cov_pars_fix <- c(0.49934832472, 0.024149585881, 1.22232898360, 0.18311101005, 0.50000000000, NaN)
        # 'cov_pars_fix' are the values of the Cholesky calculation. The stochastic trace estimates of the
        # iterative methods move the optimum of this constrained fit by slightly more than 'tolerance_loc_1'
        tolerance_loc_fix <- if (inv_method == "iterative") 2.5E-2 else tolerance_loc_1
        cov_pars_est <- as.vector(gp_model_fix$get_cov_pars(std_err = TRUE))
        expect_equal(is.nan(cov_pars_est), is.nan(cov_pars_fix))
        expect_lt(sum(abs(cov_pars_est-cov_pars_fix), na.rm = TRUE),tolerance_loc_fix)
        expect_lt(sum(abs(gp_model_fix$get_cov_pars(std_err = TRUE)[1,3]-params_loc$init_cov_pars[3])),TOLERANCE_STRICT)
        expect_lt(abs(gp_model_fix$get_current_neg_log_likelihood()-nll_opt_fix), tolerance_loc_4)
        # with weights
        invisible(capture.output( gp_model_fix_w <- fitGPModel(group_data = cbind(group,group2), y = y, matrix_inversion_method = inv_method,
                                                               weights = weights, params = params_loc) ))
        cov_pars_est <- as.vector(gp_model_fix_w$get_cov_pars(std_err = TRUE))
        expect_equal(is.nan(cov_pars_est), is.nan(cov_pars_fix))
        expect_lt(sum(abs(cov_pars_est-cov_pars_fix), na.rm = TRUE),tolerance_loc_fix)
        expect_lt(sum(abs(gp_model_fix_w$get_cov_pars(std_err = TRUE)[1,3]-params_loc$init_cov_pars[3])),TOLERANCE_STRICT)
        expect_lt(abs(gp_model_fix_w$get_current_neg_log_likelihood()-nll_opt_fix), tolerance_loc_4)
        
        # Predict training data random effects
        if(inv_method == "cholesky"){
          cov_pars <- gp_model$get_cov_pars()
          all_training_data_random_effects <- predict_training_data_random_effects(gp_model, 
                                                                                   predict_var = TRUE)
          first_occurences_1 <- match(unique(group), group)
          first_occurences_2 <- match(unique(group2), group2)
          pred_random_effects <- all_training_data_random_effects[first_occurences_1,c(1,3)]
          pred_random_effects_crossed <- all_training_data_random_effects[first_occurences_2,c(2,4)] 
          group_unique <- unique(group)
          group_data_pred = cbind(group_unique,rep(-1,length(group_unique)))
          preds <- predict(gp_model, group_data_pred=group_data_pred,
                           predict_var = TRUE, predict_response = FALSE)
          expect_lt(sum(abs(pred_random_effects[,1] - preds$mu)),TOLERANCE_STRICT)
          expect_lt(sum(abs(pred_random_effects[,2] - (preds$var - cov_pars[3]))),TOLERANCE_STRICT)
          # Check whether crossed random effects are correct
          group_unique <- unique(group2)
          group_data_pred = cbind(rep(-1,length(group_unique)),group_unique)
          preds <- predict(gp_model, group_data_pred=group_data_pred,
                           predict_var = TRUE, predict_response = FALSE)
          expect_lt(sum(abs(pred_random_effects_crossed[,1] - preds$mu)),TOLERANCE_STRICT)
          expect_lt(sum(abs(pred_random_effects_crossed[,2] - (preds$var - cov_pars[2]))),TOLERANCE_STRICT)
        }
        # Prediction after training
        group_data_pred = cbind(c(1,1,m+1),c(2,1,length(group2)+1))
        pred <- gp_model$predict(y = y, group_data_pred=group_data_pred, predict_var = TRUE)
        expected_mu <- c(0.7509175, -0.4208015, 0.0000000)
        expected_var <- c(0.5677178, 0.5677178, 2.7872694)
        expect_lt(sum(abs(pred$mu-expected_mu)),tolerance_loc_2)
        expect_lt(sum(abs(as.vector(pred$var)-expected_var)),tolerance_loc_3)
        pred <- gp_model_w$predict(y = y, group_data_pred=group_data_pred, predict_var = TRUE)
        expect_lt(sum(abs(pred$mu-expected_mu)),tolerance_loc_2)
        expect_lt(sum(abs(as.vector(pred$var)-expected_var)),tolerance_loc_3)
        # Prediction without training and parameters given
        gp_model <- GPModel(group_data = cbind(group,group2), matrix_inversion_method = inv_method)
        gp_model$set_optim_params(params = list(cg_preconditioner_type=cg_preconditioner_type, init_coef_aux_pars_from_iid_model = FALSE))
        pred <- gp_model$predict(y = y, group_data_pred=group_data_pred,
                                 cov_pars = c(0.1,1,2), predict_cov_mat = TRUE)
        expected_mu <- c(0.7631462, -0.4328551, 0.000000000)
        expected_cov <- c(0.114393721, 0.009406189, 0.0000000, 0.009406189,
                          0.114393721 , 0.0000000, 0.0000000, 0.0000000, 3.100000000)
        expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
        expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),tolerance_loc_3)
        # Prediction for only existing random effects
        group_data_pred_in = cbind(c(1,1),c(2,1))
        pred <- gp_model$predict(y = y, group_data_pred=group_data_pred_in,
                                 cov_pars = c(0.1,1,2), predict_cov_mat = TRUE)
        expected_mu <- c(0.7631462, -0.4328551)
        expected_cov <- c(0.114393721, 0.009406189, 0.009406189, 0.114393721)
        expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
        expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),tolerance_loc_1)
        # Prediction for only new random effects
        group_data_pred_out = cbind(c(m+1,m+1,m+1),c(length(group2)+1,length(group2)+2,length(group2)+1))
        pred <- gp_model$predict(y = y, group_data_pred=group_data_pred_out,
                                 cov_pars = c(0.1,1,2), predict_cov_mat = TRUE)
        expected_mu <- c(rep(0,3))
        expected_cov <- c(3.1, 1.0, 3.0, 1.0, 3.1, 1.0, 3.0, 1.0, 3.1)
        expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
        expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_MEDIUM)
      }# end loop PC
    } #end loop matrix inversion method
    
    ## Two crossed random effects and a random slope
    y <- Z1%*%b1 + Z2%*%b2 + Z3%*%b3 + xi
    invisible(capture.output( gp_model <- fitGPModel(group_data = cbind(group,group2),
                                                     group_rand_coef_data = x,
                                                     ind_effect_group_rand_coef = 1,
                                                     y = y, matrix_inversion_method = "cholesky",
                                                     params = list(optimizer_cov = "fisher_scoring", maxit=5, init_coef_aux_pars_from_iid_model = FALSE)) ))
    expected_values <- c(0.49554952, 0.02546769, 1.24880860, 0.18983953, 1.05505134, 0.22337199, 1.13840014, 0.17950490)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-expected_values)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 5)
    
    # Predict training data random effects
    cov_pars <- gp_model$get_cov_pars()
    all_training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    first_occurences_1 <- match(unique(group), group)
    first_occurences_2 <- match(unique(group2), group2)
    pred_random_effects <- all_training_data_random_effects[first_occurences_1,c(1,4)]
    pred_random_slopes <- all_training_data_random_effects[first_occurences_1,c(3,6)]
    pred_random_effects_crossed <- all_training_data_random_effects[first_occurences_2,c(2,5)] 
    group_unique <- unique(group)
    group_data_pred = cbind(group_unique,rep(-1,length(group_unique)))
    x_pr = rep(0,length(group_unique))
    preds <- predict(gp_model, group_data_pred=group_data_pred, group_rand_coef_data_pred=x_pr, 
                     predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(pred_random_effects[,1] - preds$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred_random_effects[,2] - (preds$var - cov_pars[3]))),TOLERANCE_STRICT)
    # Check whether random slopes are correct
    x_pr = rep(1,length(group_unique))
    preds2 <- predict(gp_model, group_data_pred=group_data_pred, group_rand_coef_data_pred=x_pr,
                      predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(pred_random_slopes[,1] - (preds2$mu-preds$mu))),TOLERANCE_STRICT)
    # Check whether crossed random effects are correct
    group_unique <- unique(group2)
    group_data_pred = cbind(rep(-1,length(group_unique)),group_unique)
    x_pr = rep(0,length(group_unique))
    preds <- predict(gp_model, group_data_pred=group_data_pred, group_rand_coef_data_pred=x_pr,
                     predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(pred_random_effects_crossed[,1] - preds$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred_random_effects_crossed[,2] - (preds$var - cov_pars[2]))),TOLERANCE_STRICT)
    
    # Prediction
    gp_model <- GPModel(group_data = cbind(group,group2),
                        group_rand_coef_data = x, ind_effect_group_rand_coef = 1, matrix_inversion_method = "cholesky")
    group_data_pred = cbind(c(1,1,m+1),c(2,1,length(group2)+1))
    group_rand_coef_data_pred = c(0,10,0.3)
    expect_error(gp_model$predict(group_data_pred = group_data_pred,
                                  cov_pars = c(0.1,1,2,1.5), y=y))# random slope data not provided
    pred <- gp_model$predict(y = y, group_data_pred=group_data_pred,
                             group_rand_coef_data_pred=group_rand_coef_data_pred,
                             cov_pars = c(0.1,1,2,1.5), predict_cov_mat = TRUE)
    expected_mu <- c(0.7579961, -0.2868530, 0.000000000)
    expected_cov <- c(0.11534086, -0.01988167, 0.0000000, -0.01988167, 2.4073302,
                      0.0000000, 0.0000000, 0.0000000, 3.235)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_MEDIUM)
    # Predict variances
    pred <- gp_model$predict(y = y, group_data_pred=group_data_pred,
                             group_rand_coef_data_pred=group_rand_coef_data_pred,
                             cov_pars = c(0.1,1,2,1.5), predict_var = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_MEDIUM)
    
    # Gradient descent
    init_cov_pars <- c(var(y)/2,rep(var(y)/2,3))
    gp_model <- fitGPModel(group_data = cbind(group,group2),
                           group_rand_coef_data = x,
                           ind_effect_group_rand_coef = 1,
                           y = y, matrix_inversion_method = "cholesky",
                           params = list(optimizer_cov = "gradient_descent", init_cov_pars=init_cov_pars, init_coef_aux_pars_from_iid_model = FALSE))
    cov_pars <- c(0.4958303, 1.2493181, 1.0543343, 1.1388604 )
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(),8)
    
    # Nelder-Mead
    gp_model <- fitGPModel(group_data = cbind(group,group2),
                           group_rand_coef_data = x,
                           ind_effect_group_rand_coef = 1,
                           y = y, matrix_inversion_method = "cholesky",
                           params = list(optimizer_cov = "nelder_mead", delta_rel_conv=1e-6, init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars)),TOL_VERY_LOOSE)
    # lbfgs
    gp_model <- fitGPModel(group_data = cbind(group,group2),  group_rand_coef_data = x,
                           ind_effect_group_rand_coef = 1, y = y, matrix_inversion_method = "cholesky",
                           params = list(optimizer_cov = "lbfgs", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars)),TOLERANCE_LOOSE)
    # Adam
    gp_model <- fitGPModel(group_data = cbind(group,group2),
                           group_rand_coef_data = x,
                           ind_effect_group_rand_coef = 1,
                           y = y, matrix_inversion_method = "cholesky",
                           params = list(optimizer_cov = "adam", init_coef_aux_pars_from_iid_model = FALSE))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-cov_pars)),TOLERANCE_LOOSE)
    
    # Evaluate negative log-likelihood
    nll <- gp_model$neg_log_likelihood(cov_pars=c(0.1,1,2,1.5),y=y)
    expect_lt(abs(nll-2335.803),1E-2)
  })
  
  test_that("Names of covariance parameters for random coefficients ", {
    
    group3 <- rep(1:5, each = n/5)
    group_data_named <- cbind(group_A = group, group_B = group2, group_C = group3)
    group_data_unnamed <- matrix(c(group, group2, group3), ncol = 3)
    group_rand_coef_data <- matrix(c(x, x^2), ncol = 2)
    y <- as.vector(Z1 %*% b1 + Z3 %*% b3 + xi)
    y_binary <- as.numeric(y > 0)
    # The names of the covariance parameters are only available after the parameters have been
    #   set / estimated. One optimizer iteration is enough for this ('maxit = 1')
    cov_par_names <- function(..., y_train = y) {
      invisible(capture.output( gp_model <- fitGPModel(..., y = y_train, matrix_inversion_method = "cholesky",
                                                       params = list(maxit = 1, init_coef_aux_pars_from_iid_model = FALSE)) ))
      names(gp_model$get_cov_pars())
    }
    
    # Random slopes for the first and the second grouped random effect
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(1,2)),
                 c("Error_var", "group_A", "group_B", "group_C",
                   "group_A_rand_coef_nb_1", "group_B_rand_coef_nb_1"))
    # Random slopes for the second and the third grouped random effect
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(2,3)),
                 c("Error_var", "group_A", "group_B", "group_C",
                   "group_B_rand_coef_nb_1", "group_C_rand_coef_nb_1"))
    # Two random slopes for the same grouped random effect
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(3,3)),
                 c("Error_var", "group_A", "group_B", "group_C",
                   "group_C_rand_coef_nb_1", "group_C_rand_coef_nb_2"))
    # Random slopes not given in increasing order of the random effects
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(3,1)),
                 c("Error_var", "group_A", "group_B", "group_C",
                   "group_C_rand_coef_nb_1", "group_A_rand_coef_nb_1"))
    # Names of the random slope covariate data are used if provided
    group_rand_coef_data_named <- group_rand_coef_data
    colnames(group_rand_coef_data_named) <- c("x1", "x2")
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data_named,
                               ind_effect_group_rand_coef = c(3,1)),
                 c("Error_var", "group_A", "group_B", "group_C",
                   "group_C_rand_coef_x1", "group_A_rand_coef_x2"))
    # No names for 'group_data' provided
    expect_equal(cov_par_names(group_data = group_data_unnamed,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(1,2)),
                 c("Error_var", "Group_1", "Group_2", "Group_3",
                   "Group_1_rand_coef_nb_1", "Group_2_rand_coef_nb_1"))
    # Non-Gaussian likelihood: there is no "Error_var" parameter
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(1,2),
                               likelihood = "bernoulli_probit", y_train = y_binary),
                 c("group_A", "group_B", "group_C",
                   "group_A_rand_coef_nb_1", "group_B_rand_coef_nb_1"))
    # Intercept random effect dropped
    expect_equal(cov_par_names(group_data = group_data_named,
                               group_rand_coef_data = group_rand_coef_data,
                               ind_effect_group_rand_coef = c(1,2),
                               drop_intercept_group_rand_effect = c(TRUE,FALSE,FALSE)),
                 c("Error_var", "group_B", "group_C",
                   "group_A_rand_coef_nb_1", "group_B_rand_coef_nb_1"))
    
  })
  
  test_that("Random coefficients with intercept random effect dropped ", {
    
    ## A random effect and a random slope without a corresponding intercept effect
    y <- Z2%*%b2 + Z3%*%b3 + xi
    init_cov_pars <- c(var(y)/2,rep(var(y)/2,2))
    gp_model <- fitGPModel(group_data = cbind(group,group2),
                           group_rand_coef_data = x, ind_effect_group_rand_coef = 1,
                           drop_intercept_group_rand_effect = c(TRUE,FALSE), y = y, matrix_inversion_method = "cholesky",
                           params = list(optimizer_cov = "gradient_descent", init_cov_pars=init_cov_pars, init_coef_aux_pars_from_iid_model = FALSE))
    expected_values <- c(0.5017205, 1.0818474, 1.1157430)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-expected_values)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 7)
    
    # Predict training data random effects
    cov_pars <- gp_model$get_cov_pars()
    all_training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    first_occurences_1 <- match(unique(group), group)
    first_occurences_2 <- match(unique(group2), group2)
    pred_random_slopes <- all_training_data_random_effects[first_occurences_1,c(2,4)]
    pred_random_effects_crossed <- all_training_data_random_effects[first_occurences_2,c(1,3)] 
    group_unique <- unique(group)
    group_data_pred = cbind(group_unique,rep(-1,length(group_unique)))
    # Check whether random slopes are correct
    x_pr = rep(1,length(group_unique))
    preds <- predict(gp_model, group_data_pred=group_data_pred, group_rand_coef_data_pred=x_pr,
                     predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(pred_random_slopes[,1] - preds$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred_random_slopes[,2] - (preds$var - cov_pars[2]))),TOLERANCE_STRICT)
    # Check whether crossed random effects are correct
    group_unique <- unique(group2)
    group_data_pred = cbind(rep(-1,length(group_unique)),group_unique)
    x_pr = rep(0,length(group_unique))
    preds <- predict(gp_model, group_data_pred=group_data_pred, group_rand_coef_data_pred=x_pr,
                     predict_var = TRUE, predict_response = FALSE)
    expect_lt(sum(abs(pred_random_effects_crossed[,1] - preds$mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred_random_effects_crossed[,2] - preds$var)),TOLERANCE_STRICT)
    
    # Prediction
    gp_model <- GPModel(group_data = cbind(group,group2),
                        group_rand_coef_data = x, ind_effect_group_rand_coef = 1,
                        drop_intercept_group_rand_effect = c(TRUE,FALSE), matrix_inversion_method = "cholesky")
    group_data_pred = cbind(c(1,1,m+1),c(2,1,length(group2)+1))
    group_rand_coef_data_pred = c(0,10,0.3)
    pred <- gp_model$predict(y = y, group_data_pred=group_data_pred,
                             group_rand_coef_data_pred=group_rand_coef_data_pred,
                             cov_pars = c(0.1,2,1.5), predict_cov_mat = TRUE)
    expected_mu <- c(0.8426751, -0.5964363, 0.000000000)
    expected_cov <- c(0.10558205, -0.01269261, 0.00000000, -0.01269261, 2.40180871,
                      0.00000000, 0.00000000, 0.00000000, 2.23500000)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_MEDIUM)
    # Predict variances
    pred <- gp_model$predict(y = y, group_data_pred=group_data_pred,
                             group_rand_coef_data_pred=group_rand_coef_data_pred,
                             cov_pars = c(0.1,2,1.5), predict_var = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_MEDIUM)
    
  })
  
  test_that("not constant cluster_id's for grouped random effects ", {
    
    y <- Z1 %*% b1 + xi
    capture.output( gp_model <- fitGPModel(group_data = group, cluster_ids = cluster_ids,
                                           y = y,
                                           params = list(optimizer_cov = "fisher_scoring", maxit=100, 
                                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    expected_values <- c(0.49348532, 0.02326312, 1.22299521, 0.17995161)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-expected_values)),TOLERANCE_STRICT)
    weights <- rep(1.000000001, length(y))
    capture.output( gp_model <- fitGPModel(group_data = group, cluster_ids = cluster_ids,
                                           y = y, weights=weights,
                                           params = list(optimizer_cov = "fisher_scoring", maxit=100, 
                                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-expected_values)),TOLERANCE_STRICT)
    
    # gradient descent
    capture.output( gp_model <- fitGPModel(group_data = group, cluster_ids = cluster_ids,
                                           y = y,
                                           params = list(optimizer_cov = "gradient_descent", 
                                                         lr_cov = 0.1, use_nesterov_acc = FALSE, maxit = 1000,
                                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    cov_pars_expected <- c(0.49348532, 0.02326312, 1.22299520, 0.17995161)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_expected)),TOLERANCE_STRICT)
    
    # Predict training data random effects
    all_training_data_random_effects <- predict_training_data_random_effects(gp_model)
    first_occurences <- match(unique(group), group)
    training_data_random_effects <- all_training_data_random_effects[first_occurences] 
    group_unique <- unique(group)
    pred_random_effects <- predict(gp_model, group_data_pred = group_unique, 
                                   cluster_ids_pred = cluster_ids[first_occurences])
    expect_lt(sum(abs(training_data_random_effects - pred_random_effects$mu)),TOLERANCE_STRICT)
    
    # Prediction
    group_data_pred = c(1,1,m+1)
    cluster_ids_pred = c(1,3,1)
    gp_model <- GPModel(group_data = group, cluster_ids = cluster_ids)
    expect_error(gp_model$predict(group_data_pred = group_data_pred,
                                  cov_pars = c(0.75,1.25), y=y))# cluster_id's not provided
    pred <- gp_model$predict(y = y, group_data_pred = group_data_pred,
                             cluster_ids_pred = cluster_ids_pred,
                             cov_pars = c(0.75,1.25), predict_cov_mat = TRUE)
    expected_mu <- c(-0.1514786, 0.000000, 0.000000)
    expected_cov <- c(0.8207547, 0.000000, 0.000000, 0.000000,
                      2.000000, 0.000000, 0.000000, 0.000000, 2.000000)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    
    # cluster_ids can be string 
    cluster_ids_string <- paste0(as.character(cluster_ids),"_s")
    capture.output( gp_model <- fitGPModel(group_data = group, cluster_ids = cluster_ids_string,
                                           y = y,
                                           params = list(optimizer_cov = "fisher_scoring", maxit=100, 
                                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_expected)),TOLERANCE_STRICT)
    # Prediction
    group_data_pred = c(1,1,m+1)
    cluster_ids_pred_string = paste0(as.character(c(1,3,1)),"_s")
    pred <- gp_model$predict(y = y, group_data_pred = group_data_pred,
                             cluster_ids_pred = cluster_ids_pred_string,
                             cov_pars = c(0.75,1.25), predict_cov_mat = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    
    # Prediction when cluster_ids are not in ascending order
    group_data_pred = c(1,1,m,m)
    cluster_ids_pred = c(2,2,1,2)
    gp_model <- GPModel(group_data = group, cluster_ids = cluster_ids)
    pred <- gp_model$predict(y = y, group_data_pred = group_data_pred,
                             cluster_ids_pred = cluster_ids_pred,
                             cov_pars = c(0.75,1.25), predict_var = TRUE)
    expected_mu <- c(rep(0,3), 1.179557)
    expected_var <- c(rep(2,3), 0.8207547)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_var)),TOLERANCE_STRICT)
    # same thing when cluster_ids are strings
    group_data_pred = c(1,1,m,m)
    cluster_ids_pred_string = paste0(as.character(c(2,2,1,2)),"_s")
    gp_model <- GPModel(group_data = group, cluster_ids = cluster_ids_string)
    pred <- gp_model$predict(y = y, group_data_pred = group_data_pred,
                             cluster_ids_pred = cluster_ids_pred_string,
                             cov_pars = c(0.75,1.25), predict_var = TRUE)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_var)),TOLERANCE_STRICT)
    
    # cluster_ids and random coefficients
    y <- Z1%*%b1 + Z3%*%b3 + xi
    init_cov_pars <- c(var(y)/2,rep(var(y)/2,2))
    capture.output( gp_model <- fitGPModel(group_data = group,
                                           cluster_ids = cluster_ids,
                                           group_rand_coef_data = x,
                                           ind_effect_group_rand_coef = 1,
                                           y = y, matrix_inversion_method = "cholesky",
                                           params = list(optimizer_cov = "gradient_descent",
                                                         lr_cov = 0.1, use_nesterov_acc = TRUE, maxit = 1000, init_cov_pars=init_cov_pars,
                                                         convergence_criterion = "relative_change_in_parameters", init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    expected_values <- c(0.4927786, 1.2565102, 1.1333662)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())-expected_values)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 13)
    
  })
  
  test_that("Predictions for new clusters with grouped random effects: means, variances and covariance matrices ", {

    # A new cluster has no observed data, so the predictions are the prior of the random effects: zero means, the prior
    #   variances and covariances (repeated groups share their random effects) and the error variance for the response.
    #   The variances are calculated without the matrices Z Z^T of the prediction data, which have one entry for every
    #   pair of prediction points in the same group
    group_nc <- cbind(c(1, 1, 2, 2, 3, 3, 4, 4), c(1, 2, 1, 2, 1, 2, 1, 2))
    x_nc <- c(0.5, -1, 2, 1.5, -0.5, 1, -2, 0.3)
    y_nc <- qnorm(sim_rand_unif(n = nrow(group_nc), init_c = 0.37))
    cluster_ids_nc <- rep(1, nrow(group_nc))
    group_pred_nc <- cbind(c(1, 1, 2, 7), c(1, 1, 3, 3))
    x_pred_nc <- c(0.2, -0.4, 1, 0.5)
    cluster_ids_pred_nc <- rep(2, nrow(group_pred_nc))
    Z1Z1t_nc <- outer(group_pred_nc[, 1], group_pred_nc[, 1], "==") * 1
    Z2Z2t_nc <- outer(group_pred_nc[, 2], group_pred_nc[, 2], "==") * 1
    ZZt_slope_nc <- Z1Z1t_nc * outer(x_pred_nc, x_pred_nc)
    # two crossed random intercepts and a random slope on the first factor, with and without the intercept of the first factor
    for (drop_intercept_nc in c(FALSE, TRUE)) {
      if (drop_intercept_nc) {
        cov_pars_nc <- c(0.4, 1.1, 0.9)
        cov_latent_nc <- 1.1 * Z2Z2t_nc + 0.9 * ZZt_slope_nc
      } else {
        cov_pars_nc <- c(0.4, 0.7, 1.1, 0.9)
        cov_latent_nc <- 0.7 * Z1Z1t_nc + 1.1 * Z2Z2t_nc + 0.9 * ZZt_slope_nc
      }
      gp_model_nc <- GPModel(group_data = group_nc, group_rand_coef_data = x_nc, ind_effect_group_rand_coef = 1,
                             drop_intercept_group_rand_effect = c(drop_intercept_nc, FALSE), cluster_ids = cluster_ids_nc)
      for (predict_response in c(FALSE, TRUE)) {
        cov_exact_nc <- cov_latent_nc
        if (predict_response) {
          cov_exact_nc <- cov_exact_nc + cov_pars_nc[1] * diag(nrow(group_pred_nc))
        }
        label_nc <- paste0("(drop_intercept = ", drop_intercept_nc, ", predict_response = ", predict_response, ")")
        pred_nc <- predict(gp_model_nc, y = y_nc, group_data_pred = group_pred_nc, group_rand_coef_data_pred = x_pred_nc,
                           cluster_ids_pred = cluster_ids_pred_nc, cov_pars = cov_pars_nc,
                           predict_cov_mat = TRUE, predict_response = predict_response)
        expect_lt(max(abs(pred_nc$mu)), TOLERANCE_STRICT, label = paste("predictive mean", label_nc))
        expect_lt(max(abs(as.vector(pred_nc$cov) - as.vector(cov_exact_nc))), TOLERANCE_STRICT,
                  label = paste("predictive covariance matrix", label_nc))
        pred_var_nc <- predict(gp_model_nc, y = y_nc, group_data_pred = group_pred_nc, group_rand_coef_data_pred = x_pred_nc,
                               cluster_ids_pred = cluster_ids_pred_nc, cov_pars = cov_pars_nc,
                               predict_var = TRUE, predict_response = predict_response)
        expect_lt(max(abs(pred_var_nc$var - diag(cov_exact_nc))), TOLERANCE_STRICT, label = paste("predictive variances", label_nc))
      }
      pred_mean_nc <- predict(gp_model_nc, y = y_nc, group_data_pred = group_pred_nc, group_rand_coef_data_pred = x_pred_nc,
                              cluster_ids_pred = cluster_ids_pred_nc, cov_pars = cov_pars_nc, predict_response = TRUE)
      expect_lt(max(abs(pred_mean_nc$mu)), TOLERANCE_STRICT, label = paste0("response mean (drop_intercept = ", drop_intercept_nc, ")"))
    }
    # A single random intercept and many prediction points in one group of a new cluster: the matrix Z Z^T of the prediction
    #   data would have n_pred^2 entries
    n_pred_nc <- 10000
    gp_model_nc1 <- GPModel(group_data = group_nc[, 1], cluster_ids = cluster_ids_nc)
    pred_nc1 <- predict(gp_model_nc1, y = y_nc, group_data_pred = rep(1, n_pred_nc), cluster_ids_pred = rep(2, n_pred_nc),
                        cov_pars = c(0.4, 0.7), predict_var = TRUE, predict_response = TRUE)
    expect_lt(max(abs(pred_nc1$mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(pred_nc1$var - 1.1)), TOLERANCE_STRICT)
    pred_nc1 <- predict(gp_model_nc1, y = y_nc, group_data_pred = rep(1, n_pred_nc), cluster_ids_pred = rep(2, n_pred_nc),
                        cov_pars = c(0.4, 0.7), predict_response = TRUE)
    expect_lt(max(abs(pred_nc1$mu)), TOLERANCE_STRICT)

  })

  test_that("Predictions for a single grouped random coefficient without an intercept random effect", {

    # Dropping the intercept random effect of the only grouping variable leaves a model with a single
    # grouped random coefficient component. The predictive (co-)variances must not use the shortcuts
    # for a single random intercept, which ignore the covariate of the random coefficient
    y <- as.vector(Z3 %*% b3) + xi
    init_cov_pars <- c(var(y)/2, var(y)/2)
    capture.output( gp_model <- fitGPModel(group_data = group, group_rand_coef_data = x,
                                           ind_effect_group_rand_coef = 1,
                                           drop_intercept_group_rand_effect = TRUE,
                                           y = y, matrix_inversion_method = "cholesky",
                                           params = list(optimizer_cov = "gradient_descent", init_cov_pars = init_cov_pars,
                                                         init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    cov_pars <- as.numeric(gp_model$get_cov_pars())
    expect_equal(length(cov_pars), 2)
    # Posterior of Z3 %*% b3 for b3 ~ N(0, cov_pars[2] * I) and error variance cov_pars[1]
    prior_cov <- cov_pars[2] * Z3 %*% t(Z3)
    psi <- prior_cov + cov_pars[1] * diag(n)
    expected_mu <- as.vector(prior_cov %*% solve(psi, y))
    expected_cov <- prior_cov - prior_cov %*% solve(psi, prior_cov)
    pred <- predict(gp_model, group_data_pred = group, group_rand_coef_data_pred = x,
                    predict_var = TRUE, predict_response = FALSE)
    expect_lt(max(abs(pred$mu - expected_mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(as.vector(pred$var) - diag(expected_cov))), TOLERANCE_STRICT)
    pred_cov <- predict(gp_model, group_data_pred = group, group_rand_coef_data_pred = x,
                        predict_cov_mat = TRUE, predict_response = FALSE)
    expect_lt(max(abs(pred_cov$cov - expected_cov)), TOLERANCE_STRICT)
    # A group that does not appear in the training data keeps its prior variance
    pred_new <- predict(gp_model, group_data_pred = c(group[1], m + 1),
                        group_rand_coef_data_pred = c(x[1], 2),
                        predict_var = TRUE, predict_response = FALSE)
    expect_lt(abs(as.vector(pred_new$var)[1] - diag(expected_cov)[1]), TOLERANCE_STRICT)
    expect_lt(abs(as.vector(pred_new$var)[2] - 4 * cov_pars[2]), TOLERANCE_STRICT)

  })

  test_that("Training data random effects of a weighted grouped random effects model", {

    # The weights give observation i the error variance sigma2 / weights[i]. Both the posterior
    # means and the posterior variances of the random effects have to account for this
    y <- as.vector(Z1 %*% b1) + as.vector(Z3 %*% b3) + xi
    weights <- 0.5 + sim_rand_unif(n = n, init_c = 0.914)
    init_cov_pars <- c(var(y)/3, var(y)/3, var(y)/3)
    capture.output( gp_model <- fitGPModel(group_data = group, group_rand_coef_data = x,
                                           ind_effect_group_rand_coef = 1, weights = weights,
                                           y = y, matrix_inversion_method = "cholesky",
                                           params = list(optimizer_cov = "gradient_descent", init_cov_pars = init_cov_pars,
                                                         init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    cov_pars <- as.numeric(gp_model$get_cov_pars())
    Z <- cbind(Z1, Z3)
    Sigma <- diag(c(rep(cov_pars[2], ncol(Z1)), rep(cov_pars[3], ncol(Z3))))
    psi <- Z %*% Sigma %*% t(Z) + cov_pars[1] * diag(1 / weights)
    posterior_mean <- Sigma %*% t(Z) %*% solve(psi, y)
    posterior_cov <- Sigma - Sigma %*% t(Z) %*% solve(psi, Z %*% Sigma)
    training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    # The random effects are reported on the scale of the intercept, i.e. without the covariate
    #   of the random coefficient
    for (comp in 1:2) {
      block <- (comp - 1) * ncol(Z1) + 1:ncol(Z1)
      expected_mean <- as.vector(Z1 %*% posterior_mean[block])
      expected_var <- rowSums((Z1 %*% posterior_cov[block, block]) * Z1)
      expect_lt(max(abs(training_data_random_effects[, comp] - expected_mean)), TOLERANCE_STRICT)
      expect_lt(max(abs(training_data_random_effects[, 2 + comp] - expected_var)), TOLERANCE_STRICT)
    }

  })

  test_that("Grouped random effects that explain almost all of the variance", {

    # Balanced random intercepts with an error variance of about 10^-6 times the random effect variance. Squared
    #   norms of differences expanded as ||a||^2 - 2 a^T b + ||b||^2 lost all digits of the gradient and of the Fisher
    #   information here, and the variances of the training data random effects were NaN
    num_groups <- 20
    group_size <- 100
    group_bal <- rep(1:num_groups, each = group_size)
    y_bal <- rep(seq(-2, 2, length.out = num_groups), each = group_size) +
      0.001 * qnorm(sim_rand_unif(n = num_groups * group_size, init_c = 0.37))
    # Maximum likelihood estimates in closed form, since the group means and the contrasts within the groups are independent
    group_means <- as.vector(tapply(y_bal, group_bal, mean))
    noise_mle <- sum((y_bal - group_means[group_bal])^2) / (num_groups * (group_size - 1))
    re_mle <- mean(group_means^2) - noise_mle / group_size
    for (optimizer in c("lbfgs", "fisher_scoring")) {
      gp_model <- fitGPModel(group_data = group_bal, y = y_bal, params = list(optimizer_cov = optimizer))
      expect_lt(max(abs(as.vector(gp_model$get_cov_pars()) / c(noise_mle, re_mle) - 1)), TOLERANCE_MEDIUM)
    }
    # Variances and standard errors at given parameters. A fit with maxit = 0 does not factorize the covariance matrix,
    #   neg_log_likelihood() does
    cov_pars <- c(1e-6, 1)
    gp_model <- GPModel(group_data = group_bal)
    gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_bal)
    fit(gp_model, y = y_bal, params = list(init_cov_pars = cov_pars, maxit = 0))
    training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    expected_var <- 1 / (1 / cov_pars[2] + group_size / cov_pars[1])
    expect_lt(max(abs(training_data_random_effects[, 2] / expected_var - 1)), TOLERANCE_STRICT)
    # Fisher information from the eigenvalues of the covariance matrix: the error variance for the contrasts within
    #   the groups and the error variance plus group_size times the random effect variance for the group means
    info_group_means <- num_groups / (2 * (cov_pars[1] + group_size * cov_pars[2])^2)
    FI <- matrix(c(info_group_means + num_groups * (group_size - 1) / (2 * cov_pars[1]^2), group_size * info_group_means,
                   group_size * info_group_means, group_size^2 * info_group_means), nrow = 2)
    std_err <- as.vector(gp_model$get_cov_pars(std_err = TRUE)["Std. err.", ])
    expect_lt(max(abs(std_err / sqrt(diag(solve(FI))) - 1)), TOLERANCE_STRICT)
  })


  test_that("Grouped random coefficient without an intercept random effect and several clusters ", {

    # The components that are kept and their indices have to be determined once for the entire model.
    # Determining them while constructing the components of a cluster made every cluster after the
    # first one see a different number of components
    y_dc <- as.vector(Z3 %*% b3) + xi
    cov_pars_dc <- c(0.5, 1.2)# error variance and variance of the random coefficient
    clusters_dc <- unique(cluster_ids)
    # The clusters are independent, and the random effects of a group are independent between clusters
    nll_dc_manual <- 0
    for (cl_dc in clusters_dc) {
      idx_dc <- cluster_ids == cl_dc
      Z_cl_dc <- Z3[idx_dc, , drop = FALSE]
      psi_cl_dc <- cov_pars_dc[2] * (Z_cl_dc %*% t(Z_cl_dc)) + diag(cov_pars_dc[1], sum(idx_dc))
      nll_dc_manual <- nll_dc_manual +
        as.numeric(0.5 * (determinant(psi_cl_dc, logarithm = TRUE)$modulus +
                            t(y_dc[idx_dc]) %*% solve(psi_cl_dc, y_dc[idx_dc]) + sum(idx_dc) * log(2 * pi)))
    }
    gp_model_dc <- GPModel(group_data = group, group_rand_coef_data = x, ind_effect_group_rand_coef = 1,
                           drop_intercept_group_rand_effect = TRUE, cluster_ids = cluster_ids)
    expect_lt(abs(gp_model_dc$neg_log_likelihood(cov_pars = cov_pars_dc, y = y_dc) - nll_dc_manual),
              TOLERANCE_MEDIUM)
    # Estimation and prediction
    capture.output( gp_model_dc <- fitGPModel(group_data = group, group_rand_coef_data = x,
                                              ind_effect_group_rand_coef = 1,
                                              drop_intercept_group_rand_effect = TRUE,
                                              cluster_ids = cluster_ids, y = y_dc,
                                              matrix_inversion_method = "cholesky",
                                              params = list(optimizer_cov = "gradient_descent",
                                                            init_cov_pars = c(var(y_dc) / 2, var(y_dc) / 2),
                                                            init_coef_aux_pars_from_iid_model = FALSE))
                    , file = 'NUL')
    cov_pars_fit_dc <- as.numeric(gp_model_dc$get_cov_pars())
    expect_equal(length(cov_pars_fit_dc), 2)
    pred_dc <- predict(gp_model_dc, group_data_pred = group, group_rand_coef_data_pred = x,
                       cluster_ids_pred = cluster_ids, predict_var = TRUE, predict_response = FALSE)
    for (cl_dc in clusters_dc) {
      idx_dc <- cluster_ids == cl_dc
      Z_cl_dc <- Z3[idx_dc, , drop = FALSE]
      prior_cov_cl_dc <- cov_pars_fit_dc[2] * (Z_cl_dc %*% t(Z_cl_dc))
      psi_cl_dc <- prior_cov_cl_dc + diag(cov_pars_fit_dc[1], sum(idx_dc))
      expect_lt(max(abs(pred_dc$mu[idx_dc] -
                          as.vector(prior_cov_cl_dc %*% solve(psi_cl_dc, y_dc[idx_dc])))),
                TOLERANCE_MEDIUM)
      expect_lt(max(abs(as.vector(pred_dc$var)[idx_dc] -
                          diag(prior_cov_cl_dc - prior_cov_cl_dc %*% solve(psi_cl_dc, prior_cov_cl_dc)))),
                TOLERANCE_MEDIUM)
    }
  })

  test_that("An error instead of a crash if the sparse Cholesky factor is too large for CHOLMOD ", {
    # Randomly crossed grouped random effects: the Cholesky factor of Sigma^-1 + Z^T W Z of the Laplace approximation
    #   has more than 2^31 - 1 nonzero entries, which the 32-bit integers of CHOLMOD cannot index. CHOLMOD finds this in
    #   the symbolic analysis (a few seconds), before the numerical factorization
    set.seed(1)
    num_levels <- 80000
    n <- 8 * num_levels
    group_data_large <- cbind(sample.int(num_levels, n, replace = TRUE), sample.int(num_levels, n, replace = TRUE))
    y_large <- as.numeric(runif(n) < 0.5)
    gp_model <- GPModel(group_data = group_data_large, likelihood = "bernoulli_logit",
                        matrix_inversion_method = "cholesky")
    expect_error(gp_model$neg_log_likelihood(cov_pars = c(1, 1), y = y_large),
                 "more nonzero entries than CHOLMOD can index")
  })

  test_that("A new fit of a loaded model uses the saved maximal number of iterations", {
    # Loading a model fits it with maxit = 0, and a new fit of the loaded model did not estimate the parameters.
    #   Further, its predictions and its log-likelihood remained those of the saved model
    y <- as.vector(Z1 %*% b1) + xi
    y_new <- 3 * y
    for (maxit in c(-999, 5)) {
      params <- DEFAULT_OPTIM_PARAMS
      params$maxit <- maxit
      # maxit = 5 gives a convergence warning
      capture.output(gp_model <- fitGPModel(group_data = group, y = y, params = params), file='NUL')
      filename <- tempfile(fileext = ".json")
      saveGPModel(gp_model, filename = filename)
      gp_model_loaded <- loadGPModel(filename = filename)
      expect_equal(gp_model_loaded$get_optim_params()$maxit, maxit)
      # The loaded model starts from the saved estimates
      gp_model$set_optim_params(params = list(init_cov_pars = gp_model$get_cov_pars()))
      gp_model$fit(y = y_new)
      gp_model_loaded$fit(y = y_new)
      expect_gt(gp_model_loaded$get_num_optim_iter(), 0)
      expect_equal(gp_model_loaded$get_num_optim_iter(), gp_model$get_num_optim_iter())
      expect_lt(sum(abs(gp_model_loaded$get_cov_pars() - gp_model$get_cov_pars())), TOLERANCE_STRICT)
      expect_lt(abs(gp_model_loaded$get_current_neg_log_likelihood() - gp_model$get_current_neg_log_likelihood()),
                TOLERANCE_STRICT)
      pred_loaded <- predict(gp_model_loaded, group_data_pred = c(1, 2, 3, -1), predict_var = TRUE)
      pred <- predict(gp_model, group_data_pred = c(1, 2, 3, -1), predict_var = TRUE)
      expect_lt(sum(abs(pred_loaded$mu - pred$mu)), TOLERANCE_STRICT)
      expect_lt(sum(abs(pred_loaded$var - pred$var)), TOLERANCE_STRICT)
    }
  })

  test_that("A fit with maxit = 0 returns the initial intercept", {
    # The intercept that the fit calculates if no initial coefficients are given was not returned, and the coefficients
    #   were uninitialized
    y <- 5 + as.vector(Z1 %*% b1) + xi
    capture.output( gp_model <- fitGPModel(group_data = group, y = y, X = X,
                                           params = list(maxit = 0, init_cov_pars = c(0.5, 1),
                                                         init_coef_aux_pars_from_iid_model = FALSE)), file = 'NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_coef()) - c(mean(y), 0))), TOLERANCE_STRICT)
    pred <- predict(gp_model, group_data_pred = -1, X_pred = matrix(c(1, 0.5), nrow = 1))
    expect_lt(abs(pred$mu - mean(y)), TOLERANCE_STRICT)
  })

}
