context("GPModel_gaussian_process")

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){
  
  TOLERANCE_ITERATIVE <- 1E-1
  TOLERANCE_LOOSE <- 1E-2
  TOLERANCE_MEDIUM <- 1e-3
  TOLERANCE_STRICT <- 1E-5
  # Some of the optimization problems below are non-convex, and a different compiler or standard library
  # does not reproduce floating point arithmetic bit-wise. The tight tolerances therefore only hold on the
  # reference platform on which the expected values were calculated. 'relax_tolerance*()' of
  # helper-tolerances.R relaxes them elsewhere and reports once per test run which of the two is in force.
  
  DEFAULT_OPTIM_PARAMS <- list(optimizer_cov = "gradient_descent",
                               lr_cov = 0.1, use_nesterov_acc = TRUE,
                               acc_rate_cov = 0.5, delta_rel_conv = 1E-6,
                               optimizer_coef = "gradient_descent", lr_coef = 0.1,
                               convergence_criterion = "relative_change_in_log_likelihood",
                               cg_delta_conv = 1E-6, cg_preconditioner_type = "predictive_process_plus_diagonal",
                               cg_max_num_it = 1000, cg_max_num_it_tridiag = 1000,
                               num_rand_vec_trace = 1000, reuse_rand_vec_trace = TRUE,
                               init_coef_aux_pars_from_iid_model = FALSE)
  DEFAULT_OPTIM_PARAMS_FISHER <- list(optimizer_cov = "fisher_scoring", delta_rel_conv = 1E-6,
                                      optimizer_coef = "gradient_descent", lr_coef = 0.1,
                                      convergence_criterion = "relative_change_in_log_likelihood",
                                      cg_delta_conv = 1E-6, cg_preconditioner_type = "predictive_process_plus_diagonal",
                                      cg_max_num_it = 1000, cg_max_num_it_tridiag = 1000,
                                      num_rand_vec_trace = 1000, reuse_rand_vec_trace = TRUE,
                                      seed_rand_vec_trace = 1,
                                      init_coef_aux_pars_from_iid_model = FALSE)
  OPTIM_PARAMS_BFGS <- list(optimizer_cov = "lbfgs", optimizer_coef = "lbfgs", maxit = 1000,
                            init_coef_aux_pars_from_iid_model = FALSE)
  
  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 2^32 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (22695477 * sim[i-1] + 1) %% mod_lcg
    return(sim / mod_lcg)
  }
  
  # Create data
  n <- 100 # number of samples
  # Simulate locations / features of GP
  d <- 2 # dimension of GP locations
  coords <- matrix(sim_rand_unif(n=n*d, init_c=0.1), ncol=d)
  D <- as.matrix(dist(coords))
  # Simulate GP
  sigma2_1 <- 1^2 # marginal variance of GP
  rho <- 0.1 # range parameter
  Sigma <- sigma2_1 * exp(-D/rho) + diag(1E-20,n)
  C <- t(chol(Sigma))
  b_1 <- qnorm(sim_rand_unif(n=n, init_c=0.8))
  eps <- as.vector(C %*% b_1)
  # Random coefficients
  Z_SVC <- matrix(sim_rand_unif(n=n*2, init_c=0.6), ncol=2) # covariate data for random coeffients
  colnames(Z_SVC) <- c("var1","var2")
  b_2 <- qnorm(sim_rand_unif(n=n, init_c=0.17))
  b_3 <- qnorm(sim_rand_unif(n=n, init_c=0.42))
  eps_svc <- as.vector(C %*% b_1 + Z_SVC[,1] * C %*% b_2 + Z_SVC[,2] * C %*% b_3)
  # Error term
  xi <- qnorm(sim_rand_unif(n=n, init_c=0.1)) / 5
  # Data for linear mixed effects model
  X <- cbind(rep(1,n),sin((1:n-n/2)^2*2*pi/n)) # design matrix / covariate data for fixed effect
  beta <- c(2,2) # regression coefficients
  # cluster_ids 
  cluster_ids <- c(rep(1,0.4*n),rep(2,0.6*n))
  # GP with multiple observations at the same locations
  coords_multiple <- matrix(sim_rand_unif(n=n*d/4, init_c=0.1), ncol=d)
  coords_multiple <- rbind(coords_multiple,coords_multiple,coords_multiple,coords_multiple)
  D_multiple <- as.matrix(dist(coords_multiple))
  Sigma_multiple <- sigma2_1*exp(-D_multiple/rho)+diag(1E-10,n)
  C_multiple <- t(chol(Sigma_multiple))
  b_multiple <- qnorm(sim_rand_unif(n=n, init_c=0.8))
  eps_multiple <- as.vector(C_multiple %*% b_multiple)
  
  test_that("Prediction does not leave state behind that changes later predictions", {

    y <- eps + xi
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", y = y,
                                           params = list(optimizer_cov = "fisher_scoring",
                                                         init_coef_aux_pars_from_iid_model = FALSE))
                    , file='NUL')
    training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    preds <- predict(gp_model, gp_coords_pred = coords, predict_var = TRUE, predict_response = FALSE)

    # Providing covariance parameters to predict() must not leave a factorization behind that is
    #   then reused by predict_training_data_random_effects() with the estimated parameters
    invisible(capture.output( predict(gp_model, gp_coords_pred = coords[1:3, ],
                                      cov_pars = 3 * as.numeric(gp_model$get_cov_pars()),
                                      predict_var = TRUE) , file='NUL'))
    training_data_random_effects_after <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    expect_lt(max(abs(training_data_random_effects_after - training_data_random_effects)), TOLERANCE_STRICT)

    # Sampling from the prior must not change the response data of the model and thus not the
    #   posterior predictions made afterwards
    prior_samples <- predict(gp_model, gp_coords_pred = coords[1:3, ], sample_prior = TRUE,
                             num_prior_samples = 2)$prior_samples
    expect_equal(dim(prior_samples), c(length(y), 2))
    expect_true(all(is.finite(prior_samples)))
    preds_after <- predict(gp_model, gp_coords_pred = coords, predict_var = TRUE, predict_response = FALSE)
    expect_lt(max(abs(preds_after$mu - preds$mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(as.vector(preds_after$var) - as.vector(preds$var))), TOLERANCE_STRICT)

  })

  test_that("Calculating standard errors of covariance parameters does not change later predictions ", {

    # The standard errors are calculated with the factorization on the original scale, the rest of the
    # code expects it on the transformed scale with the error variance factored out. Leaving the
    # factorization behind on the original scale changed the prior samples drawn afterwards
    y_se <- eps + xi
    for (gp_approx_se in c("none", "vecchia")) {
      capture.output( gp_model_se <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                                gp_approx = gp_approx_se, num_neighbors = n - 1,
                                                vecchia_ordering = "none", y = y_se,
                                                params = list(init_coef_aux_pars_from_iid_model = FALSE)),
                      file = 'NUL')
      cov_pars_se <- as.numeric(gp_model_se$get_cov_pars())
      capture.output( pred_se <- predict(gp_model_se, gp_coords_pred = coords[1:5, ], predict_var = TRUE,
                                         predict_response = FALSE), file = 'NUL')
      num_samples_se <- 2000
      capture.output( prior_before_se <- predict(gp_model_se, gp_coords_pred = coords[1:3, ], sample_prior = TRUE,
                                                 num_prior_samples = num_samples_se)$prior_samples, file = 'NUL')
      expect_equal(dim(prior_before_se), c(n, num_samples_se))
      invisible(gp_model_se$get_cov_pars(std_err = TRUE))
      capture.output( prior_after_se <- predict(gp_model_se, gp_coords_pred = coords[1:3, ], sample_prior = TRUE,
                                                num_prior_samples = num_samples_se)$prior_samples, file = 'NUL')
      capture.output( pred_after_se <- predict(gp_model_se, gp_coords_pred = coords[1:5, ], predict_var = TRUE,
                                               predict_response = FALSE), file = 'NUL')
      # The prior samples have the marginal variance of the Gaussian process
      expect_lt(abs(mean(prior_before_se^2) / cov_pars_se[2] - 1), TOLERANCE_ITERATIVE)
      expect_lt(abs(mean(prior_after_se^2) / cov_pars_se[2] - 1), TOLERANCE_ITERATIVE)
      # The posterior predictions must not change either
      expect_lt(max(abs(pred_after_se$mu - pred_se$mu)), TOLERANCE_STRICT)
      expect_lt(max(abs(as.vector(pred_after_se$var) - as.vector(pred_se$var))), TOLERANCE_STRICT)
    }
  })

  test_that("Repeated predictions with the same model give the same result ", {

    # The predictive variances of the full-scale approximations are estimated stochastically. The random
    # vectors have to depend only on the seed: drawing new ones at every call made a prediction that is
    # repeated with unchanged arguments return different predictive variances
    y_rp <- eps + xi
    cov_pars_rp <- c(0.05, sigma2_1, rho)
    coord_test_rp <- cbind(seq(0.05, 0.95, length.out = 20), seq(0.95, 0.05, length.out = 20))
    args_rp <- list(
      fitc = list(gp_approx = "fitc", num_ind_points = 20, ind_points_selection = "kmeans++",
                  matrix_inversion_method = "cholesky"),
      full_scale_tapering_cholesky = list(gp_approx = "full_scale_tapering", num_ind_points = 20,
                                          ind_points_selection = "kmeans++", cov_fct_taper_range = 0.3,
                                          cov_fct_taper_shape = 2, matrix_inversion_method = "cholesky"),
      full_scale_tapering_iterative = list(gp_approx = "full_scale_tapering", num_ind_points = 20,
                                           ind_points_selection = "kmeans++", cov_fct_taper_range = 0.3,
                                           cov_fct_taper_shape = 2, matrix_inversion_method = "iterative"))
    for (case_rp in names(args_rp)) {
      capture.output( gp_model_rp <- do.call(GPModel, c(list(gp_coords = coords, cov_function = "exponential"),
                                                        args_rp[[case_rp]])), file = 'NUL')
      capture.output( pred_rp_1 <- predict(gp_model_rp, y = y_rp, gp_coords_pred = coord_test_rp,
                                           cov_pars = cov_pars_rp, predict_var = TRUE), file = 'NUL')
      capture.output( pred_rp_2 <- predict(gp_model_rp, y = y_rp, gp_coords_pred = coord_test_rp,
                                           cov_pars = cov_pars_rp, predict_var = TRUE), file = 'NUL')
      expect_lt(sum(abs(pred_rp_1$mu - pred_rp_2$mu)), TOLERANCE_STRICT, label = paste0("predictive mean (", case_rp, ")"))
      expect_lt(sum(abs(as.vector(pred_rp_1$var) - as.vector(pred_rp_2$var))), TOLERANCE_STRICT,
                label = paste0("predictive variance (", case_rp, ")"))
    }
    # The inducing points of covariance functions with automatic relevance determination (ARD) are determined in the
    # coordinates scaled by the range parameters, anew for every prediction and likelihood evaluation with given
    # parameters. The random numbers for this have to depend only on the seed as well
    for (likelihood in c("gaussian", "bernoulli_probit")) {
      if (likelihood == "gaussian") {
        y_lik_rp <- y_rp
        cov_pars_ard_rp <- c(0.05, sigma2_1, rho, 2 * rho)
        gp_approx_rp <- c("fitc", "full_scale_vecchia")
      } else {
        # inducing points of a VIF approximation cannot be selected at random for a non-Gaussian likelihood
        y_lik_rp <- as.numeric(y_rp > mean(y_rp))
        cov_pars_ard_rp <- c(sigma2_1, rho, 2 * rho)
        gp_approx_rp <- "fitc"
      }
      for (gp_approx in gp_approx_rp) {
        for (ind_points_selection in c("cover_tree", "random")) {
          label_rp <- paste(likelihood, gp_approx, ind_points_selection)
          capture.output( gp_model_rp <- GPModel(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5,
                                                 likelihood = likelihood, gp_approx = gp_approx, num_ind_points = 20,
                                                 ind_points_selection = ind_points_selection), file = 'NUL')
          nll_rp_1 <- gp_model_rp$neg_log_likelihood(cov_pars = cov_pars_ard_rp, y = y_lik_rp)
          nll_rp_2 <- gp_model_rp$neg_log_likelihood(cov_pars = cov_pars_ard_rp, y = y_lik_rp)
          expect_lt(abs(nll_rp_1 - nll_rp_2), TOLERANCE_STRICT, label = paste("likelihood", label_rp))
          capture.output( pred_rp_1 <- predict(gp_model_rp, y = y_lik_rp, gp_coords_pred = coord_test_rp,
                                               cov_pars = cov_pars_ard_rp, predict_var = TRUE), file = 'NUL')
          capture.output( pred_rp_2 <- predict(gp_model_rp, y = y_lik_rp, gp_coords_pred = coord_test_rp,
                                               cov_pars = cov_pars_ard_rp, predict_var = TRUE), file = 'NUL')
          expect_lt(sum(abs(pred_rp_1$mu - pred_rp_2$mu)), TOLERANCE_STRICT, label = paste("predictive mean", label_rp))
          expect_lt(sum(abs(pred_rp_1$var - pred_rp_2$var)), TOLERANCE_STRICT,
                    label = paste("predictive variance", label_rp))
        }
      }
    }

  })

  test_that("Likelihood evaluations and predictions with given parameters do not depend on earlier ones ", {

    # The 'kmeans++' algorithm determines the inducing points of a covariance function with range parameters for
    # different coordinates in the coordinates scaled by the range parameters. It starts at the initial inducing points
    # of the model and not at the inducing points of an earlier evaluation. The space-time grid of 'space_time_kmeans++'
    # is not redetermined. It was scaled anew at every evaluation, so that even two evaluations with the same parameters
    # gave different results
    coords_st <- cbind(rep(1:10, each = 10) / 10, coords)
    y_st <- eps + xi
    coords_pred_st <- cbind(c(0.25, 0.55, 0.95), coords[1:3, ])
    cov_pars_A <- c(0.05, 1, 0.5, 0.2)
    cov_pars_B <- c(0.05, 1, 0.1, 1)
    for (gp_approx in c("fitc", "full_scale_vecchia")) {
      for (ind_points_selection in c("kmeans++", "space_time_kmeans++")) {
        label <- paste(gp_approx, ind_points_selection)
        args <- list(gp_coords = coords_st, cov_function = "matern_space_time", cov_fct_shape = 1.5,
                     gp_approx = gp_approx, num_ind_points = 15, ind_points_selection = ind_points_selection)
        if (gp_approx == "full_scale_vecchia") {
          args <- c(args, list(num_neighbors = 10, vecchia_ordering = "none"))
        }
        capture.output( gp_model <- do.call(GPModel, args), file = 'NUL')
        nll <- sapply(list(cov_pars_A, cov_pars_A, cov_pars_B, cov_pars_A),
                      function(cov_pars) gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_st))
        expect_lt(abs(nll[2] - nll[1]), TOLERANCE_STRICT, label = label)
        expect_lt(abs(nll[4] - nll[1]), TOLERANCE_STRICT, label = label)
        pred <- lapply(list(cov_pars_A, cov_pars_B, cov_pars_A),
                       function(cov_pars) predict(gp_model, y = y_st, gp_coords_pred = coords_pred_st,
                                                  cov_pars = cov_pars, predict_var = TRUE))
        expect_lt(max(abs(pred[[3]]$mu - pred[[1]]$mu)), TOLERANCE_STRICT, label = label)
        expect_lt(max(abs(pred[[3]]$var - pred[[1]]$var)), TOLERANCE_STRICT, label = label)
      }
    }

  })

  test_that("Randomly selected inducing points are the same after an estimation, for given parameters, and after loading ", {

    # Randomly selected inducing points do not depend on the scaling of the coordinates by the range parameters and are thus not
    # redetermined. They were drawn anew during the estimation, so that the predictions of the estimated model differed from
    # those with the estimated parameters given and from those of a loaded model
    y_ri <- eps + xi
    coords_pred_ri <- coords[1:5, ] + 0.01
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5,
                                           gp_approx = "fitc", num_ind_points = 20, ind_points_selection = "random",
                                           y = y_ri, params = list(maxit = 20)), file = 'NUL')
    pred <- predict(gp_model, gp_coords_pred = coords_pred_ri, predict_var = TRUE)
    pred_given_pars <- predict(gp_model, gp_coords_pred = coords_pred_ri, cov_pars = gp_model$get_cov_pars(), y = y_ri,
                               predict_var = TRUE)
    filename <- tempfile(fileext = ".json")
    saveGPModel(gp_model, filename = filename)
    capture.output( gp_model_loaded <- loadGPModel(filename = filename), file = 'NUL')
    pred_loaded <- predict(gp_model_loaded, gp_coords_pred = coords_pred_ri, predict_var = TRUE)
    for (pred_other in list(pred_given_pars, pred_loaded)) {
      expect_lt(max(abs(pred_other$mu - pred$mu)), TOLERANCE_STRICT)
      expect_lt(max(abs(pred_other$var - pred$var)), TOLERANCE_STRICT)
    }

  })

  test_that("Inducing points of 'kmeans++' are the same after an estimation, for given parameters, after loading, and for the same data ", {

    # The 'kmeans++' algorithm determines the inducing points of a covariance function with automatic relevance
    # determination (ARD) in the coordinates scaled by the range parameters. It started at the inducing points of the
    # previous determination, so that the inducing points depended on the path of the estimation, and a model with the
    # estimated parameters, a loaded model, and a model whose data had been replaced by the same data used other inducing
    # points
    y_km <- eps + xi
    coords_pred_km <- coords[1:5, ] + 0.01
    args_km <- list(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5, gp_approx = "fitc",
                    num_ind_points = 20, ind_points_selection = "kmeans++")
    for (optimizer_cov in c("lbfgs", "gradient_descent")) {
      capture.output( gp_model <- do.call(GPModel, args_km), file = 'NUL')
      capture.output( gp_model$fit(y = y_km, params = list(optimizer_cov = optimizer_cov)), file = 'NUL')
      pred <- predict(gp_model, gp_coords_pred = coords_pred_km, predict_var = TRUE)
      cov_pars_km <- gp_model$get_cov_pars()
      capture.output( gp_model_given_pars <- do.call(GPModel, args_km), file = 'NUL')
      nll_given_pars <- gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_km, y = y_km)
      expect_lt(abs(nll_given_pars - gp_model$get_current_neg_log_likelihood()), TOLERANCE_STRICT, label = optimizer_cov)
      pred_given_pars <- predict(gp_model_given_pars, y = y_km, gp_coords_pred = coords_pred_km, cov_pars = cov_pars_km,
                                 predict_var = TRUE)
      filename <- tempfile(fileext = ".json")
      saveGPModel(gp_model, filename = filename)
      capture.output( gp_model_loaded <- loadGPModel(filename = filename), file = 'NUL')
      pred_loaded <- predict(gp_model_loaded, gp_coords_pred = coords_pred_km, predict_var = TRUE)
      capture.output( gp_model$set_conditioning_data(y = y_km, gp_coords = coords), file = 'NUL')
      pred_same_data <- predict(gp_model, gp_coords_pred = coords_pred_km, predict_var = TRUE)
      for (pred_other in list(pred_given_pars, pred_loaded, pred_same_data)) {
        expect_lt(max(abs(pred_other$mu - pred$mu)), TOLERANCE_STRICT, label = optimizer_cov)
        expect_lt(max(abs(pred_other$var - pred$var)), TOLERANCE_STRICT, label = optimizer_cov)
      }
    }

  })

  test_that("A likelihood evaluation does not change the response variable data of the model ", {

    # The response variable data and the offset of a likelihood evaluation are used only for this evaluation. Later
    # predictions and a saved model use the response variable data with which the model has been estimated
    y_gauss_ll <- eps + xi
    coords_pred_ll <- coords[1:5, ] + 0.01
    for (likelihood in c("gaussian", "bernoulli_probit")) {
      if (likelihood == "gaussian") {
        y_ll <- y_gauss_ll
      } else {
        y_ll <- as.numeric(y_gauss_ll > mean(y_gauss_ll))
      }
      capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", likelihood = likelihood,
                                             y = y_ll, params = OPTIM_PARAMS_BFGS), file = 'NUL')
      cov_pars_ll <- gp_model$get_cov_pars()
      pred <- predict(gp_model, gp_coords_pred = coords_pred_ll, predict_var = TRUE)
      gp_model$neg_log_likelihood(cov_pars = cov_pars_ll, y = rev(y_ll))
      if (likelihood == "gaussian") {
        gp_model$neg_log_likelihood(cov_pars = cov_pars_ll, y = y_ll, fixed_effects = sin(1:n))
      }
      pred_after <- predict(gp_model, gp_coords_pred = coords_pred_ll, predict_var = TRUE)
      expect_lt(max(abs(pred_after$mu - pred$mu)), TOLERANCE_STRICT, label = likelihood)
      expect_lt(max(abs(pred_after$var - pred$var)), TOLERANCE_STRICT, label = likelihood)
      expect_equal(gp_model$model_to_list()$y, y_ll, label = likelihood)
    }

  })

  test_that("A response variable or an offset given for a prediction does not change later predictions ", {

    # The response variable data and the offset of a prediction are used only for this prediction. They replaced the
    # response variable data of the model, so that later predictions and a saved model used them
    y_gauss_po <- eps + xi
    coords_pred_po <- coords[1:5, ] + 0.01
    for (likelihood in c("gaussian", "bernoulli_probit")) {
      if (likelihood == "gaussian") {
        y_po <- y_gauss_po
      } else {
        y_po <- as.numeric(y_gauss_po > mean(y_gauss_po))
      }
      capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", likelihood = likelihood,
                                             y = y_po, params = OPTIM_PARAMS_BFGS), file = 'NUL')
      pred <- predict(gp_model, gp_coords_pred = coords_pred_po, predict_var = TRUE)
      invisible(predict(gp_model, gp_coords_pred = coords_pred_po, y = rev(y_po)))
      if (likelihood == "gaussian") {
        invisible(predict(gp_model, gp_coords_pred = coords_pred_po, offset = sin(1:n)))
        invisible(predict_training_data_random_effects(gp_model, offset = sin(1:n)))
      }
      pred_after <- predict(gp_model, gp_coords_pred = coords_pred_po, predict_var = TRUE)
      expect_lt(max(abs(pred_after$mu - pred$mu)), TOLERANCE_STRICT, label = likelihood)
      expect_lt(max(abs(pred_after$var - pred$var)), TOLERANCE_STRICT, label = likelihood)
      expect_equal(gp_model$model_to_list()$y, y_po, label = likelihood)
    }

  })

  test_that("A model without response variable data keeps the original one of a likelihood evaluation or a prediction ", {

    # A Gaussian model that has not been estimated keeps the response variable data of a likelihood evaluation or a
    # prediction, but not an offset of that call. A later prediction with an offset subtracts the offset from the original
    # response variable data, which had not been kept (segmentation fault). An offset of the first call was kept for later
    # predictions without an offset
    y_kr <- eps + xi
    offset_kr <- 0.4 + 0.2 * coords[, 2]
    cov_pars_kr <- c(0.1, sigma2_1, rho)
    coords_pred_kr <- coords[1:5, ] + 0.01
    offsets_kr <- list(NULL, offset_kr)
    pred_ref <- lapply(offsets_kr, function(offset) {
      predict(GPModel(gp_coords = coords, cov_function = "exponential"), y = y_kr, offset = offset,
              gp_coords_pred = coords_pred_kr, cov_pars = cov_pars_kr, predict_var = TRUE)
    })
    for (first_call in c("likelihood", "prediction")) {
      for (first_offset in offsets_kr) {
        label <- paste(first_call, is.null(first_offset))
        gp_model <- GPModel(gp_coords = coords, cov_function = "exponential")
        if (first_call == "likelihood") {
          invisible(gp_model$neg_log_likelihood(cov_pars = cov_pars_kr, y = y_kr, fixed_effects = first_offset))
        } else {
          invisible(predict(gp_model, y = y_kr, offset = first_offset, gp_coords_pred = coords_pred_kr,
                            cov_pars = cov_pars_kr))
        }
        for (i in seq_along(offsets_kr)) {
          pred <- predict(gp_model, offset = offsets_kr[[i]], gp_coords_pred = coords_pred_kr, cov_pars = cov_pars_kr,
                          predict_var = TRUE)
          expect_lt(max(abs(pred$mu - pred_ref[[i]]$mu)), TOLERANCE_STRICT, label = label)
          expect_lt(max(abs(pred$var - pred_ref[[i]]$var)), TOLERANCE_STRICT, label = label)
        }
        expect_equal(gp_model$get_response_data(), y_kr, label = label)
      }
    }

  })

  test_that("Gradient descent and Fisher scoring end with the inducing points of the estimated parameters ", {

    # The inducing points of a covariance function with automatic relevance determination (ARD) are redetermined in some
    # iterations in the coordinates scaled by the range parameters. With the convergence criterion
    # 'relative_change_in_parameters', the covariance matrix was not factorized for the new inducing points, so that the
    # next gradient and the predictions of the estimated model used a factorization for other inducing points (crashes).
    # When the maximal number of iterations was reached, the inducing points could stem from an earlier iteration, so
    # that the likelihood and the predictions of the estimated model differed from those for the estimated parameters
    y_ip <- eps + xi
    coords_pred_ip <- coords[1:5, ] + 0.01
    cases_ip <- list(list(optimizer_cov = "gradient_descent", convergence_criterion = "relative_change_in_parameters",
                          maxit = 100, gp_approx = "fitc"),
                     list(optimizer_cov = "fisher_scoring", convergence_criterion = "relative_change_in_parameters",
                          maxit = 100, gp_approx = "fitc"),
                     list(optimizer_cov = "gradient_descent", convergence_criterion = "relative_change_in_log_likelihood",
                          maxit = 5, gp_approx = "full_scale_tapering"))
    for (case_ip in cases_ip) {
      label_ip <- paste(case_ip, collapse = " ")
      args_ip <- list(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5, gp_approx = case_ip$gp_approx,
                      ind_points_selection = "cover_tree", cover_tree_radius = 0.85, matrix_inversion_method = "cholesky")
      if (case_ip$gp_approx == "full_scale_tapering") {
        args_ip$cover_tree_radius <- 1
        args_ip$cov_fct_taper_range <- 0.3
      }
      capture.output( gp_model <- do.call(GPModel, args_ip), file = 'NUL')
      capture.output( gp_model$fit(y = y_ip, params = list(optimizer_cov = case_ip$optimizer_cov, maxit = case_ip$maxit,
                                                           convergence_criterion = case_ip$convergence_criterion,
                                                           init_cov_pars = c(0.1, 1, 0.1, 0.1))), file = 'NUL')
      cov_pars_ip <- gp_model$get_cov_pars()
      capture.output( gp_model_given_pars <- do.call(GPModel, args_ip), file = 'NUL')
      nll_given_pars <- gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_ip, y = y_ip)
      pred_given_pars <- predict(gp_model_given_pars, y = y_ip, gp_coords_pred = coords_pred_ip, cov_pars = cov_pars_ip,
                                 predict_var = TRUE)
      pred <- predict(gp_model, gp_coords_pred = coords_pred_ip, predict_var = TRUE)
      expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_given_pars), TOLERANCE_STRICT, label = label_ip)
      expect_lt(max(abs(pred$mu - pred_given_pars$mu)), TOLERANCE_STRICT, label = label_ip)
      expect_lt(max(abs(pred$var - pred_given_pars$var)), TOLERANCE_STRICT, label = label_ip)
    }

  })

  test_that("Estimates and predictions are those for the final inducing points of 'kmeans++' ", {

    # The inducing points of a covariance function with automatic relevance determination (ARD) are determined for the
    # estimated parameters at the end of an estimation. Gradient descent and Fisher scoring could stop after a
    # redetermination in a certain iteration without this, and 'lbfgs' at its initial values (all covariance parameters
    # fixed), so that the likelihood and the predictions of the estimated model differed from those for the estimated
    # parameters. Further, gradient descent and Fisher scoring did not estimate the regression coefficients and the error
    # variance for the final inducing points. The likelihood is quadratic in the coefficients, which gives the generalized
    # least squares estimate, and the best common scale of the variances has a closed form
    y_fi <- eps + xi + 0.5 * coords[, 1]
    X_fi <- cbind(1, coords[, 1])
    coords_pred_fi <- coords[1:5, ] + 0.01
    X_pred_fi <- cbind(1, coords_pred_fi[, 1])
    args_fi <- list(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5, gp_approx = "fitc",
                    num_ind_points = 20, ind_points_selection = "kmeans++")
    gls_coef <- function(nll_coef) {
      nll_0 <- nll_coef(c(0, 0))
      nll_plus <- c(nll_coef(c(1, 0)), nll_coef(c(0, 1)))
      nll_minus <- c(nll_coef(c(-1, 0)), nll_coef(c(0, -1)))
      hessian <- diag(nll_plus + nll_minus - 2 * nll_0)
      hessian[1, 2] <- hessian[2, 1] <- nll_coef(c(1, 1)) - sum(nll_plus) + nll_0
      solve(hessian, (nll_minus - nll_plus) / 2)
    }
    cases_fi <- list(list(optimizer_cov = "gradient_descent", fixed = FALSE),
                     list(optimizer_cov = "fisher_scoring", fixed = FALSE),
                     list(optimizer_cov = "gradient_descent", fixed = TRUE),
                     list(optimizer_cov = "lbfgs", fixed = TRUE))
    for (case_fi in cases_fi) {
      for (seed in c(4, 7)) {
        label <- paste(case_fi$optimizer_cov, case_fi$fixed, seed)
        params <- list(optimizer_cov = case_fi$optimizer_cov, optimizer_coef = "wls", init_cov_pars = c(0.1, 1, 0.15, 0.3))
        if (case_fi$fixed) {
          params$estimate_cov_par_index <- rep(0, 4)
        }
        capture.output( gp_model <- do.call(GPModel, c(args_fi, list(seed = seed))), file = 'NUL')
        capture.output( gp_model$fit(y = y_fi, X = X_fi, params = params), file = 'NUL')
        cov_pars_fi <- as.vector(gp_model$get_cov_pars())
        coef_fi <- as.vector(gp_model$get_coef())
        capture.output( gp_model_given_pars <- do.call(GPModel, c(args_fi, list(seed = seed))), file = 'NUL')
        nll_coef <- function(coef) {
          gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_fi, y = y_fi, fixed_effects = as.vector(X_fi %*% coef))
        }
        expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_coef(coef_fi)), TOLERANCE_STRICT, label = label)
        expect_lt(nll_coef(coef_fi) - nll_coef(gls_coef(nll_coef)), TOLERANCE_STRICT, label = label)
        if (!case_fi$fixed) {
          nll_scale <- function(scale) {
            gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_fi * c(scale, scale, 1, 1), y = y_fi,
                                                   fixed_effects = as.vector(X_fi %*% coef_fi))
          }
          best_scale <- 4 * (n / 2 * log(2) - (nll_scale(2) - nll_scale(1))) / n
          expect_lt(abs(best_scale - 1), TOLERANCE_STRICT, label = label)
        }
        pred <- predict(gp_model, gp_coords_pred = coords_pred_fi, X_pred = X_pred_fi, predict_var = TRUE)
        pred_given_pars <- predict(gp_model_given_pars, y = y_fi, offset = as.vector(X_fi %*% coef_fi),
                                   offset_pred = as.vector(X_pred_fi %*% coef_fi), gp_coords_pred = coords_pred_fi,
                                   cov_pars = cov_pars_fi, predict_var = TRUE)
        expect_lt(max(abs(pred$mu - pred_given_pars$mu)), TOLERANCE_STRICT, label = label)
        expect_lt(max(abs(pred$var - pred_given_pars$var)), TOLERANCE_STRICT, label = label)
      }
    }

  })

  test_that("Estimated parameters are optimal for the inducing points of 'kmeans++' of the estimated model ", {

    # The inducing points of 'kmeans++' for a covariance function with automatic relevance determination (ARD) were
    # drawn anew for the estimated parameters at the end of an estimation, so that the parameters had been estimated for
    # other inducing points, also if the inducing points do not depend on the estimated parameters (here, only the
    # marginal variance is estimated). 'nelder_mead' and 'adam' returned other parameters than those of the last
    # redetermination of the inducing points, and 'nelder_mead' stopped after the first redetermination
    y_op <- eps + xi
    coords_pred_op <- coords[1:5, ] + 0.01
    args_op <- list(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5, gp_approx = "fitc",
                    num_ind_points = 20, ind_points_selection = "kmeans++")
    cov_pars_op <- function(gp_var) c(0.04, gp_var, 0.05, 0.3)
    for (optimizer_cov in c("lbfgs", "gradient_descent")) {
      for (seed in c(2, 6, 8)) {
        label <- paste(optimizer_cov, seed)
        capture.output( gp_model <- do.call(GPModel, c(args_op, list(seed = seed))), file = 'NUL')
        capture.output( gp_model$fit(y = y_op, params = list(optimizer_cov = optimizer_cov, init_cov_pars = cov_pars_op(1),
                                                             estimate_cov_par_index = c(0, 1, 0, 0))), file = 'NUL')
        capture.output( gp_model_given_pars <- do.call(GPModel, c(args_op, list(seed = seed))), file = 'NUL')
        nll_gp_var <- function(gp_var) gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_op(gp_var), y = y_op)
        nll_fit <- nll_gp_var(gp_model$get_cov_pars()[2])
        expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_fit), TOLERANCE_STRICT, label = label)
        expect_lt(nll_fit - optimize(nll_gp_var, c(0.05, 10), tol = 1e-8)$objective, TOLERANCE_MEDIUM, label = label)
      }
    }
    for (optimizer_cov in c("nelder_mead", "adam")) {
      for (seed in 1:2) {
        label <- paste(optimizer_cov, seed)
        capture.output( gp_model <- do.call(GPModel, c(args_op, list(seed = seed))), file = 'NUL')
        capture.output( gp_model$fit(y = y_op, params = list(optimizer_cov = optimizer_cov, init_cov_pars = c(0.1, 1, 0.15, 0.3))),
                        file = 'NUL')
        cov_pars_fit <- gp_model$get_cov_pars()
        capture.output( gp_model_given_pars <- do.call(GPModel, c(args_op, list(seed = seed))), file = 'NUL')
        nll_given_pars <- gp_model_given_pars$neg_log_likelihood(cov_pars = cov_pars_fit, y = y_op)
        expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_given_pars), TOLERANCE_STRICT, label = label)
        pred <- predict(gp_model, gp_coords_pred = coords_pred_op, predict_var = TRUE)
        pred_given_pars <- predict(gp_model_given_pars, y = y_op, gp_coords_pred = coords_pred_op, cov_pars = cov_pars_fit,
                                   predict_var = TRUE)
        expect_lt(max(abs(pred$mu - pred_given_pars$mu)), TOLERANCE_STRICT, label = label)
        expect_lt(max(abs(pred$var - pred_given_pars$var)), TOLERANCE_STRICT, label = label)
      }
    }

  })

  test_that("Repeated predictions with the same given parameters reuse the factorization ", {

    # The covariance matrix is factorized once for the parameters of a prediction and reused by later predictions with the
    # same parameters, also when they are given (as for a loaded model). Predictions with other parameters factorize it anew
    y_rf <- eps + xi
    coords_pred_rf <- coords[1:5, ] + 0.01
    cov_pars_A <- c(0.1, sigma2_1, rho)
    cov_pars_B <- c(0.05, sigma2_1, 2 * rho)
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", y = y_rf,
                                           params = list(maxit = 0, init_cov_pars = cov_pars_A)), file = 'NUL')
    pred_ref <- lapply(list(cov_pars_A, cov_pars_B), function(cov_pars) {
      predict(GPModel(gp_coords = coords, cov_function = "exponential"), y = y_rf, gp_coords_pred = coords_pred_rf,
              cov_pars = cov_pars, predict_var = TRUE)
    })
    pred <- lapply(list(cov_pars_A, cov_pars_B, cov_pars_B, cov_pars_A, cov_pars_A), function(cov_pars) {
      predict(gp_model, gp_coords_pred = coords_pred_rf, cov_pars = cov_pars, predict_var = TRUE)
    })
    for (i in seq_along(pred)) {
      i_ref <- c(1, 2, 2, 1, 1)[i]
      expect_lt(max(abs(pred[[i]]$mu - pred_ref[[i_ref]]$mu)), TOLERANCE_STRICT, label = i)
      expect_lt(max(abs(pred[[i]]$var - pred_ref[[i_ref]]$var)), TOLERANCE_STRICT, label = i)
    }
    # predictions of training data random effects record their factorization as well
    re_ref <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    pred_after_re <- predict(gp_model, gp_coords_pred = coords_pred_rf, predict_var = TRUE)
    expect_lt(max(abs(pred_after_re$mu - pred_ref[[1]]$mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(pred_after_re$var - pred_ref[[1]]$var)), TOLERANCE_STRICT)
    invisible(predict(gp_model, gp_coords_pred = coords_pred_rf, cov_pars = cov_pars_B))
    expect_lt(max(abs(predict_training_data_random_effects(gp_model, predict_var = TRUE) - re_ref)), TOLERANCE_STRICT)

  })

  test_that("Inducing points of a cover tree are the same after an estimation and for the estimated parameters ", {

    # The cover tree that determines the inducing points of a covariance function with automatic relevance determination
    # (ARD) in the scaled coordinates draws random numbers. During the estimation, they depended on the earlier draws, so
    # that a likelihood evaluation or a prediction with the estimated parameters used other inducing points than the
    # estimated model and changed its later predictions. For smaller radii, the random numbers do not change the inducing
    # points of these data. The initial values are given since the default ones are calculated from the inducing points, and
    # in the unscaled coordinates, the cover tree finds only one
    y_ct <- eps + xi
    coords_pred_ct <- coords[1:5, ] + 0.01
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern_ard", cov_fct_shape = 1.5,
                                           gp_approx = "fitc", ind_points_selection = "cover_tree", y = y_ct,
                                           params = c(OPTIM_PARAMS_BFGS, list(init_cov_pars = c(0.1, 1, 0.1, 0.1)))),
                    file = 'NUL')
    pred <- predict(gp_model, gp_coords_pred = coords_pred_ct, predict_var = TRUE)
    cov_pars_ct <- gp_model$get_cov_pars()
    nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars_ct, y = y_ct)
    expect_lt(abs(nll - gp_model$get_current_neg_log_likelihood()), TOLERANCE_STRICT)
    pred_given_pars <- predict(gp_model, gp_coords_pred = coords_pred_ct, cov_pars = cov_pars_ct, predict_var = TRUE)
    pred_after <- predict(gp_model, gp_coords_pred = coords_pred_ct, predict_var = TRUE)
    for (pred_other in list(pred_given_pars, pred_after)) {
      expect_lt(max(abs(pred_other$mu - pred$mu)), TOLERANCE_STRICT)
      expect_lt(max(abs(pred_other$var - pred$var)), TOLERANCE_STRICT)
    }

  })

  test_that("Sampling from the prior does not change the state of a full-scale Vecchia model ", {

    # Prior samples of the latent process need Vecchia factors without the nugget effect. They must not
    # replace the factors of the observed process, which are cached and reused by later calculations
    y_ps <- eps + xi
    capture.output( gp_model_ps <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                              gp_approx = "full_scale_vecchia", num_neighbors = 15,
                                              num_ind_points = 10, ind_points_selection = "random",
                                              vecchia_ordering = "none", y = y_ps,
                                              params = OPTIM_PARAMS_BFGS), file = 'NUL')
    cov_pars_ps <- as.numeric(gp_model_ps$get_cov_pars())
    pred_ps <- predict(gp_model_ps, gp_coords_pred = coords[1:5, ], predict_var = TRUE,
                       predict_response = FALSE)
    num_samples_ps <- 30000
    latent_ps <- predict(gp_model_ps, gp_coords_pred = coords[1:3, ], sample_prior = TRUE,
                         num_prior_samples = num_samples_ps,
                         predict_response = FALSE)$prior_samples
    expect_equal(dim(latent_ps), c(n, num_samples_ps))
    expect_lt(abs(mean(latent_ps^2) / cov_pars_ps[2] - 1), TOLERANCE_ITERATIVE)
    # the predictions must not change after the prior has been sampled
    pred_after_ps <- predict(gp_model_ps, gp_coords_pred = coords[1:5, ], predict_var = TRUE,
                             predict_response = FALSE)
    expect_lt(max(abs(pred_after_ps$mu - pred_ps$mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(as.vector(pred_after_ps$var) - as.vector(pred_ps$var))), TOLERANCE_STRICT)
    # prior samples of the observed process drawn afterwards still contain the nugget effect
    response_ps <- predict(gp_model_ps, gp_coords_pred = coords[1:3, ], sample_prior = TRUE,
                           num_prior_samples = num_samples_ps,
                           predict_response = TRUE)$prior_samples
    expect_lt(abs(mean(response_ps^2) / (cov_pars_ps[1] + cov_pars_ps[2]) - 1), TOLERANCE_ITERATIVE)

  })

  test_that("An error when sampling from the prior does not change the response data of the model ", {

    # Prior sampling is not implemented for the latent Vecchia prediction types and stops with an error. This must
    # leave the response data of the model unchanged, both for a model with response data, whose later predictions
    # must not change, and for a model without, which must still have none afterwards
    y_er <- eps + xi
    capture.output( gp_model_er <- fitGPModel(gp_coords = coords, cov_function = "exponential", gp_approx = "vecchia",
                                              num_neighbors = 20, vecchia_ordering = "none", y = y_er,
                                              params = OPTIM_PARAMS_BFGS), file = 'NUL')
    pred_er <- predict(gp_model_er, gp_coords_pred = coords[1:5, ], predict_var = TRUE)
    gp_model_er$set_prediction_data(vecchia_pred_type = "latent_order_obs_first_cond_obs_only")
    expect_error(predict(gp_model_er, gp_coords_pred = coords[1:3, ], sample_prior = TRUE, num_prior_samples = 2))
    gp_model_er$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only")
    pred_after_er <- predict(gp_model_er, gp_coords_pred = coords[1:5, ], predict_var = TRUE)
    expect_lt(max(abs(pred_after_er$mu - pred_er$mu)), TOLERANCE_STRICT)
    expect_lt(max(abs(pred_after_er$var - pred_er$var)), TOLERANCE_STRICT)
    capture.output( gp_model_er <- GPModel(gp_coords = coords, cov_function = "exponential", gp_approx = "vecchia",
                                           num_neighbors = 20, vecchia_ordering = "none"), file = 'NUL')
    gp_model_er$set_prediction_data(vecchia_pred_type = "latent_order_obs_first_cond_obs_only")
    expect_error(predict(gp_model_er, gp_coords_pred = coords[1:3, ], cov_pars = c(0.1, sigma2_1, rho),
                         sample_prior = TRUE, num_prior_samples = 2))
    gp_model_er$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only")
    expect_error(predict(gp_model_er, gp_coords_pred = coords[1:3, ], cov_pars = c(0.1, sigma2_1, rho)),
                 "Response variable data is not provided")

  })

  test_that("Repeated predictive variances of a Vecchia-Laplace approximation with iterative methods are the same ", {

    # The predictive variances are estimated by simulation. The random vectors have to depend only on the seed
    y_rv <- as.numeric(sim_rand_unif(n = n, init_c = 0.4321) < pnorm(eps))
    capture.output( gp_model_rv <- GPModel(gp_coords = coords, cov_function = "exponential", likelihood = "bernoulli_probit",
                                           gp_approx = "vecchia", num_neighbors = 20, vecchia_ordering = "none",
                                           matrix_inversion_method = "iterative"), file = 'NUL')
    coord_test_rv <- cbind(seq(0.05, 0.95, length.out = 10), seq(0.95, 0.05, length.out = 10))
    for (pred_type_rv in c("latent_order_obs_first_cond_obs_only", "latent_order_obs_first_cond_all")) {
      gp_model_rv$set_prediction_data(vecchia_pred_type = pred_type_rv, nsim_var_pred = 100)
      capture.output( pred_rv_1 <- predict(gp_model_rv, y = y_rv, gp_coords_pred = coord_test_rv, cov_pars = c(sigma2_1, rho),
                                           predict_var = TRUE, predict_response = FALSE), file = 'NUL')
      capture.output( pred_rv_2 <- predict(gp_model_rv, y = y_rv, gp_coords_pred = coord_test_rv, cov_pars = c(sigma2_1, rho),
                                           predict_var = TRUE, predict_response = FALSE), file = 'NUL')
      expect_equal(pred_rv_2$mu, pred_rv_1$mu)
      expect_equal(pred_rv_2$var, pred_rv_1$var)
    }

  })

}
