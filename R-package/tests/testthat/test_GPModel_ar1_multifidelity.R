context("GPModel_ar1_multifidelity")

# Non-convex / stochastic optimization: a different compiler or standard library (e.g. clang + libc++ on
# Linux, used by the sanitizer containers of R-hub and CRAN) can converge to a different stationary point
# with practically the same likelihood.
# The tight tolerances below therefore only hold on the reference platform on which the expected
# values were calculated. 'relax_tolerance*()' of helper-tolerances.R relaxes them elsewhere and
# reports once per test run which of the two is in force.

if (Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS") {

  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 2^32 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (22695477 * sim[i-1] + 1) %% mod_lcg
    return(sim / mod_lcg)
  }

  ar1_mf_exponential_covariance <- function(gp_coords, cov_pars) {
    fidelity <- gp_coords[, ncol(gp_coords)]
    coords <- gp_coords[, -ncol(gp_coords), drop = FALSE]
    distance <- as.matrix(dist(coords))
    covariance_low <- cov_pars[1] * exp(-distance / cov_pars[2])
    covariance_discrepancy <- cov_pars[3] * exp(-distance / cov_pars[4])
    loading <- ifelse(fidelity == 0, 1, cov_pars[5])
    covariance_low * outer(loading, loading) + covariance_discrepancy * outer(fidelity, fidelity)
  }

  gaussian_nll_ar1_mf <- function(y, gp_coords, cov_pars) {
    covariance <- ar1_mf_exponential_covariance(gp_coords, cov_pars[-1])
    covariance <- covariance + cov_pars[1] * diag(length(y))
    L <- t(chol(covariance))
    y_tilde <- forwardsolve(L, y)
    as.numeric(0.5 * crossprod(y_tilde) + sum(log(diag(L))) + length(y) / 2 * log(2 * pi))
  }

  ar1_mf_combine <- function(gp_coords, cov_low, cov_discrepancy, rho) {
    fidelity <- gp_coords[, ncol(gp_coords)]
    loading <- ifelse(fidelity == 0, 1, rho)
    cov_low * outer(loading, loading) + cov_discrepancy * outer(fidelity, fidelity)
  }

  gaussian_nll_from_cov <- function(y, error_var, covariance) {
    covariance <- covariance + error_var * diag(length(y))
    L <- t(chol(covariance))
    y_tilde <- forwardsolve(L, y)
    as.numeric(0.5 * crossprod(y_tilde) + sum(log(diag(L))) + length(y) / 2 * log(2 * pi))
  }

  simulate_ar1_mf_test_data <- function() {
    x_low <- seq(0.02, 0.98, length.out = 18)
    x_high <- seq(0.04, 0.96, length.out = 14) + 0.001
    stopifnot(length(intersect(x_low, x_high)) == 0)
    gp_coords <- rbind(cbind(x_low, 0), cbind(x_high, 1))
    cov_pars <- c(error_var = 0.08, low_var = 1.1, low_range = 0.25,
                  discrepancy_var = 0.5, discrepancy_range = 0.12, rho = -0.6)
    covariance <- ar1_mf_exponential_covariance(gp_coords, cov_pars[-1])
    latent <- drop(t(chol(covariance + 1e-10 * diag(nrow(gp_coords)))) %*% qnorm(sim_rand_unif(nrow(gp_coords), init_c = 0.8)))
    y_gaussian <- latent + sqrt(cov_pars[1]) * qnorm(sim_rand_unif(length(latent), init_c = 0.1))
    y_binary <- as.numeric(sim_rand_unif(length(latent), init_c = 0.2341) < pnorm(0.2 + latent))
    y_poisson <- qpois(sim_rand_unif(length(latent), init_c = 0.31), lambda = exp(latent))
    list(gp_coords = gp_coords, cov_pars = cov_pars, latent = latent,
         y_gaussian = y_gaussian, y_binary = y_binary, y_poisson = y_poisson)
  }

  test_that("exact Gaussian AR1 multifidelity likelihood agrees with R", {
    data <- simulate_ar1_mf_test_data()
    expected <- gaussian_nll_ar1_mf(data$y_gaussian, data$gp_coords, data$cov_pars)
    gp_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    actual <- gp_model$neg_log_likelihood(y = data$y_gaussian, cov_pars = data$cov_pars)
    expect_equal(actual, expected, tolerance = 1e-8)
    expect_equal(actual, 32.151882541105891, tolerance = 1e-8)

    invisible(capture.output(
      fit(gp_model, y = data$y_gaussian, params = list(
        init_cov_pars = data$cov_pars, optimizer_cov = "lbfgs", maxit = 100, trace = FALSE
      ))
    ))
    estimated_cov_pars <- as.numeric(gp_model$get_cov_pars())
    expected_cov_pars <- c(0.08322014059140172, 1.5703531702502687, 0.7399583067633473, 0.29026274917533995, 0.07650147001772063, -0.34035408255962485)
    expect_equal(estimated_cov_pars, expected_cov_pars, tolerance = 2e-4)
    expect_equal(as.numeric(gp_model$get_current_neg_log_likelihood()), 29.648872793557288, tolerance = 1e-5)

    prediction <- predict(
      gp_model, gp_coords_pred = matrix(c(0.333, 0, 0.777, 1), ncol = 2, byrow = TRUE),
      predict_var = TRUE
    )
    expect_equal(prediction$mu, c(1.2562002371164092, -0.6291054571606833), tolerance = 2e-4)
    expect_equal(prediction$var, c(0.17368271785874975, 0.24035170660934424), tolerance = 2e-4)
  })

  test_that("AR1 multifidelity supports covariance variants and both Vecchia selections", {
    data <- simulate_ar1_mf_test_data()

    model_ard <- GPModel(
      gp_coords = cbind(data$gp_coords[, 1], data$gp_coords[, 1]^2, data$gp_coords[, 2]),
      cov_function = "ar1_mf_matern_ard_estimate_shape", likelihood = "gaussian"
    )
    ard_cov_pars <- c(0.08, 1.1, 0.25, 0.4, 1.5, 0.5, 0.12, 0.3, 2.5, -0.6)
    expect_equal(model_ard$neg_log_likelihood(y = data$y_gaussian, cov_pars = ard_cov_pars), 33.334283736830095, tolerance = relax_tolerance(1e-8))
    # With one space coordinate, the same model as the ARD one
    model_space_time <- GPModel(
      gp_coords = cbind(data$gp_coords[, 1], data$gp_coords[, 1]^2, data$gp_coords[, 2]),
      cov_function = "ar1_mf_matern_space_time_estimate_shape", likelihood = "gaussian"
    )
    expect_equal(model_space_time$neg_log_likelihood(y = data$y_gaussian, cov_pars = ard_cov_pars), 33.334283736830095, tolerance = relax_tolerance(1e-8))

    expected_nll <- c(vecchia = 32.401799696083145, vecchia_euclidean = 32.227109558939020)
    for (gp_approx in names(expected_nll)) {
      gp_model <- GPModel(
        gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
        gp_approx = gp_approx, num_neighbors = 6, vecchia_ordering = "none",
        matrix_inversion_method = "cholesky"
      )
      nll <- gp_model$neg_log_likelihood(y = data$y_gaussian, cov_pars = data$cov_pars)
      expect_equal(nll, expected_nll[[gp_approx]], tolerance = 1e-8)
    }
  })

  test_that("AR1 multifidelity rejects invalid fidelity indicators", {
    data <- simulate_ar1_mf_test_data()
    invalid_coords <- data$gp_coords
    invalid_coords[5, ncol(invalid_coords)] <- 2
    expect_error(
      GPModel(gp_coords = invalid_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian"),
      "must contain only 0 \\(low fidelity\\) and 1 \\(high fidelity\\)"
    )

    valid_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian"
    )
    expect_error(
      predict(valid_model, y = data$y_gaussian, cov_pars = data$cov_pars,
              gp_coords_pred = matrix(c(0.5, -1), nrow = 1), predict_var = TRUE),
      "must contain only 0 \\(low fidelity\\) and 1 \\(high fidelity\\), found -1"
    )
  })

  test_that("non-Gaussian AR1 multifidelity works exactly and with Vecchia-Laplace", {
    data <- simulate_ar1_mf_test_data()
    process_cov_pars <- data$cov_pars[-1]

    exact_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "bernoulli_probit",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    expect_equal(exact_model$neg_log_likelihood(y = data$y_binary, cov_pars = process_cov_pars), 20.102559552391824, tolerance = 1e-8)
    invisible(capture.output(
      fit(exact_model, y = data$y_binary, params = list(
        init_cov_pars = process_cov_pars, optimizer_cov = "lbfgs", maxit = 2,
        init_coef_aux_pars_from_iid_model = FALSE, trace = FALSE
      ))
    ))
    expect_equal(as.numeric(exact_model$get_cov_pars()), c(1.1993161569145947, 0.42481600526343305, 0.5515040869950153, 0.12864558193679757, 0.5711717180678637), tolerance = 1e-8)
    expect_equal(as.numeric(exact_model$get_current_neg_log_likelihood()), 16.364965896631873, tolerance = 1e-8)

    for (inversion_method in c("cholesky", "iterative")) {
      gp_model <- GPModel(
        gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "bernoulli_probit",
        gp_approx = "vecchia", num_neighbors = 6, vecchia_ordering = "none",
        matrix_inversion_method = inversion_method
      )
      optim_params <- list(
        init_cov_pars = process_cov_pars, optimizer_cov = "gradient_descent", lr_cov = 0.05,
        maxit = 2, init_coef_aux_pars_from_iid_model = FALSE, trace = FALSE
      )
      tol_pred <- 1e-8
      if (inversion_method == "iterative") {
        optim_params$num_rand_vec_trace <- 20
        optim_params$seed_rand_vec_trace <- 1
        optim_params$cg_delta_conv <- 1e-4
        optim_params$cg_max_num_it <- 100
        optim_params$cg_preconditioner_type <- "piv_chol_on_Sigma"
        optim_params$fitc_piv_chol_preconditioner_rank <- 10
        # 'seed_rand_vec_trace' only makes the fit reproducible: 'cov_pars' and the nll below are bit-identical for any
        # number of OpenMP threads, whereas the stochastic prediction is not. Measured against the values below (which
        # were recorded with 6 threads), the largest deviation over 1, 2, 3, 4, 8, 12 and 16 threads is 1.1e-2,
        # so the tolerance has to accommodate that. Note: this must not be solved by pinning the number of threads of
        # the model, since that would only hide the dependence on the number of threads instead of covering it
        tol_pred <- 2e-2
      }
      if (inversion_method == "cholesky") {
        expect_equal(gp_model$neg_log_likelihood(y = data$y_binary, cov_pars = process_cov_pars), 20.118953180464363, tolerance = 1e-8)
      }
      invisible(capture.output(fit(gp_model, y = data$y_binary, params = optim_params)))
      expected_fit <- list(
        cholesky = list(cov_pars = c(1.0661956334178793, 0.2837297651975412, 0.5263592091708343, 0.1241549552226316, -0.1278426999830472),
                        nll = 17.786924024394054, mu = c(0.8203132350256910, 0.6748932540516034), var = c(0.1473994314673764, 0.2194123496872413)),
        iterative = list(cov_pars = c(1.0410513074049417, 0.2825117036462009, 0.5304750217357596, 0.1244834725673703, -0.0953183940478824),
                         nll = 17.652436577991921, mu = c(0.8190867503409149, 0.6769534412570171), var = c(0.1481836457568746, 0.2186874796272994)))
      expected <- expected_fit[[inversion_method]]
      expect_equal(as.numeric(gp_model$get_cov_pars()), expected$cov_pars, tolerance = relax_tolerance(1e-8))
      expect_equal(as.numeric(gp_model$get_current_neg_log_likelihood()), expected$nll, tolerance = relax_tolerance(1e-8))
      prediction <- predict(gp_model, gp_coords_pred = data$gp_coords[c(4, 20), , drop = FALSE], predict_var = TRUE, predict_response = TRUE)
      expect_equal(prediction$mu, expected$mu, tolerance = relax_tolerance(tol_pred))
      expect_equal(prediction$var, expected$var, tolerance = relax_tolerance(tol_pred))
    }
  })

  test_that("non-Gaussian AR1 multifidelity covariance gradients agree with the exact model", {
    # Vecchia with all previous points as neighbors, FITC with every data point as an inducing point,
    # and full-scale Vecchia with all previous points as neighbors are exactly equivalent to the model
    # without an approximation, so the covariance parameter gradients have to agree as well. They only
    # do if the first variance parameter is not treated as a factor of the entire covariance matrix (it
    # scales the low-fidelity component alone) and if the derivative of the covariance diagonal is
    # evaluated at every location (it differs between the two fidelity levels)
    data <- simulate_ar1_mf_test_data()
    n_data <- nrow(data$gp_coords)
    process_cov_pars <- data$cov_pars[-1]
    settings <- list(
      none = list(gp_approx = "none"),
      vecchia = list(gp_approx = "vecchia", num_neighbors = n_data - 1L, vecchia_ordering = "none"),
      fitc = list(gp_approx = "fitc", num_ind_points = n_data, ind_points_selection = "random"),
      full_scale_vecchia = list(gp_approx = "full_scale_vecchia", num_neighbors = n_data - 1L,
                                vecchia_ordering = "none", num_ind_points = 5L)
    )
    expected_nll <- 65.653681881238981
    expected_cov_pars <- c(1.3265111106825676, 0.2453506478036946, 0.4633590664305500,
                           0.1129057756477863, -0.4394352771585056)
    for (gp_approx_name in names(settings)) {
      gp_model <- do.call(GPModel, c(
        list(gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "poisson",
             matrix_inversion_method = "cholesky"), settings[[gp_approx_name]]))
      expect_equal(gp_model$neg_log_likelihood(y = data$y_poisson, cov_pars = process_cov_pars),
                   expected_nll, tolerance = 1e-8)
      invisible(capture.output(fit(gp_model, y = data$y_poisson, params = list(
        init_cov_pars = process_cov_pars, optimizer_cov = "gradient_descent", lr_cov = 0.05,
        maxit = 3, use_nesterov_acc = FALSE, init_coef_aux_pars_from_iid_model = FALSE,
        trace = FALSE))))
      expect_equal(as.numeric(gp_model$get_cov_pars()), expected_cov_pars,
                   tolerance = relax_tolerance(1e-6))
    }
  })

  test_that("AR1 multifidelity inducing points keep a 0/1 fidelity indicator", {
    # The fidelity indicator is the last coordinate column but is not a spatial coordinate. Averaging
    # it, as 'kmeans++' and 'cover_tree' do, gives fractional fidelities that the covariance function
    # rejects, so the inducing points are selected separately within every fidelity level
    n_data <- 120L
    coords <- cbind(10 * sim_rand_unif(n = n_data, init_c = 0.23),
                    10 * sim_rand_unif(n = n_data, init_c = 0.61))
    fidelity <- as.numeric(sim_rand_unif(n = n_data, init_c = 0.44) < 0.5)
    gp_coords <- cbind(coords, fidelity)
    cov_pars <- c(1.0, 2.0, 0.5, 1.0, 0.7)
    covariance <- ar1_mf_exponential_covariance(gp_coords, cov_pars)
    latent <- drop(t(chol(covariance + 1e-8 * diag(n_data))) %*% qnorm(sim_rand_unif(n_data, init_c = 0.19)))
    y_gaussian <- latent + 0.3 * qnorm(sim_rand_unif(n_data, init_c = 0.37))
    y_poisson <- qpois(sim_rand_unif(n_data, init_c = 0.83), lambda = exp(latent))
    expected_nll <- list("fitc" = c(gaussian = 145.99454312750748, poisson = 218.34721467970454),
                         "full_scale_vecchia" = c(gaussian = 140.09552616999730, poisson = 218.60080095637534))
    for (gp_approx in names(expected_nll)) {
      for (likelihood in c("gaussian", "poisson")) {
        model_args <- list(gp_coords = gp_coords, cov_function = "ar1_mf_exponential",
                           likelihood = likelihood, gp_approx = gp_approx, num_ind_points = 20L,
                           matrix_inversion_method = "cholesky")
        if (gp_approx == "full_scale_vecchia") {
          model_args$num_neighbors <- 10L
          model_args$vecchia_ordering <- "none"
        }
        gp_model <- do.call(GPModel, model_args)# 'ind_points_selection' is "kmeans++" by default
        y <- if (likelihood == "gaussian") y_gaussian else y_poisson
        pars <- if (likelihood == "gaussian") c(0.09, cov_pars) else cov_pars
        expect_equal(gp_model$neg_log_likelihood(y = y, cov_pars = pars),
                     expected_nll[[gp_approx]][[likelihood]], tolerance = relax_tolerance(1e-8))
      }
    }
    gp_model <- GPModel(gp_coords = gp_coords, cov_function = "ar1_mf_exponential",
                        likelihood = "poisson", gp_approx = "fitc", num_ind_points = 20L,
                        ind_points_selection = "cover_tree", cover_tree_radius = 1.5,
                        matrix_inversion_method = "cholesky")
    expect_equal(gp_model$neg_log_likelihood(y = y_poisson, cov_pars = cov_pars),
                 218.14420331974057, tolerance = relax_tolerance(1e-8))
  })

  test_that("AR1 multifidelity can be used by the GPBoost algorithm", {
    data <- simulate_ar1_mf_test_data()
    features <- cbind(x = data$gp_coords[, 1], nonlinear = sin(4 * data$gp_coords[, 1]))
    dtrain <- gpb.Dataset(data = features, label = data$y_gaussian + 5 * data$gp_coords[, 2])
    gp_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "vecchia", num_neighbors = 6, vecchia_ordering = "none"
    )
    gp_model$set_optim_params(params = list(
      init_cov_pars = data$cov_pars, init_coef_aux_pars_from_iid_model = FALSE
    ))

    booster <- gpb.train(
      data = dtrain, gp_model = gp_model, train_gp_model_cov_pars = FALSE, nrounds = 2,
      learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 4, objective = "regression_l2", verbose = 0
    )
    expect_equal(dtrain$dim()[2], 3L)
    expect_equal(tail(dtrain$get_colnames(), 1), "AR1_MF_fidelity")
    prediction <- predict(booster, data = features[c(2, 20), , drop = FALSE], gp_coords_pred = data$gp_coords[c(2, 20), , drop = FALSE], predict_var = TRUE)
    expect_equal(prediction$response_mean, c(0.8817623475013590, 4.9223685785147211), tolerance = 1e-8)
    expect_equal(prediction$response_var, c(0.14145808652762754, 0.14515537122937899), tolerance = 1e-8)
    same_x_features <- features[c(5, 5), , drop = FALSE]
    same_x_coords <- rbind(c(data$gp_coords[5, 1], 0), c(data$gp_coords[5, 1], 1))
    tree_mean <- predict(booster, data = same_x_features, gp_coords_pred = same_x_coords, ignore_gp_model = TRUE)
    expect_equal(tree_mean, c(2.8165058065167723, 2.9922163527923269), tolerance = 1e-8)
  })

  test_that("AR1 multifidelity boosters can predict after being saved and loaded", {
    data <- simulate_ar1_mf_test_data()
    features <- cbind(x = data$gp_coords[, 1], nonlinear = sin(4 * data$gp_coords[, 1]))
    dtrain <- gpb.Dataset(data = features, label = data$y_gaussian + 5 * data$gp_coords[, 2])
    gp_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "vecchia", num_neighbors = 6, vecchia_ordering = "none"
    )
    gp_model$set_optim_params(params = list(
      init_cov_pars = data$cov_pars, init_coef_aux_pars_from_iid_model = FALSE
    ))
    booster <- gpb.train(
      data = dtrain, gp_model = gp_model, train_gp_model_cov_pars = FALSE, nrounds = 2,
      learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 4, objective = "regression_l2", verbose = 0
    )
    features_pred <- features[c(2, 20), , drop = FALSE]
    coords_pred <- data$gp_coords[c(2, 20), , drop = FALSE]
    prediction <- predict(booster, data = features_pred, gp_coords_pred = coords_pred, predict_var = TRUE)

    # With the default 'save_raw_data = FALSE' the training data is not restored, so the number of
    # training features, which the fidelity-specific mean needs in order to append the fidelity
    # indicator, has to be taken from the saved model
    model_file <- file.path(tempdir(), "ar1_mf_booster.json")
    gpb.save(booster, filename = model_file)
    booster_file <- gpb.load(filename = model_file)
    prediction_file <- predict(booster_file, data = features_pred, gp_coords_pred = coords_pred,
                               predict_var = TRUE)
    expect_equal(prediction_file$response_mean, prediction$response_mean, tolerance = 1e-8)
    expect_equal(prediction_file$response_var, prediction$response_var, tolerance = 1e-8)

    booster_string <- gpb.load(model_str = booster$save_model_to_string())
    prediction_string <- predict(booster_string, data = features_pred, gp_coords_pred = coords_pred,
                                 predict_var = TRUE)
    expect_equal(prediction_string$response_mean, prediction$response_mean, tolerance = 1e-8)
    expect_equal(prediction_string$response_var, prediction$response_var, tolerance = 1e-8)
    unlink(model_file)
  })

  test_that("cross-validation uses the same boosting features as training", {
    data <- simulate_ar1_mf_test_data()
    features <- cbind(x = data$gp_coords[, 1], nonlinear = sin(4 * data$gp_coords[, 1]))
    label <- data$y_gaussian + 5 * data$gp_coords[, 2]
    folds <- list(seq(1, nrow(data$gp_coords), by = 2), seq(2, nrow(data$gp_coords), by = 2))
    run_cv <- function(fidelity_specific_mean) {
      gp_model <- GPModel(
        gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
        fidelity_specific_mean = fidelity_specific_mean
      )
      gp_model$set_optim_params(params = list(
        init_cov_pars = data$cov_pars, init_coef_aux_pars_from_iid_model = FALSE
      ))
      dtrain <- gpb.Dataset(data = features, label = label, free_raw_data = FALSE)
      cv_result <- gpb.cv(
        data = dtrain, gp_model = gp_model, train_gp_model_cov_pars = FALSE, nrounds = 25, folds = folds,
        learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 4, objective = "regression_l2",
        metric = "l2", use_gp_model_for_validation = FALSE, verbose = 0
      )
      list(dataset = dtrain, error = cv_result$best_score)
    }
    with_feature <- run_cv(TRUE)
    expect_equal(with_feature$dataset$dim()[2], 3L)
    expect_equal(tail(with_feature$dataset$get_colnames(), 1), "AR1_MF_fidelity")
    without_feature <- run_cv(FALSE)
    expect_equal(without_feature$dataset$dim()[2], 2L)
    # The two fidelities differ by a constant of 5, which only the fidelity feature can represent
    expect_lt(with_feature$error, 0.5 * without_feature$error)
  })

  test_that("a gpb.Dataset with the fidelity feature requires a fidelity-specific mean", {
    # The trees of a model without a fidelity-specific mean would use the fidelity indicator that gpb.train and
    #   gpb.cv have added to a gpb.Dataset as a feature
    data <- simulate_ar1_mf_test_data()
    features <- cbind(x = data$gp_coords[, 1], nonlinear = sin(4 * data$gp_coords[, 1]))
    label <- data$y_gaussian + 5 * data$gp_coords[, 2]
    folds <- list(seq(1, nrow(data$gp_coords), by = 2), seq(2, nrow(data$gp_coords), by = 2))
    ar1_mf_model <- function(fidelity_specific_mean, rows = seq_len(nrow(data$gp_coords))) {
      gp_model <- GPModel(
        gp_coords = data$gp_coords[rows, ], cov_function = "ar1_mf_exponential", likelihood = "gaussian",
        fidelity_specific_mean = fidelity_specific_mean
      )
      gp_model$set_optim_params(params = list(
        init_cov_pars = data$cov_pars, init_coef_aux_pars_from_iid_model = FALSE
      ))
      return(gp_model)
    }
    params <- list(learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 4, objective = "regression_l2")
    dtrain <- gpb.Dataset(data = features, label = label, colnames = colnames(features), free_raw_data = FALSE)
    rows <- seq_len(24L)
    early_slice <- slice(dtrain, rows)
    gpb.train(data = dtrain, gp_model = ar1_mf_model(TRUE), train_gp_model_cov_pars = FALSE, nrounds = 1,
              params = params, verbose = 0)
    gpb.cv(data = dtrain, gp_model = ar1_mf_model(TRUE), train_gp_model_cov_pars = FALSE, nrounds = 1,
           folds = folds, params = params, use_gp_model_for_validation = FALSE, verbose = 0)
    for (gp_model in list(ar1_mf_model(FALSE), NULL)) {
      expect_error(gpb.train(data = dtrain, gp_model = gp_model, nrounds = 1, params = params, verbose = 0),
                   "Use a new gpb.Dataset for a model without a fidelity-specific mean")
      expect_error(gpb.cv(data = dtrain, gp_model = gp_model, nrounds = 1, folds = folds, params = params,
                          use_gp_model_for_validation = FALSE, verbose = 0),
                   "Use a new gpb.Dataset for a model without a fidelity-specific mean")
    }
    expect_error(gpb.train(data = gpb.Dataset(data = features, label = label), valids = list(valid = dtrain),
                           nrounds = 1, params = params, verbose = 0),
                 "Use a new gpb.Dataset for a model without a fidelity-specific mean")
    # A slice has the fidelity indicator as a feature too, also a slice that has been created before the indicator
    #   was added, since a slice gets its features when it is constructed
    for (dslice in list(early_slice, slice(dtrain, rows), slice(early_slice, seq_len(12L)))) {
      expect_error(gpb.train(data = dslice, nrounds = 1, params = params, verbose = 0),
                   "Use a new gpb.Dataset for a model without a fidelity-specific mean")
    }
    gpb.Dataset.construct(early_slice)
    expect_equal(early_slice$get_colnames(), c("x", "nonlinear", "AR1_MF_fidelity"))
    dslice <- slice(dtrain, rows)
    gpb.train(data = dslice, gp_model = ar1_mf_model(TRUE, rows), train_gp_model_cov_pars = FALSE, nrounds = 1,
              params = params, verbose = 0)
    expect_equal(dslice$dim(), c(24L, 3L))
    # A gpb.Dataset loaded from a binary file would not know that its last feature is the fidelity indicator
    expect_error(gpb.Dataset.save(dtrain, tempfile(fileext = ".bin")), "cannot be saved to a binary file")
  })

  test_that("AR1 multifidelity has independent low- and high-fidelity linear means", {
    data <- simulate_ar1_mf_test_data()
    fidelity <- data$gp_coords[, 2]
    X <- cbind(intercept = 1, x = data$gp_coords[, 1])
    y <- data$y_gaussian + ifelse(fidelity == 0, 1 + 0.5 * X[, "x"], -2 + 2 * X[, "x"])
    optim_params <- list(init_cov_pars = data$cov_pars, optimizer_cov = "lbfgs", maxit = 30, trace = FALSE)

    automatic <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian"
    )
    manual <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      fidelity_specific_mean = FALSE
    )
    X_manual <- cbind(X * (1 - fidelity), X * fidelity)
    colnames(X_manual) <- c("intercept_low", "x_low", "intercept_high", "x_high")
    invisible(capture.output(fit(automatic, y = y, X = X, params = optim_params)))
    invisible(capture.output(fit(manual, y = y, X = X_manual, params = optim_params)))

    expect_equal(names(automatic$get_coef()), colnames(X_manual))
    expect_equal(as.numeric(automatic$get_coef()), as.numeric(manual$get_coef()), tolerance = 1e-8)
    expect_equal(automatic$get_cov_pars(), manual$get_cov_pars(), tolerance = 1e-8)
    expect_equal(automatic$get_current_neg_log_likelihood(), manual$get_current_neg_log_likelihood(), tolerance = 1e-8)
    expect_equal(as.numeric(automatic$get_coef()), c(1.8609293931525670, 1.4014499261271571, -2.5684875919979087, 2.4236913287346837), tolerance = 5e-4)
    expected_cov_pars <- c(0.1580295186369034, 0.1777984356023217, 0.1137185099659451, 0.0264454996525318, 0.0742742232476946, -1.2523925132081939)
    expect_equal(as.numeric(automatic$get_cov_pars()), expected_cov_pars, tolerance = 5e-4)
    expect_equal(as.numeric(automatic$get_current_neg_log_likelihood()), 26.250580774970221, tolerance = 1e-5)

    coords_pred <- matrix(c(0.25, 0, 0.25, 1), ncol = 2, byrow = TRUE)
    X_pred <- cbind(intercept = 1, x = coords_pred[, 1])
    X_pred_manual <- cbind(X_pred * (1 - coords_pred[, 2]), X_pred * coords_pred[, 2])
    pred_automatic <- predict(automatic, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    pred_manual <- predict(manual, gp_coords_pred = coords_pred, X_pred = X_pred_manual, predict_var = TRUE)
    expect_equal(pred_automatic$mu, pred_manual$mu, tolerance = 1e-8)
    expect_equal(pred_automatic$var, pred_manual$var, tolerance = 1e-8)
    expect_equal(pred_automatic$mu, c(2.7069412065042058, -2.6291424253336420), tolerance = 5e-4)
    expect_equal(pred_automatic$var, c(0.20446944838870407, 0.23560931737560456), tolerance = 5e-4)
  })

  test_that("AR1 multifidelity likelihood matches R reference for rho outside (-1, 1)", {
    x_low <- seq(0.02, 0.98, length.out = 18)
    x_high <- seq(0.04, 0.96, length.out = 14) + 0.001
    gp_coords <- rbind(cbind(x_low, 0), cbind(x_high, 1))
    gp_model <- GPModel(
      gp_coords = gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )

    # rho > 1: high fidelity amplifies the low-fidelity signal
    cov_pars_pos <- c(error_var = 0.05, low_var = 0.9, low_range = 0.3,
                       discrepancy_var = 0.4, discrepancy_range = 0.15, rho = 3.2)
    covariance_pos <- ar1_mf_exponential_covariance(gp_coords, cov_pars_pos[-1])
    latent_pos <- drop(t(chol(covariance_pos + 1e-10 * diag(nrow(gp_coords)))) %*% qnorm(sim_rand_unif(nrow(gp_coords), init_c = 0.67)))
    y_pos <- latent_pos + sqrt(cov_pars_pos[1]) * qnorm(sim_rand_unif(length(latent_pos), init_c = 0.31))
    expect_equal(gp_model$neg_log_likelihood(y = y_pos, cov_pars = cov_pars_pos), 34.088192143602271, tolerance = 1e-8)

    # rho << -1: high fidelity strongly anti-correlated with and amplified relative to low fidelity
    cov_pars_neg <- cov_pars_pos
    cov_pars_neg["rho"] <- -4.1
    covariance_neg <- ar1_mf_exponential_covariance(gp_coords, cov_pars_neg[-1])
    latent_neg <- drop(t(chol(covariance_neg + 1e-10 * diag(nrow(gp_coords)))) %*% qnorm(sim_rand_unif(nrow(gp_coords), init_c = 0.87)))
    y_neg <- latent_neg + sqrt(cov_pars_neg[1]) * qnorm(sim_rand_unif(length(latent_neg), init_c = 0.51))
    expected_neg <- gaussian_nll_from_cov(y_neg, cov_pars_neg[["error_var"]],
                                           ar1_mf_exponential_covariance(gp_coords, cov_pars_neg[-1]))
    actual_neg <- gp_model$neg_log_likelihood(y = y_neg, cov_pars = cov_pars_neg)
    expect_equal(actual_neg, expected_neg, tolerance = 1e-8)
    expect_equal(actual_neg, 60.287345447859956, tolerance = 1e-8)
  })

  test_that("AR1 multifidelity predictions are correct across low, high, and mixed fidelity queries", {
    data <- simulate_ar1_mf_test_data()
    gp_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    prediction <- predict(
      gp_model, y = data$y_gaussian, cov_pars = data$cov_pars,
      gp_coords_pred = matrix(
        c(0.10, 0, 0.50, 0, 0.10, 1, 0.50, 1, 0.90, 1), ncol = 2, byrow = TRUE
      ),
      predict_var = TRUE
    )
    expected_mu <- c(0.6832304306195364, 1.2397267461527930, -0.0886583175845477, -1.0299825257429802, 0.1133074174557247)
    expected_var <- c(0.226632553591379, 0.237126742823349, 0.234005258708113,
                       0.307218946490873, 0.221657615333974)
    expect_equal(prediction$mu, expected_mu, tolerance = 1e-6)
    expect_equal(prediction$var, expected_var, tolerance = 1e-6)
  })

  test_that("AR1 multifidelity supports linear and hurst base covariances", {
    data <- simulate_ar1_mf_test_data()
    x <- data$gp_coords[, 1, drop = FALSE]

    # linear base: 1 parameter (variance) per block, plus rho
    linear_cov_pars <- c(error_var = 0.08, low_var = 1.0, discrepancy_var = 0.6, rho = -0.6)
    cov_low_lin <- linear_cov_pars[["low_var"]] * (x %*% t(x))
    cov_disc_lin <- linear_cov_pars[["discrepancy_var"]] * (x %*% t(x))
    Sigma_lin <- ar1_mf_combine(data$gp_coords, cov_low_lin, cov_disc_lin, linear_cov_pars[["rho"]])
    expected_nll_linear <- gaussian_nll_from_cov(data$y_gaussian, linear_cov_pars[["error_var"]], Sigma_lin)
    gp_model_linear <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_linear", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    actual_nll_linear <- gp_model_linear$neg_log_likelihood(y = data$y_gaussian, cov_pars = linear_cov_pars)
    expect_equal(actual_nll_linear, expected_nll_linear, tolerance = 1e-8)
    expect_equal(actual_nll_linear, 98.314896711405126, tolerance = 1e-8)

    # hurst (fractional Brownian motion) base: variance and Hurst exponent per block, plus rho
    hurst_cov_matrix <- function(x, var, H) {
      n <- length(x)
      sqrd <- x^2
      var / 2 * (outer(sqrd^H, rep(1, n)) + outer(rep(1, n), sqrd^H) -
                   abs(outer(x, x, "-"))^(2 * H))
    }
    hurst_cov_pars <- c(error_var = 0.08, low_var = 1.0, low_H = 0.3,
                         discrepancy_var = 0.5, discrepancy_H = 0.6, rho = -0.6)
    cov_low_hurst <- hurst_cov_matrix(x[, 1], hurst_cov_pars[["low_var"]], hurst_cov_pars[["low_H"]])
    cov_disc_hurst <- hurst_cov_matrix(x[, 1], hurst_cov_pars[["discrepancy_var"]], hurst_cov_pars[["discrepancy_H"]])
    Sigma_hurst <- ar1_mf_combine(data$gp_coords, cov_low_hurst, cov_disc_hurst, hurst_cov_pars[["rho"]])
    expected_nll_hurst <- gaussian_nll_from_cov(data$y_gaussian, hurst_cov_pars[["error_var"]], Sigma_hurst)
    gp_model_hurst <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_hurst", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    actual_nll_hurst <- gp_model_hurst$neg_log_likelihood(y = data$y_gaussian, cov_pars = hurst_cov_pars)
    expect_equal(actual_nll_hurst, expected_nll_hurst, tolerance = 1e-8)
    expect_equal(actual_nll_hurst, 34.029297710299844, tolerance = 1e-8)

    # second-order hurst base (cov_fct_order = 2, 1 < H < 2): the order applies to both the low-fidelity and the discrepancy process
    hurst2_cov_matrix <- function(x, var, H) {
      sqrd <- x^2
      var / (2 * (2 * H - 1)) * (abs(outer(x, x, "-"))^(2 * H) - outer(sqrd^H, sqrd^H, "+") +
                                   2 * H * outer(x, x) * outer(sqrd^(H - 1), sqrd^(H - 1), "+"))
    }
    hurst2_cov_pars <- c(error_var = 0.08, low_var = 1.0, low_H = 1.3, discrepancy_var = 0.5, discrepancy_H = 1.6, rho = -0.6)
    cov_low_hurst2 <- hurst2_cov_matrix(x[, 1], hurst2_cov_pars[["low_var"]], hurst2_cov_pars[["low_H"]])
    cov_disc_hurst2 <- hurst2_cov_matrix(x[, 1], hurst2_cov_pars[["discrepancy_var"]], hurst2_cov_pars[["discrepancy_H"]])
    Sigma_hurst2 <- ar1_mf_combine(data$gp_coords, cov_low_hurst2, cov_disc_hurst2, hurst2_cov_pars[["rho"]])
    expected_nll_hurst2 <- gaussian_nll_from_cov(data$y_gaussian, hurst2_cov_pars[["error_var"]], Sigma_hurst2)
    gp_model_hurst2 <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_hurst", cov_fct_order = 2, likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    actual_nll_hurst2 <- gp_model_hurst2$neg_log_likelihood(y = data$y_gaussian, cov_pars = hurst2_cov_pars)
    expect_equal(actual_nll_hurst2, expected_nll_hurst2, tolerance = 1e-8)
    expect_equal(actual_nll_hurst2, 69.600734173917928, tolerance = 1e-8)
    # H outside (1, 2) and an order other than 1 for other base covariance functions are rejected
    hurst2_cov_pars[["discrepancy_H"]] <- 0.6
    expect_error(gp_model_hurst2$neg_log_likelihood(y = data$y_gaussian, cov_pars = hurst2_cov_pars))
    expect_error(GPModel(gp_coords = data$gp_coords, cov_function = "ar1_mf_matern", cov_fct_order = 2, likelihood = "gaussian"))
  })

  test_that("AR1 multifidelity with the Gneiting space-time base covariances", {
    # Continuous times, two spatial coordinates, and the fidelity indicator
    n_low <- 30
    n_high <- 20
    num_data <- n_low + n_high
    gp_coords <- cbind(10 * sim_rand_unif(num_data, init_c = 0.27), matrix(sim_rand_unif(2 * num_data, init_c = 0.43), ncol = 2),
                       rep(c(0, 1), c(n_low, n_high)))
    gp_coords_pred <- cbind(10 * sim_rand_unif(4, init_c = 0.52), matrix(sim_rand_unif(8, init_c = 0.66), ncol = 2), c(0, 1, 0, 1))
    y <- qnorm(sim_rand_unif(num_data, init_c = 0.61))
    # Covariance of the base with the parameters sigma2, a, c, alpha, nu or gamma, beta, delta and two spatial coordinates
    gneiting_covariance <- function(gp_coords, pars, spatial_correlation) {
      psi <- pars[2] * as.matrix(dist(gp_coords[, 1]))^(2 * pars[4]) + 1
      x <- pars[3] * as.matrix(dist(gp_coords[, 2:3])) / psi^(pars[6] / 2)
      pars[1] / psi^(pars[7] + pars[6]) * spatial_correlation(x, pars[5])
    }
    ar1_mf_gneiting_covariance <- function(gp_coords, cov_pars, spatial_correlation) {
      ar1_mf_combine(gp_coords, gneiting_covariance(gp_coords, cov_pars[2:8], spatial_correlation),
                     gneiting_covariance(gp_coords, cov_pars[9:15], spatial_correlation), cov_pars[16])
    }
    # Parameters: error variance, the parameters of the low-fidelity and of the discrepancy process, and rho. The Matern correlation
    #   is (1 + x) exp(-x) for nu = 1.5
    bases <- list(
      space_time_gneiting = list(smoothness = "nu", spatial_correlation = function(x, nu) (1 + x) * exp(-x),
                                 cov_pars = c(0.1, 1, 0.3, 2, 0.6, 1.5, 0.7, 1, 0.5, 0.5, 4, 0.4, 1.5, 0.3, 0.5, -0.6)),
      space_time_gneiting_powered_exponential = list(smoothness = "gamma", spatial_correlation = function(x, gamma) exp(-x^(2 * gamma)),
                                                     cov_pars = c(0.1, 1, 0.3, 2, 0.6, 0.7, 0.7, 1, 0.5, 0.5, 4, 0.4, 0.4, 0.3, 0.5, -0.6)))
    # Coordinates of the optimizers: the logarithms of alpha / (1 - alpha), beta / (1 - beta), gamma / (1 - gamma),
    #   nu / (1 - nu / 100), and of the other parameters, and rho itself
    to_optim_par <- function(i, x, smoothness) {
      if (i == 16) {
        x
      } else if (i %in% c(5, 7, 12, 14) || (smoothness == "gamma" && i %in% c(6, 13))) {
        log(x / (1 - x))
      } else if (i %in% c(6, 13)) {
        log(x / (1 - x / 100))
      } else {
        log(x)
      }
    }
    from_optim_par <- function(i, p, smoothness) {
      if (i == 16) {
        p
      } else if (i %in% c(5, 7, 12, 14) || (smoothness == "gamma" && i %in% c(6, 13))) {
        1 / (1 + exp(-p))
      } else if (i %in% c(6, 13)) {
        exp(p) / (1 + exp(p) / 100)
      } else {
        exp(p)
      }
    }
    lr <- 1e-6
    h <- 1e-5
    for (base in names(bases)) {
      cov_function <- paste0("ar1_mf_", base)
      cov_pars <- bases[[base]]$cov_pars
      smoothness <- bases[[base]]$smoothness
      spatial_correlation <- bases[[base]]$spatial_correlation
      Sigma <- ar1_mf_gneiting_covariance(gp_coords, cov_pars, spatial_correlation)
      nll_expected <- gaussian_nll_from_cov(y, cov_pars[1], Sigma)
      gp_model <- GPModel(gp_coords = gp_coords, cov_function = cov_function)
      expect_equal(gp_model$neg_log_likelihood(y = y, cov_pars = cov_pars), nll_expected, tolerance = 1e-8)
      # Vecchia approximation with neighbors based on correlations, the default, and all previous points as neighbors
      capture.output( gp_model_vecchia <- GPModel(gp_coords = gp_coords, cov_function = cov_function, gp_approx = "vecchia",
                                                  num_neighbors = num_data - 1, vecchia_ordering = "none"), file = "NUL")
      expect_equal(gp_model_vecchia$neg_log_likelihood(y = y, cov_pars = cov_pars), nll_expected, tolerance = 1e-8)
      # Predictive means and variances of the latent process
      Sigma_all <- ar1_mf_gneiting_covariance(rbind(gp_coords, gp_coords_pred), cov_pars, spatial_correlation)
      ind_pred <- num_data + 1:nrow(gp_coords_pred)
      Sigma_pred_obs <- Sigma_all[ind_pred, 1:num_data]
      Psi <- Sigma + cov_pars[1] * diag(num_data)
      pred <- predict(gp_model, y = y, cov_pars = cov_pars, gp_coords_pred = gp_coords_pred, predict_var = TRUE,
                      predict_response = FALSE)
      expect_equal(pred$mu, as.vector(Sigma_pred_obs %*% solve(Psi, y)), tolerance = 1e-8)
      expect_equal(pred$var, as.vector(diag(Sigma_all[ind_pred, ind_pred] - Sigma_pred_obs %*% solve(Psi, t(Sigma_pred_obs)))),
                   tolerance = 1e-8)
      # Parameter names
      capture.output( gp_model_fit <- fitGPModel(gp_coords = gp_coords, cov_function = cov_function, y = y,
                                                 params = list(init_cov_pars = cov_pars, maxit = 0)), file = "NUL")
      base_names <- c("sigma2", "a", "c", "alpha", smoothness, "beta", "delta")
      expect_equal(names(gp_model_fit$get_cov_pars()),
                   c("Error_var", paste0("low_", base_names), paste0("discrepancy_", base_names), "rho"))
      # Gradient: one gradient descent step for one parameter compared with a central finite difference in the coordinates of the
      #   optimizers
      for (i in 2:16) {
        params <- list(optimizer_cov = "gradient_descent", lr_cov = lr, use_nesterov_acc = FALSE, maxit = 1,
                       init_cov_pars = cov_pars, estimate_cov_par_index = as.numeric(1:16 == i))
        capture.output( gp_model_fit <- fitGPModel(gp_coords = gp_coords, cov_function = cov_function, y = y, params = params),
                        file = "NUL")
        cov_par_step <- as.vector(gp_model_fit$get_cov_pars())[i]
        grad_step <- (to_optim_par(i, cov_pars[i], smoothness) - to_optim_par(i, cov_par_step, smoothness)) / lr
        nll <- sapply(c(1, -1), function(sgn) {
          cov_pars_h <- cov_pars
          cov_pars_h[i] <- from_optim_par(i, to_optim_par(i, cov_pars[i], smoothness) + sgn * h, smoothness)
          gp_model$neg_log_likelihood(y = y, cov_pars = cov_pars_h)
        })
        grad_finite_difference <- (nll[1] - nll[2]) / (2 * h)
        expect_lt(abs(grad_step - grad_finite_difference), 1e-6 * max(abs(grad_finite_difference), 1))
      }
    }
  })
  test_that("Training data random effect variances of a non constant prior variance", {

    # The prior variance of the AR1 multifidelity and of the Hurst covariance functions is not the
    # marginal variance parameter but depends on the fidelity level and on the location
    hurst_cov_matrix <- function(x, var, H) {
      n <- length(x)
      sqrd <- x^2
      var / 2 * (outer(sqrd^H, rep(1, n)) + outer(rep(1, n), sqrd^H) -
                   (outer(x, x, "-")^2)^H)
    }
    check_training_data_random_effects <- function(gp_model, y, error_var, Sigma) {
      psi <- Sigma + error_var * diag(length(y))
      expected_mean <- as.vector(Sigma %*% solve(psi, y))
      expected_var <- diag(Sigma - Sigma %*% solve(psi, Sigma))
      training_data_random_effects <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
      expect_true(all(training_data_random_effects[, 2] > 0))
      expect_equal(unname(as.numeric(training_data_random_effects[, 1])), unname(expected_mean), tolerance = 1e-6)
      expect_equal(unname(as.numeric(training_data_random_effects[, 2])), unname(expected_var), tolerance = 1e-6)
    }

    data <- simulate_ar1_mf_test_data()
    x <- data$gp_coords[, 1, drop = FALSE]

    gp_model <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_exponential", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    invisible(capture.output(
      fit(gp_model, y = data$y_gaussian, params = list(init_cov_pars = data$cov_pars, maxit = 1, trace = FALSE))
    ))
    cov_pars <- as.numeric(gp_model$get_cov_pars())
    Sigma <- ar1_mf_exponential_covariance(data$gp_coords, cov_pars[-1])
    check_training_data_random_effects(gp_model, data$y_gaussian, cov_pars[1], Sigma)

    init_hurst_cov_pars <- c(error_var = 0.08, low_var = 1.0, low_H = 0.3,
                             discrepancy_var = 0.5, discrepancy_H = 0.6, rho = -0.6)
    gp_model_hurst <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_hurst", likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    invisible(capture.output(
      fit(gp_model_hurst, y = data$y_gaussian, params = list(init_cov_pars = init_hurst_cov_pars, maxit = 1, trace = FALSE))
    ))
    hurst_cov_pars <- as.numeric(gp_model_hurst$get_cov_pars())
    Sigma_hurst <- ar1_mf_combine(
      data$gp_coords,
      hurst_cov_matrix(x[, 1], hurst_cov_pars[2], hurst_cov_pars[3]),
      hurst_cov_matrix(x[, 1], hurst_cov_pars[4], hurst_cov_pars[5]),
      hurst_cov_pars[6]
    )
    check_training_data_random_effects(gp_model_hurst, data$y_gaussian, hurst_cov_pars[1], Sigma_hurst)

    # second-order Hurst covariance, whose prior variance sigma2 * |x|^(2H) also depends on the location
    hurst2_cov_matrix <- function(x, var, H) {
      sqrd <- x^2
      var / (2 * (2 * H - 1)) * (abs(outer(x, x, "-"))^(2 * H) - outer(sqrd^H, sqrd^H, "+") +
                                   2 * H * outer(x, x) * outer(sqrd^(H - 1), sqrd^(H - 1), "+"))
    }
    init_hurst2_cov_pars <- c(error_var = 0.08, low_var = 1.0, low_H = 1.3, discrepancy_var = 0.5, discrepancy_H = 1.6, rho = -0.6)
    gp_model_hurst2 <- GPModel(
      gp_coords = data$gp_coords, cov_function = "ar1_mf_hurst", cov_fct_order = 2, likelihood = "gaussian",
      gp_approx = "none", matrix_inversion_method = "cholesky"
    )
    invisible(capture.output(
      fit(gp_model_hurst2, y = data$y_gaussian, params = list(init_cov_pars = init_hurst2_cov_pars, maxit = 1, trace = FALSE))
    ))
    hurst2_cov_pars <- as.numeric(gp_model_hurst2$get_cov_pars())
    Sigma_hurst2 <- ar1_mf_combine(
      data$gp_coords,
      hurst2_cov_matrix(x[, 1], hurst2_cov_pars[2], hurst2_cov_pars[3]),
      hurst2_cov_matrix(x[, 1], hurst2_cov_pars[4], hurst2_cov_pars[5]),
      hurst2_cov_pars[6]
    )
    check_training_data_random_effects(gp_model_hurst2, data$y_gaussian, hurst2_cov_pars[1], Sigma_hurst2)

  })

}
