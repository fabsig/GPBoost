context("GPModel_set_conditioning_data")

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){

  # Predictions after setting new conditioning data are compared with the predictions of a model that is created
  # with the new data and to which the estimated parameters are given. Both calculations are the same up to rounding
  # errors in the transformation of the covariance parameters
  TOLERANCE <- 1E-6

  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 2^32 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (22695477 * sim[i-1] + 1) %% mod_lcg
    return(sim / mod_lcg)
  }

  # Spatial data: the parameters are estimated with the first 'n_est' observations, and predictions are conditioned
  #   on other observations
  n <- 150
  n_est <- 100
  n_pred <- 20
  ind_est <- 1:n_est
  coords <- matrix(sim_rand_unif(n=n*2, init_c=0.31), ncol=2)
  coords_pred <- matrix(sim_rand_unif(n=n_pred*2, init_c=0.47), ncol=2)
  D <- as.matrix(dist(coords))
  C <- t(chol(exp(-D / 0.2) + diag(1E-10, n)))
  b <- as.vector(C %*% qnorm(sim_rand_unif(n=n, init_c=0.83)))
  X <- cbind(rep(1,n), sim_rand_unif(n=n, init_c=0.29))
  X_pred <- cbind(rep(1,n_pred), sim_rand_unif(n=n_pred, init_c=0.73))
  y <- as.vector(X %*% c(0.5, 2)) + b + 0.3 * qnorm(sim_rand_unif(n=n, init_c=0.61))

  test_that("Gaussian process model with a linear predictor ", {

    gp_model <- fitGPModel(gp_coords = coords[ind_est,], cov_function = "exponential",
                           y = y[ind_est], X = X[ind_est,])
    cov_pars <- gp_model$get_cov_pars()
    coef <- gp_model$get_coef()
    pred_est <- predict(gp_model, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    set_prediction_data(gp_model, gp_coords_pred = coords_pred, X_pred = X_pred)
    # Expanding window: condition on all observations
    set_conditioning_data(gp_model, y = y, gp_coords = coords, X = X)
    expect_identical(gp_model$get_cov_pars(), cov_pars)
    expect_identical(gp_model$get_coef(), coef)
    expect_equal(gp_model$get_num_data(), n)
    pred <- predict(gp_model, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    expect_gt(max(abs(pred$mu - pred_est$mu)), 0.1)
    # Kriging equations
    Sigma <- cov_pars[2] * exp(-D / cov_pars[3]) + diag(cov_pars[1], n)
    D_pred <- sqrt(outer(coords_pred[,1], coords[,1], "-")^2 + outer(coords_pred[,2], coords[,2], "-")^2)
    Sigma_pred <- cov_pars[2] * exp(-D_pred / cov_pars[3])
    mu_expected <- as.vector(X_pred %*% coef + Sigma_pred %*% solve(Sigma, y - X %*% coef))
    var_expected <- cov_pars[1] + cov_pars[2] - rowSums(Sigma_pred * t(solve(Sigma, t(Sigma_pred))))
    expect_lt(max(abs(pred$mu - mu_expected)), TOLERANCE)
    expect_lt(max(abs(pred$var - var_expected)), TOLERANCE)
    # Model created with the new data
    gp_model_new <- GPModel(gp_coords = coords, cov_function = "exponential")
    pred_new <- predict(gp_model_new, y = y, gp_coords_pred = coords_pred, cov_pars = cov_pars,
                        offset = as.vector(X %*% coef), predict_var = TRUE)
    expect_lt(max(abs(pred$mu - pred_new$mu - as.vector(X_pred %*% coef))), TOLERANCE)
    expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)
    nll <- neg_log_likelihood(gp_model, cov_pars = cov_pars, y = y, fixed_effects = as.vector(X %*% coef))
    nll_new <- neg_log_likelihood(gp_model_new, cov_pars = cov_pars, y = y, fixed_effects = as.vector(X %*% coef))
    expect_lt(abs(nll - nll_new), TOLERANCE)
    # The data for predictions that has been set with 'set_prediction_data' is kept
    pred_saved <- predict(gp_model, use_saved_data = TRUE, X_pred = X_pred, predict_var = TRUE)
    expect_lt(max(abs(pred_saved$mu - pred$mu)), TOLERANCE)
    expect_lt(max(abs(pred_saved$var - pred$var)), TOLERANCE)
    # Standard errors depend on the data used for estimating the parameters
    expect_false(is.matrix(get_cov_pars(gp_model, std_err = TRUE)))
    expect_false(is.matrix(get_coef(gp_model, std_err = TRUE)))
    capture.output(summary(gp_model), file = "NUL")

    # Rolling window
    ind_window <- 51:n
    set_conditioning_data(gp_model, y = y[ind_window], gp_coords = coords[ind_window,], X = X[ind_window,])
    pred <- predict(gp_model, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    gp_model_new <- GPModel(gp_coords = coords[ind_window,], cov_function = "exponential")
    pred_new <- predict(gp_model_new, y = y[ind_window], gp_coords_pred = coords_pred, cov_pars = cov_pars,
                        offset = as.vector(X[ind_window,] %*% coef), predict_var = TRUE)
    expect_lt(max(abs(pred$mu - pred_new$mu - as.vector(X_pred %*% coef))), TOLERANCE)
    expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)

    # The model is unchanged if the data is not correct
    expect_error(set_conditioning_data(gp_model, y = y, gp_coords = coords))# missing X
    expect_error(set_conditioning_data(gp_model, y = y, gp_coords = coords[1:10,], X = X))
    y_NA <- y
    y_NA[3] <- NA
    expect_error(set_conditioning_data(gp_model, y = y_NA, gp_coords = coords, X = X))
    pred_after_error <- predict(gp_model, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    expect_equal(pred_after_error$mu, pred$mu)
    expect_equal(pred_after_error$var, pred$var)

    # Saving and loading
    filename <- tempfile(fileext = ".json")
    saveGPModel(gp_model, filename = filename)
    gp_model_loaded <- loadGPModel(filename = filename)
    pred_loaded <- predict(gp_model_loaded, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    expect_lt(max(abs(pred_loaded$mu - pred$mu)), TOLERANCE)
    expect_lt(max(abs(pred_loaded$var - pred$var)), TOLERANCE)
    expect_false(is.matrix(get_cov_pars(gp_model_loaded, std_err = TRUE)))
    expect_false(is.matrix(get_coef(gp_model_loaded, std_err = TRUE)))
    # The conditioning data of a loaded model can be replaced as well
    set_conditioning_data(gp_model_loaded, y = y, gp_coords = coords, X = X)
    pred_loaded <- predict(gp_model_loaded, gp_coords_pred = coords_pred, X_pred = X_pred, predict_var = TRUE)
    expect_lt(max(abs(pred_loaded$mu - mu_expected)), TOLERANCE)

    # The parameters can be estimated again with the new data
    fit(gp_model, y = y[ind_window], X = X[ind_window,])
    expect_true(is.matrix(get_cov_pars(gp_model, std_err = TRUE)))
    expect_true(is.matrix(get_coef(gp_model, std_err = TRUE)))
    saveGPModel(gp_model, filename = filename)
    gp_model_loaded <- loadGPModel(filename = filename)
    expect_true(is.matrix(get_cov_pars(gp_model_loaded, std_err = TRUE)))
    expect_true(is.matrix(get_coef(gp_model_loaded, std_err = TRUE)))
  })

  test_that("Vecchia approximation with a space-time covariance function: one-day-ahead predictions ", {

    # Other locations on every day: for the same locations on every day, the neighbors that are selected among
    #   candidates with equal distances can depend on rounding errors of the covariance parameters
    num_locations <- 15
    num_days <- 12
    n_st <- num_locations * num_days
    coords_st <- cbind(rep(1:num_days, each = num_locations), matrix(sim_rand_unif(n=n_st*2, init_c=0.52), ncol=2))
    D_st <- as.matrix(dist(coords_st %*% diag(c(1 / 3, 1 / 0.3, 1 / 0.3))))
    C_st <- t(chol(exp(-D_st) + diag(1E-10, n_st)))
    y_st <- as.vector(C_st %*% qnorm(sim_rand_unif(n=n_st, init_c=0.21))) +
      0.1 * qnorm(sim_rand_unif(n=n_st, init_c=0.37))
    ind_train <- which(coords_st[,1] <= 10)
    gp_model <- fitGPModel(gp_coords = coords_st[ind_train,], cov_function = "matern_space_time", cov_fct_shape = 0.5,
                           gp_approx = "vecchia", num_neighbors = 10, y = y_st[ind_train])
    set_prediction_data(gp_model, num_neighbors_pred = 15)
    cov_pars <- gp_model$get_cov_pars()
    for (day in 11:12) {
      ind_cond <- which(coords_st[,1] < day)
      ind_pred <- which(coords_st[,1] == day)
      set_conditioning_data(gp_model, y = y_st[ind_cond], gp_coords = coords_st[ind_cond,])
      pred <- predict(gp_model, gp_coords_pred = coords_st[ind_pred,], predict_var = TRUE)
      gp_model_new <- GPModel(gp_coords = coords_st[ind_cond,], cov_function = "matern_space_time", cov_fct_shape = 0.5,
                              gp_approx = "vecchia", num_neighbors = 10)
      set_prediction_data(gp_model_new, num_neighbors_pred = 15)
      pred_new <- predict(gp_model_new, y = y_st[ind_cond], gp_coords_pred = coords_st[ind_pred,],
                          cov_pars = cov_pars, predict_var = TRUE)
      expect_lt(max(abs(pred$mu - pred_new$mu)), TOLERANCE)
      expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)
    }
    expect_identical(gp_model$get_cov_pars(), cov_pars)
  })

  test_that("Non-Gaussian likelihood with auxiliary parameters, grouped random effects, and new groups ", {

    group <- rep(1:30, each = 5)
    group_pred <- c(1, 2, 25, 30, 31)
    X_group_pred <- cbind(rep(1, length(group_pred)), c(0.1, 0.5, 0.9, 0.3, 0.7))
    b_group <- 0.5 * qnorm(sim_rand_unif(n=31, init_c=0.11))
    mu <- exp(as.vector(X %*% c(0.5, 1)) + b_group[group])
    y_gamma <- qgamma(sim_rand_unif(n=n, init_c=0.43), shape = 2, scale = mu / 2)
    # The groups 21 to 30 are not in the data used for estimating the parameters
    gp_model <- fitGPModel(group_data = group[ind_est], likelihood = "gamma", y = y_gamma[ind_est], X = X[ind_est,])
    cov_pars <- gp_model$get_cov_pars()
    coef <- gp_model$get_coef()
    aux_pars <- gp_model$get_aux_pars()
    set_conditioning_data(gp_model, y = y_gamma, group_data = group, X = X)
    expect_identical(gp_model$get_cov_pars(), cov_pars)
    expect_identical(gp_model$get_coef(), coef)
    expect_identical(gp_model$get_aux_pars(), aux_pars)
    gp_model_new <- GPModel(group_data = group, likelihood = "gamma")
    set_optim_params(gp_model_new, params = list(init_aux_pars = aux_pars))
    for (predict_response in c(FALSE, TRUE)) {
      pred <- predict(gp_model, group_data_pred = group_pred, X_pred = X_group_pred,
                      predict_var = TRUE, predict_response = predict_response)
      pred_new <- predict(gp_model_new, y = y_gamma, group_data_pred = group_pred, cov_pars = cov_pars,
                          offset = as.vector(X %*% coef), offset_pred = as.vector(X_group_pred %*% coef),
                          predict_var = TRUE, predict_response = predict_response)
      expect_lt(max(abs(pred$mu - pred_new$mu)), TOLERANCE)
      expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)
    }
    # Random effects of the conditioning data
    re_pred <- predict_training_data_random_effects(gp_model, predict_var = TRUE)
    expect_equal(nrow(re_pred), n)
    pred_latent <- predict(gp_model, group_data_pred = group[c(1, n)], X_pred = matrix(0, 2, 2), predict_var = TRUE,
                           predict_response = FALSE)
    expect_lt(max(abs(re_pred[c(1, n), 1] - pred_latent$mu)), TOLERANCE)
    expect_lt(max(abs(re_pred[c(1, n), 2] - pred_latent$var)), TOLERANCE)
  })

  test_that("FITC approximation, cluster_ids, and weights ", {

    # The inducing points are selected anew for the new data
    gp_model <- fitGPModel(gp_coords = coords[ind_est,], cov_function = "exponential", gp_approx = "fitc",
                           num_ind_points = 20, y = y[ind_est])
    cov_pars <- gp_model$get_cov_pars()
    set_conditioning_data(gp_model, y = y, gp_coords = coords)
    pred <- predict(gp_model, gp_coords_pred = coords_pred, predict_var = TRUE)
    gp_model_new <- GPModel(gp_coords = coords, cov_function = "exponential", gp_approx = "fitc", num_ind_points = 20)
    pred_new <- predict(gp_model_new, y = y, gp_coords_pred = coords_pred, cov_pars = cov_pars, predict_var = TRUE)
    expect_lt(max(abs(pred$mu - pred_new$mu)), TOLERANCE)
    expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)

    # Cluster IDs that are not integers are mapped to integers anew, also those of the data for predictions that has
    #   been set with 'set_prediction_data'
    group <- rep(1:30, each = 5)
    cluster_ids <- rep(c("a", "b"), each = n / 2)
    cluster_ids_new <- rep(c("b", "c"), each = n / 2)
    weights <- rep(c(0.5, 1.5), n / 2)
    gp_model <- fitGPModel(group_data = group[ind_est], cluster_ids = cluster_ids[ind_est], weights = weights[ind_est],
                           y = y[ind_est])
    cov_pars <- gp_model$get_cov_pars()
    # The clusters 'c' and 'd' are not in the data used for estimating the parameters, and 'd' is in no data
    group_pred <- c(1, 30, 30, 31)
    cluster_ids_pred <- c("b", "b", "c", "d")
    set_prediction_data(gp_model, group_data_pred = group_pred, cluster_ids_pred = cluster_ids_pred)
    expect_error(set_conditioning_data(gp_model, y = y, group_data = group, cluster_ids = cluster_ids_new))# missing weights
    set_conditioning_data(gp_model, y = y, group_data = group, cluster_ids = cluster_ids_new, weights = weights)
    pred <- predict(gp_model, group_data_pred = group_pred, cluster_ids_pred = cluster_ids_pred, predict_var = TRUE)
    pred_saved <- predict(gp_model, use_saved_data = TRUE, predict_var = TRUE)
    gp_model_new <- GPModel(group_data = group, cluster_ids = cluster_ids_new, weights = weights)
    pred_new <- predict(gp_model_new, y = y, group_data_pred = group_pred, cluster_ids_pred = cluster_ids_pred,
                        cov_pars = cov_pars, predict_var = TRUE)
    expect_lt(max(abs(pred$mu - pred_new$mu)), TOLERANCE)
    expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)
    expect_lt(max(abs(pred_saved$mu - pred_new$mu)), TOLERANCE)
    expect_lt(max(abs(pred_saved$var - pred_new$var)), TOLERANCE)
    # Cluster IDs that have been replaced by data for predictions for another number of points are not set again
    set_prediction_data(gp_model, group_data_pred = group_pred[1:2])
    set_conditioning_data(gp_model, y = y, group_data = group, cluster_ids = cluster_ids, weights = weights)
    expect_error(predict(gp_model, use_saved_data = TRUE), "Missing cluster_id data")
  })

  test_that("AR1 multifidelity Gaussian process with fidelity-specific means ", {

    x_low <- seq(0.02, 0.98, length.out = 18)
    x_high <- seq(0.04, 0.96, length.out = 14) + 0.001
    coords_mf <- rbind(cbind(x_low, 0), cbind(x_high, 1))
    fidelity <- coords_mf[, 2]
    n_mf <- nrow(coords_mf)
    X_mf <- cbind(1, coords_mf[, 1])
    y_mf <- sin(6 * coords_mf[, 1]) + 0.5 * fidelity + 0.1 * qnorm(sim_rand_unif(n=n_mf, init_c=0.27))
    ind_est_mf <- c(1:12, 19:28)
    coords_pred_mf <- rbind(c(0.25, 0), c(0.25, 1), c(0.7, 1))
    X_pred_mf <- cbind(1, coords_pred_mf[, 1])
    # Linear means of the low and the high fidelity. The intercepts of the two fidelities give a warning that
    #   there is no intercept
    capture.output(gp_model <- fitGPModel(gp_coords = coords_mf[ind_est_mf,], cov_function = "ar1_mf_exponential",
                                          y = y_mf[ind_est_mf], X = X_mf[ind_est_mf,]), file = "NUL")
    cov_pars <- gp_model$get_cov_pars()
    coef <- gp_model$get_coef()
    set_conditioning_data(gp_model, y = y_mf, gp_coords = coords_mf, X = X_mf)
    pred <- predict(gp_model, gp_coords_pred = coords_pred_mf, X_pred = X_pred_mf, predict_var = TRUE)
    X_mf_expanded <- cbind(X_mf * (1 - fidelity), X_mf * fidelity)
    X_pred_expanded <- cbind(X_pred_mf * (1 - coords_pred_mf[, 2]), X_pred_mf * coords_pred_mf[, 2])
    gp_model_new <- GPModel(gp_coords = coords_mf, cov_function = "ar1_mf_exponential")
    pred_new <- predict(gp_model_new, y = y_mf, gp_coords_pred = coords_pred_mf, cov_pars = cov_pars,
                        offset = as.vector(X_mf_expanded %*% coef), predict_var = TRUE)
    expect_lt(max(abs(pred$mu - pred_new$mu - as.vector(X_pred_expanded %*% coef))), TOLERANCE)
    expect_lt(max(abs(pred$var - pred_new$var)), TOLERANCE)
    # Tree ensembles of the low and the high fidelity
    features <- cbind(x = coords_mf[, 1], nonlinear = sin(4 * coords_mf[, 1]))
    features_pred <- cbind(x = coords_pred_mf[, 1], nonlinear = sin(4 * coords_pred_mf[, 1]))
    gp_model <- GPModel(gp_coords = coords_mf[ind_est_mf,], cov_function = "ar1_mf_exponential")
    bst <- gpb.train(data = gpb.Dataset(data = features[ind_est_mf,], label = y_mf[ind_est_mf]), gp_model = gp_model,
                     nrounds = 5, learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 4, objective = "regression_l2",
                     verbose = 0)
    cov_pars <- gp_model$get_cov_pars()
    set_conditioning_data(bst, data = features, label = y_mf, gp_coords = coords_mf)
    pred <- predict(bst, data = features_pred, gp_coords_pred = coords_pred_mf, predict_var = TRUE)
    F_cond <- predict(bst, data = features, gp_coords_pred = coords_mf, pred_latent = TRUE, ignore_gp_model = TRUE)
    F_pred <- predict(bst, data = features_pred, gp_coords_pred = coords_pred_mf, pred_latent = TRUE,
                      ignore_gp_model = TRUE)
    gp_model_new <- GPModel(gp_coords = coords_mf, cov_function = "ar1_mf_exponential")
    pred_new <- predict(gp_model_new, y = y_mf - F_cond, gp_coords_pred = coords_pred_mf, cov_pars = cov_pars,
                        predict_var = TRUE)
    expect_lt(max(abs(pred$response_mean - pred_new$mu - F_pred)), TOLERANCE)
    expect_lt(max(abs(pred$response_var - pred_new$var)), TOLERANCE)
  })

  test_that("GPBoost algorithm ", {

    X_feat <- matrix(sim_rand_unif(n=n*2, init_c=0.67), ncol=2)
    X_feat_pred <- matrix(sim_rand_unif(n=n_pred*2, init_c=0.79), ncol=2)
    f <- 2 * X_feat[,1] + sin(5 * X_feat[,2])
    y_gpb <- f + b + 0.3 * qnorm(sim_rand_unif(n=n, init_c=0.61))
    y_bin <- as.numeric(f - 1 + b > 0)
    offset_cond <- 0.3 * sin(1:n / 7)
    for (likelihood in c("gaussian", "bernoulli_probit")) {
      if (likelihood == "gaussian") {
        label <- y_gpb
      } else {
        label <- y_bin
      }
      gp_model <- GPModel(gp_coords = coords[ind_est,], cov_function = "exponential", likelihood = likelihood)
      bst <- gpboost(data = X_feat[ind_est,], label = label[ind_est], gp_model = gp_model,
                     nrounds = 10, learning_rate = 0.1, max_depth = 3, min_data_in_leaf = 5, verbose = 0)
      cov_pars <- gp_model$get_cov_pars()
      expect_error(set_conditioning_data(gp_model, y = label, gp_coords = coords))# needs the booster
      # Wrong numbers of features
      expect_error(set_conditioning_data(bst, data = X_feat[,1,drop=FALSE], label = label, gp_coords = coords))
      expect_error(set_conditioning_data(bst, data = cbind(X_feat, 0), label = label, gp_coords = coords))
      set_conditioning_data(bst, data = X_feat, label = label, gp_coords = coords, offset = offset_cond)
      expect_identical(gp_model$get_cov_pars(), cov_pars)
      pred <- predict(bst, data = X_feat_pred, gp_coords_pred = coords_pred, predict_var = TRUE, pred_latent = TRUE)
      pred_resp <- predict(bst, data = X_feat_pred, gp_coords_pred = coords_pred, predict_var = TRUE, pred_latent = FALSE)
      # Model created with the new data and the fixed effects of the tree ensemble
      F_cond <- predict(bst, data = X_feat, pred_latent = TRUE, ignore_gp_model = TRUE) + offset_cond
      F_pred <- predict(bst, data = X_feat_pred, pred_latent = TRUE, ignore_gp_model = TRUE)
      gp_model_new <- GPModel(gp_coords = coords, cov_function = "exponential", likelihood = likelihood)
      if (likelihood == "gaussian") {
        pred_new <- predict(gp_model_new, y = label - F_cond, gp_coords_pred = coords_pred, cov_pars = cov_pars,
                            predict_var = TRUE, predict_response = FALSE)
        pred_resp_new <- predict(gp_model_new, y = label - F_cond, gp_coords_pred = coords_pred, cov_pars = cov_pars,
                                 predict_var = TRUE, predict_response = TRUE)
        pred_resp_new$mu <- pred_resp_new$mu + F_pred
      } else {
        pred_new <- predict(gp_model_new, y = label, gp_coords_pred = coords_pred, cov_pars = cov_pars, offset = F_cond,
                            predict_var = TRUE, predict_response = FALSE)
        pred_resp_new <- predict(gp_model_new, y = label, gp_coords_pred = coords_pred, cov_pars = cov_pars,
                                 offset = F_cond, offset_pred = F_pred, predict_var = TRUE, predict_response = TRUE)
      }
      expect_lt(max(abs(pred$fixed_effect - F_pred)), TOLERANCE)
      expect_lt(max(abs(pred$random_effect_mean - pred_new$mu)), TOLERANCE)
      expect_lt(max(abs(pred$random_effect_cov - pred_new$var)), TOLERANCE)
      expect_lt(max(abs(pred_resp$response_mean - pred_resp_new$mu)), TOLERANCE)
      expect_lt(max(abs(pred_resp$response_var - pred_resp_new$var)), TOLERANCE)
      if (likelihood != "gaussian") {
        re_pred <- predict_training_data_random_effects(bst, predict_var = TRUE)
        expect_equal(nrow(re_pred), n)
      }
      # The booster can neither be trained, rolled back, nor evaluated with its training data anymore
      expect_error(bst$update())
      expect_error(bst$rollback_one_iter())
      expect_equal(bst$current_iter(), 10L)
      expect_error(bst$eval_train())
      # Saving and loading
      bst_loaded <- lapply(c(FALSE, TRUE), function(save_raw_data) {
        gpb.load(model_str = bst$save_model_to_string(save_raw_data = save_raw_data))
      })
      for (bst_loaded_i in bst_loaded) {
        pred_loaded <- predict(bst_loaded_i, data = X_feat_pred, gp_coords_pred = coords_pred, predict_var = TRUE,
                               pred_latent = FALSE)
        expect_lt(max(abs(pred_loaded$response_mean - pred_resp$response_mean)), TOLERANCE)
        expect_lt(max(abs(pred_loaded$response_var - pred_resp$response_var)), TOLERANCE)
      }
      # The conditioning data of loaded boosters can be replaced as well
      ind_window <- 51:n
      set_conditioning_data(bst, data = X_feat[ind_window,], label = label[ind_window], gp_coords = coords[ind_window,],
                            offset = offset_cond[ind_window])
      pred_window <- predict(bst, data = X_feat_pred, gp_coords_pred = coords_pred, predict_var = TRUE,
                             pred_latent = FALSE)
      for (bst_loaded_i in bst_loaded) {
        set_conditioning_data(bst_loaded_i, data = X_feat[ind_window,], label = label[ind_window],
                              gp_coords = coords[ind_window,], offset = offset_cond[ind_window])
        pred_loaded <- predict(bst_loaded_i, data = X_feat_pred, gp_coords_pred = coords_pred, predict_var = TRUE,
                               pred_latent = FALSE)
        expect_lt(max(abs(pred_loaded$response_mean - pred_window$response_mean)), TOLERANCE)
        expect_lt(max(abs(pred_loaded$response_var - pred_window$response_var)), TOLERANCE)
      }
    }
  })

}
