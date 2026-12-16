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
  
  test_that("VIF or Full scale Vecchia", {
    
    y <- eps + X%*%beta + xi
    coord_test <- cbind(c(0.1,0.2,0.7),c(0.9,0.4,0.55))
    # coord_test <- coords[1:3,] # works also with this
    X_test <- cbind(rep(1,3),c(-0.5,0.2,0.4))
    cov_pars_pred <- c(0.1,1,0.1)
    init_cov_pars <- c(var(y)/2,var(y)/2,mean(dist(coords))/3)
    params = OPTIM_PARAMS_BFGS
    params$init_cov_pars <- init_cov_pars
    
    vec_kNN_search <- c("euclidean-based kNN","correlation-based kNN")
    TOLERANCE <- TOLERANCE_LOOSE
    for (i in vec_kNN_search) {
      if(i == "euclidean-based kNN"){
        gp_approx <- "full_scale_vecchia"
      } else {
        gp_approx <- "full_scale_vecchia_correlation_based"
      }
      # No Approximation
      capture.output( gp_model_no_approx <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                                       y = y, X = X, params = OPTIM_PARAMS_BFGS), file='NUL')
      nll_exp <- gp_model_no_approx$get_current_neg_log_likelihood() + 0.
      pred_var_no_approx <- predict(gp_model_no_approx, gp_coords_pred = coord_test,
                                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
      pred_cov_no_approx <- predict(gp_model_no_approx, gp_coords_pred = coord_test, cov_pars = cov_pars_pred,
                                    X_pred = X_test, predict_cov = TRUE)
      capture.output( gp_model <- GPModel(gp_coords = coords, cov_function = "exponential"), file='NUL')
      pred_var_no_X_no_approx <- predict(gp_model, y = y, gp_coords_pred = coord_test, predict_var = TRUE, cov_pars = cov_pars_pred)
      pred_cov_no_X_no_approx <- predict(gp_model, y = y, gp_coords_pred = coord_test, predict_cov = TRUE, cov_pars = cov_pars_pred)
      
      # With VIF and a lot of Vecchia neighbors and 60 inducing points
      capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                             gp_approx = gp_approx,num_ind_points = 60,num_neighbors = 50,
                                             y = y, X = X,  matrix_inversion_method = "cholesky",
                                             params = OPTIM_PARAMS_BFGS), file='NUL')
      
      expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE)) - as.vector(gp_model_no_approx$get_cov_pars(std_err = FALSE)))),TOLERANCE)
      expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE)) - as.vector(gp_model_no_approx$get_coef(std_err = FALSE)))),TOLERANCE)
      expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_exp),TOLERANCE)
      expect_equal(gp_model$get_num_optim_iter(), gp_model_no_approx$get_num_optim_iter())
      # Prediction 
      pred <- predict(gp_model, gp_coords_pred = coord_test,
                      X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
      expect_lt(sum(abs(pred$mu - pred_var_no_approx$mu)),0.1)
      expect_lt(sum(abs(as.vector(pred$var) - as.vector(pred_var_no_approx$var))),0.2)
      
      # Prediction without X
      capture.output( gp_model <- GPModel(gp_coords = coords, cov_function = "exponential", gp_approx = gp_approx,
                                          num_ind_points = 60, num_neighbors = 50,
                                          matrix_inversion_method = "cholesky"), file='NUL')
      pred <- predict(gp_model, y = y, gp_coords_pred = coord_test, predict_var = TRUE, cov_pars = cov_pars_pred)
      expect_lt(sum(abs(pred$mu - pred_var_no_X_no_approx$mu)),TOLERANCE)
      expect_lt(sum(abs(as.vector(pred$var) - as.vector(pred_var_no_X_no_approx$var))),0.02)
      
      
      # With VIF and n-1 inducing points and 5 Vecchia neighbors
      capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                             gp_approx = gp_approx,num_ind_points = n-1,num_neighbors = 5,
                                             y = y, X = X,  matrix_inversion_method = "cholesky",
                                             params = OPTIM_PARAMS_BFGS), file='NUL')
      expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE)) - as.vector(gp_model_no_approx$get_cov_pars(std_err = FALSE)))),TOLERANCE)
      expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE)) - as.vector(gp_model_no_approx$get_coef(std_err = FALSE)))),TOLERANCE)
      expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_exp),TOLERANCE)
      expect_equal(gp_model$get_num_optim_iter(), gp_model_no_approx$get_num_optim_iter())
      # Prediction 
      pred <- predict(gp_model, gp_coords_pred = coord_test,
                      X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
      expect_lt(sum(abs(pred$mu - pred_var_no_approx$mu)),TOLERANCE)
      expect_lt(sum(abs(as.vector(pred$var) - as.vector(pred_var_no_approx$var))),TOLERANCE)
      pred <- predict(gp_model, gp_coords_pred = coord_test, cov_pars = cov_pars_pred,
                      X_pred = X_test, predict_cov = TRUE)
      expect_lt(sum(abs(pred$mu - pred_cov_no_approx$mu)),TOLERANCE)
      expect_lt(sum(abs(as.vector(pred$cov) - as.vector(pred_cov_no_approx$cov))),TOLERANCE)
      
      # With VIF and 50 inducing points and 15 Vecchia neighbors
      capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                             gp_approx = gp_approx,num_ind_points = 50,num_neighbors = 15,
                                             y = y, X = X,  matrix_inversion_method = "cholesky",
                                             params = OPTIM_PARAMS_BFGS), file='NUL')
      cov_pars <- c(0.009170148 , 1.002068032 , 0.095036760)
      coef <- c(2.305036, 1.899353)
      num_it <- 16
      expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars)),TOLERANCE)
      expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef)),TOLERANCE)
      # Prediction 
      pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_var = TRUE)
      if(i == "euclidean-based kNN"){
        expected_mu <- c(1.197409, 4.062989, 3.156590) 
        expected_var <- c(0.6299383, 0.3469613, 0.4251834)
      } else {
        expected_mu <- c(1.196875, 4.063326, 3.156890)
        expected_var <- c(0.6303005, 0.3469042, 0.4254070)
      }
      expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE)
      expect_lt(sum(abs(as.vector(pred$var)-expected_var)),TOLERANCE)
      # Sampling from posterior
      pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_response = TRUE, 
                      sample_posterior = TRUE, num_post_samples = 100000)
      tol_mu <- 0.01
      tol_cov <- 0.01
      expect_lt(sum(abs(apply(pred$posterior_samples,1,mean)-expected_mu)), tol_mu)
      expect_lt(sum(abs(as.vector(diag(cov(t(pred$posterior_samples))))-expected_var)), tol_cov)
      # Sampling from prior
      pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_response = TRUE,
                      cov_pars = c(1E-20,sigma2_1,rho), sample_prior = TRUE, num_prior_samples = 100000)
      tol_mean <- 0.01
      tol_cov <- 0.01
      expect_lt(mean(abs(apply(pred$prior_samples[1:5,],1,mean)-rep(0,5))), tol_mean)
      cov_mat_prior <- cov(t(pred$prior))
      expect_lt(mean(abs(as.vector(cov_mat_prior[lower.tri(cov_mat_prior)])-as.vector(Sigma[lower.tri(Sigma)]))), tol_cov)
      if (i == "euclidean-based kNN") {
        # Holding some parameters fix
        params_fix <- params
        params_fix$estimate_cov_par_index <- c(1,0,0)
        invisible(capture.output( gp_model_fix <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                                             gp_approx = gp_approx, num_ind_points = 50, num_neighbors = 10,
                                                             y = y, X = X,  matrix_inversion_method = "cholesky",
                                                             params = params_fix) ))
        cov_pars_fix <- c(0.05473032413, 1.43524508454, 0.17864807736)
        nll_fix <- 122.9756055
        expect_lt(sum(abs(as.vector(gp_model_fix$get_cov_pars(std_err = FALSE))-cov_pars_fix)), TOLERANCE_LOOSE)
        expect_lt(sum(abs(gp_model_fix$get_cov_pars(std_err = FALSE)[c(2,3)]-params_fix$init_cov_pars[c(2,3)])),TOLERANCE_STRICT)
        # 0.051 has been measured with clang + libc++ in the clang-asan container of R-hub
        expect_lt(sum(abs(gp_model_fix$get_current_neg_log_likelihood()-nll_fix)), relax_tolerance(0.04, nll_fix))
        params_fix$estimate_cov_par_index <- c(1,1,0)
        gp_model_fix <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                   gp_approx = gp_approx, num_ind_points = 50, num_neighbors = 10,
                                   y = y, X = X,  matrix_inversion_method = "cholesky",
                                   params = params_fix)
        expect_lt(sum(abs(gp_model_fix$get_cov_pars(std_err = FALSE)[c(3)]-params_fix$init_cov_pars[c(3)])),TOLERANCE_STRICT)
        params_fix$estimate_cov_par_index <- c(0,1,0)
        gp_model_fix <- fitGPModel(gp_coords = coords, cov_function = "exponential",
                                   gp_approx = gp_approx, num_ind_points = 50, num_neighbors = 10,
                                   y = y, X = X,  matrix_inversion_method = "cholesky",
                                   params = params_fix)
        expect_lt(sum(abs(gp_model_fix$get_cov_pars(std_err = FALSE)[c(1,3)]-params_fix$init_cov_pars[c(1,3)])),TOLERANCE_STRICT)
      }
    }# end loop over i (vec_kNN_search)
  })

  test_that("VIF predictive covariance matrix for a large marginal variance ", {

    # The predictive covariance was calculated as a sum of terms of the order of the marginal variance that cancel. For
    #   a large marginal variance, the covariance matrix of the response variable had negative eigenvalues and
    #   diagonal entries smaller than the error variance, which are impossible
    n_v <- 60
    coords_v <- matrix(sim_rand_unif(n = 2 * n_v, init_c = 0.4321), ncol = 2)
    y_v <- qnorm(sim_rand_unif(n = n_v, init_c = 0.2468))
    coords_pred_v <- matrix(sim_rand_unif(n = 2 * 20, init_c = 0.1357), ncol = 2)
    for (pred_type in c("order_obs_first_cond_obs_only", "order_obs_first_cond_all")) {
      gp_model <- GPModel(gp_coords = coords_v, cov_function = "matern", cov_fct_shape = 1.5, gp_approx = "full_scale_vecchia",
                          num_ind_points = 5, num_neighbors = 6, vecchia_ordering = "none")
      gp_model$set_prediction_data(vecchia_pred_type = pred_type, num_neighbors_pred = 6)
      pred <- predict(gp_model, y = y_v, gp_coords_pred = coords_pred_v, cov_pars = c(1, 1e8, 100),
                      predict_cov_mat = TRUE, predict_response = TRUE)
      expect_gt(min(eigen(pred$cov, symmetric = TRUE, only.values = TRUE)$values), 0)
      expect_gt(min(diag(pred$cov)), 1 - 1e-6)# at least the error variance
      pred_var <- predict(gp_model, y = y_v, gp_coords_pred = coords_pred_v, cov_pars = c(1, 1e8, 100),
                          predict_var = TRUE, predict_response = TRUE)
      expect_lt(max(abs(pred_var$var - diag(pred$cov))), TOLERANCE_STRICT * max(diag(pred$cov)))
    }
  })

  test_that("VIF with residual-correlation-based neighbors, a point of zero variance, and duplicate coordinates ", {
    # The residual variance of the 'hurst' covariance is zero at the origin, and rounding errors can make the absolute
    # residual correlations of duplicate coordinates larger than one
    y <- eps + xi
    coords_h <- coords
    coords_h[60, ] <- 0
    capture.output( gp_model <- GPModel(gp_coords = coords_h, cov_function = "hurst", gp_approx = "full_scale_vecchia_correlation_based",
                                        num_ind_points = 10, num_neighbors = 5, vecchia_ordering = "none"), file='NUL')
    expect_true(is.finite(gp_model$neg_log_likelihood(cov_pars = c(0.1, 1, 0.6), y = y)))
    coords_dup <- coords
    coords_dup[2:30, ] <- rep(coords[1, ], each = 29)
    capture.output( gp_model <- GPModel(gp_coords = coords_dup, cov_function = "exponential", gp_approx = "full_scale_vecchia_correlation_based",
                                        num_ind_points = 20, num_neighbors = 10, vecchia_ordering = "none"), file='NUL')
    expect_true(is.finite(gp_model$neg_log_likelihood(cov_pars = c(0.2, 1, 0.3), y = y)))
  })

  test_that("VIF with residual-correlation-based neighbors found with a k-d tree ", {
    # For these data, the neighbors with the largest residual correlations of the observed points and of the 500
    # prediction points are found with a k-d tree, and the ones of fewer than 128 prediction points with brute force.
    # The expected likelihoods are calculated with brute force. The ordering is 'none' since 'std::shuffle' gives different
    # random orderings with different standard libraries. With neighbors among the observed points only, the predictions
    # do not depend on the other prediction points
    n_loc <- 150
    n_times <- 20
    locations <- matrix(sim_rand_unif(n = 2 * n_loc, init_c = 0.43), ncol = 2)
    coords_space_time <- cbind(rep(1:n_times, each = n_loc), locations[rep(1:n_loc, n_times), ])
    coords_pred_space_time <- cbind(1 + floor((n_times + 1) * sim_rand_unif(n = 500, init_c = 0.62)),
                                    matrix(sim_rand_unif(n = 1000, init_c = 0.71), ncol = 2))
    coords_2d <- matrix(sim_rand_unif(n = 6000, init_c = 0.38), ncol = 2)
    coords_2d[2:30, ] <- rep(coords_2d[1, ], each = 29)
    coords_3d <- matrix(sim_rand_unif(n = 9000, init_c = 0.52), ncol = 3)
    settings <- list(
      list(coords = coords_space_time, coords_pred = coords_pred_space_time, cov_function = "space_time_gneiting",
           ind_points_selection = "space_time_kmeans++", cov_pars = c(0.1, 1, 0.5, 80, 0.5, 1.5, 0.9, 0.1), nll = 5084.8382645356),
      list(coords = coords_space_time, coords_pred = coords_pred_space_time, cov_function = "space_time_gneiting_powered_exponential",
           ind_points_selection = "space_time_kmeans++", cov_pars = c(0.1, 1, 0.5, 80, 0.5, 0.7, 0.9, 0.1), nll = 5039.1784581650),
      list(coords = coords_2d, coords_pred = matrix(sim_rand_unif(n = 1000, init_c = 0.11), ncol = 2), cov_function = "matern",
           ind_points_selection = "kmeans++", cov_pars = c(0.1, 1, 0.05), nll = 10454.8759004772),
      list(coords = coords_3d, coords_pred = matrix(sim_rand_unif(n = 1500, init_c = 0.19), ncol = 3), cov_function = "matern_ard",
           ind_points_selection = "kmeans++", cov_pars = c(0.1, 1, 0.05, 0.1, 0.15), nll = 6962.9807281984)
    )
    for (setting in settings) {
      y <- qnorm(sim_rand_unif(n = nrow(setting$coords), init_c = 0.27))
      capture.output( gp_model <- GPModel(gp_coords = setting$coords, cov_function = setting$cov_function, cov_fct_shape = 1.5,
                                          gp_approx = "full_scale_vecchia_correlation_based", num_ind_points = 20, num_neighbors = 20,
                                          ind_points_selection = setting$ind_points_selection, vecchia_ordering = "none"), file='NUL')
      nll <- gp_model$neg_log_likelihood(cov_pars = setting$cov_pars, y = y)
      expect_lt(abs(nll - setting$nll), relax_tolerance_nll(TOLERANCE_STRICT))
      pred <- predict(gp_model, y = y, gp_coords_pred = setting$coords_pred, cov_pars = setting$cov_pars, predict_var = TRUE)
      for (first in seq(1, 500, by = 100)) {
        ind <- first:(first + 99)
        pred_part <- predict(gp_model, y = y, gp_coords_pred = setting$coords_pred[ind, ], cov_pars = setting$cov_pars,
                             predict_var = TRUE)
        expect_lt(max(abs(pred$mu[ind] - pred_part$mu)), 1e-10)
        expect_lt(max(abs(pred$var[ind] - pred_part$var)), 1e-10)
      }
    }
  })

  test_that("VIF with the data ordered by time ", {
    # The inducing point and the Vecchia components have to use the same order of the data. With all previous points as
    # neighbors, the VIF approximation is exact for every ordering. The times are distinct
    n_time <- 90
    time <- (order(sim_rand_unif(n = n_time, init_c = 0.4127)) - 1) / n_time
    coords_time <- cbind(time, matrix(sim_rand_unif(n = 2 * n_time, init_c = 0.6713), ncol = 2))
    y_time <- cos(6 * coords_time[, 1]) + 0.2 * qnorm(sim_rand_unif(n = n_time, init_c = 0.2193))
    coords_pred_time <- coords_time[1:5, ] + 0.01
    cov_pars_time <- c(0.12, 1, 0.3, 0.5)
    capture.output( gp_model <- GPModel(gp_coords = coords_time, cov_function = "matern_space_time", cov_fct_shape = 1.5,
                                        gp_approx = "none"), file='NUL')
    nll_exact <- gp_model$neg_log_likelihood(cov_pars = cov_pars_time, y = y_time)
    sorted <- order(coords_time[, 1])
    for (gp_approx in c("full_scale_vecchia", "full_scale_vecchia_correlation_based")) {
      for (vecchia_ordering in c("time", "time_random_space")) {
        capture.output( gp_model <- GPModel(gp_coords = coords_time, cov_function = "matern_space_time", cov_fct_shape = 1.5,
                                            gp_approx = gp_approx, num_neighbors = n_time - 1, num_ind_points = 8,
                                            vecchia_ordering = vecchia_ordering), file='NUL')
        expect_lt(abs(gp_model$neg_log_likelihood(cov_pars = cov_pars_time, y = y_time) - nll_exact), TOLERANCE_STRICT)
      }
      # With fewer neighbors, the ordering by time gives the same likelihood and predictions as data that are sorted by time
      capture.output( gp_model <- GPModel(gp_coords = coords_time, cov_function = "matern_space_time", cov_fct_shape = 1.5,
                                          gp_approx = gp_approx, num_neighbors = 10, num_ind_points = 8,
                                          vecchia_ordering = "time"), file='NUL')
      nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars_time, y = y_time)
      pred <- predict(gp_model, y = y_time, gp_coords_pred = coords_pred_time, cov_pars = cov_pars_time, predict_var = TRUE)
      capture.output( gp_model <- GPModel(gp_coords = coords_time[sorted, ], cov_function = "matern_space_time", cov_fct_shape = 1.5,
                                          gp_approx = gp_approx, num_neighbors = 10, num_ind_points = 8,
                                          vecchia_ordering = "none"), file='NUL')
      expect_lt(abs(nll - gp_model$neg_log_likelihood(cov_pars = cov_pars_time, y = y_time[sorted])), 1e-10)
      pred_sorted <- predict(gp_model, y = y_time[sorted], gp_coords_pred = coords_pred_time, cov_pars = cov_pars_time,
                             predict_var = TRUE)
      expect_lt(max(abs(pred$mu - pred_sorted$mu)), 1e-10)
      expect_lt(max(abs(pred$var - pred_sorted$var)), 1e-10)
    }
  })

}
