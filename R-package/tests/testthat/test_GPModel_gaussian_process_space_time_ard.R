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
  
  test_that("Space-time Gaussian process model with linear regression term ", {
    # Simulate data
    time <- 1:n
    us <- sim_rand_unif(n=n, init_c=0.6418)
    nt <- 20
    for (i in 1:nt) {
      time[us<i/nt & us >= (i-1)/nt] <- i
    } 
    rho_time <- 2
    coords_ST_scaled <- cbind(time/rho_time, coords/rho)
    D_ST <- as.matrix(dist(coords_ST_scaled))
    Sigma_ST <- sigma2_1 * exp(-D_ST) + diag(1E-20,n)
    C_ST <- t(chol(Sigma_ST))
    b_ST <- qnorm(sim_rand_unif(n=n, init_c=0.688))
    eps_ST <- as.vector(C_ST %*% b_ST)
    y <- eps_ST + X%*%beta + xi
    
    init_cov_pars_ST <- c(var(y)/2,var(y)/2,mean(dist(time))/3,mean(dist(coords))/3)
    params_ST = OPTIM_PARAMS_BFGS
    params_ST$init_cov_pars <- init_cov_pars_ST
    
    cov_pars_nll <- c(0.1, 1.6, rho_time * 0.5, 2 * rho)
    coord_test <- rbind(c(10000,0.2,0.9), cbind(time, coords)[c(1,10),])
    coord_test[-1,c(2:3)] <- coord_test[-1,c(2:3)] + 0.01
    X_test <- cbind(rep(1,3),c(0,0,0))
    cov_pars_pred <- c(1, 1, rho_time, rho)
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_exp <- 272.1497719
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                           y = y, X = X, params = params_ST)
    cov_pars <- c(0.0000580483961, 0.2722859690020, 1.0181004093911, 0.3212035580580, 1.3496061931943, 0.7536302404641, 0.1157315017765, 0.0532282672019)
    coef <- c(1.9593121521, 0.1479700951, 2.1693074509, 0.1392691184)
    nrounds <- 36
    nll_opt <- 138.1879339
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu <- c(1.959312152, 1.940440108, 2.566912825)
    expected_cov <- c(2.0000000000, 0.0000000000, 0.0000000000, 0.0000000000, 
                      1.5919472301920 , 0.0001229642924, 0.0000000000, 0.0001229642924, 1.5650143857452)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    
    ## Other shape parameters
    init_cov_pars_ST_15 <- c(var(y)/2,var(y)/2,mean(dist(time))/4.7*sqrt(3),mean(dist(coords))/4.7*sqrt(3))
    params_ST_15 = OPTIM_PARAMS_BFGS
    params_ST_15$init_cov_pars <- init_cov_pars_ST_15
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 1.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_1_5_exp <- 288.6072086
    expect_lt(abs(nll-nll_1_5_exp),TOLERANCE_STRICT)
    # General shape
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 1.5 + 1E-5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_1_5_exp),TOLERANCE_MEDIUM)
    # Fit model
    gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", 
                           cov_fct_shape = 1.5, y = y, X = X, params = params_ST_15)
    cov_pars_1_5 <- c(0.6889137858, 0.1920021471, 0.3249804446, 0.2068533561, 5.0964362212, 4.0329915408, 0.2066662908, 0.1297232407)
    coef_1_5 <- c( 1.9627841913, 0.1881284120, 2.2133311549, 0.1411491729)
    nrounds_1_5 <- 21
    nll_opt_1_5 <- 138.6349682
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_1_5)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_1_5)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_1_5)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_1_5), TOLERANCE_STRICT)
    # General shape
    gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time",
                           cov_fct_shape = 1.5 + 1E-4, y = y, X = X, params = params_ST_15)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_1_5)),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_1_5)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_1_5)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_1_5), TOLERANCE_MEDIUM)
    # Shape = 2.5: evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 2.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_2_5_exp <- 296.7149408
    expect_lt(abs(nll-nll_2_5_exp),TOLERANCE_STRICT)
    # Shape = 3.5 (closed form)
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 3.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    dist_scaled_nll <- as.matrix(dist(cbind(time / cov_pars_nll[3], coords / cov_pars_nll[4])))
    expect_lt(abs(nll - nll_matern_R(dist_scaled_nll, cov_pars_nll[1], cov_pars_nll[2], 3.5, y)), TOLERANCE_STRICT)

    ## Smoothness parameter estimated
    gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time_estimate_shape")
    nll <- gp_model$neg_log_likelihood(cov_pars = c(cov_pars_nll, 1.5), y = y)
    expect_lt(abs(nll - nll_1_5_exp), TOLERANCE_STRICT)
    nll <- gp_model$neg_log_likelihood(cov_pars = c(cov_pars_nll, 1.2), y = y)
    nll_1_2_exp <- nll_matern_R(dist_scaled_nll, cov_pars_nll[1], cov_pars_nll[2], 1.2, y)
    expect_lt(abs(nll - nll_1_2_exp), TOLERANCE_STRICT)
    # Same predictions as 'matern_space_time' with the same smoothness
    gp_model_1_5 <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 1.5)
    pred <- predict(gp_model, y = y, gp_coords_pred = coord_test, cov_pars = c(cov_pars_pred, 1.5), predict_var = TRUE)
    pred_1_5 <- predict(gp_model_1_5, y = y, gp_coords_pred = coord_test, cov_pars = cov_pars_pred, predict_var = TRUE)
    expect_lt(sum(abs(pred$mu - pred_1_5$mu)), TOLERANCE_STRICT)
    expect_lt(sum(abs(pred$var - pred_1_5$var)), TOLERANCE_STRICT)
    # Fit model
    params_ST_est_shape <- OPTIM_PARAMS_BFGS
    params_ST_est_shape$init_cov_pars <- c(init_cov_pars_ST_15, 1.5)
    gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time_estimate_shape",
                           y = y, X = X, params = params_ST_est_shape)
    expect_equal(names(gp_model$get_cov_pars()), c("Error_var", "GP_var", "GP_range_time", "GP_range_space", "GP_smoothness"))
    cov_pars_est_shape <- c(0.0001198255, 0.0891093522, 1.0189706616, 0.1751547867, 1.0075991790, 0.4418143505,
                            0.0933881731, 0.0312661446, 2.1493071902, 5.2051767513)
    coef_est_shape <- c(1.9647260018, 0.1231176691, 2.1606753781, 0.1331171710)
    nll_opt_est_shape <- 137.9121676
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE)) - cov_pars_est_shape)),
              relax_tolerance(TOLERANCE_MEDIUM, cov_pars_est_shape))
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE)) - coef_est_shape)),
              relax_tolerance(TOLERANCE_MEDIUM, coef_est_shape))
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - nll_opt_est_shape), relax_tolerance_nll(TOLERANCE_MEDIUM))
    # With one space coordinate, the same model as 'matern_ard_estimate_shape'
    gp_model <- GPModel(gp_coords = cbind(time, coords[, 1]), cov_function = "matern_space_time_estimate_shape")
    gp_model_ard <- GPModel(gp_coords = cbind(time, coords[, 1]), cov_function = "matern_ard_estimate_shape")
    expect_equal(gp_model$neg_log_likelihood(cov_pars = c(cov_pars_nll, 1.2), y = y),
                 gp_model_ard$neg_log_likelihood(cov_pars = c(cov_pars_nll, 1.2), y = y))
    # Vecchia approximation with all neighbors, also with the time ordering of space-time models
    for (vecchia_ordering in c("none", "time")) {
      capture.output( gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time_estimate_shape",
                                          gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = vecchia_ordering),
                      file='NUL')
      nll <- gp_model$neg_log_likelihood(cov_pars = c(cov_pars_nll, 1.2), y = y)
      expect_lt(abs(nll - nll_1_2_exp), TOLERANCE_STRICT)
    }

    ##############
    ## With Vecchia approximation
    ##############
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none",
                                           y = y, X = X, params = params_ST), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)]-cov_pars[c(1,3,5,7)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)+1]-cov_pars[c(1,3,5,7)+1])),0.1)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "latent_order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "order_pred_first", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    
    ## Less neighbors 
    # Evaluate negative log-likelihood
    num_neighbors <- 50
    capture.output( gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-272.1376522),TOLERANCE_STRICT)
    # Different orderings
    capture.output( gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "time"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-272.1498125),TOLERANCE_LOOSE)
    capture.output( gp_model <- GPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "time_random_space"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-272.1498202),TOLERANCE_LOOSE)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y, X = X, params = params_ST), 
                    file='NUL')
    cov_pars_nn <- c(6.369928869e-05, 2.730398462e-01, 1.018337938e+00, 3.223076467e-01, 1.359779342e+00, 7.327419245e-01, 1.155289567e-01, 5.155877935e-02)
    coef_nn <- c(1.9580931653, 0.1481539264, 2.1696897178, 0.1392611361)
    nrounds_nn <- 33
    nll_opt_nn <- 138.1864467
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)]-cov_pars_nn[c(1,3,5,7)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)+1]-cov_pars_nn[c(1,3,5,7)+1])),0.1)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_nn)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_STRICT)
    # Different ordering
    capture.output( gp_model <- fitGPModel(gp_coords = cbind(time, coords), cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "time",
                                           y = y, X = X, params = params_ST), 
                    file='NUL')
    cov_pars_nn <- c(9.152856134e-05, 2.631819547e-01, 1.017750095e+00, 3.144000322e-01, 1.333863387e+00, 7.214933499e-01, 1.161419522e-01, 5.173674604e-02)
    coef_nn <- c(1.9593629633, 0.1477649750, 2.1698058447, 0.1392772621)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)]-cov_pars_nn[c(1,3,5,7)])), 0.03)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_LOOSE)
    # Prediction
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=num_neighbors)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu_nn <- c(1.958346, 1.939918, 2.566458)
    expected_cov_nn <- c(2.000000000000, 0.000000000000, 0.000000000000, 0.000000000000, 1.591947245758, 0.000120255663, 0.000000000000, 0.000120255663, 1.565014424976)
    expect_lt(sum(abs(pred$mu-expected_mu_nn)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov_nn)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov_nn[c(1,5,9)])),TOLERANCE_STRICT)
    
    ##############
    ## Multiple observations at the same location
    ##############
    coords_ST = cbind(time, coords)
    coords_ST[1:5,] <- coords_ST[(n-4):n,]
    init_cov_pars_mult_ST <- c(var(y)/2,var(y)/2,mean(dist(unique(coords_ST)[,1]))/3,mean(dist(unique(coords_ST)[,-1]))/3)
    params_mult_ST <- OPTIM_PARAMS_BFGS
    params_mult_ST$init_cov_pars <- init_cov_pars_mult_ST
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_ST, cov_function = "matern_space_time", cov_fct_shape = 0.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_exp <- 276.47191976324
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    gp_model <- fitGPModel(gp_coords = coords_ST, cov_function = "matern_space_time", cov_fct_shape = 0.5,
                           y = y, X = X, params = params_mult_ST)
    cov_pars <- c(0.4930726098, 0.2020862417, 0.5269095541, 0.2463829260, 4.0915948605, 3.0601130769, 0.2163649721, 0.1361137661)
    coef <- c(1.9537559557, 0.2156366688, 2.2009251106, 0.1379433393)
    nrounds <- 23
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)]-cov_pars[c(1,3,5,7)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)+1]-cov_pars[c(1,3,5,7)+1])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    ## With Vecchia approximation
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ST, cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ST, cov_function = "matern_space_time", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none",
                                           y = y, X = X, params = params_mult_ST), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)]-cov_pars[c(1,3,5,7)])),TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7)+1]-cov_pars[c(1,3,5,7)+1])),0.3)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    
    #####################
    ## Gneiting space-time covariance
    #####################
    # Data: a GP with a 'space_time_gneiting' covariance (marginal variance 1, a = 0.5, c = 3, alpha = 0.5, nu = 1.5, beta = 0.5,
    #   delta = 0.5) and an error term with standard deviation 0.4. The error term has its own seed (the error term xi above has
    #   the seed of the coordinates)
    psi_gneiting <- 0.5 * as.matrix(dist(time))^(2 * 0.5) + 1
    r_gneiting <- 3 * as.matrix(dist(coords)) / psi_gneiting^(0.5 / 2)
    Sigma_gneiting <- 1 / psi_gneiting^(0.5 + 0.5 * d / 2) * (1 + r_gneiting) * exp(-r_gneiting)
    eps_gneiting <- as.vector(t(chol(Sigma_gneiting + diag(1E-10, n))) %*% qnorm(sim_rand_unif(n=n, init_c=0.688)))
    xi_gneiting <- 0.4 * qnorm(sim_rand_unif(n=n, init_c=0.37))
    y_gneiting <- eps_gneiting + as.vector(X %*% beta) + xi_gneiting
    coords_gneiting <- cbind(time, coords)
    cov_pars_nll_gneiting <- c(0.1,1,0.2,2,0.5,1.5,0.5,2)
    # Expected values: Windows (MinGW, R 4.4.2), default number of threads. The tolerances of the fits are based on the largest
    #   differences to these values measured with MinGW and with gcc on Linux (with OpenBLAS and with GPBOOST_BLAS = "builtin"),
    #   each with 1, 2, 3, 4 and 8 threads, given in the comments as 'measured'. They hold with and without
    #   GPBOOST_STRICT_TOLERANCES
    # Fit with beta and delta fixed, measured sums of absolute differences: 2.6e-4 for the covariance parameters, 4.6e-4 for their
    #   standard errors, 3.4e-5 for the coefficients and their standard errors, 5.2e-9 for the negative log-likelihood, and 3.1e-5
    #   for the predictive means and variances. The number of iterations varies (43 to 52) and is not checked
    tol_gneiting_fixed_beta_delta <- list(cov_pars = 0.005, cov_pars_se = 0.005, coef = 0.0005, nll = 1e-5, pred = 0.0005)
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting")
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    expect_lt(abs(nll-580.294199041),TOLERANCE_STRICT)
    # Fit with beta and delta fixed at their default initial values 0.5 and a tight convergence criterion. The maximum lies in
    #   the interior of the parameter space (error variance 0.22 with standard error 0.10, alpha 0.48, nu 1.49) and is
    #   the global one: fits that start elsewhere end there, and fits with alpha = 1, nu = 100, or both fixed end at a negative
    #   log-likelihood that is at least 0.4 higher
    params_gneiting_fixed_beta_delta <- OPTIM_PARAMS_BFGS
    params_gneiting_fixed_beta_delta$estimate_cov_par_index <- c(1,1,1,1,1,1,0,0)
    params_gneiting_fixed_beta_delta$delta_rel_conv <- 1e-12
    expect_gneiting_fit_fixed_beta_delta <- function(gp_model, cov_pars, cov_pars_se, coef, nll_opt, nrounds, pred_mu, pred_var,
                                                     tol) {
      cov_pars_est <- gp_model$get_cov_pars(std_err = TRUE)
      expect_equal(as.vector(cov_pars_est[1,7:8]), c(0.5, 0.5))
      expect_lt(sum(abs(as.vector(cov_pars_est[1,1:6])-cov_pars)),tol$cov_pars)
      expect_lt(sum(abs(as.vector(cov_pars_est[2,1:6])-cov_pars_se)),tol$cov_pars_se)
      expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),tol$coef)
      expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt),tol$nll)
      if (!is.null(nrounds)) expect_equal(gp_model$get_num_optim_iter(), nrounds)
      pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_var = TRUE)
      expect_lt(sum(abs(pred$mu-pred_mu)),tol$pred)
      expect_lt(sum(abs(pred$var-pred_var)),tol$pred)
    }
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           y = y_gneiting, X = X, params = params_gneiting_fixed_beta_delta), file='NUL')
    expect_gneiting_fit_fixed_beta_delta(gp_model,
                                         cov_pars = c(0.223217435789, 0.897248213851, 0.41756360512,
                                                      2.8080486406, 0.48133024073, 1.49498409429),
                                         cov_pars_se = c(0.0962437016979, 0.317053425298, 0.299629064027,
                                                         3.12593898083, 0.258533338943, 2.25299528273),
                                         coef = c(2.17604249004, 0.43659070705, 2.24305888397, 0.104740967261),
                                         nll_opt = 116.276912935, nrounds = NULL,
                                         pred_mu = c(2.17607867195, 2.17088451773, 2.43695863988),
                                         pred_var = c(1.12046519909, 0.337175036951, 0.317262326705),
                                         tol = tol_gneiting_fixed_beta_delta)
    # Gradient with respect to the logarithms of the parameters a, c, alpha / (1 - alpha), nu / (1 - nu / 100), beta / (1 - beta)
    #   and delta, in which the covariance parameters are optimized: one gradient descent step with a small learning rate
    #   compared with a central finite difference of the negative log-likelihood. In the interior and close to the bounds of
    #   alpha, nu and beta. Measured: 4.0e-8 (relative to max(|finite difference|, 1))
    to_optim_par_gneiting <- function(i, x) {
      if (i %in% c(5,7)) {# alpha, beta
        x / (1 - x)
      } else if (i == 6) {# nu
        x / (1 - x / 100)
      } else {
        x
      }
    }
    from_optim_par_gneiting <- function(i, p) {
      if (i %in% c(5,7)) {
        p / (1 + p)
      } else if (i == 6) {
        p / (1 + p / 100)
      } else {
        p
      }
    }
    lr <- 1e-6
    h <- 1e-5
    for (gp_approx in c("none", "vecchia_euclidean_based")) {
      for (cov_pars_grad in list(c(0.1,1,0.5,3,0.6,1.3,0.4,0.7), c(0.1,1,0.5,3,0.97,80,0.03,0.7))) {
        capture.output( gp_model_nll <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                                gp_approx = gp_approx, num_neighbors = 30, vecchia_ordering = "none"), file='NUL')
        for (i in 3:8) {
          capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                                 gp_approx = gp_approx, num_neighbors = 30, vecchia_ordering = "none",
                                                 y = eps_gneiting + xi_gneiting,
                                                 params = list(optimizer_cov = "gradient_descent", lr_cov = lr,
                                                               use_nesterov_acc = FALSE, maxit = 1, init_cov_pars = cov_pars_grad,
                                                               estimate_cov_par_index = as.numeric(1:8 == i))), file='NUL')
          grad_step <- (log(to_optim_par_gneiting(i, cov_pars_grad[i])) -
                          log(to_optim_par_gneiting(i, as.vector(gp_model$get_cov_pars())[i]))) / lr
          nll <- sapply(c(1, -1), function(sgn) {
            cov_pars_h <- cov_pars_grad
            cov_pars_h[i] <- from_optim_par_gneiting(i, to_optim_par_gneiting(i, cov_pars_grad[i]) * exp(sgn * h))
            gp_model_nll$neg_log_likelihood(cov_pars=cov_pars_h,y=eps_gneiting + xi_gneiting)
          })
          expect_lt(abs(grad_step-(nll[1]-nll[2])/(2*h)), 1e-6 * max(abs((nll[1]-nll[2])/(2*h)), 1))
        }
      }
    }
    # Fit with the smoothness nu fixed
    params_gneiting_fixed_nu <- OPTIM_PARAMS_BFGS
    params_gneiting_fixed_nu$init_cov_pars <- replace(cov_pars_nll_gneiting, 6, 0.5)
    params_gneiting_fixed_nu$estimate_cov_par_index <- c(1,1,1,1,1,0,1,1)
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           y = y_gneiting, X = X, params = params_gneiting_fixed_nu), file='NUL')
    cov_pars_est <- as.vector(gp_model$get_cov_pars())
    expect_equal(cov_pars_est[6], 0.5)
    expect_true(all(cov_pars_est[c(5,7)] <= 1))# alpha and beta
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-116.158596414), 0.05)# measured: 4.4e-3
    # Vecchia approximation with multiple clusters, for which the neighbors are selected based on correlations by
    # default. With all previous points of a cluster as neighbors, the approximation is exact
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting", cluster_ids = cluster_ids)
    nll_exact <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                        cluster_ids = cluster_ids, gp_approx = "vecchia", num_neighbors = 0.6*n-1,
                                        vecchia_ordering = "none"), file='NUL')
    capture.output( nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting), file='NUL')
    expect_lt(abs(nll-nll_exact),TOLERANCE_STRICT)
    # Default initial values: alpha = beta = delta = 0.5, with alpha in the interior of (0,1], since the temporal
    # covariance is analytic for alpha = 1 (an almost singular covariance matrix and a huge gradient for time series
    # that are long compared to their time step), and a such that the correlation at the time step u = 1 is 0.5, but
    # at least 0.05 at half the median temporal distance u. With d = 2, delta + beta * d / 2 = 1, i.e.,
    # 1 + a * |u|^(2 * alpha) = 2 and 20, respectively
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           y = y_gneiting, X = X, params = list(maxit = 0)), file='NUL')
    init_cov_pars <- as.vector(gp_model$get_optim_params()$init_cov_pars)
    expect_equal(init_cov_pars[c(5,7,8)], c(0.5, 0.5, 0.5))
    expect_lt(abs(init_cov_pars[3] - min((2 - 1) / 1, (20 - 1) / (median(dist(time)) / 2))), TOLERANCE_STRICT)
    # Fit with all parameters estimated. The maximum lies on the bounds alpha = 1 and beta = 0 of the parameter space, which the
    #   estimates approach only slowly: with the default convergence criterion, the fits stop before the maximum, at points that
    #   depend on the number of threads (negative log-likelihood 115.34 to 115.87). With delta_rel_conv = 1e-12, they reach it.
    #   Expected values from MSVC with the default number of threads. Measured differences to them with MSVC and with gcc on Linux
    #   (OpenBLAS and GPBOOST_BLAS = "builtin"), each with 1 to 8 threads, also with alpha = 1 and beta = 0 fixed: 7.1e-8
    #   for the negative log-likelihood, 1.6e-5 for the coefficients, and 1.5e-5 for the predictive means
    params_gneiting <- OPTIM_PARAMS_BFGS
    params_gneiting$init_cov_pars <- cov_pars_nll_gneiting
    params_gneiting_tight <- params_gneiting
    params_gneiting_tight$delta_rel_conv <- 1e-12
    expect_gneiting_fit_all <- function(gp_model, nll_bound, nll_opt, tol_nll, coef, tol_coef, pred_mu, tol_pred_mu, pred_var) {
      nll_fit <- gp_model$get_current_neg_log_likelihood()
      cov_pars_est <- as.vector(gp_model$get_cov_pars())
      if (!is.null(nll_bound)) expect_lt(nll_fit, nll_bound)
      if (!is.null(nll_opt)) expect_lt(abs(nll_fit-nll_opt), tol_nll)
      expect_true(all(cov_pars_est[c(5,7)] >= 0 & cov_pars_est[c(5,7)] <= 1))# alpha and beta
      expect_lt(sum(abs(as.vector(gp_model$get_coef())-coef)), tol_coef)
      # Prediction with given covariance parameters: the predictive variances do not depend on the estimates
      pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_nll_gneiting)
      expect_lt(sum(abs(pred$mu-pred_mu)), tol_pred_mu)
      expect_lt(sum(abs(pred$var-pred_var)), TOLERANCE_STRICT)
    }
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           y = y_gneiting, X = X, params = params_gneiting_tight), file='NUL')
    expect_gneiting_fit_all(gp_model, nll_bound = NULL, nll_opt = 115.315252769, tol_nll = 1e-5,
                            coef = c(2.14966789213, 2.23806402081), tol_coef = 2e-4,
                            pred_mu = c(2.14966789171, 2.20452442503, 2.4119718121), tol_pred_mu = 2e-4,
                            pred_var = c(1.1, 0.161092397441, 0.146007024533))
    cov_pars_est <- as.vector(gp_model$get_cov_pars())
    expect_gt(cov_pars_est[5], 0.999)# alpha
    expect_lt(cov_pars_est[7], 0.001)# beta
    # The same maximum with alpha = 1 and beta = 0 fixed on their bounds
    params_gneiting_bounds <- params_gneiting_tight
    params_gneiting_bounds$init_cov_pars <- replace(cov_pars_nll_gneiting, c(5,7), c(1, 0))
    params_gneiting_bounds$estimate_cov_par_index <- c(1,1,1,1,0,1,0,1)
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           y = y_gneiting, X = X, params = params_gneiting_bounds), file='NUL')
    expect_equal(as.vector(gp_model$get_cov_pars())[c(5,7)], c(1, 0))
    expect_gneiting_fit_all(gp_model, nll_bound = NULL, nll_opt = 115.315252769, tol_nll = 1e-5,
                            coef = c(2.14966789213, 2.23806402081), tol_coef = 2e-4,
                            pred_mu = c(2.14966789171, 2.20452442503, 2.4119718121), tol_pred_mu = 2e-4,
                            pred_var = c(1.1, 0.161092397441, 0.146007024533))
    pred <- predict(gp_model, gp_coords_pred = coord_test, X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_nll_gneiting)
    expected_cov <- c(1.100000e+00, -5.406416e-11, -2.934254e-11,
                      -5.406416e-11,  1.610924e-01,  5.727994e-05,
                      -2.934254e-11,  5.727994e-05, 1.460070e-01)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    # The GPBoost algorithm estimates the covariance parameters in every boosting iteration, starting from the previous estimates.
    #   These are close to the bounds alpha = 1 and beta = 0 and must not be moved like initial values on a bound
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting")
    dtrain <- gpb.Dataset(X[, 2, drop = FALSE], label = y_gneiting)
    out <- capture.output( bst <- gpb.train(data = dtrain, gp_model = gp_model, nrounds = 5, learning_rate = 0.1, max_depth = 2,
                                            min_data_in_leaf = 5, objective = "regression_l2", verbose = 0) )
    expect_false(any(grepl("initial value", out)))

    ##############
    ## With Vecchia approximation
    ##############
    num_neighbors <- 20
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                        gp_approx = "vecchia_euclidean_based", num_neighbors = num_neighbors, vecchia_ordering = "none"),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    expect_lt(abs(nll-592.889994671),TOLERANCE_STRICT)
    # Fit with all parameters estimated
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           gp_approx = "vecchia_euclidean_based", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y_gneiting, X = X, params = params_gneiting), file='NUL')
    # A fit that stops at alpha = beta = 1 ends at 117.01. Measured: 2.6e-5 for the negative log-likelihood, 2.3e-4 for the
    #   coefficients, 1.3e-4 for the predictive means, and 43 iterations
    expect_gneiting_fit_all(gp_model, nll_bound = 116.9, nll_opt = 116.845812446, tol_nll = 0.001,
                            coef = c(2.1227369655, 2.24635000682), tol_coef = 0.005,
                            pred_mu = c(2.1227369612, 2.21223828958, 2.40084512594), tol_pred_mu = 0.002,
                            pred_var = c(1.1, 0.161121639046, 0.146033134061))
    # Fit with beta and delta fixed (see above), default convergence criterion: the maximum of the Vecchia likelihood is at
    #   alpha = 1. The exact negative log-likelihood at this estimate (with its coefficients) is clearly above the exact maximum:
    #   the approximation moves the maximum, and the exact likelihood is not flat between the two. Measured: alpha 0.9990, exact
    #   negative log-likelihood 0.468 above the exact maximum
    params_gneiting_fixed_beta_delta_default <- params_gneiting_fixed_beta_delta
    params_gneiting_fixed_beta_delta_default$delta_rel_conv <- NULL
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           gp_approx = "vecchia_euclidean_based", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y_gneiting, X = X, params = params_gneiting_fixed_beta_delta_default), file='NUL')
    cov_pars_vecchia <- as.vector(gp_model$get_cov_pars())
    expect_gt(cov_pars_vecchia[5], 0.99)
    gp_model_exact <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting")
    nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars=cov_pars_vecchia,y=y_gneiting-as.vector(X%*%gp_model$get_coef()))
    expect_gt(nll_exact - 116.276912935, 0.2)
    ## Correlation-based neighbor search
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                        gp_approx = "vecchia_correlation_based", num_neighbors = num_neighbors, vecchia_ordering = "none"),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    nll_exp <- 590.046569949
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Default should be correlation-based
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                        gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none"),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit with all parameters estimated
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           gp_approx = "vecchia_correlation_based", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y_gneiting, X = X, params = params_gneiting), file='NUL')
    # A fit that stops at alpha = beta = 1 ends at 117.03. Measured: 4.6e-9 for the negative log-likelihood, 7.8e-8 for the
    #   coefficients, 6.9e-8 for the predictive means, and 19 iterations
    expect_gneiting_fit_all(gp_model, nll_bound = 116.9, nll_opt = 116.796079987, tol_nll = 0.001,
                            coef = c(2.10736362379, 2.25029699101), tol_coef = 1e-5,
                            pred_mu = c(2.10736363207, 2.21179577971, 2.39973977161), tol_pred_mu = 1e-5,
                            pred_var = c(1.1, 0.161121643979, 0.146033134061))

    ##############
    ## With FITC approximation (space-time separated kMeans++)
    ##############
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                        gp_approx = "fitc", ind_points_selection = "space_time_kmeans++", num_ind_points = 30),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_gneiting,y=y_gneiting)
    expect_lt(abs(nll-358.761152093),TOLERANCE_STRICT)
    # Fit with all parameters estimated
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting",
                                           gp_approx = "fitc", ind_points_selection = "space_time_kmeans++", num_ind_points = 30,
                                           y = y_gneiting, X = X, params = params_gneiting), file='NUL')
    # The estimates of alpha and beta are close to 1 and 0, respectively, and a fit that stops at alpha = beta = 1 ends
    #   at 124.73, close to the negative log-likelihood of this fit, so there is no bound for it. Measured: 1.8e-3 for the
    #   negative log-likelihood, 5.6e-3 for the coefficients, 4.1e-3 for the predictive means, and 51 to 60 iterations
    expect_gneiting_fit_all(gp_model, nll_bound = NULL, nll_opt = 124.727031895, tol_nll = 0.02,
                            coef = c(1.95166271911, 2.35577312123), tol_coef = 0.1,
                            pred_mu = c(1.95166272622, 1.96594111992, 2.23268392728), tol_pred_mu = 0.05,
                            pred_var = c(1.1, 0.653310527821, 0.442654287848))

    ##############
    ## Gneiting space-time covariance with a powered exponential spatial correlation
    ##############
    # 'space_time_gneiting_powered_exponential': exp(-x^(2 * gamma)), 0 < gamma <= 1, in place of the Matern correlation.
    #   Parameters: error variance, sigma2, a, c, alpha, gamma, beta, delta. Same data as above
    cov_pars_nll_powered_exponential <- replace(cov_pars_nll_gneiting, 6, 0.7)
    gneiting_powered_exponential_nll <- function(cov_pars, y) {
      psi <- cov_pars[3] * as.matrix(dist(time))^(2 * cov_pars[5]) + 1
      x <- cov_pars[4] * as.matrix(dist(coords)) / psi^(cov_pars[7] / 2)
      Sigma <- cov_pars[2] / psi^(cov_pars[8] + cov_pars[7] * d / 2) * exp(-x^(2 * cov_pars[6])) + diag(cov_pars[1], n)
      L <- chol(Sigma)
      sum(log(diag(L))) + sum(backsolve(L, y, transpose = TRUE)^2) / 2 + n / 2 * log(2 * pi)
    }
    # Evaluate negative log-likelihood. gamma = 1/2 gives 'space_time_gneiting' with nu = 1/2
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential")
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting)
    expect_lt(abs(nll-380.668743379),TOLERANCE_STRICT)
    expect_lt(abs(nll-gneiting_powered_exponential_nll(cov_pars_nll_powered_exponential, y_gneiting)),TOLERANCE_STRICT)
    gp_model_matern <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting")
    cov_pars_half <- replace(cov_pars_nll_powered_exponential, 6, 0.5)
    expect_lt(abs(gp_model$neg_log_likelihood(cov_pars=cov_pars_half,y=y_gneiting) -
                    gp_model_matern$neg_log_likelihood(cov_pars=cov_pars_half,y=y_gneiting)),TOLERANCE_STRICT)
    # Fit with beta and delta fixed at their default initial values 0.5 and a tight convergence criterion. The maximum lies in
    #   the interior of the parameter space (alpha 0.51, gamma 0.72) and is the global one: fits that start elsewhere end there,
    #   and fits with alpha = 1, gamma = 1, or gamma = 1/2 fixed end at a negative log-likelihood that is at least 0.2 higher.
    #   Measured with MinGW on Windows and with gcc on Linux (OpenBLAS and GPBOOST_BLAS = "builtin"), each with the default number
    #   of threads and with 1, 2, 3, 4 and 8 threads: 1.5e-9 for the covariance parameters, 4.2e-10 for their standard errors,
    #   6.7e-10 for the coefficients and their standard errors, 2.8e-14 for the negative log-likelihood, and 4.6e-10 for the
    #   predictive means and variances
    tol_powered_exponential_fixed_beta_delta <- list(cov_pars = TOLERANCE_STRICT, cov_pars_se = TOLERANCE_STRICT, coef = TOLERANCE_STRICT,
                                        nll = TOLERANCE_STRICT, pred = TOLERANCE_STRICT)
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                           y = y_gneiting, X = X, params = params_gneiting_fixed_beta_delta), file='NUL')
    expect_equal(names(gp_model$get_cov_pars()), c("Error_var", "sigma2", "a", "c", "alpha", "gamma", "beta", "delta"))
    expect_gneiting_fit_fixed_beta_delta(gp_model,
                                         cov_pars = c(0.205623235744, 0.893359654321, 0.429251171323,
                                                      1.31159032469, 0.508674928918, 0.715696987457),
                                         cov_pars_se = c(0.111705095725, 0.308158258653, 0.308602764627,
                                                         0.490597776524, 0.273055607398, 0.324138125654),
                                         coef = c(2.17412848406, 0.423181624411, 2.24480887949, 0.105003415949),
                                         nll_opt = 116.397134329, nrounds = NULL,
                                         pred_mu = c(2.17415919883, 2.18312072376, 2.45211214536),
                                         pred_var = c(1.09898272846, 0.322147866687, 0.306032648284),
                                         tol = tol_powered_exponential_fixed_beta_delta)
    # Gradient with respect to the logarithms of the parameters a, c, alpha / (1 - alpha), gamma / (1 - gamma), beta / (1 - beta)
    #   and delta (see above). In the interior, close to the bounds of alpha, gamma and beta, and for a small gamma.
    #   Measured: 5.6e-9 (relative to max(|finite difference|, 1))
    to_optim_par_powered_exponential <- function(i, x) {
      if (i %in% c(5,6,7)) x / (1 - x) else x# alpha, gamma, beta
    }
    from_optim_par_powered_exponential <- function(i, p) {
      if (i %in% c(5,6,7)) p / (1 + p) else p
    }
    for (gp_approx in c("none", "vecchia_euclidean_based")) {
      for (cov_pars_grad in list(c(0.1,1,0.5,3,0.6,0.7,0.4,0.7), c(0.1,1,0.5,3,0.97,0.97,0.03,0.7), c(0.1,1,0.5,3,0.6,0.05,0.4,0.7))) {
        capture.output( gp_model_nll <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                                gp_approx = gp_approx, num_neighbors = 30, vecchia_ordering = "none"), file='NUL')
        for (i in 3:8) {
          capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                                 gp_approx = gp_approx, num_neighbors = 30, vecchia_ordering = "none",
                                                 y = eps_gneiting + xi_gneiting,
                                                 params = list(optimizer_cov = "gradient_descent", lr_cov = lr,
                                                               use_nesterov_acc = FALSE, maxit = 1, init_cov_pars = cov_pars_grad,
                                                               estimate_cov_par_index = as.numeric(1:8 == i))), file='NUL')
          grad_step <- (log(to_optim_par_powered_exponential(i, cov_pars_grad[i])) -
                          log(to_optim_par_powered_exponential(i, as.vector(gp_model$get_cov_pars())[i]))) / lr
          nll <- sapply(c(1, -1), function(sgn) {
            cov_pars_h <- cov_pars_grad
            cov_pars_h[i] <- from_optim_par_powered_exponential(i, to_optim_par_powered_exponential(i, cov_pars_grad[i]) * exp(sgn * h))
            gp_model_nll$neg_log_likelihood(cov_pars=cov_pars_h,y=eps_gneiting + xi_gneiting)
          })
          expect_lt(abs(grad_step-(nll[1]-nll[2])/(2*h)), 1e-6 * max(abs((nll[1]-nll[2])/(2*h)), 1))
        }
      }
    }
    # Default initial values: the ones of 'space_time_gneiting', with gamma = 1/2 and c such that the correlation exp(-c h) is 0.05
    #   at half the median spatial distance h, i.e., the initial c of 'space_time_gneiting' (2 * 4.7 / median distance) times
    #   log(20) / 4.7
    capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                           y = y_gneiting, X = X, params = list(maxit = 0)), file='NUL')
    init_cov_pars_powered_exponential <- as.vector(gp_model$get_optim_params()$init_cov_pars)
    expect_equal(init_cov_pars_powered_exponential[-c(4,6)], init_cov_pars[-c(4,6)])
    expect_equal(init_cov_pars_powered_exponential[6], 0.5)
    expect_lt(abs(init_cov_pars_powered_exponential[4] - init_cov_pars[4] * log(20) / 4.7), TOLERANCE_STRICT)
    # Fit with alpha = 1, gamma = 1 (a Gaussian spatial correlation), and beta = 0 fixed on their bounds, which are kept. Measured: 4.3e-14
    #   for the negative log-likelihood and 1.1e-12 for the coefficients
    params_powered_exponential_bounds <- params_gneiting_tight
    params_powered_exponential_bounds$init_cov_pars <- replace(cov_pars_nll_powered_exponential, c(5,6,7), c(1,1,0))
    params_powered_exponential_bounds$estimate_cov_par_index <- c(1,1,1,1,0,0,0,1)
    out <- capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                                  y = y_gneiting, X = X, params = params_powered_exponential_bounds) )
    expect_false(any(grepl("initial value", out)))
    expect_equal(as.vector(gp_model$get_cov_pars())[c(5,6,7)], c(1, 1, 0))
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-115.444787839), TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef())-c(2.14320127082, 2.24304924238))), TOLERANCE_STRICT)
    # Estimated initial values on these bounds are moved into the interior with a warning: alpha = 1 and gamma = 1 to 0.9 and
    #   beta = 0 to 0.1. One gradient descent step with a tiny learning rate shows the initial values that are used
    params <- list(optimizer_cov = "gradient_descent", lr_cov = 1e-12, use_nesterov_acc = FALSE, maxit = 1,
                   init_cov_pars = replace(cov_pars_nll_powered_exponential, c(5,6,7), c(1,1,0)))
    out <- capture.output( gp_model <- fitGPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                                  y = y_gneiting, X = X, params = params) )
    expect_true(any(grepl("initial value 1 of the estimated parameter gamma of the 'space_time_gneiting_powered_exponential'", out)))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())[c(5,6,7)] - c(0.9, 0.9, 0.1))), 1e-6)
    # The GPBoost algorithm: estimates close to alpha = 1 and gamma = 1 are not moved like initial values on a bound
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential")
    out <- capture.output( bst <- gpb.train(data = dtrain, gp_model = gp_model, nrounds = 5, learning_rate = 0.1, max_depth = 2,
                                            min_data_in_leaf = 5, objective = "regression_l2", verbose = 0) )
    expect_false(any(grepl("initial value", out)))
    expect_gt(as.vector(gp_model$get_cov_pars())[6], 0.99)# gamma
    # Vecchia approximation: Euclidean neighbors, and neighbors based on correlations, which are the default. With all previous
    #   points of a cluster as neighbors, the approximation is exact
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                        gp_approx = "vecchia_euclidean_based", num_neighbors = num_neighbors, vecchia_ordering = "none"),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting)
    expect_lt(abs(nll-392.296843878),TOLERANCE_STRICT)
    for (gp_approx in c("vecchia_correlation_based", "vecchia")) {
      capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                          gp_approx = gp_approx, num_neighbors = num_neighbors, vecchia_ordering = "none"), file='NUL')
      nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting)
      expect_lt(abs(nll-382.894566291),TOLERANCE_STRICT)
    }
    gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                        cluster_ids = cluster_ids)
    nll_exact <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting)
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                        cluster_ids = cluster_ids, gp_approx = "vecchia", num_neighbors = 0.6*n-1,
                                        vecchia_ordering = "none"), file='NUL')
    capture.output( nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting), file='NUL')
    expect_lt(abs(nll-nll_exact),TOLERANCE_STRICT)
    # FITC approximation
    capture.output( gp_model <- GPModel(gp_coords = coords_gneiting, cov_function = "space_time_gneiting_powered_exponential",
                                        gp_approx = "fitc", ind_points_selection = "space_time_kmeans++", num_ind_points = 30),
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll_powered_exponential,y=y_gneiting)
    expect_lt(abs(nll-330.876598210),TOLERANCE_STRICT)
  })
  
  test_that("Gneiting space-time covariance with a large or small smoothness and small spatial distances ", {
    # Covariance of two points at the same time and the spatial distance 'dist_space': the predictive covariance of a new
    #   cluster, which is the covariance of the prior. Parameters: error variance, marginal variance, a, c, alpha, nu, beta, delta
    gneiting_cov <- function(cov_pars, dist_space) {
      coords_j <- rbind(c(0, 0), c(0, dist_space))
      gp_model <- GPModel(gp_coords = coords_j, cov_function = "space_time_gneiting")
      pred <- predict(gp_model, y = c(0, 0), gp_coords_pred = coords_j, cluster_ids_pred = c(1, 1), cov_pars = cov_pars,
                      predict_cov_mat = TRUE, predict_response = FALSE)
      pred$cov[1, 2]
    }
    # A given smoothness above the upper bound of an estimated one was set to the bound 100. 0.51189876373614323 is the
    #   Matern correlation with smoothness 150 at the scaled distance c * 20 = 20 (mpmath)
    expect_lt(abs(gneiting_cov(c(0.1, 1, 1, 1, 0.5, 150, 0.5, 1), 20) - 0.51189876373614323), 1e-10)
    # The correlation was 1 for c * spatial distance < 1e-10, but for the smoothness 0.01, it is 0.39883542662355728 at
    #   c * spatial distance = 1e-11 (mpmath)
    expect_lt(abs(gneiting_cov(c(0.1, 1, 1, 1e-11, 0.5, 0.01, 0.5, 1), 1) - 0.39883542662355728), 1e-10)
    # The gradient with respect to log(c) does not depend on the units of the spatial coordinates: one gradient descent step
    #   with a small learning rate. It was zero for spatial distances below 1e-10. All points have different times since
    #   points whose coordinates differ by less than 1e-10 are treated as duplicates
    n_j <- 30
    coords_j <- cbind((1:n_j) / n_j, sin(1:n_j))
    y_j <- sin(3 * (1:n_j))
    cov_pars_j <- c(0.1, 1, 1, 2, 0.5, 1.3, 0.5, 1)
    grad <- sapply(c(1, 1e-12), function(unit_space) {
      cov_pars_unit <- cov_pars_j
      cov_pars_unit[4] <- cov_pars_j[4] / unit_space
      lr <- 1e-6
      capture.output( gp_model <- fitGPModel(gp_coords = cbind(coords_j[, 1], coords_j[, 2] * unit_space),
                                             cov_function = "space_time_gneiting", y = y_j,
                                             params = list(optimizer_cov = "gradient_descent", lr_cov = lr, use_nesterov_acc = FALSE,
                                                           maxit = 1, init_cov_pars = cov_pars_unit,
                                                           estimate_cov_par_index = as.numeric(1:8 == 4))), file='NUL')
      (log(cov_pars_unit[4]) - log(as.vector(gp_model$get_cov_pars())[4])) / lr
    })
    expect_gt(abs(grad[1]), 1e-3)
    expect_lt(abs(grad[2] - grad[1]), 1e-6 * abs(grad[1]))
    # A fixed smoothness above the upper bound of an estimated one and a fixed delta = 0 are not changed in the estimation
    params <- list(optimizer_cov = "lbfgs", maxit = 5, init_cov_pars = c(0.1, 1, 1, 2, 0.5, 150, 0.5, 0),
                   estimate_cov_par_index = c(1, 1, 1, 1, 1, 0, 1, 0))
    capture.output( gp_model <- fitGPModel(gp_coords = coords_j, cov_function = "space_time_gneiting", y = y_j,
                                           params = params), file='NUL')
    expect_equal(as.vector(gp_model$get_cov_pars())[c(6,8)], c(150, 0))
    # Initial values of estimated parameters on a bound are moved into the interior with a warning, since the estimation cannot
    #   move them: alpha = 1 to 0.9, nu = 150 to 99, beta = 0 to 0.1, and delta = 0 to 0.1. From alpha = 0.999 and beta = 0.999,
    #   the estimations of the real-world temperature data of Gyger et al. (2026b) hardly moved them, since the gradient with
    #   respect to logit(x) is proportional to x (1 - x), and the one with respect to log(delta) is proportional to delta. One
    #   gradient descent step with a tiny learning rate shows the initial values that are used
    params <- list(optimizer_cov = "gradient_descent", lr_cov = 1e-12, use_nesterov_acc = FALSE, maxit = 1,
                   init_cov_pars = c(0.1, 1, 1, 2, 1, 150, 0, 0))
    out <- capture.output( gp_model <- fitGPModel(gp_coords = coords_j, cov_function = "space_time_gneiting", y = y_j,
                                                  params = params) )
    expect_true(any(grepl("initial value 1 of the estimated parameter alpha", out)))
    expect_true(any(grepl("initial value 150 of the estimated smoothness parameter nu", out)))
    expect_true(any(grepl("initial value 0 of the estimated parameter beta", out)))
    expect_true(any(grepl("initial value 0 of the estimated parameter delta", out)))
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars())[c(5,6,7,8)] - c(0.9, 99, 0.1, 0.1))), 1e-6)
  })

  test_that("ARD Gaussian process model with linear regression term ", {
    # Simulate data
    d <- 3 # dimension of GP locations
    coords_ARD <- matrix(sim_rand_unif(n=n*d, init_c=0.981), ncol=d)
    sigma2_1 <- 1^2 # marginal variance of GP
    rhos <- c(0.2,0.4,0.3)
    coords_ARD_scaled <- coords_ARD
    for (i in 1:dim(coords_ARD)[2]) coords_ARD_scaled[,i] <- coords_ARD[,i] / rhos[i]
    D_ARD <- as.matrix(dist(coords_ARD_scaled))
    Sigma_ARD <- sigma2_1 * exp(-D_ARD) + diag(1E-20,n)
    C_ARD <- t(chol(Sigma_ARD))
    b_ARD <- qnorm(sim_rand_unif(n=n, init_c=0.978688))
    eps_ARD <- as.vector(C_ARD %*% b_ARD)
    y <- eps_ARD + X%*%beta + xi
    
    init_cov_pars_ARD <- c(var(y)/2,var(y)/2)
    for (i in 1:dim(coords_ARD)[2]) init_cov_pars_ARD <- c(init_cov_pars_ARD, mean(dist(coords_ARD[,i])/3))
    params_ARD <- OPTIM_PARAMS_BFGS
    params_ARD$init_cov_pars <- init_cov_pars_ARD
    
    cov_pars_nll <- c(0.1, 1.6, 0.5 * rhos)
    coord_test <- rbind(c(10000,0.2,0.9), coords_ARD[c(1,10),])
    coord_test[-1,c(2:3)] <- coord_test[-1,c(2:3)] + 0.01
    X_test <- cbind(rep(1,3),c(0,0,0))
    cov_pars_pred <- c(1, 1, rhos)
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_exp <- 249.4821103
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                           y = y, X = X, params = params_ARD)
    cov_pars <- c(1.0739209e-05, 7.6269508e-02, 1.2557353e+00, 4.2757479e-01, 3.5227030e-01, 1.7506071e-01, 5.5749636e-01, 2.8785130e-01, 3.3151485e-01, 1.6483089e-01)
    coef <- c(2.268094879, 0.456234626, 1.721694800, 0.084365857)
    nrounds <- 30
    nll_opt <- 111.19846
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu <- c( 2.2680949, 3.0698811, 3.3288540)
    expected_cov <- c(2.000000000000, 0.000000000000, 0.000000000000, 0.000000000000, 1.4864426774, -0.0012712546, 0.0000000000, -0.0012712546, 1.4070721689)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    
    ## Other shape parameters
    init_cov_pars_ARD <- c(var(y)/2,var(y)/2)
    for (i in 1:dim(coords_ARD)[2]) init_cov_pars_ARD <- c(init_cov_pars_ARD, mean(dist(coords_ARD[,i])/4.7*sqrt(3)))
    params_ARD_15 <- OPTIM_PARAMS_BFGS
    params_ARD_15$init_cov_pars <- init_cov_pars_ARD
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 1.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_1_5_exp <- 276.2341252
    expect_lt(abs(nll-nll_1_5_exp),TOLERANCE_STRICT)
    gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 1.5 + 1E-5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_1_5_exp),TOLERANCE_MEDIUM)
    # Fit model
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", 
                           cov_fct_shape = 1.5, y = y, X = X, params = params_ARD_15)
    cov_pars_1_5 <- c(0.052223946, 0.041194469, 1.135354760, 0.300760025, 0.238321185, 0.059517930, 0.318967024, 0.081431654, 0.200689095, 0.049796063)
    coef_1_5 <- c( 2.299970861, 0.312730131, 1.731089000, 0.074109573)
    nrounds_1_5 <- 15
    nll_opt_1_5 <- 107.83105
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_1_5)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_1_5)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_1_5)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_1_5), TOLERANCE_STRICT)
    # General shape
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard",
                           cov_fct_shape = 1.5 - 1E-4, y = y, X = X, params = params_ARD_15)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_1_5)),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_1_5)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_1_5)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_1_5), TOLERANCE_MEDIUM)
    # Shape = 3.5 (closed form)
    gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 3.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    dist_scaled_nll <- as.matrix(dist(sweep(coords_ARD, 2, cov_pars_nll[3:5], "/")))
    expect_lt(abs(nll - nll_matern_R(dist_scaled_nll, cov_pars_nll[1], cov_pars_nll[2], 3.5, y)), TOLERANCE_STRICT)
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard",
                           cov_fct_shape = 3.5, y = y, X = X, params = params_ARD_15)
    cov_pars_3_5 <- c(0.0638952608, 0.0346951520, 1.0830682636, 0.2616669902, 0.2031161723, 0.0403217353,
                      0.2587811253, 0.0516297088, 0.1709570447, 0.0338215732)
    coef_3_5 <- c(2.3155892375, 0.2614692862, 1.7397693283, 0.0710637116)
    nll_opt_3_5 <- 106.9020840
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_3_5)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_3_5)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), 15)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_3_5), TOLERANCE_STRICT)
    # the gradients and standard errors agree with the ones calculated with Bessel functions
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard",
                           cov_fct_shape = 3.5 + 1E-6, y = y, X = X, params = params_ARD_15)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_3_5)),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_3_5)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 15)
    # Gaussian covariance: evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "gaussian_ard")
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_gaussian_exp <- 322.3104221
    expect_lt(abs(nll-nll_gaussian_exp),TOLERANCE_STRICT)
    # Fit model
    init_cov_pars_gauss <- c(var(y)/2,var(y)/2)
    for (i in 1:dim(coords_ARD)[2]) init_cov_pars_gauss <- c(init_cov_pars_gauss, sqrt((mean(dist(coords_ARD[,i])))^2/3))
    params_loc <- OPTIM_PARAMS_BFGS
    params_loc$init_cov_pars <- init_cov_pars_gauss
    gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "gaussian_ard",
                           y = y, X = X, params = params_loc)
    cov_pars_gaussian <- c(0.066978015, 0.030112965, 1.049395096, 0.234467918, 0.238649844, 0.038584533, 0.307654564, 0.038453314, 0.218393133, 0.039438349)
    coef_gaussian <- c(2.33954165, 0.22155905, 1.74671636, 0.06863206)
    nrounds_gaussian <- 26
    nll_opt_gauss <- 106.56845
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))-cov_pars_gaussian)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_gaussian)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_gaussian)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_gauss), TOLERANCE_MEDIUM)
    # Matern with shape estimated
    params_ARD_est_shape <- OPTIM_PARAMS_BFGS
    params_ARD_est_shape$init_cov_pars <- c(init_cov_pars_ARD,1.5)
    capture.output(     gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard_estimate_shape",
                                               y = y, X = X, params = params_ARD_est_shape), 
                    file='NUL')
    # the smoothness is at its upper bound 100
    cov_pars_est_shape <- c(0.06728549952, 0.0341738561, 1.048549705, 0.2416920428, 0.1713027285, 0.03652182225,
                            0.2183991689, 0.04647604005, 0.1541422246, 0.03251741777, 100, 2919.360508)
    coef_est_shape <- c(2.335252399, 0.2227755912, 1.746662196, 0.06881348304)
    nrounds_est_shape <- 45
    nll_opt_est_shape <- 106.5703031
    capture.output(expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[1:10]-cov_pars_est_shape[1:10])),TOLERANCE_LOOSE), file='NUL')
    expect_lt(sum(abs((gp_model$get_cov_pars(std_err = TRUE))[11]-cov_pars_est_shape[11])/cov_pars_est_shape[11]),0.2)
    expect_lt(sum(abs((gp_model$get_cov_pars(std_err = TRUE))[12]-cov_pars_est_shape[12])/cov_pars_est_shape[12]),0.25)
    capture.output(expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_est_shape)),TOLERANCE_LOOSE), file='NUL')
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_est_shape), TOLERANCE_MEDIUM)
    
    ##############
    ## With Vecchia approximation
    ##############
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none",
                                           y = y, X = X, params = params_ARD), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),0.5)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "latent_order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    gp_model$set_prediction_data(vecchia_pred_type = "order_pred_first", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_STRICT)
    if (Sys.getenv("GPBOOST_ADDITIONAL_SLOW_TESTS") == "GPBOOST_ADDITIONAL_SLOW_TESTS") {
      # Estimate shape, slow test
      capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard_estimate_shape", cov_fct_shape = 0.5,
                                             gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none",
                                             y = y, X = X, params = params_ARD_est_shape), 
                      file='NUL')
      expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_est_shape[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
      expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars_est_shape[c(1,3,5,7,9)+1])),0.5)
      # Absolute sum over the two coefficients and their standard errors of a model whose shape
      # parameter is estimated, so a budget of 1e-5 is a reference-platform tolerance
      expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_est_shape)),relax_tolerance(TOLERANCE_STRICT, coef_est_shape))
      expect_equal(gp_model$get_num_optim_iter(), nrounds_est_shape)
      # The estimated shape is large and the likelihood flat in it, so the optimum depends on the number of
      # OpenMP threads: on the Linux CI, it deviates by less than 1e-5 with two threads and by 1.2e-5 with one
      expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_est_shape), TOLERANCE_MEDIUM)
    }
    
    ## Less neighbors 
    # Evaluate negative log-likelihood
    num_neighbors <- 50
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-249.4121769),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y, X = X, params = params_ARD), 
                    file='NUL')
    cov_pars_nn <- c(4.8571377e-05, 8.0447133e-02, 1.2405613e+00, 4.0823851e-01, 3.4498495e-01, 1.6571188e-01, 5.5034201e-01, 2.7332050e-01, 3.2562881e-01, 1.5515080e-01)
    coef_nn <- c(2.274632318, 0.448551336, 1.721675310, 0.084580779)
    nrounds_nn <- 32
    nll_opt_nn <- 111.271
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars_nn[c(1,3,5,7,9)+1])),0.1)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_nn)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),0.5)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_ITERATIVE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_ITERATIVE)
    # Prediction
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=num_neighbors)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu_nn <- c(2.2746323, 3.0707369, 3.3264722)
    expected_cov_nn <- c(2.000000000, 0.000000000, 0.000000000, 0.000000000, 1.4864450, 0.0000000, 0.0000000, 0.0000000, 1.4071153)
    expect_lt(sum(abs(pred$mu-expected_mu_nn)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred$mu-expected_mu)),0.05)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov_nn[c(1,5,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    # Fit model with lbfgs & wls
    params_loc <- params_ARD
    params_loc$optimizer_cov <- "lbfgs"
    params_loc$optimizer_coef <- "wls"
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y, X = X, params = params_loc), 
                    file='NUL')
    cov_pars_nn <- c(5.4017458e-06, 7.3140556e-02, 1.2474697e+00, 3.6256732e-01, 3.4803261e-01, 1.2928035e-01, 5.5519083e-01, 2.0767558e-01, 3.2678054e-01, 1.1788572e-01)
    coef_nn <- c(2.266088422, 0.451684073, 1.722038529, 0.084540028)
    nll_opt_nn <- 111.2698
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_MEDIUM)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),0.5)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_ITERATIVE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_ITERATIVE)
    # Fit model with lbfgs & only intercept
    params_loc <- params_ARD
    params_loc$optimizer_cov <- "lbfgs"
    params_loc$optimizer_coef <- "lbfgs"
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y, X = rep(1,n), params = params_loc), 
                    file='NUL')
    cov_pars_nn <- c(1.16206347, 0.63694914, 1.46482515, 0.75275676, 0.15448515, 0.11041991, 0.43153686, 0.35339319, 0.14355878, 0.10018139)
    coef_nn <- c(2.48690635, 0.33191588)
    nll_opt_nn <- 183.819
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_MEDIUM)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 9)
    params_loc$optimizer_coef <- "wls"
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = num_neighbors, vecchia_ordering = "none",
                                           y = y, X = rep(1,n), params = params_loc), 
                    file='NUL')
    cov_pars_nn <- c(1.16230918, 0.63851718, 1.46250385, 0.75347404, 0.15389105, 0.11017790, 0.43024530, 0.35290786, 0.14307058, 0.10001178)
    coef_nn <- c(2.48692272, 0.33090192)
    nll_opt_nn <- 183.81901
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_MEDIUM)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 6)
    
    ##############
    ## With VIF (Full scale Vecchia) approximation
    ##############
    OPTIM_PARAMS_BFGS$init_cov_pars <- c(1.3224515, 1.3224515, 0.1171273, 0.1189399, 0.1177321)
    #### n-1 Vecchia neighbors
    ### Euclidean-based Neighbor search
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia", 
                                        num_neighbors = n-1, num_ind_points = 20 ,vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia",  num_neighbors = n-1, num_ind_points = 20,
                                           vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars[c(1,3,5,7,9)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    ### Correlation-based Neighbor search
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia_correlation_based",  
                                        num_neighbors = n-1, num_ind_points = 20 ,vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia_correlation_based",  num_neighbors = n-1, num_ind_points = 20,
                                           vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars[c(1,3,5,7,9)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    #### n-1 inducing points
    ### Euclidean-based Neighbor search
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia",  
                                        num_neighbors = 5, num_ind_points = n-1 ,vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia",  num_neighbors = 5, num_ind_points = n-1,
                                           vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars[c(1,3,5,7,9)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    ### Correlation-based Neighbor search
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia_correlation_based",  
                                        num_neighbors = 5, num_ind_points = n-1,vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia_correlation_based",   num_neighbors = 5, num_ind_points = n-1,
                                           vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars[c(1,3,5,7,9)])),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef[c(1,3)])),TOLERANCE_LOOSE)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction 
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n+2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_obs_only", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),0.2)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    ### Less neighbors and inducing points
    ## Euclidean-based Neighbor search
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia", 
                                        num_neighbors = 10, num_ind_points = 20, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-250.051325253846),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia", 
                                           num_neighbors = 10, num_ind_points = 20,vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    cov_pars_nn <- c(5.586656e-06, 1.270082078, 0.3806405617, 0.5835695798, 0.3327069724)
    coef_nn <- c(2.27115719, 1.729474642)
    nrounds_nn <- 34
    nll_opt_nn <- 110.248658892601
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef_nn)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_nn)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_STRICT)
    # Prediction
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all")
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu_nn <- c(2.271157, 3.068187, 3.313782)
    expected_cov_nn <- c(2.000000000, 0.000000000, 0.000000000, 0.000000000, 1.486501925 , -0.000681858  , 0.0000000, -0.000681858  , 1.408111055)
    expect_lt(sum(abs(pred$mu-expected_mu_nn)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov_nn[c(1,5,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    ## Correlation-based Neighbor search
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "full_scale_vecchia_correlation_based", 
                                        num_neighbors = 10, num_ind_points = 20, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-249.37405899436),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "full_scale_vecchia_correlation_based", 
                                           num_neighbors = 10, num_ind_points = 20,vecchia_ordering = "none",
                                           y = y, X = X, params = OPTIM_PARAMS_BFGS), 
                    file='NUL')
    cov_pars_nn <- c(7.029607e-06, 1.243988571, 0.3674820406, 0.5565380538, 0.3139791788)
    coef_nn <- c(2.275114107, 1.718294673)
    nrounds_nn <- 38
    nll_opt_nn <- 111.002393295999
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE))-cov_pars_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE))-coef_nn)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds_nn)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_STRICT)
    # Prediction
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all")
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu_nn <- c(2.2751141, 3.0809920, 3.3376188)
    expected_cov_nn <- c(2.000000000, 0.000000000, 0.000000000, 0.000000000, 1.4864848946, -0.0009735682, 0.0000000, -0.0009735682, 1.4072311387)
    expect_lt(sum(abs(pred$mu-expected_mu_nn)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_LOOSE)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov_nn[c(1,5,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_LOOSE)
    
    ##############
    ## With FITC approximation
    ##############
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "fitc", num_ind_points = n, ind_points_selection = "random"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_MEDIUM)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "fitc", num_ind_points = n, ind_points_selection = "random",
                                           y = y, X = X, params = params_ARD), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),0.1)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_MEDIUM)
    # Prediction 
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),TOLERANCE_MEDIUM)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-expected_mu)),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),TOLERANCE_MEDIUM)
    
    ## Less inducing points 
    # Evaluate negative log-likelihood
    num_ind_points <- 50
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "fitc", num_ind_points = num_ind_points, ind_points_selection = "kmeans++"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-250.029401175403),TOLERANCE_MEDIUM)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "fitc", num_ind_points = num_ind_points, ind_points_selection = "kmeans++",
                                           y = y, X = X, params = params_ARD), 
                    file='NUL')
    cov_pars_nn <- c(1.933188e-05, 8.923092e-02, 1.290648e+00, 4.576348e-01, 3.453293e-01, 1.755326e-01, 6.572336e-01, 3.576040e-01, 3.710933e-01, 1.899286e-01)
    coef_nn <- c(2.278697574, 0.4806093997, 1.70539005, 0.08686758966)
    nll_opt_nn <- 112.714173837518
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars_nn[c(1,3,5,7,9)+1])),0.1)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_STRICT)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),0.5)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),0.5)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_ITERATIVE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), 2)
    # Prediction
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expected_mu_nn <- c(2.278687, 2.603583, 3.386486)
    expected_cov_nn <- c(2.000000000000, 0.000000000000, 0.000000000000, 0.000000000000, 1.867991677, -0.002758946, 0.0000000000, -0.002758946, 1.576546577)
    expect_lt(sum(abs(pred$mu-expected_mu_nn)),TOLERANCE_LOOSE)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov_nn)),TOLERANCE_STRICT)
    expect_lt(sum(abs(pred$mu-expected_mu)),1)
    expect_lt(sum(abs(as.vector(pred$cov)-expected_cov)),1)
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov_nn[c(1,5,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-expected_cov[c(1,5,9)])),1)
    # Estimate shape
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD, cov_function = "matern_ard_estimate_shape", 
                                           gp_approx = "fitc", num_ind_points = 10, 
                                           ind_points_selection = "kmeans++",#"random" crashes for some reason
                                           y = y, X = X, params = params_ARD_est_shape),
                    file='NUL')
    cov_pars_nn <- c(5.539052e-04, 9.491968e-02, 1.256650e+00, 2.960151e-01, 1.401322e-01, 3.614054e-02, 2.532974e-01, 7.085940e-02, 3.727976e-01, 1.118897e-01, 2.613374e+01, 3.704829e+02)
    coef_nn <- c(2.2803513, 0.2614949, 1.8147817, 0.1016647)
    nll_opt_nn <- 124.4784
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars_nn[c(1,3,5,7,9)])),TOLERANCE_MEDIUM)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef_nn)),TOLERANCE_MEDIUM)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt_nn), TOLERANCE_MEDIUM)
    expect_equal(gp_model$get_num_optim_iter(), 26)
    
    ##############
    ## Multiple observations at the same location
    ##############
    coords_ARD_mult = coords_ARD
    coords_ARD_mult[1:5,] <- coords_ARD_mult[(n-4):n,]
    init_cov_pars_ARD_mult <- c(var(y)/2,var(y)/2)
    for (i in 1:dim(coords_ARD)[2]) init_cov_pars_ARD_mult <- c(init_cov_pars_ARD_mult, mean(dist(unique(coords_ARD_mult)[,i])/3))
    params_ARD_mult <- OPTIM_PARAMS_BFGS
    params_ARD_mult$init_cov_pars <- init_cov_pars_ARD_mult
    
    # Evaluate negative log-likelihood
    gp_model <- GPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5)
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    nll_exp <- 268.9672548
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    gp_model <- fitGPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5,
                           y = y, X = X, params = params_ARD_mult)
    cov_pars <- c(0.24243853, 0.10619517, 0.99821242, 0.37686739, 0.28320232, 0.16594982, 0.59983666, 0.37491360, 0.40864020, 0.24825380)
    coef <- c(2.20969325, 0.42366874, 1.70924316, 0.10869877)
    nrounds <- 12
    nll_opt <- 125.68513
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), nrounds)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_ITERATIVE)
    # Prediction
    coord_test_mult <- rbind(c(10000,0.2,0.9),c(10000,0.2,0.9), coords_ARD_mult[1,])
    coord_test_mult[-c(1,2),c(2:3)] <- coord_test_mult[-c(1,2),c(2:3)] + 0.01
    exp_mu_mult <- c( 2.2096932, 2.2096932, 2.7995200)
    exp_cov_mult <- c(2.000000, 1.000000, 0.000000, 1.000000, 2.000000, 0.000000, 0.000000, 0.000000, 1.3481487)
    pred <- predict(gp_model, gp_coords_pred = coord_test_mult,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-exp_mu_mult)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-exp_cov_mult)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test_mult,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-exp_mu_mult)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-exp_cov_mult[c(1,5,9)])),TOLERANCE_STRICT)
    
    ## With Vecchia approximation
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "vecchia", num_neighbors = n-1, vecchia_ordering = "none",
                                           y = y, X = X, params = params_ARD_mult), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),2*TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_LOOSE)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_ITERATIVE)
    # Prediction
    gp_model$set_prediction_data(vecchia_pred_type = "order_obs_first_cond_all", num_neighbors_pred=n)
    pred <- predict(gp_model, gp_coords_pred = coord_test_mult,
                    X_pred = X_test, predict_cov_mat = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-exp_mu_mult)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$cov)-exp_cov_mult)),TOLERANCE_STRICT)
    pred <- predict(gp_model, gp_coords_pred = coord_test_mult,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-exp_mu_mult)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-exp_cov_mult[c(1,5,9)])),TOLERANCE_STRICT)
    ## With fitc approximation
    # Evaluate negative log-likelihood
    capture.output( gp_model <- GPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                        gp_approx = "fitc", num_ind_points = dim(unique(coords_ARD_mult))[1], ind_points_selection = "random"), 
                    file='NUL')
    nll <- gp_model$neg_log_likelihood(cov_pars=cov_pars_nll,y=y)
    expect_lt(abs(nll-nll_exp),TOLERANCE_STRICT)
    # Fit model
    capture.output( gp_model <- fitGPModel(gp_coords = coords_ARD_mult, cov_function = "matern_ard", cov_fct_shape = 0.5,
                                           gp_approx = "fitc", num_ind_points = dim(unique(coords_ARD_mult))[1], ind_points_selection = "random",
                                           y = y, X = X, params = params_ARD_mult), 
                    file='NUL')
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)]-cov_pars[c(1,3,5,7,9)])),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = TRUE))[c(1,3,5,7,9)+1]-cov_pars[c(1,3,5,7,9)+1])),2*TOLERANCE_ITERATIVE)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = TRUE))-coef)),TOLERANCE_STRICT)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood()-nll_opt), TOLERANCE_STRICT)
    # Prediction
    pred <- predict(gp_model, gp_coords_pred = coord_test_mult,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu-exp_mu_mult)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var)-exp_cov_mult[c(1,5,9)])),TOLERANCE_STRICT)
  })## end ARD Gaussian process model with linear regression term

  test_that("Default initial values of ARD covariance functions ", {

    # The initial range of a coordinate is its median distance times the median distance in the coordinates
    #   scaled by these. For coordinates with the same values, all initial ranges thus equal the initial range
    #   of the isotropic covariance function. When the median distance of a coordinate was used alone, the
    #   distances in the scaled coordinates grew with the number of coordinates
    n <- 300
    u <- sim_rand_unif(n = n, init_c = 0.4271)
    coords_eq <- sapply(c(1, 7, 11, 13, 17), function(p) u[((0:(n - 1)) * p) %% n + 1])# permutations of u
    y_eq <- sim_rand_unif(n = n, init_c = 0.912) - 0.5
    params_init <- list(maxit = 0, init_coef_aux_pars_from_iid_model = FALSE)# returns the initial values
    for (cov_fct in c("matern", "gaussian")) {
      capture.output( gp_model_iso <- fitGPModel(gp_coords = coords_eq, cov_function = cov_fct, cov_fct_shape = 1.5,
                                                 y = y_eq, params = params_init), file='NUL')
      capture.output( gp_model_ard <- fitGPModel(gp_coords = coords_eq, cov_function = paste0(cov_fct, "_ard"), cov_fct_shape = 1.5,
                                                 y = y_eq, params = params_init), file='NUL')
      init_range_iso <- as.vector(gp_model_iso$get_cov_pars())[3]
      init_ranges_ard <- as.vector(gp_model_ard$get_cov_pars())[-c(1, 2)]
      expect_length(init_ranges_ard, dim(coords_eq)[2])
      expect_lt(max(abs(init_ranges_ard / init_range_iso - 1)), TOLERANCE_STRICT)
    }
    # With 20 coordinates, the initial correlations were close to zero, the likelihood was flat there, and
    #   the optimizer stopped after one iteration at a negative log-likelihood of 457.7, while it is 303.2
    #   at the true parameters
    d <- 20
    coords_hd <- matrix(sim_rand_unif(n = n * d, init_c = 0.6391), ncol = d)
    rhos_hd <- (1:d) / 4
    coords_hd_scaled <- sweep(coords_hd, 2, rhos_hd, "/")
    D_hd <- as.matrix(dist(coords_hd_scaled))
    Sigma_hd <- (1 + sqrt(3) * D_hd) * exp(-sqrt(3) * D_hd) + diag(1E-10, n)
    eps_hd <- as.vector(t(chol(Sigma_hd)) %*% qnorm(sim_rand_unif(n = n, init_c = 0.3872)))
    y_hd <- eps_hd + sqrt(0.05) * qnorm(sim_rand_unif(n = n, init_c = 0.1579))
    capture.output( gp_model <- fitGPModel(gp_coords = coords_hd, cov_function = "matern_ard", cov_fct_shape = 1.5,
                                           y = y_hd, params = OPTIM_PARAMS_BFGS), file='NUL')
    gp_model_true <- GPModel(gp_coords = coords_hd, cov_function = "matern_ard", cov_fct_shape = 1.5)
    nll_true <- gp_model_true$neg_log_likelihood(cov_pars = c(0.05, 1, rhos_hd), y = y_hd)
    expect_gt(gp_model$get_num_optim_iter(), 1)
    expect_lt(gp_model$get_current_neg_log_likelihood(), nll_true)
    # Rescaling a coordinate rescales only its own initial range, also for a feature with few distinct values.
    #   The scale of such a feature did not depend on its values, so a binary feature coded as 0 and 10000
    #   multiplied all initial ranges by about 10000 and the fit collapsed to almost pure noise
    n_bin <- 200
    x_cont <- sim_rand_unif(n = n_bin, init_c = 0.2718)
    x_bin <- as.numeric(sim_rand_unif(n = n_bin, init_c = 0.5772) < 0.5)
    D_bin <- as.matrix(dist(cbind(x_cont / 0.2, x_bin)))
    Sigma_bin <- (1 + sqrt(3) * D_bin) * exp(-sqrt(3) * D_bin) + diag(1E-10, n_bin)
    y_bin <- as.vector(t(chol(Sigma_bin)) %*% qnorm(sim_rand_unif(n = n_bin, init_c = 0.1414))) +
      sqrt(0.05) * qnorm(sim_rand_unif(n = n_bin, init_c = 0.7071))
    scale_bin <- 10000
    for (cov_fct in c("matern_ard", "gaussian_ard")) {
      init_ranges <- nll_opt <- list()
      for (coding in c("01", "rescaled")) {
        coords_bin <- cbind(x_cont, if (coding == "01") x_bin else scale_bin * x_bin)
        capture.output( gp_model <- fitGPModel(gp_coords = coords_bin, cov_function = cov_fct, cov_fct_shape = 1.5,
                                               y = y_bin, params = params_init), file='NUL')
        init_ranges[[coding]] <- as.vector(gp_model$get_cov_pars())[-c(1, 2)]
        capture.output( gp_model <- fitGPModel(gp_coords = coords_bin, cov_function = cov_fct, cov_fct_shape = 1.5,
                                               y = y_bin, params = OPTIM_PARAMS_BFGS), file='NUL')
        nll_opt[[coding]] <- gp_model$get_current_neg_log_likelihood()
      }
      expect_lt(max(abs(init_ranges[["rescaled"]] / (init_ranges[["01"]] * c(1, scale_bin)) - 1)), TOLERANCE_STRICT)
      expect_lt(abs(nll_opt[["rescaled"]] - nll_opt[["01"]]), TOLERANCE_LOOSE)
      expect_lt(nll_opt[["rescaled"]], 50)# 160.9 when the fit collapsed
    }
  })

  test_that("ARD covariance functions with a constant input feature ", {

    # A feature that is constant, e.g. on a training set, carries no information on its range. Finding its
    #   initial range ended with an error. It is treated as irrelevant, so that the model is the one without this
    #   feature, also for predictions at other values of it and when its units differ from those of the other
    #   features (with a range of 1e10 times the scales of the other features, the second coding below changed the
    #   predictions). The standard deviations of the other parameters are those of the model without this feature
    #   (the Fisher information has a zero row and column for its range, and none of them could be calculated)
    n_c <- 200
    coords_c <- cbind(sim_rand_unif(n = n_c, init_c = 0.2718), sim_rand_unif(n = n_c, init_c = 0.5772))
    D_c <- as.matrix(dist(sweep(coords_c, 2, c(0.2, 0.5), "/")))
    Sigma_c <- (1 + sqrt(3) * D_c) * exp(-sqrt(3) * D_c) + diag(1E-10, n_c)
    y_c <- as.vector(t(chol(Sigma_c)) %*% qnorm(sim_rand_unif(n = n_c, init_c = 0.1414))) +
      sqrt(0.05) * qnorm(sim_rand_unif(n = n_c, init_c = 0.7071))
    coords_pred_c <- cbind(sim_rand_unif(n = 10, init_c = 0.3333), sim_rand_unif(n = 10, init_c = 0.6666))
    for (cov_fct in c("matern_ard", "gaussian_ard")) {
      capture.output( gp_model_2 <- fitGPModel(gp_coords = coords_c, cov_function = cov_fct, cov_fct_shape = 1.5,
                                               y = y_c, params = OPTIM_PARAMS_BFGS), file='NUL')
      cov_pars_2 <- gp_model_2$get_cov_pars(std_err = TRUE)
      pred_2 <- predict(gp_model_2, gp_coords_pred = coords_pred_c, predict_var = TRUE)
      for (const_value in c(0.3, 3e8)) {
        capture.output( gp_model_3 <- fitGPModel(gp_coords = cbind(coords_c[, 1], const_value, coords_c[, 2]), cov_function = cov_fct,
                                                 cov_fct_shape = 1.5, y = y_c, params = OPTIM_PARAMS_BFGS), file='NUL')
        cov_pars_3 <- gp_model_3$get_cov_pars(std_err = TRUE)
        expect_lt(max(abs(cov_pars_3[1, -4] / cov_pars_2[1, ] - 1)), TOLERANCE_LOOSE)
        expect_gt(cov_pars_3[1, 4], 1e6 * max(cov_pars_2[1, 3:4]))
        expect_true(is.na(cov_pars_3[2, 4]))
        expect_lt(max(abs(cov_pars_3[2, -4] / cov_pars_2[2, ] - 1)), TOLERANCE_LOOSE)
        expect_lt(abs(gp_model_3$get_current_neg_log_likelihood() - gp_model_2$get_current_neg_log_likelihood()), TOLERANCE_LOOSE)
        pred_3 <- predict(gp_model_3, gp_coords_pred = cbind(coords_pred_c[, 1], 3 * const_value, coords_pred_c[, 2]), predict_var = TRUE)
        expect_lt(max(abs(pred_3$mu - pred_2$mu)), TOLERANCE_LOOSE)
        expect_lt(max(abs(pred_3$var - pred_2$var)), TOLERANCE_LOOSE)
      }
    }
    expect_error(capture.output( fitGPModel(gp_coords = matrix(0.3, nrow = n_c, ncol = 2), cov_function = "matern_ard",
                                            cov_fct_shape = 1.5, y = y_c), file='NUL'), "all input features are constant")
  })

  test_that("Default initial ARD ranges for features with small units or rare values ", {

    # A feature is only treated as constant if it is constant on all data. The thresholds for a zero median and
    #   mean distance were absolute, so that a feature with small units was treated as constant (and thus as
    #   irrelevant). A feature whose values differ only on a few data points was treated as constant if the random
    #   sub-sample for the initial values missed these points
    n_c <- 200
    coords_c <- cbind(sim_rand_unif(n = n_c, init_c = 0.2718), sim_rand_unif(n = n_c, init_c = 0.5772))
    D_c <- as.matrix(dist(sweep(coords_c, 2, c(0.2, 0.5), "/")))
    Sigma_c <- (1 + sqrt(3) * D_c) * exp(-sqrt(3) * D_c) + diag(1E-10, n_c)
    y_c <- as.vector(t(chol(Sigma_c)) %*% qnorm(sim_rand_unif(n = n_c, init_c = 0.1414))) +
      sqrt(0.05) * qnorm(sim_rand_unif(n = n_c, init_c = 0.7071))
    params_init <- list(maxit = 0, init_coef_aux_pars_from_iid_model = FALSE)# returns the initial values
    unit <- c(1, 1e-11)
    for (cov_fct in c("matern_ard", "gaussian_ard")) {
      init_ranges <- nll <- list()
      for (scaling in c("original", "small")) {
        coords_loc <- if (scaling == "original") coords_c else sweep(coords_c, 2, unit, "*")
        capture.output( gp_model <- fitGPModel(gp_coords = coords_loc, cov_function = cov_fct, cov_fct_shape = 1.5,
                                               y = y_c, params = params_init), file='NUL')
        init_ranges[[scaling]] <- as.vector(gp_model$get_cov_pars())[-c(1, 2)]
        capture.output( gp_model <- fitGPModel(gp_coords = coords_loc, cov_function = cov_fct, cov_fct_shape = 1.5,
                                               y = y_c, params = OPTIM_PARAMS_BFGS), file='NUL')
        nll[[scaling]] <- gp_model$get_current_neg_log_likelihood()
      }
      expect_lt(max(abs(init_ranges[["small"]] / (init_ranges[["original"]] * unit) - 1)), TOLERANCE_STRICT)
      expect_lt(abs(nll[["small"]] - nll[["original"]]), TOLERANCE_LOOSE)
    }
    n_r <- 20000
    x_rare <- rep(0, n_r)
    x_rare[seq(1, by = 997, length.out = 15)] <- 1:15
    coords_r <- cbind(sim_rand_unif(n = n_r, init_c = 0.8123), x_rare)
    y_r <- qnorm(sim_rand_unif(n = n_r, init_c = 0.4242))
    for (seed in 1:5) {
      capture.output( gp_model <- fitGPModel(gp_coords = coords_r, cov_function = "matern_ard", cov_fct_shape = 1.5,
                                             gp_approx = "vecchia", num_neighbors = 5, seed = seed,
                                             y = y_r, params = params_init), file='NUL')
      init_ranges <- as.vector(gp_model$get_cov_pars())[-c(1, 2)]
      expect_lt(init_ranges[2], 1e6 * init_ranges[1])
    }
    # The average distance of all pairs of values of such a feature was calculated as a sum of terms with opposite signs,
    #   which canceled for a large common offset: the initial range was negative
    n_r <- 100000
    x_rare <- rep(0, n_r)
    x_rare[seq(1, by = 4999, length.out = 20)] <- (1:20) * 1e-5
    y_r <- qnorm(sim_rand_unif(n = n_r, init_c = 0.4242))
    for (seed in 1:3) {
      init_ranges <- list()
      for (offset_value in c(0, 1.7e9)) {
        capture.output( gp_model <- fitGPModel(gp_coords = cbind((1:n_r) / n_r, offset_value + x_rare), cov_function = "matern_ard",
                                               cov_fct_shape = 1.5, gp_approx = "vecchia", num_neighbors = 5, vecchia_ordering = "none",
                                               seed = seed, y = y_r, params = params_init), file='NUL')
        init_ranges[[as.character(offset_value)]] <- as.vector(gp_model$get_cov_pars())[-c(1, 2)]
      }
      expect_gt(init_ranges[["1.7e+09"]][2], 0)
      # the values with the offset are rounded to multiples of about 2.4e-7
      expect_lt(abs(init_ranges[["1.7e+09"]][2] / init_ranges[["0"]][2] - 1), 0.05)
    }
  })

  test_that("Convergence criterion 'relative_change_in_parameters' with a constant ARD feature ", {

    # For 'matern_ard_estimate_shape', the parameters are the ranges themselves. The very large range of a constant
    #   feature dominated the norm of all parameters, and the estimation stopped after one iteration
    n_s <- 80
    x_s <- sim_rand_unif(n = n_s, init_c = 0.3779)
    y_s <- sin(8 * x_s) + 0.1 * qnorm(sim_rand_unif(n = n_s, init_c = 0.9182))
    params_s <- list(optimizer_cov = "gradient_descent", convergence_criterion = "relative_change_in_parameters", maxit = 30)
    capture.output( gp_model_1 <- fitGPModel(gp_coords = matrix(x_s), cov_function = "matern_ard_estimate_shape",
                                             y = y_s, params = params_s), file='NUL')
    capture.output( gp_model_2 <- fitGPModel(gp_coords = cbind(x_s, 0.3), cov_function = "matern_ard_estimate_shape",
                                             y = y_s, params = params_s), file='NUL')
    expect_equal(gp_model_2$get_num_optim_iter(), gp_model_1$get_num_optim_iter())
    expect_lt(abs(gp_model_2$get_current_neg_log_likelihood() - gp_model_1$get_current_neg_log_likelihood()), TOLERANCE_LOOSE)
  })

}
