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
  
  test_that("CUDA GPU", {
    
    y <- eps + X%*%beta + xi
    coord_test <- cbind(c(0.1,0.2,0.7),c(0.9,0.4,0.55))
    X_test <- cbind(rep(1,3),c(-0.5,0.2,0.4))
    cov_pars_pred <- c(0.1,1,0.1)
    init_cov_pars <- c(var(y)/2,var(y)/2,mean(dist(coords))/3)
    params = OPTIM_PARAMS_BFGS
    params$init_cov_pars <- init_cov_pars
    
    # VIF without GPU
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", GPU_use = FALSE,
                                           gp_approx = "vif_correlation_based",num_ind_points = 50,num_neighbors = 20,
                                           y = y, X = X,  matrix_inversion_method = "cholesky",
                                           params = OPTIM_PARAMS_BFGS), file='NUL')
    cov_pars_without_GPU <- as.vector(gp_model$get_cov_pars(std_err = FALSE))
    coefs_without_GPU <- as.vector(gp_model$get_coef(std_err = FALSE))
    NLL_without_GPU <- gp_model$get_current_neg_log_likelihood()
    Num_optim_iter_without_GPU <- gp_model$get_num_optim_iter()
    # Prediction 
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    pred_mu_without_GPU <- pred$mu
    pred_var_without_GPU <- as.vector(pred$var)
    
    # VIF with GPU
    capture.output( gp_model <- fitGPModel(gp_coords = coords, cov_function = "exponential", GPU_use = TRUE,
                                           gp_approx = "vif_correlation_based",num_ind_points = 50,num_neighbors = 20,
                                           y = y, X = X,  matrix_inversion_method = "cholesky",
                                           params = OPTIM_PARAMS_BFGS), file='NUL')
    
    expect_lt(sum(abs(as.vector(gp_model$get_cov_pars(std_err = FALSE)) - cov_pars_without_GPU)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(gp_model$get_coef(std_err = FALSE)) - coefs_without_GPU)),TOLERANCE_STRICT)
    expect_lt(abs(gp_model$get_current_neg_log_likelihood() - NLL_without_GPU),TOLERANCE_STRICT)
    expect_equal(gp_model$get_num_optim_iter(), Num_optim_iter_without_GPU)
    # Prediction 
    pred <- predict(gp_model, gp_coords_pred = coord_test,
                    X_pred = X_test, predict_var = TRUE, cov_pars = cov_pars_pred)
    expect_lt(sum(abs(pred$mu - pred_mu_without_GPU)),TOLERANCE_STRICT)
    expect_lt(sum(abs(as.vector(pred$var) - pred_var_without_GPU)),TOLERANCE_STRICT)
    
  })

  test_that("CUDA GPU with Vecchia approximation, duplicate locations, and multiple clusters ", {
    # For non-Gaussian likelihoods, duplicate locations are collapsed to unique latent locations. Only the first
    # cluster has duplicate locations
    coords_ST_dup <- cbind(c(rep((1:25)/25, 2), (51:100)/100), rbind(coords_multiple[1:50,], coords[51:100,]))
    cluster_ids_dup <- c(rep(1,50), rep(2,50))
    y_bin <- as.numeric(eps_multiple > 0)
    cov_pars <- c(1, 10, 10, 0.5, 1.5, 0.5, 1)
    nll <- rep(NA, 2)
    for (i in 1:2) {
      capture.output( gp_model <- GPModel(gp_coords = coords_ST_dup, cov_function = "space_time_gneiting",
                                          cluster_ids = cluster_ids_dup, likelihood = "bernoulli_probit",
                                          gp_approx = "vecchia", num_neighbors = 20, vecchia_ordering = "none",
                                          matrix_inversion_method = "cholesky", GPU_use = (i == 2)), file='NUL')
      nll[i] <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_bin)
    }
    expect_lt(abs(nll[2] - nll[1]), TOLERANCE_STRICT)
  })

  test_that("Neighbor searches on the GPU find the same neighbors as on the CPU", {
    # With GPU_use = TRUE, a CUDA build searches the nearest neighbors for many coordinates (the lattice) and those with
    # the largest residual correlations of VIF (Matern, Gneiting, Gaussian, and powered exponential) for the later
    # points on the GPU, and the likelihood and the predictions are then the same as without the GPU. The other cases
    # are searched on the CPU in both models.
    # The grid and the lattice have many equal distances, which all searches break by the index, and the absolute residual
    # correlations of the copies of a point can exceed one by rounding errors, which all searches set to one. In builds
    # without CUDA, both models run on the CPU
    n_nb <- 1500
    n_all <- n_nb + 50
    grid <- as.matrix(expand.grid((0:39) / 40, (0:39) / 40))
    coords_grid <- grid[order(sim_rand_unif(n = nrow(grid), init_c = 0.53))[1:n_all], ]
    coords_lattice <- matrix(floor(4 * sim_rand_unif(n = 20 * n_all, init_c = 0.61)), ncol = 20)
    coords_unif <- matrix(sim_rand_unif(n = 2 * n_all, init_c = 0.29), ncol = 2)
    coords_space_time <- cbind(ceiling(20 * sim_rand_unif(n = n_all, init_c = 0.83)), coords_unif)
    # fewer copies than neighbors among the points that the GPU searches
    coords_copies <- coords_unif
    coords_copies[1201:1205, ] <- rep(coords_unif[1200, ], each = 5)
    cases <- list(
      list(coords = coords_grid, cov_pars = c(0.1, 1, 0.2),
           args = list(gp_approx = "vecchia", cov_function = "matern", cov_fct_shape = 1.5)),
      list(coords = coords_lattice, cov_pars = c(0.1, 1, 2),
           args = list(gp_approx = "vecchia", cov_function = "exponential")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "matern", cov_fct_shape = 1.5)),
      list(coords = coords_copies, cov_pars = c(0.1, 1, 0.2),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "matern", cov_fct_shape = 1.5)),
      # error variance, sigma2, a, c, alpha, nu, beta, delta
      list(coords = coords_space_time, cov_pars = c(0.1, 1, 1, 0.5, 0.5, 1.5, 0.5, 0.5),
           args = list(gp_approx = "vecchia", cov_function = "space_time_gneiting")),
      list(coords = coords_space_time, cov_pars = c(0.1, 1, 1, 0.5, 0.5, 1.5, 0.5, 0.5),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "space_time_gneiting")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "gaussian")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2, 0.3),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "gaussian_ard")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2),
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "powered_exponential",
                       cov_fct_shape = 1.2))
    )
    for (case in cases) {
      y_nb <- sin(4 * case$coords[, ncol(case$coords)]) + 0.3 * qnorm(sim_rand_unif(n = n_all, init_c = 0.47))
      results <- list()
      for (GPU_use in c(FALSE, TRUE)) {
        invisible(capture.output(gp_model <- do.call(GPModel, c(list(gp_coords = case$coords[1:n_nb, ], likelihood = "gaussian",
                                                                     num_neighbors = 10, vecchia_ordering = "none",
                                                                     GPU_use = GPU_use), case$args))))
        nll <- gp_model$neg_log_likelihood(cov_pars = case$cov_pars, y = y_nb[1:n_nb])
        pred <- predict(gp_model, y = y_nb[1:n_nb], gp_coords_pred = case$coords[(n_nb + 1):n_all, ],
                        cov_pars = case$cov_pars, predict_var = TRUE)
        results[[length(results) + 1]] <- c(nll, pred$mu, pred$var)
      }
      expect_equal(results[[2]], results[[1]], tolerance = 1e-8)
    }
  })
   
}
