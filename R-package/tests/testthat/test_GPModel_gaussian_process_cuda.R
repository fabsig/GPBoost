context("GPModel_gaussian_process")

test_that("gpb.cuda.available() returns TRUE or FALSE", {
  available <- gpb.cuda.available()
  expect_true(isTRUE(available) || isFALSE(available))
})

test_that("gpb.gpu.operation.counts() returns the counts of all kinds of operations and resets them", {
  counts <- gpb.gpu.operation.counts(reset = TRUE)
  expect_identical(counts$operation, c("neighbor_search", "matrix_products", "triangular_solves", "sparse_cholesky",
                                       "sparse_operator_assembly", "cg", "slq"))
  expect_true(all(counts$completed >= 0 & counts$completed <= counts$attempted))
  expect_true(all(gpb.gpu.operation.counts()$attempted == 0))
  expect_error(gpb.gpu.operation.counts(reset = NA))
})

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

  # No operation since the last reset of gpb.gpu.operation.counts() has fallen back to the CPU, and the operations in
  # 'gpu_operations' have been computed on the GPU
  expect_gpu_operations <- function(gpu_operations) {
    counts <- gpb.gpu.operation.counts()
    expect_equal(setNames(counts$completed, counts$operation), setNames(counts$attempted, counts$operation),
                 label = "operations completed on the GPU", expected.label = "operations attempted on the GPU")
    for (operation in gpu_operations) {
      expect_gt(counts$completed[counts$operation == operation], 0, label = paste("completed", operation))
    }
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
    skip_if_not(gpb.cuda.available())
    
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
    invisible(gpb.gpu.operation.counts(reset = TRUE))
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
    expect_gpu_operations("matrix_products")
    # the CPU searches the neighbors of the first 1000 points, i.e., of all training and prediction points
    counts <- gpb.gpu.operation.counts()
    expect_equal(counts$attempted[counts$operation == "neighbor_search"], 0)
  })

  test_that("CUDA GPU with Vecchia approximation, duplicate locations, and multiple clusters ", {
    skip_if_not(gpb.cuda.available())
    # For non-Gaussian likelihoods, duplicate locations are collapsed to unique latent locations. Only the first
    # cluster has duplicate locations
    coords_ST_dup <- cbind(c(rep((1:25)/25, 2), (51:100)/100), rbind(coords_multiple[1:50,], coords[51:100,]))
    cluster_ids_dup <- c(rep(1,50), rep(2,50))
    y_bin <- as.numeric(eps_multiple > 0)
    cov_pars <- c(1, 10, 10, 0.5, 1.5, 0.5, 1)
    nll <- rep(NA, 2)
    invisible(gpb.gpu.operation.counts(reset = TRUE))
    for (i in 1:2) {
      capture.output( gp_model <- GPModel(gp_coords = coords_ST_dup, cov_function = "space_time_gneiting",
                                          cluster_ids = cluster_ids_dup, likelihood = "bernoulli_probit",
                                          gp_approx = "vecchia", num_neighbors = 20, vecchia_ordering = "none",
                                          matrix_inversion_method = "cholesky", GPU_use = (i == 2)), file='NUL')
      nll[i] <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_bin)
    }
    expect_lt(abs(nll[2] - nll[1]), TOLERANCE_STRICT)
    expect_gpu_operations(character(0))
  })

  test_that("Neighbor searches on the GPU find the same neighbors as on the CPU", {
    skip_if_not(gpb.cuda.available())
    # With GPU_use = TRUE, a CUDA build searches the nearest neighbors for many coordinates (the lattice) and those with
    # the largest residual correlations of VIF (Matern, Gneiting, Gaussian, and powered exponential) for the later
    # points on the GPU, and the likelihood and the predictions are then the same as without the GPU. The other cases
    # are searched on the CPU in both models.
    # The grid and the lattice have many equal distances, which all searches break by the index, and the absolute residual
    # correlations of the copies of a point can exceed one by rounding errors, which all searches set to one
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
      list(coords = coords_grid, cov_pars = c(0.1, 1, 0.2), on_gpu = FALSE,
           args = list(gp_approx = "vecchia", cov_function = "matern", cov_fct_shape = 1.5)),
      list(coords = coords_lattice, cov_pars = c(0.1, 1, 2), on_gpu = TRUE,
           args = list(gp_approx = "vecchia", cov_function = "exponential")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "matern", cov_fct_shape = 1.5)),
      list(coords = coords_copies, cov_pars = c(0.1, 1, 0.2), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "matern", cov_fct_shape = 1.5)),
      # error variance, sigma2, a, c, alpha, nu, beta, delta
      list(coords = coords_space_time, cov_pars = c(0.1, 1, 1, 0.5, 0.5, 1.5, 0.5, 0.5), on_gpu = FALSE,
           args = list(gp_approx = "vecchia", cov_function = "space_time_gneiting")),
      list(coords = coords_space_time, cov_pars = c(0.1, 1, 1, 0.5, 0.5, 1.5, 0.5, 0.5), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "space_time_gneiting")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "gaussian")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2, 0.3), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "gaussian_ard")),
      list(coords = coords_unif, cov_pars = c(0.1, 1, 0.2), on_gpu = TRUE,
           args = list(gp_approx = "vif_correlation_based", num_ind_points = 30, cov_function = "powered_exponential",
                       cov_fct_shape = 1.2))
    )
    for (case in cases) {
      y_nb <- sin(4 * case$coords[, ncol(case$coords)]) + 0.3 * qnorm(sim_rand_unif(n = n_all, init_c = 0.47))
      results <- list()
      for (GPU_use in c(FALSE, TRUE)) {
        invisible(gpb.gpu.operation.counts(reset = TRUE))
        invisible(capture.output(gp_model <- do.call(GPModel, c(list(gp_coords = case$coords[1:n_nb, ], likelihood = "gaussian",
                                                                     num_neighbors = 10, vecchia_ordering = "none",
                                                                     GPU_use = GPU_use), case$args))))
        nll <- gp_model$neg_log_likelihood(cov_pars = case$cov_pars, y = y_nb[1:n_nb])
        pred <- predict(gp_model, y = y_nb[1:n_nb], gp_coords_pred = case$coords[(n_nb + 1):n_all, ],
                        cov_pars = case$cov_pars, predict_var = TRUE)
        results[[length(results) + 1]] <- c(nll, pred$mu, pred$var)
      }
      expect_equal(results[[2]], results[[1]], tolerance = 1e-8)
      expect_gpu_operations(character(0))
      counts <- gpb.gpu.operation.counts()
      expect_identical(counts$completed[counts$operation == "neighbor_search"] > 0, case$on_gpu)
    }
    # the CPU searches the neighbors of the first 1000 points, so the GPU is not used for 1000 points
    invisible(gpb.gpu.operation.counts(reset = TRUE))
    invisible(capture.output(gp_model <- GPModel(gp_coords = coords_lattice[1:1000, ], cov_function = "exponential",
                                                 gp_approx = "vecchia", num_neighbors = 10, vecchia_ordering = "none",
                                                 GPU_use = TRUE)))
    counts <- gpb.gpu.operation.counts()
    expect_equal(counts$attempted[counts$operation == "neighbor_search"], 0)
  })

  # Data for the comparisons of the GPU with the CPU: a smooth latent field and a covariate effect at n_gpu training
  # and n_pred_gpu prediction locations
  n_gpu <- 1000
  n_pred_gpu <- 200
  idx_train <- 1:n_gpu
  idx_pred <- n_gpu + 1:n_pred_gpu
  coords_gpu <- matrix(sim_rand_unif(n = 2 * (n_gpu + n_pred_gpu), init_c = 0.37), ncol = 2)
  X_gpu <- cbind(1, sim_rand_unif(n = n_gpu + n_pred_gpu, init_c = 0.71))
  eta_gpu <- sin(6 * coords_gpu[, 1]) + cos(5 * coords_gpu[, 2]) + X_gpu[, 2] - 0.5
  y_bernoulli_gpu <- as.numeric(sim_rand_unif(n = n_gpu + n_pred_gpu, init_c = 0.23) < plogis(eta_gpu))
  pred_args_gpu <- list(gp_coords_pred = coords_gpu[idx_pred, ], X_pred = X_gpu[idx_pred, ])

  # Largest absolute difference relative to the largest absolute value, so that entries near 0 do not dominate
  rel_diff <- function(a, b) {
    max(abs(a - b)) / max(abs(b))
  }

  # Tolerances of the GPU against the CPU for conjugate gradient algorithms with cg_delta_conv = 1e-6 and for Cholesky
  # factorizations. The largest deviations measured on an RTX 4090 and an RTX PRO 6000 were about 100 times smaller
  TOLERANCE_GPU_ITERATIVE <- list(nll = 1e-10, cov_pars = 1e-3, coef = 1e-3, mu = 1e-4, var = 1e-4)
  TOLERANCE_GPU_CHOLESKY <- list(nll = 1e-12, cov_pars = 1e-6, coef = 1e-6, mu = 1e-6, var = 1e-6)

  # Evaluates a model once with GPU_use = FALSE and twice with GPU_use = TRUE: the negative log-likelihood at the
  # parameters 'cov_pars', the estimates of a fit, and the predictive means and variances of the latent variables after
  # the fit (all blocks for likelihoods with several of them). The GPU rounds differently from the CPU, which also
  # changes the numbers of iterations of the conjugate gradient algorithms and of the optimizer, so its results are only
  # close to those of the CPU. Two runs on the GPU give the same results. In the runs on the GPU, no operation falls back
  # to the CPU, and the operations in 'gpu_operations' (see gpb.gpu.operation.counts()) are computed on the GPU
  expect_gpu_close_to_cpu <- function(model_args, y, X, cov_pars, params, pred_args, tolerance, gpu_operations) {
    results <- list()
    for (GPU_use in c(FALSE, TRUE, TRUE)) {
      invisible(gpb.gpu.operation.counts(reset = TRUE))
      capture.output(gp_model <- do.call(GPModel, c(model_args, list(GPU_use = GPU_use))), file = 'NUL')
      gp_model$set_optim_params(params = params)
      nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y)
      capture.output(fit(gp_model, y = y, X = X), file = 'NUL')
      pred <- do.call(predict, c(list(gp_model, predict_var = TRUE, predict_response = FALSE), pred_args))
      results[[length(results) + 1]] <- c(list(nll = nll, cov_pars = as.vector(gp_model$get_cov_pars(std_err = FALSE)),
                                               coef = as.vector(gp_model$get_coef(std_err = FALSE))),
                                          pred[grepl("^(mu|var)", names(pred))])
      if (GPU_use) {
        expect_gpu_operations(gpu_operations)
      }
    }
    for (name in names(results[[1]])) {
      # 'mu_scale' and 'var_scale' of a second block have the tolerances of 'mu' and 'var'
      tolerance_name <- sub("_scale$", "", name)
      expect_lt(rel_diff(results[[2]][[name]], results[[1]][[name]]), tolerance[[tolerance_name]], label = name)
    }
    expect_identical(results[[3]], results[[2]])
  }

  test_that("Vecchia-Laplace approximations with iterative methods on the GPU", {
    skip_if_not(gpb.cuda.available())
    # The conjugate gradient algorithms with the VADU preconditioner run on the GPU, also those of the predictive
    # variances by simulation (1000 simulations, solved in blocks)
    model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                       likelihood = "bernoulli_logit", gp_approx = "vecchia", num_neighbors = 10,
                       vecchia_ordering = "none", matrix_inversion_method = "iterative")
    expect_gpu_close_to_cpu(model_args, y = y_bernoulli_gpu[idx_train], X = X_gpu[idx_train, ], cov_pars = c(1, 0.1),
                            params = list(cg_preconditioner_type = "vadu", cg_delta_conv = 1e-6),
                            pred_args = pred_args_gpu,
                            tolerance = TOLERANCE_GPU_ITERATIVE, gpu_operations = c("cg", "slq"))
  })

  test_that("Vecchia-Laplace approximations with Cholesky factorizations on the GPU", {
    skip_if_not(gpb.cuda.available())
    # In builds with cuDSS (CMake option USE_CUDSS), the sparse Cholesky factorizations of the mode finding run on the
    # GPU. Otherwise, this model computes on the CPU also with GPU_use = TRUE
    model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                       likelihood = "bernoulli_logit", gp_approx = "vecchia", num_neighbors = 10,
                       vecchia_ordering = "none", matrix_inversion_method = "cholesky")
    expect_gpu_close_to_cpu(model_args, y = y_bernoulli_gpu[idx_train], X = X_gpu[idx_train, ], cov_pars = c(1, 0.1),
                            params = list(), pred_args = pred_args_gpu,
                            tolerance = TOLERANCE_GPU_CHOLESKY, gpu_operations = character(0))
  })

  test_that("Sparse Cholesky factorizations on the GPU of matrices that are not positive definite", {
    skip_if_not(gpb.cuda.available())
    # The likelihood t_fisher_laplace_combined finds the mode with the Fisher information and then factorizes Sigma^-1 + W
    # with the observed information W for the log-determinant. With outliers and a small scale, W has large negative
    # entries, and Sigma^-1 + W is not positive definite for 'aux_pars_not_pd'. cuDSS has to report the non-positive
    # pivot instead of replacing it, so that the negative log-likelihood is NaN as on the CPU. The report has to be reset
    # before the next factorization, so that the later factorizations of the model run on the GPU as before
    y_t <- eta_gpu[idx_train] + 0.1 * qnorm(sim_rand_unif(n = n_gpu, init_c = 0.19))
    outliers <- seq(10, n_gpu, by = 10)
    y_t[outliers] <- y_t[outliers] + 5
    model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                       likelihood = "t_fisher_laplace_combined", gp_approx = "vecchia", num_neighbors = 10,
                       vecchia_ordering = "none", matrix_inversion_method = "cholesky")
    # scale and degrees of freedom
    aux_pars <- c(1, 10)
    aux_pars_not_pd <- c(0.02, 1)
    nll_before_and_after_failure <- function(GPU_use) {
      capture.output(gp_model <- do.call(GPModel, c(model_args, list(GPU_use = GPU_use))), file = 'NUL')
      nll <- function(aux_pars) {
        gp_model$neg_log_likelihood(cov_pars = c(1, 0.1), y = y_t, aux_pars = aux_pars)
      }
      invisible(gpb.gpu.operation.counts(reset = TRUE))
      before <- nll(aux_pars)
      counts_before <- gpb.gpu.operation.counts()
      not_pd <- nll(aux_pars_not_pd)
      invisible(gpb.gpu.operation.counts(reset = TRUE))
      after <- nll(aux_pars)
      list(before = before, not_pd = not_pd, after = after, counts_before = counts_before,
           counts_after = gpb.gpu.operation.counts())
    }
    cpu <- nll_before_and_after_failure(GPU_use = FALSE)
    expect_true(is.nan(cpu$not_pd))
    expect_identical(cpu$after, cpu$before)
    gpu <- nll_before_and_after_failure(GPU_use = TRUE)
    counts <- gpu$counts_before
    skip_if(counts$attempted[counts$operation == "sparse_cholesky"] == 0, "GPBoost is built without cuDSS")
    expect_gpu_operations("sparse_cholesky")
    # the sum of the logarithms of the diagonal of the factor on the GPU is half the log-determinant
    expect_lt(rel_diff(gpu$before, cpu$before), TOLERANCE_GPU_CHOLESKY$nll)
    expect_true(is.nan(gpu$not_pd))
    # the same factorizations, solves, and log-determinants on the GPU after the failure as before it
    expect_identical(gpu$after, gpu$before)
    expect_identical(gpu$counts_after, gpu$counts_before)
  })

  test_that("Heteroscedastic Vecchia-Laplace approximations with iterative methods on the GPU", {
    skip_if_not(gpb.cuda.available())
    # The likelihood has a second latent Gaussian process for the log-variance, a copy of the first one with its own
    # covariance parameters
    y_het <- eta_gpu + exp(0.5 * cos(4 * coords_gpu[, 2])) * qnorm(sim_rand_unif(n = n_gpu + n_pred_gpu, init_c = 0.53))
    model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                       likelihood = "gaussian_heteroscedastic_fixed_and_random", gp_approx = "vecchia",
                       num_neighbors = 10, vecchia_ordering = "none", matrix_inversion_method = "iterative")
    expect_gpu_close_to_cpu(model_args, y = y_het[idx_train], X = X_gpu[idx_train, ], cov_pars = c(1, 0.1, 0.5, 0.2),
                            params = list(cg_preconditioner_type = "vadu", cg_delta_conv = 1e-6),
                            pred_args = pred_args_gpu,
                            tolerance = TOLERANCE_GPU_ITERATIVE, gpu_operations = c("cg", "slq"))
  })

  test_that("Grouped random effects with the Laplace approximation and iterative methods on the GPU", {
    skip_if_not(gpb.cuda.available())
    # Sigma^-1 + Z^T W Z, its preconditioners, and the conjugate gradient algorithms of the mode finding and of the
    # stochastic Lanczos quadrature run on the GPU
    n_all <- n_gpu + n_pred_gpu
    group_gpu <- cbind(floor(100 * sim_rand_unif(n = n_all, init_c = 0.41)),
                       floor(50 * sim_rand_unif(n = n_all, init_c = 0.83)))
    b_group <- 0.7 * qnorm(sim_rand_unif(n = 150, init_c = 0.29))
    eta_group <- b_group[group_gpu[, 1] + 1] + b_group[101 + group_gpu[, 2]] + X_gpu[, 2] - 0.5
    y_group <- as.numeric(sim_rand_unif(n = n_all, init_c = 0.67) < plogis(eta_group))
    gpu_operations <- list(ssor = c("sparse_operator_assembly", "cg", "slq"), incomplete_cholesky = c("cg", "slq"))
    for (cg_preconditioner_type in names(gpu_operations)) {
      expect_gpu_close_to_cpu(list(group_data = group_gpu[idx_train, ], likelihood = "bernoulli_logit",
                                   matrix_inversion_method = "iterative"),
                              y = y_group[idx_train], X = X_gpu[idx_train, ], cov_pars = c(0.5, 0.5),
                              params = list(cg_preconditioner_type = cg_preconditioner_type, cg_delta_conv = 1e-6),
                              pred_args = list(group_data_pred = group_gpu[idx_pred, ], X_pred = X_gpu[idx_pred, ]),
                              tolerance = TOLERANCE_GPU_ITERATIVE, gpu_operations = gpu_operations[[cg_preconditioner_type]])
    }
  })

  test_that("VIF-Laplace approximations with iterative methods on the GPU", {
    skip_if_not(gpb.cuda.available())
    # The conjugate gradient algorithms with the 'fitc' and 'vifdu' preconditioners run on the GPU, also those of the
    # predictive variances by simulation
    for (cg_preconditioner_type in c("fitc", "vifdu")) {
      model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                         likelihood = "bernoulli_logit", gp_approx = "vif", num_ind_points = 30, num_neighbors = 10,
                         vecchia_ordering = "none", matrix_inversion_method = "iterative")
      expect_gpu_close_to_cpu(model_args, y = y_bernoulli_gpu[idx_train], X = X_gpu[idx_train, ], cov_pars = c(1, 0.1),
                              params = list(cg_preconditioner_type = cg_preconditioner_type, cg_delta_conv = 1e-6),
                              pred_args = pred_args_gpu,
                              tolerance = TOLERANCE_GPU_ITERATIVE, gpu_operations = c("matrix_products", "cg", "slq"))
    }
  })

  test_that("FITC approximations on the GPU", {
    skip_if_not(gpb.cuda.available())
    # The products with the cross-covariances of the inducing points, the terms of the likelihood and of its gradient,
    # and the predictive variances are calculated on the GPU
    y_gauss <- eta_gpu + 0.5 * qnorm(sim_rand_unif(n = n_gpu + n_pred_gpu, init_c = 0.19))
    model_args <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                       likelihood = "gaussian", gp_approx = "fitc", num_ind_points = 50)
    expect_gpu_close_to_cpu(model_args, y = y_gauss[idx_train], X = X_gpu[idx_train, ], cov_pars = c(0.25, 1, 0.1),
                            params = list(), pred_args = pred_args_gpu,
                            tolerance = TOLERANCE_GPU_CHOLESKY, gpu_operations = c("matrix_products", "triangular_solves"))
  })

  test_that("GPBoost algorithm with a Vecchia-Laplace approximation on the GPU", {
    skip_if_not(gpb.cuda.available())
    # The covariance parameters and the mode, and thus the operators on the GPU, change in every boosting iteration
    results <- list()
    for (GPU_use in c(FALSE, TRUE, TRUE)) {
      invisible(gpb.gpu.operation.counts(reset = TRUE))
      capture.output(gp_model <- GPModel(gp_coords = coords_gpu[idx_train, ], cov_function = "matern",
                                         cov_fct_shape = 1.5, likelihood = "bernoulli_logit", gp_approx = "vecchia",
                                         num_neighbors = 10, vecchia_ordering = "none",
                                         matrix_inversion_method = "iterative", GPU_use = GPU_use), file = 'NUL')
      gp_model$set_optim_params(params = list(cg_delta_conv = 1e-6))
      capture.output(bst <- gpboost(data = X_gpu[idx_train, 2, drop = FALSE], label = y_bernoulli_gpu[idx_train],
                                    gp_model = gp_model, nrounds = 5,
                                    params = list(learning_rate = 0.1, max_depth = 3, verbose = 0)), file = 'NUL')
      pred <- predict(bst, data = X_gpu[idx_pred, 2, drop = FALSE], gp_coords_pred = coords_gpu[idx_pred, ],
                      predict_var = FALSE, pred_latent = TRUE)
      results[[length(results) + 1]] <- c(pred$fixed_effect, pred$random_effect_mean)
      if (GPU_use) {
        expect_gpu_operations(c("cg", "slq"))
      }
    }
    expect_lt(rel_diff(results[[2]], results[[1]]), 1e-6)
    expect_identical(results[[3]], results[[2]])
  })

  test_that("Deleting a model on the GPU does not change the results of another model", {
    skip_if_not(gpb.cuda.available())
    # When a model is deleted, the GPU memory that no model uses any more is returned to the driver, while the other
    # model keeps its operators on the GPU
    fit_model <- function() {
      capture.output(gp_model <- fitGPModel(gp_coords = coords_gpu[idx_train, ], cov_function = "matern",
                                            cov_fct_shape = 1.5, likelihood = "bernoulli_logit", gp_approx = "vecchia",
                                            num_neighbors = 10, vecchia_ordering = "none",
                                            matrix_inversion_method = "iterative", y = y_bernoulli_gpu[idx_train],
                                            GPU_use = TRUE), file = 'NUL')
      gp_model
    }
    invisible(gpb.gpu.operation.counts(reset = TRUE))
    gp_model_1 <- fit_model()
    gp_model_2 <- fit_model()
    predict_2 <- function() {
      predict(gp_model_2, gp_coords_pred = coords_gpu[idx_pred, ], predict_var = TRUE, predict_response = FALSE)
    }
    pred_before <- predict_2()
    rm(gp_model_1)
    invisible(gc())
    expect_identical(predict_2(), pred_before)
    expect_gpu_operations(c("cg", "slq"))
  })

  test_that("Operations that fail on the GPU are computed on the CPU", {
    skip_if_not(gpb.cuda.available())
    # With the environment variable GPBOOST_TEST_GPU_FALLBACK=1, every allocation of GPU memory fails, so that every
    # operation that is attempted on the GPU is computed on the CPU, and the results are those of GPU_use = FALSE. The
    # predictive variances of the Vecchia-Laplace approximation are sums of simulated values, which are added in another
    # order when the simulations are solved in blocks for the GPU
    on.exit(Sys.unsetenv("GPBOOST_TEST_GPU_FALLBACK"), add = TRUE)
    n_all <- n_gpu + n_pred_gpu
    y_gauss <- eta_gpu + 0.5 * qnorm(sim_rand_unif(n = n_all, init_c = 0.19))
    group_gpu <- cbind(floor(100 * sim_rand_unif(n = n_all, init_c = 0.41)), floor(50 * sim_rand_unif(n = n_all, init_c = 0.83)))
    model_args_vecchia <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                               gp_approx = "vecchia", num_neighbors = 10, vecchia_ordering = "none")
    model_args_vif <- list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                           gp_approx = "vif", num_ind_points = 30, num_neighbors = 10, vecchia_ordering = "none")
    settings <- list(
      list(model_args = c(model_args_vecchia, likelihood = "bernoulli_logit", matrix_inversion_method = "iterative"),
           y = y_bernoulli_gpu, cov_pars = c(1, 0.1), params = list(cg_preconditioner_type = "vadu"), pred_args = pred_args_gpu),
      list(model_args = c(model_args_vif, likelihood = "bernoulli_logit", matrix_inversion_method = "iterative"),
           y = y_bernoulli_gpu, cov_pars = c(1, 0.1), params = list(cg_preconditioner_type = "fitc"), pred_args = pred_args_gpu),
      list(model_args = c(model_args_vif, likelihood = "bernoulli_logit", matrix_inversion_method = "iterative"),
           y = y_bernoulli_gpu, cov_pars = c(1, 0.1), params = list(cg_preconditioner_type = "vifdu"), pred_args = pred_args_gpu),
      list(model_args = list(group_data = group_gpu[idx_train, ], likelihood = "bernoulli_logit", matrix_inversion_method = "iterative"),
           y = y_bernoulli_gpu, cov_pars = c(0.5, 0.5), params = list(cg_preconditioner_type = "ssor"),
           pred_args = list(group_data_pred = group_gpu[idx_pred, ], X_pred = X_gpu[idx_pred, ])),
      list(model_args = list(gp_coords = coords_gpu[idx_train, ], cov_function = "matern", cov_fct_shape = 1.5,
                             likelihood = "gaussian", gp_approx = "fitc", num_ind_points = 50),
           y = y_gauss, cov_pars = c(0.25, 1, 0.1), params = list(), pred_args = pred_args_gpu)
    )
    for (setting in settings) {
      results <- list()
      for (GPU_use in c(FALSE, TRUE)) {
        if (GPU_use) {
          Sys.setenv(GPBOOST_TEST_GPU_FALLBACK = "1")
        }
        invisible(gpb.gpu.operation.counts(reset = TRUE))
        capture.output(gp_model <- do.call(GPModel, c(setting$model_args, list(GPU_use = GPU_use))), file = 'NUL')
        gp_model$set_optim_params(params = c(setting$params, list(maxit = 5)))
        capture.output(nll <- gp_model$neg_log_likelihood(cov_pars = setting$cov_pars, y = setting$y[idx_train]), file = 'NUL')
        capture.output(fit(gp_model, y = setting$y[idx_train], X = X_gpu[idx_train, ]), file = 'NUL')
        capture.output(pred <- do.call(predict, c(list(gp_model, predict_var = TRUE, predict_response = FALSE), setting$pred_args)),
                       file = 'NUL')
        results[[length(results) + 1]] <- list(nll = nll, cov_pars = gp_model$get_cov_pars(std_err = FALSE),
                                               coef = gp_model$get_coef(std_err = FALSE), mu = pred$mu, var = pred$var)
        counts <- gpb.gpu.operation.counts()
        Sys.unsetenv("GPBOOST_TEST_GPU_FALLBACK")
      }
      expect_gt(sum(counts$attempted), 0)
      expect_equal(sum(counts$completed), 0)
      expect_equal(results[[2]], results[[1]], tolerance = 1e-12)
    }
  })
   
}
