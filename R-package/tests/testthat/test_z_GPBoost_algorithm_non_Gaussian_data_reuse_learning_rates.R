if(Sys.getenv("NO_GPBOOST_ALGO_TESTS") != "NO_GPBOOST_ALGO_TESTS"){
  
  context("generalized_GPBoost_combined_boosting_GP_random_effects")
  
  TOLERANCE_STRICT <- 1e-6
  TOLERANCE <- 1E-3
  TOLERANCE_LOOSE <- 1E-2
  # The expected values are those of the reference platform. The slow test with the
  # 'gaussian_heteroscedastic_fixed_and_random' likelihood below fits its Gaussian process with a
  # stochastic (iterative) Vecchia Laplace approximation, where a different compiler reaches a
  # visibly different fit: the sums below differ by about 1 between the compilers, so their budgets
  # are widened off the reference platform.
  # See helper-tolerances.R, which defines this and reports it once per test run
  USE_STRICT_TOLERANCES <- gpb_use_strict_tolerances()
  relax_tolerance_stoch <- function(tol) if (USE_STRICT_TOLERANCES) tol else max(10 * tol, 4)
  DEFAULT_OPTIM_PARAMS <- list(optimizer_cov="gradient_descent", use_nesterov_acc=TRUE,
                               delta_rel_conv=1E-6, lr_cov=0.1, lr_coef=0.1,
                               init_coef_aux_pars_from_iid_model = FALSE)
  DEFAULT_OPTIM_PARAMS_V2 <- list(optimizer_cov="gradient_descent", use_nesterov_acc=TRUE,
                                  delta_rel_conv=1E-6, lr_cov=0.01, lr_coef=0.1,
                                  init_coef_aux_pars_from_iid_model = FALSE)
  DEFAULT_OPTIM_PARAMS_NO_NESTEROV <- list(optimizer_cov="gradient_descent", use_nesterov_acc=FALSE,
                                           delta_rel_conv=1E-6, lr_cov=0.01, lr_coef=0.1,
                                           init_coef_aux_pars_from_iid_model = FALSE)
  DEFAULT_OPTIM_PARAMS_EARLY_STOP <- list(maxit=10, lr_cov=0.1, optimizer_cov="gradient_descent", lr_coef=0.1,
                                          init_coef_aux_pars_from_iid_model = FALSE)
  DEFAULT_OPTIM_PARAMS_EARLY_STOP_NO_NESTEROV <- list(maxit=20, lr_cov=0.01, use_nesterov_acc=FALSE,
                                                      optimizer_cov="gradient_descent", lr_coef=0.1,
                                                      init_coef_aux_pars_from_iid_model = FALSE)
  OPTIM_PARAMS_BFGS <- list(optimizer_cov = "lbfgs", optimizer_coef = "lbfgs", maxit = 1000,
                            init_coef_aux_pars_from_iid_model = FALSE)
  
  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 134456 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (8121 * sim[i-1] + 28411) %% mod_lcg
    return(sim / mod_lcg)
  }
  # Function for non-linear mean
  sim_friedman3=function(n, n_irrelevant=5, init_c=0.2644234){
    X <- matrix(sim_rand_unif(4*n,init_c=init_c),ncol=4)
    X[,1] <- 100*X[,1]
    X[,2] <- X[,2]*pi*(560-40)+40*pi
    X[,4] <- X[,4]*10+1
    f <- sqrt(10)*atan((X[,2]*X[,3]-1/(X[,2]*X[,4]))/X[,1])
    X <- cbind(rep(1,n),X)
    if(n_irrelevant>0) X <- cbind(X,matrix(sim_rand_unif(n_irrelevant*n,init_c=0.6543),ncol=n_irrelevant))
    return(list(X=X,f=f))
  }
  f1d <- function(x) 2*(1.5*(1/(1+exp(-(x-0.5)*20))+0.75*x)-1.3)
  sim_non_lin_f=function(n, init_c=0.4596534){
    X <- matrix(sim_rand_unif(2*n,init_c=init_c),ncol=2)
    f <- f1d(X[,1])
    return(list(X=X,f=f))
  }
  
  # Avoid that long tests get executed on CRAN
  if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){
    
    # The small 'n' companion of 'test_z_GPBoost_algorithm_non_Gaussian_data_large_data.R', see the
    # comment there and in 'test_z_GPBoost_algorithm_reuse_learning_rates.R': the number of
    # likelihood evaluations that the option saves depends on the data, the optimum it reaches does
    # not.
    test_that("GPBoost algorithm for binary data: 'reuse_learning_rates_gp_model' does not change the result", {

      ntrain <- 500
      X_train <- matrix(sim_rand_unif(n=2*ntrain, init_c=0.9135), ncol=2)
      sigma2_1 <- 0.6 # variance of the random effect
      m <- ntrain / 50 # number of categories / levels for grouping variable
      group <- rep(1,ntrain)
      for(i in 1:m) group[((i-1)*ntrain/m+1):(i*ntrain/m)] <- i
      b1 <- sqrt(sigma2_1) * qnorm(sim_rand_unif(n=length(unique(group)), init_c=0.4562))
      eps <- b1[group]
      probs <- 1 / (1 + exp(-(eps + X_train %*% c(1,1) - 1)))
      y <- as.numeric(sim_rand_unif(n=ntrain, init_c=0.2345) < probs)
      params <- list(learning_rate = 0.1,
                     max_depth = 6,
                     min_data_in_leaf = 5,
                     feature_pre_filter = FALSE,
                     seed = 1)

      fit_with <- function(reuse) {
        gp_model <- GPModel(group_data = group, likelihood = "bernoulli_probit")
        set_optim_params(gp_model, params = DEFAULT_OPTIM_PARAMS)
        capture.output( bst <- gpboost(data = X_train, label = y, gp_model = gp_model,
                                       nrounds = 2, params = params, verbose = 0,
                                       reuse_learning_rates_gp_model = reuse),
                        file='NUL')
        list(nll = gp_model$get_current_neg_log_likelihood(),
             cov_pars = as.vector(gp_model$get_cov_pars()))
      }

      without <- fit_with(FALSE)
      with <- fit_with(TRUE)
      expect_lt(abs(with$nll - without$nll) / abs(without$nll), TOLERANCE_LOOSE)
      expect_lt(sum(abs(with$cov_pars - without$cov_pars)), TOLERANCE_LOOSE)
      expect_true(all(is.finite(with$cov_pars)))

    })

    test_that("GPBoost algorithm: 'line_search_step_length' with a likelihood with several parameters", {

      # Every tree of an iteration changes only the score of its own parameter (here, the mean or the log-variance),
      #   and its step length minimizes the negative log-likelihood along the tree with the scores of the other
      #   parameter fixed. With learning_rate = 1, the step length is the change of the score in an iteration
      n <- 500
      X_train <- matrix(sim_rand_unif(n=2*n, init_c=0.3135), ncol=2)
      group <- rep(1:50, each = 10)
      b1 <- 0.7 * qnorm(sim_rand_unif(n=50, init_c=0.4562))
      log_var <- -2 + 2 * X_train[, 2]
      y <- f1d(X_train[, 1]) + b1[group] + exp(log_var / 2) * qnorm(sim_rand_unif(n=n, init_c=0.2345))
      params <- list(learning_rate = 1, max_depth = 3, min_data_in_leaf = 20, seed = 1)
      gp_model <- GPModel(group_data = group, likelihood = "gaussian_heteroscedastic")
      capture.output( bst <- gpboost(data = X_train, label = y, gp_model = gp_model, nrounds = 2, params = params,
                                     verbose = 0, line_search_step_length = TRUE, train_gp_model_cov_pars = FALSE),
                      file='NUL')
      cov_pars <- as.vector(gp_model$get_cov_pars())
      score <- function(num_iteration) {
        pred <- predict(bst, data = X_train, group_data_pred = group, pred_latent = TRUE, num_iteration = num_iteration)
        list(mean = pred$fixed_effect, log_var = pred$fixed_effect_scale)
      }
      score1 <- score(1)
      score2 <- score(2)
      nll_mean_step <- function(s) {
        gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y,
                                    fixed_effects = c(score1$mean + s * (score2$mean - score1$mean), score1$log_var))
      }
      nll_log_var_step <- function(s) {
        gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y,
                                    fixed_effects = c(score2$mean, score1$log_var + s * (score2$log_var - score1$log_var)))
      }
      for (nll_step in list(nll_mean_step, nll_log_var_step)) {
        expect_lt(nll_step(1), nll_step(0))
        expect_lt(nll_step(1), nll_step(0.9))
        expect_lt(nll_step(1), nll_step(1.1))
      }

    })

  }
}
