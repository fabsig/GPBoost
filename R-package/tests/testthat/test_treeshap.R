context("treeshap")

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){

  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 134456 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (8121 * sim[i-1] + 28411) %% mod_lcg
    return(sim / mod_lcg)
  }

  test_that("treeshap::gpboost.unify() gives the SHAP values and SHAP interaction values of the trees", {
    # The CI workflows install treeshap, so a missing or outdated version fails the test there. A
    # plain error is needed since test_that() turns a 'packageNotFoundError' into a skip when
    # 'NOT_CRAN' is not set
    if (Sys.getenv("CI") == "true") {
      if (!requireNamespace("treeshap", quietly = TRUE) || packageVersion("treeshap") < "0.4.0") {
        stop("treeshap (>= 0.4.0) is not installed")
      }
    } else {
      skip_if_not_installed("treeshap", minimum_version = "0.4.0")
    }
    n <- 500
    m <- 50
    p <- 3
    group <- rep(1:m, each = n / m)
    X <- matrix(sim_rand_unif(n * p, init_c = 0.6712), ncol = p,
                dimnames = list(NULL, paste0("Covariate_", 1:p)))
    b <- qnorm(sim_rand_unif(m, init_c = 0.8136))
    lp <- sin(2 * pi * X[, 1]) + 2 * X[, 1] * X[, 2] + 0.5 * b[group]
    u <- sim_rand_unif(n, init_c = 0.4415)
    y_list <- list(gaussian = lp + 0.1 * qnorm(u), bernoulli_probit = as.numeric(u < pnorm(lp)))
    # Missing values in a covariate that the trees split on check the directions of missing values
    X[sim_rand_unif(n, init_c = 0.2381) < 0.1, 2] <- NA
    for (likelihood in names(y_list)) {
      gp_model <- GPModel(group_data = group, likelihood = likelihood)
      bst <- gpboost(data = X, label = y_list[[likelihood]], gp_model = gp_model, nrounds = 20,
                     learning_rate = 0.1, max_depth = 3, min_data_in_leaf = 5, verbose = 0)
      unified_bst <- treeshap::gpboost.unify(bst, X)
      expect_true("Covariate_2" %in% unified_bst$model$Feature)
      shap_bst <- treeshap::treeshap(unified_bst, X, interactions = TRUE, verbose = FALSE)
      shap_values <- as.matrix(shap_bst$shaps)
      # GPBoost's own TreeSHAP values; the last column is the expected value of the trees
      contrib <- predict(bst, data = X, predcontrib = TRUE)
      expect_lt(max(abs(shap_values - contrib[, 1:p])), 1e-10)
      fixed_effect <- predict(bst, data = X, ignore_gp_model = TRUE, pred_latent = TRUE)
      expect_lt(max(abs(rowSums(shap_values) + contrib[, p + 1] - fixed_effect)), 1e-10)
      # The interaction values of an observation sum to its SHAP values
      interaction_sums <- t(apply(shap_bst$interactions, c(1, 3), sum))
      expect_lt(max(abs(interaction_sums - shap_values)), 1e-10)
    }
  })

}
