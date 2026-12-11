context("GPD and EGPD likelihoods")
# Non-convex / stochastic optimization: a different compiler or standard library (e.g. clang + libc++ on
# Linux, used by the sanitizer containers of R-hub and CRAN) can converge to a different stationary point
# with practically the same likelihood.
# The tight tolerances below therefore only hold on the reference platform on which the expected
# values were calculated. 'relax_tolerance*()' of helper-tolerances.R relaxes them elsewhere and
# reports once per test run which of the two is in force.

if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){

sim_rand_unif_egpd <- function(n, init_c=0.1){
  mod_lcg <- 2^32
  sim <- rep(NA, n)
  sim[1] <- floor(init_c * mod_lcg)
  for(i in 2:n) sim[i] <- (22695477 * sim[i-1] + 1) %% mod_lcg
  sim / mod_lcg
}

sim_gpd_lcg <- function(eta, shape, init_c){
  u <- sim_rand_unif_egpd(length(eta), init_c)
  z <- if(shape == 0) -log1p(-u) else expm1(-shape * log1p(-u)) / shape
  exp(eta) * z
}

test_that("all continuous carriers estimate, evaluate, and predict", {
  n <- 80
  group <- rep(1:16, each=5)
  x <- 2 * sim_rand_unif_egpd(n, 0.17) - 1
  b <- 0.25 * qnorm(sim_rand_unif_egpd(16, 0.31))
  eta <- 0.1 + 0.3 * x + b[group]
  kappa <- 1.4
  u <- sim_rand_unif_egpd(n, 0.71)^(1 / kappa)
  shape <- 0.1
  y <- exp(eta) * expm1(-shape * log1p(-u)) / shape
  initial <- list(gpd=c(0.05), egpd_power=c(0.05, 1.2), egpd_beta=c(0.05, 1),
                  egpd_power_beta=c(0.05, 1, 1.2), egpd_power_mixture=c(0.05, 0.9, 0.6, 0.6))
  expected <- list(
    gpd=list(aux=-0.1904527582, coef=c(0.4118840337, 0.5137677124), cov=0.04699721933, nll=97.73954415,
             given=100.13358045, mu=c(0.8521648785, 0.7835537704), var=c(0.5758636686, 0.4868666503)),
    egpd_power=list(aux=c(-0.08742481805, 1.1517620975), coef=c(0.2475385011, 0.5370884373), cov=0.02808931417,
                    nll=97.49848773, given=98.71975502, mu=c(0.8712688920, 0.7980730399), var=c(0.6000544331, 0.5034675824)),
    egpd_beta=list(aux=c(0.2405998405, 1.7151732379), coef=c(-0.3452957342, 0.5867795921), cov=0.007032903292,
                   nll=100.40833525, given=108.62519397, mu=c(0.8830301793, 0.8023061111), var=c(1.0172073750, 0.8397279473)),
    egpd_power_beta=list(aux=c(-0.08668289867, 1.0469984245, 1.1559812290), coef=c(0.2527227024, 0.5378556834),
                         cov=0.02642681026, nll=97.49633508, given=98.71975502, mu=c(0.8729478358, 0.7995107063),
                         var=c(0.6028702195, 0.5057033301)),
    egpd_power_mixture=list(aux=c(-0.05164320454, 1.0751327224, 0.3677128479, 0.6463666057), coef=c(0.1827105737, 0.5408923322),
                            cov=0.01536002914, nll=97.59735768, given=99.48223799, mu=c(0.8766779771, 0.8025287876),
                            var=c(0.6157654620, 0.5160079256)))
  expected_names <- list(gpd="shape", egpd_power=c("shape", "kappa"), egpd_beta=c("shape", "delta"),
                         egpd_power_beta=c("shape", "delta", "kappa"),
                         egpd_power_mixture=c("shape", "kappa1", "delta_kappa", "p"))
  for(likelihood in names(expected)){
    invisible(capture.output( fit <- fitGPModel(group_data=group, y=y, X=cbind(1, x), likelihood=likelihood,
                                                params=list(maxit=15, delta_rel_conv=1e-5, init_aux_pars=initial[[likelihood]], init_coef_aux_pars_from_iid_model=FALSE)) ))
    actual_aux <- fit$get_aux_pars()
    reference <- expected[[likelihood]]
    expect_identical(names(actual_aux), expected_names[[likelihood]])
    expect_equal(unname(actual_aux), reference$aux, tolerance=1e-4)
    expect_equal(unname(fit$get_coef()), reference$coef, tolerance=1e-4)
    expect_equal(unname(fit$get_cov_pars()), reference$cov, tolerance=1e-4)
    expect_equal(fit$get_current_neg_log_likelihood(), reference$nll, tolerance=1e-4)
    evaluated <- fit$neg_log_likelihood(unname(fit$get_cov_pars()), y, fixed_effects=drop(cbind(1, x) %*% fit$get_coef()), aux_pars=unname(actual_aux))
    expect_equal(evaluated, reference$nll, tolerance=1e-4)
    pred <- predict(fit, group_data_pred=group[1:2], X_pred=cbind(1, x[1:2]), predict_response=TRUE, predict_var=TRUE)
    expect_equal(unname(pred$mu), reference$mu, tolerance=1e-4)
    expect_equal(unname(pred$var), reference$var, tolerance=1e-4)
    expect_equal(fit$neg_log_likelihood(0.04, y, fixed_effects=0.1 + 0.3 * x, aux_pars=initial[[likelihood]]), reference$given, tolerance=1e-4)
  }
})

test_that("GPD covers grouped, crossed, Vecchia, and combined latent models", {
  n <- 80
  x <- 2 * sim_rand_unif_egpd(n, 0.17) - 1
  coords <- cbind(sim_rand_unif_egpd(n, 0.31), sim_rand_unif_egpd(n, 0.67))
  group1 <- rep(seq_len(16), each=5)
  group2 <- rep(seq_len(10), times=8)
  b1 <- 0.3 * qnorm(sim_rand_unif_egpd(16, 0.73))
  b2 <- 0.2 * qnorm(sim_rand_unif_egpd(10, 0.29))
  gp_cov <- 0.12 * exp(-as.matrix(dist(coords)) / 0.25) + diag(1e-10, n)
  gp_effect <- drop(t(chol(gp_cov)) %*% qnorm(sim_rand_unif_egpd(n, 0.83)))
  params_chol <- list(maxit=25, delta_rel_conv=1e-5, init_aux_pars=c(0.05), init_coef_aux_pars_from_iid_model=FALSE)
  params_iter <- list(maxit=20, delta_rel_conv=1e-4, init_aux_pars=c(0.05), cg_preconditioner_type="ssor", num_rand_vec_trace=200,
                      cg_max_num_it=300, cg_max_num_it_tridiag=300, cg_delta_conv=1e-7, init_coef_aux_pars_from_iid_model=FALSE)

  eta_group <- 0.2 + 0.35 * x + b1[group1]
  y_group <- sim_gpd_lcg(eta_group, 0.1, 0.41)
  fit_group <- fitGPModel(group_data=group1, y=y_group, X=cbind(1, x), likelihood="gpd", params=params_chol)
  expect_equal(unname(fit_group$get_aux_pars()), -0.03752757247, tolerance=1e-4)
  expect_equal(unname(fit_group$get_coef()), c(0.1767480618, 0.03703002668), tolerance=1e-4)
  expect_equal(unname(fit_group$get_cov_pars()), 0.2032628084, tolerance=1e-4)
  expect_equal(fit_group$get_current_neg_log_likelihood(), 96.60467923, tolerance=1e-4)
  expect_equal(fit_group$neg_log_likelihood(unname(fit_group$get_cov_pars()), y_group, fixed_effects=drop(cbind(1, x) %*% fit_group$get_coef()),
                                            aux_pars=unname(fit_group$get_aux_pars())), 96.60467923, tolerance=1e-4)
  pred_group <- predict(fit_group, group_data_pred=group1[1:3], X_pred=cbind(1, x[1:3]), predict_response=TRUE, predict_var=TRUE)
  expect_equal(unname(pred_group$mu), c(1.4912413010, 1.4822464750, 1.4869461400), tolerance=1e-4)
  expect_equal(unname(pred_group$var), c(2.4496678650, 2.4202053180, 2.4355768330), tolerance=1e-4)

  eta_crossed <- 0.1 + b1[group1] + b2[group2]
  y_crossed <- sim_gpd_lcg(eta_crossed, 0.1, 0.47)
  expected_crossed <- list(
    cholesky=list(aux=-0.04344375872, cov=c(0.07955212538, 0.1122116685), nll=91.28575879, eval=91.28575879,
                  mu=c(0.8475744992, 0.818141704, 0.654439765), var=c(0.8326477476, 0.7846484255, 0.5058407081)),
    iterative=list(aux=-0.04219820068, cov=c(0.08797824184, 0.1042743589), nll=91.31085537, eval=91.31085537,
                   mu=c(0.8405726542, 0.8100799401, 0.658135969), var=c(0.8244578115, 0.7747829283, 0.5144882703)))
  for(method in c("cholesky", "iterative")){
    fit <- fitGPModel(group_data=cbind(group1, group2), y=y_crossed, likelihood="gpd", matrix_inversion_method=method,
                      params=if(method == "cholesky") params_chol else params_iter)
    reference <- expected_crossed[[method]]
    tolerance <- if(method == "cholesky") 1e-4 else 1e-2
    expect_equal(unname(fit$get_aux_pars()), reference$aux, tolerance=relax_tolerance(tolerance))
    expect_equal(unname(fit$get_cov_pars()), reference$cov, tolerance=relax_tolerance(tolerance))
    expect_equal(fit$get_current_neg_log_likelihood(), reference$nll, tolerance=relax_tolerance(tolerance))
    expect_equal(fit$neg_log_likelihood(unname(fit$get_cov_pars()), y_crossed, aux_pars=unname(fit$get_aux_pars())), reference$eval, tolerance=relax_tolerance(tolerance))
    pred <- predict(fit, group_data_pred=cbind(group1[1:3], group2[1:3]), predict_response=TRUE, predict_var=TRUE)
    expect_equal(unname(pred$mu), reference$mu, tolerance=relax_tolerance(tolerance))
    expect_equal(unname(pred$var), reference$var, tolerance=relax_tolerance(tolerance * 5))
  }

  eta_gp <- 0.15 + 0.3 * x + gp_effect
  y_gp <- sim_gpd_lcg(eta_gp, 0.1, 0.53)
  expected_vecchia <- list(
    cholesky=list(aux=0.1280153215, coef=c(0.2330672807, 0.2956505845), cov=c(0.01006370593, 0.006742792854), nll=108.5825156,
                  eval=108.5825156, mu=c(1.197245466, 1.154883065, 1.161833531), var=c(1.963507856, 1.82677478, 1.849281107)),
    iterative=list(aux=0.08480078684, coef=c(0.2625809123, 0.2747986863), cov=c(0.06770450802, 0.02546282803), nll=108.6881116,
                   eval=108.6881116, mu=c(1.188597295, 1.259126496, 1.173604482), var=c(1.913616409, 2.132313753, 1.881919813)))
  for(method in c("cholesky", "iterative")){
    params <- if(method == "cholesky") params_chol else within(params_iter, cg_preconditioner_type <- "vadu")
    fit <- fitGPModel(gp_coords=coords, gp_approx="vecchia", num_neighbors=12, matrix_inversion_method=method, y=y_gp, X=cbind(1, x),
                      likelihood="gpd", params=params)
    reference <- expected_vecchia[[method]]
    tolerance <- 1e-2
    # Note: the following three parameter checks are only weakly identified. The shape parameter of the GPD and
    #	the variance of the GP can compensate each other (a smaller GP variance and a heavier tail give almost the
    #	same fit), i.e. the likelihood has a flat ridge. On a different compiler / standard library, the optimizer
    #	therefore ends up at clearly different parameters (e.g. shape 0.134 vs 0.0848, GP variance 0.00996 vs
    #	0.0677 with clang + libc++) while the likelihood is the same to within 1%. The two likelihood checks below
    #	are the robust ones: they passed with the SAME tolerance in a run in which the three checks here failed
    expect_equal(unname(fit$get_aux_pars()), reference$aux, tolerance=relax_tolerance(tolerance))
    expect_equal(unname(fit$get_coef()), reference$coef, tolerance=relax_tolerance(tolerance))
    expect_equal(unname(fit$get_cov_pars()), reference$cov, tolerance=relax_tolerance(tolerance))
    expect_equal(fit$get_current_neg_log_likelihood(), reference$nll, tolerance=relax_tolerance(tolerance))
    evaluated <- fit$neg_log_likelihood(unname(fit$get_cov_pars()), y_gp, fixed_effects=drop(cbind(1, x) %*% fit$get_coef()), aux_pars=unname(fit$get_aux_pars()))
    expect_equal(evaluated, reference$eval, tolerance=relax_tolerance(tolerance))
    pred <- predict(fit, gp_coords_pred=coords[1:3, ], X_pred=cbind(1, x[1:3]), predict_response=TRUE, predict_var=TRUE)
    expect_equal(unname(pred$mu), reference$mu, tolerance=relax_tolerance(tolerance))
    expect_equal(unname(pred$var), reference$var, tolerance=relax_tolerance(tolerance * 5))
  }

  eta_combined <- 0.1 + 0.25 * x + b1[group1] + gp_effect
  y_combined <- sim_gpd_lcg(eta_combined, 0.3, 0.59)
  fit_combined <- fitGPModel(group_data=group1, gp_coords=coords, gp_approx="none", y=y_combined, X=cbind(1, x), likelihood="gpd", params=params_chol)
  expect_equal(unname(fit_combined$get_aux_pars()), 0.2086584656, tolerance=1e-4)
  expect_equal(unname(fit_combined$get_coef()), c(0.2348555118, 0.6550444871), tolerance=1e-4)
  expect_equal(unname(fit_combined$get_cov_pars()), c(7.193903706e-06, 0.0005339096720, 0.005044869741), tolerance=1e-4)
  expect_equal(fit_combined$get_current_neg_log_likelihood(), 112.08649465, tolerance=1e-4)
  evaluated <- fit_combined$neg_log_likelihood(unname(fit_combined$get_cov_pars()), y_combined,
                                               fixed_effects=drop(cbind(1, x) %*% fit_combined$get_coef()), aux_pars=unname(fit_combined$get_aux_pars()))
  expect_equal(evaluated, 112.08649465, tolerance=1e-4)
  pred_combined <- predict(fit_combined, group_data_pred=group1[1:3], gp_coords_pred=coords[1:3, ], X_pred=cbind(1, x[1:3]),
                           predict_response=TRUE, predict_var=TRUE)
  expect_equal(unname(pred_combined$mu), c(1.0378871800, 0.9323822383, 0.9860050383), tolerance=1e-4)
  expect_equal(unname(pred_combined$var), c(1.8502888240, 1.4932318550, 1.6699272580), tolerance=1e-4)
})

test_that("EGPD carriers with multiple observations at the same location (Vecchia, Cholesky and iterative)", {
  # Many observations share the same coordinates -> the use_random_effects_indices_of_data_ Vecchia path. Covered carriers:
  # gpd (aux: shape) and egpd_beta (aux: shape, delta). GPD-distributed responses are simulated and both carriers are fitted.
  n <- 80
  x <- 2 * sim_rand_unif_egpd(n, 0.17) - 1
  nu_rep <- 30L
  coords_rep_u <- cbind(sim_rand_unif_egpd(nu_rep, 0.23), sim_rand_unif_egpd(nu_rep, 0.61))
  rep_idx <- rep(seq_len(nu_rep), length.out = n)
  coords_rep <- coords_rep_u[rep_idx, ]
  gp_cov_rep <- 0.1 * exp(-as.matrix(dist(coords_rep_u)) / 0.3) + diag(1e-10, nu_rep)
  gp_eff_rep <- drop(t(chol(gp_cov_rep)) %*% qnorm(sim_rand_unif_egpd(nu_rep, 0.79)))[rep_idx]
  eta_rep <- 0.15 + 0.3 * x + gp_eff_rep
  y_rep <- sim_gpd_lcg(eta_rep, 0.1, 0.47)
  params_chol <- list(maxit = 25, delta_rel_conv = 1e-5, init_coef_aux_pars_from_iid_model = FALSE)
  params_iter <- list(maxit = 20, delta_rel_conv = 1e-4, cg_preconditioner_type = "vadu", num_rand_vec_trace = 200,
                      cg_max_num_it = 300, cg_max_num_it_tridiag = 300, cg_delta_conv = 1e-7, init_coef_aux_pars_from_iid_model = FALSE)
  init_aux <- list(gpd = c(0.05), egpd_beta = c(0.05, 1))
  # The Vecchia GP covariance-parameter likelihood is very flat (a marginal-variance / range ridge),
  # so the fitted parameters and derived predictions differ noticeably across compilers (e.g. gcc vs
  # MSVC) even though the log-likelihood agrees. Use a loose tolerance for those parameter and
  # prediction checks while keeping the negative log-likelihood checks tight.
  tolerance_vecchia <- 0.15
  expected <- list(
    gpd = list(
      cholesky = list(aux = -0.1755019, coef = c(0.52490354, 0.03620733), cov = c(0.23144346, 0.02691741), nll = 116.4854,
                      mu = c(1.194444, 1.213371, 1.291308), var = c(1.452638, 1.495390, 1.625194)),
      iterative = list(aux = -0.1787143, coef = c(0.52956126, 0.01912643), cov = c(0.23614061, 0.03923343), nll = 116.4977,
                       mu = c(1.202196, 1.235888, 1.261303), var = c(1.488869, 1.572646, 1.516421))),
    egpd_beta = list(
      cholesky = list(aux = c(0.3092383, 1.2882979), coef = c(-0.3577017, 0.1644255), cov = c(0.19462495, 0.03643538), nll = 128.3454,
                      mu = c(1.275096, 1.282584, 1.231061), var = c(3.348404, 3.360593, 3.130387)),
      iterative = list(aux = c(0.3274186, 1.2220556), coef = c(-0.3850626, 0.1604101), cov = c(0.17193140, 0.06874916), nll = 128.4917,
                       mu = c(1.325761, 1.322082, 1.256015), var = c(3.911032, 3.872978, 3.422747))))
  for (lik in c("gpd", "egpd_beta")) {
    for (method in c("cholesky", "iterative")) {
      params <- if (method == "cholesky") params_chol else params_iter
      params$init_aux_pars <- init_aux[[lik]]
      fit <- fitGPModel(gp_coords = coords_rep, gp_approx = "vecchia", num_neighbors = 12, matrix_inversion_method = method,
                        y = y_rep, X = cbind(1, x), likelihood = lik, params = params)
      reference <- expected[[lik]][[method]]
      tolerance <- if (method == "cholesky") 1e-3 else 1e-2
      expect_equal(unname(fit$get_aux_pars()), reference$aux, tolerance = relax_tolerance(tolerance_vecchia))
      expect_equal(unname(fit$get_coef()), reference$coef, tolerance = relax_tolerance(tolerance_vecchia))
      expect_equal(unname(fit$get_cov_pars()), reference$cov, tolerance = relax_tolerance(tolerance_vecchia))
      expect_equal(fit$get_current_neg_log_likelihood(), reference$nll, tolerance = relax_tolerance(tolerance))
      evaluated <- fit$neg_log_likelihood(unname(fit$get_cov_pars()), y_rep, fixed_effects = drop(cbind(1, x) %*% fit$get_coef()), aux_pars = unname(fit$get_aux_pars()))
      expect_equal(evaluated, reference$nll, tolerance = relax_tolerance(tolerance))
      pred <- predict(fit, gp_coords_pred = coords_rep_u[1:3, ], X_pred = cbind(1, x[1:3]), predict_response = TRUE, predict_var = TRUE)
      expect_equal(unname(pred$mu), reference$mu, tolerance = relax_tolerance(tolerance_vecchia))
      expect_equal(unname(pred$var), reference$var, tolerance = relax_tolerance(tolerance_vecchia))
    }
  }
})

test_that("likelihood and predictions for a negative shape when observations lie above the endpoint at the zero mode", {
  # With a negative shape, the GPD has the upper endpoint exp(eta) / |shape|. The mode finding of a likelihood evaluation
  # and of a prediction starts at the zero mode, where some observations lie above this endpoint. The approximations
  # below are exact here (all neighbors or all points as inducing points), so they must agree with the exact GP
  n <- 40
  coords <- cbind(sim_rand_unif_egpd(n, 0.29), sim_rand_unif_egpd(n, 0.83))
  shape <- -0.3
  y <- sim_gpd_lcg(rep(1, n), shape, 0.41)
  expect_true(any(y > 1 / abs(shape)))
  nll_and_pred <- function(model_args, cov_pars, pred_args, likelihood = "gpd", aux_pars = shape, y_use = y, params = list()) {
    # Depending on the platform, an inducing point of the VIF approximation coincides with a data point, which is reported
    capture.output(gp_model <- do.call(GPModel, c(model_args, list(likelihood = likelihood))), file = "NUL")
    gp_model$set_optim_params(params = c(params, list(init_aux_pars = aux_pars)))
    nll <- gp_model$neg_log_likelihood(cov_pars, y_use, fixed_effects = rep(0, n), aux_pars = aux_pars)
    # The Vecchia approximations report that the number of neighbors for predictions is reduced to the number of locations
    capture.output(pred <- do.call(gp_model$predict, c(list(y = y_use, cov_pars = cov_pars, predict_var = TRUE), pred_args)),
                   file = "NUL")
    list(nll = nll, pred = c(pred$mu, pred$var))
  }
  gp_args <- list(gp_coords = coords, cov_function = "exponential")
  cov_pars <- c(1, 0.3)
  pred_args <- list(gp_coords_pred = coords[1:3, ])
  exact <- nll_and_pred(c(gp_args, gp_approx = "none"), cov_pars, pred_args)
  expect_true(is.finite(exact$nll))
  approximations <- list(vecchia = list(gp_approx = "vecchia", num_neighbors = n - 1, matrix_inversion_method = "cholesky"),
                         fitc = list(gp_approx = "fitc", num_ind_points = n),
                         vif = list(gp_approx = "full_scale_vecchia", num_ind_points = 10, num_neighbors = n - 1,
                                    matrix_inversion_method = "cholesky"))
  for (approx_args in approximations) {
    approx <- nll_and_pred(c(gp_args, approx_args), cov_pars, pred_args)
    expect_equal(approx$nll, exact$nll, tolerance = 1e-6)
    expect_equal(approx$pred, exact$pred, tolerance = 1e-6)
  }
  # The negative log-likelihood of the iterative methods is stochastic. Over seeds, its standard deviation is 0.4 for
  #   the Vecchia approximation and 0.13 for the crossed random effects below with the default of 50 random vectors, and
  #   0.1 and 0.03 with 1000 random vectors
  params_iterative <- list(num_rand_vec_trace = 1000)
  vecchia_iterative <- nll_and_pred(c(gp_args, gp_approx = "vecchia", num_neighbors = n - 1, matrix_inversion_method = "iterative"),
                                    cov_pars, pred_args, params = params_iterative)
  expect_equal(vecchia_iterative$nll, exact$nll, tolerance = 1e-2)
  expect_equal(vecchia_iterative$pred, exact$pred, tolerance = 1e-1)
  # A grouped random effect equals a GP on the group index with a range for which different groups are uncorrelated,
  #   both without and with the Vecchia approximation (multiple observations at the same location)
  group <- rep(1:10, each = 4)
  group_gp_args <- list(gp_coords = matrix(as.numeric(group), ncol = 1), cov_function = "exponential")
  grouped <- nll_and_pred(list(group_data = group), 0.5, list(group_data_pred = 1:3))
  expect_true(is.finite(grouped$nll))
  for (approx_args in list(list(gp_approx = "none"),
                           list(gp_approx = "vecchia", num_neighbors = 9, matrix_inversion_method = "cholesky"))) {
    grouped_as_gp <- nll_and_pred(c(group_gp_args, approx_args), c(0.5, 1e-3), list(gp_coords_pred = matrix(c(1, 2, 3), ncol = 1)))
    expect_equal(grouped_as_gp$nll, grouped$nll, tolerance = 1e-6)
    expect_equal(grouped_as_gp$pred, grouped$pred, tolerance = 1e-6)
  }
  # The same for a hurdle likelihood, whose zeros have no endpoint
  y_hurdle <- y
  y_hurdle[seq(1, n, by = 5)] <- 0
  hurdle <- nll_and_pred(list(group_data = group), 0.5, list(group_data_pred = 1:3), likelihood = "hurdle_gpd",
                         aux_pars = c(shape, 0.2), y_use = y_hurdle)
  hurdle_as_gp <- nll_and_pred(c(group_gp_args, gp_approx = "none"), c(0.5, 1e-3), list(gp_coords_pred = matrix(c(1, 2, 3), ncol = 1)),
                               likelihood = "hurdle_gpd", aux_pars = c(shape, 0.2), y_use = y_hurdle)
  expect_true(is.finite(hurdle$nll))
  expect_equal(hurdle_as_gp$nll, hurdle$nll, tolerance = 1e-6)
  expect_equal(hurdle_as_gp$pred, hurdle$pred, tolerance = 1e-6)
  group2 <- rep(1:8, length.out = n)
  crossed <- nll_and_pred(list(group_data = cbind(group, group2), matrix_inversion_method = "cholesky"), c(0.5, 0.3),
                          list(group_data_pred = cbind(1:3, 1:3)))
  crossed_iterative <- nll_and_pred(list(group_data = cbind(group, group2), matrix_inversion_method = "iterative"), c(0.5, 0.3),
                                    list(group_data_pred = cbind(1:3, 1:3)), params = params_iterative)
  expect_true(is.finite(crossed$nll))
  expect_equal(crossed_iterative$nll, crossed$nll, tolerance = 1e-2)
  expect_equal(crossed_iterative$pred, crossed$pred, tolerance = 1e-2)
})

test_that("EGPD response and auxiliary parameter validation is explicit", {
  expect_error(fitGPModel(group_data=1:3, y=c(1, 0, 2), likelihood="gpd"), "y > 0", fixed=TRUE)
  expect_error(fitGPModel(group_data=1:3, y=c(1, Inf, 2), likelihood="egpd_power"), "NaN or Inf")
  expect_error(fitGPModel(group_data=1:3, y=c(1, 2, 3), likelihood="gpd", params=list(init_aux_pars=-0.5)), "larger than -0.5")
  expect_error(fitGPModel(group_data=1:3, y=c(1, 2, 3), likelihood="egpd_power", params=list(init_aux_pars=c(0, 0))), "larger than 0")
  expect_error(fitGPModel(group_data=1:3, y=c(1, 2, 3), likelihood="egpd_power_mixture", params=list(init_aux_pars=c(0, 1, 1, 1))),
               "strictly between 0 and 1")
})

test_that("response mean and variance match the closed-form moments for a heavy tail", {
  # For an unobserved group the predictive latent distribution is the prior N(0, sigma^2), so the
  # response moments are those of exp(latent) times the unit-scale carrier variable Z. The unit-scale
  # moments follow from M(t) = E[R^-t] with R the exceedance probability of the carrier:
  # E[Z] = (M(xi) - 1) / xi and E[Z^2] = (M(2 xi) - 2 M(xi) + 1) / xi^2. These are exact, independent
  # of the quadrature in the library, and increasingly sensitive to it as the shape approaches the
  # variance boundary xi = 0.5.
  n <- 40
  group <- rep(1:8, each=5)
  y <- sim_gpd_lcg(rep(0.2, n), 0.3, 0.19)
  latent_var <- 0.2
  M_power_kappa <- function(t, kappa) exp(lgamma(1 - t) + lgamma(kappa + 1) - lgamma(kappa + 1 - t))
  M_gpd <- function(t, pars) 1 / (1 - t)
  M_power <- function(t, pars) M_power_kappa(t, pars[2])
  M_beta <- function(t, pars) (1 + pars[2]) / ((1 - t) * (1 + pars[2] - t))
  # The mixture carrier is the mixture of its two power carriers, and the power-beta carrier is
  # the power carrier with the same kappa at delta = 1, where B(u) = u^2 and B'(u) = 2 u
  M_power_mixture <- function(t, pars) pars[4] * M_power_kappa(t, pars[2]) +
    (1 - pars[4]) * M_power_kappa(t, pars[2] + pars[3])
  M_power_beta <- function(t, pars) M_power_kappa(t, pars[3])
  cases <- list(list(likelihood="gpd", pars=0.4, M=M_gpd),
                list(likelihood="gpd", pars=0.45, M=M_gpd),
                list(likelihood="egpd_power", pars=c(0.35, 1.4), M=M_power),
                list(likelihood="egpd_power", pars=c(0.45, 0.7), M=M_power),
                list(likelihood="egpd_beta", pars=c(0.42, 0.8), M=M_beta),
                list(likelihood="egpd_power_mixture", pars=c(0.4, 0.8, 2.2, 0.35), M=M_power_mixture),
                list(likelihood="egpd_power_beta", pars=c(0.44, 1, 1.6), M=M_power_beta))
  for(case in cases){
    gp_model <- GPModel(group_data=group, likelihood=case$likelihood)
    gp_model$set_optim_params(params=list(init_aux_pars=case$pars))
    pred <- gp_model$predict(y=y, group_data_pred=max(group) + 1L, cov_pars=latent_var,
                             predict_var=TRUE, predict_response=TRUE)
    xi <- case$pars[1]
    first <- (case$M(xi, case$pars) - 1) / xi
    second <- (case$M(2 * xi, case$pars) - 2 * case$M(xi, case$pars) + 1) / xi^2
    response_mean <- first * exp(0.5 * latent_var)
    expect_equal(as.numeric(pred$mu), response_mean, tolerance=1e-7, info=case$likelihood)
    expect_equal(as.numeric(pred$var), second * exp(2 * latent_var) - response_mean^2,
                 tolerance=1e-7, info=case$likelihood)
  }
})

test_that("EGPD carriers reduce to their special cases and match a closed-form GPD density", {
  # These checks are deliberately non-self-referential: the expected values are
  # either exact analytic identities between carriers or a hand-computed density,
  # so they fail if the density code is wrong even though every other test in
  # this file only reproduces values generated by the implementation itself.
  n <- 60
  group <- rep(seq_len(12), each=5)
  x <- 2 * sim_rand_unif_egpd(n, 0.19) - 1
  eta <- 0.2 + 0.4 * x
  y <- sim_gpd_lcg(eta, 0.15, 0.37)
  cov <- 0.25
  nll <- function(likelihood, aux, y_use=y, eta_use=eta, cov_use=cov) {
    GPModel(group_data=group, likelihood=likelihood)$neg_log_likelihood(cov_use, y_use, fixed_effects=eta_use, aux_pars=aux)
  }

  # (1) The power carrier G(u) = u^kappa is the identity at kappa = 1, so
  #     'egpd_power' with kappa = 1 is exactly the GPD.
  expect_equal(nll("egpd_power", c(0.15, 1)), nll("gpd", c(0.15)), tolerance=1e-5)

  # (2) With delta = 1 the beta building blocks collapse to B(u) = u^2 and
  #     B'(u) = 2u, so 'egpd_power_beta' reduces to 'egpd_power' with the same
  #     kappa (density 0.5*kappa*B^(kappa/2-1)*B' = kappa*u^(kappa-1)).
  expect_equal(nll("egpd_power_beta", c(0.15, 1, 1.3)), nll("egpd_power", c(0.15, 1.3)), tolerance=1e-5)

  # (3) A two-component mixture with identical powers is that single power, for
  #     any mixing weight p. delta_kappa must be > 0, so use a negligibly small
  #     gap and a correspondingly loose tolerance.
  expect_equal(nll("egpd_power_mixture", c(0.15, 1.3, 1e-7, 0.4)), nll("egpd_power", c(0.15, 1.3)), tolerance=1e-3)

  # (4) Closed-form anchor: the GPD with shape = 0 is the exponential, for which
  #     -log f(y | eta) = eta + y * exp(-eta). With a vanishing random-effect
  #     variance the marginal collapses onto the conditional sum.
  eta0 <- 0.1 + 0.3 * x
  y_exp <- sim_gpd_lcg(eta0, 0, 0.51)
  analytic <- sum(eta0 + y_exp * exp(-eta0))
  expect_equal(nll("gpd", c(0), y_use=y_exp, eta_use=eta0, cov_use=1e-4), analytic, tolerance=5e-3)
})

  test_that("test negative log-likelihood metric of the GPBoost algorithm for the gpd likelihood ", {

    sim_rand_unif <- sim_rand_unif_egpd
    # The "test_neg_log_likelihood" metric of the GPBoost algorithm on validation data, together with an independent
    # calculation: for every validation point, the integral of a reference density (written with base R functions) over
    # the latent predictive distribution of the first predictor, given the tree-ensemble values of the other predictors.
    # Further arguments are passed to GPModel()
    validation_test_nll <- function(likelihood, y, x, group, log_dens, additional_likelihood_data = NULL, nrounds = 5, ...) {
      tr <- seq(1, length(y), by = 2)
      va <- seq(2, length(y), by = 2)
      dtrain <- gpb.Dataset(data = x[tr, , drop = FALSE], label = y[tr])
      dvalid <- gpb.Dataset.create.valid(dtrain, data = x[va, , drop = FALSE], label = y[va])
      gp_model <- GPModel(group_data = group[tr], likelihood = likelihood,
                          additional_likelihood_data = if (is.null(additional_likelihood_data)) NULL else additional_likelihood_data[tr], ...)
      gp_model$set_optim_params(params = list(optimizer_cov = "lbfgs", maxit = 300, init_coef_aux_pars_from_iid_model = FALSE))
      gp_model$set_prediction_data(group_data_pred = group[va])
      bst <- gpb.train(data = dtrain, gp_model = gp_model, nrounds = nrounds, learning_rate = 0.1, max_depth = 2, min_data_in_leaf = 5,
                       valids = list(valid = dvalid), verbose = 0, deterministic = TRUE)
      metric <- unlist(bst$record_evals$valid$test_neg_log_likelihood$eval)[nrounds]
      pred <- predict(bst, data = x[va, , drop = FALSE], group_data_pred = group[va], predict_var = TRUE, pred_latent = TRUE, num_iteration = nrounds)
      raw <- predict(bst, data = x[va, , drop = FALSE], ignore_gp_model = TRUE, pred_latent = TRUE, num_iteration = nrounds)
      num_blocks <- length(raw) / length(va)
      extra <- if (num_blocks > 1) matrix(sapply(2:num_blocks, function(k) raw[(seq_along(va) - 1) * num_blocks + k]), nrow = length(va)) else matrix(0, length(va), 1)
      mean_eta <- pred$fixed_effect + pred$random_effect_mean
      sd_eta <- sqrt(pred$random_effect_cov)
      aux <- gp_model$get_aux_pars()
      reference <- mean(sapply(seq_along(va), function(i) {
        integrand <- function(e) exp(log_dens(y[va][i], e, extra[i, ], aux)) * dnorm(e, mean_eta[i], sd_eta[i])
        -log(integrate(integrand, mean_eta[i] - 12 * sd_eta[i], mean_eta[i] + 12 * sd_eta[i], rel.tol = 1e-10)$value)
      }))
      c(metric = unname(metric), reference = reference)
    }
    n_v <- 200
    group_v <- rep(1:20, each = 10)
    x_v <- matrix(sim_rand_unif(n_v, 0.61), ncol = 1)
    eta_v <- 0.2 + 0.6 * x_v[, 1] + 0.4 * qnorm(sim_rand_unif(20, 0.27))[group_v]
    u1_v <- sim_rand_unif(n_v, 0.44)
    u2_v <- sim_rand_unif(n_v, 0.83)
    zeta_v <- -0.5 + 1.2 * x_v[, 1]
    zeta2_v <- 0.3 + 0.8 * x_v[, 1]
    # Reference log-densities, vectorized in the first predictor e (z: values of the other predictors, a: auxiliary parameters)
    cases <- list(
      gpd = list(y = exp(eta_v) / 0.2 * ((1 - u2_v)^(-0.2) - 1),
        log_dens = function(y, e, z, a) ifelse(1 + a[1] * y / exp(e) > 0,
            -e - (1 / a[1] + 1) * log(pmax(1 + a[1] * y / exp(e), 1e-300)), -Inf),
        tol_reference = 1e-5))
    expected <- c(gpd = 1.83784513)
    for (lik in names(cases)) {
      res <- validation_test_nll(lik, cases[[lik]]$y, x_v, group_v, cases[[lik]]$log_dens)
      expect_lt(abs(res[["metric"]] - res[["reference"]]), cases[[lik]]$tol_reference)
      expect_lt(abs(res[["metric"]] - expected[[lik]]), 1e-3)
    }
  })

  test_that("test negative log-likelihood metric of the gpd likelihood with a bounded support ", {

    sim_rand_unif <- sim_rand_unif_egpd
    # With a negative shape, the support of the GPD ends at exp(eta) / (-shape). The validation points belong to new
    # groups, and their responses are chosen such that the predictive mean of the latent variable lies beyond this
    # endpoint for many of them, while a part of the predictive distribution lies inside the support. The density is
    # then zero at the predictive mean, which is where the adaptive Gauss-Hermite quadrature would otherwise center
    # its nodes. The shape and the variance are fixed, and the training responses lie well inside the support
    shape <- -0.2
    n <- 100
    group_tr <- rep(1:10, each = 10)
    group_va <- rep(11:20, each = 10)
    x_tr <- matrix(sim_rand_unif(n, 0.61), ncol = 1)
    x_va <- matrix(sim_rand_unif(n, 0.37), ncol = 1)
    eta_tr <- 0.2 + 0.6 * x_tr[, 1] + 0.1 * qnorm(sim_rand_unif(10, 0.27))[group_tr]
    y_tr <- exp(eta_tr) / shape * ((1 - 0.8 * sim_rand_unif(n, 0.83))^(-shape) - 1)
    y_va <- exp(0.2 + 0.6 * x_va[, 1]) / (-shape) * (0.3 + 1.4 * sim_rand_unif(n, 0.44))
    dtrain <- gpb.Dataset(data = x_tr, label = y_tr)
    dvalid <- gpb.Dataset.create.valid(dtrain, data = x_va, label = y_va)
    gp_model <- GPModel(group_data = group_tr, likelihood = "gpd")
    gp_model$set_optim_params(params = list(init_cov_pars = 0.25, init_aux_pars = shape, estimate_aux_pars = FALSE))
    gp_model$set_prediction_data(group_data_pred = group_va)
    nrounds <- 5
    bst <- gpb.train(data = dtrain, gp_model = gp_model, nrounds = nrounds, learning_rate = 0.1, max_depth = 2,
                     min_data_in_leaf = 5, valids = list(valid = dvalid), verbose = 0,
                     train_gp_model_cov_pars = FALSE, deterministic = TRUE)
    metric <- unlist(bst$record_evals$valid$test_neg_log_likelihood$eval)
    expect_true(all(is.finite(metric)))
    pred <- predict(bst, data = x_va, group_data_pred = group_va, predict_var = TRUE, pred_latent = TRUE,
                    num_iteration = nrounds)
    mean_eta <- pred$fixed_effect + pred$random_effect_mean
    sd_eta <- sqrt(pred$random_effect_cov)
    outside <- 1 + shape * y_va / exp(mean_eta) <= 0
    expect_gt(sum(outside), 0)
    expect_lt(sum(outside), n)
    log_dens <- function(y, e) ifelse(1 + shape * y / exp(e) > 0,
                                      -e - (1 / shape + 1) * log(pmax(1 + shape * y / exp(e), 1e-300)), -Inf)
    reference <- mean(sapply(seq_len(n), function(i) {
      integrand <- function(e) exp(log_dens(y_va[i], e)) * dnorm(e, mean_eta[i], sd_eta[i])
      -log(integrate(integrand, mean_eta[i] - 12 * sd_eta[i], mean_eta[i] + 12 * sd_eta[i], rel.tol = 1e-10)$value)
    }))
    expect_lt(abs(metric[nrounds] - reference), 1e-4)
    expect_lt(abs(metric[nrounds] - 7.14640167), 1e-3)
  })

}
