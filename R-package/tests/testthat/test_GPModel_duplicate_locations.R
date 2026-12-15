context("GPModel_duplicate_locations")

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){

  # Tests with duplicate locations (several observations at the same coordinates) for every neighbor search of the Vecchia
  # and VIF approximations, every selection of inducing points, and every covariance function. Duplicate locations give
  # exact ties in the neighbor searches, zero distances, and a singular covariance matrix of the latent process at the
  # observations. Most comparisons are with the model without an approximation, which the Vecchia and VIF approximations
  # equal when all previous points are neighbors
  TOLERANCE_EXACT <- 1e-6

  # Function that simulates uniform random variables
  sim_rand_unif <- function(n, init_c=0.1){
    mod_lcg <- 2^32 # modulus for linear congruential generator (random0 used)
    sim <- rep(NA, n)
    sim[1] <- floor(init_c * mod_lcg)
    for(i in 2:n) sim[i] <- (22695477 * sim[i-1] + 1) %% mod_lcg
    return(sim / mod_lcg)
  }

  # 40 unique locations with 63 observations in a random order. One location has ten observations, more than the number of
  # neighbors in the tests with few neighbors
  n_unique <- 40
  num_obs_per_location <- c(10, 4, 4, 3, 3, 2, 2, 2, 2, rep(1, 31))
  ind_location <- rep(1:n_unique, num_obs_per_location)
  ind_location <- ind_location[order(sim_rand_unif(n = length(ind_location), init_c = 0.77))]
  n <- length(ind_location)
  locations <- matrix(sim_rand_unif(n = 2 * n_unique, init_c = 0.13), ncol = 2)
  locations_new <- matrix(sim_rand_unif(n = 6, init_c = 0.91), ncol = 2)
  # Unique coordinates for the different types of covariance functions: two-dimensional; the same with 19 additional zero
  # coordinates, for which the Euclidean neighbors are searched with the algorithm of Ra and Kim instead of a k-d tree
  # (more than 20 coordinates) and the distances are the same; space-time with ten locations at four times; and
  # multi-fidelity with both fidelity levels at 20 locations
  coords_unique <- list(
    "2d" = locations,
    "21d" = cbind(locations, matrix(0, n_unique, 19)),
    "space_time" = cbind(rep(1:4, each = 10) / 4, locations[rep(1:10, 4), ]),
    "multifidelity" = cbind(locations[rep(1:20, 2), ], rep(0:1, each = 20))
  )
  coords_unique_new <- list(
    "2d" = locations_new,
    "21d" = cbind(locations_new, matrix(0, 3, 19)),
    "space_time" = cbind(c(0.5, 1.25, 0.75), locations_new),
    "multifidelity" = cbind(locations_new, c(1, 0, 1))
  )
  # The prediction points are duplicates of training locations, including the one with ten observations, and new
  # locations, one of which appears twice
  get_coords <- function(type) {
    list(coords = coords_unique[[type]][ind_location, ],
         coords_pred = rbind(coords_unique[[type]][c(1, 1, 2, 5, 40), ], coords_unique_new[[type]][c(1, 1, 2, 3), ]))
  }
  b_unique <- qnorm(sim_rand_unif(n = n_unique, init_c = 0.42))
  y_gauss <- 0.7 * b_unique[ind_location] + 0.3 * qnorm(sim_rand_unif(n = n, init_c = 0.31))
  y_bin <- as.numeric(sim_rand_unif(n = n, init_c = 0.57) < pnorm(b_unique[ind_location]))
  nugget <- 0.1

  # Covariance functions and neighbor searches of the Vecchia approximation. The neighbors are the nearest ones in Euclidean
  # distance (k-d tree for at most 20 coordinates, Ra and Kim otherwise), the nearest ones in the coordinates scaled by the
  # range parameters (ARD and 'matern_space_time'), or the ones with the largest correlations (the Gneiting covariance
  # functions and 'ar1_mf_' by default, and 'vecchia_correlation_based'). The correlation-based neighbors are found with a
  # k-d tree for the Gneiting covariance functions and 'ar1_mf_' with an isotropic base covariance and with brute force
  # otherwise, e.g., for 'ar1_mf_' with a Gneiting base covariance. For isotropic
  # covariance functions, 'vecchia_correlation_based' selects the nearest neighbors in Euclidean distance. The latent
  # process of the 'linear' covariance function has rank two (the number of coordinates), and most of its conditional
  # variances in the Vecchia approximation are zero. The approximations of the latent process are then less accurate
  # numerically
  wendland_args <- list(cov_fct_taper_range = 0.5, cov_fct_taper_shape = 1)
  gneiting_pars <- c(1, 2, 5, 0.5, 1.5, 0.5, 0.5)
  # gamma = 0.7 in place of nu
  gneiting_powered_exponential_pars <- replace(gneiting_pars, 5, 0.7)
  vecchia_settings <- list(
    list(cov_function = "exponential", coords = "2d", cov_pars = c(1, 0.2)),
    list(cov_function = "exponential", coords = "21d", cov_pars = c(1, 0.2)),
    list(cov_function = "matern", coords = "2d", cov_pars = c(1, 0.2), args = list(cov_fct_shape = 1.5)),
    list(cov_function = "matern", coords = "2d", cov_pars = c(1, 0.2), args = list(cov_fct_shape = 1.2)),
    list(cov_function = "matern_estimate_shape", coords = "2d", cov_pars = c(1, 0.2, 1.2)),
    list(cov_function = "gaussian", coords = "2d", cov_pars = c(1, 0.2)),
    list(cov_function = "powered_exponential", coords = "2d", cov_pars = c(1, 0.2), args = list(cov_fct_shape = 1.3)),
    list(cov_function = "wendland", coords = "2d", cov_pars = 1, args = wendland_args),
    list(cov_function = "linear", coords = "2d", cov_pars = 1, tolerance = 1e-3),
    list(cov_function = "hurst", coords = "2d", cov_pars = c(1, 0.6)),
    list(cov_function = "hurst", coords = "2d", cov_pars = c(1, 1.4), args = list(cov_fct_order = 2)),
    list(cov_function = "hurst_ard", coords = "2d", cov_pars = c(1, 0.7, 0.6)),
    list(cov_function = "matern_ard", coords = "2d", cov_pars = c(1, 0.2, 0.3), args = list(cov_fct_shape = 1.5)),
    list(cov_function = "matern_ard", coords = "21d", cov_pars = c(1, 0.2, 0.3, rep(1, 19)),
         args = list(cov_fct_shape = 1.5)),
    list(cov_function = "gaussian_ard", coords = "2d", cov_pars = c(1, 0.2, 0.3)),
    list(cov_function = "matern_ard_estimate_shape", coords = "2d", cov_pars = c(1, 0.2, 0.3, 1.2)),
    list(cov_function = "matern_space_time", coords = "space_time", cov_pars = c(1, 0.5, 0.2),
         args = list(cov_fct_shape = 1.5)),
    list(cov_function = "matern_space_time_estimate_shape", coords = "space_time", cov_pars = c(1, 0.5, 0.2, 1.2)),
    list(cov_function = "space_time_gneiting", coords = "space_time", cov_pars = gneiting_pars),
    list(cov_function = "space_time_gneiting", coords = "space_time", cov_pars = gneiting_pars,
         gp_approx = "vecchia_euclidean"),
    list(cov_function = "space_time_gneiting_powered_exponential", coords = "space_time",
         cov_pars = gneiting_powered_exponential_pars),
    list(cov_function = "space_time_gneiting_powered_exponential", coords = "space_time",
         cov_pars = gneiting_powered_exponential_pars, gp_approx = "vecchia_euclidean"),
    list(cov_function = "ar1_mf_exponential", coords = "multifidelity", cov_pars = c(1, 0.2, 0.5, 0.3, 0.8)),
    list(cov_function = "ar1_mf_exponential", coords = "multifidelity", cov_pars = c(1, 0.2, 0.5, 0.3, 0.8),
         gp_approx = "vecchia_euclidean"),
    list(cov_function = "ar1_mf_matern_ard", coords = "multifidelity", cov_pars = c(1, 0.2, 0.3, 0.5, 0.3, 0.2, 0.8),
         args = list(cov_fct_shape = 1.5)),
    list(cov_function = "ar1_mf_hurst", coords = "multifidelity", cov_pars = c(1, 0.6, 0.5, 0.4, 0.8)),
    # the first coordinate is the time
    list(cov_function = "ar1_mf_space_time_gneiting_powered_exponential", coords = "multifidelity",
         cov_pars = c(gneiting_powered_exponential_pars, replace(gneiting_powered_exponential_pars, 1, 0.5), 0.8)),
    list(cov_function = "exponential", coords = "2d", cov_pars = c(1, 0.2), gp_approx = "vecchia_correlation_based"),
    list(cov_function = "wendland", coords = "2d", cov_pars = 1, args = wendland_args,
         gp_approx = "vecchia_correlation_based"),
    list(cov_function = "linear", coords = "2d", cov_pars = 1, gp_approx = "vecchia_correlation_based", tolerance = 1e-3),
    list(cov_function = "hurst", coords = "2d", cov_pars = c(1, 0.6), gp_approx = "vecchia_correlation_based"),
    list(cov_function = "hurst_ard", coords = "2d", cov_pars = c(1, 0.7, 0.6), gp_approx = "vecchia_correlation_based")
  )
  # Every setting is used with a Gaussian likelihood, with a Vecchia approximation of the latent process for a Gaussian
  # likelihood ('vecchia_latent'), and with a non-Gaussian likelihood. For the latter two, the Vecchia approximation is
  # applied to the unique locations
  vecchia_variants <- c("gaussian", "vecchia_latent", "bernoulli_probit")

  # Arguments of 'GPModel' and parameters of a setting and a variant
  vecchia_model <- function(setting, variant) {
    gp_approx <- if (is.null(setting$gp_approx)) "vecchia" else setting$gp_approx
    likelihood <- if (variant == "bernoulli_probit") "bernoulli_probit" else "gaussian"
    cov_pars <- if (variant == "gaussian") c(nugget, setting$cov_pars) else setting$cov_pars
    if (variant == "vecchia_latent") {
      if (gp_approx != "vecchia") {
        return(NULL)
      }
      gp_approx <- "vecchia_latent"
    }
    dat <- get_coords(setting$coords)
    args <- c(list(gp_coords = dat$coords, cov_function = setting$cov_function, likelihood = likelihood), setting$args)
    pred_types <- c("order_obs_first_cond_obs_only", "latent_order_obs_first_cond_obs_only", "order_obs_first_cond_all",
                    "latent_order_obs_first_cond_all")
    if (variant == "gaussian") {
      pred_types <- c(pred_types, "order_pred_first")
    }
    list(args = args, gp_approx = gp_approx, coords_pred = dat$coords_pred, cov_pars = cov_pars,
         y = if (likelihood == "gaussian") y_gauss else y_bin, pred_types = pred_types,
         tolerance = if (is.null(setting$tolerance)) TOLERANCE_EXACT else setting$tolerance,
         label = paste(setting$cov_function, setting$coords, gp_approx, likelihood))
  }
  # The error variance of 'vecchia_latent' is an auxiliary parameter, and the predictions use the one passed last
  vecchia_nll <- function(gp_model, model) {
    if (model$gp_approx == "vecchia_latent") {
      gp_model$neg_log_likelihood(cov_pars = model$cov_pars, y = model$y, aux_pars = nugget)
    } else {
      gp_model$neg_log_likelihood(cov_pars = model$cov_pars, y = model$y)
    }
  }

  test_that("Vecchia approximations with duplicate locations are exact with all previous points as neighbors ", {
    for (setting in vecchia_settings) {
      for (variant in vecchia_variants) {
        model <- vecchia_model(setting, variant)
        if (is.null(model)) next
        cov_pars_exact <- if (variant == "vecchia_latent") c(nugget, model$cov_pars) else model$cov_pars
        capture.output( gp_model_exact <- do.call(GPModel, model$args), file='NUL')
        nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = cov_pars_exact, y = model$y)
        pred_exact <- predict(gp_model_exact, y = model$y, gp_coords_pred = model$coords_pred, cov_pars = cov_pars_exact,
                              predict_cov_mat = TRUE, predict_response = FALSE)
        num_neighbors <- if (variant == "gaussian") n - 1 else n_unique - 1
        args <- c(model$args, list(gp_approx = model$gp_approx, num_neighbors = num_neighbors, vecchia_ordering = "none",
                                   matrix_inversion_method = "cholesky"))
        capture.output( gp_model <- do.call(GPModel, args), file='NUL')
        expect_lt(abs(vecchia_nll(gp_model, model) - nll_exact), model$tolerance, label = model$label)
        for (pred_type in model$pred_types) {
          # more neighbors than previous points, which reduces the number of neighbors with a message
          gp_model$set_prediction_data(vecchia_pred_type = pred_type, num_neighbors_pred = n + nrow(model$coords_pred))
          capture.output( pred <- predict(gp_model, y = model$y, gp_coords_pred = model$coords_pred,
                                          cov_pars = model$cov_pars, predict_cov_mat = TRUE, predict_response = FALSE),
                          file='NUL')
          capture.output( pred_var <- predict(gp_model, y = model$y, gp_coords_pred = model$coords_pred,
                                              cov_pars = model$cov_pars, predict_var = TRUE, predict_response = FALSE),
                          file='NUL')
          label <- paste(model$label, pred_type)
          expect_lt(max(abs(pred$mu - pred_exact$mu)), model$tolerance, label = label)
          expect_lt(max(abs(pred_var$var - diag(pred_exact$cov))), model$tolerance, label = label)
          if (grepl("cond_obs_only", pred_type)) {
            # With neighbors among the observed points only, the prediction points are conditionally independent given the
            # observed points, and only the predictive variances are exact
            expect_lt(max(abs(diag(pred$cov) - diag(pred_exact$cov))), model$tolerance, label = label)
          } else {
            expect_lt(max(abs(pred$cov - pred_exact$cov)), model$tolerance, label = label)
          }
        }
      }
    }
  })

  test_that("Vecchia approximations with more observations at a location than neighbors ", {
    # The neighbor searches have exact ties, and some points have only neighbors at their own location. The k-d tree
    # (two coordinates) and the algorithm of Ra and Kim (21 coordinates) find the same neighbors
    num_neighbors <- 5
    results_2d_21d <- list()
    for (setting in vecchia_settings) {
      for (variant in vecchia_variants) {
        model <- vecchia_model(setting, variant)
        if (is.null(model)) next
        args <- c(model$args, list(gp_approx = model$gp_approx, num_neighbors = num_neighbors, vecchia_ordering = "none",
                                   matrix_inversion_method = "cholesky"))
        capture.output( gp_model <- do.call(GPModel, args), file='NUL')
        nll <- vecchia_nll(gp_model, model)
        expect_true(is.finite(nll), label = model$label)
        pred_values <- NULL
        for (pred_type in model$pred_types) {
          gp_model$set_prediction_data(vecchia_pred_type = pred_type, num_neighbors_pred = num_neighbors)
          pred <- predict(gp_model, y = model$y, gp_coords_pred = model$coords_pred, cov_pars = model$cov_pars,
                          predict_cov_mat = TRUE, predict_response = FALSE)
          pred_var <- predict(gp_model, y = model$y, gp_coords_pred = model$coords_pred, cov_pars = model$cov_pars,
                              predict_var = TRUE, predict_response = FALSE)
          label <- paste(model$label, pred_type)
          expect_true(all(is.finite(pred$mu)) && all(is.finite(pred$cov)), label = label)
          if (pred_type == "order_pred_first") {
            # The Vecchia approximation is applied to the response, and the latent variance is the variance of the response
            # minus the error variance. With few neighbors, it is negative for the prediction points at the location with
            # ten observations
            expect_gt(min(pred_var$var + nugget), 0, label = label)
          } else {
            expect_gt(min(pred_var$var), 0, label = label)
          }
          expect_lt(max(abs(pred_var$var - diag(pred$cov))), TOLERANCE_EXACT, label = label)
          pred_values <- c(pred_values, pred$mu, pred_var$var)
        }
        params <- list(optimizer_cov = "lbfgs", maxit = 10, init_cov_pars = model$cov_pars)
        if (variant == "vecchia_latent") {
          params$init_aux_pars <- nugget
        }
        capture.output( gp_model_fit <- do.call(fitGPModel, c(args, list(y = model$y, params = params))), file='NUL')
        expect_true(all(is.finite(gp_model_fit$get_cov_pars())), label = model$label)
        expect_true(is.finite(gp_model_fit$get_current_neg_log_likelihood()), label = model$label)
        if (setting$coords %in% c("2d", "21d")) {
          key <- paste(setting$cov_function, model$gp_approx, variant)
          results_2d_21d[[key]][[setting$coords]] <- c(nll, pred_values)
        }
      }
    }
    num_compared <- 0
    for (key in names(results_2d_21d)) {
      if (length(results_2d_21d[[key]]) == 2) {
        expect_lt(max(abs(results_2d_21d[[key]][["2d"]] - results_2d_21d[[key]][["21d"]])), 1e-10, label = key)
        num_compared <- num_compared + 1
      }
    }
    expect_equal(num_compared, 6)
  })

  test_that("Gradients of Vecchia approximations with duplicate locations ", {
    # Derivatives at the distance zero between observations at the same location were NaN for some covariance functions.
    # One gradient descent step from the same parameters gives the same parameters as for the model without an
    # approximation if all previous points are neighbors. This does not hold for 'vecchia_latent', whose error variance
    # is an auxiliary parameter and not a covariance parameter, which is estimated in a different way
    for (setting in vecchia_settings) {
      for (variant in c("gaussian", "bernoulli_probit")) {
        model <- vecchia_model(setting, variant)
        params <- list(optimizer_cov = "gradient_descent", use_nesterov_acc = FALSE, lr_cov = 0.01, maxit = 1,
                       init_cov_pars = model$cov_pars, init_coef_aux_pars_from_iid_model = FALSE)
        capture.output( gp_model_exact <- do.call(fitGPModel, c(model$args, list(y = model$y, params = params))), file='NUL')
        num_neighbors <- if (variant == "gaussian") n - 1 else n_unique - 1
        args <- c(model$args, list(gp_approx = model$gp_approx, num_neighbors = num_neighbors, vecchia_ordering = "none",
                                   matrix_inversion_method = "cholesky"))
        capture.output( gp_model <- do.call(fitGPModel, c(args, list(y = model$y, params = params))), file='NUL')
        expect_lt(max(abs(gp_model$get_cov_pars() - gp_model_exact$get_cov_pars())), model$tolerance, label = model$label)
      }
    }
  })

  test_that("Vecchia approximations of Markov processes with duplicate locations are exact for any number of neighbors ", {
    # In one dimension, the latent processes of the exponential covariance and of the 'hurst' covariance with H = 0.5
    # (Brownian motion) are Markov processes. The unique locations are ordered as they first appear in the data. If they
    # are sorted, the previous location that is nearest and that has the largest correlation is the predecessor, and the
    # Vecchia approximation of the latent process is exact for any number of neighbors. The neighbors of every location
    # are searched, with a k-d tree, with the algorithm of Ra and Kim (21 coordinates), or with brute force ('hurst' with
    # correlation-based neighbors)
    x_unique <- sort(0.05 + sim_rand_unif(n = n_unique, init_c = 0.29))
    ind_duplicates <- rep(1:n_unique, num_obs_per_location - 1)
    ind_x <- c(1:n_unique, ind_duplicates[order(sim_rand_unif(n = length(ind_duplicates), init_c = 0.66))])
    for (cov_function in c("exponential", "hurst")) {
      cov_pars <- if (cov_function == "exponential") c(1, 0.2) else c(1, 0.5)
      for (num_zero_coords in c(0, 20)) {
        coords_x <- cbind(x_unique[ind_x], matrix(0, n, num_zero_coords))
        for (variant in c("vecchia_latent", "bernoulli_probit")) {
          if (variant == "vecchia_latent") {
            likelihood <- "gaussian"
            capture.output( gp_model_exact <- GPModel(gp_coords = coords_x, cov_function = cov_function), file='NUL')
            nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = c(nugget, cov_pars), y = y_gauss)
            gp_approxs <- "vecchia_latent"
          } else {
            likelihood <- "bernoulli_probit"
            capture.output( gp_model_exact <- GPModel(gp_coords = coords_x, cov_function = cov_function,
                                                      likelihood = likelihood), file='NUL')
            nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = cov_pars, y = y_bin)
            gp_approxs <- c("vecchia", "vecchia_correlation_based")
          }
          for (gp_approx in gp_approxs) {
            for (num_neighbors in c(1, 3)) {
              capture.output( gp_model <- GPModel(gp_coords = coords_x, cov_function = cov_function, likelihood = likelihood,
                                                  gp_approx = gp_approx, num_neighbors = num_neighbors,
                                                  vecchia_ordering = "none", matrix_inversion_method = "cholesky"), file='NUL')
              if (variant == "vecchia_latent") {
                nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_gauss, aux_pars = nugget)
              } else {
                nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_bin)
              }
              label <- paste(cov_function, ncol(coords_x), gp_approx, num_neighbors)
              expect_lt(abs(nll - nll_exact), TOLERANCE_EXACT, label = label)
            }
          }
        }
      }
    }
  })

  test_that("VIF approximations with duplicate locations ", {
    # Euclidean and residual-correlation-based neighbors and every selection of inducing points. With all previous points
    # as neighbors, the VIF approximation is exact
    vif_settings <- list(
      list(cov_function = "exponential", coords = "2d", cov_pars = c(1, 0.2),
           ind_points_selection = c("kmeans++", "cover_tree", "random")),
      list(cov_function = "matern_ard", coords = "2d", cov_pars = c(1, 0.2, 0.3), args = list(cov_fct_shape = 1.5),
           ind_points_selection = c("kmeans++", "cover_tree", "random")),
      list(cov_function = "matern", coords = "2d", cov_pars = c(1, 0.2), args = list(cov_fct_shape = 1.2),
           ind_points_selection = "kmeans++"),
      list(cov_function = "hurst", coords = "2d", cov_pars = c(1, 0.6), ind_points_selection = "kmeans++"),
      list(cov_function = "space_time_gneiting", coords = "space_time", cov_pars = gneiting_pars,
           ind_points_selection = "space_time_kmeans++"),
      list(cov_function = "space_time_gneiting_powered_exponential", coords = "space_time",
           cov_pars = gneiting_powered_exponential_pars, ind_points_selection = "space_time_kmeans++")
    )
    pred_types <- c("order_obs_first_cond_obs_only", "order_obs_first_cond_all")
    for (setting in vif_settings) {
      dat <- get_coords(setting$coords)
      cov_pars <- c(nugget, setting$cov_pars)
      args_exact <- c(list(gp_coords = dat$coords, cov_function = setting$cov_function), setting$args)
      capture.output( gp_model_exact <- do.call(GPModel, args_exact), file='NUL')
      nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = cov_pars, y = y_gauss)
      pred_exact <- predict(gp_model_exact, y = y_gauss, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                            predict_cov_mat = TRUE, predict_response = FALSE)
      for (ind_points_selection in setting$ind_points_selection) {
        for (gp_approx in c("full_scale_vecchia", "full_scale_vecchia_correlation_based")) {
          for (all_neighbors in c(TRUE, FALSE)) {
            num_neighbors <- if (all_neighbors) n - 1 else 5
            num_neighbors_pred <- if (all_neighbors) n + nrow(dat$coords_pred) else 5
            label <- paste(setting$cov_function, ind_points_selection, gp_approx, num_neighbors)
            args <- c(args_exact, list(gp_approx = gp_approx, num_ind_points = 10,
                                       ind_points_selection = ind_points_selection, num_neighbors = num_neighbors,
                                       vecchia_ordering = "none"))
            capture.output( gp_model <- do.call(GPModel, args), file='NUL')
            nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_gauss)
            if (all_neighbors) {
              expect_lt(abs(nll - nll_exact), TOLERANCE_EXACT, label = label)
            } else {
              expect_true(is.finite(nll), label = label)
            }
            for (pred_type in pred_types) {
              gp_model$set_prediction_data(vecchia_pred_type = pred_type, num_neighbors_pred = num_neighbors_pred)
              capture.output( pred <- predict(gp_model, y = y_gauss, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                                              predict_cov_mat = TRUE, predict_response = FALSE), file='NUL')
              capture.output( pred_var <- predict(gp_model, y = y_gauss, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                                                  predict_var = TRUE, predict_response = FALSE), file='NUL')
              label_pred <- paste(label, pred_type)
              if (all_neighbors) {
                expect_lt(max(abs(pred$mu - pred_exact$mu)), TOLERANCE_EXACT, label = label_pred)
                expect_lt(max(abs(pred_var$var - diag(pred_exact$cov))), TOLERANCE_EXACT, label = label_pred)
                expect_lt(max(abs(diag(pred$cov) - diag(pred_exact$cov))), TOLERANCE_EXACT, label = label_pred)
              } else {
                expect_true(all(is.finite(pred$mu)) && all(is.finite(pred$cov)), label = label_pred)
                expect_gt(min(pred_var$var), 0, label = label_pred)
              }
            }
            params <- list(optimizer_cov = "lbfgs", maxit = 10, init_cov_pars = cov_pars)
            capture.output( gp_model_fit <- do.call(fitGPModel, c(args, list(y = y_gauss, params = params))), file='NUL')
            expect_true(all(is.finite(gp_model_fit$get_cov_pars())), label = label)
          }
        }
      }
    }
  })

  test_that("FITC approximations with duplicate locations ", {
    # With inducing points at all unique locations, the FITC approximation is exact up to the jitter that is added to the
    # covariance matrix of the inducing points. For a Gaussian likelihood and duplicate locations, the FITC approximation
    # is calculated as a full-scale tapering approximation with a tiny taper range
    fitc_settings <- list(
      list(cov_function = "exponential", coords = "2d", cov_pars = c(1, 0.2),
           ind_points_selection = c("kmeans++", "cover_tree", "random")),
      list(cov_function = "matern_ard", coords = "2d", cov_pars = c(1, 0.2, 0.3), args = list(cov_fct_shape = 1.5),
           ind_points_selection = c("kmeans++", "cover_tree", "random")),
      list(cov_function = "hurst", coords = "2d", cov_pars = c(1, 0.6), ind_points_selection = "kmeans++"),
      list(cov_function = "space_time_gneiting", coords = "space_time", cov_pars = gneiting_pars,
           ind_points_selection = "space_time_kmeans++"),
      list(cov_function = "space_time_gneiting_powered_exponential", coords = "space_time",
           cov_pars = gneiting_powered_exponential_pars, ind_points_selection = "space_time_kmeans++")
    )
    for (setting in fitc_settings) {
      dat <- get_coords(setting$coords)
      for (likelihood in c("gaussian", "bernoulli_probit")) {
        y <- if (likelihood == "gaussian") y_gauss else y_bin
        cov_pars <- if (likelihood == "gaussian") c(nugget, setting$cov_pars) else setting$cov_pars
        args_exact <- c(list(gp_coords = dat$coords, cov_function = setting$cov_function, likelihood = likelihood),
                        setting$args)
        capture.output( gp_model_exact <- do.call(GPModel, args_exact), file='NUL')
        nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = cov_pars, y = y)
        pred_exact <- predict(gp_model_exact, y = y, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                              predict_var = TRUE, predict_response = FALSE)
        for (ind_points_selection in setting$ind_points_selection) {
          num_ind_points_all <- c(10, if (ind_points_selection %in% c("kmeans++", "random")) n_unique)
          for (num_ind_points in num_ind_points_all) {
            label <- paste(setting$cov_function, likelihood, ind_points_selection, num_ind_points)
            args <- c(args_exact, list(gp_approx = "fitc", num_ind_points = num_ind_points,
                                       ind_points_selection = ind_points_selection, matrix_inversion_method = "cholesky"))
            capture.output( gp_model <- do.call(GPModel, args), file='NUL')
            nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y)
            pred <- predict(gp_model, y = y, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                            predict_var = TRUE, predict_response = FALSE)
            if (num_ind_points == n_unique) {
              expect_lt(abs(nll - nll_exact), 1e-4, label = label)
              expect_lt(max(abs(pred$mu - pred_exact$mu)), 1e-4, label = label)
              expect_lt(max(abs(pred$var - pred_exact$var)), 1e-4, label = label)
            } else {
              expect_true(is.finite(nll), label = label)
              expect_true(all(is.finite(pred$mu)), label = label)
              expect_gt(min(pred$var), 0, label = label)
            }
            params <- list(optimizer_cov = "lbfgs", maxit = 10, init_cov_pars = cov_pars)
            capture.output( gp_model_fit <- do.call(fitGPModel, c(args, list(y = y, params = params))), file='NUL')
            expect_true(all(is.finite(gp_model_fit$get_cov_pars())), label = label)
          }
        }
      }
    }
  })

  test_that("FITC approximations with duplicate locations in one of several clusters ", {
    # The full-scale tapering approximation with a tiny taper range that replaces the FITC approximation for a Gaussian
    # likelihood and duplicate locations is used for all clusters, also for those without duplicate locations, and the
    # taper range given by the user is not used. A cluster that is constructed before the replacement had no residual
    # component of the full-scale tapering approximation, and the calculations crashed
    cov_pars <- c(nugget, 1, 0.2)
    y_unique <- 0.7 * b_unique + 0.3 * qnorm(sim_rand_unif(n = n_unique, init_c = 0.66))
    # Prediction points in both clusters and in a new cluster
    coords_pred <- rbind(locations[c(1, 5), ], locations_new)
    cluster_ids_pred <- c(1, 2, 1, 3, 3)
    for (cluster_with_duplicates in 1:2) {
      label <- paste("duplicate locations in cluster", cluster_with_duplicates)
      if (cluster_with_duplicates == 1) {
        coords_cl <- rbind(locations[ind_location, ], locations)
        y_cl <- c(y_gauss, y_unique)
        cluster_ids_cl <- rep(1:2, c(n, n_unique))
      } else {
        coords_cl <- rbind(locations, locations[ind_location, ])
        y_cl <- c(y_unique, y_gauss)
        cluster_ids_cl <- rep(1:2, c(n_unique, n))
      }
      model_args <- list(cov_function = "exponential", num_ind_points = 10, ind_points_selection = "random",
                         matrix_inversion_method = "cholesky")
      nll_and_pred <- function(gp_approx, cov_fct_taper_range) {
        capture.output( gp_model <- do.call(GPModel, c(list(gp_coords = coords_cl, cluster_ids = cluster_ids_cl,
                                                            gp_approx = gp_approx,
                                                            cov_fct_taper_range = cov_fct_taper_range), model_args)),
                        file='NUL')
        list(nll = gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_cl),
             pred = predict(gp_model, y = y_cl, gp_coords_pred = coords_pred, cluster_ids_pred = cluster_ids_pred,
                            cov_pars = cov_pars, predict_var = TRUE))
      }
      res_fsa <- nll_and_pred("full_scale_tapering", 1e-8)
      for (cov_fct_taper_range in c(1e-8, 1)) {
        res <- nll_and_pred("fitc", cov_fct_taper_range)
        expect_lt(abs(res$nll - res_fsa$nll), TOLERANCE_EXACT, label = label)
        expect_lt(max(abs(res$pred$mu - res_fsa$pred$mu)), TOLERANCE_EXACT, label = label)
        expect_lt(max(abs(res$pred$var - res_fsa$pred$var)), TOLERANCE_EXACT, label = label)
      }
      # The same holds when the data of a model without duplicate locations is replaced by the data with duplicates
      capture.output( gp_model <- do.call(fitGPModel, c(list(gp_coords = rbind(locations, locations),
                                                             cluster_ids = rep(1:2, each = n_unique),
                                                             y = c(y_unique, y_unique), gp_approx = "fitc",
                                                             params = list(maxit = 0, init_cov_pars = cov_pars)),
                                                        model_args)), file='NUL')
      capture.output( gp_model$set_conditioning_data(y = y_cl, gp_coords = coords_cl, cluster_ids = cluster_ids_cl),
                      file='NUL')
      pred <- predict(gp_model, gp_coords_pred = coords_pred, cluster_ids_pred = cluster_ids_pred, predict_var = TRUE)
      expect_lt(max(abs(pred$mu - res_fsa$pred$mu)), TOLERANCE_EXACT, label = label)
      expect_lt(max(abs(pred$var - res_fsa$pred$var)), TOLERANCE_EXACT, label = label)
    }
  })

  test_that("Tapering and full-scale tapering approximations with duplicate locations ", {
    # The tapered covariance of duplicate locations is not zero although their distance is. A very large taper range
    # gives practically the model without an approximation
    dat <- get_coords("2d")
    for (likelihood in c("gaussian", "bernoulli_probit")) {
      y <- if (likelihood == "gaussian") y_gauss else y_bin
      cov_pars <- if (likelihood == "gaussian") c(nugget, 1, 0.2) else c(1, 0.2)
      capture.output( gp_model_exact <- GPModel(gp_coords = dat$coords, cov_function = "exponential", likelihood = likelihood),
                      file='NUL')
      nll_exact <- gp_model_exact$neg_log_likelihood(cov_pars = cov_pars, y = y)
      pred_exact <- predict(gp_model_exact, y = y, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                            predict_var = TRUE, predict_response = FALSE)
      gp_approxs <- if (likelihood == "gaussian") c("tapering", "full_scale_tapering") else "tapering"
      for (gp_approx in gp_approxs) {
        for (cov_fct_taper_range in c(1e6, 0.3)) {
          label <- paste(likelihood, gp_approx, cov_fct_taper_range)
          args <- list(gp_coords = dat$coords, cov_function = "exponential", likelihood = likelihood, gp_approx = gp_approx,
                       cov_fct_taper_range = cov_fct_taper_range, cov_fct_taper_shape = 0, matrix_inversion_method = "cholesky")
          if (gp_approx == "full_scale_tapering") {
            args$num_ind_points <- 10
          }
          capture.output( gp_model <- do.call(GPModel, args), file='NUL')
          nll <- gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y)
          pred <- predict(gp_model, y = y, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                          predict_var = TRUE, predict_response = FALSE)
          if (cov_fct_taper_range > 1) {
            expect_lt(abs(nll - nll_exact), 1e-4, label = label)
            expect_lt(max(abs(pred$mu - pred_exact$mu)), 1e-4, label = label)
            expect_lt(max(abs(pred$var - pred_exact$var)), 1e-4, label = label)
          } else {
            expect_true(is.finite(nll), label = label)
            expect_true(all(is.finite(pred$mu)), label = label)
            expect_gt(min(pred$var), 0, label = label)
          }
          params <- list(optimizer_cov = "lbfgs", maxit = 10, init_cov_pars = cov_pars)
          capture.output( gp_model_fit <- do.call(fitGPModel, c(args, list(y = y, params = params))), file='NUL')
          expect_true(all(is.finite(gp_model_fit$get_cov_pars())), label = label)
        }
      }
    }
  })

  test_that("Linear covariance function with duplicate locations and without an approximation ", {
    # Without an approximation, the coordinates of all data points are the matrix Z of a linear mixed effects model. For
    # duplicate locations, Z consisted of the unique coordinates, which gave wrong likelihoods and predictions, and a fit
    # with a non-Gaussian likelihood crashed
    dat <- get_coords("2d")
    cov_pars <- c(nugget, 1)
    Sigma <- cov_pars[1] * diag(n) + cov_pars[2] * dat$coords %*% t(dat$coords)
    nll_exact <- 0.5 * n * log(2 * pi) + 0.5 * determinant(Sigma)$modulus[1] + 0.5 * sum(y_gauss * solve(Sigma, y_gauss))
    cross_cov <- cov_pars[2] * dat$coords_pred %*% t(dat$coords)
    mu_exact <- as.vector(cross_cov %*% solve(Sigma, y_gauss))
    var_exact <- cov_pars[2] * rowSums(dat$coords_pred^2) - rowSums(cross_cov * t(solve(Sigma, t(cross_cov))))
    gp_model <- GPModel(gp_coords = dat$coords, cov_function = "linear")
    expect_lt(abs(gp_model$neg_log_likelihood(cov_pars = cov_pars, y = y_gauss) - nll_exact), TOLERANCE_EXACT)
    pred <- predict(gp_model, y = y_gauss, gp_coords_pred = dat$coords_pred, cov_pars = cov_pars,
                    predict_var = TRUE, predict_response = FALSE)
    expect_lt(max(abs(pred$mu - mu_exact)), TOLERANCE_EXACT)
    expect_lt(max(abs(pred$var - var_exact)), TOLERANCE_EXACT)
  })

}
