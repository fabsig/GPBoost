context("num_parallel_threads")

# This test is fast and platform-dependent and is thus not restricted to 'GPBOOST_ALL_TESTS'
test_that("the default number of threads is the number of physical performance cores", {

  num_threads_omp <- gpb.get.num.threads()
  # The number of threads is a property of the entire process and has to be restored even if an
  # expectation below fails
  on.exit(gpb.set.num.threads(num_threads_omp), add = TRUE)
  # A non-positive number of threads resets to the default number of threads
  gpb.set.num.threads(-1L)
  num_threads_default <- gpb.get.num.threads()
  gpb.set.num.threads(num_threads_omp)
  expect_gte(num_threads_default, 1L)
  # The default never exceeds a number of threads that is restricted by, e.g., 'OMP_NUM_THREADS'
  expect_lte(num_threads_default, num_threads_omp)

  if (Sys.getenv("OMP_NUM_THREADS") != "") {
    # An explicitly requested number of threads takes precedence over the topology of the CPU, but the
    # OpenMP runtime can still limit it, e.g. through the limit of the contention group
    expect_lte(num_threads_default, num_threads_omp)
    if (Sys.getenv("OMP_THREAD_LIMIT") == "") {
      expect_equal(num_threads_default, num_threads_omp)
    }
  } else {
    # Hyperthreads are not counted separately
    # Note: a default of one thread is correct on a machine with several physical cores if only one of them
    # is available, e.g., with OMP_PLACES={0} or a CPU quota of one CPU, so it cannot be excluded here.
    # The test below covers that OpenMP thread binding does not reduce the default
    num_physical_cores <- tryCatch(parallel::detectCores(logical = FALSE), error = function(e) NA_integer_)
    if (!is.na(num_physical_cores) && num_physical_cores >= 1L) {
      expect_lte(num_threads_default, num_physical_cores)
    }
    # On macOS, performance level 0 is the one of the fastest cores. The corresponding number of cores is
    # only available on CPUs that have cores of different speeds (i.e., on Apple silicon)
    if (Sys.info()[["sysname"]] == "Darwin") {
      num_performance_cores <- tryCatch(
        as.integer(system2("sysctl", c("-n", "hw.perflevel0.physicalcpu"), stdout = TRUE, stderr = FALSE))
        , error = function(e) NA_integer_
        , warning = function(w) NA_integer_
      )
      if (!is.na(num_performance_cores) && num_performance_cores >= 1L) {
        expect_equal(num_threads_default, min(num_performance_cores, num_threads_omp))
      }
    }
  }

})

# True if the library has been built with OpenMP. Without OpenMP, 'omp_set_num_threads()' is a stub
# that does nothing and 'omp_get_max_threads()' always reports one thread, so a number of threads that
# is set and read back again distinguishes the two builds. Note that this reads and writes the number
# of threads of the process, which is restored before returning
.gpb_has_openmp <- function() {
  num_threads_before <- gpb.get.num.threads()
  on.exit(gpb.set.num.threads(num_threads_before), add = TRUE)
  gpb.set.num.threads(2L)
  return(gpb.get.num.threads() == 2L)
}

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){

  test_that("'num_parallel_threads' of a model does not change the number of threads of other models ", {

    if (!.gpb_has_openmp()) {
      skip("the number of threads can only be changed with OpenMP")
    }
    num_threads_before <- gpb.get.num.threads()
    expect_gte(num_threads_before, 1L)
    # This test changes the number of threads of the entire process, which has to be restored for the test
    # files that run afterwards, also if an expectation below fails
    on.exit(gpb.set.num.threads(num_threads_before), add = TRUE)

    n <- 100
    group <- rep(1:10, each = n / 10)
    y <- rep(c(-1, 1), n / 2) + 0.1 * (1:n)
    # A model that uses only one thread must not change the number of threads used afterwards
    capture.output( gp_model <- fitGPModel(group_data = group, y = y, params = list(maxit = 5),
                                           num_parallel_threads = 1L) , file = 'NUL')
    expect_equal(gpb.get.num.threads(), num_threads_before)
    # ... also not while the model still exists and is used
    capture.output( pred <- predict(gp_model, group_data_pred = group[1:5], predict_var = TRUE) , file = 'NUL')
    expect_equal(gpb.get.num.threads(), num_threads_before)
    # ... and a model created afterwards without 'num_parallel_threads' uses the default number of threads
    capture.output( gp_model2 <- fitGPModel(group_data = group, y = y, params = list(maxit = 5)) , file = 'NUL')
    expect_equal(gpb.get.num.threads(), num_threads_before)
    # Both models give the same results (the number of threads only affects the order of summation)
    expect_lt(abs(gp_model$get_cov_pars(std_err = FALSE)[1] - gp_model2$get_cov_pars(std_err = FALSE)[1]), 1E-6)

    # Setting the number of threads explicitly
    gpb.set.num.threads(2L)
    expect_equal(gpb.get.num.threads(), 2L)
    # A model with its own number of threads does not change this
    capture.output( gp_model3 <- fitGPModel(group_data = group, y = y, params = list(maxit = 5),
                                            num_parallel_threads = 1L) , file = 'NUL')
    expect_equal(gpb.get.num.threads(), 2L)
    # Non-positive values reset to the default number of threads. This is the number of physical performance
    # cores, which can be smaller than the number of threads that OMP uses when the package is loaded
    gpb.set.num.threads(-1L)
    num_threads_default <- gpb.get.num.threads()
    expect_gte(num_threads_default, 1L)
    expect_lte(num_threads_default, num_threads_before)
    gpb.set.num.threads(2L)
    gpb.set.num.threads(-1L)
    expect_equal(gpb.get.num.threads(), num_threads_default)
    expect_error(gpb.set.num.threads("two"), "num_threads needs to be an integer of length one", fixed = TRUE)

  })

  test_that("repeated computations with several threads give identical results ", {

    # OpenMP reductions and additions in critical sections added the partial sums of the threads in the order in
    # which the threads finished, which changed the last digits of the results from run to run with GCC. Four
    # threads are requested since this did not happen with two threads
    num_threads <- 4L
    set.seed(1)
    n <- 20000
    group <- sample.int(2000, n, replace = TRUE)
    group2 <- sample.int(2000, n, replace = TRUE)
    X <- cbind(1, rnorm(n))
    y <- as.numeric(X %*% c(0, 1) + rnorm(2000)[group] + rlogis(n) > 0)
    fit_binary <- function() {
      capture.output( gp_model <- fitGPModel(group_data = group, likelihood = "bernoulli_logit", y = y, X = X,
                                             num_parallel_threads = num_threads) , file = 'NUL')
      c(gp_model$get_cov_pars(), gp_model$get_coef())
    }
    expect_identical(fit_binary(), fit_binary())

    # Predictive variances by simulation with iterative methods
    y_count <- rpois(n, exp(0.5 * rnorm(2000)[group] + 0.5 * rnorm(2000)[group2]))
    capture.output( gp_model <- fitGPModel(group_data = cbind(group, group2), likelihood = "poisson", y = y_count,
                                           matrix_inversion_method = "iterative", num_parallel_threads = num_threads,
                                           params = list(maxit = 5)) , file = 'NUL')
    predict_var <- function() {
      predict(gp_model, group_data_pred = cbind(1:500, 500:1), predict_var = TRUE, predict_response = FALSE)$var
    }
    expect_identical(predict_var(), predict_var())

    # Validation metric of tree-boosting
    X_boost <- matrix(runif(n * 5), ncol = 5)
    y_boost <- as.numeric(2 * sin(3 * X_boost[, 1]) + X_boost[, 2]^2 + rlogis(n) > 1)
    dtrain <- gpb.Dataset(X_boost[1:15000, ], label = y_boost[1:15000])
    dvalid <- gpb.Dataset.create.valid(dtrain, X_boost[15001:n, ], label = y_boost[15001:n])
    validation_loss <- function() {
      capture.output( bst <- gpb.train(data = dtrain, valids = list(valid = dvalid), nrounds = 20, verbose = 0,
                                       params = list(objective = "binary", metric = "binary_logloss",
                                                     force_col_wise = TRUE, num_threads = num_threads)) , file = 'NUL')
      unlist(bst$record_evals$valid$binary_logloss$eval)
    }
    expect_identical(validation_loss(), validation_loss())

  })

  test_that("simulation-based predictive variances do not depend on the number of threads ", {

    # Every simulated vector has its own random number generator. With one random number stream per thread, the
    # variances changed by their Monte Carlo error when the number of threads changed
    set.seed(1)
    n <- 1000
    group <- sample.int(50, n, replace = TRUE)
    group2 <- sample.int(30, n, replace = TRUE)
    b <- 0.5 * rnorm(50)[group] + 0.5 * rnorm(30)[group2]
    y_count <- rpois(n, exp(b))
    y_gauss <- b + rnorm(n)
    coords <- matrix(runif(2 * n), ncol = 2)
    y_binary <- as.numeric(runif(n) < plogis(sin(4 * coords[, 1]) + cos(4 * coords[, 2])))
    group_data_pred <- cbind(1:60, 60:1)
    predict_var <- function(num_threads) {
      gp_model <- GPModel(group_data = cbind(group, group2), likelihood = "poisson",
                          matrix_inversion_method = "iterative", num_parallel_threads = num_threads)
      var_count <- predict(gp_model, y = y_count, cov_pars = c(0.25, 0.25), group_data_pred = group_data_pred,
                           predict_var = TRUE, predict_response = FALSE)$var
      gp_model <- GPModel(group_data = cbind(group, group2), likelihood = "gaussian",
                          matrix_inversion_method = "iterative", num_parallel_threads = num_threads)
      var_gauss <- predict(gp_model, y = y_gauss, cov_pars = c(1, 0.25, 0.25), group_data_pred = group_data_pred,
                           predict_var = TRUE, predict_response = FALSE)$var
      gp_model <- GPModel(gp_coords = coords, cov_function = "exponential", likelihood = "bernoulli_logit",
                          gp_approx = "vecchia", num_neighbors = 10, matrix_inversion_method = "iterative",
                          num_parallel_threads = num_threads)
      var_binary <- predict(gp_model, y = y_binary, cov_pars = c(1, 0.1), gp_coords_pred = coords[1:50, ] + 0.01,
                            predict_var = TRUE, predict_response = FALSE)$var
      c(var_count, var_gauss, var_binary)
    }
    var_one_thread <- predict_var(1L)
    expect_lt(max(abs(predict_var(3L) - var_one_thread) / var_one_thread), 1E-6)

  })

}

# The default number of threads is determined only once per process, so everything that can influence it has
# to be checked in a new process. These tests are small but cover two ways in which the default silently
# became a single thread, so they are not restricted to 'GPBOOST_ALL_TESTS'
#
# Note: the environment variables that OpenMP reads are removed for the subprocesses ('env' only adds
# variables). Otherwise a variable of the calling process, e.g. the OMP_NUM_THREADS = 10 that
# 'helpers/run_tests_coverage_R_package.R' sets, would be inherited, and since an explicitly requested
# number of threads is used as is, the code under test would never run
.gpb_output_of_new_process <- function(commands, env = character(0)) {
  rscript <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
  if (!file.exists(rscript)) {
    return(NA_character_)
  }
  script <- paste0(".libPaths(", paste0(deparse(.libPaths()), collapse = ""), "); "
                   , "suppressMessages(library(gpboost)); ", commands)
  omp_variables <- c("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_THREAD_LIMIT")
  # The environment of the new process is prepared in this process, which the new process inherits:
  # 'system2(env = )' passes the variables as command line arguments on Windows, where the call then
  # fails instead of running with the variables
  variables_to_set <- character(0)
  if (length(env) > 0L) {
    names_and_values <- strsplit(env, "=", fixed = TRUE)
    variables_to_set <- vapply(names_and_values
                               , function(x) paste(x[-1L], collapse = "="), character(1L))
    names(variables_to_set) <- vapply(names_and_values, `[`, character(1L), 1L)
  }
  variables_changed <- c(omp_variables, names(variables_to_set))
  values_before <- Sys.getenv(variables_changed, names = TRUE, unset = NA_character_)
  Sys.unsetenv(omp_variables)
  if (length(variables_to_set) > 0L) {
    do.call(Sys.setenv, as.list(variables_to_set))
  }
  on.exit({
    Sys.unsetenv(variables_changed)
    values_set_before <- values_before[!is.na(values_before)]
    if (length(values_set_before) > 0L) {
      do.call(Sys.setenv, as.list(values_set_before))
    }
  }, add = TRUE)
  # '--vanilla' keeps a '.Renviron' from setting OMP_NUM_THREADS again and a startup profile from loading
  # the package before the commands below do
  output <- suppressWarnings(
    tryCatch(system2(rscript, c("--vanilla", "-e", shQuote(script)), stdout = TRUE, stderr = FALSE)
             , error = function(e) NA_character_)
  )
  return(output)
}

.gpb_num_threads_in_new_process <- function(commands, env = character(0)) {
  output <- .gpb_output_of_new_process(paste0(commands, "cat(gpb.get.num.threads())"), env = env)
  if (length(output) == 0L || all(is.na(output))) {
    return(NA_integer_)
  }
  suppressWarnings(as.integer(utils::tail(output, 1L)))
}

# A test that expects a message not to appear cannot tell a process that has not written the message
# apart from a process that has not run at all, so every command ends with a sentinel
.gpb_output_with_sentinel <- function(commands, env = character(0)) {
  output <- .gpb_output_of_new_process(paste0(commands, "cat(\"finished the commands\")"), env = env)
  if (length(output) == 0L || all(is.na(output)) ||
      !any(grepl("finished the commands", output, fixed = TRUE))) {
    return(NULL)
  }
  return(output)
}

test_that("setting one thread does not make one thread the default of a new session", {

  num_threads_default <- .gpb_num_threads_in_new_process("gpb.set.num.threads(-1L); ")
  if (is.na(num_threads_default) || num_threads_default < 2L) {
    skip("a machine with at least two default threads is needed to tell the two cases apart")
  }
  # The default is determined once and must not be derived from a number of threads that the library has
  # set before, otherwise a single thread stays the default for the rest of the session
  expect_equal(
    .gpb_num_threads_in_new_process("gpb.set.num.threads(1L); gpb.set.num.threads(-1L); ")
    , num_threads_default
  )

})

test_that("a boosting call with one thread does not make one thread the default of a new session", {

  num_threads_default <- .gpb_num_threads_in_new_process("gpb.set.num.threads(-1L); ")
  if (is.na(num_threads_default) || num_threads_default < 2L) {
    skip("a machine with at least two default threads is needed to tell the two cases apart")
  }
  # The boosting part of the library sets the number of threads of the process as well, so a boosting call
  # with 'num_threads = 1' must not turn a single thread into the default of the session either
  expect_equal(
    .gpb_num_threads_in_new_process(paste0(
      "X <- matrix(runif(100), ncol = 2); "
      , "dataset <- gpb.Dataset(X, params = list(num_threads = 1L, verbose = -1L)); "
      , "invisible(capture.output(dataset$construct())); gpb.set.num.threads(-1L); "
    ))
    , num_threads_default
  )

})

test_that("the tree-boosting uses the default number of threads of the session", {

  if (!.gpb_has_openmp() || gpboost:::gpb.get.max.num.threads() < 2L) {
    skip("two numbers of threads are needed to tell them apart")
  }
  num_threads_omp <- gpb.get.num.threads()
  on.exit({
    gpb.set.default.num.threads(-1L)
    gpb.set.num.threads(num_threads_omp)
  }, add = TRUE)

  # The boosting uses the same number of threads as a GPModel without 'num_parallel_threads', since
  # alternating numbers of threads are very slow with some OpenMP runtimes
  gpb.set.default.num.threads(2L)
  set.seed(1)
  n <- 100
  X <- matrix(runif(2 * n), ncol = 2)
  group <- rep(1:10, each = n / 10)
  y <- X[, 1] + rnorm(10)[group] + rnorm(n, sd = 0.1)
  gpb.set.num.threads(1L)
  dataset <- gpb.Dataset(X, label = y, params = list(verbose = -1L))
  capture.output(dataset$construct(), file = "NUL")
  expect_equal(gpb.get.num.threads(), 2L)
  gpb.set.num.threads(1L)
  gp_model <- GPModel(group_data = group, likelihood = "gaussian")
  capture.output(bst <- gpb.train(data = dataset, gp_model = gp_model, nrounds = 2, verbose = 0,
                                  params = list(learning_rate = 0.1, verbose = -1L)), file = "NUL")
  expect_equal(gpb.get.num.threads(), 2L)
  # In the GPBoost algorithm, a number of threads that is specified only for the GPModel is used for the
  # boosting as well ...
  gpb.set.default.num.threads(1L)
  gp_model <- GPModel(group_data = group, likelihood = "gaussian", num_parallel_threads = 2L)
  capture.output(bst <- gpb.train(data = dataset, gp_model = gp_model, nrounds = 2, verbose = 0,
                                  params = list(learning_rate = 0.1, verbose = -1L)), file = "NUL")
  expect_equal(gpb.get.num.threads(), 2L)
  # ... while two different numbers of threads are both kept
  gpb.set.default.num.threads(2L)
  gp_model <- GPModel(group_data = group, likelihood = "gaussian", num_parallel_threads = 2L)
  capture.output(bst <- gpb.train(data = dataset, gp_model = gp_model, nrounds = 2, verbose = 0,
                                  params = list(learning_rate = 0.1, num_threads = 1L, verbose = -1L)),
                 file = "NUL")
  expect_equal(gpb.get.num.threads(), 1L)
  # An explicit number of threads takes precedence
  dataset <- gpb.Dataset(X, label = y, params = list(num_threads = 1L, verbose = -1L))
  capture.output(dataset$construct(), file = "NUL")
  expect_equal(gpb.get.num.threads(), 1L)
  # A booster keeps the number of threads with which it has been created, since the tree learner allocates
  # buffers per thread (e.g., for linear trees) that a larger default of the session would exceed
  gpb.set.default.num.threads(1L)
  params_linear <- list(objective = "regression", linear_tree = TRUE, verbose = -1L)
  dataset_linear <- gpb.Dataset(X, label = y, params = params_linear)
  capture.output(bst <- gpboost:::Booster$new(params = params_linear, train_set = dataset_linear),
                 file = "NUL")
  gpb.set.default.num.threads(2L)
  capture.output(bst$update(), file = "NUL")
  expect_equal(gpb.get.num.threads(), 1L)

})

test_that("OpenMP thread binding does not reduce the default number of threads", {

  # OpenMP binds the calling thread, whose processor affinity is then no longer the set of CPUs that the
  # threads of the process may use. Only Linux binds threads through these variables
  if (Sys.info()[["sysname"]] != "Linux") {
    skip("OpenMP thread binding is only tested on Linux")
  }
  num_threads_default <- .gpb_num_threads_in_new_process("gpb.set.num.threads(-1L); ")
  if (is.na(num_threads_default) || num_threads_default < 2L) {
    skip("a machine with at least two default threads is needed to tell the two cases apart")
  }
  expect_equal(
    .gpb_num_threads_in_new_process("gpb.set.num.threads(-1L); ", env = "OMP_PROC_BIND=true")
    , num_threads_default
  )
  expect_equal(
    .gpb_num_threads_in_new_process("gpb.set.num.threads(-1L); "
                                    , env = c("OMP_PLACES=cores", "OMP_PROC_BIND=spread"))
    , num_threads_default
  )

})

test_that("the default number of threads of the session can be set and reset", {

  num_threads_auto <- gpboost:::gpb.get.auto.num.threads()
  num_threads_max <- gpboost:::gpb.get.max.num.threads()
  expect_gte(num_threads_auto, 1L)
  # The automatically selected number of threads counts only the physical performance cores, the
  # maximum is the number of threads that OMP uses when the default is determined
  expect_gte(num_threads_max, num_threads_auto)

  num_threads_omp <- gpb.get.num.threads()
  # Both the default of the session and the number of threads of the process have to be restored for
  # the test files that run afterwards, also if an expectation below fails
  on.exit({
    gpb.set.default.num.threads(-1L)
    gpb.set.num.threads(num_threads_omp)
  }, add = TRUE)

  expect_equal(gpb.get.default.num.threads(), num_threads_auto)
  gpb.set.default.num.threads(1L)
  expect_equal(gpb.get.default.num.threads(), 1L)
  # The default of the session is limited by the largest number of threads
  gpb.set.default.num.threads(num_threads_max + 10L)
  expect_equal(gpb.get.default.num.threads(), num_threads_max)
  # A non-positive number uses the automatically selected number of threads again
  gpb.set.default.num.threads(-1L)
  expect_equal(gpb.get.default.num.threads(), num_threads_auto)
  expect_error(gpb.set.default.num.threads("two")
               , "num_threads needs to be an integer of length one", fixed = TRUE)

  # Setting the number of threads of the process does not change the default of the session: the two
  # are different things, the default is what models use when nothing else is requested
  gpb.set.num.threads(1L)
  expect_equal(gpb.get.default.num.threads(), num_threads_auto)
  # ... and a non-positive number of threads of the process means the default of the session
  gpb.set.default.num.threads(1L)
  gpb.set.num.threads(-1L)
  expect_equal(gpb.get.num.threads(), 1L)

})

test_that("a limit of the contention group of OpenMP limits the numbers of threads", {

  # 'omp_get_thread_limit()' is part of OpenMP 3.0, which the OpenMP of MSVC does not implement, so the
  # limit cannot be read there. Linux compilers support it
  if (Sys.info()[["sysname"]] != "Linux") {
    skip("the limit of the contention group is only tested on Linux")
  }
  num_threads <- .gpb_output_of_new_process(paste0(
    "cat(gpboost:::gpb.get.auto.num.threads(), gpboost:::gpb.get.max.num.threads())")
    , env = "OMP_THREAD_LIMIT=2")
  if (length(num_threads) == 0L || all(is.na(num_threads))) {
    skip("a new R process is needed for this test")
  }
  values <- suppressWarnings(as.integer(strsplit(trimws(utils::tail(num_threads, 1L)), " +")[[1L]]))
  if (anyNA(values) || length(values) != 2L) {
    skip("the numbers of threads of the new process could not be read")
  }
  # The machine itself may expose fewer threads, so these are upper limits
  expect_lte(values[1L], 2L)
  expect_lte(values[2L], 2L)

})

test_that("the numbers of threads that are benchmarked are spread out", {

  expect_equal(gpboost:::gpb.thread.candidates(16L, 16L), c(1L, 2L, 4L, 8L, 16L))
  expect_equal(gpboost:::gpb.thread.candidates(1L, 1L), 1L)
  expect_equal(gpboost:::gpb.thread.candidates(6L, 12L), c(1L, 2L, 3L, 4L, 6L, 8L, 12L))
  # A single thread, the automatically selected number of threads and the largest number of threads
  # are always benchmarked, and the number of candidates is limited
  candidates <- gpboost:::gpb.thread.candidates(64L, 128L)
  expect_lte(length(candidates), 7L)
  expect_true(all(c(1L, 64L, 128L) %in% candidates))
  expect_false(is.unsorted(candidates))

})

test_that("gpb.tune.num.threads validates arguments before benchmarking", {

  expect_error(gpb.tune.num.threads(n_rep = 1.5), "positive integer", fixed = TRUE)
  expect_error(gpb.tune.num.threads(tolerance = Inf), "non-negative number", fixed = TRUE)
  expect_error(gpb.tune.num.threads(max_time = NaN), "positive number", fixed = TRUE)
  expect_error(gpb.tune.num.threads(set_default = 1L), "TRUE or FALSE", fixed = TRUE)
  expect_error(gpb.tune.num.threads(num_threads_candidates = c(1L, 1.5)),
               "positive integers", fixed = TRUE)

})

test_that("gpb.tune.num.threads measures without changing anything", {

  if (gpboost:::gpb.get.max.num.threads() < 2L) {
    skip("two numbers of threads are needed to compare them")
  }

  num_threads_omp <- gpb.get.num.threads()
  num_threads_default <- gpb.get.default.num.threads()
  on.exit({
    gpb.set.default.num.threads(-1L)
    gpb.set.num.threads(num_threads_omp)
  }, add = TRUE)

  results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "small"
                                  , num_threads_candidates = c(1L, 2L), n_rep = 2L
                                  , set_default = FALSE, verbose = FALSE)
  expect_equal(nrow(results[["timings"]]), 2L)
  expect_true(all(results[["timings"]][["median"]] > 0))
  expect_equal(results[["aggregate"]][["num_threads"]], c(1L, 2L))
  # The runtimes are relative to the fastest number of threads of a workload, so the smallest one is 1
  expect_equal(min(results[["aggregate"]][["relative_runtime"]]), 1)
  expect_false(results[["default_was_set"]])
  expect_equal(gpb.get.default.num.threads(), num_threads_default)
  # The benchmark gives its number of threads to the models and does not change the process
  expect_equal(gpb.get.num.threads(), num_threads_omp)
  expect_error(gpb.tune.num.threads(workloads = "not_a_workload"), "unknown workload", fixed = TRUE)

})

test_that("the message about the automatically selected number of threads is written once", {

  if (Sys.getenv("OMP_NUM_THREADS") != "") {
    skip("the message is not written when the number of threads has been requested explicitly")
  }
  # Not a fixed string: the message is singular for a single thread
  message_pattern <- "OpenMP threads? by default"
  # A build without OpenMP has nothing to parallelize and thus nothing to tune, so it says nothing
  num_messages_expected <- if (.gpb_has_openmp()) 1L else 0L
  create_two_models <- paste0(
    "group <- rep(1:10, each = 10); "
    , "invisible(GPModel(group_data = group, likelihood = \"gaussian\")); "
    , "invisible(GPModel(group_data = group, likelihood = \"gaussian\")); "
  )
  output <- .gpb_output_with_sentinel(create_two_models)
  if (is.null(output)) {
    skip("a new R process is needed for this test")
  }
  # The message makes the tuning of the number of threads discoverable, but only once per process
  expect_equal(sum(grepl(message_pattern, output)), num_messages_expected)

  # No message if the number of threads has been requested for the model ...
  output_explicit <- .gpb_output_with_sentinel(paste0(
    "group <- rep(1:10, each = 10); "
    , "invisible(GPModel(group_data = group, likelihood = \"gaussian\", num_parallel_threads = 1L)); "
  ))
  expect_false(is.null(output_explicit))
  expect_equal(sum(grepl(message_pattern, output_explicit)), 0L)

  # ... or for the session ...
  output_session <- .gpb_output_with_sentinel(paste0(
    "gpb.set.default.num.threads(1L); ", create_two_models))
  expect_false(is.null(output_session))
  expect_equal(sum(grepl(message_pattern, output_session)), 0L)

  # ... or if the message has been switched off
  output_switched_off <- .gpb_output_with_sentinel(create_two_models
                                                   , env = "GPBOOST_THREAD_MESSAGE=0")
  expect_false(is.null(output_switched_off))
  expect_equal(sum(grepl(message_pattern, output_switched_off)), 0L)

})

test_that("the smallest number of threads within the tolerance is selected", {

  candidates <- c(4L, 8L, 16L)
  # A single workload whose runtimes are given directly: 4 threads are 2% slower than the fastest, so
  # they are selected with a tolerance of 3%, also when the automatically selected number of threads
  # is 16 and is within the tolerance as well
  normalized <- matrix(c(1.02, 1.00, 1.01), nrow = 1L)
  selection <- gpboost:::gpb.thread.selection(normalized, candidates, 0.03, 0.25)
  expect_equal(selection[["num_threads"]], 4L)
  expect_equal(unname(selection[["aggregate"]]), c(1.02, 1.00, 1.01))
  # With a tolerance that is smaller than the difference, the fastest one is selected
  expect_equal(gpboost:::gpb.thread.selection(normalized, candidates, 0.01, 0.25)[["num_threads"]]
               , 8L)
  # Without a tolerance, the fastest one is selected as well
  expect_equal(gpboost:::gpb.thread.selection(normalized, candidates, 0, 0.25)[["num_threads"]], 8L)

  # A number of threads that is much slower for a single workload is not selected, even though the
  # geometric mean over the two workloads is within the tolerance
  normalized <- matrix(c(1.30, 1.00, 1.02,
                         0.80 * 1.30, 1.00, 1.00), nrow = 2L, byrow = TRUE)
  normalized <- normalized / apply(normalized, 1L, min)
  selection <- gpboost:::gpb.thread.selection(normalized, candidates, 0.03, 0.25)
  expect_false(selection[["acceptable"]][1L])
  expect_true(selection[["num_threads"]] > 4L)
  # ... unless the safeguard is switched off
  expect_equal(gpboost:::gpb.thread.selection(normalized, candidates, 0.30, 1e6)[["num_threads"]]
               , 4L)

  # The geometric mean gives every workload the same weight, irrespective of its runtime
  normalized <- matrix(c(1.00, 2.00,
                         2.00, 1.00), nrow = 2L, byrow = TRUE)
  selection <- gpboost:::gpb.thread.selection(normalized, c(1L, 2L), 0.03, 1e6)
  expect_equal(unname(selection[["aggregate"]]), c(sqrt(2), sqrt(2)))
  expect_equal(selection[["num_threads"]], 1L)

})

test_that("a safeguard that no number of threads satisfies is reported and not pretended", {

  # The workloads disagree: neither number of threads is within 25% of the fastest one for both of
  # them, which is a legitimate outcome and not a reason to call both of them acceptable
  normalized <- matrix(c(1.00, 1.50,
                         1.50, 1.00), nrow = 2L, byrow = TRUE)
  selection <- gpboost:::gpb.thread.selection(normalized, c(4L, 16L), 0.03, 0.25)
  expect_equal(unname(selection[["acceptable"]]), c(FALSE, FALSE))
  expect_true(selection[["safeguard_was_relaxed"]])
  # Both have the same worst workload here, so the smaller number of threads is selected
  expect_equal(selection[["num_threads"]], 4L)

  # The number of threads whose slowest workload is the least slow is the compromise
  normalized <- matrix(c(1.00, 1.30, 1.60,
                         1.60, 1.30, 1.00), nrow = 2L, byrow = TRUE)
  selection <- gpboost:::gpb.thread.selection(normalized, c(1L, 2L, 4L), 0.03, 0.25)
  expect_equal(unname(selection[["acceptable"]]), c(FALSE, FALSE, FALSE))
  expect_true(selection[["safeguard_was_relaxed"]])
  expect_equal(selection[["num_threads"]], 2L)

  # Nothing is relaxed when the safeguard is satisfied
  normalized <- matrix(c(1.00, 1.10,
                         1.10, 1.00), nrow = 2L, byrow = TRUE)
  selection <- gpboost:::gpb.thread.selection(normalized, c(4L, 16L), 0.03, 0.25)
  expect_equal(unname(selection[["acceptable"]]), c(TRUE, TRUE))
  expect_false(selection[["safeguard_was_relaxed"]])

})

test_that("gpb.tune.num.threads applies the number of threads that it reports", {

  num_threads_omp <- gpb.get.num.threads()
  num_threads_auto <- gpboost:::gpb.get.auto.num.threads()
  num_threads_max <- gpboost:::gpb.get.max.num.threads()
  on.exit({
    gpb.set.default.num.threads(-1L)
    gpb.set.num.threads(num_threads_omp)
  }, add = TRUE)

  # A single number of threads cannot be compared with anything, but it is still the selected one and
  # has to be applied, and it has to replace a number of threads of an earlier call. The default before
  # the benchmark has to differ from the one that is selected, otherwise there is nothing to change
  num_threads_single <- NA_integer_
  num_threads_old <- NA_integer_
  if (num_threads_max >= 2L) {
    num_threads_single <- if (num_threads_auto == 2L) 1L else 2L
    num_threads_old <- if (num_threads_auto == 2L) 2L else 1L
  }
  if (!is.na(num_threads_single)) {
    gpb.set.default.num.threads(num_threads_old)
    expect_equal(gpb.get.default.num.threads(), num_threads_old)
    results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "default"
                                    , num_threads_candidates = num_threads_single, n_rep = 1L
                                    , verbose = FALSE)
    expect_equal(results[["num_threads"]], num_threads_single)
    expect_equal(gpb.get.default.num.threads(), num_threads_single)
    expect_equal(results[["num_threads_before"]], num_threads_old)
    expect_true(results[["default_was_set"]])
  }

  # The automatically selected number of threads as the only candidate removes an earlier default. The
  # earlier default has to be a number of threads that the automatic one is not, which does not exist
  # on a machine that can only use one thread
  num_threads_before_auto <- if (num_threads_auto == 1L) 2L else 1L
  if (num_threads_before_auto <= num_threads_max) {
    gpb.set.default.num.threads(num_threads_before_auto)
    results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "default"
                                    , num_threads_candidates = num_threads_auto, n_rep = 1L
                                    , verbose = FALSE)
    expect_equal(results[["num_threads"]], num_threads_auto)
    expect_equal(gpb.get.default.num.threads(), num_threads_auto)
    expect_true(results[["default_was_set"]])
  }

  # ... and it changes nothing if there is no earlier default
  gpb.set.default.num.threads(-1L)
  results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "default"
                                  , num_threads_candidates = num_threads_auto, n_rep = 1L
                                  , verbose = FALSE)
  expect_equal(results[["num_threads"]], num_threads_auto)
  expect_false(results[["default_was_set"]])

  # A single number of threads is not applied when nothing should be set
  if (!is.na(num_threads_single)) {
    gpb.set.default.num.threads(num_threads_old)
    results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "default"
                                    , num_threads_candidates = num_threads_single, n_rep = 1L
                                    , set_default = FALSE, verbose = FALSE)
    expect_equal(results[["num_threads"]], num_threads_single)
    expect_equal(gpb.get.default.num.threads(), num_threads_old)
    expect_false(results[["default_was_set"]])
  }

  if (num_threads_max >= 2L) {
    gpb.set.default.num.threads(1L)
    results <- gpb.tune.num.threads(workloads = "grouped_re", workload_size = "small"
                                    , num_threads_candidates = c(1L, 2L), n_rep = 2L
                                    , set_default = FALSE, verbose = FALSE)
    # Without 'set_default' nothing is changed, and the default before the benchmark is reported
    expect_equal(results[["num_threads_before"]], 1L)
    expect_false(results[["default_was_set"]])
    expect_equal(gpb.get.default.num.threads(), 1L)
  }

})

test_that("the message is not written any more after the benchmark has been run", {

  if (Sys.getenv("OMP_NUM_THREADS") != "") {
    skip("the message is not written when the number of threads has been requested explicitly")
  }
  # Not a fixed string: the message is singular for a single thread, and an assertion that it does
  # not appear has to find both forms
  message_pattern <- "OpenMP threads? by default"
  # The benchmark selects the automatically selected number of threads here, so the default of the
  # session stays at zero and only the message flag can prevent the message
  output <- .gpb_output_with_sentinel(paste0(
    "invisible(gpb.tune.num.threads(workloads = \"grouped_re\", workload_size = \"small\""
    , ", num_threads_candidates = c(1L, 2L), n_rep = 1L, verbose = FALSE)); "
    , "group <- rep(1:10, each = 10); "
    , "invisible(GPModel(group_data = group, likelihood = \"gaussian\")); "
  ))
  if (is.null(output)) {
    skip("a new R process is needed for this test")
  }
  expect_equal(sum(grepl(message_pattern, output)), 0L)

})

# Avoid that long tests get executed on CRAN
if (Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS") {

  test_that("all benchmark workloads run", {

  if (gpboost:::gpb.get.max.num.threads() < 2L) {
    skip("two numbers of threads are needed to compare them")
  }

    num_threads_omp <- gpb.get.num.threads()
    on.exit({
      gpb.set.default.num.threads(-1L)
      gpb.set.num.threads(num_threads_omp)
    }, add = TRUE)

    results <- gpb.tune.num.threads(workloads = "all", workload_size = "small"
                                    , num_threads_candidates = c(1L, 2L), n_rep = 2L
                                    , verbose = FALSE)
    expect_equal(sort(unique(results[["timings"]][["workload"]]))
                 , sort(c("grouped_re", "vecchia_non_gaussian", "crossed_re_iterative")))
    expect_equal(nrow(results[["timings"]]), 6L)
    expect_true(all(results[["timings"]][["median"]] > 0))
    expect_true(all(is.finite(results[["aggregate"]][["relative_runtime"]])))
    expect_true(is.logical(results[["aggregate"]][["acceptable"]]))
    # The small workloads never change the default of the session
    expect_false(results[["default_was_set"]])
    expect_equal(gpb.get.num.threads(), num_threads_omp)

  })

  test_that("the time budget leaves every workload at least two repetitions", {

  if (gpboost:::gpb.get.max.num.threads() < 2L) {
    skip("two numbers of threads are needed to compare them")
  }

    num_threads_omp <- gpb.get.num.threads()
    on.exit({
      gpb.set.default.num.threads(-1L)
      gpb.set.num.threads(num_threads_omp)
    }, add = TRUE)

    # A budget that cannot be met: every workload is still simulated, created and measured, and it is
    # measured twice, so that the noise of every workload can be estimated
    results <- gpb.tune.num.threads(workloads = "all", workload_size = "small"
                                    , num_threads_candidates = c(1L, 2L), n_rep = 5L
                                    , max_time = 1e-6, verbose = FALSE)
    expect_equal(nrow(results[["timings"]]), 6L)
    expect_true(all(is.finite(results[["timings"]][["median"]])))
    expect_true(all(is.finite(results[["timings"]][["relative_mad"]])))

  })

}
