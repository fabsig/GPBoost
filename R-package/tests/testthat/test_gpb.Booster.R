context("Booster")

# Avoid that long tests get executed on CRAN
if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){
  
  test_that("Booster$finalize() should not fail", {
    X <- as.matrix(as.integer(iris[, "Species"]), ncol = 1L)
    y <- iris[["Sepal.Length"]]
    dtrain <- gpb.Dataset(X, label = y)
    bst <- gpb.train(
      data = dtrain
      , objective = "regression"
      , verbose = -1L
      , nrounds = 3L
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    expect_false(gpboost:::gpb.is.null.handle(bst$.__enclos_env__$private$handle))
    
    bst$.__enclos_env__$private$finalize()
    expect_true(gpboost:::gpb.is.null.handle(bst$.__enclos_env__$private$handle))
    
    # calling finalize() a second time shouldn't cause any issues
    bst$.__enclos_env__$private$finalize()
    expect_true(gpboost:::gpb.is.null.handle(bst$.__enclos_env__$private$handle))
  })
  
  context("gpb.get.eval.result")
  
  test_that("gpb.get.eval.result() should throw an informative error if booster is not an gpb.Booster", {
    bad_inputs <- list(
      matrix(1.0:10.0, 2L, 5L)
      , TRUE
      , c("a", "b")
      , NA
      , 10L
      , gpb.Dataset(
        data = matrix(1.0:10.0, 2L, 5L)
        , params = list()
      )
    )
    for (bad_input in bad_inputs) {
      expect_error({
        gpb.get.eval.result(
          booster = bad_input
          , data_name = "test"
          , eval_name = "l2"
        )
      }, regexp = "Can only use", fixed = TRUE)
    }
  })
  
  test_that("gpb.get.eval.result() should throw an informative error for incorrect data_name", {
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
    )
    model <- gpb.train(
      params = list(
        objective = "regression"
        , metric = "l2"
      )
      , data = dtrain
      , nrounds = 5L
      , valids = list(
        "test" = gpb.Dataset.create.valid(
          dtrain
          , agaricus.test$data
          , label = agaricus.test$label
        )
      )
      , min_data = 1L
      , learning_rate = 1.0
      , verbose = 0
    )
    expect_error({
      eval_results <- gpb.get.eval.result(
        booster = model
        , data_name = "testing"
        , eval_name = "l2"
      )
    }, regexp = "Only the following datasets exist in record evals: [test]", fixed = TRUE)
  })
  
  test_that("gpb.get.eval.result() should throw an informative error for incorrect eval_name", {
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
    )
    model <- gpb.train(
      params = list(
        objective = "regression"
        , metric = "l2"
      )
      , data = dtrain
      , nrounds = 5L
      , valids = list(
        "test" = gpb.Dataset.create.valid(
          dtrain
          , agaricus.test$data
          , label = agaricus.test$label
        )
      )
      , min_data = 1L
      , learning_rate = 1.0
      , verbose = 0
    )
    expect_error({
      eval_results <- gpb.get.eval.result(
        booster = model
        , data_name = "test"
        , eval_name = "l1"
      )
    }, regexp = "Only the following eval_names exist for dataset.*\\: \\[l2\\]", fixed = FALSE)
  })
  
  context("gpb.load()")
  
  test_that("gpb.load() gives the expected error messages given different incorrect inputs", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    train <- agaricus.train
    test <- agaricus.test
    bst <- gpboost(
      data = as.matrix(train$data)
      , label = train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = 2L
      , objective = "binary"
      , verbose = 0
    )
    
    # you have to give model_str or filename
    expect_error({
      gpb.load()
    }, regexp = "either filename or model_str must be given")
    expect_error({
      gpb.load(filename = NULL, model_str = NULL)
    }, regexp = "either filename or model_str must be given")
    
    # if given, filename should be a string that points to an existing file
    model_file <- tempfile(fileext = ".model")
    expect_error({
      gpb.load(filename = list(model_file))
    }, regexp = "filename should be character")
    file_to_check <- paste0("a.model")
    while (file.exists(file_to_check)) {
      file_to_check <- paste0("a", file_to_check)
    }
    expect_error({
      gpb.load(filename = file_to_check)
    }, regexp = "passed to filename does not exist")
    
    # if given, model_str should be a string
    expect_error({
      gpb.load(model_str = c(4.0, 5.0, 6.0))
    }, regexp = "model_str should be character")
    
  })
  
  test_that("gpb.load() gives an error for a model string with an invalid tree", {
    # The trees are parsed in a parallel loop, from which the error has to propagate
    set.seed(708L)
    X <- matrix(rnorm(200L), ncol = 1L)
    bst <- gpb.train(
      data = gpb.Dataset(X, label = rnorm(200L))
      , params = list(objective = "regression", num_leaves = 2L, verbose = -1L)
      , nrounds = 1L
      , verbose = 0
    )
    model_string <- sub("threshold=[^\n]*", "threshold=abc", bst$save_model_to_string())
    expect_error({
      capture.output(gpb.load(model_str = model_string), file = "NUL")
    }, regexp = "Failed to parse double: abc")
  })
  
  test_that("Loading a Booster from a text file works", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    train <- agaricus.train
    test <- agaricus.test
    bst <- gpboost(
      data = as.matrix(train$data)
      , label = train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = 2L
      , objective = "binary"
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    pred <- predict(bst, test$data)
    model_file <- tempfile(fileext = ".model")
    gpb.save(bst, model_file)
    
    # finalize the booster and destroy it so you know we aren't cheating
    bst$.__enclos_env__$private$finalize()
    expect_null(bst$.__enclos_env__$private$handle)
    rm(bst)
    
    bst2 <- gpb.load(
      filename = model_file
    )
    pred2 <- predict(bst2, test$data)
    expect_identical(pred, pred2)
  })
  
  test_that("boosters with linear models at leaves can be written to text file and re-loaded successfully", {
    X <- matrix(rnorm(100L), ncol = 1L)
    labels <- 2L * X + runif(nrow(X), 0L, 0.1)
    dtrain <- gpb.Dataset(
      data = X
      , label = labels
    )
    
    params <- list(
      objective = "regression"
      , verbose = -1L
      , metric = "mse"
      , seed = 0L
      , num_leaves = 2L
    )
    
    bst <- gpb.train(
      data = dtrain
      , nrounds = 10L
      , params = params
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    # save predictions, then write the model to a file and destroy it in R
    preds <- predict(bst, X)
    model_file <- tempfile(fileext = ".model")
    gpb.save(bst, model_file)
    bst$.__enclos_env__$private$finalize()
    expect_null(bst$.__enclos_env__$private$handle)
    rm(bst)
    
    # load the booster and make predictions...should be the same
    bst2 <- gpb.load(
      filename = model_file
    )
    preds2 <- predict(bst2, X)
    expect_identical(preds, preds2)
  })
  
  
  test_that("Loading a Booster from a string works", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    train <- agaricus.train
    test <- agaricus.test
    bst <- gpboost(
      data = as.matrix(train$data)
      , label = train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = 2L
      , objective = "binary"
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    pred <- predict(bst, test$data)
    model_string <- bst$save_model_to_string()
    
    # finalize the booster and destroy it so you know we aren't cheating
    bst$.__enclos_env__$private$finalize()
    expect_null(bst$.__enclos_env__$private$handle)
    rm(bst)
    
    bst2 <- gpb.load(
      model_str = model_string
    )
    pred2 <- predict(bst2, test$data)
    expect_identical(pred, pred2)
  })
  
  test_that("Infinite thresholds are kept when a Booster is saved and loaded", {
    # A split of all non-missing values from the missing ones has the threshold inf. The negative values make
    # this split different from the one of the missing values and the lowest bin
    set.seed(1L)
    n <- 1000L
    x <- rnorm(n)
    is_missing <- runif(n) < 0.3
    x[is_missing] <- NA
    y <- ifelse(is_missing, 0, 1) + 0.1 * rnorm(n)
    X <- matrix(x, ncol = 1L)
    bst <- gpb.train(
      data = gpb.Dataset(X, label = y)
      , params = list(objective = "regression", num_leaves = 2L, verbose = -1L)
      , nrounds = 10L
      , verbose = 0
    )
    pred <- predict(bst, X)
    model_string <- bst$save_model_to_string()
    expect_true(grepl("threshold=inf", model_string, fixed = TRUE))
    bst2 <- gpb.load(model_str = model_string)
    expect_identical(predict(bst2, X), pred)
  })
  
  test_that("If a string and a file are both passed to gpb.load() the file is used model_str is totally ignored", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    train <- agaricus.train
    test <- agaricus.test
    bst <- gpboost(
      data = as.matrix(train$data)
      , label = train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = 2L
      , objective = "binary"
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    pred <- predict(bst, test$data)
    model_file <- tempfile(fileext = ".model")
    gpb.save(bst, model_file)
    
    # finalize the booster and destroy it so you know we aren't cheating
    bst$.__enclos_env__$private$finalize()
    expect_null(bst$.__enclos_env__$private$handle)
    rm(bst)
    
    bst2 <- gpb.load(
      filename = model_file
      , model_str = 4.0
    )
    pred2 <- predict(bst2, test$data)
    expect_identical(pred, pred2)
  })
  
  context("Booster")
  
  test_that("Creating a Booster from a Dataset should work", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
    )
    bst <- gpboost:::Booster$new(
      params = list(
        objective = "binary"
      ),
      train_set = dtrain
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    expect_equal(bst$current_iter(), 0L)
    expect_true(is.na(bst$best_score))
    expect_true(all(bst$predict(agaricus.train$data) == 0.5))
  })

  test_that("Values returned by current_iter() and dim() are not changed by later calls", {
    data(agaricus.train, package = "gpboost")
    dtrain <- gpb.Dataset(agaricus.train$data, label = agaricus.train$label)
    dsmall <- gpb.Dataset(agaricus.train$data[1:100, 1:10], label = agaricus.train$label[1:100])
    dsmall$construct()
    params <- list(objective = "binary", num_leaves = 4L, verbose = -1L)
    bst_2 <- gpb.train(params = params, data = dtrain, nrounds = 2L, verbose = 0)
    bst_5 <- gpb.train(params = params, data = dtrain, nrounds = 5L, verbose = 0)
    num_iter_2 <- bst_2$current_iter()
    num_iter_5 <- bst_5$current_iter()
    expect_equal(num_iter_2, 2L)
    expect_equal(num_iter_5, 5L)
    dim_train <- dim(dtrain)
    dim_small <- dim(dsmall)
    expect_equal(dim_train, dim(agaricus.train$data))
    expect_equal(dim_small, c(100L, 10L))
  })

  test_that("Creating a Booster from a Dataset with an existing predictor should work", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    nrounds <- 2L
    bst <- gpboost(
      data = as.matrix(agaricus.train$data)
      , label = agaricus.train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = nrounds
      , objective = "binary"
      , verbose = 0
    )
    data(agaricus.test, package = "gpboost")
    dtest <- gpboost:::Dataset$new(
      data = agaricus.test$data
      , label = agaricus.test$label
      , predictor = bst$to_predictor()
    )
    capture.output( 
      bst_from_ds <- gpboost:::Booster$new(
        train_set = dtest
      )
      , file='NUL')
    expect_true(gpboost:::gpb.is.Booster(bst))
    expect_equal(bst$current_iter(), nrounds)
    expect_equal(bst$eval_train()[[1L]][["value"]], 0.1115352)
    expect_equal(bst_from_ds$current_iter(), nrounds)
    dumped_model <- RJSONIO::fromJSON(bst$dump_model())
    expect_identical(bst_from_ds$eval_train(), list())
    expect_equal(bst_from_ds$current_iter(), nrounds)
  })
  
  test_that("Booster$rollback_one_iter() should work as expected", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    data(agaricus.test, package = "gpboost")
    train <- agaricus.train
    test <- agaricus.test
    nrounds <- 5L
    bst <- gpboost(
      data = as.matrix(train$data)
      , label = train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = nrounds
      , objective = "binary"
      , verbose = 0
    )
    expect_equal(bst$current_iter(), nrounds)
    expect_true(gpboost:::gpb.is.Booster(bst))
    logloss <- bst$eval_train()[[1L]][["value"]]
    expect_equal(logloss, 0.01991487)
    
    x <- bst$rollback_one_iter()
    
    # rollback_one_iter() should return a booster and modify the original
    # booster in place
    expect_true(gpboost:::gpb.is.Booster(x))
    expect_equal(bst$current_iter(), nrounds - 1L)
    
    # score should now come from the model as of 4 iterations
    logloss <- bst$eval_train()[[1L]][["value"]]
    expect_equal(logloss, 0.03150228)
  })
  
  test_that("Booster$update() passing a train_set works as expected", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    nrounds <- 2L
    
    # train with 2 rounds and then update
    bst <- gpboost(
      data = as.matrix(agaricus.train$data)
      , label = agaricus.train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = nrounds
      , objective = "binary"
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    expect_equal(bst$current_iter(), nrounds)
    capture.output( 
      bst$update(
        train_set = gpboost:::Dataset$new(
          data = agaricus.train$data
          , label = agaricus.train$label
        )
      )
      , file='NUL')
    expect_true(gpboost:::gpb.is.Booster(bst))
    expect_equal(bst$current_iter(), nrounds + 1L)
    
    # train with 3 rounds directly
    bst2 <- gpboost(
      data = as.matrix(agaricus.train$data)
      , label = agaricus.train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = nrounds +  1L
      , objective = "binary"
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst2))
    expect_equal(bst2$current_iter(), nrounds +  1L)
    
    # model with 2 rounds + 1 update should be identical to 3 rounds
    expect_equal(bst2$eval_train()[[1L]][["value"]], 0.04806585)
    expect_equal(bst$eval_train()[[1L]][["value"]], bst2$eval_train()[[1L]][["value"]])
  })
  
  test_that("Booster$update() throws an informative error if you provide a non-Dataset to update()", {
    set.seed(708L)
    data(agaricus.train, package = "gpboost")
    nrounds <- 2L
    
    # train with 2 rounds and then update
    bst <- gpboost(
      data = as.matrix(agaricus.train$data)
      , label = agaricus.train$label
      , num_leaves = 4L
      , learning_rate = 1.0
      , nrounds = nrounds
      , objective = "binary"
      , verbose = 0
    )
    expect_error({
      bst$update(
        train_set = data.frame(x = rnorm(10L))
      )
    }, regexp = "gpb.Booster.update: Only can use gpb.Dataset", fixed = TRUE)
  })
  
  test_that("Booster should store parameters and Booster$reset_parameter() should update them", {
    data(agaricus.train, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
    )
    # testing that this works for some cases that could break it:
    #    - multiple metrics
    #    - using "metric", "boosting", "num_class" in params
    params <- list(
      objective = "multiclass"
      , max_depth = 4L
      , bagging_fraction = 0.8
      , metric = c("multi_logloss", "multi_error")
      , boosting = "gbdt"
      , num_class = 5L
    )
    capture.output( 
      bst <- gpboost:::Booster$new(
        params = params
        , train_set = dtrain
      )
      , file='NUL')
    expect_identical(bst$params, params)
    
    params[["bagging_fraction"]] <- 0.9
    ret_bst <- bst$reset_parameter(params = params)
    expect_identical(ret_bst$params, params)
    expect_identical(bst$params, params)
  })
  
  test_that("Booster$params should include dataset params, before and after Booster$reset_parameter()", {
    data(agaricus.train, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
      , params = list(
        max_bin = 17L
      )
    )
    params <- list(
      objective = "binary"
      , max_depth = 4L
      , bagging_fraction = 0.8
    )
    capture.output( 
      bst <- gpboost:::Booster$new(
        params = params
        , train_set = dtrain
      )
      , file='NUL')
    expect_identical(
      bst$params
      , list(
        objective = "binary"
        , max_depth = 4L
        , bagging_fraction = 0.8
        , max_bin = 17L
      )
    )
    
    params[["bagging_fraction"]] <- 0.9
    capture.output(
      ret_bst <- bst$reset_parameter(params = params)
      , file='NUL')
    expected_params <- list(
      objective = "binary"
      , max_depth = 4L
      , bagging_fraction = 0.9
      , max_bin = 17L
    )
    expect_identical(ret_bst$params, expected_params)
    expect_identical(bst$params, expected_params)
  })
  
  context("save_model")
  
  if(Sys.getenv("GPBOOST_ALL_TESTS") == "GPBOOST_ALL_TESTS"){
    test_that("Saving a model with different feature importance types works", {
      set.seed(708L)
      data(agaricus.train, package = "gpboost")
      train <- agaricus.train
      bst <- gpboost(
        data = as.matrix(train$data)
        , label = train$label
        , num_leaves = 4L
        , learning_rate = 1.0
        , nrounds = 2L
        , objective = "binary"
        , verbose = 0
      )
      expect_true(gpboost:::gpb.is.Booster(bst))
      
      # In the third node of the first tree, 'stalk-root=rooted' and 'stalk-surface-below-ring=scaly' split the
      # training data in the same way. Their gains are equal in exact arithmetic, and the rounding, which differs
      # between compilers, decides which of them is chosen
      .feat_importance_from_string <- function(model_string) {
        file_lines <- strsplit(model_string, "\n")[[1L]]
        start_indx <- which(grepl("^feature_importances\\:$", file_lines)) + 1L
        blank_line_indices <- which(file_lines == "")
        end_indx <- blank_line_indices[blank_line_indices > start_indx][1L] - 1L
        importances <- file_lines[start_indx: end_indx]
        return(sub("^stalk-surface-below-ring=scaly=", "stalk-root=rooted=", importances))
      }
      
      GAIN_IMPORTANCE <- 1L
      model_string <- bst$save_model_to_string(feature_importance_type = GAIN_IMPORTANCE)
      expect_equal(
        .feat_importance_from_string(model_string)
        , c(
          "odor=none=4010"
          , "stalk-root=club=1163"
          , "stalk-root=rooted=573"
          , "stalk-surface-above-ring=silky=450"
          , "spore-print-color=green=397"
          , "gill-color=buff=281"
        )
      )
      
      SPLIT_IMPORTANCE <- 0L
      model_string <- bst$save_model_to_string(feature_importance_type = SPLIT_IMPORTANCE)
      # All features have importance 1, and features with equal importance are listed in the order of the columns
      expect_setequal(
        .feat_importance_from_string(model_string)
        , c(
          "odor=none=1"
          , "gill-color=buff=1"
          , "stalk-root=club=1"
          , "stalk-root=rooted=1"
          , "stalk-surface-above-ring=silky=1"
          , "spore-print-color=green=1"
        )
      )
    })
  }
  
  # test_that("Saving a model with unknown importance type fails", {
  #     testthat::skip("Skipping this test because it causes issues for valgrind")
  #     set.seed(708L)
  #     data(agaricus.train, package = "gpboost")
  #     train <- agaricus.train
  #     bst <- gpboost(
  #         data = as.matrix(train$data)
  #         , label = train$label
  #         , num_leaves = 4L
  #         , learning_rate = 1.0
  #         , nrounds = 2L
  #         , objective = "binary"
  #     )
  #     expect_true(gpboost:::gpb.is.Booster(bst))
  # 
  #     UNSUPPORTED_IMPORTANCE <- 2L
  #     expect_error({
  #         model_string <- bst$save_model_to_string(feature_importance_type = UNSUPPORTED_IMPORTANCE)
  #     }, "Unknown importance type")
  # })
  
  
  .params_from_model_string <- function(model_str) {
    file_lines <- strsplit(model_str, "\n")[[1L]]
    start_indx <- which(grepl("^parameters\\:$", file_lines)) + 1L
    blank_line_indices <- which(file_lines == "")
    end_indx <- blank_line_indices[blank_line_indices > start_indx][1L] - 1L
    params <- file_lines[start_indx: end_indx]
    return(params)
  }
  
  test_that("all parameters are stored correctly with save_model_to_string()", {
    dtrain <- gpb.Dataset(
      data = matrix(rnorm(500L), nrow = 100L)
      , label = rnorm(100L)
    )
    nrounds <- 4L
    bst <- gpb.train(
      params = list(
        objective = "regression"
        , metric = "l2"
      )
      , data = dtrain
      , nrounds = nrounds
      , verbose = 0L
    )
    
    model_str <- bst$save_model_to_string()
    params_in_file <- .params_from_model_string(model_str = model_str)
    
    # parameters should match what was passed from the R package
    expect_equal(sum(grepl(pattern = "^\\[metric\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == "[metric: l2]"), 1L)
    
    expect_equal(sum(grepl(pattern = "^\\[num_iterations\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == "[num_iterations: 4]"), 1L)
    
    expect_equal(sum(grepl(pattern = "^\\[objective\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == "[objective: regression]"), 1L)
    
    expect_equal(sum(grepl(pattern = "^\\[verbosity\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == "[verbosity: 0]"), 1L)
    
    # early stopping should be off by default
    expect_equal(sum(grepl(pattern = "^\\[early_stopping_round\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == "[early_stopping_round: 0]"), 1L)
  })
  
  test_that("early_stopping, num_iterations are stored correctly in model string even with aliases", {
    dtrain <- gpb.Dataset(
      data = matrix(rnorm(500L), nrow = 100L)
      , label = rnorm(100L)
    )
    dvalid <- gpb.Dataset(
      data = matrix(rnorm(500L), nrow = 100L)
      , label = rnorm(100L)
    )
    
    # num_iterations values (all different)
    num_iterations <- 4L
    num_boost_round <- 2L
    n_iter <- 3L
    nrounds_kwarg <- 6L
    
    # early_stopping_round values (all different)
    early_stopping_round <- 2L
    early_stopping_round_kwarg <- 3L
    n_iter_no_change <- 4L
    
    params <- list(
      objective = "regression"
      , metric = "l2"
      , num_boost_round = num_boost_round
      , num_iterations = num_iterations
      , n_iter = n_iter
      , early_stopping_round = early_stopping_round
      , n_iter_no_change = n_iter_no_change
    )
    
    bst <- gpb.train(
      params = params
      , data = dtrain
      , nrounds = nrounds_kwarg
      , early_stopping_rounds = early_stopping_round_kwarg
      , valids = list(
        "random_valid" = dvalid
      )
      , verbose = 0L
    )
    
    model_str <- bst$save_model_to_string()
    params_in_file <- .params_from_model_string(model_str = model_str)
    
    # parameters should match what was passed from the R package, and the "main" (non-alias)
    # params values in `params` should be preferred to keyword argumentts or aliases
    expect_equal(sum(grepl(pattern = "^\\[num_iterations\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == sprintf("[num_iterations: %s]", num_iterations)), 1L)
    expect_equal(sum(grepl(pattern = "^\\[early_stopping_round\\:", x = params_in_file)), 1L)
    expect_equal(sum(params_in_file == sprintf("[early_stopping_round: %s]", early_stopping_round)), 1L)
    
    # none of the aliases shouold have been written to the model file
    expect_equal(sum(grepl(pattern = "^\\[num_boost_round\\:", x = params_in_file)), 0L)
    expect_equal(sum(grepl(pattern = "^\\[n_iter\\:", x = params_in_file)), 0L)
    expect_equal(sum(grepl(pattern = "^\\[n_iter_no_change\\:", x = params_in_file)), 0L)
    
  })
  
  # this is almost identical to the test above it, but for gpb.cv(). A lot of code
  # is duplicated between gpb.train() and gpb.cv(), and this will catch cases where
  # one is updated and the other isn't
  test_that("gpb.cv() correctly handles passing through params to the model file", {
    dtrain <- gpb.Dataset(
      data = matrix(rnorm(500L), nrow = 100L)
      , label = rnorm(100L)
    )
    
    # num_iterations values (all different)
    num_iterations <- 4L
    num_boost_round <- 2L
    n_iter <- 3L
    nrounds_kwarg <- 6L
    
    # early_stopping_round values (all different)
    early_stopping_round <- 2L
    early_stopping_round_kwarg <- 3L
    n_iter_no_change <- 4L
    
    params <- list(
      objective = "regression"
      , metric = "l2"
      , num_boost_round = num_boost_round
      , num_iterations = num_iterations
      , n_iter = n_iter
      , early_stopping_round = early_stopping_round
      , n_iter_no_change = n_iter_no_change
    )
    
    cv_bst <- gpb.cv(
      params = params
      , data = dtrain
      , nrounds = nrounds_kwarg
      , early_stopping_rounds = early_stopping_round_kwarg
      , nfold = 3L
      , verbose = 0L
    )
    
    for (bst in cv_bst$boosters) {
      model_str <- bst[["booster"]]$save_model_to_string()
      params_in_file <- .params_from_model_string(model_str = model_str)
      
      # parameters should match what was passed from the R package, and the "main" (non-alias)
      # params values in `params` should be preferred to keyword argumentts or aliases
      expect_equal(sum(grepl(pattern = "^\\[num_iterations\\:", x = params_in_file)), 1L)
      expect_equal(sum(params_in_file == sprintf("[num_iterations: %s]", num_iterations)), 1L)
      expect_equal(sum(grepl(pattern = "^\\[early_stopping_round\\:", x = params_in_file)), 1L)
      expect_equal(sum(params_in_file == sprintf("[early_stopping_round: %s]", early_stopping_round)), 1L)
      
      # none of the aliases shouold have been written to the model file
      expect_equal(sum(grepl(pattern = "^\\[num_boost_round\\:", x = params_in_file)), 0L)
      expect_equal(sum(grepl(pattern = "^\\[n_iter\\:", x = params_in_file)), 0L)
      expect_equal(sum(grepl(pattern = "^\\[n_iter_no_change\\:", x = params_in_file)), 0L)
    }
    
  })
  
  context("saveRDS.gpb.Booster() and readRDS.gpb.Booster()")
  
  test_that("params (including dataset params) should be stored in .rds file for Booster", {
    data(agaricus.train, package = "gpboost")
    dtrain <- gpb.Dataset(
      agaricus.train$data
      , label = agaricus.train$label
      , params = list(
        max_bin = 17L
      )
    )
    params <- list(
      objective = "binary"
      , max_depth = 4L
      , bagging_fraction = 0.8
    )
    capture.output( 
      bst <- gpboost:::Booster$new(
        params = params
        , train_set = dtrain
      )
      , file='NUL')
    bst_file <- tempfile(fileext = ".rds")
    saveRDS.gpb.Booster(bst, file = bst_file)
    
    bst_from_file <- readRDS.gpb.Booster(file = bst_file)
    expect_identical(
      bst_from_file$params
      , list(
        objective = "binary"
        , max_depth = 4L
        , bagging_fraction = 0.8
        , max_bin = 17L
      )
    )
  })
  
  test_that("boosters with linear models at leaves can be written to RDS and re-loaded successfully", {
    X <- matrix(rnorm(100L), ncol = 1L)
    labels <- 2L * X + runif(nrow(X), 0L, 0.1)
    dtrain <- gpb.Dataset(
      data = X
      , label = labels
    )
    
    params <- list(
      objective = "regression"
      , verbose = -1L
      , metric = "mse"
      , seed = 0L
      , num_leaves = 2L
    )
    
    bst <- gpb.train(
      data = dtrain
      , nrounds = 10L
      , params = params
      , verbose = 0
    )
    expect_true(gpboost:::gpb.is.Booster(bst))
    
    # save predictions, then write the model to a file and destroy it in R
    preds <- predict(bst, X)
    model_file <- tempfile(fileext = ".rds")
    saveRDS.gpb.Booster(bst, file = model_file)
    bst$.__enclos_env__$private$finalize()
    expect_null(bst$.__enclos_env__$private$handle)
    rm(bst)
    
    # load the booster and make predictions...should be the same
    bst2 <- readRDS.gpb.Booster(file = model_file)
    preds2 <- predict(bst2, X)
    expect_identical(preds, preds2)
  })
  

  test_that("Saving a booster with a gp_model and raw data keeps the training offset", {

    # 'init_score' is the training offset and is not part of the tree ensemble, so it has to be saved
    # separately. Without it, the random effects of the reloaded model are conditioned on a wrong
    # training predictor and the predictions change
    n_os <- 120L
    m_os <- 12L
    group_os <- rep(1:m_os, each = n_os / m_os)
    set.seed(17)# the test compares predictions with each other, it does not use hard-wired values
    X_os <- matrix(runif(3L * n_os), ncol = 3L)
    b_os <- rnorm(m_os)
    offset_os <- 0.5 + runif(n_os)
    y_os <- rpois(n_os, lambda = exp(0.2 * X_os[, 1] + b_os[group_os] + offset_os))
    dtrain_os <- gpb.Dataset(data = X_os, label = y_os, init_score = offset_os)
    gp_model_os <- GPModel(group_data = group_os, likelihood = "poisson")
    capture.output( bst_os <- gpb.train(data = dtrain_os, gp_model = gp_model_os, nrounds = 5L,
                                        params = list(objective = "poisson", learning_rate = 0.1,
                                                      verbose = -1L)), file = 'NUL')
    capture.output( pred_os <- predict(bst_os, data = X_os, group_data_pred = group_os,
                                       offset_pred = offset_os, predict_var = FALSE), file = 'NUL')
    file_os <- file.path(tempdir(), "gpb_booster_offset.json")
    capture.output( gpb.save(bst_os, filename = file_os, save_raw_data = TRUE), file = 'NUL')
    capture.output( bst_os_loaded <- gpb.load(filename = file_os), file = 'NUL')
    capture.output( pred_os_loaded <- predict(bst_os_loaded, data = X_os, group_data_pred = group_os,
                                              offset_pred = offset_os, predict_var = FALSE), file = 'NUL')
    expect_lt(max(abs(pred_os$response_mean - pred_os_loaded$response_mean)), 1E-10)
    unlink(file_os)
  })

  test_that("Feature names with special characters can be used, dumped, saved, and loaded", {

    # Feature names used to be rejected if they contained any of the characters " , : [ ] { }, and a
    # backslash produced invalid JSON in gpb.dump(). Spaces and line breaks are the separators of the
    # text model format and are replaced with '_'
    feature_names_fn <- c("a,b", "a:b", "x[1]", "{x}", "\"quoted\"", "C:\\temp", "two\nlines", "x y")
    expected_names_fn <- c("a,b", "a:b", "x[1]", "{x}", "\"quoted\"", "C:\\temp", "two_lines", "x_y")
    n_fn <- 200L
    p_fn <- length(feature_names_fn)
    set.seed(3)# the test compares names and predictions with each other, it does not use hard-wired values
    X_fn <- matrix(runif(n_fn * p_fn), ncol = p_fn)
    colnames(X_fn) <- feature_names_fn
    group_fn <- rep(1:20, each = n_fn / 20L)
    y_fn <- as.vector(X_fn %*% seq_len(p_fn)) + rnorm(20)[group_fn] + rnorm(n_fn, sd = 0.1)
    params_fn <- list(objective = "regression_l2", learning_rate = 0.1, min_data_in_leaf = 5L, verbose = -1L)
    names_of_dump <- function(booster) {
      json_model <- gpb.dump(booster)
      expect_true(RJSONIO::isValidJSON(json_model, asText = TRUE))
      parsed_model <- RJSONIO::fromJSON(content = json_model, simplify = FALSE)
      expect_true(all(names(parsed_model$feature_infos) %in% expected_names_fn))
      expect_gt(length(parsed_model$feature_importances), 0L)
      expect_true(all(names(parsed_model$feature_importances) %in% expected_names_fn))
      unlist(parsed_model$feature_names)
    }

    # Boosting without a gp_model
    dtrain_fn <- gpb.Dataset(data = X_fn, label = y_fn)
    expect_output(bst_fn <- gpb.train(data = dtrain_fn, nrounds = 5L, params = params_fn, verbose = 0),
                  regexp = "whitespaces in feature_names")
    expect_identical(colnames(dtrain_fn), expected_names_fn)
    expect_identical(names_of_dump(bst_fn), expected_names_fn)
    imp_fn <- gpb.importance(bst_fn)
    expect_gt(nrow(imp_fn), 0L)
    expect_true(all(imp_fn$Feature %in% expected_names_fn))
    split_features_fn <- stats::na.omit(gpb.model.dt.tree(bst_fn)$split_feature)
    expect_gt(length(split_features_fn), 0L)
    expect_true(all(split_features_fn %in% expected_names_fn))
    pred_fn <- predict(bst_fn, X_fn)
    model_file_fn <- tempfile(fileext = ".model")
    gpb.save(bst_fn, model_file_fn)
    bst_fn_file <- gpb.load(filename = model_file_fn)
    unlink(model_file_fn)
    expect_identical(names_of_dump(bst_fn_file), expected_names_fn)
    expect_identical(predict(bst_fn_file, X_fn), pred_fn)
    bst_fn_str <- gpb.load(model_str = bst_fn$save_model_to_string())
    expect_identical(names_of_dump(bst_fn_str), expected_names_fn)
    expect_identical(predict(bst_fn_str, X_fn), pred_fn)

    # Boosting with a gp_model, whose model file is a JSON file that contains the booster as a string
    dtrain_fn_gp <- gpb.Dataset(data = X_fn, label = y_fn)
    gp_model_fn <- GPModel(group_data = group_fn, likelihood = "gaussian")
    expect_output(bst_fn_gp <- gpb.train(data = dtrain_fn_gp, gp_model = gp_model_fn, nrounds = 5L,
                                         params = params_fn, verbose = 0),
                  regexp = "whitespaces in feature_names")
    expect_identical(names_of_dump(bst_fn_gp), expected_names_fn)
    pred_fn_gp <- predict(bst_fn_gp, data = X_fn, group_data_pred = group_fn, predict_var = FALSE)
    file_fn_gp <- tempfile(fileext = ".json")
    gpb.save(bst_fn_gp, filename = file_fn_gp, save_raw_data = TRUE)
    bst_fn_gp_loaded <- gpb.load(filename = file_fn_gp)
    unlink(file_fn_gp)
    expect_identical(names_of_dump(bst_fn_gp_loaded), expected_names_fn)
    pred_fn_gp_loaded <- predict(bst_fn_gp_loaded, data = X_fn, group_data_pred = group_fn, predict_var = FALSE)
    expect_lt(max(abs(pred_fn_gp$response_mean - pred_fn_gp_loaded$response_mean)), 1E-10)
  })

  test_that("Categorical features and interaction constraints can be given by names with spaces or line breaks", {

    # A Dataset replaces spaces and line breaks in feature names with '_'. The names in categorical_feature and
    # interaction_constraints used to be compared with these stored names whenever a Dataset was constructed with
    # the names of an already constructed reference, e.g., a separately created validation set, and were not found
    set.seed(5)# the test checks names, it does not use hard-wired values
    n_nf <- 200L
    X_nf <- cbind(sample(0:3, n_nf, replace = TRUE), runif(n_nf), runif(n_nf))
    colnames(X_nf) <- c("cat x", "two\nlines", "z")
    y_nf <- X_nf[, 1] + X_nf[, 2] + X_nf[, 3] + rnorm(n_nf, sd = 0.1)
    params_nf <- list(objective = "regression_l2", min_data_in_leaf = 5L, verbose = -1L,
                      interaction_constraints = list(c("cat x", "two_lines"), "z"))
    for (categorical_feature_nf in c("cat x", "cat_x")) {
      dtrain_nf <- gpb.Dataset(X_nf, label = y_nf, categorical_feature = categorical_feature_nf)
      dvalid_nf <- gpb.Dataset(X_nf, label = y_nf)
      expect_output(bst_nf <- gpb.train(data = dtrain_nf, valids = list(valid = dvalid_nf), nrounds = 2L,
                                        params = params_nf, verbose = 0),
                    regexp = "whitespaces in feature_names")
      expect_identical(colnames(dvalid_nf), c("cat_x", "two_lines", "z"))
      parsed_model_nf <- RJSONIO::fromJSON(content = gpb.dump(bst_nf), simplify = FALSE)
      # only categorical features have a list of values
      expect_gt(length(parsed_model_nf$feature_infos[["cat_x"]]$values), 0L)
      expect_length(parsed_model_nf$feature_infos[["z"]]$values, 0L)
    }
  })
} else {
  Sys.sleep(30)

}
