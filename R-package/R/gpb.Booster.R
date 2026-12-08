# Original work Copyright (c) 2016 Microsoft Corporation. All rights reserved.
# Modified work Copyright (c) 2020 - 2026 Fabio Sigrist. All rights reserved.
# Licensed under the Apache License Version 2.0 See LICENSE file in the project root for license information.

# Covariance and auxiliary parameters of the gp_model after every saved iteration (one row per iteration) of a model
#   saved with the raw data, or NULL if they have not been saved
gpb.gp.model.pars.of.iteration <- function(save_data) {
  pars <- save_data[["gp_model_pars_of_iteration"]]
  if (is.null(pars) || is.null(save_data[["raw_data"]])) {
    return(NULL)
  }
  num_iter <- as.integer(pars[["num_iterations"]])
  cov_pars <- matrix(as.numeric(unlist(pars[["cov_pars"]])), nrow = num_iter, byrow = TRUE)
  aux_pars <- NULL
  if (length(unlist(pars[["aux_pars"]])) > 0L) {
    aux_pars <- matrix(as.numeric(unlist(pars[["aux_pars"]])), nrow = num_iter, byrow = TRUE)
  }
  return(list(cov_pars = cov_pars, aux_pars = aux_pars))
}

#' @importFrom R6 R6Class
Booster <- R6::R6Class(
  # Class for boosting model in GPBoost
  # Authors: Authors of the LightGBM R package, Fabio Sigrist
  classname = c("gpb.Booster","lgb.Booster"),
  cloneable = FALSE,
  public = list(
    
    best_iter = -1L,
    best_score = NA_real_,
    params = list(),
    record_evals = list(),
    
    # Initialize will create a starter booster
    initialize = function(params = list(),
                          train_set = NULL,
                          modelfile = NULL,
                          model_str = NULL,
                          gp_model = NULL,
                          ...) {
      
      # Create parameters and handle
      params <- append(params, list(...))
      handle <- NULL
      
      if (!is.null(gp_model)) { # has gp_model
        # Check if gp_model is gpb.Dataset or not
        if (!gpb.check.r6.class(gp_model, "GPModel")) {
          stop("gpb.Booster: Can only use GPModel as gp_model")
        }
        
        if (is.null(train_set)) {
          stop("gpb.Booster: You need to provide a training dataset ('train_set') for the GPBoost 
               algorithm. Boosting from a a file or a string is currently not supported.")
        }
        
      }
      
      # Create a handle for the dataset
      # Note: this was previously in a try({}) statement
      
      # Check if training dataset is not null
      if (!is.null(train_set)) {
        # Check if training dataset is gpb.Dataset or not
        if (!gpb.check.r6.class(object = train_set, name = "gpb.Dataset")) {
          stop("gpb.Booster: Can only use gpb.Dataset as training data")
        }
        train_set_handle <- train_set$.__enclos_env__$private$get_handle()
        params <- modifyList(params, train_set$get_params())
        params_str <- gpb.params2str(params = params)
        
        if (!is.null(gp_model)) { # has gp_model
          
          train_set$construct()
          
          if (gp_model$get_num_data() != train_set$dim()[1]) {
            stop("gpb.Booster: Number of data points in gp_model and train_set are not equal")
          }
          
          private$has_gp_model <- TRUE
          private$gp_model <- gp_model
          private$gp_model$set_used_in_gpboost_algorithm()
          # Store booster handle
          handle <- .Call(
            LGBM_GPBoosterCreate_R
            , train_set_handle
            , params_str
            , gp_model$.__enclos_env__$private$get_handle()
          )
          
        } else { # No gp_model
          # Store booster handle
          handle <- .Call(
            LGBM_BoosterCreate_R
            , train_set_handle
            , params_str
          )
        }
        
        # Create private booster information
        private$train_set <- train_set
        private$train_set_version <- train_set$.__enclos_env__$private$version
        private$num_dataset <- 1L
        private$init_predictor <- train_set$.__enclos_env__$private$predictor
        
        # Check if predictor is existing
        if (!is.null(private$init_predictor)) {
          
          # Merge booster
          .Call(
            LGBM_BoosterMerge_R
            , handle
            , private$init_predictor$.__enclos_env__$private$handle
          )
          
        }
        
        # Check current iteration
        private$is_predicted_cur_iter <- c(private$is_predicted_cur_iter, FALSE)
        
      } else if (!is.null(modelfile)) {
        
        # Do we have a model file as character?
        if (!is.character(modelfile)) {
          stop("gpb.Booster: Can only use a string as model file path")
        }
        
        ## Does it have a gp_model?
        con <- file(modelfile)
        has_gp_model <- read.table(con,skip=1,nrow=1)
        if (paste0(as.vector(has_gp_model),collapse = "")=="has_gp_model:1,") {
          
          private$has_gp_model = TRUE
          save_data = RJSONIO::fromJSON(content=modelfile)
          # Create booster from string
          handle <- .Call(
            LGBM_BoosterLoadModelFromString_R
            , save_data[["booster_str"]]
          )
          if (!is.null(save_data[["raw_data"]])) {
            
            init_score_loaded <- save_data[["raw_data"]]$init_score
            if (!is.null(init_score_loaded)) {
              init_score_loaded <- as.vector(unlist(init_score_loaded))
            }
            private$train_set <- gpb.Dataset(
              data = matrix(unlist(save_data[["raw_data"]]$data),
                            nrow = length(save_data[["raw_data"]]$data),
                            byrow = TRUE),
              label = save_data[["raw_data"]]$label,
              init_score = init_score_loaded)
            save_data[["gp_model_str"]][["y"]] <- save_data[["raw_data"]]$label
            
          } else {
            
            if (save_data[["gp_model_str"]][["likelihood"]] == "gaussian" & 
                save_data[["gp_model_str"]][["gp_approx"]] != "vecchia_latent") {
              private$residual_loaded_from_file <- save_data[["residual"]]
              save_data[["gp_model_str"]][["y"]] <- save_data[["residual"]]
            } else {
              private$fixed_effect_train_loaded_from_file <- save_data[["fixed_effect_train"]]
              private$label_loaded_from_file <- save_data[["label"]]
              save_data[["gp_model_str"]][["offset"]] <- save_data[["fixed_effect_train"]]
              save_data[["gp_model_str"]][["y"]] <- save_data[["label"]]
            }
            private$gp_model_prediction_data_loaded_from_file <- TRUE
          }
          private$num_features_train_loaded_from_file <- save_data[["num_features_train"]]
          private$gp_model <- gpb.GPModel$new(model_list = save_data[["gp_model_str"]])
          private$gp_model$set_used_in_gpboost_algorithm()
          private$gp_model$.__enclos_env__$private$model_fitted <- FALSE
          private$gp_model_pars_of_iteration_loaded_from_file <- gpb.gp.model.pars.of.iteration(save_data)
          
        } else { # has no gp_model
          
          # Create booster from model
          handle <- .Call(
            LGBM_BoosterCreateFromModelfile_R
            , modelfile
          )
          
        }
        
      } else if (!is.null(model_str)) {
        # Create booster from string
        
        # Do we have a model_str as character?
        if (!is.character(model_str)) {
          stop("gpb.Booster: Can only use a string as model_str")
        }
        
        if (substr(model_str, 20, 20) == "1") {
          # has gp_model
          
          private$has_gp_model = TRUE
          save_data = RJSONIO::fromJSON(content = model_str)
          # Create booster from string
          handle <- .Call(
            LGBM_BoosterLoadModelFromString_R
            , save_data[["booster_str"]]
          )
          if (!is.null(save_data[["raw_data"]])) {
            
            init_score_loaded <- save_data[["raw_data"]]$init_score
            if (!is.null(init_score_loaded)) {
              init_score_loaded <- as.vector(unlist(init_score_loaded))
            }
            private$train_set <- gpb.Dataset(
              data = matrix(unlist(save_data[["raw_data"]]$data),
                            nrow = length(save_data[["raw_data"]]$data),
                            byrow = TRUE),
              label = save_data[["raw_data"]]$label,
              init_score = init_score_loaded)
            save_data[["gp_model_str"]][["y"]] <- save_data[["raw_data"]]$label
            
          } else {
            
            if (save_data[["gp_model_str"]][["likelihood"]] == "gaussian" & 
                save_data[["gp_model_str"]][["gp_approx"]] != "vecchia_latent") {
              private$residual_loaded_from_file <- save_data[["residual"]]
              save_data[["gp_model_str"]][["y"]] <- save_data[["residual"]]
            } else {
              private$fixed_effect_train_loaded_from_file <- save_data[["fixed_effect_train"]]
              private$label_loaded_from_file <- save_data[["label"]]
              save_data[["gp_model_str"]][["offset"]] <- save_data[["fixed_effect_train"]]
              save_data[["gp_model_str"]][["y"]] <- save_data[["label"]]
            }
            private$gp_model_prediction_data_loaded_from_file <- TRUE
          }
          private$num_features_train_loaded_from_file <- save_data[["num_features_train"]]
          private$gp_model <- gpb.GPModel$new(model_list = save_data[["gp_model_str"]])
          private$gp_model$set_used_in_gpboost_algorithm()
          private$gp_model$.__enclos_env__$private$model_fitted <- FALSE
          private$gp_model_pars_of_iteration_loaded_from_file <- gpb.gp.model.pars.of.iteration(save_data)
          
        } else { # has no gp_model
          
          handle <- .Call(
            LGBM_BoosterLoadModelFromString_R
            , model_str
          )
        }
        
      } else {
        
        # Booster non existent
        stop(
          "gpb.Booster: Need at least either training dataset, "
          , "model file, or model_str to create booster instance"
        )
        
      }
      
      # Check whether the handle was created properly if it was not stopped earlier by a stop call
      if (isTRUE(gpb.is.null.handle(x = handle))) {
        
        stop("gpb.Booster: cannot create Booster handle")
        
      } else {
        
        # Create class
        class(handle) <- "gpb.Booster.handle"
        private$handle <- handle
        private$num_class <- 1L
        .Call(
          LGBM_BoosterGetNumClasses_R
          , private$handle
          , private$num_class
        )
        
      }
      
      self$params <- params
      
      if (!is.null(self$params[["objective"]])) {
        if (self$params[["objective"]] %in% c("mean_scale_regression", "gaussian_heteroscedastic")) {
          private$is_mean_scale_regression <- TRUE
        }
      }
      
      return(invisible(NULL))
      
    },
    
    # Set training data name
    set_train_data_name = function(name) {
      
      # Set name
      private$name_train_set <- name
      return(invisible(self))
      
    },
    
    # Add validation data
    add_valid = function(data, name, valid_set_gp = NULL, use_gp_model_for_validation = TRUE) {
      
      # Check if data is gpb.Dataset
      if (!gpb.check.r6.class(object = data, name = "gpb.Dataset")) {
        stop("gpb.Booster.add_valid: Can only use gpb.Dataset as validation data")
      }
      
      # Check if predictors are identical
      if (!identical(data$.__enclos_env__$private$predictor, private$init_predictor)) {
        stop(
          "gpb.Booster.add_valid: Failed to add validation data; "
          , "you should use the same predictor for these data"
        )
      }
      
      # Check if names are character
      if (!is.character(name)) {
        stop("gpb.Booster.add_valid: Can only use characters as data name")
      }
      
      # Add validation data to booster
      .Call(
        LGBM_BoosterAddValidData_R
        , private$handle
        , data$.__enclos_env__$private$get_handle()
      )
      
      # Store private information
      private$valid_sets <- c(private$valid_sets, data)
      private$name_valid_sets <- c(private$name_valid_sets, name)
      private$num_dataset <- private$num_dataset + 1L
      private$is_predicted_cur_iter <- c(private$is_predicted_cur_iter, FALSE)
      
      # Note: Validation using the GP model is only done in R if there are custom evaluation functions in feval, 
      #        otherwise it is directly done in C++. See the function Eval() in regression_metric.hpp
      if (private$has_gp_model) {
        
        private$use_gp_model_for_validation <- use_gp_model_for_validation
        
        if (use_gp_model_for_validation) {
          
          if (!is.null(valid_set_gp)) {
            if (!is.list(valid_set_gp)) {
              stop("gpb.Booster.add_valid: Can only use lists as valid_set_gp")
            }
            private$valid_sets_gp <- append(private$valid_sets_gp, list(valid_set_gp))
          }
          
        }
        
      } else {
        private$use_gp_model_for_validation <- FALSE
      }
      
      return(invisible(self))
      
    },
    
    # Reset parameters of booster
    reset_parameter = function(params, ...) {
      
      if (methods::is(self$params, "list")) {
        params <- modifyList(self$params, params)
      }
      
      params <- modifyList(params, list(...))
      params_str <- gpb.params2str(params = params)
      .Call(
        LGBM_BoosterResetParameter_R
        , private$handle
        , params_str
      )
      self$params <- params
      
      return(invisible(self))
      
    },
    
    # Perform boosting update iteration
    update = function(train_set = NULL, fobj = NULL) {
      
      if (is.null(train_set)) {
        if (private$train_set$.__enclos_env__$private$version != private$train_set_version) {
          train_set <- private$train_set
        }
      }
      
      # Check if training set is not null
      if (!is.null(train_set)) {
        
        # Check if training set is gpb.Dataset
        if (!gpb.check.r6.class(object = train_set, name = "gpb.Dataset")) {
          stop("gpb.Booster.update: Only can use gpb.Dataset as training data")
        }
        
        # Check if predictors are identical
        if (!identical(train_set$predictor, private$init_predictor)) {
          stop("gpb.Booster.update: Change train_set failed, you should use the same predictor for these data")
        }
        
        # Reset training data on booster
        .Call(
          LGBM_BoosterResetTrainingData_R
          , private$handle
          , train_set$.__enclos_env__$private$get_handle()
        )
        
        # Store private train set
        private$train_set <- train_set
        private$train_set_version <- train_set$.__enclos_env__$private$version
        
      }
      
      # Check if objective is empty
      if (is.null(fobj)) {
        if (private$set_objective_to_none) {
          stop("gpb.Booster.update: cannot update due to null objective function")
        }
        # Boost iteration from known objective
        .Call(
          LGBM_BoosterUpdateOneIter_R
          , private$handle
        )
        
      } else {
        
        # Check if objective is function
        if (!is.function(fobj)) {
          stop("gpb.Booster.update: fobj should be a function")
        }
        if (!private$set_objective_to_none) {
          self$reset_parameter(params = list(objective = "none"))
          private$set_objective_to_none <- TRUE
        }
        # Perform objective calculation
        gpair <- fobj(private$inner_predict(1L), private$train_set)
        
        # Check for gradient and hessian as list
        if (is.null(gpair$grad) || is.null(gpair$hess)) {
          stop("gpb.Booster.update: custom objective should
            return a list with attributes (hess, grad)")
        }
        
        # Return custom boosting gradient/hessian
        .Call(
          LGBM_BoosterUpdateOneIterCustom_R
          , private$handle
          , gpair$grad
          , gpair$hess
          , length(gpair$grad)
        )
        
      }
      
      # Loop through each iteration
      for (i in seq_along(private$is_predicted_cur_iter)) {
        private$is_predicted_cur_iter[[i]] <- FALSE
      }
      
      return(invisible(self))
      
    },
    
    # Return one iteration behind
    rollback_one_iter = function() {
      
      # Return one iteration behind
      .Call(
        LGBM_BoosterRollbackOneIter_R
        , private$handle
      )
      
      # Loop through each iteration
      for (i in seq_along(private$is_predicted_cur_iter)) {
        private$is_predicted_cur_iter[[i]] <- FALSE
      }
      
      return(invisible(self))
      
    },
    
    # Set the covariance and auxiliary parameters of the gp_model to their values after an iteration
    #   of the current training (e.g., the best iteration of early stopping)
    set_gp_model_pars_of_iteration = function(num_iteration) {
      
      if (isTRUE(private$has_gp_model)) {
        .Call(
          LGBM_GPBoosterSetGPModelParsOfIteration_R
          , private$handle
          , as.integer(num_iteration)
        )
        for (i in seq_along(private$is_predicted_cur_iter)) {
          private$is_predicted_cur_iter[[i]] <- FALSE
        }
      }
      
      return(invisible(self))
      
    },
    
    # Get current iteration
    current_iter = function() {
      
      cur_iter <- integer(1L)
      .Call(
        LGBM_BoosterGetCurrentIteration_R
        , private$handle
        , cur_iter
      )
      return(cur_iter)
      
    },
    
    # Get upper bound
    upper_bound = function() {
      
      upper_bound <- numeric(1L)
      .Call(
        LGBM_BoosterGetUpperBoundValue_R
        , private$handle
        , upper_bound
      )
      return(upper_bound)
      
    },
    
    # Get lower bound
    lower_bound = function() {
      
      lower_bound <- numeric(1L)
      .Call(
        LGBM_BoosterGetLowerBoundValue_R
        , private$handle
        , lower_bound
      )
      return(lower_bound)
      
    },
    
    # Evaluate data on metrics
    eval = function(data, name, feval = NULL) {
      
      # Check if dataset is gpb.Dataset
      if (!gpb.check.r6.class(object = data, name = "gpb.Dataset")) {
        stop("gpb.Booster.eval: Can only use gpb.Dataset to eval")
      }
      
      # Check for identical data
      data_idx <- 0L
      if (identical(data, private$train_set)) {
        data_idx <- 1L
      } else {
        
        # Check for validation data
        if (length(private$valid_sets) > 0L) {
          
          # Loop through each validation set
          for (i in seq_along(private$valid_sets)) {
            
            # Check for identical validation data with training data
            if (identical(data, private$valid_sets[[i]])) {
              
              # Found identical data, skip
              data_idx <- i + 1L
              break
              
            }
            
          }
          
        }
        
      }
      
      # Check if evaluation was not done
      if (data_idx == 0L) {
        
        # Add validation data by name
        self$add_valid(data, name)
        data_idx <- private$num_dataset
        
      }
      
      # Evaluate data
      return(
        private$inner_eval(
          data_name = name
          , data_idx = data_idx
          , feval = feval
        )
      )
      
    },
    
    # Evaluation training data
    eval_train = function(feval = NULL) {
      return(private$inner_eval(private$name_train_set, 1L, feval))
    },
    
    # Evaluation validation data
    eval_valid = function(feval = NULL) {
      
      # Create ret list
      ret <- list()
      
      # Check if validation is empty
      if (length(private$valid_sets) <= 0L) {
        return(ret)
      }
      
      # Loop through each validation set
      for (i in seq_along(private$valid_sets)) {
        ret <- append(
          x = ret
          , values = private$inner_eval(private$name_valid_sets[[i]], i + 1L, feval)
        )
      }
      
      return(ret)
      
    },
    
    # Save model
    save_model = function(filename, start_iteration = NULL, num_iteration = NULL,
                          feature_importance_type = 0L, save_raw_data = FALSE, ...) {
      
      if (is.null(start_iteration)) {
        start_iteration <- 0L
      }
      num_iteration <- private$num_iteration_or_default(num_iteration, start_iteration)
      
      # Save gp_model
      if (private$has_gp_model) {
        
        model_str <- self$save_model_to_string(start_iteration = start_iteration,
                                               num_iteration = num_iteration, 
                                               feature_importance_type = feature_importance_type,
                                               save_raw_data = save_raw_data)
        write(model_str, file=filename)
        
        
      } else {# has no gp_model
        
        # Save booster model
        .Call(
          LGBM_BoosterSaveModel_R
          , private$handle
          , as.integer(num_iteration)
          , as.integer(feature_importance_type)
          , filename
        )
      }
      
      return(invisible(self))
    },
    
    # Save model to string
    save_model_to_string = function(start_iteration = NULL, num_iteration = NULL,
                                    feature_importance_type = 0L, save_raw_data = FALSE, ...) {
      
      if (is.null(start_iteration)) {
        start_iteration <- 0L
      }
      num_iteration <- private$num_iteration_or_default(num_iteration, start_iteration)
      
      bst_model_str <- .Call(
        LGBM_BoosterSaveModelToString_R
        , private$handle
        , as.integer(start_iteration)
        , as.integer(num_iteration)
        , as.integer(feature_importance_type)
      )
      
      if (private$has_gp_model) {
        
        # The data on which the predictions of the gp_model are conditioned is saved as training data
        cond_data <- private$gp_model_conditioning_data()
        if (is.null(cond_data$data)) {
          stop("Cannot save to file or string when " , sQuote("free_raw_data = TRUE"), ".",
               " Set ", sQuote("free_raw_data = FALSE"), " when you construct the gpb.Dataset")
        }
        # The saved covariance parameters are those of the iteration whose trees are saved (if available)
        restore_gp_model_pars <- private$set_gp_model_pars_for_trees(start_iteration, num_iteration)
        if (!is.null(restore_gp_model_pars)) {
          on.exit(restore_gp_model_pars(), add = TRUE)
        }
        save_data <- list()
        save_data[["has_gp_model"]] <- 1L
        save_data[["booster_str"]] <- bst_model_str
        save_data[["gp_model_str"]] <- private$gp_model$model_to_list(include_response_data = FALSE)
        # The number of training features is needed for fidelity-specific means, also when the raw data is not saved
        save_data[["num_features_train"]] <- private$num_features_train()

        if (save_raw_data) {
          
          save_data[["raw_data"]] <- list()
          save_data[["raw_data"]][["label"]] <- as.vector(cond_data$label)
          # The offset supplied as 'init_score' to gpb.Dataset() for the training data is not part of the
          #   tree ensemble and thus has to be saved separately
          save_data[["raw_data"]][["init_score"]] <- cond_data$init_score
          save_data[["raw_data"]][["data"]] <- cond_data$data
          if (is.matrix(save_data[["raw_data"]][["data"]])) {
            if (dim(save_data[["raw_data"]][["data"]])[2] == 1) {
              save_data[["raw_data"]][["data"]] <- as.vector(save_data[["raw_data"]][["data"]])
            }
          }
          # The parameters of all saved iterations, so that a loaded model uses those of the iteration whose trees are used
          save_data[["gp_model_pars_of_iteration"]] <- private$gp_model_pars_of_iterations(start_iteration, num_iteration)
          
        } else {# do not save raw_data
          
          predictor <- Predictor$new(private$handle, ...)
          fixed_effect_train <- private$fixed_effect_conditioning_data(predictor, start_iteration, num_iteration,
                                                                       header = FALSE)
          if (private$gp_model$get_likelihood_name() == "gaussian" &
              private$gp_model$.__enclos_env__$private$gp_approx != "vecchia_latent") {
            residual = cond_data$label - fixed_effect_train
            save_data[["residual"]] <- as.vector(residual)
          } else {
            save_data[["fixed_effect_train"]] <- as.vector(fixed_effect_train)
            save_data[["label"]] <- as.vector(cond_data$label)
          }
          
        }# end !save_raw_data
        
        model_str <- RJSONIO::toJSON(save_data, digits=17)
        
      } else {# has no gp_model
        
        model_str <- bst_model_str
        
      }
      
      return(model_str)
      
    },
    
    # Dump model in memory
    dump_model = function(num_iteration = NULL, feature_importance_type = 0L) {
      
      # Check if number of iteration is non existent
      if (is.null(num_iteration)) {
        num_iteration <- self$best_iter
      }
      
      model_str <- .Call(
        LGBM_BoosterDumpModel_R
        , private$handle
        , as.integer(num_iteration)
        , as.integer(feature_importance_type)
      )
      
      return(model_str)
      
    },
    
    # Predict training data random effects for the associated GPModel
    predict_training_data_random_effects = function(predict_var = FALSE,
                                                    start_iteration = NULL,
                                                    num_iteration = NULL,
                                                    header = FALSE,
                                                    ...) {

      if (!private$has_gp_model) {
        stop("predict_training_data_random_effects.gpb.Booster: Booster has no gp_model")
      }
      if (private$gp_model$get_likelihood_name() == "gaussian" &
          private$gp_model$.__enclos_env__$private$gp_approx != "vecchia_latent") {
        stop("predict_training_data_random_effects.gpb.Booster is currently only implemented for non-Gaussian likelihoods")
      }
      if (is.null(private$gp_model_conditioning_data()$data)) {
        stop("predict_training_data_random_effects.gpb.Booster: cannot calculate training fixed effects. Set ",
             sQuote("free_raw_data = FALSE"), " when you construct the gpb.Dataset")
      }
      if (is.null(start_iteration)) {
        start_iteration <- 0L
      }
      num_iteration <- private$num_iteration_or_default(num_iteration, start_iteration)
      restore_gp_model_pars <- private$set_gp_model_pars_for_trees(start_iteration, num_iteration)
      if (!is.null(restore_gp_model_pars)) {
        on.exit(restore_gp_model_pars(), add = TRUE)
      }

      predictor <- Predictor$new(
        modelfile = private$handle
        , params = list(...)
      )
      fixed_effect_train <- private$fixed_effect_conditioning_data(predictor, start_iteration, num_iteration, header)

      return(private$gp_model$predict_training_data_random_effects(predict_var = predict_var,
                                                                   offset = fixed_effect_train))
    },

    # Replace the data on which the predictions of the gp_model are conditioned without changing the tree ensemble
    #   and the parameters of the gp_model
    set_conditioning_data = function(data,
                                     label,
                                     group_data = NULL,
                                     group_rand_coef_data = NULL,
                                     gp_coords = NULL,
                                     gp_rand_coef_data = NULL,
                                     cluster_ids = NULL,
                                     offset = NULL,
                                     weights = NULL,
                                     additional_likelihood_data = NULL) {

      if (!private$has_gp_model) {
        stop("set_conditioning_data.gpb.Booster: Booster has no gp_model")
      }
      if (!(is.matrix(data) || methods::is(data, "dgCMatrix"))) {
        stop("set_conditioning_data.gpb.Booster: Can only use a ", sQuote("matrix"), " or a ",
             sQuote("dgCMatrix"), " as ", sQuote("data"))
      }
      if (!(is.vector(label) || (is.matrix(label) && dim(label)[2] == 1))) {
        stop("set_conditioning_data.gpb.Booster: Can only use ", sQuote("vector"), " as ", sQuote("label"))
      }
      label <- as.vector(label)
      if (nrow(data) != length(label)) {
        stop("set_conditioning_data.gpb.Booster: Number of rows of ", sQuote("data"), " does not match the length of ",
             sQuote("label"))
      }
      num_sets_fe <- private$gp_model$.__enclos_env__$private$num_sets_fe
      if (!is.null(offset)) {
        offset <- as.vector(offset)
        if (length(offset) != length(label) * num_sets_fe) {
          stop("set_conditioning_data.gpb.Booster: Length of ", sQuote("offset"), " is incorrect. Expected ",
               length(label) * num_sets_fe, " (= number of data points * number of fixed-effect sets)")
        }
      }
      if (private$gp_model$has_fidelity_specific_mean()) {
        if (is.null(gp_coords)) {
          stop("set_conditioning_data.gpb.Booster: ", sQuote("gp_coords"), " is missing")
        }
        data <- private$add_fidelity_feature(data, gp_coords)
      } else {
        # Models saved with versions before 1.8.0 do not contain the number of features
        num_features_train <- private$num_features_train()
        if (!is.null(num_features_train) && ncol(data) != num_features_train) {
          stop("set_conditioning_data.gpb.Booster: Number of columns of ", sQuote("data"), " (", ncol(data),
               ") does not match the number of features of the Booster (", num_features_train, ")")
        }
      }
      # The fixed effects of the tree ensemble at the new data are passed to the gp_model when making predictions
      private$gp_model$.__enclos_env__$private$replace_conditioning_data(
        y = label, group_data = group_data, group_rand_coef_data = group_rand_coef_data, gp_coords = gp_coords,
        gp_rand_coef_data = gp_rand_coef_data, cluster_ids = cluster_ids, X = NULL, offset = NULL,
        weights = weights, additional_likelihood_data = additional_likelihood_data)
      private$conditioning_data <- list(data = data, label = label, init_score = offset)
      return(invisible(self))
    },

    # Predict on new data
    predict = function(data,
                       start_iteration = NULL,
                       num_iteration = NULL,
                       pred_latent = FALSE,
                       predleaf = FALSE,
                       predcontrib = FALSE,
                       header = FALSE,
                       reshape = FALSE,
                       group_data_pred = NULL,
                       group_rand_coef_data_pred = NULL,
                       gp_coords_pred = NULL,
                       gp_rand_coef_data_pred = NULL,
                       cluster_ids_pred = NULL,
                       predict_cov_mat = FALSE,
                       predict_var = FALSE,
                       sample_posterior = FALSE,
                       num_post_samples = 100,
                       cov_pars = NULL,
                       offset_pred = NULL,
                       ignore_gp_model = FALSE,
                       rawscore = NULL,
                       vecchia_pred_type = NULL,
                       num_neighbors_pred = NULL,
                       type = NULL,
                       ...) {
      
      if (!is.null(type)) {
        if (type != "contrib") stop("only type = 'contrib' is currently supported ")
        predcontrib = TRUE
      }
      if (!is.null(rawscore)) {
        stop("predict: The argument 'raw_score' is discontinued. 
             Use the renamed equivalent argument 'pred_latent' instead")
      }
      if (!is.null(vecchia_pred_type)) {
        stop("predict: The argument 'vecchia_pred_type' is discontinued. 
             Use the function 'set_prediction_data' to specify this")
      }
      if (!is.null(num_neighbors_pred)) {
        stop("predict: The argument 'num_neighbors_pred' is discontinued. 
             Use the function 'set_prediction_data' to specify this")
      }
      
      if (is.null(start_iteration)) {
        start_iteration <- 0L
      }
      num_iteration <- private$num_iteration_or_default(num_iteration, start_iteration)
      
      # Predict on new data
      params <- list(...)
      if (private$has_gp_model && private$gp_model$has_fidelity_specific_mean()) {
        data <- private$add_fidelity_feature(data, gp_coords_pred)
      }
      predictor <- Predictor$new(
        modelfile = private$handle
        , params = params
      )
      
      if (private$has_gp_model & !predcontrib & !ignore_gp_model) {
        
        # The covariance parameters are those of the iteration whose trees are used (if available)
        restore_gp_model_pars <- private$set_gp_model_pars_for_trees(start_iteration, num_iteration)
        if (!is.null(restore_gp_model_pars)) {
          on.exit(restore_gp_model_pars(), add = TRUE)
        }

        cond_data <- private$gp_model_conditioning_data()
        if (is.null(cond_data$data) & !private$gp_model_prediction_data_loaded_from_file) {
          stop("predict: cannot make predictions for random effects.
                Set ", sQuote("free_raw_data = FALSE"), " when you construct the gpb.Dataset")
        } else if (is.null(cond_data$data) & private$gp_model_prediction_data_loaded_from_file) {
          if (start_iteration != 0L) {
            stop("predict: cannot use the option ", sQuote("start_iteration")," after loading 
                 from file without raw data. Set ", sQuote("save_raw_data = TRUE"), " when you save the model")
          }
        }
        
        random_effect_mean <- NA
        pred_var_cov <- NA
        response_mean <- NA
        response_var <- NA
        posterior_samples <- NA
        # Latent predictions of the additional location parameter blocks of likelihoods with several parameters
        extra_suffixes <- private$gp_model$.__enclos_env__$private$extra_fe_block_suffixes
        fixed_effect_extra <- rep(list(NA), length(extra_suffixes))
        random_effect_mean_extra <- rep(list(NA), length(extra_suffixes))
        pred_var_extra <- rep(list(NA), length(extra_suffixes))

        if(private$gp_model$get_likelihood_name() == "gaussian" & 
           private$gp_model$.__enclos_env__$private$gp_approx != "vecchia_latent"){
          
          # Either use the conditioning data or the residual loaded from file
          if (private$gp_model_prediction_data_loaded_from_file & is.null(cond_data$data)) {
            # Do not use raw_data but saved residual
            residual = private$residual_loaded_from_file
          } else {
            fixed_effect_train <- private$fixed_effect_conditioning_data(predictor, start_iteration, num_iteration, header)
            residual = cond_data$label - fixed_effect_train
          }
          
          # Note: we need to provide the response variable y as this was not saved
          #   in the gp_model ("in C++") for Gaussian data but was overwritten during training
          random_effect_pred = private$gp_model$predict( y = residual
                                                         , group_data_pred = group_data_pred
                                                         , group_rand_coef_data_pred = group_rand_coef_data_pred
                                                         , gp_coords_pred = gp_coords_pred
                                                         , gp_rand_coef_data_pred = gp_rand_coef_data_pred
                                                         , cluster_ids_pred = cluster_ids_pred
                                                         , predict_cov_mat = predict_cov_mat
                                                         , predict_var = predict_var
                                                         , sample_posterior = sample_posterior
                                                         , num_post_samples = num_post_samples
                                                         , cov_pars = cov_pars
                                                         , X_pred = NULL
                                                         , predict_response = !pred_latent )
          fixed_effect = predictor$predict( data = data
                                            , start_iteration = start_iteration
                                            , num_iteration = num_iteration
                                            , rawscore = TRUE
                                            , predleaf = FALSE
                                            , predcontrib = FALSE
                                            , header = header
                                            , reshape = FALSE )
          
          if (length(fixed_effect) != length(random_effect_pred$mu)){
            warning("Number of data points in fixed effect (tree ensemble) and random effect are not equal")
          }
          
          if (!is.null(offset_pred)) {
            if (length(fixed_effect) != length(offset_pred)){
              stop("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
            }
            fixed_effect <- fixed_effect + offset_pred
          }
          
          if (pred_latent) {
            random_effect_mean <- random_effect_pred$mu
            if(predict_cov_mat){
              pred_var_cov <- random_effect_pred$cov
            } else if(predict_var){
              pred_var_cov <- random_effect_pred$var
            }
            if (sample_posterior) {
              posterior_samples <- sweep(random_effect_pred$posterior_samples, 1L, fixed_effect, "+")
            }
          } 
          else {
            response_mean <- random_effect_pred$mu + fixed_effect
            if(predict_cov_mat){
              response_var <- random_effect_pred$cov
            } else if(predict_var){
              response_var <- random_effect_pred$var
            }
            if (sample_posterior) {
              posterior_samples <- random_effect_pred$posterior_samples + fixed_effect
            }
            fixed_effect <- NULL
          }
          
        }# end Gaussian likelihood
        else{# non-Gaussian likelihood
          
          y <- NULL
          # Either use the conditioning data or the fixed effects and the label loaded from file
          if (private$gp_model_prediction_data_loaded_from_file & is.null(cond_data$data)) {
            # Do not use raw_data but used saved fixed_effect_train and label
            fixed_effect_train = private$fixed_effect_train_loaded_from_file
            y <- private$label_loaded_from_file
          } else {
            fixed_effect_train <- private$fixed_effect_conditioning_data(predictor, start_iteration, num_iteration, header)
            if (private$gp_model$.__enclos_env__$private$model_has_been_loaded_from_saved_file){
              # The label is never saved in the gp_model, so we need to provide it to the predict function when the model as loaded from file
              y <- cond_data$label
            }
          }
          
          fixed_effect = predictor$predict( data = data
                                            , start_iteration = start_iteration
                                            , num_iteration = num_iteration
                                            , rawscore = TRUE
                                            , predleaf = FALSE
                                            , predcontrib = FALSE
                                            , header = header
                                            , reshape = FALSE )
          
          if (pred_latent) {

            nsf <- private$gp_model$.__enclos_env__$private$num_sets_fe
            if (nsf > 1) {
              np <- length(fixed_effect) / nsf
              if (!is.null(offset_pred)) {
                if (length(fixed_effect) != length(offset_pred)){
                  stop("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
                }
              }
              # The tree ensemble predictions of the location parameter blocks alternate, row k = block k
              fixed_effect_blocks <- matrix(fixed_effect, nrow = nsf)
              if (!is.null(offset_pred)) {
                fixed_effect_blocks <- fixed_effect_blocks + matrix(offset_pred, nrow = nsf, byrow = TRUE)
              }
              fixed_effect <- fixed_effect_blocks[1, ]
              for (k in seq_len(nsf - 1L)) {
                fixed_effect_extra[[k]] <- fixed_effect_blocks[k + 1L, ]
              }
            } else if (!is.null(offset_pred)) {
              if (length(fixed_effect) != length(offset_pred)){
                stop("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
              }
              fixed_effect <- fixed_effect + offset_pred
            }
            
            # Note: we don't need to provide the response variable y as this is saved
            #   in the gp_model ("in C++") for non-Gaussian data. y is only not NULL when
            #   the model was loaded from a file
            random_effect_pred = private$gp_model$predict( group_data_pred = group_data_pred
                                                          , group_rand_coef_data_pred = group_rand_coef_data_pred
                                                          , gp_coords_pred = gp_coords_pred
                                                          , gp_rand_coef_data_pred = gp_rand_coef_data_pred
                                                          , cluster_ids_pred = cluster_ids_pred
                                                          , predict_cov_mat = predict_cov_mat
                                                          , predict_var = predict_var
                                                          , sample_posterior = sample_posterior
                                                          , num_post_samples = num_post_samples
                                                          , cov_pars = cov_pars
                                                          , X_pred = NULL
                                                          , predict_response = FALSE
                                                          , offset = fixed_effect_train
                                                          , y = y )
            
            if (length(fixed_effect) != length(random_effect_pred$mu)){
              warning("Number of data points in fixed effect (tree ensemble) and random effect are not equal")
            }

            random_effect_mean <- random_effect_pred$mu
            if(predict_cov_mat){
              pred_var_cov <- random_effect_pred$cov
            } else if(predict_var){
              pred_var_cov <- random_effect_pred$var
            }
            for (k in seq_along(extra_suffixes)) {
              random_effect_mean_extra[[k]] <- random_effect_pred[[paste0("mu", extra_suffixes[k])]]
              if (predict_var) {
                pred_var_extra[[k]] <- random_effect_pred[[paste0("var", extra_suffixes[k])]]
              }
            }
            if (sample_posterior) {
              posterior_samples <- sweep(random_effect_pred$posterior_samples, 1L, fixed_effect, "+")
            }

          }# end pred_latent
          else {# predict response variable for non-Gaussian data
            nsf <- private$gp_model$.__enclos_env__$private$num_sets_fe
            if (nsf > 1) {
              np <- length(fixed_effect) / nsf
              fixed_effect <- fixed_effect[as.vector(sapply(1:nsf, function(k) (1:np) * nsf - nsf + k))] # one block of predictions per location parameter
            }
            if (!is.null(offset_pred)) {
              if (length(fixed_effect) != length(offset_pred)){
                stop("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
              }
              fixed_effect <- fixed_effect + offset_pred
            }
            pred_resp <- private$gp_model$predict( group_data_pred = group_data_pred
                                                  , group_rand_coef_data_pred = group_rand_coef_data_pred
                                                  , gp_coords_pred = gp_coords_pred
                                                  , gp_rand_coef_data_pred = gp_rand_coef_data_pred
                                                  , cluster_ids_pred = cluster_ids_pred
                                                  , predict_cov_mat = predict_cov_mat
                                                  , predict_var = predict_var
                                                  , sample_posterior = sample_posterior
                                                  , num_post_samples = num_post_samples
                                                  , cov_pars = cov_pars
                                                  , X_pred = NULL
                                                  , predict_response = TRUE
                                                  , offset = fixed_effect_train
                                                  , offset_pred = fixed_effect
                                                  , y = y )
            
            response_mean <-  pred_resp$mu
            response_var <-  pred_resp$var
            fixed_effect <- NA
            if (sample_posterior) {
              posterior_samples <- pred_resp$posterior_samples
            }
            
          }# end not pred_latent
          
        }# end non-Gaussian data
        
        result <- list(fixed_effect = fixed_effect,
                       random_effect_mean = random_effect_mean,
                       random_effect_cov = pred_var_cov,
                       response_mean = response_mean,
                       response_var = response_var,
                       posterior_samples = posterior_samples)
        for (k in seq_along(extra_suffixes)) {
          result[[paste0("fixed_effect", extra_suffixes[k])]] <- fixed_effect_extra[[k]]
          result[[paste0("random_effect_mean", extra_suffixes[k])]] <- random_effect_mean_extra[[k]]
          result[[paste0("random_effect_cov", extra_suffixes[k])]] <- pred_var_extra[[k]]
        }
        return(result)

      }# end GPBoost prediction
      else if (private$is_mean_scale_regression) {
        preds <- predictor$predict(data = data, start_iteration = start_iteration
          , num_iteration = num_iteration, rawscore = pred_latent, predleaf = predleaf
          , predcontrib = predcontrib, header = header, reshape = reshape)
        npred <- length(preds) / 2
        pred_mean <- preds[(1:npred)*2 - 1]
        pred_var <- exp(preds[(1:npred)*2])
        return(list(pred_mean = pred_mean, pred_var = pred_var))
      } 
      else {# no gp_model or predcontrib or ignore_gp_model
        return(
          predictor$predict(
            data = data
            , start_iteration = start_iteration
            , num_iteration = num_iteration
            , rawscore = pred_latent
            , predleaf = predleaf
            , predcontrib = predcontrib
            , header = header
            , reshape = reshape
          )
        )
      }
    },
    
    # Transform into predictor
    to_predictor = function() {
      return(Predictor$new(modelfile = private$handle))
    },
    
    # Used for save
    raw = NA,
    
    # Save model to temporary file for in-memory saving
    save = function() {
      
      # Overwrite model in object
      self$raw <- self$save_model_to_string(NULL)
      
      return(invisible(NULL))
      
    }
    
  ),
  private = list(
    handle = NULL,
    train_set = NULL,
    num_features_train_loaded_from_file = NULL,
    name_train_set = "training",
    gp_model = NULL,
    has_gp_model = FALSE,
    valid_sets_gp = list(),
    use_gp_model_for_validation = TRUE,
    residual_loaded_from_file = NULL,
    label_loaded_from_file = NULL,
    fixed_effect_train_loaded_from_file = NULL,
    gp_model_pars_of_iteration_loaded_from_file = NULL,
    gp_model_prediction_data_loaded_from_file = FALSE,
    # Features, response variable, and offset given to 'set_conditioning_data' (NULL if it has not been called)
    conditioning_data = NULL,
    valid_sets = list(),
    name_valid_sets = list(),
    predict_buffer = list(),
    is_predicted_cur_iter = list(),
    num_class = 1L,
    num_dataset = 0L,
    init_predictor = NULL,
    eval_names = NULL,
    higher_better_inner_eval = NULL,
    set_objective_to_none = FALSE,
    train_set_version = 0L,
    is_mean_scale_regression = FALSE,
    
    # Features ('data'), response variable ('label'), and offset ('init_score') of the data on which the predictions
    #   of the gp_model are conditioned: the data given to 'set_conditioning_data', otherwise the training data
    gp_model_conditioning_data = function() {
      if (!is.null(private$conditioning_data)) {
        return(private$conditioning_data)
      }
      return(list(data = private$train_set$.__enclos_env__$private$raw_data,
                  label = private$train_set$.__enclos_env__$private$info$label,
                  init_score = private$train_set$.__enclos_env__$private$info$init_score))
    },

    # Fixed effects at the data on which the predictions of the gp_model are conditioned: the tree ensemble plus the
    #   offset, one location parameter after the other
    fixed_effect_conditioning_data = function(predictor, start_iteration, num_iteration, header) {
      cond_data <- private$gp_model_conditioning_data()
      fixed_effect <- predictor$predict( data = cond_data$data
                                         , start_iteration = start_iteration
                                         , num_iteration = num_iteration
                                         , rawscore = TRUE
                                         , predleaf = FALSE
                                         , predcontrib = FALSE
                                         , header = header
                                         , reshape = FALSE )
      nsf <- private$gp_model$.__enclos_env__$private$num_sets_fe
      if (nsf > 1) {
        nt <- length(fixed_effect) / nsf
        fixed_effect <- fixed_effect[as.vector(sapply(1:nsf, function(k) (1:nt) * nsf - nsf + k))]
      }
      # Note: 'predictor$predict()' only returns the sum of the trees. The offset supplied as 'init_score' to
      #   gpb.Dataset() for the training data is not part of the tree ensemble and needs to be added back here
      if (!is.null(cond_data$init_score)) {
        fixed_effect <- fixed_effect + cond_data$init_score
      }
      return(fixed_effect)
    },

    num_features_train = function() {
      if (!is.null(private$train_set)) {
        return(as.integer(private$train_set$dim()[2]))
      }
      return(private$num_features_train_loaded_from_file)
    },

    # The trees of independent fidelity-specific GPBoost means use the fidelity indicator, the last column of the
    #   coordinates of a two-level autoregressive multifidelity GP, as their last feature. It is appended to 'data'
    #   if 'data' does not contain it
    add_fidelity_feature = function(data, gp_coords) {
      if (!(is.matrix(data) || methods::is(data, "dgCMatrix"))) {
        stop("Independent fidelity-specific GPBoost means require prediction data to be a numeric matrix")
      }
      num_features_train <- private$num_features_train()
      if (is.null(num_features_train)) {
        stop("predict: the number of training features of the fidelity-specific GPBoost mean is not available. ",
             "Set ", sQuote("save_raw_data = TRUE"), " when you save the model")
      }
      if (ncol(data) == num_features_train - 1L) {
        fidelity <- if (!is.null(gp_coords)) {
          as.matrix(gp_coords)[, ncol(as.matrix(gp_coords))]
        } else {
          private$gp_model$get_fidelity_indicator(prediction = TRUE)
        }
        if (is.null(fidelity)) {
          stop("Independent fidelity-specific GPBoost means require 'gp_coords_pred', including the fidelity indicator")
        }
        if (length(fidelity) != nrow(data) || any(!(fidelity %in% c(0, 1)))) {
          stop("The prediction fidelity indicator must contain one value (0 or 1) for every prediction row")
        }
        data <- cbind(data, AR1_MF_fidelity = fidelity)
      } else if (ncol(data) != num_features_train) {
        stop("The number of prediction features is incompatible with the fitted fidelity-specific GPBoost mean")
      }
      return(data)
    },

    # Finalize will free up the handles
    finalize = function() {
      .Call(
        LGBM_BoosterFree_R
        , private$handle
      )
      private$handle <- NULL
      return(invisible(NULL))
    },
    
    # Number of iterations of the model whose covariance and auxiliary parameters are currently set in the gp_model, or -1
    #   if the parameters of the iterations are not available (e.g., for a model loaded from a file)
    gp_model_pars_iteration = function() {

      pars_iter <- integer(1L)
      .Call(
        LGBM_GPBoosterGetGPModelParsIteration_R
        , private$handle
        , pars_iter
      )
      return(pars_iter)

    },

    # Default of 'num_iteration': the best iteration if it exists and the trees start at the first iteration, otherwise
    #   all iterations
    num_iteration_or_default = function(num_iteration, start_iteration) {

      if (!is.null(num_iteration)) {
        return(num_iteration)
      }
      if (start_iteration <= 0L) {
        return(self$best_iter)
      }
      return(-1L)

    },

    # Number of iterations whose trees are used for a given 'num_iteration' (NULL or <= 0 means all iterations)
    num_iteration_of_trees = function(num_iteration) {

      num_iter_trees <- self$current_iter()
      if (!is.null(num_iteration) && num_iteration > 0L && num_iteration < num_iter_trees) {
        num_iter_trees <- as.integer(num_iteration)
      }
      return(num_iter_trees)

    },

    # Set the covariance and auxiliary parameters of the gp_model to their values after the iteration whose trees are used,
    #   if these are available (for a model trained in the current session or loaded from a file saved with the raw data).
    #   Returns a function that sets them back, or NULL if nothing has been changed
    set_gp_model_pars_for_trees = function(start_iteration, num_iteration) {

      if (!isTRUE(private$has_gp_model) || (!is.null(start_iteration) && start_iteration > 0L)) {
        return(NULL)
      }
      num_iter_trees <- private$num_iteration_of_trees(num_iteration)
      pars_iter <- private$gp_model_pars_iteration()
      if (pars_iter > 0L) {
        if (num_iter_trees == pars_iter) {
          return(NULL)
        }
        self$set_gp_model_pars_of_iteration(num_iter_trees)
        if (private$gp_model_pars_iteration() != num_iter_trees) {
          return(NULL)
        }
        return(function() self$set_gp_model_pars_of_iteration(pars_iter))
      }
      pars_loaded <- private$gp_model_pars_of_iteration_loaded_from_file
      if (is.null(pars_loaded) || is.null(private$train_set$.__enclos_env__$private$raw_data) ||
          nrow(pars_loaded$cov_pars) != self$current_iter() || num_iter_trees == nrow(pars_loaded$cov_pars)) {
        return(NULL)
      }
      # A loaded gp_model uses the covariance parameters 'cov_pars_loaded_from_file' for prediction
      gp_model_private <- private$gp_model$.__enclos_env__$private
      cov_pars_before <- gp_model_private$cov_pars_loaded_from_file
      gp_model_private$cov_pars_loaded_from_file <- pars_loaded$cov_pars[num_iter_trees, ]
      if (!is.null(pars_loaded$aux_pars)) {
        private$gp_model$set_optim_params(params = list(init_aux_pars = pars_loaded$aux_pars[num_iter_trees, ]))
      }
      return(function() {
        gp_model_private$cov_pars_loaded_from_file <- cov_pars_before
        if (!is.null(pars_loaded$aux_pars)) {
          private$gp_model$set_optim_params(params = list(init_aux_pars = pars_loaded$aux_pars[nrow(pars_loaded$aux_pars), ]))
        }
      })

    },

    # Covariance and auxiliary parameters of the gp_model after every saved iteration (one iteration after the other), or
    #   NULL if these are not available
    gp_model_pars_of_iterations = function(start_iteration, num_iteration) {

      if (!isTRUE(private$has_gp_model) || (!is.null(start_iteration) && start_iteration > 0L)) {
        return(NULL)
      }
      num_iter_trees <- private$num_iteration_of_trees(num_iteration)
      has_aux_pars <- private$gp_model$get_num_aux_pars() > 0L
      pars_iter <- private$gp_model_pars_iteration()
      if (pars_iter > 0L) {
        on.exit(self$set_gp_model_pars_of_iteration(pars_iter), add = TRUE)
        cov_pars <- vector("list", num_iter_trees)
        aux_pars <- vector("list", num_iter_trees)
        for (k in seq_len(num_iter_trees)) {
          self$set_gp_model_pars_of_iteration(k)
          if (private$gp_model_pars_iteration() != k) {
            return(NULL)
          }
          cov_pars[[k]] <- as.vector(private$gp_model$get_cov_pars())
          if (has_aux_pars) {
            aux_pars[[k]] <- as.vector(private$gp_model$get_aux_pars())
          }
        }
        cov_pars <- unlist(cov_pars)
        aux_pars <- unlist(aux_pars)
      } else {
        pars_loaded <- private$gp_model_pars_of_iteration_loaded_from_file
        if (is.null(pars_loaded) || nrow(pars_loaded$cov_pars) != self$current_iter()) {
          return(NULL)
        }
        cov_pars <- as.vector(t(pars_loaded$cov_pars[seq_len(num_iter_trees), , drop = FALSE]))
        if (has_aux_pars) {
          aux_pars <- as.vector(t(pars_loaded$aux_pars[seq_len(num_iter_trees), , drop = FALSE]))
        }
      }
      pars_of_iterations <- list(num_iterations = num_iter_trees, cov_pars = cov_pars)
      if (has_aux_pars) {
        pars_of_iterations[["aux_pars"]] <- aux_pars
      }
      return(pars_of_iterations)

    },

    # Predict data
    inner_predict = function(idx) {
      
      # Store data name
      data_name <- private$name_train_set
      
      # Check for id bigger than 1
      if (idx > 1L) {
        data_name <- private$name_valid_sets[[idx - 1L]]
      }
      
      # Check for unknown dataset (over the maximum provided range)
      if (idx > private$num_dataset) {
        stop("data_idx should not be greater than num_dataset")
      }
      
      # Check for prediction buffer
      if (is.null(private$predict_buffer[[data_name]])) {
        
        # Store predictions
        npred <- integer(1L)
        .Call(
          LGBM_BoosterGetNumPredict_R
          , private$handle
          , as.integer(idx - 1L)
          , npred
        )
        private$predict_buffer[[data_name]] <- numeric(npred)
        
      }
      
      # Check if current iteration was already predicted
      if (!private$is_predicted_cur_iter[[idx]]) {
        
        # Use buffer
        .Call(
          LGBM_BoosterGetPredict_R
          , private$handle
          , as.integer(idx - 1L)
          , private$predict_buffer[[data_name]]
        )
        private$is_predicted_cur_iter[[idx]] <- TRUE
      }
      
      return(private$predict_buffer[[data_name]])
    },
    
    # Get evaluation information
    get_eval_info = function() {
      
      # Check for evaluation names emptiness
      if (is.null(private$eval_names)) {
        
        # Get evaluation names
        eval_names <- .Call(
          LGBM_BoosterGetEvalNames_R
          , private$handle
        )
        
        # Check names' length
        if (length(eval_names) > 0L) {
          
          # Parse and store privately names
          private$eval_names <- eval_names
          
          # some metrics don't map cleanly to metric names, for example "ndcg@1" is just the
          # ndcg metric evaluated at the first "query result" in learning-to-rank
          metric_names <- gsub("@.*", "", eval_names)
          private$higher_better_inner_eval <- .METRICS_HIGHER_BETTER()[metric_names]
          
        }
        
      }
      
      return(private$eval_names)
      
    },
    
    # Perform inner evaluation
    inner_eval = function(data_name, data_idx, feval = NULL) {
      
      # Check for unknown dataset (over the maximum provided range)
      if (data_idx > private$num_dataset) {
        stop("data_idx should not be greater than num_dataset")
      }
      
      # Get evaluation information
      private$get_eval_info()
      
      # Prepare return
      ret <- list()
      
      # Check evaluation names existence
      if (length(private$eval_names) > 0L) {
        
        # Create evaluation values
        tmp_vals <- numeric(length(private$eval_names))
        .Call(
          LGBM_BoosterGetEval_R
          , private$handle
          , as.integer(data_idx - 1L)
          , tmp_vals
        )
        
        # Loop through all evaluation names
        for (i in seq_along(private$eval_names)) {
          
          # Store evaluation and append to return
          res <- list()
          res$data_name <- data_name
          res$name <- private$eval_names[i]
          res$value <- tmp_vals[i]
          res$higher_better <- private$higher_better_inner_eval[i]
          ret <- append(ret, list(res))
          
        }
        
      }
      
      # Check if there are evaluation metrics
      if (!is.null(feval)) {
        
        # Check if evaluation metric is a function
        if (!is.function(feval)) {
          stop("gpb.Booster.eval: feval should be a function")
        }
        
        # Prepare data
        data <- private$train_set
        
        # Check if data to assess is existing differently
        if (data_idx > 1L) {
          data <- private$valid_sets[[data_idx - 1L]]
        }
        
        # Perform function evaluation
        predval <- private$inner_predict(data_idx)
        # Note: the following is only done in R if there are custom evaluation functions in feval, 
        #        otherwise it is directly done in C++. See the function Eval() in regression_metric.hpp
        if (private$has_gp_model & private$use_gp_model_for_validation & data_idx > 1) {
          
          if (length(private$valid_sets_gp) == 0) {
            stop("gpb.Booster.add_valid: Validation data for the GP model not provided")
          }
          valid_set_gp <- private$valid_sets_gp[[data_idx-1]]
          fixed_effect_train = private$inner_predict(1)
          
          residual = private$train_set$.__enclos_env__$private$info$label-fixed_effect_train
          random_effect_pred = private$gp_model$predict(y=residual,
                                                        group_data_pred = valid_set_gp[["group_data_pred"]],
                                                        group_rand_coef_data_pred = valid_set_gp[["group_rand_coef_data_pred"]],
                                                        gp_coords_pred = valid_set_gp[["gp_coords_pred"]],
                                                        gp_rand_coef_data_pred = valid_set_gp[["gp_rand_coef_data_pred"]],
                                                        cluster_ids_pred = valid_set_gp[["cluster_ids_pred"]],
                                                        predict_cov_mat = FALSE,
                                                        predict_var = FALSE,
                                                        predict_response = FALSE,
                                                        cov_pars = NULL,
                                                        X_pred = NULL,
                                                        use_saved_data = FALSE)$mu
          
          predval = predval + random_effect_pred
          
        }
        res <- feval(predval, data)
        
        # Check for name correctness
        if (is.null(res$name) || is.null(res$value) ||  is.null(res$higher_better)) {
          stop("gpb.Booster.eval: custom eval function should return a
            list with attribute (name, value, higher_better)");
        }
        
        # Append names and evaluation
        res$data_name <- data_name
        ret <- append(ret, list(res))
      }
      
      return(ret)
      
    }
    
  )
)

#' @name predict.gpb.Booster
#' @title Prediction function for \code{gpb.Booster} objects
#' @description Prediction function for \code{gpb.Booster} objects
#' @inheritParams GPModel_shared_params
#' @param num_neighbors_pred an \code{integer} specifying the number of neighbors for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#' @param vecchia_pred_type A \code{string} specifying the type of Vecchia approximation used for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#' @param object Object of class \code{gpb.Booster}
#' @param data a \code{matrix} object, a \code{dgCMatrix} object or a character representing a filename
#' @param start_iteration int or NULL, optional (default=NULL)
#'                        Start index of the iteration to predict.
#'                        If NULL or <= 0, starts from the first iteration.
#' @param num_iteration int or NULL, optional (default=NULL)
#'                      Limit number of iterations in the prediction.
#'                      If NULL, if the best iteration exists and start_iteration is NULL or <= 0, the
#'                      best iteration is used; otherwise, all iterations from start_iteration are used.
#'                      If <= 0, all iterations from start_iteration are used (no limits).
#'                      If there is a \code{gp_model}, its covariance parameters (and auxiliary likelihood
#'                      parameters) are those after the last iteration used, if these are available (for a model
#'                      trained in the current session or loaded from a file saved with save_raw_data = TRUE, and
#'                      start_iteration NULL or <= 0); otherwise, the current parameters of the \code{gp_model} are used.
#' @param pred_latent  If TRUE latent variables, both fixed effects (tree-ensemble) 
#' and random effects (\code{gp_model}) are predicted. Otherwise, the response variable 
#' (label) is predicted. Depending on how the argument 'pred_latent' is set,
#' different values are returned from this function; see the 'Value' section for more details. 
#' If there is no \code{gp_model}, this argument corresponds to 'raw_score' in LightGBM.
#' @param predleaf whether predict leaf index instead.
#' @param predcontrib return per-feature contributions for each record.
#' @param header only used for prediction for text file. True if text file has header
#' @param reshape whether to reshape the vector of predictions to a matrix form when there are several
#'                prediction outputs per case.
#' @param cov_pars A \code{vector} containing covariance parameters which are used if the 
#' \code{gp_model} has not been trained or if predictions should be made for other 
#' parameters than the trained ones
#' @param ignore_gp_model A \code{boolean}. If TRUE, predictions are only made for the tree ensemble part
#' and the \code{gp_model} is ignored
#' @param rawscore This is discontinued. Use the renamed equivalent argument 
#' \code{pred_latent} instead
#' @param ... Additional named arguments passed to the \code{predict()} method of
#'            the \code{gpb.Booster} object passed to \code{object}. 
#' @param offset_pred A \code{numeric} \code{vector}. 
#' Offsets for prediction: additional fixed effects contributions that are added to the predictor for the prediction points. 
#' The length of this vector needs to equal the number of prediction points times the number of fixed-effect sets.
#' @return either a list with vectors or a single vector / matrix depending on 
#' whether there is a \code{gp_model} or not
#' \itemize{
#'   \item {If there is a \code{gp_model}, the result dict contains the following entries.
#' \itemize{
#'   \item { 1. If \code{pred_latent} is FALSE (=default), the dict contains the following entries:
#' \itemize{
#'      \item { result["response_mean"] are the predictive means of the response variable (Label) taking into account
#'     both the fixed effects (tree-ensemble) and the random effects (\code{gp_model}) }
#'       \item { result["response_var"] are the predictive  covariances or variances of the response variable
#'   (only if 'predict_var' or 'predict_cov' is TRUE) }
#'   \item { result["posterior_samples"] samples of the posterior of the response variable (if 'sample_posterior' is TRUE) }
#'   }
#'   }
#'    \item { 2. If \code{pred_latent} is TRUE, the dict contains the following entries:
#' \itemize{
#'       \item { result["fixed_effect"] are the predictions from the tree-ensemble }
#'       \item { result["random_effect_mean"] are the predictive means of the \code{gp_model} excluding the 'fixed_effect' }
#'       \item { result["random_effect_cov"] are the predictive covariances or variances of the \code{gp_model}
#'   (only if 'predict_var' or 'predict_cov' is TRUE) }
#'      \item { result["posterior_samples"] samples of the posterior latent variable including both the fixed effects and the \code{gp_model} (if 'sample_posterior' is TRUE) }
#'      \item { result["fixed_effect_scale"], result["random_effect_mean_scale"], result["random_effect_cov_scale"]
#'   (and analogously with the suffixes "_zero", "_shape", and "_dispersion"): only for likelihoods with several parameters
#'   that are modeled with a predictor, e.g., the log-error variance for "gaussian_heteroscedastic". The same as the entries above
#'   for these additional parameters, with the predictive variances in "random_effect_cov_scale" etc. (only if 'predict_var' is TRUE).
#'   The suffixes are those of the names of the corresponding coefficients of a \code{GPModel}.
#'   The entries without a suffix refer to the first parameter (e.g., the mean) }
#'   }
#'   }
#'   }
#'   }
#'   \item { If there is no \code{gp_model} or \code{predcontrib} or \code{ignore_gp_model} 
#'     are TRUE, the result contains predictions from the tree-booster only. }
#' }
#' 
#' @examples
#' 
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' \donttest{
#' library(gpboost)
#' data(GPBoost_data, package = "gpboost")
#' 
#' #--------------------Combine tree-boosting and grouped random effects model----------------
#' # Create random effects model
#' gp_model <- GPModel(group_data = group_data[,1], likelihood = "gaussian")
#' # The default optimizer for covariance parameters (hyperparameters) is 
#' # Nesterov-accelerated gradient descent.
#' # This can be changed to, e.g., Nelder-Mead as follows:
#' # re_params <- list(optimizer_cov = "nelder_mead")
#' # gp_model$set_optim_params(params=re_params)
#' # Use trace = TRUE to monitor convergence:
#' # re_params <- list(trace = TRUE)
#' # gp_model$set_optim_params(params=re_params)
#' 
#' # Train model
#' bst <- gpboost(data = X, label = y, gp_model = gp_model, nrounds = 16,
#'                learning_rate = 0.05, max_depth = 6, min_data_in_leaf = 5,
#'                verbose = 0)
#' # Estimated random effects model
#' summary(gp_model)
#' 
#' # Make predictions
#' # Predict latent variables
#' pred <- predict(bst, data = X_test, group_data_pred = group_data_test[,1],
#'                 predict_var = TRUE, pred_latent = TRUE)
#' pred$random_effect_mean # Predicted latent random effects mean
#' pred$random_effect_cov # Predicted random effects variances
#' pred$fixed_effect # Predicted fixed effects from tree ensemble
#' # Predict response variable
#' pred_resp <- predict(bst, data = X_test, group_data_pred = group_data_test[,1],
#'                      predict_var = TRUE, pred_latent = FALSE)
#' pred_resp$response_mean # Predicted response mean
#' # For Gaussian data: pred$random_effect_mean + pred$fixed_effect = pred_resp$response_mean
#' pred$random_effect_mean + pred$fixed_effect - pred_resp$response_mean
#' 
#' #--------------------Combine tree-boosting and Gaussian process model----------------
#' # Create Gaussian process model
#' gp_model <- GPModel(gp_coords = coords, cov_function = "exponential",
#'                     likelihood = "gaussian")
#' # Train model
#' bst <- gpboost(data = X, label = y, gp_model = gp_model, nrounds = 8,
#'                learning_rate = 0.1, max_depth = 6, min_data_in_leaf = 5,
#'                verbose = 0)
#' # Estimated random effects model
#' summary(gp_model)
#' # Make predictions
# Predict latent variables
#' pred <- predict(bst, data = X_test, gp_coords_pred = coords_test,
#'                 predict_var = TRUE, pred_latent = TRUE)
#' pred$random_effect_mean # Predicted latent random effects mean
#' pred$random_effect_cov # Predicted random effects variances
#' pred$fixed_effect # Predicted fixed effects from tree ensemble
#' # Predict response variable
#' pred_resp <- predict(bst, data = X_test, gp_coords_pred = coords_test,
#'                      predict_var = TRUE, pred_latent = FALSE)
#' pred_resp$response_mean # Predicted response mean
#' }
#' @author Fabio Sigrist, authors of the LightGBM R package
#' @export
predict.gpb.Booster <- function(object,
                                data,
                                start_iteration = NULL,
                                num_iteration = NULL,
                                pred_latent = FALSE,
                                predleaf = FALSE,
                                predcontrib = FALSE,
                                header = FALSE,
                                reshape = FALSE,
                                group_data_pred = NULL,
                                group_rand_coef_data_pred = NULL,
                                gp_coords_pred = NULL,
                                gp_rand_coef_data_pred = NULL,
                                cluster_ids_pred = NULL,
                                predict_cov_mat = FALSE,
                                predict_var = FALSE,
                                sample_posterior = FALSE,
                                num_post_samples = 100,
                                cov_pars = NULL,
                                offset_pred = NULL,
                                ignore_gp_model = FALSE,
                                rawscore = NULL,
                                vecchia_pred_type = NULL,
                                num_neighbors_pred = NULL,
                                ...) {
  
  if (!gpb.is.Booster(x = object)) {
    stop("predict.gpb.Booster: object should be an ", sQuote("gpb.Booster"))
  }
  
  # Return booster predictions
  return(
    object$predict(
      data = data
      , start_iteration = start_iteration
      , num_iteration = num_iteration
      , pred_latent = pred_latent
      , predleaf =  predleaf
      , predcontrib =  predcontrib
      , header = header
      , reshape = reshape
      , group_data_pred = group_data_pred
      , group_rand_coef_data_pred = group_rand_coef_data_pred
      , gp_coords_pred = gp_coords_pred
      , gp_rand_coef_data_pred = gp_rand_coef_data_pred
      , cluster_ids_pred = cluster_ids_pred
      , predict_cov_mat = predict_cov_mat
      , predict_var = predict_var
      , sample_posterior = sample_posterior
      , num_post_samples = num_post_samples
      , cov_pars = cov_pars
      , offset_pred = offset_pred
      , ignore_gp_model = ignore_gp_model
      , rawscore = rawscore
      , vecchia_pred_type = vecchia_pred_type
      , num_neighbors_pred = num_neighbors_pred
      , ...
    )
  )
}

#' @name gpb.load
#' @title Load GPBoost model
#' @description  Load GPBoost takes in either a file path or model string.
#'               If both are provided, Load will default to loading from file
#'               Boosters with gp_models can only be loaded from file.
#' @param filename path of model file
#' @param model_str a str containing the model
#'
#' @return gpb.Booster
#'
#' @examples
#' \donttest{
#' library(gpboost)
#' data(GPBoost_data, package = "gpboost")
#' 
#' # Train model and make prediction
#' gp_model <- GPModel(group_data = group_data[,1], likelihood = "gaussian")
#' bst <- gpboost(data = X, label = y, gp_model = gp_model, nrounds = 16,
#'                learning_rate = 0.05, max_depth = 6, min_data_in_leaf = 5,
#'                verbose = 0)
#' pred <- predict(bst, data = X_test, group_data_pred = group_data_test[,1],
#'                 predict_var= TRUE, pred_latent = TRUE)
#' # Save model to file
#' filename <- tempfile(fileext = ".json")
#' gpb.save(bst,filename = filename)
#' # Load from file and make predictions again
#' bst_loaded <- gpb.load(filename = filename)
#' pred_loaded <- predict(bst_loaded, data = X_test, group_data_pred = group_data_test[,1],
#'                        predict_var= TRUE, pred_latent = TRUE)
#' # Check equality
#' pred$fixed_effect - pred_loaded$fixed_effect
#' pred$random_effect_mean - pred_loaded$random_effect_mean
#' pred$random_effect_cov - pred_loaded$random_effect_cov
#' }
#' @author Fabio Sigrist, authors of the LightGBM R package
#' @export
gpb.load <- function(filename = NULL, model_str = NULL) {
  
  filename_provided <- !is.null(filename)
  model_str_provided <- !is.null(model_str)
  
  if (filename_provided) {
    if (!is.character(filename)) {
      stop("gpb.load: filename should be character")
    }
    if (!file.exists(filename)) {
      stop(sprintf("gpb.load: file '%s' passed to filename does not exist", filename))
    }
    return(invisible(Booster$new(modelfile = filename)))
  }
  
  if (model_str_provided) {
    if (!is.character(model_str)) {
      stop("gpb.load: model_str should be character")
    }
    return(invisible(Booster$new(model_str = model_str)))
  }
  
  stop("gpb.load: either filename or model_str must be given")
}

#' @name gpb.save
#' @title Save GPBoost model (booster and GPModel)
#' @description Save GPBoost model (booster and GPModel)
#' @param booster Object of class \code{gpb.Booster}
#' @param filename saved filename
#' @param start_iteration int or NULL, optional (default=NULL)
#'                        Start index of the iteration to predict.
#'                        If NULL or <= 0, starts from the first iteration.
#' @param num_iteration int or NULL, optional (default=NULL)
#'                      Limit number of iterations in the prediction.
#'                      If NULL, if the best iteration exists and start_iteration is NULL or <= 0, the
#'                      best iteration is used; otherwise, all iterations from start_iteration are used.
#'                      If <= 0, all iterations from start_iteration are used (no limits).
#'                      If there is a \code{gp_model}, its saved covariance parameters (and auxiliary likelihood
#'                      parameters) are those after the last saved iteration, if these are available (for a model
#'                      trained in the current session or loaded from a file saved with save_raw_data = TRUE, and
#'                      start_iteration NULL or <= 0); otherwise, the current parameters of the \code{gp_model} are saved.
#' @param save_raw_data If TRUE, the raw data (predictor / covariate data) for the Booster is also saved.
#' Enable this option if you want to change \code{start_iteration} or \code{num_iteration} at prediction time after loading.
#' If there is a \code{gp_model}, its covariance parameters (and auxiliary likelihood parameters) after every
#' saved iteration are then also saved, so that a prediction with \code{num_iteration} uses those of this iteration.
#' @param ... Additional named arguments passed to the \code{predict()} method of
#'            the \code{gpb.Booster} object passed to \code{object}. 
#'            This is only used when there is a gp_model and when save_raw_data=FALSE
#'
#' @return gpb.Booster. After loading, the GPModel can be accessed via bst_loaded$.__enclos_env__$private$gp_model
#'
#' @examples
#' \donttest{
#' library(gpboost)
#' data(GPBoost_data, package = "gpboost")
#' 
#' # Train model and make prediction
#' gp_model <- GPModel(group_data = group_data[,1], likelihood = "gaussian")
#' bst <- gpboost(data = X, label = y, gp_model = gp_model, nrounds = 16,
#'                learning_rate = 0.05, max_depth = 6, min_data_in_leaf = 5,
#'                verbose = 0)
#' pred <- predict(bst, data = X_test, group_data_pred = group_data_test[,1],
#'                 predict_var= TRUE, pred_latent = TRUE)
#' # Save model to file
#' filename <- tempfile(fileext = ".json")
#' gpb.save(bst,filename = filename)
#' # Load from file and make predictions again
#' bst_loaded <- gpb.load(filename = filename)
#' pred_loaded <- predict(bst_loaded, data = X_test, group_data_pred = group_data_test[,1],
#'                        predict_var= TRUE, pred_latent = TRUE)
#' # Check equality
#' pred$fixed_effect - pred_loaded$fixed_effect
#' pred$random_effect_mean - pred_loaded$random_effect_mean
#' pred$random_effect_cov - pred_loaded$random_effect_cov
#' }
#' @author Fabio Sigrist, authors of the LightGBM R package
#' @export
gpb.save <- function(booster, filename, start_iteration = NULL, 
                     num_iteration = NULL, save_raw_data = FALSE, ...) {
  
  if (!gpb.is.Booster(x = booster)) {
    stop("gpb.save: booster should be an ", sQuote("gpb.Booster"))
  }
  
  if (!(is.character(filename) && length(filename) == 1L)) {
    stop("gpb.save: filename should be a string")
  }
  
  # Store booster
  return(
    invisible(booster$save_model(
      filename = filename
      , start_iteration = start_iteration
      , num_iteration = num_iteration
      , save_raw_data = save_raw_data
      , ...
    ))
  )
  
}

#' @name gpb.dump
#' @title Dump GPBoost model to json
#' @description Dump GPBoost model to json
#' @param booster Object of class \code{gpb.Booster}
#' @param num_iteration number of iteration want to predict with, NULL or <= 0 means use best iteration
#'
#' @return json format of model
#'
#' @examples
#' \donttest{
#' library(gpboost)
#' data(agaricus.train, package = "gpboost")
#' train <- agaricus.train
#' dtrain <- gpb.Dataset(train$data, label = train$label)
#' data(agaricus.test, package = "gpboost")
#' test <- agaricus.test
#' dtest <- gpb.Dataset.create.valid(dtrain, test$data, label = test$label)
#' params <- list(objective = "regression", metric = "l2")
#' valids <- list(test = dtest)
#' model <- gpb.train(
#'   params = params
#'   , data = dtrain
#'   , nrounds = 10L
#'   , valids = valids
#'   , min_data = 1L
#'   , learning_rate = 1.0
#'   , early_stopping_rounds = 5L
#' )
#' json_model <- gpb.dump(model)
#' }
#' @export
gpb.dump <- function(booster, num_iteration = NULL) {
  
  if (!gpb.is.Booster(x = booster)) {
    stop("gpb.save: booster should be an ", sQuote("gpb.Booster"))
  }
  
  # Return booster at requested iteration
  return(booster$dump_model(num_iteration =  num_iteration))
  
}

#' @name gpb.get.eval.result
#' @title Get record evaluation result from booster
#' @description Given a \code{gpb.Booster}, return evaluation results for a
#'              particular metric on a particular dataset.
#' @param booster Object of class \code{gpb.Booster}
#' @param data_name Name of the dataset to return evaluation results for.
#' @param eval_name Name of the evaluation metric to return results for.
#' @param iters An integer vector of iterations you want to get evaluation results for. If NULL
#'              (the default), evaluation results for all iterations will be returned.
#' @param is_err TRUE will return evaluation error instead
#'
#' @return numeric vector of evaluation result
#'
#' @examples
#' \donttest{
#' # train a regression model
#' data(agaricus.train, package = "gpboost")
#' train <- agaricus.train
#' dtrain <- gpb.Dataset(train$data, label = train$label)
#' data(agaricus.test, package = "gpboost")
#' test <- agaricus.test
#' dtest <- gpb.Dataset.create.valid(dtrain, test$data, label = test$label)
#' params <- list(objective = "regression", metric = "l2")
#' valids <- list(test = dtest)
#' model <- gpb.train(
#'   params = params
#'   , data = dtrain
#'   , nrounds = 5L
#'   , valids = valids
#'   , min_data = 1L
#'   , learning_rate = 1.0
#' )
#'
#' # Examine valid data_name values
#' print(setdiff(names(model$record_evals), "start_iter"))
#'
#' # Examine valid eval_name values for dataset "test"
#' print(names(model$record_evals[["test"]]))
#'
#' # Get L2 values for "test" dataset
#' gpb.get.eval.result(model, "test", "l2")
#' }
#' @export
gpb.get.eval.result <- function(booster, data_name, eval_name, iters = NULL, is_err = FALSE) {
  
  # Check if booster is booster
  if (!gpb.is.Booster(x = booster)) {
    stop("gpb.get.eval.result: Can only use ", sQuote("gpb.Booster"), " to get eval result")
  }
  
  # Check if data and evaluation name are characters or not
  if (!is.character(data_name) || !is.character(eval_name)) {
    stop("gpb.get.eval.result: data_name and eval_name should be characters")
  }
  
  # NOTE: "start_iter" exists in booster$record_evals but is not a valid data_name
  data_names <- setdiff(names(booster$record_evals), "start_iter")
  if (!(data_name %in% data_names)) {
    stop(paste0(
      "gpb.get.eval.result: data_name "
      , shQuote(data_name)
      , " not found. Only the following datasets exist in record evals: ["
      , paste(data_names, collapse = ", ")
      , "]"
    ))
  }
  
  # Check if evaluation result is existing
  eval_names <- names(booster$record_evals[[data_name]])
  if (!(eval_name %in% eval_names)) {
    stop(paste0(
      "gpb.get.eval.result: eval_name "
      , shQuote(eval_name)
      , " not found. Only the following eval_names exist for dataset "
      , shQuote(data_name)
      , ": ["
      , paste(eval_names, collapse = ", ")
      , "]"
    ))
    stop("gpb.get.eval.result: wrong eval name")
  }
  
  result <- booster$record_evals[[data_name]][[eval_name]][[.EVAL_KEY()]]
  
  # Check if error is requested
  if (is_err) {
    result <- booster$record_evals[[data_name]][[eval_name]][[.EVAL_ERR_KEY()]]
  }
  
  # Check if iteration is non existant
  if (is.null(iters)) {
    return(as.numeric(result))
  }
  
  # Parse iteration and booster delta
  iters <- as.integer(iters)
  delta <- booster$record_evals$start_iter - 1.0
  iters <- iters - delta
  
  # Return requested result
  return(as.numeric(result[iters]))
}
