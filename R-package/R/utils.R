gpb.is.Booster <- function(x) {
  return(gpb.check.r6.class(object = x, name = "gpb.Booster"))
}

gpb.is.Dataset <- function(x) {
  return(gpb.check.r6.class(object = x, name = "gpb.Dataset"))
}

gpb.is.null.handle <- function(x) {
  if (is.null(x)) {
    return(TRUE)
  }
  return(
    isTRUE(.Call(LGBM_HandleIsNull_R, x))
  )
}

gpb.params2str <- function(params) {
  
  # Check for a list as input
  if (!identical(class(params), "list")) {
    stop("params must be a list")
  }
  
  # Split parameter names
  names(params) <- gsub("\\.", "_", names(params))
  
  # Setup temporary variable
  ret <- list()
  
  # Perform key value join
  for (key in names(params)) {
    
    # If a parameter has multiple values, join those values together with commas.
    # trimws() is necessary because format() will pad to make strings the same width
    val <- paste0(
      trimws(
        format(
          x = params[[key]]
          , scientific = FALSE
        )
      )
      , collapse = ","
    )
    if (nchar(val) <= 0L) next # Skip join
    
    # Join key value
    pair <- paste0(c(key, val), collapse = "=")
    ret <- c(ret, pair)
    
  }
  
  # Check ret length
  if (length(ret) == 0L) {
    return("")
  }
  
  return(paste0(ret, collapse = " "))
  
}

# Feature names in the form in which a Dataset and a model store them: spaces and line breaks separate the
# feature names and the lines of the text model format, so the C++ library replaces them with '_'. Names
# given by the user are compared in this form, so that both the original and the stored names can be used
gpb.normalize.feature.names <- function(feature_names) {
  return(gsub(pattern = "[ \n\r]", replacement = "_", x = feature_names))
}

gpb.check_interaction_constraints <- function(params, column_names) {
  
  # Convert interaction constraints to feature numbers
  string_constraints <- list()
  
  if (!is.null(params[["interaction_constraints"]])) {
    
    if (!methods::is(params[["interaction_constraints"]], "list")) {
      stop("interaction_constraints must be a list")
    }
    if (!all(sapply(params[["interaction_constraints"]], function(x) {is.character(x) || is.numeric(x)}))) {
      stop("every element in interaction_constraints must be a character vector or numeric vector")
    }
    
    for (constraint in params[["interaction_constraints"]]) {
      
      # Check for character name
      if (is.character(constraint)) {
        
        constraint_indices <- as.integer(match(gpb.normalize.feature.names(constraint),
                                               gpb.normalize.feature.names(column_names)) - 1L)
        
        # Provided indices, but some indices are not existing?
        if (sum(is.na(constraint_indices)) > 0L) {
          stop(
            "supplied an unknown feature in interaction_constraints "
            , sQuote(constraint[is.na(constraint_indices)])
          )
        }
        
      } else {
        
        # Check that constraint indices are at most number of features
        if (max(constraint) > length(column_names)) {
          stop(
            "supplied a too large value in interaction_constraints: "
            , max(constraint)
            , " but only "
            , length(column_names)
            , " features"
          )
        }
        
        # Store indices as [0, n-1] indexed instead of [1, n] indexed
        constraint_indices <- as.integer(constraint - 1L)
        
      }
      
      # Convert constraint to string
      constraint_string <- paste0("[", paste0(constraint_indices, collapse = ","), "]")
      string_constraints <- append(string_constraints, constraint_string)
    }
    
  }
  
  return(string_constraints)
  
}

gpb.c_str <- function(x) {
  
  ret <- charToRaw(as.character(x))
  ret <- c(ret, as.raw(0L))
  return(ret)
  
}

gpb.check.r6.class <- function(object, name) {
  
  # Check for non-existence of R6 class or named class
  return(all(c("R6", name) %in% class(object)))
  
}

# Stops if 'data' has the fidelity indicator of an AR1 multifidelity model as a feature that 'gp_model' does not use.
# gpb.train and gpb.cv add the indicator to the gpb.Dataset of a model with a fidelity-specific mean, and the trees of
# other models would use it as an additional feature. A matrix that gpb.cv converts to a gpb.Dataset has no such
# feature
gpb.check.ar1.mf.fidelity.feature <- function(data, gp_model) {
  if (gpb.is.Dataset(data) && !is.null(data$get_ar1_mf_fidelity()) &&
      (is.null(gp_model) || !gp_model$has_fidelity_specific_mean())) {
    stop(paste0("This gpb.Dataset has the fidelity indicator of an AR1 multifidelity GP model as an additional ",
                "feature, which was added when it was used with a model with a fidelity-specific mean. Use a new ",
                "gpb.Dataset for a model without a fidelity-specific mean"))
  }
  return(invisible(NULL))
}

gpb.check.obj <- function(params, obj) {
  
  # Check whether the objective is empty or not, and take it from params if needed
  if (!is.null(obj)) {
    params$objective <- obj
  }

  if (is.function(params$objective)) {
    
    stop("gpb.check.obj: GPBoost does currently not support custom object functions.")
    
  } else if (!is.null(params$objective)) {
    
    if (!is.character(params$objective)) {
      
      stop("gpb.check.obj: objective should be a character or a function")
      
    }
    
  }
  
  return(params)
  
}

# [description]
#     Take any character values from eval and store them in params$metric.
#     This has to account for the fact that `eval` could be a character vector,
#     a function, a list of functions, or a list with a mix of strings and
#     functions
gpb.check.eval <- function(params, eval) {
  
  if (is.null(params$metric)) {
    params$metric <- list()
  } else if (is.character(params$metric)) {
    params$metric <- as.list(params$metric)
  }
  
  # if 'eval' is a character vector or list, find the character
  # elements and add them to 'metric'
  if (!is.function(eval)) {
    for (i in seq_along(eval)) {
      element <- eval[[i]]
      if (is.character(element)) {
        params$metric <- append(params$metric, element)
      }
    }
  }
  
  # If more than one character metric was given, then "None" should
  # not be included
  if (length(params$metric) > 1L) {
    params$metric <- Filter(
      f = function(metric) {
        !(metric %in% .NO_METRIC_STRINGS())
      }
      , x = params$metric
    )
  }
  
  # duplicate metrics should be filtered out
  params$metric <- as.list(unique(unlist(params$metric)))
  
  return(params)
}


# [description]
#
#     Resolve differences between passed-in keyword arguments, parameters,
#     and parameter aliases. This function exists because some functions in the
#     package take in parameters through their own keyword arguments other than
#     the `params` list.
#
#     If the same underlying parameter is provided multiple
#     ways, the first item in this list is used:
#
#         1. the main (non-alias) parameter found in `params`
#         2. the first alias of that parameter found in `params`
#         3. the keyword argument passed in
#
#     For example, "num_iterations" can also be provided to gpb.train()
#     via keyword "nrounds". gpb.train() will choose one value for this parameter
#     based on the first match in this list:
#
#         1. params[["num_iterations]]
#         2. the first alias of "num_iterations" found in params
#         3. the nrounds keyword argument
#
#     If multiple aliases are found in `params` for the same parameter, they are
#     all removed before returning `params`.
#
# [return]
#     params with num_iterations set to the chosen value, and other aliases
#     of num_iterations removed
gpb.check.wrapper_param <- function(main_param_name, params, alternative_kwarg_value) {
  
  aliases <- .PARAMETER_ALIASES()[[main_param_name]]
  aliases_provided <- names(params)[names(params) %in% aliases]
  aliases_provided <- aliases_provided[aliases_provided != main_param_name]
  
  # prefer the main parameter
  if (!is.null(params[[main_param_name]])) {
    for (param in aliases_provided) {
      params[[param]] <- NULL
    }
    return(params)
  }
  
  # if the main parameter wasn't proovided, prefer the first alias
  if (length(aliases_provided) > 0L) {
    first_param <- aliases_provided[1L]
    params[[main_param_name]] <- params[[first_param]]
    for (param in aliases_provided) {
      params[[param]] <- NULL
    }
    return(params)
  }
  
  # if not provided in params at all, use the alternative value provided
  # through a keyword argument from gpb.train(), gpb.cv(), etc.
  params[[main_param_name]] <- alternative_kwarg_value
  return(params)
}

#' @title Check a number of threads that has been passed to one of the functions below
#' @description A number of threads is an integer. Rounding a number silently or letting it become
#'              \code{NA_integer_} because it does not fit into an \code{integer} would change which
#'              number of threads is used, and a non-positive number has a meaning of its own
#' @param num_threads The number of threads to check
#' @param name Name of the calling function, for the error message
#' @return The number of threads as an \code{integer} of length one
#' @keywords internal
#' @noRd
gpb.check.num.threads <- function(num_threads, name) {
  if (!is.numeric(num_threads) || length(num_threads) != 1L || !is.finite(num_threads) ||
      num_threads != floor(num_threads) || abs(num_threads) > .Machine$integer.max) {
    stop(name, ": num_threads needs to be an integer of length one")
  }
  return(as.integer(num_threads))
}

#' @title Check a number of posterior or prior samples of a prediction
#' @description A number that does not fit into an \code{integer} would become \code{NA_integer_} when
#'              it is passed to the library, whereas the output would be allocated for the original number
#' @param num_samples The number of samples to check
#' @param name Name of the argument, for the error message
#' @return The number of samples as an \code{integer} of length one
#' @keywords internal
#' @noRd
gpb.check.num.samples <- function(num_samples, name) {
  if (!is.numeric(num_samples) || length(num_samples) != 1L || !is.finite(num_samples) ||
      num_samples != floor(num_samples) || num_samples < 1 || num_samples > .Machine$integer.max) {
    stop("predict.GPModel: ", sQuote(name), " needs to be a positive integer of length one smaller than 2^31")
  }
  return(as.integer(num_samples))
}

#' @title Get the number of threads used for parallelization
#' @description Returns the number of threads that OMP currently uses for parallelization, i.e.
#'              \code{omp_get_max_threads()}. Note that a team of threads can be smaller than this if
#'              the OpenMP runtime limits it, in particular through the limit of the contention group
#'              (\code{OMP_THREAD_LIMIT}).
#'              Note that this is not necessarily the number of threads that a \code{\link{GPModel}}
#'              or the tree-boosting uses: they set the number of threads themselves, see
#'              \code{\link{gpb.set.num.threads}}.
#' @return An \code{integer} of length one: the current maximum number of threads of OpenMP, as
#'         returned by \code{omp_get_max_threads()}
#' @author Fabio Sigrist
#' @examples
#' num_threads <- gpb.get.num.threads()
#' @rdname gpb.get.num.threads
#' @export
gpb.get.num.threads <- function() {
  num_threads <- integer(1L)
  .Call(
    GPB_GetNumParallelThreads_R
    , num_threads
  )
  return(num_threads[1L])
}

#' @title Set the number of threads used for parallelization
#' @description Sets the number of threads used by OMP and Eigen in the entire R process.
#'              Note that this does not change the number of threads that GPBoost uses for its own
#'              calculations: a \code{\link{GPModel}} sets (and resets) the number of threads whenever
#'              it does calculations, and the tree-boosting sets the number of threads whenever a data
#'              set or a booster is created or a prediction is made. Both use the default number of
#'              threads of the session, see \code{\link{gpb.get.default.num.threads}}, unless a number
#'              of threads is specified for them (the \code{num_parallel_threads} argument of a
#'              \code{\link{GPModel}} and the \code{num_threads} parameter of the tree-boosting). Use
#'              \code{\link{gpb.set.default.num.threads}} to change this default.
#' @param num_threads An \code{integer} specifying the number of threads. If \code{num_threads} is
#'                    not positive, the default number of threads of the session is used, see
#'                    \code{\link{gpb.get.default.num.threads}}. Initially, this is the automatically
#'                    selected number of threads (normally based on the number of physical performance
#'                    cores, subject to the settings of OpenMP and of the system, see the
#'                    \code{num_parallel_threads} argument of \code{\link{GPModel}}), and it is the
#'                    number of threads set by \code{\link{gpb.tune.num.threads}} or
#'                    \code{\link{gpb.set.default.num.threads}} once one of them has been called
#' @return This function does not return anything
#' @author Fabio Sigrist
#' @examples
#' num_threads_old <- gpb.get.num.threads()
#' gpb.set.num.threads(2L)
#' gpb.set.num.threads(num_threads_old)
#' @rdname gpb.set.num.threads
#' @export
gpb.set.num.threads <- function(num_threads) {
  num_threads <- gpb.check.num.threads(num_threads, "gpb.set.num.threads")
  .Call(
    GPB_SetNumParallelThreads_R
    , num_threads
  )
  return(invisible(NULL))
}

#' @title Get the number of threads used by models for which no number of threads is specified
#' @description Returns the number of threads that a \code{\link{GPModel}} uses when no number of
#'              threads has been specified for it via the \code{num_parallel_threads} argument, and
#'              that the tree-boosting uses when its parameter \code{num_threads} is 0 (the default).
#'              This is the number of threads that has been set for the session, either by
#'              \code{\link{gpb.tune.num.threads}} or by \code{\link{gpb.set.default.num.threads}},
#'              and the automatically selected number of threads (normally based on the number of
#'              physical performance cores, subject to the settings of OpenMP and of the system) if no
#'              such number has been set.
#'
#'              This is not the number of threads that OMP currently uses, see
#'              \code{\link{gpb.get.num.threads}}: a model for which no number of threads has been
#'              specified sets the number of threads returned here whenever it does calculations,
#'              irrespective of the number of threads of the process.
#' @return An \code{integer} of length one: the number of threads used by models for which no number
#'         of threads is specified
#' @author Fabio Sigrist
#' @examples
#' num_threads <- gpb.get.default.num.threads()
#' @rdname gpb.get.default.num.threads
#' @export
gpb.get.default.num.threads <- function() {
  num_threads <- integer(1L)
  .Call(
    GPB_GetDefaultNumParallelThreads_R
    , num_threads
  )
  return(num_threads[1L])
}

#' @title Set the number of threads used by models for which no number of threads is specified
#' @description Sets the number of threads that a \code{\link{GPModel}} uses when no number of
#'              threads has been specified for it via the \code{num_parallel_threads} argument, and
#'              that the tree-boosting uses when its parameter \code{num_threads} is 0 (the default).
#'              Use this to apply a number of threads that has been determined by
#'              \code{\link{gpb.tune.num.threads}} in an earlier session, without running the
#'              benchmark again.
#'
#'              In contrast to \code{\link{gpb.set.num.threads}}, this does not change the number of
#'              threads that OMP currently uses: it only changes the number of threads that models use
#'              when nothing else is requested. The number of threads specified for an individual model
#'              always takes precedence.
#' @param num_threads An \code{integer} specifying the number of threads. It is limited by the largest
#'                    number of threads that GPBoost uses on its own: the number of threads that OMP
#'                    uses when GPBoost determines its default (usually the number of logical
#'                    processors, or the value of the environment variable \code{OMP_NUM_THREADS} if it
#'                    is set), the limit of the contention group of OpenMP (\code{OMP_THREAD_LIMIT}),
#'                    and, unless \code{OMP_NUM_THREADS} is set, a CPU bandwidth limit of a control
#'                    group on Linux. A number of threads that is specified for an individual model via
#'                    \code{num_parallel_threads} is not limited by this. If \code{num_threads} is not
#'                    positive, the automatically selected number of threads is used again
#' @return This function does not return anything
#' @author Fabio Sigrist
#' @examples
#' num_threads_old <- gpb.get.default.num.threads()
#' gpb.set.default.num.threads(2L)
#' gpb.set.default.num.threads(num_threads_old)
#' @rdname gpb.set.default.num.threads
#' @export
gpb.set.default.num.threads <- function(num_threads) {
  num_threads <- gpb.check.num.threads(num_threads, "gpb.set.default.num.threads")
  .Call(
    GPB_SetDefaultNumParallelThreads_R
    , num_threads
  )
  return(invisible(NULL))
}

#' @title Get the automatically selected number of threads
#' @description Returns the number of threads that GPBoost selects on its own, normally based on the
#'              number of physical performance cores and subject to the settings of OpenMP and of the
#'              system, irrespective of a number of threads that has been set for the session
#' @return An \code{integer} of length one
#' @keywords internal
#' @noRd
gpb.get.auto.num.threads <- function() {
  num_threads <- integer(1L)
  .Call(
    GPB_GetAutoNumParallelThreads_R
    , num_threads
  )
  return(num_threads[1L])
}

#' @title Get the largest number of threads that GPBoost uses on its own
#' @description Returns the number of threads that OMP uses when GPBoost determines its default, which
#'              is the upper limit for the number of threads that can be set for the session
#' @return An \code{integer} of length one
#' @keywords internal
#' @noRd
gpb.get.max.num.threads <- function() {
  num_threads <- integer(1L)
  .Call(
    GPB_GetMaxNumParallelThreads_R
    , num_threads
  )
  return(num_threads[1L])
}

#' @title Do not write the message about the automatically selected number of threads
#' @description The message is written once per process when a model uses the automatically selected
#'              number of threads for the first time. Tests call this function so that the message does
#'              not appear in the output of whichever test happens to run first
#' @return This function does not return anything
#' @keywords internal
#' @noRd
gpb.suppress.num.threads.message <- function() {
  .Call(
    GPB_SuppressAutoNumParallelThreadsMessage_R
  )
  return(invisible(NULL))
}

#' @title Get the BLAS library used for dense matrix calculations
#' @description Returns the BLAS and LAPACK library that GPBoost uses for dense Cholesky
#'              factorizations, inverses, and triangular solves, and for the dense parts of sparse
#'              Cholesky factorizations, in this order: Apple's Accelerate on Apple silicon with macOS
#'              13.3 or later, OpenBLAS if the package has been built with it (as on Windows if Rtools
#'              provides OpenBLAS), OpenBLAS or Intel MKL if R uses it as its BLAS library, Accelerate
#'              on Intel Macs with macOS 13.3 or later, and GPBoost's own code based on Eigen.
#'
#'              Such a library is considerably faster for large dense matrices, e.g., for Gaussian
#'              processes without approximation, and for Cholesky factorizations of sparse matrices with
#'              dense parts, e.g., for Vecchia approximations with non-Gaussian likelihoods and for crossed
#'              grouped random effects. OpenBLAS and MKL use the number of threads of GPBoost, see
#'              \code{\link{gpb.set.num.threads}}, whereas Accelerate chooses its number of threads
#'              itself. OpenBLAS before version 0.3.29 uses at most the number of threads it started with
#'              (e.g., \code{OPENBLAS_NUM_THREADS}), since these versions can crash when their number of
#'              threads is raised. The library is not used in calculations that GPBoost itself runs in
#'              parallel.
#' @return A \code{character} of length one: the configuration of OpenBLAS as reported by OpenBLAS
#'         (version, build options, and CPU type), the version of MKL, or \code{"Accelerate"}, and
#'         \code{"builtin"} if GPBoost uses its own code
#' @author Fabio Sigrist
#' @examples
#' gpb.get.blas()
#' @rdname gpb.get.blas
#' @export
gpb.get.blas <- function() {
  return(.Call(GPB_GetBLAS_R))
}

#' @title Set whether a BLAS library is used for dense matrix calculations
#' @description Sets whether GPBoost uses a BLAS library (OpenBLAS, MKL, or Accelerate), if one is
#'              available, or its own code for dense matrix calculations, see \code{\link{gpb.get.blas}}.
#'              The two give slightly different results due to rounding, and the results of a BLAS
#'              library can also differ slightly between types of CPUs. If the environment variable
#'              \code{GPBOOST_BLAS} is \code{"builtin"} when the package is loaded, GPBoost uses no BLAS
#'              library at all, also not after \code{gpb.set.blas("auto")}, e.g., to avoid a crash of a
#'              BLAS library.
#' @param blas A \code{character}: \code{"auto"} uses the BLAS library if one is available, which is
#'             the default when the package is loaded, and \code{"builtin"} uses GPBoost's own code
#' @return This function does not return anything
#' @author Fabio Sigrist
#' @examples
#' gpb.set.blas("builtin")
#' gpb.set.blas("auto")
#' @rdname gpb.set.blas
#' @export
gpb.set.blas <- function(blas) {
  if (!is.character(blas) || length(blas) != 1L) {
    stop("gpb.set.blas: ", sQuote("blas"), " needs to be a character of length one")
  }
  .Call(
    GPB_SetBLAS_R
    , blas
  )
  return(invisible(NULL))
}

#' @title Check whether the GPU can be used
#' @description Returns whether a \code{\link{GPModel}} with \code{GPU_use = TRUE} uses the GPU. This is
#'              the case if the package has been built with CUDA and a CUDA device can be used.
#'              Otherwise, such a model computes on the CPU.
#' @return A \code{logical} of length one
#' @author Fabio Sigrist
#' @examples
#' gpb.cuda.available()
#' @rdname gpb.cuda.available
#' @export
gpb.cuda.available <- function() {
  return(.Call(GPB_CUDAAvailable_R))
}

#' @title Numbers of operations on the GPU
#' @description Returns how many operations the models with \code{GPU_use = TRUE} have attempted on the GPU and
#'              how many of them they have completed there, per kind of operation, since the package has been loaded
#'              or the counts have been reset. An operation that has been attempted but not completed has been
#'              computed on the CPU instead, e.g., because the GPU did not have enough free memory. If the GPU cannot
#'              be used (see \code{\link{gpb.cuda.available}}), all counts are zero. The kinds of operations are
#'              \itemize{
#'                \item \code{"neighbor_search"}: searches of the neighbors of Vecchia approximations
#'                \item \code{"matrix_products"}: products of dense and sparse matrices
#'                \item \code{"triangular_solves"}: triangular solves with dense Cholesky factors
#'                \item \code{"sparse_cholesky"}: sparse Cholesky factorizations and solves and log-determinants with their factors
#'                \item \code{"sparse_operator_assembly"}: assembly of the sparse linear systems of grouped random effects
#'                \item \code{"cg"}: conjugate gradient algorithms
#'                \item \code{"slq"}: stochastic Lanczos quadrature for log-determinants
#'              }
#' @param reset If \code{TRUE}, the counts are set to zero after they have been read
#' @return A \code{data.frame} with the columns \code{operation}, \code{attempted}, and \code{completed}
#' @author Fabio Sigrist
#' @examples
#' gpb.gpu.operation.counts()
#' @rdname gpb.gpu.operation.counts
#' @export
gpb.gpu.operation.counts <- function(reset = FALSE) {
  if (!isTRUE(reset) && !isFALSE(reset)) {
    stop("gpb.gpu.operation.counts: ", sQuote("reset"), " needs to be TRUE or FALSE")
  }
  description <- .Call(GPB_GetGPUOperationCounts_R)
  if (reset) {
    .Call(GPB_ResetGPUOperationCounts_R)
  }
  fields <- strsplit(strsplit(trimws(description), "\n", fixed = TRUE)[[1L]], " ", fixed = TRUE)
  return(data.frame(operation = vapply(fields, `[`, "", 1L),
                    attempted = as.numeric(vapply(fields, `[`, "", 2L)),
                    completed = as.numeric(vapply(fields, `[`, "", 3L)),
                    stringsAsFactors = FALSE))
}

# Uses OpenBLAS or MKL if R uses it, unless the package links OpenBLAS itself, and Accelerate on macOS otherwise. On
# Apple silicon, Accelerate is tried first, since it is faster than OpenBLAS there.
# On Debian and Ubuntu, the BLAS library of OpenBLAS that R reports contains only the BLAS routines, and the complete
# OpenBLAS library is R's LAPACK library. With FlexiBLAS (e.g., on Fedora and RHEL), R reports the name of the BLAS
# backend instead of a file, and the OpenBLAS library of the backend is found among the files that are mapped into the
# process on Linux. Files of FlexiBLAS itself and the OpenBLAS libraries of numpy and scipy (e.g., loaded with
# reticulate) are not candidates, and if several candidates remain, GPBoost's own code is used, since it is unclear
# which one R uses
.onLoad <- function(libname, pkgname) {
  if (gpb.get.blas() == "builtin") {
    if (.Platform$OS.type == "windows") {
      blas_libraries <- file.path(R.home("bin"), "Rblas.dll")
    } else {
      blas_libraries <- c(La_library(), extSoftVersion()[["BLAS"]])
      # The backend can be given by its name (e.g., "FlexiBLAS OPENBLAS-OPENMP") or by the path of its library
      uses_flexiblas_openblas <- any(grepl("^FlexiBLAS .*openblas", blas_libraries, ignore.case = TRUE))
      if (uses_flexiblas_openblas && file.exists("/proc/self/maps")) {
        mapped_files <- unique(sub("^[^/]*", "", readLines("/proc/self/maps", warn = FALSE)))
        mapped_names <- basename(mapped_files)
        is_candidate <- grepl("openblas", mapped_names) & !grepl("flexiblas|scipy_openblas", mapped_names)
        openblas_files <- mapped_files[is_candidate]
        if (length(openblas_files) == 1L) {
          blas_libraries <- c(blas_libraries, openblas_files)
        }
      }
      if (Sys.info()[["sysname"]] == "Darwin") {
        accelerate <- "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        if (Sys.info()[["machine"]] == "arm64") {
          blas_libraries <- c(accelerate, blas_libraries)
        } else {
          blas_libraries <- c(blas_libraries, accelerate)
        }
      }
    }
    for (blas_library in blas_libraries[nzchar(blas_libraries)]) {
      .Call(
        GPB_LoadBLAS_R
        , enc2utf8(blas_library)
      )
      if (gpb.get.blas() != "builtin") {
        break
      }
    }
  }
  return(invisible(NULL))
}
