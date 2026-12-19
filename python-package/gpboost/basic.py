# coding: utf-8
"""
Wrapper for C API of GPBoost.

Original work Copyright (c) 2016 Microsoft Corporation. All rights reserved.
Modified work Copyright (c) 2020 - 2026 Fabio Sigrist. All rights reserved.
Licensed under the Apache License Version 2.0 See LICENSE file in the project root for license information.
"""
import ctypes
import gc
import glob
import json
import os
import platform
import sys
import time
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from logging import Logger
from tempfile import NamedTemporaryFile
from typing import Any, Dict

import numpy as np
import scipy.linalg  # loads the BLAS and LAPACK library of scipy, see _load_blas()
import scipy.sparse
import pandas as pd
from threadpoolctl import threadpool_info

from .compat import PANDAS_INSTALLED, pd_DataFrame, pd_Series, concat, is_dtype_sparse, dt_DataTable
from .libpath import find_lib_path


class _DummyLogger:
    def info(self, msg):
        print(msg)

    def warning(self, msg):
        warnings.warn(msg, stacklevel=3)


_LOGGER = _DummyLogger()


def register_logger(logger):
    """Register custom logger.

    Parameters
    ----------
    logger : logging.Logger
        Custom logger.
    """
    if not isinstance(logger, Logger):
        raise TypeError("Logger should inherit logging.Logger class")
    global _LOGGER
    _LOGGER = logger


def get_nested_categories(outer_var, inner_var):
    """Auxiliary function to create categorical variables for nested grouped random effects.

    Parameters
    ----------
    outer_var : list, numpy array or pandas Series with numeric or string data
        A categorical grouping variable within which the inner_var is nested in.
    inner_var : list, numpy array or pandas Series with numeric or string data
        The inner nested categorical grouping variable

    Returns
    -------
    nested_var : numpy array
        A categorical variable such that inner_var is nested in outer_var

    :Authors:
        Fabio Sigrist
    """
    nested_var = np.arange(len(outer_var))
    nb_groups = 0
    for i in np.unique(outer_var):  # loop over outer variable
        aux_var = np.array(inner_var[outer_var == i])
        aux_var_unique = list(np.unique(aux_var))
        # TODO: make the following line faster
        nested_var[outer_var == i] = [aux_var_unique.index(x) + nb_groups for x in aux_var]
        nb_groups = nb_groups + len(aux_var_unique)
    return nested_var


def _check_num_threads(num_threads, name):
    """Check a number of threads that has been passed to one of the functions below.

    A number of threads is an integer. A bool is an int in Python but not a number of threads, and a
    number that does not fit into a C int would wrap around silently, which would change the number of
    threads that is used. A non-positive number has a meaning of its own and is allowed.
    """
    if (isinstance(num_threads, (bool, np.bool_)) or
            not isinstance(num_threads, (int, np.integer)) or
            not -2 ** 31 <= int(num_threads) < 2 ** 31):
        raise ValueError(name + ': num_threads needs to be an integer of length one')
    return int(num_threads)


def _check_num_samples(num_samples, name):
    """Check a number of posterior or prior samples of a prediction.

    A number that does not fit into a C int would wrap around when it is passed to the library, whereas the
    output would be allocated for the original number.
    """
    if (isinstance(num_samples, (bool, np.bool_)) or
            not isinstance(num_samples, (int, np.integer)) or
            not 1 <= int(num_samples) < 2 ** 31):
        raise ValueError("predict: '" + name + "' needs to be a positive integer smaller than 2^31")
    return int(num_samples)


def get_num_threads():
    """Get the number of threads that OMP currently uses for parallelization.

    This is omp_get_max_threads(). Note that a team of threads can be smaller than this if the OpenMP
    runtime limits it, in particular through the limit of the contention group ('OMP_THREAD_LIMIT').

    Note that this is not necessarily the number of threads that a GPModel or the tree-boosting uses:
    they set the number of threads themselves, see set_num_threads().

    Returns
    -------
    num_threads : int
        The current maximum number of threads of OpenMP, as returned by omp_get_max_threads()

    :Authors:
        Fabio Sigrist
    """
    num_threads = ctypes.c_int(0)
    _safe_call(_LIB.GPB_GetNumParallelThreads(ctypes.byref(num_threads)))
    return num_threads.value


def set_num_threads(num_threads):
    """Set the number of threads used by OMP and Eigen in the entire process.

    Note that this does not change the number of threads that GPBoost uses for its own calculations:
    a GPModel sets (and resets) the number of threads whenever it does calculations, and the
    tree-boosting sets the number of threads whenever a data set or a booster is created or a
    prediction is made. Both use the default number of threads of the session, see
    get_default_num_threads(), unless a number of threads is specified for them (the
    'num_parallel_threads' argument of a GPModel and the 'num_threads' parameter of the
    tree-boosting). Use set_default_num_threads() to change this default.

    Parameters
    ----------
    num_threads : int
        The number of threads. If num_threads is not positive, the default number of threads of the
        session is used, see get_default_num_threads(). Initially, this is the automatically selected
        number of threads (normally based on the number of physical performance cores, subject to the
        settings of OpenMP and of the system, see the 'num_parallel_threads' argument of GPModel), and
        it is the number of threads set by tune_num_threads() or set_default_num_threads() once one of
        them has been called

    :Authors:
        Fabio Sigrist
    """
    num_threads = _check_num_threads(num_threads, 'set_num_threads')
    _safe_call(_LIB.GPB_SetNumParallelThreads(ctypes.c_int(num_threads)))


def get_default_num_threads():
    """Get the number of threads used by models for which no number of threads is specified.

    This is the number of threads that a GPModel uses when no number of threads has been specified
    for it via the 'num_parallel_threads' argument, and that the tree-boosting uses when its parameter
    'num_threads' is 0 (the default). It is the number of threads that has been set for the session, either by tune_num_threads() or by set_default_num_threads(), and the
    automatically selected number of threads (normally based on the number of physical performance
    cores, subject to the settings of OpenMP and of the system) if no such number has been set.

    This is not the number of threads that OMP currently uses, see get_num_threads(): a model for
    which no number of threads has been specified sets the number of threads returned here whenever
    it does calculations, irrespective of the number of threads of the process.

    Returns
    -------
    num_threads : int
        The number of threads used by models for which no number of threads is specified

    :Authors:
        Fabio Sigrist
    """
    num_threads = ctypes.c_int(0)
    _safe_call(_LIB.GPB_GetDefaultNumParallelThreads(ctypes.byref(num_threads)))
    return num_threads.value


def set_default_num_threads(num_threads):
    """Set the number of threads used by models for which no number of threads is specified.

    This is the number of threads that a GPModel uses when no number of threads has been specified
    for it via the 'num_parallel_threads' argument, and that the tree-boosting uses when its parameter
    'num_threads' is 0 (the default). Use this to apply a number of threads that has been determined by tune_num_threads() in an
    earlier session, without running the benchmark again.

    In contrast to set_num_threads(), this does not change the number of threads that OMP currently
    uses: it only changes the number of threads that models use when nothing else is requested. The
    number of threads specified for an individual model always takes precedence.

    Parameters
    ----------
    num_threads : int
        The number of threads. It is limited by the largest number of threads that GPBoost uses on
        its own: the number of threads that OMP uses when GPBoost determines its default (usually the
        number of logical processors, or the value of the environment variable 'OMP_NUM_THREADS' if
        it is set), the limit of the contention group of OpenMP ('OMP_THREAD_LIMIT'), and, unless
        'OMP_NUM_THREADS' is set, a CPU bandwidth limit of a control group on Linux. A number of
        threads that is specified for an individual model via 'num_parallel_threads' is not limited by
        this. If num_threads is not positive, the automatically selected number of threads is used
        again

    :Authors:
        Fabio Sigrist
    """
    num_threads = _check_num_threads(num_threads, 'set_default_num_threads')
    _safe_call(_LIB.GPB_SetDefaultNumParallelThreads(ctypes.c_int(num_threads)))


def get_blas():
    """Get the BLAS library used for dense matrix calculations.

    This is the BLAS and LAPACK library that GPBoost uses for dense Cholesky factorizations, inverses,
    and triangular solves, and for the dense parts of sparse Cholesky factorizations, in this order:
    Apple's Accelerate on Apple silicon with macOS 13.3 or later, the library of scipy if it is
    OpenBLAS or Intel MKL, Accelerate on Intel Macs with macOS 13.3 or later, and GPBoost's own code
    based on Eigen.

    Such a library is considerably faster for large dense matrices, e.g., for Gaussian processes
    without approximation, and for Cholesky factorizations of sparse matrices with dense parts, e.g.,
    for Vecchia approximations with non-Gaussian likelihoods and for crossed grouped random effects.
    OpenBLAS and MKL use the number of threads of GPBoost, see set_num_threads(), whereas Accelerate
    chooses its number of threads itself. OpenBLAS before version 0.3.29 (e.g., in scipy 1.15 or
    earlier) uses at most the number of threads it started with (e.g., OPENBLAS_NUM_THREADS), since
    these versions can crash when their number of threads is raised. The library is not used in
    calculations that GPBoost itself runs in parallel.

    Returns
    -------
    blas : str
        The configuration of OpenBLAS as reported by OpenBLAS (version, build options, and CPU type),
        the version of MKL, or "Accelerate", and "builtin" if GPBoost uses its own code

    :Authors:
        Fabio Sigrist
    """
    buffer_len = 1024
    out_len = ctypes.c_int(0)
    string_buffer = ctypes.create_string_buffer(buffer_len)
    _safe_call(_LIB.GPB_GetBLAS(ctypes.c_int(buffer_len), ctypes.byref(out_len), string_buffer))
    if out_len.value > buffer_len:
        string_buffer = ctypes.create_string_buffer(out_len.value)
        _safe_call(_LIB.GPB_GetBLAS(ctypes.c_int(out_len.value), ctypes.byref(out_len), string_buffer))
    return string_buffer.value.decode('utf-8')


def set_blas(blas):
    """Set whether a BLAS library is used for dense matrix calculations.

    GPBoost uses a BLAS library (OpenBLAS, MKL, or Accelerate), if one is available, or its own code
    for dense matrix calculations, see get_blas(). The two give slightly different results due to
    rounding, and the results of a BLAS library can also differ slightly between types of CPUs.
    If the environment variable GPBOOST_BLAS is "builtin" when the package is imported, GPBoost
    uses no BLAS library at all, also not after set_blas("auto"), e.g., to avoid a crash of a BLAS
    library.

    Parameters
    ----------
    blas : str
        "auto" uses the BLAS library if one is available, which is the default when the package is
        imported, and "builtin" uses GPBoost's own code

    :Authors:
        Fabio Sigrist
    """
    if not isinstance(blas, str):
        raise ValueError("set_blas: 'blas' needs to be a string")
    _safe_call(_LIB.GPB_SetBLAS(c_str(blas)))


def cuda_available():
    """Check whether the GPU can be used.

    A GPModel with GPU_use = True uses the GPU if the package has been built with CUDA and a CUDA device
    can be used. Otherwise, such a model computes on the CPU.

    Returns
    -------
    available : bool
        True if a GPModel with GPU_use = True uses the GPU

    :Authors:
        Fabio Sigrist
    """
    available = ctypes.c_int(0)
    _safe_call(_LIB.GPB_CUDAAvailable(ctypes.byref(available)))
    return available.value == 1


def gpu_operation_counts(reset=False):
    """Get the numbers of operations on the GPU.

    Returns how many operations the models with GPU_use = True have attempted on the GPU and how many of them
    they have completed there, per kind of operation, since the package has been loaded or the counts have been
    reset. An operation that has been attempted but not completed has been computed on the CPU instead, e.g.,
    because the GPU did not have enough free memory. If the GPU cannot be used (see cuda_available()), all
    counts are zero. The kinds of operations are

    - "neighbor_search": searches of the neighbors of Vecchia approximations
    - "matrix_products": products of dense and sparse matrices
    - "triangular_solves": triangular solves with dense Cholesky factors
    - "sparse_cholesky": sparse Cholesky factorizations and solves and log-determinants with their factors
    - "sparse_operator_assembly": assembly of the sparse linear systems of grouped random effects
    - "cg": conjugate gradient algorithms
    - "slq": stochastic Lanczos quadrature for log-determinants

    Parameters
    ----------
    reset : bool, optional (default=False)
        If True, the counts are set to zero after they have been read

    Returns
    -------
    counts : dict
        For every kind of operation, a dict with the numbers "attempted" and "completed"

    :Authors:
        Fabio Sigrist
    """
    buffer_len = 1024
    out_len = ctypes.c_int(0)
    string_buffer = ctypes.create_string_buffer(buffer_len)
    _safe_call(_LIB.GPB_GetGPUOperationCounts(ctypes.c_int(buffer_len), ctypes.byref(out_len), string_buffer))
    if out_len.value > buffer_len:
        buffer_len = out_len.value
        string_buffer = ctypes.create_string_buffer(buffer_len)
        _safe_call(_LIB.GPB_GetGPUOperationCounts(ctypes.c_int(buffer_len), ctypes.byref(out_len), string_buffer))
    if reset:
        _safe_call(_LIB.GPB_ResetGPUOperationCounts())
    counts = {}
    for line in string_buffer.value.decode("utf-8").splitlines():
        operation, attempted, completed = line.split()
        counts[operation] = {"attempted": int(attempted), "completed": int(completed)}
    return counts


def _get_auto_num_threads():
    """Get the automatically selected number of threads.

    This is normally based on the number of physical performance cores, subject to the settings of
    OpenMP and of the system, see the 'num_parallel_threads' argument of GPModel.
    """
    num_threads = ctypes.c_int(0)
    _safe_call(_LIB.GPB_GetAutoNumParallelThreads(ctypes.byref(num_threads)))
    return num_threads.value


def _get_max_num_threads():
    """Get the largest number of threads that GPBoost uses on its own."""
    num_threads = ctypes.c_int(0)
    _safe_call(_LIB.GPB_GetMaxNumParallelThreads(ctypes.byref(num_threads)))
    return num_threads.value


def _suppress_num_threads_message():
    """Do not write the message about the automatically selected number of threads.

    The message is written once per process when a model uses the automatically selected number of
    threads for the first time. Tests call this so that the message does not appear in the output of
    whichever test happens to run first.
    """
    _safe_call(_LIB.GPB_SuppressAutoNumParallelThreadsMessage())


_THREAD_WORKLOAD_NAMES = ("grouped_re", "vecchia_non_gaussian", "crossed_re_iterative")


def _thread_candidates(num_threads_auto, num_threads_max, max_num_candidates=7):
    """Numbers of threads that are benchmarked.

    One thread, the automatically selected number of threads, half of it and the largest number of
    threads that GPBoost uses on its own are always benchmarked. Powers of two are added, the one in
    the largest gap first, until the benchmark would get too long.
    """
    candidates = sorted({1, -(-int(num_threads_auto) // 2), int(num_threads_auto),
                         int(num_threads_max)})
    candidates = [value for value in candidates if 1 <= value <= num_threads_max]
    remaining = [value for value in (2 ** power for power in range(31))
                 if 1 <= value <= num_threads_max and value not in candidates]
    while len(candidates) < max_num_candidates and len(remaining) > 0:
        best_index = 0
        best_gap = -1.
        for index, value in enumerate(remaining):
            lower = max(candidate for candidate in candidates if candidate < value)
            upper = min(candidate for candidate in candidates if candidate > value)
            gap = np.log(upper) - np.log(lower)
            # Of several equally large gaps, the one with the smallest numbers of threads is split
            # first, so that the result does not depend on rounding
            if gap > best_gap + 1e-9:
                best_gap = gap
                best_index = index
        candidates = sorted(candidates + [remaining.pop(best_index)])
    return candidates


def _thread_cov_pars(cov_pars, evaluation):
    """Covariance parameters of one evaluation of a benchmark workload.

    The covariance parameters are varied over the evaluations of a workload, so that every evaluation
    does the same work as an evaluation during an optimization. Reusing the same covariance parameters
    would allow quantities of a previous evaluation to be reused.
    """
    return cov_pars * (1. + 0.02 * ((evaluation - 1) % 5))


def _thread_workload(workload, workload_size="default"):
    """Data and model of a benchmark workload.

    The data are simulated only once, and the models are created outside of the timed sections, so
    that neither the simulation nor the setup of a model (e.g. the search for the neighbors of the
    Vecchia approximation) is part of a measurement.
    """
    small = workload_size == "small"
    rng = np.random.default_rng(1)
    if workload == "grouped_re":
        # A single grouped random effect with a Gaussian likelihood. The calculations are sparse and
        # cheap per data point, so that the overhead of the parallelization is visible: this workload
        # is the one that shows when a large number of threads does not pay off any more
        n = 20000 if small else 1000000
        num_groups = n // 100
        group_data = np.repeat(np.arange(num_groups), n // num_groups)
        y = rng.standard_normal(n) + np.repeat(rng.standard_normal(num_groups), n // num_groups)

        def make_model(num_threads):
            return GPModel(group_data=group_data, likelihood="gaussian",
                           num_parallel_threads=num_threads)

        return {"name": workload, "y": y, "cov_pars": np.array([1., 1.]),
                "num_evaluations": 2 if small else 40, "make_model": make_model}
    if workload == "vecchia_non_gaussian":
        # A non-Gaussian likelihood with a Vecchia approximation and iterative methods. This exercises
        # the Vecchia calculations, the Laplace approximation and the conjugate gradient and stochastic
        # Lanczos quadrature calculations together
        n = 1000 if small else 10000
        gp_coords = rng.random((n, 2))
        # A smooth spatial signal, so that the mode finding converges as it does for data from the model
        signal = np.sin(2 * np.pi * gp_coords[:, 0]) + np.cos(2 * np.pi * gp_coords[:, 1])
        y = rng.binomial(1, 1. / (1. + np.exp(-signal))).astype(np.float64)

        def make_model(num_threads):
            gp_model = GPModel(gp_coords=gp_coords, cov_function="exponential",
                               likelihood="bernoulli_logit", gp_approx="vecchia",
                               num_neighbors=20, matrix_inversion_method="iterative",
                               num_parallel_threads=num_threads)
            gp_model.set_optim_params(params={"cg_preconditioner_type": "vadu",
                                              "num_rand_vec_trace": 20,
                                              "seed_rand_vec_trace": 1,
                                              "reuse_rand_vec_trace": True})
            return gp_model

        return {"name": workload, "y": y, "cov_pars": np.array([1., 0.1]),
                "num_evaluations": 1, "make_model": make_model}
    if workload == "crossed_re_iterative":
        # Two crossed grouped random effects with iterative methods. This exercises the products with
        # the sparse matrices of grouped random effects together with conjugate gradient and stochastic
        # Lanczos quadrature calculations, without the dense parts of a Gaussian process
        n = 5000 if small else 200000
        num_groups = 100 if small else 1000
        group_data = np.column_stack((rng.integers(0, num_groups, n),
                                      rng.integers(0, num_groups, n)))
        y = (rng.standard_normal(n) + rng.standard_normal(num_groups)[group_data[:, 0]]
             + rng.standard_normal(num_groups)[group_data[:, 1]])

        def make_model(num_threads):
            gp_model = GPModel(group_data=group_data, likelihood="gaussian",
                               matrix_inversion_method="iterative",
                               num_parallel_threads=num_threads)
            gp_model.set_optim_params(params={"cg_preconditioner_type": "ssor",
                                              "num_rand_vec_trace": 20,
                                              "seed_rand_vec_trace": 1,
                                              "reuse_rand_vec_trace": True})
            return gp_model

        return {"name": workload, "y": y, "cov_pars": np.array([1., 1., 1.]),
                "num_evaluations": 1 if small else 5, "make_model": make_model}
    raise ValueError("tune_num_threads: unknown workload '" + str(workload) + "'")


def _thread_selection(normalized, candidates, tolerance, max_relative_slowdown):
    """Select a number of threads from the measured runtimes.

    Aggregates the runtimes over the workloads with the geometric mean and selects the smallest number
    of threads whose aggregated runtime is within the tolerance of the best one. A number of threads
    that is much slower than the best one for a single workload is not selected, even if the geometric
    mean over the workloads looks acceptable.
    """
    aggregate = np.exp(np.mean(np.log(normalized), axis=0))
    acceptable = np.all(normalized <= 1. + max_relative_slowdown, axis=0)
    # If no number of threads is fast enough for every workload, the workloads disagree about which
    # one is fast, e.g. because one of them scales and another one does not. The number of threads
    # whose slowest workload is the least slow is then the best compromise. "acceptable" keeps saying
    # which numbers of threads satisfy the safeguard, which is none of them in that case
    safeguard_was_relaxed = not np.any(acceptable)
    if safeguard_was_relaxed:
        worst = np.max(normalized, axis=0)
        eligible = worst <= np.min(worst) * (1. + 1e-9)
    else:
        eligible = acceptable
    best = np.min(aggregate[eligible])
    # The candidates are in increasing order, so the first one within the tolerance is the smallest
    # one: more threads are not used for a difference in runtime that is negligible
    within_tolerance = eligible & (aggregate <= best * (1. + tolerance))
    return {"num_threads": int(candidates[int(np.where(within_tolerance)[0][0])]),
            "aggregate": aggregate, "acceptable": acceptable,
            "safeguard_was_relaxed": safeguard_was_relaxed, "best": best}


def _thread_time_section(gp_model, workload):
    """Time one section of a benchmark workload."""
    gc.collect()
    start = time.perf_counter()
    for evaluation in range(1, workload["num_evaluations"] + 1):
        gp_model.neg_log_likelihood(cov_pars=_thread_cov_pars(workload["cov_pars"], evaluation),
                                    y=workload["y"])
    return time.perf_counter() - start


def _relative_mad(values):
    """Median absolute deviation relative to the median, with the constant that R uses."""
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return np.nan
    center = np.median(values)
    return 1.4826 * np.median(np.abs(values - center)) / center


def tune_num_threads(workloads="all", num_threads_candidates=None, n_rep=5, tolerance=0.03,
                     max_time=120., max_relative_slowdown=0.25, set_default=True, verbose=True,
                     workload_size="default"):
    """Benchmark different numbers of threads and select a tuned default.

    Measures how long representative GPBoost calculations take with different numbers of OpenMP
    threads and selects a number of threads that is used by all models for which no number of threads
    is specified via the 'num_parallel_threads' argument of GPModel, and by the tree-boosting if its
    parameter 'num_threads' is 0 (the default), for the rest of the session.

    The benchmark is never run automatically: the number of threads that GPBoost uses without it is
    the automatically selected one, which is normally based on the number of physical performance
    cores. The selected number of threads is a tuned
    default and not an optimal number of threads: the best number of threads depends on the model, on
    the size of the data and on the machine. Use the 'num_parallel_threads' argument of GPModel for a
    model whose number of threads should differ from the default.

    The measured times are the times of evaluations of the negative log-likelihood, which is the
    calculation that dominates the estimation of a model. The simulation of the data and the setup of
    the models (e.g. the search for the neighbors of the Vecchia approximation) happen outside of the
    timed sections.

    Parameters
    ----------
    workloads : str or list of str, optional (default="all")
        The workloads that are benchmarked:

            - "all": all workloads below
            - "grouped_re": a single-level grouped random effect model. The calculations are cheap
              per data point, which makes the overhead of the parallelization visible
            - "vecchia_non_gaussian": a non-Gaussian Gaussian process model with a Vecchia
              approximation and iterative methods
            - "crossed_re_iterative": crossed grouped random effects with iterative methods

        Restrict the workloads to the model class that you mainly use if you know it
    num_threads_candidates : list of int or None, optional (default=None)
        The numbers of threads that are benchmarked. If None, powers of two, the automatically
        selected number of threads and the largest number of threads that GPBoost uses on its own are
        benchmarked
    n_rep : int, optional (default=5)
        The number of repeated measurements per workload and number of threads. The median of the
        repetitions is used. Every workload is measured at least twice if n_rep is at least two, since
        a single measurement has no spread from which the noise could be estimated
    tolerance : float, optional (default=0.03)
        The relative difference in runtime that is considered negligible. The smallest number of
        threads whose aggregated runtime is within this tolerance of the best aggregated runtime is
        selected, so that more threads are not used for a negligible gain. If the measurements are
        noisier than this, the observed noise is used instead
    max_time : float, optional (default=120.)
        Approximately how many seconds the benchmark may take. Repetitions are dropped if the
        measurements take longer. This is a soft limit: every workload simulates its data, creates its
        models and is measured at least once, and the remaining time is divided among the workloads
        that are still to be measured
    max_relative_slowdown : float, optional (default=0.25)
        How much slower than the fastest number of threads a number of threads may be for a single
        workload and still be selected. This prevents that a number of threads which is much slower for
        one model class is selected because the aggregate over all workloads looks acceptable
    set_default : bool, optional (default=True)
        If True, the selected number of threads is set as the default of the session, see
        set_default_num_threads(). Set this to False to only measure
    verbose : bool, optional (default=True)
        If True, the progress and the results are printed
    workload_size : str, optional (default="default")
        Either "default" or "small". The small workloads run in a few seconds, but they are too small
        for the number of threads to matter, so they are only useful for checking that the benchmark
        runs and the default of the session is never changed for them

    Returns
    -------
    results : dict
        A dict with the following entries:

            - "num_threads": the selected number of threads
            - "num_threads_automatic": the automatically selected number of threads
            - "num_threads_max": the largest number of threads that GPBoost uses on its own
            - "default_was_set": whether the default of the session has been changed
            - "timings": a pandas DataFrame with the measurements per workload and number of threads
              (median, minimum and relative median absolute deviation of the repetitions), or None if
              only one number of threads is left to benchmark, in which case nothing is measured and
              that number of threads is the selected one
            - "aggregate": a pandas DataFrame with the aggregated relative runtime per number of
              threads, i.e. the geometric mean over the workloads of the runtime relative to the
              fastest measurement of the workload, and whether the number of threads is acceptable,
              i.e. whether it is not slower than max_relative_slowdown for a single workload. It is
              None whenever "timings" is
            - "num_threads_before": the default of the session before the benchmark
            - "tolerance_used": the tolerance that has been used for the selection
            - "safeguard_was_relaxed": True if no number of threads was within
              max_relative_slowdown of the fastest one for every workload, i.e. if the workloads
              disagree. The number of threads whose slowest workload is the least slow is selected
              then

    :Authors:
        Fabio Sigrist
    """
    if isinstance(workloads, str):
        workloads = list(_THREAD_WORKLOAD_NAMES) if workloads == "all" else [workloads]
    elif isinstance(workloads, (list, tuple)):
        # Not a set and not an array: the order of the workloads decides in which order the machine
        # warms up and how the remaining time budget is divided, so it must not be arbitrary
        workloads = list(workloads)
    else:
        raise ValueError("tune_num_threads: 'workloads' needs to be a string or a list of strings")
    if len(workloads) == 0:
        raise ValueError("tune_num_threads: 'workloads' must not be empty")
    if any(not isinstance(name, str) for name in workloads):
        raise ValueError("tune_num_threads: 'workloads' needs to be a string or a list of strings")
    unknown = [name for name in workloads if name not in _THREAD_WORKLOAD_NAMES]
    if len(unknown) > 0:
        raise ValueError("tune_num_threads: unknown workload(s) " + ", ".join(unknown)
                         + ". Possible workloads are " + ", ".join(_THREAD_WORKLOAD_NAMES)
                         + " or 'all'")
    workloads = list(dict.fromkeys(workloads))
    if isinstance(n_rep, (bool, np.bool_)) or not isinstance(n_rep, (int, np.integer)) or n_rep < 1:
        raise ValueError("tune_num_threads: 'n_rep' needs to be a positive integer")
    n_rep = int(n_rep)
    if (isinstance(tolerance, (bool, np.bool_)) or
            not isinstance(tolerance, (int, float, np.number)) or
            not np.isreal(tolerance) or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("tune_num_threads: 'tolerance' needs to be a non-negative number")
    if (isinstance(max_time, (bool, np.bool_)) or
            not isinstance(max_time, (int, float, np.number)) or
            not np.isreal(max_time) or not np.isfinite(max_time) or max_time <= 0):
        raise ValueError("tune_num_threads: 'max_time' needs to be a positive number")
    if (isinstance(max_relative_slowdown, (bool, np.bool_)) or
            not isinstance(max_relative_slowdown, (int, float, np.number)) or
            not np.isreal(max_relative_slowdown) or not np.isfinite(max_relative_slowdown) or
            max_relative_slowdown < 0):
        raise ValueError("tune_num_threads: 'max_relative_slowdown' needs to be a non-negative "
                         "number")
    if not isinstance(set_default, (bool, np.bool_)):
        raise ValueError("tune_num_threads: 'set_default' needs to be True or False")
    if not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("tune_num_threads: 'verbose' needs to be True or False")
    if not isinstance(workload_size, str) or workload_size not in ("default", "small"):
        raise ValueError("tune_num_threads: 'workload_size' needs to be 'default' or 'small'")

    # The small workloads are so small that a single thread wins, which would make a single thread
    # the default of the session. They are only there to check that the benchmark runs
    if workload_size == "small" and set_default:
        set_default = False
        if verbose:
            print("The small workloads are too small for the number of threads to matter, the "
                  "default of the session is not changed.")

    candidates = None
    if num_threads_candidates is not None:
        if isinstance(num_threads_candidates, (int, np.integer)):
            num_threads_candidates = [num_threads_candidates]
        try:
            candidates_raw = list(num_threads_candidates)
        except TypeError:
            raise ValueError("tune_num_threads: 'num_threads_candidates' needs to contain positive "
                             "integers") from None
        if (any(isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, np.integer)) or value < 1
                for value in candidates_raw)):
            raise ValueError("tune_num_threads: 'num_threads_candidates' needs to contain positive "
                             "integers")
        candidates = sorted({int(value) for value in candidates_raw})
    num_threads_auto = _get_auto_num_threads()
    num_threads_max = _get_max_num_threads()
    # The default that is active now: it is not necessarily the automatically selected one, an earlier
    # call of this function or of set_default_num_threads() may have changed it
    num_threads_before = get_default_num_threads()
    if candidates is None:
        candidates = _thread_candidates(num_threads_auto, num_threads_max)
    else:
        above_max = [value for value in candidates if value > num_threads_max]
        if len(above_max) > 0:
            warnings.warn("tune_num_threads: " + ", ".join(str(value) for value in above_max)
                          + " threads are above the largest number of threads that GPBoost uses on "
                          "its own (" + str(num_threads_max) + ") and are not benchmarked. That "
                          "number comes from the OpenMP runtime (e.g. from 'OMP_NUM_THREADS' or "
                          "'OMP_THREAD_LIMIT', which are read when OpenMP is initialized and thus "
                          "have to be set before importing gpboost) or from a CPU limit of the "
                          "machine")
            candidates = [value for value in candidates if value <= num_threads_max]
    if len(candidates) == 0:
        raise ValueError("tune_num_threads: no number of threads left to benchmark")
    if len(candidates) == 1:
        # There is nothing to compare, but the single number of threads is the selected one and is
        # applied like the result of a benchmark
        num_threads_selected = candidates[0]
        if verbose:
            if num_threads_max == 1:
                print("Only one thread is available to the tuner under the current OpenMP and "
                      "system settings, there is nothing to benchmark.")
            else:
                print("Only %d thread(s) have been requested, there is nothing to benchmark."
                      % num_threads_selected)
        default_was_set = False
        if set_default:
            set_default_num_threads(0 if num_threads_selected == num_threads_auto
                                    else num_threads_selected)
            default_was_set = get_default_num_threads() != num_threads_before
        # The message that points to this function has done its job once it has been called
        _suppress_num_threads_message()
        return {"num_threads": num_threads_selected,
                "num_threads_automatic": num_threads_auto,
                "num_threads_max": num_threads_max,
                "num_threads_before": num_threads_before, "default_was_set": default_was_set,
                "timings": None, "aggregate": None, "tolerance_used": tolerance,
                "safeguard_was_relaxed": False}

    # The number of threads of the process is not changed by the benchmark: every model gets its
    # number of threads via 'num_parallel_threads', which is set and reset again by every operation
    # of the model
    if verbose:
        print("Benchmarking %d workload(s) with %s thread(s), %d repetition(s) each."
              % (len(workloads), ", ".join(str(value) for value in candidates), n_rep))
        print("GPBoost selects %d thread(s) automatically, the largest number that GPBoost uses on "
              "its own is %d." % (num_threads_auto, num_threads_max))

    start_time = time.perf_counter()
    times = np.full((len(workloads), len(candidates), n_rep), np.nan)
    time_budget_reached = False

    reps_done = [0] * len(workloads)
    for index_workload, name in enumerate(workloads):
        # Every workload gets the same share of the time that is left, and every workload is measured
        # at least once, which is why max_time is a soft limit
        workload_start = time.perf_counter()
        budget_workload = ((max_time - (workload_start - start_time))
                           / (len(workloads) - index_workload))
        if verbose:
            print("  %s: simulating data ..." % name, end="", flush=True)
        workload = _thread_workload(name, workload_size)
        # The models are created once per number of threads, so that the setup of a model is not
        # measured, and one section is timed and discarded per model: the first evaluation of the
        # negative log-likelihood does more work than the following ones, e.g. because the mode of
        # the Laplace approximation is initialized
        models = [workload["make_model"](num_threads) for num_threads in candidates]
        for gp_model in models:
            _thread_time_section(gp_model, workload)
        if verbose:
            print(" measuring ...", end="", flush=True)
        # The protocol matters as much as what is timed: one model per number of threads that is kept
        # for all repetitions, one discarded warm-up per model, a rotating order and several
        # repetitions. Measured against short real fits of the two iterative workloads, this
        # reproduces their ranking (Spearman 1.00 and 0.99, same number of threads selected), while a
        # variant with three repetitions, a new model per measurement and no rotation produced a
        # non-monotone curve and selected 6 instead of 16 threads. Do not simplify this without
        # measuring again
        reps_start = time.perf_counter()
        for rep in range(n_rep):
            # The numbers of threads are measured in a rotating order, so that a drift of the speed
            # of the machine (e.g. because of the temperature of the CPU) affects all of them in the
            # same way
            for offset in range(len(candidates)):
                index_candidate = (offset + rep) % len(candidates)
                times[index_workload, index_candidate, rep] = \
                    _thread_time_section(models[index_candidate], workload)
            reps_done[index_workload] = rep + 1
            now = time.perf_counter()
            time_per_rep = (now - reps_start) / (rep + 1)
            # The time budget does not stop the second repetition: the noise of a workload cannot be
            # estimated from a single measurement, and the number of threads is selected by comparing
            # differences in runtime with that noise
            if (rep + 1 >= 2 and rep + 1 < n_rep
                    and (now - workload_start) + time_per_rep > budget_workload):
                time_budget_reached = True
                break
        del models, workload
        if verbose:
            print(" done")

    # Median over the repetitions, and the relative median absolute deviation as a measure of the noise
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(times, axis=2)
        minima = np.nanmin(times, axis=2)
    relative_mad = np.array([[_relative_mad(times[j, k, :]) for k in range(len(candidates))]
                             for j in range(len(workloads))])

    # The runtimes are normalized per workload, so that every workload has the same weight
    # irrespective of how long it takes, and aggregated with the geometric mean. Note that the
    # normalization does not influence which number of threads is selected: it only makes the numbers
    # easier to read
    normalized = medians / medians.min(axis=1, keepdims=True)
    # The tolerance is not smaller than the noise of the aggregated runtimes that are compared with
    # it. The relative median absolute deviation is the noise of a single measurement, the aggregated
    # runtime of a number of threads is a median over the repetitions and a mean over the workloads,
    # so that its noise is smaller by the square root of the number of measurements that it
    # summarizes. A workload with fewer repetitions than the others determines this number: it is the
    # noisiest one
    num_measurements = len(workloads) * max(min(reps_done), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        noise = np.nanmedian(relative_mad) / np.sqrt(num_measurements)
    # A single repetition has no spread. The noise is then unknown, which is not the same as zero, so
    # it is reported as unknown and only the tolerance that has been asked for is used
    noise_is_known = bool(np.isfinite(noise))
    if not noise_is_known:
        noise = np.nan
    tolerance_used = max(tolerance, noise) if noise_is_known else tolerance
    selection = _thread_selection(normalized, candidates, tolerance_used, max_relative_slowdown)
    aggregate = selection["aggregate"]
    acceptable = selection["acceptable"]
    safeguard_was_relaxed = selection["safeguard_was_relaxed"]
    num_threads_selected = selection["num_threads"]

    timings = pd.DataFrame({
        "workload": [name for name in workloads for _ in candidates],
        "num_threads": [value for _ in workloads for value in candidates],
        "median": medians.reshape(-1),
        "min": minima.reshape(-1),
        "relative_mad": relative_mad.reshape(-1),
        "relative_runtime": normalized.reshape(-1)})
    aggregate_table = pd.DataFrame({"num_threads": candidates, "relative_runtime": aggregate,
                                    "acceptable": acceptable})

    # The selected number of threads is made the one that models actually use. If it is the
    # automatically selected one, a default of an earlier call has to be removed, which is what a
    # non-positive number does: the default of the session is not necessarily the automatic one when
    # this function is called
    default_was_set = False
    if set_default:
        set_default_num_threads(0 if num_threads_selected == num_threads_auto
                                else num_threads_selected)
        default_was_set = get_default_num_threads() != num_threads_before
    # The message that points to this function has done its job once this function has been called
    _suppress_num_threads_message()

    if verbose:
        print("\nRuntime relative to the fastest number of threads of the same workload "
              "(smaller is better):")
        print_table = pd.DataFrame({"num_threads": candidates})
        for index_workload, name in enumerate(workloads):
            print_table[name] = ["%.3f" % value for value in normalized[index_workload, :]]
        print_table["aggregate"] = ["%.3f" % value for value in aggregate]
        print(print_table.to_string(index=False))
        if time_budget_reached:
            print("Fewer than %d repetitions have been measured: the time budget of %g seconds has "
                  "been reached." % (n_rep, max_time))
        if noise_is_known:
            print("Measurement noise: %.1f%%, tolerance used: %.1f%%"
                  % (100 * noise, 100 * tolerance_used))
        else:
            print("Measurement noise: not available with one repetition, tolerance used: %.1f%%"
                  % (100 * tolerance_used))
        if safeguard_was_relaxed:
            print("No number of threads is within %.0f%% of the fastest one for every workload, the "
                  "workloads disagree. The number of threads whose slowest workload is the least "
                  "slow has been selected." % (100 * max_relative_slowdown))
        if default_was_set:
            print("GPBoost now uses %d thread(s) as the tuned default of this session (it used %d). "
                  "This is not an optimal number of threads: the best number of threads depends on "
                  "the model and on the data." % (num_threads_selected, num_threads_before))
            print("Call gpboost.set_default_num_threads(%d) to use it again in a later session."
                  % num_threads_selected)
        elif set_default:
            print("GPBoost continues to use %d thread(s) by default." % num_threads_selected)
        else:
            print("%d thread(s) would be used, the default has not been changed."
                  % num_threads_selected)

    return {"num_threads": num_threads_selected,
            "num_threads_automatic": num_threads_auto,
            "num_threads_max": num_threads_max,
            "num_threads_before": num_threads_before,
            "default_was_set": default_was_set,
            "timings": timings,
            "aggregate": aggregate_table,
            "tolerance_used": tolerance_used,
            "safeguard_was_relaxed": safeguard_was_relaxed}



def _normalize_native_string(func):
    """Join log messages from native library which come by chunks."""
    msg_normalized = []

    @wraps(func)
    def wrapper(msg):
        nonlocal msg_normalized
        if msg.strip() == '':
            msg = ''.join(msg_normalized)
            msg_normalized = []
            return func(msg)
        else:
            msg_normalized.append(msg)

    return wrapper


def _log_info(msg):
    _LOGGER.info(msg)


def _log_warning(msg):
    _LOGGER.warning(msg)


@_normalize_native_string
def _log_native(msg):
    _LOGGER.info(msg)


def _log_callback(msg):
    """Redirect logs from native library into Python."""
    _log_native("{0:s}".format(msg.decode('utf-8')))


def _load_lib():
    """Load GPBoost library."""
    lib_path = find_lib_path()
    if len(lib_path) == 0:
        return None
    lib = ctypes.cdll.LoadLibrary(lib_path[0])
    lib.LGBM_GetLastError.restype = ctypes.c_char_p
    callback = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
    lib.callback = callback(_log_callback)
    if lib.LGBM_RegisterLogCallback(lib.callback) != 0:
        raise GPBoostError(lib.LGBM_GetLastError().decode('utf-8'))
    _load_blas(lib)
    return lib


def _load_blas(lib):
    """Use the BLAS library of scipy for dense matrix calculations, see get_blas().

    threadpoolctl lists the BLAS libraries that are loaded in the process, and GPBoost uses the first
    OpenBLAS or MKL with 32-bit integers among them, e.g., the OpenBLAS of scipy but not the one of
    numpy. On macOS, Apple's Accelerate is used otherwise, which is also the library of the scipy
    wheels for macOS 14 and later. On Apple silicon, Accelerate is tried first, since it is faster
    than OpenBLAS there.
    """
    library_paths = [blas_library["filepath"] for blas_library in threadpool_info()
                     if blas_library["internal_api"] in ("openblas", "mkl")]
    if sys.platform == "win32":
        # threadpoolctl does not list the OpenBLAS of the scipy wheels for Windows on ARM64, whose
        # file name has no prefix 'lib' (scipy_openblas-<hash>.dll)
        scipy_libs = os.path.join(os.path.dirname(os.path.dirname(scipy.__file__)), "scipy.libs")
        library_paths += glob.glob(os.path.join(scipy_libs, "scipy_openblas*.dll"))
    if sys.platform == "darwin":
        accelerate = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        if platform.machine() == "arm64":
            library_paths.insert(0, accelerate)
        else:
            library_paths.append(accelerate)
    for library_path in library_paths:
        success = ctypes.c_int(0)
        path = ctypes.c_char_p(library_path.encode('utf-8'))
        if lib.GPB_LoadBLAS(path, ctypes.byref(success)) != 0:
            raise GPBoostError(lib.LGBM_GetLastError().decode('utf-8'))
        if success.value == 1:
            return


_LIB = _load_lib()

NUMERIC_TYPES = (int, float, bool)


def _safe_call(ret):
    """Check the return value from C API call.

    Parameters
    ----------
    ret : int
        The return value from C API calls.
    """
    if ret != 0:
        raise GPBoostError(_LIB.LGBM_GetLastError().decode('utf-8'))


def is_numeric(obj):
    """Check whether object is a number or not, include numpy number, etc."""
    try:
        float(obj)
        return True
    except (TypeError, ValueError):
        # TypeError: obj is not a string or a number
        # ValueError: invalid literal
        return False


def is_numpy_1d_array(data):
    """Check whether data is a numpy 1-D array."""
    return isinstance(data, np.ndarray) and len(data.shape) == 1


def is_1d_list(data):
    """Check whether data is a 1-D list."""
    return isinstance(data, list) and (not data or is_numeric(data[0]))


def list_to_1d_numpy(data, dtype=np.float32, name='list'):
    """Convert data to numpy 1-D array."""
    if is_numpy_1d_array(data):
        if data.dtype == dtype:
            return data
        else:
            return data.astype(dtype=dtype, copy=False)
    elif is_1d_list(data):
        return np.asarray(data, dtype=dtype)
    elif isinstance(data, pd_Series):
        if _get_bad_pandas_dtypes([data.dtypes]):
            raise ValueError('Series.dtypes must be int, float or bool')
        return np.asarray(data, dtype=dtype)  # SparseArray should be supported as well
    else:
        raise TypeError("Wrong type({0}) for {1}.\n"
                        "It should be list, numpy 1-D array or pandas Series".format(type(data).__name__, name))


def cfloat32_array_to_numpy(cptr, length):
    """Convert a ctypes float pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_float)):
        return np.fromiter(cptr, dtype=np.float32, count=length)
    else:
        raise RuntimeError('Expected float pointer')


def cfloat64_array_to_numpy(cptr, length):
    """Convert a ctypes double pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_double)):
        return np.fromiter(cptr, dtype=np.float64, count=length)
    else:
        raise RuntimeError('Expected double pointer')


def cint32_array_to_numpy(cptr, length):
    """Convert a ctypes int pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_int32)):
        return np.fromiter(cptr, dtype=np.int32, count=length)
    else:
        raise RuntimeError('Expected int32 pointer')


def cint64_array_to_numpy(cptr, length):
    """Convert a ctypes int pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_int64)):
        return np.fromiter(cptr, dtype=np.int64, count=length)
    else:
        raise RuntimeError('Expected int64 pointer')


def c_str(string):
    """Convert a Python string to C string."""
    return ctypes.c_char_p(string.encode('utf-8'))


def string_array_c_str(string_array):
    """Convert a list/array of Python strings to a contiguous (in memory) sequence of C strings."""
    return ctypes.c_char_p("\0".join(string_array).encode('utf-8'))


def c_array(ctype, values):
    """Convert a Python array to C array."""
    return (ctype * len(values))(*values)


def json_default_with_numpy(obj):
    """Convert numpy classes to JSON serializable objects."""
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def param_dict_to_str(data):
    """Convert Python dictionary to string, which is passed to C API."""
    if data is None or not data:
        return ""
    pairs = []
    for key, val in data.items():
        if isinstance(val, (list, tuple, set)) or is_numpy_1d_array(val):
            def to_string(x):
                if isinstance(x, (list, tuple)) or is_numpy_1d_array(x):
                    # the strings in nested lists are feature names of interaction constraints, in which spaces
                    # would separate parameters; a Dataset receives them, only the Booster converts them to indices
                    return "[{}]".format(','.join(str(_normalize_feature_name(v)) for v in x))
                else:
                    return str(x)

            pairs.append(str(key) + '=' + ','.join(map(to_string, val)))
        elif isinstance(val, (str, NUMERIC_TYPES)) or is_numeric(val):
            pairs.append(str(key) + '=' + str(val))
        elif val is not None:
            raise TypeError('Unknown type of parameter:%s, got:%s'
                            % (key, type(val).__name__))
    return ' '.join(pairs)


class _TempFile:
    def __enter__(self):
        with NamedTemporaryFile(prefix="gpboost_tmp_", delete=True) as f:
            self.name = f.name
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.path.isfile(self.name):
            os.remove(self.name)

    def readlines(self):
        with open(self.name, "r+") as f:
            ret = f.readlines()
        return ret

    def writelines(self, lines):
        with open(self.name, "w+") as f:
            f.writelines(lines)


class GPBoostError(Exception):
    """Error thrown by GPBoost."""

    pass


# DeprecationWarning is not shown by default, so let's create our own with higher level
class LGBMDeprecationWarning(UserWarning):
    """Custom deprecation warning."""

    pass


class _ConfigAliases:
    aliases = {"bin_construct_sample_cnt": {"bin_construct_sample_cnt",
                                            "subsample_for_bin"},
               "boosting": {"boosting",
                            "boosting_type",
                            "boost"},
               "categorical_feature": {"categorical_feature",
                                       "cat_feature",
                                       "categorical_column",
                                       "cat_column"},
               "data_random_seed": {"data_random_seed",
                                    "data_seed"},
               "early_stopping_round": {"early_stopping_round",
                                        "early_stopping_rounds",
                                        "early_stopping",
                                        "n_iter_no_change"},
               "enable_bundle": {"enable_bundle",
                                 "is_enable_bundle",
                                 "bundle"},
               "eval_at": {"eval_at",
                           "ndcg_eval_at",
                           "ndcg_at",
                           "map_eval_at",
                           "map_at"},
               "group_column": {"group_column",
                                "group",
                                "group_id",
                                "query_column",
                                "query",
                                "query_id"},
               "header": {"header",
                          "has_header"},
               "ignore_column": {"ignore_column",
                                 "ignore_feature",
                                 "blacklist"},
               "is_enable_sparse": {"is_enable_sparse",
                                    "is_sparse",
                                    "enable_sparse",
                                    "sparse"},
               "label_column": {"label_column",
                                "label"},
               "local_listen_port": {"local_listen_port",
                                     "local_port",
                                     "port"},
               "machines": {"machines",
                            "workers",
                            "nodes"},
               "metric": {"metric",
                          "metrics",
                          "metric_types"},
               "num_class": {"num_class",
                             "num_classes"},
               "num_iterations": {"num_iterations",
                                  "num_iteration",
                                  "n_iter",
                                  "num_tree",
                                  "num_trees",
                                  "num_round",
                                  "num_rounds",
                                  "num_boost_round",
                                  "n_estimators"},
               "num_machines": {"num_machines",
                                "num_machine"},
               "num_threads": {"num_threads",
                               "num_thread",
                               "nthread",
                               "nthreads",
                               "n_jobs"},
               "objective": {"objective",
                             "likelihood",
                             "objective_type",
                             "app",
                             "application"},
               "pre_partition": {"pre_partition",
                                 "is_pre_partition"},
               "tree_learner": {"tree_learner",
                                "tree",
                                "tree_type",
                                "tree_learner_type"},
               "two_round": {"two_round",
                             "two_round_loading",
                             "use_two_round_loading"},
               "verbosity": {"verbosity",
                             "verbose"},
               "weight_column": {"weight_column",
                                 "weight"}}

    @classmethod
    def get(cls, *args):
        ret = set()
        for i in args:
            ret |= cls.aliases.get(i, {i})
        return ret


def _choose_param_value(main_param_name: str, params: Dict[str, Any], default_value: Any) -> Dict[str, Any]:
    """Get a single parameter value, accounting for aliases.

    Parameters
    ----------
    main_param_name : str
        Name of the main parameter to get a value for. One of the keys of ``_ConfigAliases``.
    params : dict
        Dictionary of GPBoost parameters.
    default_value : Any
        Default value to use for the parameter, if none is found in ``params``.

    Returns
    -------
    params : dict
        A ``params`` dict with exactly one value for ``main_param_name``, and all aliases ``main_param_name`` removed.
        If both ``main_param_name`` and one or more aliases for it are found, the value of ``main_param_name`` will be preferred.
    """
    # avoid side effects on passed-in parameters
    params = deepcopy(params)

    # find a value, and remove other aliases with .pop()
    # prefer the value of 'main_param_name' if it exists, otherwise search the aliases
    found_value = None
    if main_param_name in params.keys():
        found_value = params[main_param_name]

    for param in _ConfigAliases.get(main_param_name):
        val = params.pop(param, None)
        if found_value is None and val is not None:
            found_value = val

    if found_value is not None:
        params[main_param_name] = found_value
    else:
        params[main_param_name] = default_value

    return params


MAX_INT32 = (1 << 31) - 1

"""Macro definition of data type in C API of GPBoost"""
C_API_DTYPE_FLOAT32 = 0
C_API_DTYPE_FLOAT64 = 1
C_API_DTYPE_INT32 = 2
C_API_DTYPE_INT64 = 3

"""Matrix is row major in Python"""
C_API_IS_ROW_MAJOR = 1

"""Macro definition of prediction type in C API of GPBoost"""
C_API_PREDICT_NORMAL = 0
C_API_PREDICT_RAW_SCORE = 1
C_API_PREDICT_LEAF_INDEX = 2
C_API_PREDICT_CONTRIB = 3

"""Macro definition of sparse matrix type"""
C_API_MATRIX_TYPE_CSR = 0
C_API_MATRIX_TYPE_CSC = 1

"""Macro definition of feature importance type"""
C_API_FEATURE_IMPORTANCE_SPLIT = 0
C_API_FEATURE_IMPORTANCE_GAIN = 1

"""Data type of data field"""
FIELD_TYPE_MAPPER = {"label": C_API_DTYPE_FLOAT32,
                     "weight": C_API_DTYPE_FLOAT32,
                     "init_score": C_API_DTYPE_FLOAT64,
                     "group": C_API_DTYPE_INT32}

"""String name to int feature importance type mapper"""
FEATURE_IMPORTANCE_TYPE_MAPPER = {"split": C_API_FEATURE_IMPORTANCE_SPLIT,
                                  "gain": C_API_FEATURE_IMPORTANCE_GAIN}


def convert_from_sliced_object(data):
    """Fix the memory of multi-dimensional sliced object."""
    if isinstance(data, np.ndarray) and isinstance(data.base, np.ndarray):
        if not data.flags.c_contiguous:
            _log_warning("Usage of np.ndarray subset (sliced data) is not recommended "
                         "due to it will double the peak memory cost in GPBoost.")
            return np.copy(data)
    return data


def c_float_array(data):
    """Get pointer of float numpy array / list."""
    if is_1d_list(data):
        data = np.asarray(data)
    if is_numpy_1d_array(data):
        data = convert_from_sliced_object(data)
        assert data.flags.c_contiguous
        if data.dtype == np.float32:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            type_data = C_API_DTYPE_FLOAT32
        elif data.dtype == np.float64:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            type_data = C_API_DTYPE_FLOAT64
        else:
            raise TypeError("Expected np.float32 or np.float64, met type({})"
                            .format(data.dtype))
    else:
        raise TypeError("Unknown type({})".format(type(data).__name__))
    return (ptr_data, type_data, data)  # return `data` to avoid the temporary copy is freed


def c_int_array(data):
    """Get pointer of int numpy array / list."""
    if is_1d_list(data):
        data = np.asarray(data)
    if is_numpy_1d_array(data):
        data = convert_from_sliced_object(data)
        assert data.flags.c_contiguous
        if data.dtype == np.int32:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            type_data = C_API_DTYPE_INT32
        elif data.dtype == np.int64:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            type_data = C_API_DTYPE_INT64
        else:
            raise TypeError("Expected np.int32 or np.int64, met type({})"
                            .format(data.dtype))
    else:
        raise TypeError("Unknown type({})".format(type(data).__name__))
    return (ptr_data, type_data, data)  # return `data` to avoid the temporary copy is freed


def _get_bad_pandas_dtypes(dtypes):
    pandas_dtype_mapper = {'int8': 'int', 'int16': 'int', 'int32': 'int',
                           'int64': 'int', 'uint8': 'int', 'uint16': 'int',
                           'uint32': 'int', 'uint64': 'int', 'bool': 'int',
                           'float16': 'float', 'float32': 'float', 'float64': 'float'}
    bad_indices = [i for i, dtype in enumerate(dtypes) if (dtype.name not in pandas_dtype_mapper
                                                           and (not is_dtype_sparse(dtype)
                                                                or dtype.subtype.name not in pandas_dtype_mapper))]
    return bad_indices


def _get_bad_pandas_dtypes_int(dtypes):
    pandas_dtype_mapper = {'int8': 'int', 'int16': 'int', 'int32': 'int',
                           'int64': 'int', 'uint8': 'int', 'uint16': 'int',
                           'uint32': 'int', 'uint64': 'int'}
    bad_indices = [i for i, dtype in enumerate(dtypes) if (dtype.name not in pandas_dtype_mapper
                                                           and (not is_dtype_sparse(dtype)
                                                                or dtype.subtype.name not in pandas_dtype_mapper))]
    return bad_indices


def _normalize_feature_name(name):
    """Return a feature name in the form in which a Dataset and a model store it.

    Spaces and line breaks separate the feature names and the lines of the text model format, so
    ``Dataset::set_feature_names()`` of the C++ library replaces them with '_'. Names given by the
    user are compared in this form, so that both the original and the stored names can be used.
    """
    if not isinstance(name, str):
        return name
    return name.replace(' ', '_').replace('\n', '_').replace('\r', '_')


def _interaction_constraints_to_indices(interaction_constraints, feature_names):
    """Convert interaction constraints with features given by names or indices to lists of indices.

    The C++ library parses every feature of a constraint as an integer index.
    """
    feature_indices = {_normalize_feature_name(name): i for i, name in enumerate(feature_names)}
    constraints = []
    for constraint in interaction_constraints:
        if not isinstance(constraint, (list, tuple, np.ndarray)):
            raise TypeError("Every element of interaction_constraints must be a list of feature names or "
                            "indices, got {!r}".format(constraint))
        indices = []
        for feature in constraint:
            if isinstance(feature, str):
                name = _normalize_feature_name(feature)
                if name not in feature_indices:
                    raise ValueError("Unknown feature '{}' in interaction_constraints".format(feature))
                indices.append(feature_indices[name])
            elif isinstance(feature, (int, np.integer)):
                if not 0 <= feature < len(feature_names):
                    raise ValueError("Feature index {} in interaction_constraints is out of range, the data has "
                                     "{} features (indices start at 0)".format(feature, len(feature_names)))
                indices.append(int(feature))
            else:
                raise TypeError("Features in interaction_constraints must be given by names or integer indices, "
                                "got {!r}".format(feature))
        constraints.append(indices)
    return constraints


def _get_feature_names_from_c_api(c_api_function, handle, num_feature):
    """Get the feature names of a Dataset or a Booster from the C API, whatever their length."""
    buffer_size = 255
    for _ in range(2):
        out_len = ctypes.c_int(0)
        required_buffer_size = ctypes.c_size_t(0)
        string_buffers = [ctypes.create_string_buffer(buffer_size) for _ in range(num_feature)]
        ptr_string_buffers = (ctypes.c_char_p * num_feature)(*map(ctypes.addressof, string_buffers))
        _safe_call(c_api_function(
            handle,
            ctypes.c_int(num_feature),
            ctypes.byref(out_len),
            ctypes.c_size_t(buffer_size),
            ctypes.byref(required_buffer_size),
            ptr_string_buffers))
        if num_feature != out_len.value:
            raise ValueError("Length of feature names doesn't equal with num_feature")
        if required_buffer_size.value <= buffer_size:
            return [string_buffers[i].value.decode('utf-8') for i in range(num_feature)]
        buffer_size = required_buffer_size.value
    raise BufferError("Allocated feature name buffer size ({}) was inferior to the needed size ({})."
                      .format(buffer_size, required_buffer_size.value))


def _data_from_pandas(data, feature_name, categorical_feature, pandas_categorical):
    if isinstance(data, pd_DataFrame):
        if len(data.shape) != 2 or data.shape[0] < 1:
            raise ValueError('Input data must be 2 dimensional and non empty.')
        if feature_name == 'auto' or feature_name is None:
            data = data.rename(columns=str)
        cat_cols = list(data.select_dtypes(include=['category']).columns)
        cat_cols_not_ordered = [col for col in cat_cols if not data[col].cat.ordered]
        if pandas_categorical is None:  # train dataset
            pandas_categorical = [list(data[col].cat.categories) for col in cat_cols]
        else:
            if len(cat_cols) != len(pandas_categorical):
                raise ValueError('train and valid dataset categorical_feature do not match.')
            for col, category in zip(cat_cols, pandas_categorical):
                if list(data[col].cat.categories) != list(category):
                    data[col] = data[col].cat.set_categories(category)
        if len(cat_cols):  # cat_cols is list
            data = data.copy()  # not alter origin DataFrame
            data[cat_cols] = data[cat_cols].apply(lambda x: x.cat.codes).replace({-1: np.nan})
        if categorical_feature is not None:
            if feature_name is None:
                feature_name = list(data.columns)
            if categorical_feature == 'auto':  # use cat cols from DataFrame
                categorical_feature = cat_cols_not_ordered
            else:  # use cat cols specified by user
                categorical_feature = list(categorical_feature)
        if feature_name == 'auto':
            feature_name = list(data.columns)
        bad_indices = _get_bad_pandas_dtypes(data.dtypes)
        if bad_indices:
            raise ValueError("DataFrame.dtypes for data must be int, float or bool.\n"
                             "Did not expect the data types in the following fields: "
                             + ', '.join(data.columns[bad_indices]))
        data = data.values
        if data.dtype != np.float32 and data.dtype != np.float64:
            data = data.astype(np.float32)
    else:
        if feature_name == 'auto':
            feature_name = None
        if categorical_feature == 'auto':
            categorical_feature = None
    return data, feature_name, categorical_feature, pandas_categorical


def _label_from_pandas(label):
    if isinstance(label, pd_DataFrame):
        if len(label.columns) > 1:
            raise ValueError('DataFrame for label cannot have multiple columns')
        if _get_bad_pandas_dtypes(label.dtypes):
            raise ValueError('DataFrame.dtypes for label must be int, float or bool')
        label = np.ravel(label.values.astype(np.float32, copy=False))
    return label


def _format_check_data(data, get_variable_names=False, data_name="data", check_data_type=True, convert_to_type=None):
    """
    Checks for correct data types, converts to numpy array, formats data, and determines variables names. Used in
    GPModel
    """
    variable_names = None
    if not isinstance(data, (np.ndarray, pd_Series, pd_DataFrame)) and not is_1d_list(data):
        raise ValueError(
            data_name + " needs to be either of type pandas.DataFrame, pandas.Series, numpy.ndarray or a 1-D list")
    if not isinstance(data, list):
        if len(data.shape) > 2 or data.shape[0] < 1:
            raise ValueError(data_name + " needs to be either 1 or 2 dimensional and it must be non empty ")
    if isinstance(data, pd_DataFrame):
        data = data.rename(columns=str)
        if check_data_type:
            bad_indices = _get_bad_pandas_dtypes(data.dtypes)
            if bad_indices:
                raise ValueError(data_name + ": DataFrame.dtypes must be int, float or bool.\n"
                                             "Did not expect the data types in the following fields: "
                                 + ', '.join(data.columns[bad_indices]))
        if get_variable_names:
            variable_names = list(data.columns)
        data = data.values
    elif isinstance(data, pd_Series):
        if check_data_type:
            if _get_bad_pandas_dtypes([data.dtypes]):
                raise ValueError(data_name + ': Series.dtypes must be int, float or bool')
        if get_variable_names:
            variable_names = [data.name]
        data = data.values
        data = data.reshape((len(data), 1))
    elif isinstance(data, np.ndarray):
        if len(data.shape) == 1:
            data = data.reshape((len(data), 1))
        if get_variable_names:
            if data.dtype.names is not None:
                variable_names = list(data.dtype.names)
            else:
                try:
                    variable_names = data.design_info.column_names  # get names for patsy DesignMatrix
                except BaseException:
                    pass
    elif is_1d_list(data):
        data = np.array(data)
        data = data.reshape((len(data), 1))
    if convert_to_type is not None:
        if data.dtype != convert_to_type:
            data = data.astype(convert_to_type)
    return data, variable_names


def _format_check_1D_data(data, data_name="data", check_data_type=True, check_must_be_int=False, convert_to_type=None):
    if not isinstance(data, (np.ndarray, pd_Series, pd_DataFrame)) and not is_1d_list(data):
        raise ValueError(
            data_name + " needs to be either 1-D pandas.DataFrame, pandas.Series, numpy.ndarray or a 1-D list")
    if not isinstance(data, list):
        if len(data.shape) != 1 or data.shape[0] < 1:
            raise ValueError(data_name + " needs to be 1 dimensional and it must be non empty ")
    if isinstance(data, pd_DataFrame):
        if check_data_type:
            if check_must_be_int:
                if _get_bad_pandas_dtypes_int([data.dtypes]):
                    raise ValueError(data_name + ': DataFrame.dtypes must be int')
            else:
                if _get_bad_pandas_dtypes([data.dtypes]):
                    raise ValueError(data_name + ': DataFrame.dtypes must be int, float or bool')
        data = np.ravel(data.values)
    elif isinstance(data, pd_Series):
        if check_data_type:
            if check_must_be_int:
                if _get_bad_pandas_dtypes_int([data.dtypes]):
                    raise ValueError(data_name + ': Series.dtypes must be int')
            else:
                if _get_bad_pandas_dtypes([data.dtypes]):
                    raise ValueError(data_name + ': Series.dtypes must be int, float or bool')
        data = data.values
    elif isinstance(data, np.ndarray):
        if check_must_be_int:
            if not np.issubdtype(data.dtype, np.integer):
                raise ValueError(data_name + ': must be of integer type')
    elif is_1d_list(data):
        data = np.array(data)
    if convert_to_type is not None:
        if data.dtype != convert_to_type:
            data = data.astype(convert_to_type)
    # The data are passed to C++ by a pointer to their first element, which requires contiguous memory
    #   (a column of a two-dimensional array, e.g., is not contiguous)
    return np.ascontiguousarray(data)


def _group_data_to_c_str(group_data):
    """Group labels in column-major order as one string per label, the format for C++."""
    return string_array_c_str(group_data.astype(np.dtype(str)).flatten(order='F'))


def _num_groups(group_data):
    """Number of different groups in every column of the grouping data."""
    return np.array([len(np.unique(group_data[:, i].astype(np.dtype(str)))) for i in range(group_data.shape[1])])


def _cluster_ids_to_int(cluster_ids):
    """Cluster IDs as integers for C++. Labels that are not integers are mapped to 0, 1, ..., and the map is returned
    for converting the cluster IDs of predictions (None if no map is needed)."""
    map_to_int = None
    if not np.issubdtype(cluster_ids.dtype, np.integer):
        create_map = True
        if np.issubdtype(cluster_ids.dtype, np.double):
            if (np.floor(cluster_ids) == cluster_ids).all():
                create_map = False
        if create_map:
            map_to_int = dict([(cl_name, cl_int) for cl_int, cl_name in enumerate(sorted(set(cluster_ids)))])
            cluster_ids = np.array([map_to_int[cl_name] for cl_name in cluster_ids])
    return cluster_ids.astype(np.int32), map_to_int


def _cluster_ids_pred_to_int(cluster_ids_pred, map_to_int):
    """Cluster IDs of predictions as integers for C++, encoded with the map of the cluster IDs of the data returned by
    '_cluster_ids_to_int'. Labels that are not in the map are mapped to integers that the data does not use."""
    if map_to_int is None:
        is_integer = np.issubdtype(cluster_ids_pred.dtype, np.integer)
        if np.issubdtype(cluster_ids_pred.dtype, np.double):
            is_integer = (np.floor(cluster_ids_pred) == cluster_ids_pred).all()
        if not is_integer:
            raise ValueError("'cluster_ids_pred' needs to be of type int as the data provided in 'cluster_ids' "
                             "when initializing the model was also int (or 'cluster_ids' was not provided)")
    else:
        cluster_ids_pred_map_to_int = dict(
            [(cl_name, cl_int) for cl_int, cl_name in enumerate(sorted(set(cluster_ids_pred)))])
        for key in cluster_ids_pred_map_to_int:
            if key in map_to_int:
                cluster_ids_pred_map_to_int[key] = map_to_int[key]
            else:
                cluster_ids_pred_map_to_int[key] = cluster_ids_pred_map_to_int[key] + len(map_to_int)
        cluster_ids_pred = np.array([cluster_ids_pred_map_to_int[x] for x in cluster_ids_pred])
    return cluster_ids_pred.astype(np.int32)


def _conditioning_data_matrix(data, data_name, num_data, num_cols):
    """Numeric data matrix of 'set_conditioning_data' with 'num_data' rows and 'num_cols' columns."""
    if data is None:
        raise ValueError("The argument '" + data_name + "' is missing")
    data, _ = _format_check_data(data=data, data_name=data_name, check_data_type=True, convert_to_type=np.float64)
    if data.shape[0] != num_data:
        raise ValueError("Incorrect number of data points in '" + data_name + "'")
    if data.shape[1] != num_cols:
        raise ValueError("Incorrect number of columns in '" + data_name + "'")
    return data


def _gp_model_pars_of_iteration_from_saved_data(save_data):
    """Covariance and auxiliary parameters of the gp_model after every saved iteration (one row per iteration) of a
    model saved with the raw data, or None if they have not been saved."""
    pars = save_data.get("gp_model_pars_of_iteration")
    if pars is None or save_data.get("raw_data") is None:
        return None
    num_iter = int(pars["num_iterations"])
    cov_pars = np.atleast_1d(np.asarray(pars["cov_pars"], dtype=np.float64)).reshape((num_iter, -1))
    aux_pars = None
    if pars.get("aux_pars") is not None and np.size(pars["aux_pars"]) > 0:
        aux_pars = np.atleast_1d(np.asarray(pars["aux_pars"], dtype=np.float64)).reshape((num_iter, -1))
    return cov_pars, aux_pars


def _dump_pandas_categorical(pandas_categorical, file_name=None):
    pandas_str = ('\npandas_categorical:'
                  + json.dumps(pandas_categorical, default=json_default_with_numpy)
                  + '\n')
    if file_name is not None:
        with open(file_name, 'a') as f:
            f.write(pandas_str)
    return pandas_str


def _load_pandas_categorical(file_name=None, model_str=None):
    pandas_key = 'pandas_categorical:'
    offset = -len(pandas_key)
    if file_name is not None:
        max_offset = -os.path.getsize(file_name)
        with open(file_name, 'rb') as f:
            while True:
                if offset < max_offset:
                    offset = max_offset
                f.seek(offset, os.SEEK_END)
                lines = f.readlines()
                if len(lines) >= 2:
                    break
                offset *= 2
        last_line = lines[-1].decode('utf-8').strip()
        if not last_line.startswith(pandas_key):
            last_line = lines[-2].decode('utf-8').strip()
    elif model_str is not None:
        idx = model_str.rfind('\n', 0, offset)
        last_line = model_str[idx:].strip()
    if last_line.startswith(pandas_key):
        return json.loads(last_line[len(pandas_key):])
    else:
        return None


class _InnerPredictor:
    """_InnerPredictor of GPBoost.

    Not exposed to user.
    Used only for prediction, usually used for continued training.

    .. note::

        Can be converted from Booster, but cannot be converted to Booster.
    """

    def __init__(self, model_file=None, booster_handle=None, pred_parameter=None):
        """Initialize the _InnerPredictor.

        Parameters
        ----------
        model_file : string or None, optional (default=None)
            Path to the model file.
        booster_handle : object or None, optional (default=None)
            Handle of Booster.
        pred_parameter: dict or None, optional (default=None)
            Other parameters for the prediciton.
        """
        self.handle = ctypes.c_void_p()
        self.__is_manage_handle = True
        if model_file is not None:
            """Prediction task"""
            out_num_iterations = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterCreateFromModelfile(
                c_str(model_file),
                ctypes.byref(out_num_iterations),
                ctypes.byref(self.handle)))
            out_num_class = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterGetNumClasses(
                self.handle,
                ctypes.byref(out_num_class)))
            self.num_class = out_num_class.value
            self.num_total_iteration = out_num_iterations.value
            self.pandas_categorical = _load_pandas_categorical(file_name=model_file)
        elif booster_handle is not None:
            self.__is_manage_handle = False
            self.handle = booster_handle
            out_num_class = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterGetNumClasses(
                self.handle,
                ctypes.byref(out_num_class)))
            self.num_class = out_num_class.value
            self.num_total_iteration = self.current_iteration()
            self.pandas_categorical = None
        else:
            raise TypeError('Need model_file or booster_handle to create a predictor')

        pred_parameter = {} if pred_parameter is None else pred_parameter
        self.pred_parameter = param_dict_to_str(pred_parameter)

    def __del__(self):
        try:
            if self.__is_manage_handle:
                _safe_call(_LIB.LGBM_BoosterFree(self.handle))
        except AttributeError:
            pass

    def __getstate__(self):
        this = self.__dict__.copy()
        this.pop('handle', None)
        return this

    def predict(self, data, start_iteration=0, num_iteration=-1,
                raw_score=False, pred_leaf=False, pred_contrib=False, data_has_header=False,
                is_reshape=True):
        """Predict logic.

        Parameters
        ----------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame or scipy.sparse
            Data source for prediction.
            When data type is string, it represents the path of txt file.
        start_iteration : int, optional (default=0)
            Start index of the iteration to predict.
        num_iteration : int, optional (default=-1)
            Iteration used for prediction.
        raw_score : bool, optional (default=False)
            Whether to predict raw scores.
        pred_leaf : bool, optional (default=False)
            Whether to predict leaf index.
        pred_contrib : bool, optional (default=False)
            Whether to predict feature contributions.
        data_has_header : bool, optional (default=False)
            Whether data has header.
            Used only for txt data.
        is_reshape : bool, optional (default=True)
            Whether to reshape to (nrow, ncol).

        Returns
        -------
        result : numpy array, scipy.sparse or list of scipy.sparse
            Prediction result.
            Can be sparse or a list of sparse objects (each element represents predictions for one class) for feature contributions (when ``pred_contrib=True``).
        """
        if isinstance(data, Dataset):
            raise TypeError("Cannot use Dataset instance for prediction, please use raw data instead")
        data = _data_from_pandas(data, None, None, self.pandas_categorical)[0]
        predict_type = C_API_PREDICT_NORMAL
        if raw_score:
            predict_type = C_API_PREDICT_RAW_SCORE
        if pred_leaf:
            predict_type = C_API_PREDICT_LEAF_INDEX
        if pred_contrib:
            predict_type = C_API_PREDICT_CONTRIB
        int_data_has_header = 1 if data_has_header else 0

        if isinstance(data, str):
            with _TempFile() as f:
                _safe_call(_LIB.LGBM_BoosterPredictForFile(
                    self.handle,
                    c_str(data),
                    ctypes.c_int(int_data_has_header),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    c_str(self.pred_parameter),
                    c_str(f.name)))
                lines = f.readlines()
                nrow = len(lines)
                preds = [float(token) for line in lines for token in line.split('\t')]
                preds = np.asarray(preds, dtype=np.float64)
        elif isinstance(data, scipy.sparse.csr_matrix):
            preds, nrow = self.__pred_for_csr(data, start_iteration, num_iteration, predict_type)
        elif isinstance(data, scipy.sparse.csc_matrix):
            preds, nrow = self.__pred_for_csc(data, start_iteration, num_iteration, predict_type)
        elif isinstance(data, np.ndarray):
            preds, nrow = self.__pred_for_np2d(data, start_iteration, num_iteration, predict_type)
        elif isinstance(data, list):
            try:
                data = np.array(data)
            except BaseException:
                raise ValueError('Cannot convert data list to numpy array.')
            preds, nrow = self.__pred_for_np2d(data, start_iteration, num_iteration, predict_type)
        elif isinstance(data, dt_DataTable):
            preds, nrow = self.__pred_for_np2d(data.to_numpy(), start_iteration, num_iteration, predict_type)
        else:
            try:
                _log_warning('Converting data to scipy sparse matrix.')
                csr = scipy.sparse.csr_matrix(data)
            except BaseException:
                raise TypeError('Cannot predict data for type {}'.format(type(data).__name__))
            preds, nrow = self.__pred_for_csr(csr, start_iteration, num_iteration, predict_type)
        if pred_leaf:
            preds = preds.astype(np.int32)
        is_sparse = scipy.sparse.issparse(preds) or isinstance(preds, list)
        if is_reshape and not is_sparse and preds.size != nrow:
            if preds.size % nrow == 0:
                preds = preds.reshape(nrow, -1)
            else:
                raise ValueError('Length of predict result (%d) cannot be divide nrow (%d)'
                                 % (preds.size, nrow))
        return preds

    def __get_num_preds(self, start_iteration, num_iteration, nrow, predict_type):
        """Get size of prediction result."""
        if nrow > MAX_INT32:
            raise GPBoostError('GPBoost cannot perform prediction for data'
                               'with number of rows greater than MAX_INT32 (%d).\n'
                               'You can split your data into chunks'
                               'and then concatenate predictions for them' % MAX_INT32)
        n_preds = ctypes.c_int64(0)
        _safe_call(_LIB.LGBM_BoosterCalcNumPredict(
            self.handle,
            ctypes.c_int(nrow),
            ctypes.c_int(predict_type),
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            ctypes.byref(n_preds)))
        return n_preds.value

    def __pred_for_np2d(self, mat, start_iteration, num_iteration, predict_type):
        """Predict for a 2-D numpy matrix."""
        if len(mat.shape) != 2:
            raise ValueError('Input numpy.ndarray or list must be 2 dimensional')

        def inner_predict(mat, start_iteration, num_iteration, predict_type, preds=None):
            if mat.dtype == np.float32 or mat.dtype == np.float64:
                data = np.asarray(mat.reshape(mat.size), dtype=mat.dtype)
            else:  # change non-float data to float data, need to copy
                data = np.asarray(mat.reshape(mat.size), dtype=np.float32)
            ptr_data, type_ptr_data, _ = c_float_array(data)
            n_preds = self.__get_num_preds(start_iteration, num_iteration, mat.shape[0], predict_type)
            if preds is None:
                preds = np.zeros(n_preds, dtype=np.float64)
            elif len(preds.shape) != 1 or len(preds) != n_preds:
                raise ValueError("Wrong length of pre-allocated predict array")
            out_num_preds = ctypes.c_int64(0)
            _safe_call(_LIB.LGBM_BoosterPredictForMat(
                self.handle,
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int(mat.shape[0]),
                ctypes.c_int(mat.shape[1]),
                ctypes.c_int(C_API_IS_ROW_MAJOR),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                c_str(self.pred_parameter),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            if n_preds != out_num_preds.value:
                raise ValueError("Wrong length for predict results")
            return preds, mat.shape[0]

        nrow = mat.shape[0]
        if nrow > MAX_INT32:
            sections = np.arange(start=MAX_INT32, stop=nrow, step=MAX_INT32)
            # __get_num_preds() cannot work with nrow > MAX_INT32, so calculate overall number of predictions piecemeal
            n_preds = [self.__get_num_preds(start_iteration, num_iteration, i, predict_type) for i in
                       np.diff([0] + list(sections) + [nrow])]
            n_preds_sections = np.array([0] + n_preds, dtype=np.intp).cumsum()
            preds = np.zeros(sum(n_preds), dtype=np.float64)
            for chunk, (start_idx_pred, end_idx_pred) in zip(np.array_split(mat, sections),
                                                             zip(n_preds_sections, n_preds_sections[1:])):
                # avoid memory consumption by arrays concatenation operations
                inner_predict(chunk, start_iteration, num_iteration, predict_type, preds[start_idx_pred:end_idx_pred])
            return preds, nrow
        else:
            return inner_predict(mat, start_iteration, num_iteration, predict_type)

    def __create_sparse_native(self, cs, out_shape, out_ptr_indptr, out_ptr_indices, out_ptr_data,
                               indptr_type, data_type, is_csr=True):
        # create numpy array from output arrays
        data_indices_len = out_shape[0]
        indptr_len = out_shape[1]
        if indptr_type == C_API_DTYPE_INT32:
            out_indptr = cint32_array_to_numpy(out_ptr_indptr, indptr_len)
        elif indptr_type == C_API_DTYPE_INT64:
            out_indptr = cint64_array_to_numpy(out_ptr_indptr, indptr_len)
        else:
            raise TypeError("Expected int32 or int64 type for indptr")
        if data_type == C_API_DTYPE_FLOAT32:
            out_data = cfloat32_array_to_numpy(out_ptr_data, data_indices_len)
        elif data_type == C_API_DTYPE_FLOAT64:
            out_data = cfloat64_array_to_numpy(out_ptr_data, data_indices_len)
        else:
            raise TypeError("Expected float32 or float64 type for data")
        out_indices = cint32_array_to_numpy(out_ptr_indices, data_indices_len)
        # break up indptr based on number of rows (note more than one matrix in multiclass case)
        per_class_indptr_shape = cs.indptr.shape[0]
        # for CSC there is extra column added
        if not is_csr:
            per_class_indptr_shape += 1
        out_indptr_arrays = np.split(out_indptr, out_indptr.shape[0] / per_class_indptr_shape)
        # reformat output into a csr or csc matrix or list of csr or csc matrices
        cs_output_matrices = []
        offset = 0
        for cs_indptr in out_indptr_arrays:
            matrix_indptr_len = cs_indptr[cs_indptr.shape[0] - 1]
            cs_indices = out_indices[offset + cs_indptr[0]:offset + matrix_indptr_len]
            cs_data = out_data[offset + cs_indptr[0]:offset + matrix_indptr_len]
            offset += matrix_indptr_len
            # same shape as input csr or csc matrix except extra column for expected value
            cs_shape = [cs.shape[0], cs.shape[1] + 1]
            # note: make sure we copy data as it will be deallocated next
            if is_csr:
                cs_output_matrices.append(scipy.sparse.csr_matrix((cs_data, cs_indices, cs_indptr), cs_shape))
            else:
                cs_output_matrices.append(scipy.sparse.csc_matrix((cs_data, cs_indices, cs_indptr), cs_shape))
        # free the temporary native indptr, indices, and data
        _safe_call(_LIB.LGBM_BoosterFreePredictSparse(out_ptr_indptr, out_ptr_indices, out_ptr_data,
                                                      ctypes.c_int(indptr_type), ctypes.c_int(data_type)))
        if len(cs_output_matrices) == 1:
            return cs_output_matrices[0]
        return cs_output_matrices

    def __pred_for_csr(self, csr, start_iteration, num_iteration, predict_type):
        """Predict for a CSR data."""

        def inner_predict(csr, start_iteration, num_iteration, predict_type, preds=None):
            nrow = len(csr.indptr) - 1
            n_preds = self.__get_num_preds(start_iteration, num_iteration, nrow, predict_type)
            if preds is None:
                preds = np.zeros(n_preds, dtype=np.float64)
            elif len(preds.shape) != 1 or len(preds) != n_preds:
                raise ValueError("Wrong length of pre-allocated predict array")
            out_num_preds = ctypes.c_int64(0)

            ptr_indptr, type_ptr_indptr, __ = c_int_array(csr.indptr)
            ptr_data, type_ptr_data, _ = c_float_array(csr.data)

            assert csr.shape[1] <= MAX_INT32
            csr_indices = csr.indices.astype(np.int32, copy=False)

            _safe_call(_LIB.LGBM_BoosterPredictForCSR(
                self.handle,
                ptr_indptr,
                ctypes.c_int32(type_ptr_indptr),
                csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csr.indptr)),
                ctypes.c_int64(len(csr.data)),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                c_str(self.pred_parameter),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            if n_preds != out_num_preds.value:
                raise ValueError("Wrong length for predict results")
            return preds, nrow

        def inner_predict_sparse(csr, start_iteration, num_iteration, predict_type):
            ptr_indptr, type_ptr_indptr, __ = c_int_array(csr.indptr)
            ptr_data, type_ptr_data, _ = c_float_array(csr.data)
            csr_indices = csr.indices.astype(np.int32, copy=False)
            matrix_type = C_API_MATRIX_TYPE_CSR
            if type_ptr_indptr == C_API_DTYPE_INT32:
                out_ptr_indptr = ctypes.POINTER(ctypes.c_int32)()
            else:
                out_ptr_indptr = ctypes.POINTER(ctypes.c_int64)()
            out_ptr_indices = ctypes.POINTER(ctypes.c_int32)()
            if type_ptr_data == C_API_DTYPE_FLOAT32:
                out_ptr_data = ctypes.POINTER(ctypes.c_float)()
            else:
                out_ptr_data = ctypes.POINTER(ctypes.c_double)()
            out_shape = np.zeros(2, dtype=np.int64)
            _safe_call(_LIB.LGBM_BoosterPredictSparseOutput(
                self.handle,
                ptr_indptr,
                ctypes.c_int32(type_ptr_indptr),
                csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csr.indptr)),
                ctypes.c_int64(len(csr.data)),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                c_str(self.pred_parameter),
                ctypes.c_int(matrix_type),
                out_shape.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_ptr_indptr),
                ctypes.byref(out_ptr_indices),
                ctypes.byref(out_ptr_data)))
            matrices = self.__create_sparse_native(csr, out_shape, out_ptr_indptr, out_ptr_indices, out_ptr_data,
                                                   type_ptr_indptr, type_ptr_data, is_csr=True)
            nrow = len(csr.indptr) - 1
            return matrices, nrow

        if predict_type == C_API_PREDICT_CONTRIB:
            return inner_predict_sparse(csr, start_iteration, num_iteration, predict_type)
        nrow = len(csr.indptr) - 1
        if nrow > MAX_INT32:
            sections = [0] + list(np.arange(start=MAX_INT32, stop=nrow, step=MAX_INT32)) + [nrow]
            # __get_num_preds() cannot work with nrow > MAX_INT32, so calculate overall number of predictions piecemeal
            n_preds = [self.__get_num_preds(start_iteration, num_iteration, i, predict_type) for i in np.diff(sections)]
            n_preds_sections = np.array([0] + n_preds, dtype=np.intp).cumsum()
            preds = np.zeros(sum(n_preds), dtype=np.float64)
            for (start_idx, end_idx), (start_idx_pred, end_idx_pred) in zip(zip(sections, sections[1:]),
                                                                            zip(n_preds_sections,
                                                                                n_preds_sections[1:])):
                # avoid memory consumption by arrays concatenation operations
                inner_predict(csr[start_idx:end_idx], start_iteration, num_iteration, predict_type,
                              preds[start_idx_pred:end_idx_pred])
            return preds, nrow
        else:
            return inner_predict(csr, start_iteration, num_iteration, predict_type)

    def __pred_for_csc(self, csc, start_iteration, num_iteration, predict_type):
        """Predict for a CSC data."""

        def inner_predict_sparse(csc, start_iteration, num_iteration, predict_type):
            ptr_indptr, type_ptr_indptr, __ = c_int_array(csc.indptr)
            ptr_data, type_ptr_data, _ = c_float_array(csc.data)
            csc_indices = csc.indices.astype(np.int32, copy=False)
            matrix_type = C_API_MATRIX_TYPE_CSC
            if type_ptr_indptr == C_API_DTYPE_INT32:
                out_ptr_indptr = ctypes.POINTER(ctypes.c_int32)()
            else:
                out_ptr_indptr = ctypes.POINTER(ctypes.c_int64)()
            out_ptr_indices = ctypes.POINTER(ctypes.c_int32)()
            if type_ptr_data == C_API_DTYPE_FLOAT32:
                out_ptr_data = ctypes.POINTER(ctypes.c_float)()
            else:
                out_ptr_data = ctypes.POINTER(ctypes.c_double)()
            out_shape = np.zeros(2, dtype=np.int64)
            _safe_call(_LIB.LGBM_BoosterPredictSparseOutput(
                self.handle,
                ptr_indptr,
                ctypes.c_int32(type_ptr_indptr),
                csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csc.indptr)),
                ctypes.c_int64(len(csc.data)),
                ctypes.c_int64(csc.shape[0]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                c_str(self.pred_parameter),
                ctypes.c_int(matrix_type),
                out_shape.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_ptr_indptr),
                ctypes.byref(out_ptr_indices),
                ctypes.byref(out_ptr_data)))
            matrices = self.__create_sparse_native(csc, out_shape, out_ptr_indptr, out_ptr_indices, out_ptr_data,
                                                   type_ptr_indptr, type_ptr_data, is_csr=False)
            nrow = csc.shape[0]
            return matrices, nrow

        nrow = csc.shape[0]
        if nrow > MAX_INT32:
            return self.__pred_for_csr(csc.tocsr(), start_iteration, num_iteration, predict_type)
        if predict_type == C_API_PREDICT_CONTRIB:
            return inner_predict_sparse(csc, start_iteration, num_iteration, predict_type)
        n_preds = self.__get_num_preds(start_iteration, num_iteration, nrow, predict_type)
        preds = np.zeros(n_preds, dtype=np.float64)
        out_num_preds = ctypes.c_int64(0)

        ptr_indptr, type_ptr_indptr, __ = c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _ = c_float_array(csc.data)

        assert csc.shape[0] <= MAX_INT32
        csc_indices = csc.indices.astype(np.int32, copy=False)

        _safe_call(_LIB.LGBM_BoosterPredictForCSC(
            self.handle,
            ptr_indptr,
            ctypes.c_int32(type_ptr_indptr),
            csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ptr_data,
            ctypes.c_int(type_ptr_data),
            ctypes.c_int64(len(csc.indptr)),
            ctypes.c_int64(len(csc.data)),
            ctypes.c_int64(csc.shape[0]),
            ctypes.c_int(predict_type),
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            c_str(self.pred_parameter),
            ctypes.byref(out_num_preds),
            preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def current_iteration(self):
        """Get the index of the current iteration.

        Returns
        -------
        cur_iter : int
            The index of the current iteration.
        """
        out_cur_iter = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterGetCurrentIteration(
            self.handle,
            ctypes.byref(out_cur_iter)))
        return out_cur_iter.value


class Dataset:
    """Dataset in GPBoost."""

    # The fidelity indicator of an AR1 multifidelity model that 'train()' or 'cv()' have added as a feature. These are
    # class attributes so that Datasets pickled by versions without them get the defaults
    _ar1_mf_fidelity_added = False
    _ar1_mf_fidelity = None

    def __init__(self, data, label=None, reference=None,
                 weight=None, group=None, init_score=None, silent=False,
                 feature_name='auto', categorical_feature='auto', params=None,
                 free_raw_data=False):
        """Initialize Dataset.

        Parameters
        ----------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame, scipy.sparse or list of numpy arrays
            Data source of Dataset.
            If string, it represents the path to txt file.
        label : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Label of the data.
        reference : Dataset or None, optional (default=None)
            If this is Dataset for validation, training data should be used as reference.
        weight : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Weight for each instance.
        group : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        init_score : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Init score for Dataset.
        silent : bool, optional (default=False)
            Whether to print messages during construction.
        feature_name : list of strings or 'auto', optional (default="auto")
            Feature names.
            If 'auto' and data is pandas DataFrame, data columns names are used.
            Spaces and line breaks in the names are replaced with '_'.
        categorical_feature : list of strings or int, or 'auto', optional (default="auto")
            Categorical features.
            If list of int, interpreted as indices.
            If list of strings, interpreted as feature names (need to specify ``feature_name`` as well).
            If 'auto' and data is pandas DataFrame, pandas unordered categorical columns are used.
            All values in categorical features should be less than int32 max value (2147483647).
            Large values could be memory consuming. Consider using consecutive integers starting from zero.
            All negative values in categorical features will be treated as missing values.
            The output cannot be monotonically constrained with respect to a categorical feature.
        params : dict or None, optional (default=None)
            Other parameters for Dataset.
        free_raw_data : bool, optional (default=False)
            If True, raw data is freed after constructing inner Dataset.
        """
        self.handle = None
        self.data = data
        self.label = label
        self.reference = reference
        self.weight = weight
        self.group = group
        self.init_score = init_score
        self.silent = silent
        self.feature_name = feature_name
        self.categorical_feature = categorical_feature
        self.params = deepcopy(params)
        self.free_raw_data = free_raw_data
        self.used_indices = None
        self.need_slice = True
        self._predictor = None
        self.pandas_categorical = None
        self.params_back_up = None
        self.feature_penalty = None
        self.monotone_constraints = None
        self.version = 0

    def __del__(self):
        try:
            self._free_handle()
        except AttributeError:
            pass

    def get_params(self):
        """Get the used parameters in the Dataset.

        Returns
        -------
        params : dict or None
            The used parameters in this Dataset object.
        """
        if self.params is not None:
            # no min_data, nthreads and verbose in this function
            dataset_params = _ConfigAliases.get("bin_construct_sample_cnt",
                                                "categorical_feature",
                                                "data_random_seed",
                                                "enable_bundle",
                                                "feature_pre_filter",
                                                "forcedbins_filename",
                                                "group_column",
                                                "header",
                                                "ignore_column",
                                                "is_enable_sparse",
                                                "label_column",
                                                "linear_tree",
                                                "max_bin",
                                                "max_bin_by_feature",
                                                "min_data_in_bin",
                                                "pre_partition",
                                                "two_round",
                                                "use_missing",
                                                "weight_column",
                                                "zero_as_missing")
            return {k: v for k, v in self.params.items() if k in dataset_params}

    def _free_handle(self):
        if self.handle is not None:
            _safe_call(_LIB.LGBM_DatasetFree(self.handle))
            self.handle = None
        self.need_slice = True
        if self.used_indices is not None:
            self.data = None
        return self

    def _take_ar1_mf_fidelity_from_reference(self):
        """Take the AR1 multifidelity indicator of a subset without raw data from the Dataset that it is a subset of.

        Such a subset gets the features that its reference has when the subset is constructed, and 'train()' and
        'cv()' can add the indicator to the reference after the subset has been created.
        """
        if self.used_indices is not None and self.handle is None:
            self.reference._take_ar1_mf_fidelity_from_reference()
            if self.reference._ar1_mf_fidelity_added:
                self._ar1_mf_fidelity_added = True
                self._ar1_mf_fidelity = self.reference._ar1_mf_fidelity[self.used_indices]

    def _set_init_score_by_predictor(self, predictor, data, used_indices=None):
        data_has_header = False
        if isinstance(data, str):
            # check data has header or not
            data_has_header = any(self.params.get(alias, False) for alias in _ConfigAliases.get("header"))
        num_data = self.num_data()
        if predictor is not None:
            init_score = predictor.predict(data,
                                           raw_score=True,
                                           data_has_header=data_has_header,
                                           is_reshape=False)
            if used_indices is not None:
                assert not self.need_slice
                if isinstance(data, str):
                    sub_init_score = np.zeros(num_data * predictor.num_class, dtype=np.float32)
                    assert num_data == len(used_indices)
                    for i in range(len(used_indices)):
                        for j in range(predictor.num_class):
                            sub_init_score[i * predictor.num_class + j] = init_score[
                                used_indices[i] * predictor.num_class + j]
                    init_score = sub_init_score
            if predictor.num_class > 1:
                # need to regroup init_score
                new_init_score = np.zeros(init_score.size, dtype=np.float32)
                for i in range(num_data):
                    for j in range(predictor.num_class):
                        new_init_score[j * num_data + i] = init_score[i * predictor.num_class + j]
                init_score = new_init_score
        elif self.init_score is not None:
            init_score = np.zeros(self.init_score.shape, dtype=np.float32)
        else:
            return self
        self.set_init_score(init_score)

    def _lazy_init(self, data, label=None, reference=None,
                   weight=None, group=None, init_score=None, predictor=None,
                   silent=False, feature_name='auto',
                   categorical_feature='auto', params=None):
        if data is None:
            self.handle = None
            return self
        if reference is not None:
            self.pandas_categorical = reference.pandas_categorical
            categorical_feature = reference.categorical_feature
        data, feature_name, categorical_feature, self.pandas_categorical = _data_from_pandas(data,
                                                                                             feature_name,
                                                                                             categorical_feature,
                                                                                             self.pandas_categorical)
        label = _label_from_pandas(label)

        # process for args
        params = {} if params is None else params
        args_names = (getattr(self.__class__, '_lazy_init')
                      .__code__
                      .co_varnames[:getattr(self.__class__, '_lazy_init').__code__.co_argcount])
        for key, _ in params.items():
            if key in args_names:
                _log_warning('{0} keyword has been found in `params` and will be ignored.\n'
                             'Please use {0} argument of the Dataset constructor to pass this parameter.'
                             .format(key))
        # user can set verbose with params, it has higher priority
        if not any(verbose_alias in params for verbose_alias in _ConfigAliases.get("verbosity")) and silent:
            params["verbose"] = -1
        # get categorical features
        if categorical_feature is not None:
            categorical_indices = set()
            feature_dict = {}
            if feature_name is not None:
                feature_dict = {_normalize_feature_name(name): i for i, name in enumerate(feature_name)}
            for name in categorical_feature:
                if isinstance(name, str) and _normalize_feature_name(name) in feature_dict:
                    categorical_indices.add(feature_dict[_normalize_feature_name(name)])
                elif isinstance(name, int):
                    categorical_indices.add(name)
                else:
                    raise TypeError("Wrong type({}) or unknown name({}) in categorical_feature"
                                    .format(type(name).__name__, name))
            if categorical_indices:
                for cat_alias in _ConfigAliases.get("categorical_feature"):
                    if cat_alias in params:
                        _log_warning('{} in param dict is overridden.'.format(cat_alias))
                        params.pop(cat_alias, None)
                params['categorical_column'] = sorted(categorical_indices)

        params_str = param_dict_to_str(params)
        self.params = params
        # process for reference dataset
        ref_dataset = None
        if isinstance(reference, Dataset):
            ref_dataset = reference.construct().handle
        elif reference is not None:
            raise TypeError('Reference dataset should be None or dataset instance')
        # start construct data
        if isinstance(data, str):
            self.handle = ctypes.c_void_p()
            _safe_call(_LIB.LGBM_DatasetCreateFromFile(
                c_str(data),
                c_str(params_str),
                ref_dataset,
                ctypes.byref(self.handle)))
            self.free_raw_data = True
        elif isinstance(data, scipy.sparse.csr_matrix):
            self.__init_from_csr(data, params_str, ref_dataset)
        elif isinstance(data, scipy.sparse.csc_matrix):
            self.__init_from_csc(data, params_str, ref_dataset)
        elif isinstance(data, np.ndarray):
            self.__init_from_np2d(data, params_str, ref_dataset)
        elif isinstance(data, list) and len(data) > 0 and all(isinstance(x, np.ndarray) for x in data):
            self.__init_from_list_np2d(data, params_str, ref_dataset)
        elif isinstance(data, dt_DataTable):
            self.__init_from_np2d(data.to_numpy(), params_str, ref_dataset)
        else:
            try:
                csr = scipy.sparse.csr_matrix(data)
                self.__init_from_csr(csr, params_str, ref_dataset)
            except BaseException:
                raise TypeError('Cannot initialize Dataset from {}'.format(type(data).__name__))
        if label is not None:
            self.set_label(label)
        if self.get_label() is None:
            raise ValueError("Label should not be None")
        if weight is not None:
            self.set_weight(weight)
        if group is not None:
            self.set_group(group)
        if isinstance(predictor, _InnerPredictor):
            if self._predictor is None and init_score is not None:
                _log_warning("The init_score will be overridden by the prediction of init_model.")
            self._set_init_score_by_predictor(predictor, data)
        elif init_score is not None:
            self.set_init_score(init_score)
        elif predictor is not None:
            raise TypeError('Wrong predictor type {}'.format(type(predictor).__name__))
        # set feature names
        return self.set_feature_name(feature_name)

    def __init_from_np2d(self, mat, params_str, ref_dataset):
        """Initialize data from a 2-D numpy matrix."""
        if len(mat.shape) != 2:
            raise ValueError('Input numpy.ndarray must be 2 dimensional')

        self.handle = ctypes.c_void_p()
        if mat.dtype == np.float32 or mat.dtype == np.float64:
            data = np.asarray(mat.reshape(mat.size), dtype=mat.dtype)
        else:  # change non-float data to float data, need to copy
            data = np.asarray(mat.reshape(mat.size), dtype=np.float32)

        ptr_data, type_ptr_data, _ = c_float_array(data)
        _safe_call(_LIB.LGBM_DatasetCreateFromMat(
            ptr_data,
            ctypes.c_int(type_ptr_data),
            ctypes.c_int(mat.shape[0]),
            ctypes.c_int(mat.shape[1]),
            ctypes.c_int(C_API_IS_ROW_MAJOR),
            c_str(params_str),
            ref_dataset,
            ctypes.byref(self.handle)))
        return self

    def __init_from_list_np2d(self, mats, params_str, ref_dataset):
        """Initialize data from a list of 2-D numpy matrices."""
        ncol = mats[0].shape[1]
        nrow = np.zeros((len(mats),), np.int32)
        if mats[0].dtype == np.float64:
            ptr_data = (ctypes.POINTER(ctypes.c_double) * len(mats))()
        else:
            ptr_data = (ctypes.POINTER(ctypes.c_float) * len(mats))()

        holders = []
        type_ptr_data = None

        for i, mat in enumerate(mats):
            if len(mat.shape) != 2:
                raise ValueError('Input numpy.ndarray must be 2 dimensional')

            if mat.shape[1] != ncol:
                raise ValueError('Input arrays must have same number of columns')

            nrow[i] = mat.shape[0]

            if mat.dtype == np.float32 or mat.dtype == np.float64:
                mats[i] = np.asarray(mat.reshape(mat.size), dtype=mat.dtype)
            else:  # change non-float data to float data, need to copy
                mats[i] = np.array(mat.reshape(mat.size), dtype=np.float32)

            chunk_ptr_data, chunk_type_ptr_data, holder = c_float_array(mats[i])
            if type_ptr_data is not None and chunk_type_ptr_data != type_ptr_data:
                raise ValueError('Input chunks must have same type')
            ptr_data[i] = chunk_ptr_data
            type_ptr_data = chunk_type_ptr_data
            holders.append(holder)

        self.handle = ctypes.c_void_p()
        _safe_call(_LIB.LGBM_DatasetCreateFromMats(
            ctypes.c_int(len(mats)),
            ctypes.cast(ptr_data, ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
            ctypes.c_int(type_ptr_data),
            nrow.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(ncol),
            ctypes.c_int(C_API_IS_ROW_MAJOR),
            c_str(params_str),
            ref_dataset,
            ctypes.byref(self.handle)))
        return self

    def __init_from_csr(self, csr, params_str, ref_dataset):
        """Initialize data from a CSR matrix."""
        if len(csr.indices) != len(csr.data):
            raise ValueError('Length mismatch: {} vs {}'.format(len(csr.indices), len(csr.data)))
        self.handle = ctypes.c_void_p()

        ptr_indptr, type_ptr_indptr, __ = c_int_array(csr.indptr)
        ptr_data, type_ptr_data, _ = c_float_array(csr.data)

        assert csr.shape[1] <= MAX_INT32
        csr_indices = csr.indices.astype(np.int32, copy=False)

        _safe_call(_LIB.LGBM_DatasetCreateFromCSR(
            ptr_indptr,
            ctypes.c_int(type_ptr_indptr),
            csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ptr_data,
            ctypes.c_int(type_ptr_data),
            ctypes.c_int64(len(csr.indptr)),
            ctypes.c_int64(len(csr.data)),
            ctypes.c_int64(csr.shape[1]),
            c_str(params_str),
            ref_dataset,
            ctypes.byref(self.handle)))
        return self

    def __init_from_csc(self, csc, params_str, ref_dataset):
        """Initialize data from a CSC matrix."""
        if len(csc.indices) != len(csc.data):
            raise ValueError('Length mismatch: {} vs {}'.format(len(csc.indices), len(csc.data)))
        self.handle = ctypes.c_void_p()

        ptr_indptr, type_ptr_indptr, __ = c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _ = c_float_array(csc.data)

        assert csc.shape[0] <= MAX_INT32
        csc_indices = csc.indices.astype(np.int32, copy=False)

        _safe_call(_LIB.LGBM_DatasetCreateFromCSC(
            ptr_indptr,
            ctypes.c_int(type_ptr_indptr),
            csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ptr_data,
            ctypes.c_int(type_ptr_data),
            ctypes.c_int64(len(csc.indptr)),
            ctypes.c_int64(len(csc.data)),
            ctypes.c_int64(csc.shape[0]),
            c_str(params_str),
            ref_dataset,
            ctypes.byref(self.handle)))
        return self

    def construct(self):
        """Lazy init.

        Returns
        -------
        self : Dataset
            Constructed Dataset object.
        """
        if self.handle is None:
            if self.reference is not None:
                reference_params = self.reference.get_params()
                if self.get_params() != reference_params:
                    _log_warning('Overriding the parameters from Reference Dataset.')
                    self._update_params(reference_params)
                if self.used_indices is None:
                    # create valid
                    self._lazy_init(self.data, label=self.label, reference=self.reference,
                                    weight=self.weight, group=self.group,
                                    init_score=self.init_score, predictor=self._predictor,
                                    silent=self.silent, feature_name=self.feature_name, params=self.params)
                else:
                    # construct subset
                    self._take_ar1_mf_fidelity_from_reference()
                    used_indices = list_to_1d_numpy(self.used_indices, np.int32, name='used_indices')
                    assert used_indices.flags.c_contiguous
                    if self.reference.group is not None:
                        group_info = np.array(self.reference.group).astype(np.int32, copy=False)
                        _, self.group = np.unique(
                            np.repeat(range(len(group_info)), repeats=group_info)[self.used_indices],
                            return_counts=True)
                    self.handle = ctypes.c_void_p()
                    params_str = param_dict_to_str(self.params)
                    _safe_call(_LIB.LGBM_DatasetGetSubset(
                        self.reference.construct().handle,
                        used_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ctypes.c_int(used_indices.shape[0]),
                        c_str(params_str),
                        ctypes.byref(self.handle)))
                    if not self.free_raw_data:
                        self.get_data()
                    if self.group is not None:
                        self.set_group(self.group)
                    if self.get_label() is None:
                        raise ValueError("Label should not be None.")
                    if isinstance(self._predictor,
                                  _InnerPredictor) and self._predictor is not self.reference._predictor:
                        self.get_data()
                        self._set_init_score_by_predictor(self._predictor, self.data, used_indices)
            else:
                # create train
                self._lazy_init(self.data, label=self.label,
                                weight=self.weight, group=self.group,
                                init_score=self.init_score, predictor=self._predictor,
                                silent=self.silent, feature_name=self.feature_name,
                                categorical_feature=self.categorical_feature, params=self.params)
            if self.free_raw_data:
                self.data = None
        return self

    def create_valid(self, data, label=None, weight=None, group=None,
                     init_score=None, silent=False, params=None):
        """Create validation data align with current Dataset.

        Parameters
        ----------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame, scipy.sparse or list of numpy arrays
            Data source of Dataset.
            If string, it represents the path to txt file.
        label : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Label of the data.
        weight : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Weight for each instance.
        group : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        init_score : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Init score for Dataset.
        silent : bool, optional (default=False)
            Whether to print messages during construction.
        params : dict or None, optional (default=None)
            Other parameters for validation Dataset.

        Returns
        -------
        valid : Dataset
            Validation Dataset with reference to self.
        """
        ret = Dataset(data, label=label, reference=self,
                      weight=weight, group=group, init_score=init_score,
                      silent=silent, params=params, free_raw_data=self.free_raw_data)
        ret._predictor = self._predictor
        ret.pandas_categorical = self.pandas_categorical
        return ret

    def subset(self, used_indices, params=None, reference=None):
        """Get subset of current Dataset.

        Parameters
        ----------
        used_indices : list of int
            Indices used to create the subset.
        params : dict or None, optional (default=None)
            These parameters will be passed to Dataset constructor.
        reference : Dataset or None, optional (default=None)
            If this is Dataset for validation, training data should be used as reference.

        Returns
        -------
        subset : Dataset
            Subset of the current Dataset.
        """
        if params is None:
            params = self.params
        used_indices_sorted = sorted(used_indices)
        if self.free_raw_data:
            # The subset takes its features and the AR1 multifidelity indicator from 'self' when it is constructed
            ret = Dataset(None, reference=self, feature_name=self.feature_name,
                          categorical_feature=self.categorical_feature, params=params,
                          free_raw_data=self.free_raw_data)
            ret.used_indices = used_indices_sorted
        else:
            if isinstance(self.data, pd_DataFrame) or isinstance(self.data, pd_Series):
                data_subset = self.data.iloc[used_indices_sorted]
            else:
                data_subset = self.data[used_indices_sorted]
            label_subset = self.label[used_indices_sorted]
            weight_subset = None
            if self.weight is not None:
                weight_subset = self.weight[used_indices_sorted]
            group_subset = None
            if self.group is not None:
                group_subset = self.group[used_indices_sorted]
            init_score_subset = None
            if self.init_score is not None:
                init_score_subset = self.init_score[used_indices_sorted]
            ret = Dataset(data_subset, label=label_subset, reference=reference,
                          weight=weight_subset, group=group_subset, init_score=init_score_subset,
                          silent=self.silent, params=params, free_raw_data=self.free_raw_data,
                          feature_name=self.feature_name, categorical_feature=self.categorical_feature)
            if self._ar1_mf_fidelity_added:
                ret._ar1_mf_fidelity_added = True
                ret._ar1_mf_fidelity = self._ar1_mf_fidelity[used_indices_sorted]
        ret.pandas_categorical = self.pandas_categorical
        ret._predictor = self._predictor
        return ret

    def save_binary(self, filename):
        """Save Dataset to a binary file.

        .. note::

            Please note that `init_score` is not saved in binary file.
            If you need it, please set it again after loading Dataset.

        Parameters
        ----------
        filename : string
            Name of the output file.

        Returns
        -------
        self : Dataset
            Returns self.
        """
        # A Dataset loaded from the file would not know that its last feature is the fidelity indicator
        self._take_ar1_mf_fidelity_from_reference()
        if self._ar1_mf_fidelity_added:
            raise ValueError("This Dataset has the fidelity indicator of an AR1 multifidelity GP model as an "
                             "additional feature and cannot be saved to a binary file. Save it before it is used "
                             "with a model with a fidelity-specific mean")
        _safe_call(_LIB.LGBM_DatasetSaveBinary(
            self.construct().handle,
            c_str(filename)))
        return self

    def _update_params(self, params):
        if not params:
            return self
        params = deepcopy(params)

        def update():
            if not self.params:
                self.params = params
            else:
                self.params_back_up = deepcopy(self.params)
                self.params.update(params)

        if self.handle is None:
            update()
        elif params is not None:
            ret = _LIB.LGBM_DatasetUpdateParamChecking(
                c_str(param_dict_to_str(self.params)),
                c_str(param_dict_to_str(params)))
            if ret != 0:
                # could be updated if data is not freed
                if self.data is not None:
                    update()
                    self._free_handle()
                else:
                    raise GPBoostError(_LIB.LGBM_GetLastError().decode('utf-8'))
        return self

    def _reverse_update_params(self):
        if self.handle is None:
            self.params = deepcopy(self.params_back_up)
            self.params_back_up = None
        return self

    def set_field(self, field_name, data):
        """Set property into the Dataset.

        Parameters
        ----------
        field_name : string
            The field name of the information.
        data : list, numpy 1-D array, pandas Series or None
            The array of data to be set.

        Returns
        -------
        self : Dataset
            Dataset with set property.
        """
        if self.handle is None:
            raise Exception("Cannot set %s before construct dataset" % field_name)
        if data is None:
            # set to None
            _safe_call(_LIB.LGBM_DatasetSetField(
                self.handle,
                c_str(field_name),
                None,
                ctypes.c_int(0),
                ctypes.c_int(FIELD_TYPE_MAPPER[field_name])))
            return self
        dtype = np.float32
        if field_name == 'group':
            dtype = np.int32
        elif field_name == 'init_score':
            dtype = np.float64
        data = list_to_1d_numpy(data, dtype, name=field_name)
        if data.dtype == np.float32 or data.dtype == np.float64:
            ptr_data, type_data, _ = c_float_array(data)
        elif data.dtype == np.int32:
            ptr_data, type_data, _ = c_int_array(data)
        else:
            raise TypeError("Expected np.float32/64 or np.int32, met type({})".format(data.dtype))
        if type_data != FIELD_TYPE_MAPPER[field_name]:
            raise TypeError("Input type error for set_field")
        _safe_call(_LIB.LGBM_DatasetSetField(
            self.handle,
            c_str(field_name),
            ptr_data,
            ctypes.c_int(len(data)),
            ctypes.c_int(type_data)))
        self.version += 1
        return self

    def get_field(self, field_name):
        """Get property from the Dataset.

        Parameters
        ----------
        field_name : string
            The field name of the information.

        Returns
        -------
        info : numpy array
            A numpy array with information from the Dataset.
        """
        if self.handle is None:
            raise Exception("Cannot get %s before construct Dataset" % field_name)
        tmp_out_len = ctypes.c_int()
        out_type = ctypes.c_int()
        ret = ctypes.POINTER(ctypes.c_void_p)()
        _safe_call(_LIB.LGBM_DatasetGetField(
            self.handle,
            c_str(field_name),
            ctypes.byref(tmp_out_len),
            ctypes.byref(ret),
            ctypes.byref(out_type)))
        if out_type.value != FIELD_TYPE_MAPPER[field_name]:
            raise TypeError("Return type error for get_field")
        if tmp_out_len.value == 0:
            return None
        if out_type.value == C_API_DTYPE_INT32:
            return cint32_array_to_numpy(ctypes.cast(ret, ctypes.POINTER(ctypes.c_int32)), tmp_out_len.value)
        elif out_type.value == C_API_DTYPE_FLOAT32:
            return cfloat32_array_to_numpy(ctypes.cast(ret, ctypes.POINTER(ctypes.c_float)), tmp_out_len.value)
        elif out_type.value == C_API_DTYPE_FLOAT64:
            return cfloat64_array_to_numpy(ctypes.cast(ret, ctypes.POINTER(ctypes.c_double)), tmp_out_len.value)
        else:
            raise TypeError("Unknown type")

    def set_categorical_feature(self, categorical_feature):
        """Set categorical features.

        Parameters
        ----------
        categorical_feature : list of int or strings
            Names or indices of categorical features.

        Returns
        -------
        self : Dataset
            Dataset with set categorical features.
        """
        if self.categorical_feature == categorical_feature:
            return self
        if self.data is not None:
            if self.categorical_feature is None:
                self.categorical_feature = categorical_feature
                return self._free_handle()
            elif categorical_feature == 'auto':
                _log_warning('Using categorical_feature in Dataset.')
                return self
            else:
                _log_warning('categorical_feature in Dataset is overridden.\n'
                             'New categorical_feature is {}'.format(sorted(list(categorical_feature))))
                self.categorical_feature = categorical_feature
                return self._free_handle()
        else:
            raise GPBoostError("Cannot set categorical feature after freed raw data, "
                               "set free_raw_data=False when construct Dataset to avoid this.")

    def _set_predictor(self, predictor):
        """Set predictor for continued training.

        It is not recommended for user to call this function.
        Please use init_model argument in engine.train() or engine.cv() instead.
        """
        if predictor is self._predictor and (
                predictor is None or predictor.current_iteration() == self._predictor.current_iteration()):
            return self
        if self.handle is None:
            self._predictor = predictor
        elif self.data is not None:
            self._predictor = predictor
            self._set_init_score_by_predictor(self._predictor, self.data)
        elif self.used_indices is not None and self.reference is not None and self.reference.data is not None:
            self._predictor = predictor
            self._set_init_score_by_predictor(self._predictor, self.reference.data, self.used_indices)
        else:
            raise GPBoostError("Cannot set predictor after freed raw data, "
                               "set free_raw_data=False when construct Dataset to avoid this.")
        return self

    def set_reference(self, reference):
        """Set reference Dataset.

        Parameters
        ----------
        reference : Dataset
            Reference that is used as a template to construct the current Dataset.

        Returns
        -------
        self : Dataset
            Dataset with set reference.
        """
        self.set_categorical_feature(reference.categorical_feature) \
            .set_feature_name(reference.feature_name) \
            ._set_predictor(reference._predictor)
        # we're done if self and reference share a common upstrem reference
        if self.get_ref_chain().intersection(reference.get_ref_chain()):
            return self
        if self.data is not None:
            self.reference = reference
            return self._free_handle()
        else:
            raise GPBoostError("Cannot set reference after freed raw data, "
                               "set free_raw_data=False when construct Dataset to avoid this.")

    def set_feature_name(self, feature_name):
        """Set feature name.

        Parameters
        ----------
        feature_name : list of strings
            Feature names. Spaces and line breaks in the names are replaced with '_'.

        Returns
        -------
        self : Dataset
            Dataset with set feature name.
        """
        if feature_name != 'auto':
            self.feature_name = feature_name
        if self.handle is not None and feature_name is not None and feature_name != 'auto':
            if len(feature_name) != self.num_feature():
                raise ValueError("Length of feature_name({}) and num_feature({}) don't match"
                                 .format(len(feature_name), self.num_feature()))
            c_feature_name = [c_str(name) for name in feature_name]
            _safe_call(_LIB.LGBM_DatasetSetFeatureNames(
                self.handle,
                c_array(ctypes.c_char_p, c_feature_name),
                ctypes.c_int(len(feature_name))))
            # the names as the Dataset stores them, see _normalize_feature_name()
            self.feature_name = self.get_feature_name()
        return self

    def set_label(self, label):
        """Set label of Dataset.

        Parameters
        ----------
        label : list, numpy 1-D array, pandas Series / one-column DataFrame or None
            The label information to be set into Dataset.

        Returns
        -------
        self : Dataset
            Dataset with set label.
        """
        self.label = label
        if self.handle is not None:
            label = list_to_1d_numpy(_label_from_pandas(label), name='label')
            self.set_field('label', label)
            self.label = self.get_field('label')  # original values can be modified at cpp side
        return self

    def set_weight(self, weight):
        """Set weight of each instance.

        Parameters
        ----------
        weight : list, numpy 1-D array, pandas Series or None
            Weight to be set for each data point.

        Returns
        -------
        self : Dataset
            Dataset with set weight.
        """
        if weight is not None and np.all(weight == 1):
            weight = None
        self.weight = weight
        if self.handle is not None and weight is not None:
            weight = list_to_1d_numpy(weight, name='weight')
            self.set_field('weight', weight)
            self.weight = self.get_field('weight')  # original values can be modified at cpp side
        return self

    def set_init_score(self, init_score):
        """Set init score of Booster to start from.

        Parameters
        ----------
        init_score : list, numpy 1-D array, pandas Series or None
            Init score for Booster.

        Returns
        -------
        self : Dataset
            Dataset with set init score.
        """
        self.init_score = init_score
        if self.handle is not None and init_score is not None:
            init_score = list_to_1d_numpy(init_score, np.float64, name='init_score')
            self.set_field('init_score', init_score)
            self.init_score = self.get_field('init_score')  # original values can be modified at cpp side
        return self

    def set_group(self, group):
        """Set group size of Dataset (used for ranking).

        Parameters
        ----------
        group : list, numpy 1-D array, pandas Series or None
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.

        Returns
        -------
        self : Dataset
            Dataset with set group.
        """
        self.group = group
        if self.handle is not None and group is not None:
            group = list_to_1d_numpy(group, np.int32, name='group')
            self.set_field('group', group)
        return self

    def get_feature_name(self):
        """Get the names of columns (features) in the Dataset.

        Returns
        -------
        feature_names : list
            The names of columns (features) in the Dataset.
        """
        if self.handle is None:
            raise GPBoostError("Cannot get feature_name before construct dataset")
        return _get_feature_names_from_c_api(_LIB.LGBM_DatasetGetFeatureNames, self.handle, self.num_feature())

    def get_label(self):
        """Get the label of the Dataset.

        Returns
        -------
        label : numpy array or None
            The label information from the Dataset.
        """
        if self.label is None:
            self.label = self.get_field('label')
        return self.label

    def get_weight(self):
        """Get the weight of the Dataset.

        Returns
        -------
        weight : numpy array or None
            Weight for each data point from the Dataset.
        """
        if self.weight is None:
            self.weight = self.get_field('weight')
        return self.weight

    def get_init_score(self):
        """Get the initial score of the Dataset.

        Returns
        -------
        init_score : numpy array or None
            Init score of Booster.
        """
        if self.init_score is None:
            self.init_score = self.get_field('init_score')
        return self.init_score

    def get_data(self):
        """Get the raw data of the Dataset.

        Returns
        -------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame, scipy.sparse, list of numpy arrays or None
            Raw data used in the Dataset construction.
        """
        if self.handle is None:
            raise Exception("Cannot get data before construct Dataset")
        if self.need_slice and self.used_indices is not None and self.reference is not None:
            self.data = self.reference.data
            if self.data is not None:
                if isinstance(self.data, np.ndarray) or scipy.sparse.issparse(self.data):
                    self.data = self.data[self.used_indices, :]
                elif isinstance(self.data, pd_DataFrame):
                    self.data = self.data.iloc[self.used_indices].copy()
                elif isinstance(self.data, dt_DataTable):
                    self.data = self.data[self.used_indices, :]
                else:
                    _log_warning("Cannot subset {} type of raw data.\n"
                                 "Returning original raw data".format(type(self.data).__name__))
            self.need_slice = False
        if self.data is None:
            raise GPBoostError("Cannot call `get_data` after freed raw data, "
                               "set free_raw_data=False when construct Dataset to avoid this.")
        return self.data

    def get_group(self):
        """Get the group of the Dataset.

        Returns
        -------
        group : numpy array or None
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        """
        if self.group is None:
            self.group = self.get_field('group')
            if self.group is not None:
                # group data from GPBoost is boundaries data, need to convert to group size
                self.group = np.diff(self.group)
        return self.group

    def num_data(self):
        """Get the number of rows in the Dataset.

        Returns
        -------
        number_of_rows : int
            The number of rows in the Dataset.
        """
        if self.handle is not None:
            ret = ctypes.c_int()
            _safe_call(_LIB.LGBM_DatasetGetNumData(self.handle,
                                                   ctypes.byref(ret)))
            return ret.value
        else:
            raise GPBoostError("Cannot get num_data before construct dataset")

    def num_feature(self):
        """Get the number of columns (features) in the Dataset.

        Returns
        -------
        number_of_columns : int
            The number of columns (features) in the Dataset.
        """
        if self.handle is not None:
            ret = ctypes.c_int()
            _safe_call(_LIB.LGBM_DatasetGetNumFeature(self.handle,
                                                      ctypes.byref(ret)))
            return ret.value
        else:
            raise GPBoostError("Cannot get num_feature before construct dataset")

    def get_ref_chain(self, ref_limit=100):
        """Get a chain of Dataset objects.

        Starts with r, then goes to r.reference (if exists),
        then to r.reference.reference, etc.
        until we hit ``ref_limit`` or a reference loop.

        Parameters
        ----------
        ref_limit : int, optional (default=100)
            The limit number of references.

        Returns
        -------
        ref_chain : set of Dataset
            Chain of references of the Datasets.
        """
        head = self
        ref_chain = set()
        while len(ref_chain) < ref_limit:
            if isinstance(head, Dataset):
                ref_chain.add(head)
                if (head.reference is not None) and (head.reference not in ref_chain):
                    head = head.reference
                else:
                    break
            else:
                break
        return ref_chain

    def add_features_from(self, other):
        """Add features from other Dataset to the current Dataset.

        Both Datasets must be constructed before calling this method.

        Parameters
        ----------
        other : Dataset
            The Dataset to take features from.

        Returns
        -------
        self : Dataset
            Dataset with the new features added.
        """
        if self.handle is None or other.handle is None:
            raise ValueError('Both source and target Datasets must be constructed before adding features')
        _safe_call(_LIB.LGBM_DatasetAddFeaturesFrom(self.handle, other.handle))
        was_none = self.data is None
        old_self_data_type = type(self.data).__name__
        if other.data is None:
            self.data = None
        elif self.data is not None:
            if isinstance(self.data, np.ndarray):
                if isinstance(other.data, np.ndarray):
                    self.data = np.hstack((self.data, other.data))
                elif scipy.sparse.issparse(other.data):
                    self.data = np.hstack((self.data, other.data.toarray()))
                elif isinstance(other.data, pd_DataFrame):
                    self.data = np.hstack((self.data, other.data.values))
                elif isinstance(other.data, dt_DataTable):
                    self.data = np.hstack((self.data, other.data.to_numpy()))
                else:
                    self.data = None
            elif scipy.sparse.issparse(self.data):
                sparse_format = self.data.getformat()
                if isinstance(other.data, np.ndarray) or scipy.sparse.issparse(other.data):
                    self.data = scipy.sparse.hstack((self.data, other.data), format=sparse_format)
                elif isinstance(other.data, pd_DataFrame):
                    self.data = scipy.sparse.hstack((self.data, other.data.values), format=sparse_format)
                elif isinstance(other.data, dt_DataTable):
                    self.data = scipy.sparse.hstack((self.data, other.data.to_numpy()), format=sparse_format)
                else:
                    self.data = None
            elif isinstance(self.data, pd_DataFrame):
                if not PANDAS_INSTALLED:
                    raise GPBoostError("Cannot add features to DataFrame type of raw data "
                                       "without pandas installed")
                if isinstance(other.data, np.ndarray):
                    self.data = concat((self.data, pd_DataFrame(other.data)),
                                       axis=1, ignore_index=True)
                elif scipy.sparse.issparse(other.data):
                    self.data = concat((self.data, pd_DataFrame(other.data.toarray())),
                                       axis=1, ignore_index=True)
                elif isinstance(other.data, pd_DataFrame):
                    self.data = concat((self.data, other.data),
                                       axis=1, ignore_index=True)
                elif isinstance(other.data, dt_DataTable):
                    self.data = concat((self.data, pd_DataFrame(other.data.to_numpy())),
                                       axis=1, ignore_index=True)
                else:
                    self.data = None
            elif isinstance(self.data, dt_DataTable):
                if isinstance(other.data, np.ndarray):
                    self.data = dt_DataTable(np.hstack((self.data.to_numpy(), other.data)))
                elif scipy.sparse.issparse(other.data):
                    self.data = dt_DataTable(np.hstack((self.data.to_numpy(), other.data.toarray())))
                elif isinstance(other.data, pd_DataFrame):
                    self.data = dt_DataTable(np.hstack((self.data.to_numpy(), other.data.values)))
                elif isinstance(other.data, dt_DataTable):
                    self.data = dt_DataTable(np.hstack((self.data.to_numpy(), other.data.to_numpy())))
                else:
                    self.data = None
            else:
                self.data = None
        if self.data is None:
            err_msg = ("Cannot add features from {} type of raw data to "
                       "{} type of raw data.\n").format(type(other.data).__name__,
                                                        old_self_data_type)
            err_msg += ("Set free_raw_data=False when construct Dataset to avoid this"
                        if was_none else "Freeing raw data")
            _log_warning(err_msg)
        self.feature_name = self.get_feature_name()
        _log_warning("Reseting categorical features.\n"
                     "You can set new categorical features via ``set_categorical_feature`` method")
        self.categorical_feature = "auto"
        self.pandas_categorical = None
        return self

    def _dump_text(self, filename):
        """Save Dataset to a text file.

        This format cannot be loaded back in by GPBoost, but is useful for debugging purposes.

        Parameters
        ----------
        filename : string
            Name of the output file.

        Returns
        -------
        self : Dataset
            Returns self.
        """
        _safe_call(_LIB.LGBM_DatasetDumpText(
            self.construct().handle,
            c_str(filename)))
        return self


class Booster:
    """Class for boosting model in GPBoost.

    :Authors:
        Authors of the LightGBM Python package
        Fabio Sigrist
    """

    def __init__(self, params=None, train_set=None, model_file=None, model_str=None, silent=False, gp_model=None):
        """Initialize the Booster.

        Parameters
        ----------
        params : dict or None, optional (default=None)
            Parameters for Booster.
        train_set : Dataset or None, optional (default=None)
            Training dataset.
        model_file : string or None, optional (default=None)
            Path to the model file.
        model_str : string or None, optional (default=None)
            Model will be loaded from this string.
        silent : bool, optional (default=False)
            Whether to print messages during construction.
        gp_model : GPModel or None, optional (default=None)
            GPModel object for Gaussian process boosting.
        """
        global raw_data
        self.handle = None
        self.network = False
        self.__need_reload_eval_info = True
        self._train_data_name = "training"
        self.__attr = {}
        self.__set_objective_to_none = False
        self.best_iteration = -1
        self.best_score = {}
        self.has_gp_model = False
        self.gp_model = None
        self.residual_loaded_from_file = None
        self.label_loaded_from_file = None
        self.fixed_effect_train_loaded_from_file = None
        self._gp_model_pars_of_iteration_loaded = None
        self.gp_model_prediction_data_loaded_from_file = False
        # Features, response variable, and offset given to 'set_conditioning_data' (None if it has not been called)
        self.conditioning_data = None
        self.is_mean_scale_regression = False
        params = {} if params is None else deepcopy(params)
        if gp_model is not None:
            if not isinstance(gp_model, GPModel):
                raise TypeError('gp_model should be GPModel instance, met {}'
                                .format(type(gp_model).__name__))
            if train_set is None:
                raise ValueError("You need to provide a training dataset ('train_set') for the GPBoost "
                                 "algorithm. Boosting from a a file or a string is currently not supported.")
        # user can set verbose with params, it has higher priority
        if not any(verbose_alias in params for verbose_alias in _ConfigAliases.get("verbosity")) and silent:
            params["verbose"] = -1
        if train_set is not None:
            # Training task
            if not isinstance(train_set, Dataset):
                raise TypeError('Training data should be Dataset instance, met {}'
                                .format(type(train_set).__name__))
            params = _choose_param_value(
                main_param_name="machines",
                params=params,
                default_value=None
            )
            # if "machines" is given, assume user wants to do distributed learning, and set up network
            if params["machines"] is None:
                params.pop("machines", None)
            else:
                machines = params["machines"]
                if isinstance(machines, str):
                    num_machines_from_machine_list = len(machines.split(','))
                elif isinstance(machines, (list, set)):
                    num_machines_from_machine_list = len(machines)
                    machines = ','.join(machines)
                else:
                    raise ValueError("Invalid machines in params.")

                params = _choose_param_value(
                    main_param_name="num_machines",
                    params=params,
                    default_value=num_machines_from_machine_list
                )
                params = _choose_param_value(
                    main_param_name="local_listen_port",
                    params=params,
                    default_value=12400
                )
                self.set_network(
                    machines=machines,
                    local_listen_port=params["local_listen_port"],
                    listen_time_out=params.get("time_out", 120),
                    num_machines=params["num_machines"]
                )
            # construct booster object
            train_set.construct()
            # copy the parameters from train_set
            params.update(train_set.get_params())
            # a string is passed on as it is, in the format of the CLI
            if isinstance(params.get("interaction_constraints"), (list, tuple)):
                params["interaction_constraints"] = _interaction_constraints_to_indices(
                    params["interaction_constraints"], train_set.get_feature_name())
            params_str = param_dict_to_str(params)
            self.handle = ctypes.c_void_p()
            if gp_model is None:
                _safe_call(_LIB.LGBM_BoosterCreate(
                    train_set.construct().handle,
                    c_str(params_str),
                    ctypes.byref(self.handle)))
            else:
                if gp_model.num_data != train_set.num_data():
                    raise ValueError("Number of data points in gp_model and train_set are not equal")
                self.has_gp_model = True
                self.gp_model = gp_model
                self.gp_model._set_used_in_gpboost_algorithm()
                _safe_call(_LIB.LGBM_GPBoosterCreate(
                    train_set.construct().handle,
                    c_str(params_str),
                    gp_model.handle,
                    ctypes.byref(self.handle)))
            # save reference to data
            self.train_set = train_set
            self.valid_sets = []
            self.name_valid_sets = []
            self.__num_dataset = 1
            self.__init_predictor = train_set._predictor
            if self.__init_predictor is not None:
                _safe_call(_LIB.LGBM_BoosterMerge(
                    self.handle,
                    self.__init_predictor.handle))
            out_num_class = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterGetNumClasses(
                self.handle,
                ctypes.byref(out_num_class)))
            self.__num_class = out_num_class.value
            # buffer for inner predict
            self.__inner_predict_buffer = [None]
            self.__is_predicted_cur_iter = [False]
            self.__get_eval_info()
            self.pandas_categorical = train_set.pandas_categorical
            self.train_set_version = train_set.version
        elif model_file is not None:
            # Does it have a gp_model?
            with open(model_file) as fp:
                for i, line in enumerate(fp):
                    if i == 1:
                        has_gp_model = line
                    elif i > 1:
                        break
            if has_gp_model == '"has_gp_model": 1,\n' or has_gp_model == ' "has_gp_model": 1,\n':
                self.has_gp_model = True
                with open(model_file, "r") as f:
                    save_data = json.load(f)
                self.model_from_string(save_data['booster_str'], not silent)
                if save_data.get("raw_data") is not None:
                    init_score_train = save_data['raw_data'].get('init_score')
                    if init_score_train is not None:
                        init_score_train = np.array(init_score_train)
                    self.train_set = Dataset(data=save_data['raw_data']['data'], label=save_data['raw_data']['label'],
                                             init_score=init_score_train)
                    save_data['gp_model_str']['y'] = np.array(save_data['raw_data']['label'])
                else:
                    if save_data['gp_model_str']['likelihood'] == "gaussian" and save_data['gp_model_str']['gp_approx'] != "vecchia_latent":
                        self.residual_loaded_from_file = np.array(save_data['residual'])
                        save_data['gp_model_str']['y'] = np.array(save_data['residual'])
                    else:
                        self.fixed_effect_train_loaded_from_file = np.array(save_data['fixed_effect_train'])
                        self.label_loaded_from_file = np.array(save_data['label'])
                        save_data['gp_model_str']['offset'] = np.array(save_data['fixed_effect_train'])
                        save_data['gp_model_str']['y'] = np.array(save_data['label'])
                    self.gp_model_prediction_data_loaded_from_file = True
                self.gp_model = GPModel(model_dict=save_data['gp_model_str'])
                self.gp_model._set_used_in_gpboost_algorithm()
                self.gp_model.model_fitted = False
                self._gp_model_pars_of_iteration_loaded = _gp_model_pars_of_iteration_from_saved_data(save_data)
            else:  # has no gp_model
                out_num_iterations = ctypes.c_int(0)
                self.handle = ctypes.c_void_p()
                _safe_call(_LIB.LGBM_BoosterCreateFromModelfile(
                    c_str(model_file),
                    ctypes.byref(out_num_iterations),
                    ctypes.byref(self.handle)))
                out_num_class = ctypes.c_int(0)
                _safe_call(_LIB.LGBM_BoosterGetNumClasses(
                    self.handle,
                    ctypes.byref(out_num_class)))
                self.__num_class = out_num_class.value
                self.pandas_categorical = _load_pandas_categorical(file_name=model_file)
        elif model_str is not None:
            has_gp_model = model_str.splitlines()[1]
            if has_gp_model == '"has_gp_model": 1,' or has_gp_model == ' "has_gp_model": 1,':
                self.has_gp_model = True
                save_data = json.loads(model_str)
                self.model_from_string(save_data['booster_str'], not silent)
                if save_data.get("raw_data") is not None:
                    init_score_train = save_data['raw_data'].get('init_score')
                    if init_score_train is not None:
                        init_score_train = np.array(init_score_train)
                    self.train_set = Dataset(data=save_data['raw_data']['data'], label=save_data['raw_data']['label'],
                                             init_score=init_score_train)
                    save_data['gp_model_str']['y'] = np.array(save_data['raw_data']['label'])
                else:
                    if save_data['gp_model_str']['likelihood'] == "gaussian" and save_data['gp_model_str']['gp_approx'] != "vecchia_latent":
                        self.residual_loaded_from_file = np.array(save_data['residual'])
                        save_data['gp_model_str']['y'] = np.array(save_data['residual'])
                    else:
                        self.fixed_effect_train_loaded_from_file = np.array(save_data['fixed_effect_train'])
                        self.label_loaded_from_file = np.array(save_data['label'])
                        save_data['gp_model_str']['offset'] = np.array(save_data['fixed_effect_train'])
                        save_data['gp_model_str']['y'] = np.array(save_data['label'])
                    self.gp_model_prediction_data_loaded_from_file = True
                self.gp_model = GPModel(model_dict=save_data['gp_model_str'])
                self.gp_model._set_used_in_gpboost_algorithm()
                self.gp_model.model_fitted = False
                self._gp_model_pars_of_iteration_loaded = _gp_model_pars_of_iteration_from_saved_data(save_data)
            else:  # has no gp_model
                self.model_from_string(model_str, not silent)
        else:
            raise TypeError('Need at least one training dataset or model file or model string '
                            'to create Booster instance')
        self.params = params
        if self.params.get("objective", None) in ("mean_scale_regression", "gaussian_heteroscedastic"):
            self.is_mean_scale_regression = True

    def __del__(self):
        try:
            if self.network:
                self.free_network()
        except AttributeError:
            pass
        try:
            if self.handle is not None:
                _safe_call(_LIB.LGBM_BoosterFree(self.handle))
        except AttributeError:
            pass

    def _num_iteration_to_serialize(self):
        """Number of iterations saved when the Booster is copied or pickled: all iterations, or, with a gp_model, the
        best iteration if it exists, as the saved gp_model and its training data belong to one iteration.
        """
        if self.has_gp_model and self.best_iteration > 0:
            return self.best_iteration
        return -1

    def __copy__(self):
        return self.__deepcopy__(None)

    def __deepcopy__(self, _):
        model_str = self.model_to_string(num_iteration=self._num_iteration_to_serialize())
        booster = Booster(model_str=model_str)
        return booster

    def __getstate__(self):
        this = self.__dict__.copy()
        handle = this['handle']
        this.pop('train_set', None)
        this.pop('valid_sets', None)
        if handle is not None:
            this["handle"] = self.model_to_string(num_iteration=self._num_iteration_to_serialize())
        this.pop('gp_model', None)
        # The model string contains the data on which the predictions of the gp_model are conditioned
        this.pop('conditioning_data', None)
        return this

    def __setstate__(self, state):
        model_str = state.get('handle', None)

        if model_str is not None:
            has_gp_model = model_str.splitlines()[1]
            if has_gp_model == '"has_gp_model": 1,' or has_gp_model == ' "has_gp_model": 1,':
                state['has_gp_model'] = True
                save_data = json.loads(model_str)
                bst_str = save_data['booster_str']
                # The response variable (and the training offset) have to be written into the dictionary of the
                #   'GPModel' before it is constructed, since its constructor needs them, see the 'model_str'
                #   constructor of 'Booster' above
                if save_data.get("raw_data") is not None:
                    init_score_train = save_data['raw_data'].get('init_score')
                    if init_score_train is not None:
                        init_score_train = np.array(init_score_train)
                    state['train_set'] = Dataset(data=save_data['raw_data']['data'],
                                                 label=save_data['raw_data']['label'],
                                                 init_score=init_score_train)
                    save_data['gp_model_str']['y'] = np.array(save_data['raw_data']['label'])
                else:
                    if save_data['gp_model_str']['likelihood'] == "gaussian" and save_data['gp_model_str']['gp_approx'] != "vecchia_latent":
                        state['residual_loaded_from_file'] = np.array(save_data['residual'])
                        save_data['gp_model_str']['y'] = np.array(save_data['residual'])
                    else:
                        state['fixed_effect_train_loaded_from_file'] = np.array(save_data['fixed_effect_train'])
                        state['label_loaded_from_file'] = np.array(save_data['label'])
                        save_data['gp_model_str']['offset'] = np.array(save_data['fixed_effect_train'])
                        save_data['gp_model_str']['y'] = np.array(save_data['label'])
                    state['gp_model_prediction_data_loaded_from_file'] = True
                state['gp_model'] = GPModel(model_dict=save_data['gp_model_str'])
                state['gp_model']._set_used_in_gpboost_algorithm()
                state['gp_model'].model_fitted = False
            else:  # has no gp_model
                bst_str = model_str
            handle = ctypes.c_void_p()
            out_num_iterations = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterLoadModelFromString(
                c_str(bst_str),
                ctypes.byref(out_num_iterations),
                ctypes.byref(handle)))
            state['handle'] = handle

        state['conditioning_data'] = None
        self.__dict__.update(state)

    def free_dataset(self):
        """Free Booster's Datasets.

        Returns
        -------
        self : Booster
            Booster without Datasets.
        """
        self.__dict__.pop('train_set', None)
        self.__dict__.pop('valid_sets', None)
        self.__num_dataset = 0
        return self

    def _free_buffer(self):
        self.__inner_predict_buffer = []
        self.__is_predicted_cur_iter = []
        return self

    def set_network(self, machines, local_listen_port=12400,
                    listen_time_out=120, num_machines=1):
        """Set the network configuration.

        Parameters
        ----------
        machines : list, set or string
            Names of machines.
        local_listen_port : int, optional (default=12400)
            TCP listen port for local machines.
        listen_time_out : int, optional (default=120)
            Socket time-out in minutes.
        num_machines : int, optional (default=1)
            The number of machines for parallel learning application.

        Returns
        -------
        self : Booster
            Booster with set network.
        """
        _safe_call(_LIB.LGBM_NetworkInit(c_str(machines),
                                         ctypes.c_int(local_listen_port),
                                         ctypes.c_int(listen_time_out),
                                         ctypes.c_int(num_machines)))
        self.network = True
        return self

    def free_network(self):
        """Free Booster's network.

        Returns
        -------
        self : Booster
            Booster with freed network.
        """
        _safe_call(_LIB.LGBM_NetworkFree())
        self.network = False
        return self

    def trees_to_dataframe(self):
        """Parse the fitted model and return in an easy-to-read pandas DataFrame.

        The returned DataFrame has the following columns.

            - ``tree_index`` : int64, which tree a node belongs to. 0-based, so a value of ``6``, for example, means "this node is in the 7th tree".
            - ``node_depth`` : int64, how far a node is from the root of the tree. The root node has a value of ``1``, its direct children are ``2``, etc.
            - ``node_index`` : string, unique identifier for a node.
            - ``left_child`` : string, ``node_index`` of the child node to the left of a split. ``None`` for leaf nodes.
            - ``right_child`` : string, ``node_index`` of the child node to the right of a split. ``None`` for leaf nodes.
            - ``parent_index`` : string, ``node_index`` of this node's parent. ``None`` for the root node.
            - ``split_feature`` : string, name of the feature used for splitting. ``None`` for leaf nodes.
            - ``split_gain`` : float64, gain from adding this split to the tree. ``NaN`` for leaf nodes.
            - ``threshold`` : float64, value of the feature used to decide which side of the split a record will go down. ``NaN`` for leaf nodes.
            - ``decision_type`` : string, logical operator describing how to compare a value to ``threshold``.
              For example, ``split_feature = "Column_10", threshold = 15, decision_type = "<="`` means that
              records where ``Column_10 <= 15`` follow the left side of the split, otherwise follows the right side of the split. ``None`` for leaf nodes.
            - ``missing_direction`` : string, split direction that missing values should go to. ``None`` for leaf nodes.
            - ``missing_type`` : string, describes what types of values are treated as missing.
            - ``value`` : float64, predicted value for this leaf node, multiplied by the learning rate.
            - ``weight`` : float64 or int64, sum of hessian (second-order derivative of objective), summed over observations that fall in this node.
            - ``count`` : int64, number of records in the training data that fall into this node.

        Returns
        -------
        result : pandas DataFrame
            Returns a pandas DataFrame of the parsed model.
        """
        if not PANDAS_INSTALLED:
            raise GPBoostError('This method cannot be run without pandas installed')

        if self.num_trees() == 0:
            raise GPBoostError('There are no trees in this Booster and thus nothing to parse')

        def _is_split_node(tree):
            return 'split_index' in tree.keys()

        def create_node_record(tree, node_depth=1, tree_index=None,
                               feature_names=None, parent_node=None):

            def _get_node_index(tree, tree_index):
                tree_num = str(tree_index) + '-' if tree_index is not None else ''
                is_split = _is_split_node(tree)
                node_type = 'S' if is_split else 'L'
                # if a single node tree it won't have `leaf_index` so return 0
                node_num = str(tree.get('split_index' if is_split else 'leaf_index', 0))
                return tree_num + node_type + node_num

            def _get_split_feature(tree, feature_names):
                if _is_split_node(tree):
                    if feature_names is not None:
                        feature_name = feature_names[tree['split_feature']]
                    else:
                        feature_name = tree['split_feature']
                else:
                    feature_name = None
                return feature_name

            def _is_single_node_tree(tree):
                return set(tree.keys()) == {'leaf_value'}

            # Create the node record, and populate universal data members
            node = OrderedDict()
            node['tree_index'] = tree_index
            node['node_depth'] = node_depth
            node['node_index'] = _get_node_index(tree, tree_index)
            node['left_child'] = None
            node['right_child'] = None
            node['parent_index'] = parent_node
            node['split_feature'] = _get_split_feature(tree, feature_names)
            node['split_gain'] = None
            node['threshold'] = None
            node['decision_type'] = None
            node['missing_direction'] = None
            node['missing_type'] = None
            node['value'] = None
            node['weight'] = None
            node['count'] = None

            # Update values to reflect node type (leaf or split)
            if _is_split_node(tree):
                node['left_child'] = _get_node_index(tree['left_child'], tree_index)
                node['right_child'] = _get_node_index(tree['right_child'], tree_index)
                node['split_gain'] = tree['split_gain']
                node['threshold'] = tree['threshold']
                node['decision_type'] = tree['decision_type']
                node['missing_direction'] = 'left' if tree['default_left'] else 'right'
                node['missing_type'] = tree['missing_type']
                node['value'] = tree['internal_value']
                node['weight'] = tree['internal_weight']
                node['count'] = tree['internal_count']
            else:
                node['value'] = tree['leaf_value']
                if not _is_single_node_tree(tree):
                    node['weight'] = tree['leaf_weight']
                    node['count'] = tree['leaf_count']

            return node

        def tree_dict_to_node_list(tree, node_depth=1, tree_index=None,
                                   feature_names=None, parent_node=None):

            node = create_node_record(tree,
                                      node_depth=node_depth,
                                      tree_index=tree_index,
                                      feature_names=feature_names,
                                      parent_node=parent_node)

            res = [node]

            if _is_split_node(tree):
                # traverse the next level of the tree
                children = ['left_child', 'right_child']
                for child in children:
                    subtree_list = tree_dict_to_node_list(
                        tree[child],
                        node_depth=node_depth + 1,
                        tree_index=tree_index,
                        feature_names=feature_names,
                        parent_node=node['node_index'])
                    # In tree format, "subtree_list" is a list of node records (dicts),
                    # and we add node to the list.
                    res.extend(subtree_list)
            return res

        model_dict = self.dump_model()
        feature_names = model_dict['feature_names']
        model_list = []
        for tree in model_dict['tree_info']:
            model_list.extend(tree_dict_to_node_list(tree['tree_structure'],
                                                     tree_index=tree['tree_index'],
                                                     feature_names=feature_names))

        return pd_DataFrame(model_list, columns=model_list[0].keys())

    def set_train_data_name(self, name):
        """Set the name to the training Dataset.

        Parameters
        ----------
        name : string
            Name for the training Dataset.

        Returns
        -------
        self : Booster
            Booster with set training Dataset name.
        """
        self._train_data_name = name
        return self

    def add_valid(self, data, name):
        """Add validation data.

        Parameters
        ----------
        data : Dataset
            Validation data.
        name : string
            Name of validation data.

        Returns
        -------
        self : Booster
            Booster with set validation data.
        """
        if not isinstance(data, Dataset):
            raise TypeError('Validation data should be Dataset instance, met {}'
                            .format(type(data).__name__))
        if data._predictor is not self.__init_predictor:
            raise GPBoostError("Add validation data failed, "
                               "you should use same predictor for these data")
        _safe_call(_LIB.LGBM_BoosterAddValidData(
            self.handle,
            data.construct().handle))
        self.valid_sets.append(data)
        self.name_valid_sets.append(name)
        self.__num_dataset += 1
        self.__inner_predict_buffer.append(None)
        self.__is_predicted_cur_iter.append(False)
        return self

    def reset_parameter(self, params):
        """Reset parameters of Booster.

        Parameters
        ----------
        params : dict
            New parameters for Booster.

        Returns
        -------
        self : Booster
            Booster with new parameters.
        """
        params_str = param_dict_to_str(params)
        if params_str:
            _safe_call(_LIB.LGBM_BoosterResetParameter(
                self.handle,
                c_str(params_str)))
        self.params.update(params)
        return self

    def update(self, train_set=None, fobj=None):
        """Update Booster for one iteration.

        Parameters
        ----------
        train_set : Dataset or None, optional (default=None)
            Training data.
            If None, last training data is used.
        fobj : callable or None, optional (default=None)
            Customized objective function.
            Should accept two parameters: preds, train_data,
            and return (grad, hess).

                preds : list or numpy 1-D array
                    The predicted values.
                train_data : Dataset
                    The training dataset.
                grad : list or numpy 1-D array
                    The value of the first order derivative (gradient) for each sample point.
                hess : list or numpy 1-D array
                    The value of the second order derivative (Hessian) for each sample point.

            For binary task, the preds is probability of positive class (or margin in case of specified ``fobj``).
            For multi-class task, the preds is group by class_id first, then group by row_id.
            If you want to get i-th row preds in j-th class, the access way is score[j * num_data + i]
            and you should group grad and hess in this way as well.

        Returns
        -------
        is_finished : bool
            Whether the update was successfully finished.
        """
        # need reset training data
        if train_set is None and self.train_set_version != self.train_set.version:
            train_set = self.train_set
            is_the_same_train_set = False
        else:
            is_the_same_train_set = train_set is self.train_set and self.train_set_version == train_set.version
        if train_set is not None and not is_the_same_train_set:
            if not isinstance(train_set, Dataset):
                raise TypeError('Training data should be Dataset instance, met {}'
                                .format(type(train_set).__name__))
            if train_set._predictor is not self.__init_predictor:
                raise GPBoostError("Replace training data failed, "
                                   "you should use same predictor for these data")
            self.train_set = train_set
            _safe_call(_LIB.LGBM_BoosterResetTrainingData(
                self.handle,
                self.train_set.construct().handle))
            self.__inner_predict_buffer[0] = None
            self.train_set_version = self.train_set.version
        is_finished = ctypes.c_int(0)
        if fobj is None:
            if self.__set_objective_to_none:
                raise GPBoostError('Cannot update due to null objective function.')
            _safe_call(_LIB.LGBM_BoosterUpdateOneIter(
                self.handle,
                ctypes.byref(is_finished)))
            self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
            return is_finished.value == 1
        else:
            if not self.__set_objective_to_none:
                self.reset_parameter({"objective": "none"}).__set_objective_to_none = True
            grad, hess = fobj(self.__inner_predict(0), self.train_set)
            return self.__boost(grad, hess)

    def __boost(self, grad, hess):
        """Boost Booster for one iteration with customized gradient statistics.

        .. note::

            For binary task, the score is probability of positive class (or margin in case of custom objective).
            For multi-class task, the score is group by class_id first, then group by row_id.
            If you want to get i-th row score in j-th class, the access way is score[j * num_data + i]
            and you should group grad and hess in this way as well.

        Parameters
        ----------
        grad : list or numpy 1-D array
            The first order derivative (gradient).
        hess : list or numpy 1-D array
            The second order derivative (Hessian).

        Returns
        -------
        is_finished : bool
            Whether the boost was successfully finished.
        """
        grad = list_to_1d_numpy(grad, name='gradient')
        hess = list_to_1d_numpy(hess, name='hessian')
        assert grad.flags.c_contiguous
        assert hess.flags.c_contiguous
        if len(grad) != len(hess):
            raise ValueError("Lengths of gradient({}) and hessian({}) don't match"
                             .format(len(grad), len(hess)))
        is_finished = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterUpdateOneIterCustom(
            self.handle,
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hess.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(is_finished)))
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return is_finished.value == 1

    def rollback_one_iter(self):
        """Rollback one iteration.

        Returns
        -------
        self : Booster
            Booster with rolled back one iteration.
        """
        _safe_call(_LIB.LGBM_BoosterRollbackOneIter(
            self.handle))
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return self

    def _set_gp_model_pars_of_iteration(self, num_iteration):
        """Set the covariance and auxiliary parameters of the gp_model to their values after an iteration of the
        current training (e.g., the best iteration of early stopping).

        Parameters
        ----------
        num_iteration : int
            Number of boosting iterations of the model whose parameters are set.

        Returns
        -------
        self : Booster
            Booster whose gp_model has the parameters of this iteration.
        """
        if self.has_gp_model:
            _safe_call(_LIB.LGBM_GPBoosterSetGPModelParsOfIteration(
                self.handle,
                ctypes.c_int(num_iteration)))
            self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return self

    def _get_gp_model_pars_iteration(self):
        """Get the number of iterations of the model whose covariance and auxiliary parameters are currently set in
        the gp_model, or -1 if the parameters of the iterations are not available (e.g., for a model loaded from a file).
        """
        out_iteration = ctypes.c_int(-1)
        if self.has_gp_model:
            _safe_call(_LIB.LGBM_GPBoosterGetGPModelParsIteration(
                self.handle,
                ctypes.byref(out_iteration)))
        return out_iteration.value

    def _num_iteration_or_default(self, num_iteration, start_iteration):
        """Default of ``num_iteration``: the best iteration if it exists and the trees start at the first iteration,
        otherwise all iterations."""
        if num_iteration is not None:
            return num_iteration
        if start_iteration <= 0:
            return self.best_iteration
        return -1

    def _num_iteration_of_trees(self, num_iteration):
        """Number of iterations whose trees are used for a given ``num_iteration`` (None or <= 0 means all)."""
        num_iter_trees = self.current_iteration()
        if num_iteration is not None and 0 < num_iteration < num_iter_trees:
            num_iter_trees = num_iteration
        return num_iter_trees

    def _has_raw_training_data(self):
        train_set = getattr(self, 'train_set', None)
        return train_set is not None and getattr(train_set, 'data', None) is not None

    @contextmanager
    def _gp_model_pars_for_trees(self, start_iteration, num_iteration):
        """Set the covariance and auxiliary parameters of the gp_model temporarily to their values after the
        iteration whose trees are used, if these are available (for a Booster trained in the current session or
        loaded from a model saved with the raw data).

        Parameters
        ----------
        start_iteration : int
            Start index of the iterations whose trees are used. If > 0, the parameters are not changed.
        num_iteration : int or None
            Number of iterations whose trees are used. If None or <= 0, all iterations are used.
        """
        restore = None
        if self.has_gp_model and start_iteration <= 0:
            num_iter_trees = self._num_iteration_of_trees(num_iteration)
            pars_iter = self._get_gp_model_pars_iteration()
            pars_loaded = getattr(self, '_gp_model_pars_of_iteration_loaded', None)
            if pars_iter > 0:
                if num_iter_trees != pars_iter:
                    self._set_gp_model_pars_of_iteration(num_iter_trees)
                    if self._get_gp_model_pars_iteration() == num_iter_trees:
                        def restore():
                            self._set_gp_model_pars_of_iteration(pars_iter)
            elif (pars_loaded is not None and self._has_raw_training_data() and
                  pars_loaded[0].shape[0] == self.current_iteration() and num_iter_trees != pars_loaded[0].shape[0]):
                # A loaded gp_model uses the covariance parameters 'cov_pars_loaded_from_file' for prediction
                cov_pars_loaded, aux_pars_loaded = pars_loaded
                cov_pars_before = self.gp_model.cov_pars_loaded_from_file
                self.gp_model.cov_pars_loaded_from_file = cov_pars_loaded[num_iter_trees - 1]
                if aux_pars_loaded is not None:
                    self.gp_model.set_optim_params(params={"init_aux_pars": aux_pars_loaded[num_iter_trees - 1]})

                def restore():
                    self.gp_model.cov_pars_loaded_from_file = cov_pars_before
                    if aux_pars_loaded is not None:
                        self.gp_model.set_optim_params(params={"init_aux_pars": aux_pars_loaded[-1]})
        try:
            yield
        finally:
            if restore is not None:
                restore()

    def _gp_model_pars_of_iterations(self, start_iteration, num_iteration):
        """Covariance and auxiliary parameters of the gp_model after every saved iteration (one iteration after the
        other), or None if these are not available."""
        if not self.has_gp_model or start_iteration > 0:
            return None
        num_iter_trees = self._num_iteration_of_trees(num_iteration)
        has_aux_pars = self.gp_model._get_num_aux_pars() > 0
        pars_iter = self._get_gp_model_pars_iteration()
        if pars_iter > 0:
            cov_pars, aux_pars = [], []
            try:
                for k in range(1, num_iter_trees + 1):
                    self._set_gp_model_pars_of_iteration(k)
                    if self._get_gp_model_pars_iteration() != k:
                        return None
                    cov_pars.append(np.asarray(self.gp_model.get_cov_pars(format_pandas=False), dtype=np.float64).ravel())
                    if has_aux_pars:
                        aux_pars.append(np.asarray(self.gp_model.get_aux_pars(format_pandas=False), dtype=np.float64).ravel())
            finally:
                self._set_gp_model_pars_of_iteration(pars_iter)
            cov_pars = np.concatenate(cov_pars)
            aux_pars = np.concatenate(aux_pars) if has_aux_pars else None
        else:
            pars_loaded = getattr(self, '_gp_model_pars_of_iteration_loaded', None)
            if pars_loaded is None or pars_loaded[0].shape[0] != self.current_iteration():
                return None
            cov_pars = pars_loaded[0][:num_iter_trees].ravel()
            aux_pars = pars_loaded[1][:num_iter_trees].ravel() if has_aux_pars else None
        pars_of_iterations = {"num_iterations": num_iter_trees, "cov_pars": cov_pars.tolist()}
        if has_aux_pars:
            pars_of_iterations["aux_pars"] = aux_pars.tolist()
        return pars_of_iterations

    def current_iteration(self):
        """Get the index of the current iteration.

        Returns
        -------
        cur_iter : int
            The index of the current iteration.
        """
        out_cur_iter = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterGetCurrentIteration(
            self.handle,
            ctypes.byref(out_cur_iter)))
        return out_cur_iter.value

    def num_model_per_iteration(self):
        """Get number of models per iteration.

        Returns
        -------
        model_per_iter : int
            The number of models per iteration.
        """
        model_per_iter = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterNumModelPerIteration(
            self.handle,
            ctypes.byref(model_per_iter)))
        return model_per_iter.value

    def num_trees(self):
        """Get number of weak sub-models.

        Returns
        -------
        num_trees : int
            The number of weak sub-models.
        """
        num_trees = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterNumberOfTotalModel(
            self.handle,
            ctypes.byref(num_trees)))
        return num_trees.value

    def upper_bound(self):
        """Get upper bound value of a model.

        Returns
        -------
        upper_bound : double
            Upper bound value of the model.
        """
        ret = ctypes.c_double(0)
        _safe_call(_LIB.LGBM_BoosterGetUpperBoundValue(
            self.handle,
            ctypes.byref(ret)))
        return ret.value

    def lower_bound(self):
        """Get lower bound value of a model.

        Returns
        -------
        lower_bound : double
            Lower bound value of the model.
        """
        ret = ctypes.c_double(0)
        _safe_call(_LIB.LGBM_BoosterGetLowerBoundValue(
            self.handle,
            ctypes.byref(ret)))
        return ret.value

    def eval(self, data, name, feval=None):
        """Evaluate for data.

        Parameters
        ----------
        data : Dataset
            Data for the evaluating.
        name : string
            Name of the data.
        feval : callable or None, optional (default=None)
            Customized evaluation function.
            Should accept two parameters: preds, eval_data,
            and return (eval_name, eval_result, is_higher_better) or list of such tuples.

                preds : list or numpy 1-D array
                    The predicted values.
                eval_data : Dataset
                    The evaluation dataset.
                eval_name : string
                    The name of evaluation function (without whitespaces).
                eval_result : float
                    The eval result.
                is_higher_better : bool
                    Is eval result higher better, e.g. AUC is ``is_higher_better``.

            For binary task, the preds is probability of positive class (or margin in case of specified ``fobj``).
            For multi-class task, the preds is group by class_id first, then group by row_id.
            If you want to get i-th row preds in j-th class, the access way is preds[j * num_data + i].

        Returns
        -------
        result : list
            List with evaluation results.
        """
        if not isinstance(data, Dataset):
            raise TypeError("Can only eval for Dataset instance")
        data_idx = -1
        if data is self.train_set:
            data_idx = 0
        else:
            for i in range(len(self.valid_sets)):
                if data is self.valid_sets[i]:
                    data_idx = i + 1
                    break
        # need to push new valid data
        if data_idx == -1:
            self.add_valid(data, name)
            data_idx = self.__num_dataset - 1

        return self.__inner_eval(name, data_idx, feval)

    def eval_train(self, feval=None):
        """Evaluate for training data.

        Parameters
        ----------
        feval : callable or None, optional (default=None)
            Customized evaluation function.
            Should accept two parameters: preds, train_data,
            and return (eval_name, eval_result, is_higher_better) or list of such tuples.

                preds : list or numpy 1-D array
                    The predicted values.
                train_data : Dataset
                    The training dataset.
                eval_name : string
                    The name of evaluation function (without whitespaces).
                eval_result : float
                    The eval result.
                is_higher_better : bool
                    Is eval result higher better, e.g. AUC is ``is_higher_better``.

            For binary task, the preds is probability of positive class (or margin in case of specified ``fobj``).
            For multi-class task, the preds is group by class_id first, then group by row_id.
            If you want to get i-th row preds in j-th class, the access way is preds[j * num_data + i].

        Returns
        -------
        result : list
            List with evaluation results.
        """
        return self.__inner_eval(self._train_data_name, 0, feval)

    def eval_valid(self, feval=None):
        """Evaluate for validation data.

        Parameters
        ----------
        feval : callable or None, optional (default=None)
            Customized evaluation function.
            Should accept two parameters: preds, valid_data,
            and return (eval_name, eval_result, is_higher_better) or list of such tuples.

                preds : list or numpy 1-D array
                    The predicted values.
                valid_data : Dataset
                    The validation dataset.
                eval_name : string
                    The name of evaluation function (without whitespaces).
                eval_result : float
                    The eval result.
                is_higher_better : bool
                    Is eval result higher better, e.g. AUC is ``is_higher_better``.

            For binary task, the preds is probability of positive class (or margin in case of specified ``fobj``).
            For multi-class task, the preds is group by class_id first, then group by row_id.
            If you want to get i-th row preds in j-th class, the access way is preds[j * num_data + i].

        Returns
        -------
        result : list
            List with evaluation results.
        """
        return [item for i in range(1, self.__num_dataset)
                for item in self.__inner_eval(self.name_valid_sets[i - 1], i, feval)]

    def save_model(self, filename, num_iteration=None, start_iteration=0, importance_type='split',
                   save_raw_data=False, **kwargs):
        """Save Booster and GPModel to file.

        Parameters
        ----------
        filename : string
            Filename to save Booster.
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists and ``start_iteration`` <= 0, the best iteration is saved;
            otherwise, all iterations from ``start_iteration`` are saved.
            If <= 0, all iterations are saved.
            If there is a ``gp_model``, its saved covariance parameters (and auxiliary likelihood parameters) are
            those after the last saved iteration, if these are available (for a Booster trained in the current
            session or loaded from a model saved with ``save_raw_data=True``, and ``start_iteration`` <= 0);
            otherwise, the current parameters of the ``gp_model`` are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : string, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        save_raw_data : bool (default=False)
            If true, the raw data (predictor / covariate data) for the Booster is also saved.
            Enable this option if you want to change 'start_iteration' or 'num_iteration' at prediction time after loading.
            If there is a ``gp_model``, its covariance parameters (and auxiliary likelihood parameters) after every
            saved iteration are then also saved, so that a prediction with ``num_iteration`` uses those of this iteration.
        **kwargs
            Other parameters for the prediction function.
            This is only used when there is a gp_model and when save_raw_data=False.

        Returns
        -------
        self : Booster and attached GPModel
            Returns self. After loading, the GPModel can be accessed via the 'gp_model' attribute.
        """
        num_iteration = self._num_iteration_or_default(num_iteration, start_iteration)

        # Saving with gp_model
        if self.has_gp_model:
            model_str = self.model_to_string(num_iteration=num_iteration,
                                             start_iteration=start_iteration,
                                             importance_type=importance_type,
                                             save_raw_data=save_raw_data, **kwargs)
            file = open(filename, 'w+')
            n = file.write(model_str)
            file.close()
        else:  # has no gp_model
            importance_type_int = FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
            _safe_call(_LIB.LGBM_BoosterSaveModel(
                self.handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                c_str(filename)))
            _dump_pandas_categorical(self.pandas_categorical, filename)

        return self

    def shuffle_models(self, start_iteration=0, end_iteration=-1):
        """Shuffle models.

        Parameters
        ----------
        start_iteration : int, optional (default=0)
            The first iteration that will be shuffled.
        end_iteration : int, optional (default=-1)
            The last iteration that will be shuffled.
            If <= 0, means the last available iteration.

        Returns
        -------
        self : Booster
            Booster with shuffled models.
        """
        _safe_call(_LIB.LGBM_BoosterShuffleModels(
            self.handle,
            ctypes.c_int(start_iteration),
            ctypes.c_int(end_iteration)))
        return self

    def model_from_string(self, model_str, verbose=False):
        """Load Booster from a string.

        Parameters
        ----------
        model_str : string
            Model will be loaded from this string.
        verbose : bool, optional (default=True)
            Whether to print messages while loading model.

        Returns
        -------
        self : Booster
            Loaded Booster object.
        """
        if self.handle is not None:
            _safe_call(_LIB.LGBM_BoosterFree(self.handle))
        self._free_buffer()
        self.handle = ctypes.c_void_p()
        out_num_iterations = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterLoadModelFromString(
            c_str(model_str),
            ctypes.byref(out_num_iterations),
            ctypes.byref(self.handle)))
        out_num_class = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterGetNumClasses(
            self.handle,
            ctypes.byref(out_num_class)))
        if verbose:
            _log_info('Finished loading model, total used %d iterations' % int(out_num_iterations.value))
        self.__num_class = out_num_class.value
        self.pandas_categorical = _load_pandas_categorical(model_str=model_str)
        return self

    def model_to_string(self, num_iteration=None, start_iteration=0, importance_type='split',
                        save_raw_data=False, **kwargs):
        """Save Booster and GPmodel to string.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists and ``start_iteration`` <= 0, the best iteration is saved;
            otherwise, all iterations from ``start_iteration`` are saved.
            If <= 0, all iterations are saved.
            If there is a ``gp_model``, its saved covariance parameters (and auxiliary likelihood parameters) are
            those after the last saved iteration, if these are available (for a Booster trained in the current
            session or loaded from a model saved with ``save_raw_data=True``, and ``start_iteration`` <= 0);
            otherwise, the current parameters of the ``gp_model`` are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : string, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        save_raw_data : bool (default=False)
            If true, the raw data (predictor / covariate data) for the Booster is also saved.
            Enable this option if you want to change 'start_iteration' or 'num_iteration' at prediction time after loading.
            If there is a ``gp_model``, its covariance parameters (and auxiliary likelihood parameters) after every
            saved iteration are then also saved, so that a prediction with ``num_iteration`` uses those of this iteration.
        **kwargs
            Other parameters for the prediction function.
            This is only used when there is a gp_model and when save_raw_data=False.

        Returns
        -------
        str_repr : string
            String representation of Booster and GPmodel.
        """
        num_iteration = self._num_iteration_or_default(num_iteration, start_iteration)
        importance_type_int = FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        buffer_len = 1 << 20
        tmp_out_len = ctypes.c_int64(0)
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
        _safe_call(_LIB.LGBM_BoosterSaveModelToString(
            self.handle,
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            ctypes.c_int(importance_type_int),
            ctypes.c_int64(buffer_len),
            ctypes.byref(tmp_out_len),
            ptr_string_buffer))
        actual_len = tmp_out_len.value
        # if buffer length is not long enough, re-allocate a buffer
        if actual_len > buffer_len:
            string_buffer = ctypes.create_string_buffer(actual_len)
            ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
            _safe_call(_LIB.LGBM_BoosterSaveModelToString(
                self.handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.c_int64(actual_len),
                ctypes.byref(tmp_out_len),
                ptr_string_buffer))
        booster_str = string_buffer.value.decode('utf-8')
        booster_str += _dump_pandas_categorical(self.pandas_categorical)

        if self.has_gp_model:
            # The data on which the predictions of the gp_model are conditioned is saved as training data
            cond_data = self._gp_model_conditioning_data()
            if cond_data["data"] is None:
                raise GPBoostError("Cannot save to file or string when 'free_raw_data = True'. "
                                   "Set 'free_raw_data = False' when you construct the Dataset")
            save_data = {}
            save_data['has_gp_model'] = 1
            save_data['booster_str'] = booster_str
            # The saved covariance parameters are those of the iteration whose trees are saved (if available)
            with self._gp_model_pars_for_trees(start_iteration, num_iteration):
                save_data['gp_model_str'] = self.gp_model.model_to_dict(include_response_data=False)
            if save_raw_data:
                save_data['raw_data'] = {}
                save_data['raw_data']['data'] = cond_data["data"]
                save_data['raw_data']['label'] = cond_data["label"]
                # The offset supplied as 'init_score' to the training Dataset is not part of the tree ensemble
                #   and thus has to be saved separately
                save_data['raw_data']['init_score'] = cond_data["init_score"]
                # The parameters of all saved iterations, so that a loaded model uses those of the iteration whose
                #   trees are used
                pars_of_iterations = self._gp_model_pars_of_iterations(start_iteration, num_iteration)
                if pars_of_iterations is not None:
                    save_data['gp_model_pars_of_iteration'] = pars_of_iterations
            else:
                predictor = self._to_predictor(deepcopy(kwargs))
                fixed_effect_train = self._fixed_effect_conditioning_data(predictor, start_iteration, num_iteration,
                                                                          data_has_header=False)
                if self.gp_model._get_likelihood_name() == "gaussian" and self.gp_model.gp_approx != "vecchia_latent":  # Gaussian data
                    residual = cond_data["label"] - fixed_effect_train
                    save_data['residual'] = residual
                else:
                    save_data['fixed_effect_train'] = fixed_effect_train
                    save_data['label'] = cond_data["label"]
            model_str = json.dumps(save_data, default=json_default_with_numpy, indent="")
        else:  # not self.has_gp_model
            model_str = booster_str

        return model_str

    def dump_model(self, num_iteration=None, start_iteration=0, importance_type='split'):
        """Dump Booster to JSON format.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be dumped.
            If None, if the best iteration exists, it is dumped; otherwise, all iterations are dumped.
            If <= 0, all iterations are dumped.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be dumped.
        importance_type : string, optional (default="split")
            What type of feature importance should be dumped.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.

        Returns
        -------
        json_repr : dict
            JSON format of Booster.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        importance_type_int = FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        buffer_len = 1 << 20
        tmp_out_len = ctypes.c_int64(0)
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
        _safe_call(_LIB.LGBM_BoosterDumpModel(
            self.handle,
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            ctypes.c_int(importance_type_int),
            ctypes.c_int64(buffer_len),
            ctypes.byref(tmp_out_len),
            ptr_string_buffer))
        actual_len = tmp_out_len.value
        # if buffer length is not long enough, reallocate a buffer
        if actual_len > buffer_len:
            string_buffer = ctypes.create_string_buffer(actual_len)
            ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
            _safe_call(_LIB.LGBM_BoosterDumpModel(
                self.handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.c_int64(actual_len),
                ctypes.byref(tmp_out_len),
                ptr_string_buffer))
        ret = json.loads(string_buffer.value.decode('utf-8'))
        ret['pandas_categorical'] = json.loads(json.dumps(self.pandas_categorical,
                                                          default=json_default_with_numpy))
        return ret

    def predict_training_data_random_effects(self, predict_var=False, start_iteration=0,
                                             num_iteration=None, data_has_header=False, **kwargs):
        """Predict ("estimate") training data random effects for the associated GPModel.

        Parameters
        ----------
        predict_var : bool, optional (default=False)
            If True, the (posterior) predictive variances are calculated.
        start_iteration : int, optional (default=0)
            Start index of the iteration used for the training fixed effects.
        num_iteration : int or None, optional (default=None)
            Total number of iterations used for the training fixed effects.
            If None, if the best iteration exists and start_iteration <= 0, the best iteration is used;
            otherwise, all iterations from ``start_iteration`` are used.
            If there is a ``gp_model``, its covariance parameters (and auxiliary likelihood parameters) are those
            after the last iteration used, if these are available (for a Booster trained in the current session or
            loaded from a model saved with ``save_raw_data=True``, and ``start_iteration`` <= 0); otherwise, the
            current parameters of the ``gp_model`` are used.
        data_has_header : bool, optional (default=False)
            Whether the training data has a header. Used only if the data is a string.
        **kwargs
            Other parameters for the prediction function.

        Returns
        -------
        result : pandas DataFrame
            Predicted ("estimated") training data random effects.
        """
        if not self.has_gp_model:
            raise GPBoostError("predict_training_data_random_effects: Booster has no gp_model")
        if self.gp_model._get_likelihood_name() == "gaussian" and self.gp_model.gp_approx != "vecchia_latent":
            raise GPBoostError("predict_training_data_random_effects is currently only implemented for non-Gaussian likelihoods")
        if self._gp_model_conditioning_data()["data"] is None:
            raise GPBoostError("predict_training_data_random_effects: cannot calculate training fixed effects. "
                               "Set 'free_raw_data = False' when you construct the Dataset")

        predictor = self._to_predictor(deepcopy(kwargs))
        num_iteration = self._num_iteration_or_default(num_iteration, start_iteration)
        fixed_effect_train = self._fixed_effect_conditioning_data(predictor, start_iteration, num_iteration,
                                                                  data_has_header)

        with self._gp_model_pars_for_trees(start_iteration, num_iteration):
            return self.gp_model.predict_training_data_random_effects(predict_var=predict_var,
                                                                      offset=fixed_effect_train)

    def predict(self, data, start_iteration=0, num_iteration=None,
                pred_latent=False, pred_leaf=False, pred_contrib=False,
                data_has_header=False, is_reshape=True,
                group_data_pred=None, group_rand_coef_data_pred=None,
                gp_coords_pred=None, gp_rand_coef_data_pred=None,
                cluster_ids_pred=None, predict_cov_mat=False, predict_var=False,
                sample_posterior=False, num_post_samples=100, 
                cov_pars=None, offset_pred=None, ignore_gp_model=False, raw_score=None,
                vecchia_pred_type=None, num_neighbors_pred=None, **kwargs):
        """Make a prediction.

        Parameters
        ----------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame or scipy.sparse
            Data source for prediction.
            If string, it represents the path to txt file.
        start_iteration : int, optional (default=0)
            Start index of the iteration to predict.
            If <= 0, starts from the first iteration.
        num_iteration : int or None, optional (default=None)
            Total number of iterations used in the prediction.
            If None, if the best iteration exists and start_iteration <= 0, the best iteration is used;
            otherwise, all iterations from ``start_iteration`` are used (no limits).
            If <= 0, all iterations from ``start_iteration`` are used (no limits).
            If there is a ``gp_model``, its covariance parameters (and auxiliary likelihood parameters) are those
            after the last iteration used, if these are available (for a Booster trained in the current session or
            loaded from a model saved with ``save_raw_data=True``, and ``start_iteration`` <= 0); otherwise, the
            current parameters of the ``gp_model`` are used.
        pred_latent : bool, optional (default=False)
            If True latent variables, both fixed effects (tree-ensemble) and random effects (gp_model) are predicted.
            Otherwise, the response variable (label) is predicted. Depending on how the argument 'pred_latent' is set,
            different values are returned from this function; see the 'Returns' section for more details.
            If there is no gp_model, this argument corresponds to 'raw_score' in LightGBM.
        pred_leaf : bool, optional (default=False)
            Whether to predict leaf index.
        pred_contrib : bool, optional (default=False)
            Whether to predict feature contributions.

            .. note::

                If you want to get more explanations for your model's predictions using SHAP values,
                like SHAP interaction values,
                you can install the shap package (https://github.com/slundberg/shap).
                Note that unlike the shap package, with ``pred_contrib`` we return a matrix with an extra
                column, where the last column is the expected value.

        data_has_header : bool, optional (default=False)
            Whether the data has header.
            Used only if data is string.
        is_reshape : bool, optional (default=True)
            If True, result is reshaped to [nrow, ncol].
        group_data_pred : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
            Labels of group levels for grouped random effects. Used only if the Booster has a gp_model
        group_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for grouped random coefficients. Used only if the Booster has a gp_model
        gp_coords_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Coordinates (features) for Gaussian process. Used only if the Booster has a gp_model
        gp_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for Gaussian process random coefficients. Used only if the Booster has a gp_model
        cluster_ids_pred : list, numpy 1-D array, pandas Series / one-column DataFrame with integer data or None, optional (default=None)
            IDs / labels indicating independent realizations of random effects / Gaussian processes
            (same values = same process realization). Used only if the Booster has a gp_model
        predict_cov_mat : bool, optional (default=False)
            If True, the (posterior) predictive covariance is calculated in addition to the
            (posterior) predictive mean. Used only if the Booster has a gp_model
        predict_var : bool, optional (default=False)
            If True, (posterior) predictive variances are calculated in addition to the
            (posterior) predictive mean. Used only if the Booster has a gp_model
        sample_posterior : bool (default=False)
                If True, samples from the posterior are drawn 
        num_post_samples : integer (default=100)
            Number of posterior samples to draw if 'sample_posterior=True'
        cov_pars : numpy array or None, optional (default = None)
            A vector containing covariance parameters which are used if the gp_model has not been trained or
            if predictions should be made for other parameters than the estimated ones
        offset_pred : numpy array or None, optional (default=None)
            Offsets for prediction: additional fixed effects contributions that are added to the predictor for the prediction points. 
            The length of this vector needs to equal the number of prediction points times the number of fixed-effect sets.
        ignore_gp_model : bool, optional (default=False)
            If True, predictions are only made for the tree ensemble part and the gp_model is ignored
        raw_score : bool or None, discontinued (default=None)
            This is discontinued. Use the renamed equivalent argument 'pred_latent' instead
        vecchia_pred_type : string, optional (default=None)
            The type of Vecchia approximation used for making predictions.
            This is discontinued here. Use the function 'set_prediction_data'
            of the 'gp_model' to specify this
        num_neighbors_pred : integer or None, optional (default=None)
            The number of neighbors for making predictions.
            This is discontinued here. Use the function 'set_prediction_data'
            of the 'gp_model' to specify this
        **kwargs
            Other parameters for the prediction.

        Returns
        -------
        result : either a dict with numpy arrays or a single numpy array depending on whether there is a gp_model or not
            If there is a gp_model, the result dict contains the following entries.

            1. If 'pred_latent' is False (=default), the dict contains the following entries:

                result['response_mean'] : numpy array
                    Predictive means of the response variable (Label) taking into account both the fixed effects
                    (tree-ensemble) and the random effects (gp_model)
                result['response_var'] : numpy array
                    Predictive covariances or variances of the response variable (only if 'predict_var' or 'predict_cov' is True)
            
            2. If 'pred_latent' is True, the dict contains the following entries:

                result['fixed_effect'] : numpy array
                    Predictions from the tree-ensemble.
                result['random_effect_mean'] : numpy array
                    Predictive means of the gp_model.
                result['random_effect_cov'] : numpy array
                    Predictive covariances or variances of the gp_model (only if 'predict_var' or 'predict_cov' is True)
                result['posterior_samples'] : numpy array
                    Samples from the posterior of the latent variable including both fixed effects and random effects
                    (only if 'sample_posterior' is True)
                result['fixed_effect_scale'], result['random_effect_mean_scale'], result['random_effect_cov_scale'] : numpy arrays
                    (and analogously with the suffixes '_zero', '_shape', and '_dispersion'): only for likelihoods with
                    several parameters that are modeled with a predictor, e.g., the log-error variance for
                    "gaussian_heteroscedastic". The same as the entries above for these additional parameters, with the
                    predictive variances in 'random_effect_cov_scale' etc. (only if 'predict_var' is True). The suffixes
                    are those of the names of the corresponding coefficients of a GPModel. The entries without a suffix
                    refer to the first parameter (e.g., the mean)

            If there is no gp_model or 'pred_contrib' or 'ignore_gp_model' are True, the result contains
            predictions from the tree-booster only.

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> data_train = gpb.Dataset(X, y)
        >>> params = {'objective': 'regression_l2', 'verbose': 0}
        >>> bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
        >>>                 num_boost_round=100)
        >>> # 1. Predict latent variable (pred_latent=True) and variance
        >>> pred = bst.predict(data=Xtest, group_data_pred=group_test, predict_var=True,
        >>>                    pred_latent=True)
        >>> # pred_resp['fixed_effect']: predictions for the latent fixed effects / tree ensemble
        >>> # pred_resp['random_effect_mean']: mean predictions for the random effects
        >>> # pred_resp['random_effect_cov']: predictive (co-)variances (if predict_var=True) of the random effects
        >>> # 2. Predict response variable (pred_latent=False)
        >>> pred_resp = bst.predict(data=Xtest, group_data_pred=group_test, pred_latent=False)
        >>> # pred_resp['response_mean']: mean predictions of the response variable
        >>> #   which combines predictions from the tree ensemble and the random effects
        >>> # pred_resp['response_var']: predictive variances (if predict_var=True)
        """

        if raw_score is not None:
            raise GPBoostError("The argument 'raw_score' is discontinued. "
                               "Use the renamed equivalent argument 'pred_latent' instead")
        if vecchia_pred_type is not None:
            raise GPBoostError("The argument 'vecchia_pred_type' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        if num_neighbors_pred is not None:
            raise GPBoostError("The argument 'num_neighbors_pred' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        if self.has_gp_model and self.gp_model.fidelity_specific_mean:
            data = self._add_fidelity_feature(data, gp_coords_pred)
        predictor = self._to_predictor(deepcopy(kwargs))
        num_iteration = self._num_iteration_or_default(num_iteration, start_iteration)
        if self.has_gp_model and not pred_contrib and not ignore_gp_model:
            random_effect_mean = None
            pred_var_cov = None
            response_mean = None
            response_var = None
            posterior_samples = None
            # Latent predictions of the additional location parameter blocks of likelihoods with several parameters
            extra_suffixes = self.gp_model.extra_fe_block_suffixes
            fixed_effect_extra = [None] * len(extra_suffixes)
            random_effect_mean_extra = [None] * len(extra_suffixes)
            pred_var_extra = [None] * len(extra_suffixes)
            cond_data = self._gp_model_conditioning_data()
            has_raw_data = cond_data["data"] is not None
            if not has_raw_data and not self.gp_model_prediction_data_loaded_from_file:
                raise GPBoostError("Cannot make predictions for Gaussian process. "
                                   "Set free_raw_data = False when you construct the Dataset")
            elif not has_raw_data and self.gp_model_prediction_data_loaded_from_file:
                if start_iteration != 0:
                    raise GPBoostError("Cannot use the option 'start_iteration' after loading "
                                       "from file without raw data. Set 'save_raw_data = TRUE' when you save the model")
            if self.gp_model._get_likelihood_name() == "gaussian" and self.gp_model.gp_approx != "vecchia_latent":  # Gaussian data
                if not has_raw_data and self.gp_model_prediction_data_loaded_from_file:
                    residual = self.residual_loaded_from_file
                else:
                    fixed_effect_train = self._fixed_effect_conditioning_data(predictor, start_iteration, num_iteration,
                                                                              data_has_header)
                    residual = cond_data["label"] - fixed_effect_train
                # Note: we need to provide the response variable y as this was not saved
                #   in the gp_model ("in C++") for Gaussian data but was overwritten during training
                with self._gp_model_pars_for_trees(start_iteration, num_iteration):
                    random_effect_pred = self.gp_model.predict(y=residual,
                                                               group_data_pred=group_data_pred,
                                                               group_rand_coef_data_pred=group_rand_coef_data_pred,
                                                               gp_coords_pred=gp_coords_pred,
                                                               gp_rand_coef_data_pred=gp_rand_coef_data_pred,
                                                               cluster_ids_pred=cluster_ids_pred,
                                                               predict_cov_mat=predict_cov_mat,
                                                               predict_var=predict_var,
                                                               sample_posterior=sample_posterior, num_post_samples=num_post_samples, 
                                                               cov_pars=cov_pars,
                                                               predict_response=(not pred_latent))
                fixed_effect = predictor.predict(data=data, start_iteration=start_iteration,
                                                 num_iteration=num_iteration, raw_score=True, pred_leaf=pred_leaf,
                                                 pred_contrib=False, data_has_header=data_has_header,
                                                 is_reshape=is_reshape)
                if len(fixed_effect) != len(random_effect_pred['mu']):
                    warnings.warn("Number of data points in fixed effect (tree ensemble) and random effect "
                                  "are not equal")
                if offset_pred is not None:
                    if len(fixed_effect) != len(offset_pred):
                        raise GPBoostError("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
                    fixed_effect += offset_pred
                
                if pred_latent:
                    random_effect_mean = random_effect_pred['mu']
                    if predict_cov_mat:
                        pred_var_cov = random_effect_pred['cov']
                    elif predict_var:
                        pred_var_cov = random_effect_pred['var']
                    if sample_posterior:
                        posterior_samples = random_effect_pred['posterior_samples'] + fixed_effect[:, np.newaxis]
                else:
                    response_mean = random_effect_pred['mu'] + fixed_effect
                    if predict_cov_mat:
                        response_var = random_effect_pred['cov']
                    elif predict_var:
                        response_var = random_effect_pred['var']        
                    if sample_posterior:
                        posterior_samples = random_effect_pred['posterior_samples'] + fixed_effect[:, np.newaxis]
                    fixed_effect = None
            else:  # non-Gaussian likelihood
                y = None
                if not has_raw_data and self.gp_model_prediction_data_loaded_from_file:
                    fixed_effect_train = self.fixed_effect_train_loaded_from_file
                    y = self.label_loaded_from_file
                else:
                    fixed_effect_train = self._fixed_effect_conditioning_data(predictor, start_iteration, num_iteration,
                                                                              data_has_header)
                    if self.gp_model.model_has_been_loaded_from_saved_file:
                        y = cond_data["label"]
                fixed_effect = predictor.predict(data=data, start_iteration=start_iteration,
                                                 num_iteration=num_iteration, raw_score=True, pred_leaf=False,
                                                 pred_contrib=False, data_has_header=data_has_header,
                                                 is_reshape=False)
                if pred_latent:
                    if self.gp_model.num_sets_fe > 1:
                        num_sets_fe = self.gp_model.num_sets_fe
                        if offset_pred is not None and len(fixed_effect) != len(offset_pred):
                            raise GPBoostError("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
                        npred = len(fixed_effect) // num_sets_fe
                        # The tree ensemble predictions of the location parameter blocks alternate
                        fixed_effect_blocks = [fixed_effect[k::num_sets_fe].copy() for k in range(num_sets_fe)]
                        if offset_pred is not None:
                            for k in range(num_sets_fe):
                                fixed_effect_blocks[k] += offset_pred[(npred * k):(npred * (k + 1))]
                        fixed_effect = fixed_effect_blocks[0]
                        fixed_effect_extra = fixed_effect_blocks[1:]
                    elif offset_pred is not None:
                        if len(fixed_effect) != len(offset_pred):
                            raise GPBoostError("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
                        fixed_effect += offset_pred
                    # Note: we don't need to provide the response variable y as this is saved
                    #   in the gp_model ("in C++") for non-Gaussian data. y is only not NULL when
                    #   the model was loaded from a file
                    with self._gp_model_pars_for_trees(start_iteration, num_iteration):
                        random_effect_pred = self.gp_model.predict(group_data_pred=group_data_pred,
                                                                   group_rand_coef_data_pred=group_rand_coef_data_pred,
                                                                   gp_coords_pred=gp_coords_pred,
                                                                   gp_rand_coef_data_pred=gp_rand_coef_data_pred,
                                                                   cluster_ids_pred=cluster_ids_pred,
                                                                   predict_cov_mat=predict_cov_mat,
                                                                   predict_var=predict_var,
                                                                   sample_posterior=sample_posterior, num_post_samples=num_post_samples, 
                                                                   cov_pars=cov_pars,
                                                                   predict_response=False,
                                                                   offset=fixed_effect_train,
                                                                   y=y)
                    if len(fixed_effect) != len(random_effect_pred['mu']):
                        warnings.warn("Number of data points in fixed effect (tree ensemble) and random effect "
                                      "are not equal")
                    random_effect_mean = random_effect_pred['mu']
                    if predict_cov_mat:
                        pred_var_cov = random_effect_pred['cov']
                    elif predict_var:
                        pred_var_cov = random_effect_pred['var']
                    for k, suffix in enumerate(extra_suffixes):
                        random_effect_mean_extra[k] = random_effect_pred['mu' + suffix]
                        if predict_var:
                            pred_var_extra[k] = random_effect_pred['var' + suffix]
                    if sample_posterior:
                        posterior_samples = random_effect_pred['posterior_samples'] + fixed_effect[:, np.newaxis]
                else:  # predict response variable (not pred_latent)
                    if self.gp_model.num_sets_fe > 1:
                        num_sets_fe = self.gp_model.num_sets_fe
                        fixed_effect = np.concatenate([fixed_effect[k::num_sets_fe] for k in range(num_sets_fe)]) # one block of predictions per location parameter
                    if offset_pred is not None:
                        if len(fixed_effect) != len(offset_pred):
                            raise GPBoostError("Number of data points in fixed effect (tree ensemble) and 'offset_pred' are not equal")
                        fixed_effect += offset_pred
                    with self._gp_model_pars_for_trees(start_iteration, num_iteration):
                        pred_resp = self.gp_model.predict(group_data_pred=group_data_pred,
                                                          group_rand_coef_data_pred=group_rand_coef_data_pred,
                                                          gp_coords_pred=gp_coords_pred,
                                                          gp_rand_coef_data_pred=gp_rand_coef_data_pred,
                                                          cluster_ids_pred=cluster_ids_pred,
                                                          predict_cov_mat=predict_cov_mat,
                                                          predict_var=predict_var,
                                                          sample_posterior=sample_posterior, num_post_samples=num_post_samples, 
                                                          cov_pars=cov_pars,
                                                          predict_response=True,
                                                          offset=fixed_effect_train,
                                                          offset_pred=fixed_effect,
                                                          y=y)
                    response_mean = pred_resp['mu']
                    response_var = pred_resp['var']
                    if sample_posterior:
                        posterior_samples = pred_resp['posterior_samples']
                    fixed_effect = None
            result = {"fixed_effect": fixed_effect,
                      "random_effect_mean": random_effect_mean,
                      "random_effect_cov": pred_var_cov,
                      "response_mean": response_mean,
                      "response_var": response_var,
                      "posterior_samples": posterior_samples
                      }
            for k, suffix in enumerate(extra_suffixes):
                result["fixed_effect" + suffix] = fixed_effect_extra[k]
                result["random_effect_mean" + suffix] = random_effect_mean_extra[k]
                result["random_effect_cov" + suffix] = pred_var_extra[k]
            return result # end GPBoost prediction
        elif self.is_mean_scale_regression:
            preds = predictor.predict(data=data, start_iteration=start_iteration, num_iteration=num_iteration,
                                     raw_score=pred_latent, pred_leaf=pred_leaf, pred_contrib=pred_contrib,
                                     data_has_header=data_has_header, is_reshape=is_reshape)
            pred_mean = preds[:,0]
            pred_var  = np.exp(preds[:,1])
            return {"pred_mean": pred_mean, "pred_var": pred_var}
        else:  # no gp_model or pred_contrib or ignore_gp_model
            return predictor.predict(data=data, start_iteration=start_iteration, num_iteration=num_iteration,
                                     raw_score=pred_latent, pred_leaf=pred_leaf, pred_contrib=pred_contrib,
                                     data_has_header=data_has_header, is_reshape=is_reshape)

    def set_conditioning_data(self, data, label, group_data=None, group_rand_coef_data=None, gp_coords=None,
                              gp_rand_coef_data=None, cluster_ids=None, offset=None, weights=None,
                              additional_likelihood_data=None):
        """Set the data on which the predictions of the GPModel are conditioned without re-estimating anything.

        The tree ensemble and the parameters of the GPModel keep their values. This can be used, e.g., for
        one-step-ahead predictions with a model whose parameters have been estimated once. The fixed effects of the
        tree ensemble at the new data are used when the predictions of the random effects are conditioned on it.

        All data on which predictions are conditioned is replaced. For an expanding window, all observations up to the
        current time point are thus given, and for a rolling window, the observations in the window. See
        'GPModel.set_conditioning_data' for more details. Afterwards, the Booster cannot be trained or evaluated
        anymore.

        Parameters
        ----------
        data : numpy array, pandas DataFrame, or scipy.sparse
            Features of the tree ensemble for the data on which predictions are conditioned
        label : list, numpy 1-D array, pandas Series / one-column DataFrame
            Response variable data on which predictions are conditioned
        group_data : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
            Grouping variables of the grouped random effects (same format as when the GPModel is created)
        group_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for grouped random coefficients
        gp_coords : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Coordinates (= inputs / features) of the Gaussian process
        gp_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for Gaussian process random coefficients
        cluster_ids : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            IDs / labels indicating independent realizations of random effects / Gaussian processes
        offset : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Offset that is added to the tree ensemble (as 'init_score' of a Dataset). Its length is the number of data
            points times the number of fixed-effect sets
        weights : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Sample weights of the GPModel (required if and only if the GPModel has weights)
        additional_likelihood_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Additional likelihood data (required if and only if the GPModel has been created with it)

        Returns
        -------
        self : Booster
            Booster with the new conditioning data
        """
        if not self.has_gp_model:
            raise GPBoostError("set_conditioning_data: Booster has no gp_model")
        if not hasattr(data, "shape") or len(data.shape) != 2:
            raise ValueError("'data' needs to be a two-dimensional numpy array, pandas DataFrame, or scipy sparse matrix")
        label = _format_check_1D_data(label, data_name="label", check_data_type=True, check_must_be_int=False,
                                      convert_to_type=np.float64)
        if data.shape[0] != label.shape[0]:
            raise ValueError("The number of rows of 'data' does not match the length of 'label'")
        if offset is not None:
            offset = _format_check_1D_data(offset, data_name="offset", check_data_type=True, check_must_be_int=False,
                                           convert_to_type=np.float64)
            if offset.shape[0] != label.shape[0] * self.gp_model.num_sets_fe:
                raise ValueError("Incorrect length of 'offset'. Expected "
                                 f"{label.shape[0] * self.gp_model.num_sets_fe} (= number of data points * number of "
                                 "fixed-effect sets)")
        if self.gp_model.fidelity_specific_mean:
            if gp_coords is None:
                raise ValueError("The argument 'gp_coords' is missing")
            data = self._add_fidelity_feature(data, gp_coords)
        elif data.shape[1] != self.num_feature():
            raise ValueError(f"The number of columns of 'data' ({data.shape[1]}) does not match the number of "
                             f"features of the Booster ({self.num_feature()})")
        # The fixed effects of the tree ensemble at the new data are passed to the gp_model when making predictions
        self.gp_model._replace_conditioning_data(y=label, group_data=group_data,
                                                 group_rand_coef_data=group_rand_coef_data, gp_coords=gp_coords,
                                                 gp_rand_coef_data=gp_rand_coef_data, cluster_ids=cluster_ids,
                                                 X=None, offset=None, weights=weights,
                                                 additional_likelihood_data=additional_likelihood_data)
        self.conditioning_data = {"data": data, "label": label, "init_score": offset}
        return self

    def _gp_model_conditioning_data(self):
        """Features ('data'), response variable ('label'), and offset ('init_score') of the data on which the
        predictions of the gp_model are conditioned: the data given to 'set_conditioning_data', otherwise the
        training data (all None if the training data is not available)."""
        if self.conditioning_data is not None:
            return self.conditioning_data
        if self._has_raw_training_data():
            return {"data": self.train_set.data, "label": self.train_set.label, "init_score": self.train_set.init_score}
        return {"data": None, "label": None, "init_score": None}

    def _fixed_effect_conditioning_data(self, predictor, start_iteration, num_iteration, data_has_header):
        """Fixed effects at the data on which the predictions of the gp_model are conditioned: the tree ensemble plus
        the offset, one location parameter after the other."""
        cond_data = self._gp_model_conditioning_data()
        fixed_effect = predictor.predict(cond_data["data"], start_iteration=start_iteration,
                                         num_iteration=num_iteration, raw_score=True, pred_leaf=False,
                                         pred_contrib=False, data_has_header=data_has_header, is_reshape=False)
        if self.gp_model.num_sets_fe > 1:
            num_sets_fe = self.gp_model.num_sets_fe
            fixed_effect = np.concatenate([fixed_effect[k::num_sets_fe] for k in range(num_sets_fe)])
        # Note: predictor.predict() only returns the sum of the trees. The offset supplied as 'init_score' to the
        #   training Dataset is not part of the tree ensemble and needs to be added back here
        if cond_data["init_score"] is not None:
            fixed_effect = fixed_effect + cond_data["init_score"]
        return fixed_effect

    def _add_fidelity_feature(self, data, gp_coords):
        """The trees of independent fidelity-specific GPBoost means use the fidelity indicator, the last column of the
        coordinates of a two-level autoregressive multifidelity GP, as their last feature. It is appended to 'data'
        if 'data' does not contain it."""
        if not hasattr(data, "shape") or len(data.shape) != 2:
            raise ValueError("Fidelity-specific GPBoost means require matrix-like prediction data")
        num_features_train = self.num_feature()
        if data.shape[1] == num_features_train - 1:
            coords_for_mean = gp_coords if gp_coords is not None else self.gp_model.gp_coords_pred
            if coords_for_mean is None:
                raise ValueError("'gp_coords_pred' is required for fidelity-specific GPBoost means")
            coords_for_mean = np.asarray(coords_for_mean)
            fidelity = coords_for_mean[:, -1]
            if fidelity.shape[0] != data.shape[0] or not np.all(np.isin(fidelity, (0., 1.))):
                raise ValueError("The prediction fidelity indicator must contain one value (0 or 1) per row")
            if scipy.sparse.issparse(data):
                data = scipy.sparse.hstack((data, fidelity[:, None]), format=data.format)
            elif isinstance(data, pd_DataFrame):
                data = data.copy()
                data["AR1_MF_fidelity"] = fidelity
            else:
                data = np.column_stack((data, fidelity))
        elif data.shape[1] != num_features_train:
            raise ValueError("Prediction features are incompatible with the fitted fidelity-specific mean")
        return data

    def refit(self, data, label, decay_rate=0.9, **kwargs):
        """Refit the existing Booster by new data.

        Parameters
        ----------
        data : string, numpy array, pandas DataFrame, H2O DataTable's Frame or scipy.sparse
            Data source for refit.
            If string, it represents the path to txt file.
        label : list, numpy 1-D array or pandas Series / one-column DataFrame
            Label for refit.
        decay_rate : float, optional (default=0.9)
            Decay rate of refit,
            will use ``leaf_output = decay_rate * old_leaf_output + (1.0 - decay_rate) * new_leaf_output`` to refit trees.
        **kwargs
            Other parameters for refit.
            These parameters will be passed to ``predict`` method.

        Returns
        -------
        result : Booster
            Refitted Booster.
        """
        if self.__set_objective_to_none:
            raise GPBoostError('Cannot refit due to null objective function.')
        predictor = self._to_predictor(deepcopy(kwargs))
        leaf_preds = predictor.predict(data, -1, pred_leaf=True)
        nrow, ncol = leaf_preds.shape
        out_is_linear = ctypes.c_bool(False)
        _safe_call(_LIB.LGBM_BoosterGetLinear(
            self.handle,
            ctypes.byref(out_is_linear)))
        new_params = deepcopy(self.params)
        new_params["linear_tree"] = out_is_linear.value
        train_set = Dataset(data, label, silent=True, params=new_params)
        new_params['refit_decay_rate'] = decay_rate
        new_booster = Booster(new_params, train_set)
        # Copy models
        _safe_call(_LIB.LGBM_BoosterMerge(
            new_booster.handle,
            predictor.handle))
        leaf_preds = leaf_preds.reshape(-1)
        ptr_data, _, _ = c_int_array(leaf_preds)
        _safe_call(_LIB.LGBM_BoosterRefit(
            new_booster.handle,
            ptr_data,
            ctypes.c_int(nrow),
            ctypes.c_int(ncol)))
        new_booster.network = self.network
        new_booster.__attr = self.__attr.copy()
        return new_booster

    def get_leaf_output(self, tree_id, leaf_id):
        """Get the output of a leaf.

        Parameters
        ----------
        tree_id : int
            The index of the tree.
        leaf_id : int
            The index of the leaf in the tree.

        Returns
        -------
        result : float
            The output of the leaf.
        """
        ret = ctypes.c_double(0)
        _safe_call(_LIB.LGBM_BoosterGetLeafValue(
            self.handle,
            ctypes.c_int(tree_id),
            ctypes.c_int(leaf_id),
            ctypes.byref(ret)))
        return ret.value

    def _to_predictor(self, pred_parameter=None):
        """Convert to predictor."""
        predictor = _InnerPredictor(booster_handle=self.handle, pred_parameter=pred_parameter)
        predictor.pandas_categorical = self.pandas_categorical
        return predictor

    def num_feature(self):
        """Get number of features.

        Returns
        -------
        num_feature : int
            The number of features.
        """
        out_num_feature = ctypes.c_int(0)
        _safe_call(_LIB.LGBM_BoosterGetNumFeature(
            self.handle,
            ctypes.byref(out_num_feature)))
        return out_num_feature.value

    def feature_name(self):
        """Get names of features.

        Returns
        -------
        result : list
            List with names of features.
        """
        return _get_feature_names_from_c_api(_LIB.LGBM_BoosterGetFeatureNames, self.handle, self.num_feature())

    def feature_importance(self, importance_type='split', iteration=None):
        """Get feature importances.

        Parameters
        ----------
        importance_type : string, optional (default="split")
            How the importance is calculated.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        iteration : int or None, optional (default=None)
            Limit number of iterations in the feature importance calculation.
            If None, if the best iteration exists, it is used; otherwise, all trees are used.
            If <= 0, all trees are used (no limits).

        Returns
        -------
        result : numpy array
            Array with feature importances.
        """
        if iteration is None:
            iteration = self.best_iteration
        importance_type_int = FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        result = np.zeros(self.num_feature(), dtype=np.float64)
        _safe_call(_LIB.LGBM_BoosterFeatureImportance(
            self.handle,
            ctypes.c_int(iteration),
            ctypes.c_int(importance_type_int),
            result.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        if importance_type_int == 0:
            return result.astype(np.int32)
        else:
            return result

    def get_split_value_histogram(self, feature, bins=None, xgboost_style=False):
        """Get split value histogram for the specified feature.

        Parameters
        ----------
        feature : int or string
            The feature name or index the histogram is calculated for.
            If int, interpreted as index.
            If string, interpreted as name.

            .. warning::

                Categorical features are not supported.

        bins : int, string or None, optional (default=None)
            The maximum number of bins.
            If None, or int and > number of unique split values and ``xgboost_style=True``,
            the number of bins equals number of unique split values.
            If string, it should be one from the list of the supported values by ``numpy.histogram()`` function.
        xgboost_style : bool, optional (default=False)
            Whether the returned result should be in the same form as it is in XGBoost.
            If False, the returned value is tuple of 2 numpy arrays as it is in ``numpy.histogram()`` function.
            If True, the returned value is matrix, in which the first column is the right edges of non-empty bins
            and the second one is the histogram values.

        Returns
        -------
        result_tuple : tuple of 2 numpy arrays
            If ``xgboost_style=False``, the values of the histogram of used splitting values for the specified feature
            and the bin edges.
        result_array_like : numpy array or pandas DataFrame (if pandas is installed)
            If ``xgboost_style=True``, the histogram of used splitting values for the specified feature.
        """

        def add(root):
            """Recursively add thresholds."""
            if 'split_index' in root:  # non-leaf
                if feature_names is not None and isinstance(feature, str):
                    split_feature = feature_names[root['split_feature']]
                else:
                    split_feature = root['split_feature']
                if split_feature == feature:
                    if isinstance(root['threshold'], str):
                        raise GPBoostError('Cannot compute split value histogram for the categorical feature')
                    else:
                        values.append(root['threshold'])
                add(root['left_child'])
                add(root['right_child'])

        model = self.dump_model()
        feature_names = model.get('feature_names')
        tree_infos = model['tree_info']
        values = []
        for tree_info in tree_infos:
            add(tree_info['tree_structure'])

        if bins is None or isinstance(bins, int) and xgboost_style:
            n_unique = len(np.unique(values))
            bins = max(min(n_unique, bins) if bins is not None else n_unique, 1)
        hist, bin_edges = np.histogram(values, bins=bins)
        if xgboost_style:
            ret = np.column_stack((bin_edges[1:], hist))
            ret = ret[ret[:, 1] > 0]
            if PANDAS_INSTALLED:
                return pd_DataFrame(ret, columns=['SplitValue', 'Count'])
            else:
                return ret
        else:
            return hist, bin_edges

    def __inner_eval(self, data_name, data_idx, feval=None):
        """Evaluate training or validation data."""
        if data_idx >= self.__num_dataset:
            raise ValueError("Data_idx should be smaller than number of dataset")
        self.__get_eval_info()
        ret = []
        if self.__num_inner_eval > 0:
            result = np.zeros(self.__num_inner_eval, dtype=np.float64)
            tmp_out_len = ctypes.c_int(0)
            _safe_call(_LIB.LGBM_BoosterGetEval(
                self.handle,
                ctypes.c_int(data_idx),
                ctypes.byref(tmp_out_len),
                result.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            if tmp_out_len.value != self.__num_inner_eval:
                raise ValueError("Wrong length of eval results")
            for i in range(self.__num_inner_eval):
                ret.append((data_name, self.__name_inner_eval[i],
                            result[i], self.__higher_better_inner_eval[i]))
        if callable(feval):
            feval = [feval]
        if feval is not None:
            if data_idx == 0:
                cur_data = self.train_set
            else:
                cur_data = self.valid_sets[data_idx - 1]
            for eval_function in feval:
                if eval_function is None:
                    continue
                feval_ret = eval_function(self.__inner_predict(data_idx), cur_data)
                if isinstance(feval_ret, list):
                    for eval_name, val, is_higher_better in feval_ret:
                        ret.append((data_name, eval_name, val, is_higher_better))
                else:
                    eval_name, val, is_higher_better = feval_ret
                    ret.append((data_name, eval_name, val, is_higher_better))
        return ret

    def __inner_predict(self, data_idx):
        """Predict for training and validation dataset."""
        if data_idx >= self.__num_dataset:
            raise ValueError("Data_idx should be smaller than number of dataset")
        if self.__inner_predict_buffer[data_idx] is None:
            if data_idx == 0:
                n_preds = self.train_set.num_data() * self.__num_class
            else:
                n_preds = self.valid_sets[data_idx - 1].num_data() * self.__num_class
            self.__inner_predict_buffer[data_idx] = np.zeros(n_preds, dtype=np.float64)
        # avoid to predict many time in one iteration
        if not self.__is_predicted_cur_iter[data_idx]:
            tmp_out_len = ctypes.c_int64(0)
            data_ptr = self.__inner_predict_buffer[data_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            _safe_call(_LIB.LGBM_BoosterGetPredict(
                self.handle,
                ctypes.c_int(data_idx),
                ctypes.byref(tmp_out_len),
                data_ptr))
            if tmp_out_len.value != len(self.__inner_predict_buffer[data_idx]):
                raise ValueError("Wrong length of predict results for data %d" % (data_idx))
            self.__is_predicted_cur_iter[data_idx] = True
        return self.__inner_predict_buffer[data_idx]

    def __get_eval_info(self):
        """Get inner evaluation count and names."""
        if self.__need_reload_eval_info:
            self.__need_reload_eval_info = False
            out_num_eval = ctypes.c_int(0)
            # Get num of inner evals
            _safe_call(_LIB.LGBM_BoosterGetEvalCounts(
                self.handle,
                ctypes.byref(out_num_eval)))
            self.__num_inner_eval = out_num_eval.value
            if self.__num_inner_eval > 0:
                # Get name of evals
                tmp_out_len = ctypes.c_int(0)
                reserved_string_buffer_size = 255
                required_string_buffer_size = ctypes.c_size_t(0)
                string_buffers = [
                    ctypes.create_string_buffer(reserved_string_buffer_size) for i in range(self.__num_inner_eval)
                ]
                ptr_string_buffers = (ctypes.c_char_p * self.__num_inner_eval)(*map(ctypes.addressof, string_buffers))
                _safe_call(_LIB.LGBM_BoosterGetEvalNames(
                    self.handle,
                    ctypes.c_int(self.__num_inner_eval),
                    ctypes.byref(tmp_out_len),
                    ctypes.c_size_t(reserved_string_buffer_size),
                    ctypes.byref(required_string_buffer_size),
                    ptr_string_buffers))
                if self.__num_inner_eval != tmp_out_len.value:
                    raise ValueError("Length of eval names doesn't equal with num_evals")
                if reserved_string_buffer_size < required_string_buffer_size.value:
                    raise BufferError(
                        "Allocated eval name buffer size ({}) was inferior to the needed size ({})."
                        .format(reserved_string_buffer_size, required_string_buffer_size.value)
                    )
                self.__name_inner_eval = \
                    [string_buffers[i].value.decode('utf-8') for i in range(self.__num_inner_eval)]
                self.__higher_better_inner_eval = \
                    [name.startswith(('auc', 'ndcg@', 'map@', 'average_precision')) for name in self.__name_inner_eval]

    def attr(self, key):
        """Get attribute string from the Booster.

        Parameters
        ----------
        key : string
            The name of the attribute.

        Returns
        -------
        value : string or None
            The attribute value.
            Returns None if attribute does not exist.
        """
        return self.__attr.get(key, None)

    def set_attr(self, **kwargs):
        """Set attributes to the Booster.

        Parameters
        ----------
        **kwargs
            The attributes to set.
            Setting a value to None deletes an attribute.

        Returns
        -------
        self : Booster
            Booster with set attributes.
        """
        for key, value in kwargs.items():
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError("Only string values are accepted")
                self.__attr[key] = value
            else:
                self.__attr.pop(key, None)
        return self


class GPModel(object):
    """
    Class for random effects model (Gaussian process, grouped random effects, mixed effects models, etc.)

    :Authors:
        Fabio Sigrist
    """

    def __init__(self,
                 likelihood="gaussian",
                 group_data=None,
                 group_rand_coef_data=None,
                 ind_effect_group_rand_coef=None,
                 drop_intercept_group_rand_effect=None,
                 gp_coords=None,
                 gp_rand_coef_data=None,
                 cov_function="matern",
                 cov_fct_shape=1.5,
                 gp_approx="none",
                 num_parallel_threads=None,
                 GPU_use=False,
                 matrix_inversion_method="default",
                 weights=None,
                 additional_likelihood_data=None,
                 likelihood_learning_rate = 1.,
                 cov_fct_taper_range=1.,
                 cov_fct_taper_shape=1.,
                 num_neighbors=None,
                 vecchia_ordering="random",
                 ind_points_selection="kmeans++",
                 num_ind_points=None,
                 cover_tree_radius=1.,
                 seed=0,
                 cluster_ids=None,
                 num_data=None,
                 likelihood_additional_param=None,
                 fidelity_specific_mean=True,
                 cov_fct_order=1,
                 free_raw_data=False,
                 model_file=None,
                 model_dict=None,
                 vecchia_approx=None,
                 vecchia_pred_type=None,
                 num_neighbors_pred=None):
        """Initialize a GPModel.

        Parameters
        ----------
            likelihood : string, optional (default="gaussian")
                likelihood function (distribution) of the response variable. The currently supported
                likelihoods, grouped by response type, are:

                .. list-table::
                    :header-rows: 1
                    :widths: 26 22 52

                    * - Response type
                      - Support
                      - Likelihoods
                    * - Continuous response
                      - ``y in (-inf, inf)``
                      - "gaussian", "t", "t_fix_df", "quantile_regression" / "asymmetric_laplace",
                        "gaussian_heteroscedastic", "gaussian_heteroscedastic_fixed_and_random"
                    * - Positive continuous response
                      - ``y in (0, inf)``
                      - "gamma", "gamma_varying_shape", "lognormal", "gpd", "egpd_power",
                        "egpd_power_mixture", "egpd_beta", "egpd_power_beta"
                    * - Non-negative continuous / semicontinuous response
                      - ``y in [0, inf)`` with point mass at 0
                      - "tweedie", "tweedie_fixed_p", "tweedie_joint", "tweedie_varying_dispersion",
                        "tweedie_joint_varying_dispersion" (and their "_fixed_p" variants), "hurdle_gamma", "hurdle_lognormal",
                        hurdle GPD / EGPD likelihoods, "zero_censored_power_transformed_normal",
                        "zero_censored_shifted_gamma"
                    * - Count response
                      - ``y in {0, 1, 2, ...}``
                      - "poisson", "negative_binomial", "negative_binomial_1",
                        zero-inflated count likelihoods
                    * - Binary response
                      - ``y in {0, 1}``
                      - "bernoulli_logit", "bernoulli_probit"
                    * - Proportion / fractional / bounded response
                      - ``y in [0, 1]``
                      - "quasi_bernoulli_logit", "quasi_bernoulli_probit", "binomial_logit",
                        "binomial_probit", "beta_binomial", "beta", "zoctn",
                        "zero_one_censored_transformed_beta", "zero_one_censored_shifted_gamma"

                The table lists the main likelihood names. Aliases, heteroscedastic and varying-shape
                variants, and the "_regression" variants of the two-part likelihoods are documented in
                the detailed descriptions below.

                **Continuous response: y in (-inf, inf)**

                    - "gaussian":

                        Gaussian likelihood

                    - "t":

                        t-distribution (e.g., for robust regression). The default approximation is Fisher-Laplace, i.e., the Fisher information is used instead of the observed Hessian in the Laplace approximation of the marginal likelihood. For small data sets or data with little noise, this approximation can favor fits that interpolate the data, with df below 2 and a scale close to zero. The likelihood "t_fisher_laplace_combined" uses the Fisher information for finding the mode and the observed Hessian for the log-determinant (the usual Laplace approximation) and does not have this tendency. Some iterative methods do not allow a negative Hessian. In this case, use matrix_inversion_method = "cholesky".

                    - "t_fix_df":

                        t-distribution with the degrees-of-freedom (df) held fixed and not estimated

                            - The degrees-of-freedom (df) can be set via the 'likelihood_additional_param' parameter. The default is df = 2

                    - "quantile_regression" / "asymmetric_laplace" : an asymmetric Laplace likelihood for quantile regression. Both names are accepted, as is the alias "quantile"

                        - The quantile must be supplied through 'likelihood_additional_param' and must be strictly between 0 and 1.
                        - The default approximation is Fisher-Laplace, i.e., the Fisher information is used instead of the observed Hessian in the Laplace approximation of the marginal likelihood.
                        - Enable the triangular-kernel-curvature (TKC) approximation by appending "_triangular_kernel_curvature" or the shorthand "_tkc",
                          for example, "quantile_regression_tkc" or "asymmetric_laplace_triangular_kernel_curvature".
                        - experimental: the log-likelihood is not differentiable at the kinks where 'y_i' equals the location parameter, and the
                          quasi-Newton mode finding can therefore stall at a point that is not the exact posterior mode. Appending "_ssn_alm", for example
                          "quantile_regression_ssn_alm", enables an exact check of the (non-smooth) optimality conditions after the mode finding and, if the
                          check fails, a refinement of the mode with a semismooth Newton method applied to the subproblems of an augmented Lagrangian method
                          (SSN-ALM). Appending "_admm_ssn_alm" additionally runs an alternating direction method of multipliers (ADMM) phase before the
                          SSN-ALM, which typically halves its cost when 'matrix_inversion_method = "cholesky"' and is not recommended for iterative methods.

                    - "gaussian_heteroscedastic":

                        Gaussian likelihood where the mean is related to fixed and random effects and the log-error variance is related to fixed effects only
                        (linear predictor or GPBoost algorithm). The estimated coefficients of the log-variance model are returned alongside the
                        mean-model coefficients (with the suffix "_scale"). Fisher-Laplace is the default and currently the only implemented approximation.

                    - "gaussian_heteroscedastic_fixed_and_random":

                        Gaussian likelihood where both the mean and the variance are related to fixed and random effects. This is currently only implemented for GPs with a 'vecchia' approximation. Fisher-Laplace is the default and currently the only implemented approximation. By default, Cholesky factorizations are used. If init_cov_pars is not given, the initial values are obtained from a homoscedastic Gaussian process model (unless some weights are zero).

                **Positive continuous response: y in (0, inf)**

                    - "gamma":

                        Gamma likelihood with a log link function

                    - "gamma_varying_shape":

                        As "gamma", but the gamma shape varies across observations and is modeled by an additional fixed-effects-only predictor:
                        log(shape) = F_s(X) (F_s(X) = linear predictor or the GPBoost algorithm), while the log mean log(mu) = F(X) + Zb is related
                        to both fixed and random effects. Note that the shape also governs the dispersion, var(y) = mu^2 / shape. The estimated
                        coefficients of the log-shape model are returned alongside the mean-model coefficients (with the suffix "_shape").
                        See also the corresponding two-part likelihoods "hurdle_gamma_varying_shape" and "hurdle_regression_gamma_varying_shape" below.

                    - "lognormal":

                        Log-normal likelihood with a log link function

                    - "gpd": generalized Pareto likelihood for finite positive responses. The log scale parameter equals the latent predictor eta (sum of fixed and random effects), sigma = exp(eta), and the estimated auxiliary parameter is shape > -0.5.

                    - "egpd_power": Naveau power-carrier extended generalized Pareto likelihood with auxiliary parameters shape and kappa.

                    - "egpd_power_mixture": Naveau ordered power-mixture carrier with auxiliary parameters shape, kappa1, delta_kappa, and p.

                    - "egpd_beta": Naveau beta-carrier extended generalized Pareto likelihood with auxiliary parameters shape and delta.

                    - "egpd_power_beta": Naveau power-beta carrier with auxiliary parameters shape, delta, and kappa.

                **Non-negative continuous / semicontinuous response: y in [0, inf) with point mass at 0**

                    - "tweedie":

                        Compound Poisson--Gamma Tweedie likelihood with a log link, variance phi * mu**p, and 1.001 < p < 1.999. Both phi and p are estimated.

                    - "tweedie_fixed_p":

                        The same Tweedie likelihood with p fixed through 'likelihood_additional_param'; only phi is estimated. The fixed power is mandatory and must satisfy 1.001 < p < 1.999.

                    - "tweedie_joint", "tweedie_joint_fixed_p":

                        The same Tweedie model, but the observed number of events (e.g., claims) N, given in the first column of 'additional_likelihood_data',
                        is used jointly with the aggregate response y. The likelihood is the joint density of (y, N) of the compound Poisson--Gamma representation,
                        N ~ Poisson(mu**(2-p) / (phi * (2-p))) and y | N = n ~ Gamma(n * (2-p) / (p-1), scale = phi * (p-1) * mu**(p-1)), see Jorgensen and
                        de Souza (1994, Scandinavian Actuarial Journal).
                        Given phi and p, the mean model is the same as for "tweedie"; N adds information for
                        estimating phi and p. N must be a non-negative integer that is 0 if and only if y is 0. Predictions are the same as for "tweedie", and the
                        "test_neg_log_likelihood" metric uses the marginal density of y since N is not known for new data.

                    - "tweedie_varying_dispersion", "tweedie_varying_dispersion_fixed_p":

                        As "tweedie" and "tweedie_fixed_p", but the dispersion phi varies across observations: log(phi) = F_d(X) is related to fixed effects only
                        (linear predictor or GPBoost algorithm), while log(mu) = F(X) + Zb is related to both fixed and random effects. The power p is then the
                        only (auxiliary) parameter. The estimated coefficients of the log-dispersion model are returned alongside the mean-model coefficients
                        (with the suffix '_dispersion').

                    - "tweedie_joint_varying_dispersion", "tweedie_joint_varying_dispersion_fixed_p":

                        The joint (y, N) likelihood of "tweedie_joint" with the varying dispersion of "tweedie_varying_dispersion".

                    - "hurdle_<base>":

                        Two-part likelihoods for non-negative response variables with an excess probability 'p0' of exact zeros. They combine a point mass
                        'p0' at zero with a base distribution with support 'y > 0' for the remaining mass '1 - p0'. The fixed effects 'F(X)' and random
                        effects 'Zb' enter only through the base component: 'exp(F(X) + Zb)' is its mean or scale parameter, not the unconditional
                        response mean, which is E(y) = (1 - p0) * base_mean. The structural-zero probability 'p0' is estimated jointly with the base auxiliary parameters. Currently supported bases:
                        "hurdle_gamma", "hurdle_lognormal", and the extreme-value bases "hurdle_gpd", "hurdle_egpd_power",
                        "hurdle_egpd_power_mixture", "hurdle_egpd_beta", "hurdle_egpd_power_beta". For all these bases, the "zero_inflated" prefix is
                        accepted as an alias, e.g. "zero_inflated_gamma" maps to "hurdle_gamma". See "zero_inflated_<base>" under count
                        responses for the corresponding count-data family.

                    - "hurdle_regression_<base>":

                        As "hurdle_<base>", but the structural-zero probability is modeled as a logistic regression on the covariates instead of as a
                        constant (e.g. "hurdle_regression_gamma", "hurdle_regression_lognormal", "hurdle_regression_gpd", "hurdle_regression_egpd_power",
                        "hurdle_regression_egpd_power_mixture", "hurdle_regression_egpd_beta", "hurdle_regression_egpd_power_beta"). The zero probability
                        is then pi_i = 1 / (1 + exp(-x_i'alpha)), modeled through a second fixed-effects-only predictor that reuses the same design matrix
                        X as the response model (the response predictor carries the random effects, the zero predictor does not). The estimated zero-model
                        coefficients alpha are returned alongside the response-model coefficients, with the suffix "_zero".

                    - "hurdle_gamma_varying_shape", "hurdle_regression_gamma_varying_shape":

                        As "hurdle_gamma" and "hurdle_regression_gamma", but with the observation-specific gamma shape of "gamma_varying_shape".
                        For "hurdle_regression_gamma_varying_shape" there are three predictors: the response mean, the structural-zero logit
                        (coefficients with the suffix "_zero"), and log(shape).

                    - "zero_censored_power_transformed_normal":

                        Likelihood of a censored and power-transformed normal variable for modeling data
                        with a point mass at 0 and a continuous distribution for y > 0.
                        The model used is Y = max(0,X)^lambda, X ~ N(mu, sigma^2), where mu = F(X) + Zb,
                        and sigma and lambda are (auxiliary) parameters that are estimated.
                        For more details on this model, see Sigrist et al. (2012, AOAS) "A dynamic nonstationary spatio-temporal model for short term prediction of precipitation"

                    - "zero_censored_power_transformed_normal_heteroscedastic":

                        As "zero_censored_power_transformed_normal", but the standard deviation sigma of the latent normal variable varies
                        across observations: log(sigma) = F_2(X) is related to fixed effects only (covariates and / or the GPBoost tree-boosting
                        algorithm; no random effects / GPs for sigma), while mu = F(X) + Zb is related to both fixed and random effects.
                        lambda is then the only (auxiliary) parameter that is estimated.

                    - "zero_censored_shifted_gamma":

                        Zero-censored shifted gamma likelihood for modeling data with a point mass at 0 and a continuous
                        distribution for y > 0. The model used is Y = max(Z - xi, 0), where Z follows a gamma distribution
                        with mean mu = exp(F(X) + Zb) and shape k. The shape k and shift xi are (auxiliary) parameters that
                        are estimated. This is the version of "zero_one_censored_shifted_gamma" (Sigrist and Stahel, 2011)
                        without the upper censoring at 1

                    - "zero_censored_shifted_gamma_varying_shape":

                        As "zero_censored_shifted_gamma", but the shape k varies across observations: log(k) = F_s(X) is
                        related to fixed effects only (linear predictor or GPBoost algorithm), while log(mu) = F(X) + Zb is related to both fixed and random effects.
                        The shift xi is then the only (auxiliary) parameter that is estimated. The estimated coefficients of
                        the log-shape model are returned alongside the mean-model coefficients (with the suffix "_shape")

                **Count response: y in {0, 1, 2, ...}**

                    - "poisson":

                        Poisson likelihood with a log link function

                    - "negative_binomial":

                        Negative binomial likelihood with a log link function (aka "nbinom2", "negative_binomial_2"). The variance is mu * (mu + r) / r, mu = mean, r = shape, with this parametrization

                    - "negative_binomial_1":

                        Negative binomial 1 (aka "nbinom1") likelihood with a log link function. The variance is mu * (1 + phi), mu = mean, phi = dispersion, with this parametrization

                    - "zero_inflated_<base>":

                        Two-part count likelihoods that combine a point mass 'p0' at zero with a count base distribution for the remaining mass '1 - p0'
                        (the base can itself generate additional zeros). As for the hurdle likelihoods, 'exp(F(X) + Zb)' is the mean of the (non-structural)
                        base component - not the unconditional response mean - so E(y) = (1 - p0) * base_mean, and 'p0' is estimated jointly with the base
                        auxiliary parameters. Currently supported bases: "zero_inflated_poisson", "zero_inflated_negative_binomial" (aux: shape; aka
                        "zero_inflated_nbinom2"), "zero_inflated_negative_binomial_1" (aux: dispersion; aka "zero_inflated_nbinom1").

                    - "zero_inflated_regression_<base>":

                        As "zero_inflated_<base>", but with the logistic structural-zero model described under "hurdle_regression_<base>" above:
                        "zero_inflated_regression_poisson", "zero_inflated_regression_negative_binomial", and
                        "zero_inflated_regression_negative_binomial_1".

                **Binary response: y in {0, 1}**

                    - "bernoulli_logit":

                        Bernoulli likelihood with a logit link function for binary classification. Aliases: "binary", "binary_logit"

                    - "bernoulli_probit":

                        Bernoulli likelihood with a probit link function for binary classification. Aliases: "binary_probit"

                **Proportion / fractional / bounded response: y in [0, 1]**

                    - "quasi_bernoulli_logit":

                        quasi-Bernoulli likelihood with a logit link function for y in [0,1]. Aliases: "quasi_binary", "quasi_binary_logit"

                    - "quasi_bernoulli_probit":

                        quasi-Bernoulli likelihood with a probit link function for y in [0,1]. Aliases: "quasi_binary_probit"

                    - "binomial_logit":

                        Binomial likelihood with a logit link function. The response variable 'y' needs to contain proportions of successes / trials, and the 'weights' parameter needs to contain the numbers of trials. Aliases: "binomial"

                    - "binomial_probit":

                        Binomial likelihood with a probit link function. The response variable 'y' needs to contain proportions of successes / trials, and the 'weights' parameter needs to contain the numbers of trials

                    - "beta_binomial":

                        Beta-binomial likelihood with a logit link function. The response variable 'y' needs to contain proportions of successes / trials, and the 'weights' parameter needs to contain the numbers of trials. Aliases: "betabinomial", "beta-binomial"

                    - "beta":

                        Beta likelihood with a logit link function (parametrization of Ferrari and Cribari-Neto, 2004). The response must lie strictly in (0,1)

                    - "zoctn":

                        Zero-one censored transformed normal likelihood for modeling data in [0,1] with point masses at 0 and 1
                        and a continuous distribution on (0,1). The model used is T ~ N(mu, sigma^2), W = max(min(T,1),0), and Y = g(W),
                        where g(x) = expit(a + b * logit(x)) for x in (0,1), mu = F(X) + Z_RE u, u denotes the random effects, Z_RE is their design matrix,
                        and sigma, a, and b are (auxiliary)
                        parameters that are estimated. For more details on this model, see Qiang and Sigrist (2026)

                    - "zero_one_censored_transformed_beta":

                        Zero-one censored transformed beta likelihood for modeling data in [0,1] with point masses at 0 and 1
                        and a continuous distribution on (0,1). If T follows a beta distribution with mean mu = expit(F(X) + Zb)
                        and precision phi, the observed response is obtained by applying the linear transformation Y = (1 + 2u) * T - u
                        and censoring the result to [0,1]. The precision phi and shift u are (auxiliary) parameters that are estimated.
                        For more details on this model, see Kosmidis and Zeileis (2025)

                    - "zero_one_censored_shifted_gamma":

                        Zero-one censored shifted gamma likelihood for modeling data in [0,1] with point masses at 0 and 1
                        and a continuous distribution on (0,1). The model used is Y = min(max(Z - xi, 0), 1), where Z follows a gamma
                        distribution with mean mu = exp(F(X) + Zb) and shape k. The shape k and shift xi are (auxiliary) parameters
                        that are estimated. For more details on this model, see Sigrist and Stahel (2011)

                **Notes**

                    - The first lines in the `likelihoods source file <https://github.com/fabsig/GPBoost/blob/master/include/GPBoost/likelihoods.h>`__ contain additional comments on the specific parametrizations used

                    - Other likelihoods can be implemented upon request
            
            group_data : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
                Either a vector or a matrix whose columns are categorical grouping variables. The elements are group
                levels defining grouped random effects. The number of columns corresponds to the number of grouped
                (intercept) random effects
            group_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for grouped random coefficients
            ind_effect_group_rand_coef : list, numpy 1-D array, pandas Series / one-column DataFrame with integer data or None, optional (default=None)
                Indices that indicate the corresponding categorical grouping variable (=columns) in 'group_data' for
                every covariate in 'group_rand_coef_data'. Counting starts at 1. The length of this index vector must
                equal the number of covariates in 'group_rand_coef_data'
                For instance, [1,1,2] means that the first two covariates (=first two columns) in 'group_rand_coef_data'
                have random coefficients corresponding to the first categorical grouping variable (=first column) in
                'group_data', and the third covariate (=third column) in 'group_rand_coef_data' has a random coefficient
                corresponding to the second grouping variable (=second column) in 'group_data'
            drop_intercept_group_rand_effect : list, numpy 1-D array, pandas Series / one-column DataFrame with bool data or None, optional (default=None)
                Indicates whether intercept random effects are dropped (only for random coefficients).
                If drop_intercept_group_rand_effect[k] is True, the intercept random effect number k is dropped / not included.
                Only random effects with random slopes can be dropped
            gp_coords : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Coordinates (= inputs / features) for defining Gaussian processes
            gp_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for Gaussian process random coefficients
            cov_function : string, optional (default="exponential")
                Covariance function for the Gaussian process. Available options:

                - "matern":

                    Matern covariance function with the smoothness specified by the 'cov_fct_shape' parameter
                    (using the parametrization of Rasmussen and Williams, 2006). For a half-integer smoothness
                    (0.5, 1.5, 2.5, 3.5, ...), the covariance is calculated in closed form. Other values require Bessel
                    functions, which are slower to evaluate.
                    This also holds for "matern_space_time" and "matern_ard"

                - "matern_estimate_shape":

                    Same as "matern" but the smoothness parameter is also estimated. The estimated smoothness is at
                    most 100, for which the covariance is practically the Gaussian one (this also holds for the
                    other covariance functions with an estimated smoothness)

                - "matern_space_time":

                    Spatio-temporal Matern covariance function with different range parameters for space and time.
                    Note that the first column in 'gp_coords' must correspond to the time dimension

                - "matern_space_time_estimate_shape":

                    Same as "matern_space_time" but the smoothness parameter is also estimated

                - "space_time_gneiting":

                    Spatio-temporal covariance function given in Eq. (16) of Gneiting (2002). 
                    Note that the first column in 'gp_coords' must correspond to the time dimension.
                    This covariance has seven parameters (in the following order: sigma2, a, c, alpha, nu, beta, delta) which are all estimated by default.
                    You can disable the estimation of some of these parameter using the 'estimate_cov_par_index' argument of the 'params' argument in either 
                    the 'fit' function of a 'gp_model' object or the 'set_optim_params' function prior to estimation.

                - "space_time_gneiting_powered_exponential":

                    Same as "space_time_gneiting", but with the powered exponential spatial correlation exp(-x^(2 * gamma)),
                    0 < gamma <= 1, in place of the Matern correlation: C(h, u) = sigma2 / psi(u)^(delta + beta * d / 2) *
                    exp(-x^(2 * gamma)) with x = c * |h| / psi(u)^(beta / 2), psi(u) = a * |u|^(2 * alpha) + 1, and the spatial
                    dimension d. gamma = 1/2 gives "space_time_gneiting" with nu = 1/2, and gamma = 1 a Gaussian spatial
                    correlation. The seven parameters are, in this order, sigma2, a, c, alpha, gamma, beta, delta.

                - "matern_ard":

                    Anisotropic Matern covariance function with Automatic Relevance Determination (ARD), i.e., with a
                    different range parameter for every coordinate dimension / column of 'gp_coords'

                - "matern_ard_estimate_shape":

                    Same as "matern_ard" but the smoothness parameter is also estimated

                - "exponential":

                    Exponential covariance function (using the parametrization of Diggle and Ribeiro, 2007)

                - "gaussian":

                    Gaussian, aka squared exponential, covariance function (using the parametrization of Diggle and Ribeiro, 2007)

                - "gaussian_ard":

                    Anisotropic Gaussian, aka squared exponential, covariance function with Automatic Relevance
                    Determination (ARD), i.e., with a different range parameter for every coordinate dimension /
                    column of 'gp_coords'

                - "powered_exponential":

                    Powered exponential covariance function with the exponent specified by 'cov_fct_shape' parameter
                    (using the parametrization of Diggle and Ribeiro, 2007)

                - "wendland":

                    Compactly supported Wendland covariance function (using the parametrization of Bevilacqua et al., 2019, AOS)

                - "linear": 
                
                    Linear covariance function. This corresponds to a Bayesian linear regression model with a Gaussian prior 
                    on the coefficients with a constant variance diagonal prior covariance, 
                    and the prior variance is estimated using empirical Bayes.

                - "hurst": 
                
                    Hurst covariance function cov(s, s') = (sigma2 / 2) * ( ||s||^(2H) + ||s'||^(2H) - ||s - s'||^(2H) ), 0 < H < 1.
                    For H = 0.5, this corresponds to Brownian motion in one dimension (-> see the 'estimate_cov_par_index' argument).
                    This is the covariance for cov_fct_order = 1 (default). For cov_fct_order = 2, the second-order Hurst covariance
                    cov(s, s') = sigma2 / (2 (2H - 1)) * ( ||s - s'||^(2H) - ||s||^(2H) - ||s'||^(2H) + 2H (s^T s') (||s||^(2H-2) + ||s'||^(2H-2)) ), 1 < H < 2,
                    is used. In one dimension and for s, s' >= 0, H = 1.5 corresponds to an integrated Wiener process. See 'cov_fct_order' for more details

                - "hurst_ard": 
                
                    Hurst covariance function with with Automatic Relevance Determination (ARD), 
                    i.e., with a different range parameter for every coordinate of ``gp_coords`` except 
                    for the first coordinate which has a range parameter of 1 due to identifiability with the marginal variance: 
                    cov(s, s') = (sigma2 / 2) * ( (s_1^2 + sum_{k=2}^d (s_k / l_k)^2)^H + (s'_1^2 + sum_{k=2}^d (s'_k / l_k)^2)^H - ((s_1 - s'_1)^2 + sum_{k=2}^d ((s_k - s'_k) / l_k)^2)^H ).
                    For cov_fct_order = 2, the second-order Hurst covariance (see "hurst") is applied to the scaled coordinates (s_1, s_2/l_2, ..., s_d/l_d)

                - "ar1_mf_<base>":

                    Two-level autoregressive multifidelity covariance defined by
                    f_H(x) = rho * f_L(x) + delta(x), where f_L and delta are independent Gaussian
                    processes using the same base covariance type but separate parameter vectors.
                    
                    For example, use "ar1_mf_matern", "ar1_mf_matern_ard", or "ar1_mf_matern_estimate_shape".

                    The last column of 'gp_coords' must be 0 for low fidelity or 1 for high fidelity.
                    All preceding columns are input coordinates for the GPs. 
                    
                    Covariance parameters are ordered as [low-fidelity base parameters, discrepancy base parameters, rho]. 
                    The two base blocks use the ordinary parameter ordering of <base>, and rho is unrestricted and can be negative.

                    Any supported base covariance except "wendland" can be used. Correlation tapering and
                    Gaussian-process random coefficients are currently not supported for this model.

            fidelity_specific_mean : bool, optional (default=True)
                For an ``ar1_mf_<base>`` covariance, fit independent low- and high-fidelity marginal means.
                Linear covariates are internally expanded into low- and high-fidelity coefficient blocks. In the
                GPBoost algorithm the fidelity indicator is automatically appended as a boosting feature to the
                training and validation Datasets, which can then not be used with models without a fidelity-specific
                mean. This argument is ignored for other covariance functions. Set it to False for the legacy shared
                mean.

            cov_fct_shape : float, optional (default=0.)
                Shape parameter of the covariance function (e.g., smoothness parameter for Matern and Wendland covariance).
                This parameter is irrelevant for some covariance functions such as the exponential or Gaussian
            cov_fct_order : integer, optional (default=1)
                Order m of the "hurst" and "hurst_ard" covariance functions (also when used as base covariance in
                "ar1_mf_hurst" and "ar1_mf_hurst_ard"). Currently, the orders 1 (default) and 2 are supported.
                The Hurst exponent H of the order m satisfies m - 1 < H < m, and H = m - 0.5 is used as initial value.
                Order 1 is a fractional Brownian motion / field anchored at the origin (b(0) = 0), and order 2 is a
                second-order Hurst process / field anchored at the origin such that both the process and its gradient
                are zero there (b(0) = 0, grad b(0) = 0). The origin of the coordinates thus is a part of the model,
                and the coordinates are not centered internally. The order is not estimated. It can be chosen, e.g.,
                by comparing the marginal likelihoods or by cross-validation.

                    - Continuous-time RW1 prior: use cov_function = "hurst", cov_fct_order = 1, and fix H = 0.5.
                      This is a Brownian motion with b(0) = 0 and b'(t) = sqrt(q) W'(t), where W' denotes white noise and q = sigma2

                    - Continuous-time RW2 prior: use cov_function = "hurst", cov_fct_order = 2, and fix H = 1.5.
                      This is an integrated Wiener process with b(0) = b'(0) = 0 and b''(t) = sqrt(q) W'(t), where q = 3 * sigma2

                For these priors, use a one-dimensional time coordinate t >= 0 whose origin t = 0 is the desired anchor
                (shift the time points if necessary). H can be fixed using the 'init_cov_pars' and 'estimate_cov_par_index'
                parameters in the 'params' argument of the 'fit' function, see the example below.
                If the polynomial null space of the intrinsic model should not be penalized, include an intercept (RW1) or
                an intercept and a linear time trend (RW2) as fixed effects.
                Note that the order 2 model with H = 1.5 is the continuous-time RW2 prior evaluated at the time points and
                not the usual discrete intrinsic RW2 prior on a lattice: for equally spaced time points, adjacent second
                differences are correlated (correlation 1/4) whereas they are independent for the discrete RW2
            gp_approx : string, optional (default="none")
                Specifies the use of a large data approximation for Gaussian processes. Available options:

                    - "none":

                        No approximation

                    - "vecchia":

                        Vecchia approximation; see Sigrist (2022, JMLR) for more details.
                        For "matern_space_time", "matern_space_time_estimate_shape", "matern_ard", "gaussian_ard",
                        "matern_ard_estimate_shape", "space_time_gneiting", "space_time_gneiting_powered_exponential", and
                        "ar1_mf_<base>", neighbors are the points with the largest absolute correlations and are redetermined during
                        parameter estimation. For "space_time_gneiting", "space_time_gneiting_powered_exponential", and "ar1_mf_<base>",
                        gp_approx = "vecchia_euclidean" selects the nearest neighbors in Euclidean distance instead.

                    - "full_scale_vecchia": 
                    
                        Vecchia-inducing points full-scale (VIF) approximation; see Gyger, Furrer, and Sigrist (2026, JMLR) for more details.
                        gp_approx = "vif" is an alias. By default, the neighbors of the Vecchia part are the nearest points in
                        Euclidean distance, except for "matern_space_time", "matern_space_time_estimate_shape",
                        "matern_ard", "gaussian_ard", and "matern_ard_estimate_shape", for which they are the points with
                        the largest absolute correlations and are redetermined during parameter estimation.
                        gp_approx = "vif_correlation_based" selects the points with the largest absolute correlations of
                        the residual process, i.e., of the Gaussian process minus its predictive process approximation
                        given the inducing points, for all covariance functions. These neighbors are also redetermined
                        during parameter estimation. gp_approx = "vif_correlation_based" can be more accurate. For large data,
                        however, its neighbor searches can take much longer, since their time can grow quadratically with the
                        number of data points, depending on the covariance parameters and the inducing points.
                    
                    - "tapering":

                        The covariance function is multiplied by a compactly supported Wendland correlation function

                    - "fitc":

                        Fully Independent Training Conditional approximation aka modified predictive process
                        approximation

                    - "full_scale_tapering":

                        Full-scale approximation combining an inducing point / predictive process approximation with
                        tapering on the residual process; see Gyger, Furrer, and Sigrist (2026, JUQ) for more details

                    - "vecchia_latent":

                        Similar as "vecchia" but a Vecchia approximation is applied to the latent Gaussian process 
                        for likelihood == "gaussian". For likelihood != "gaussian", "vecchia" and "vecchia_latent" are equivalent

            num_parallel_threads : integer, optional (default=None)
                The number of parallel threads for OMP. If num_parallel_threads=None, the default number of threads
                of the session is used, see get_default_num_threads(). Initially, this is the number of physical
                performance cores. On CPUs whose cores have different speeds (e.g., the performance and
                efficiency cores of recent Intel CPUs or Apple silicon), the fastest cores are counted, and
                hyperthreads are counted only once, since slow threads can slow down an entire model. The next
                fastest cores are added if the fastest ones alone would leave only a single thread. On Linux, a CPU
                bandwidth limit of a control group (e.g., of a container) is respected as well. The number of
                threads that OpenMP is configured to use is kept if the environment variable OMP_NUM_THREADS is set,
                which takes precedence over both the topology of the CPU and the limit of the control group but
                remains limited by the OpenMP runtime itself (e.g. by the limit of the contention group,
                OMP_THREAD_LIMIT),
                or if the cores of the CPU cannot be determined. For ordinary use, leave num_parallel_threads unspecified to use this
                default. The default of the session can be changed with tune_num_threads(), which benchmarks different
                numbers of threads, or with set_default_num_threads(). Setting
                num_parallel_threads=1 disables the OpenMP parallelization of the model and
                can substantially increase the runtime. A single thread should be chosen deliberately, e.g.,
                to distribute the resources among concurrent model fits or for a specific test; it is not
                required for correctness or reproducibility. In the GPBoost algorithm, a number of threads
                that is specified only for the GPModel or only for the tree-boosting (parameter num_threads)
                is used for both of them
            GPU_use : bool, optional (default=False). 
                If TRUE, GPU acceleration will be used if supported, see cuda_available().
            matrix_inversion_method : string, optional (default="default")
                Method used for inverting covariance matrices. Available options:

                    - "default":

                        Iterative methods where possible, otherwise Cholesky factorization. Cholesky factorization is also used
                        for likelihood = "gaussian_heteroscedastic_fixed_and_random"
                    
                    - "cholesky":

                        Cholesky factorization

                    - "iterative":

                        Iterative methods: A combination of the conjugate gradient, Lanczos algorithm, and other methods.

                        This is currently only supported for the following cases:

                        - grouped random effects with more than one level 
                        
                        - likelihood != "gaussian" and gp_approx == "vecchia" (non-Gaussian likelihoods with a Vecchia-Laplace approximation)

                        - likelihood != "gaussian" and gp_approx == "full_scale_vecchia" (non-Gaussian likelihoods with a VIF approximation)

                        - likelihood == "gaussian" and gp_approx == "full_scale_tapering" (Gaussian likelihood with a full-scale tapering approximation)

            weights : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
                Sample weights. For a Gaussian likelihood, the error variance ("nugget") for observation ``i`` is
                divided by ``weights[i]``. For non-Gaussian likelihoods, the conditional log-likelihood
                contribution of observation ``i`` is multiplied by ``weights[i]``. Note that a Gaussian likelihood
                is calculated via the Laplace approximation when ``gp_approx = "vecchia_latent"``, when
                ``likelihood = "gaussian_latent"``, and when grouped random effects are combined with a
                Vecchia-approximated Gaussian process. In these cases, the weights act as for a non-Gaussian
                likelihood.
            additional_likelihood_data : numpy array, pandas DataFrame / Series, 1-D list or None, optional (default=None)
                Observation-level data that some likelihoods require in addition to the response variable ``y``
                (one row per data point). Currently, this is only used by the joint Tweedie likelihoods
                ("tweedie_joint" and its variants), for which its first column contains the observed number of
                events (e.g., claims) N. N must be a non-negative integer that is 0 if and only if y is 0.
            likelihood_learning_rate : float, optional (default=1.)
                A learning rate for the likelihood for generalized Bayesian inference (only non-Gaussian likelihoods)
            cov_fct_taper_range : float, optional (default=1.)
                Range parameter of the Wendland covariance function and Wendland correlation taper function.
                We follow the notation of Bevilacqua et al. (2019, AOS)
            cov_fct_taper_shape : float, optional (default=0.)
                Shape (=smoothness) parameter of the Wendland covariance function and Wendland correlation taper function.
                We follow the notation of Bevilacqua et al. (2019, AOS)
            num_neighbors : integer, optional 
                Number of neighbors for the Vecchia approximation. Internal default values if None: 
                
                    - 20 for gp_approx = "vecchia"

                    - 30 for gp_approx = "full_scale_vecchia"
                
                Note: for prediction, the number of neighbors can
                be set through the 'num_neighbors_pred' parameter in the 'set_prediction_data' function. By default,
                num_neighbors_pred = 2 * num_neighbors. Further, the type of Vecchia approximation used for making
                predictions is set through the 'vecchia_pred_type' parameter in the 'set_prediction_data' function
            vecchia_ordering : string, optional (default="random")
                Ordering used in the Vecchia approximation. Available options:

                    - "none":

                        the default ordering in the data is used

                    - "random":

                        a random ordering

                    - "time": ordering accorrding to time (only for space-time models)

                    - "time_random_space": ordering according to time and randomly for all spatial points with the same time points (only for space-time models)

            ind_points_selection : string, optional (default="kmeans++")
                Specifies the method for choosing inducing points. Available options:

                    - "kmeans++":

                        The k-means++ algorithm

                    - "cover_tree":

                        The cover tree algorithm

                    - "random":

                        Random selection from data points

            num_ind_points : integer, optional
                Number of inducing points / knots for FITC, full_scale_tapering, and VIF approximations. Internal default values if None: 
                
                    - 500 for gp_approx = "FITC" and gp_approx = "full_scale_tapering" 

                    - 200 for gp_approx = "full_scale_vecchia"

            cover_tree_radius : float, optional (default=1.)
                The radius (= "spatial resolution") for the cover tree algorithm
            seed : integer, optional (default=0)
                The seed used for model creation (e.g., random ordering in Vecchia approximation) and for posterior and prior samples
            cluster_ids : list, numpy 1-D array, pandas Series / one-column DataFrame with numeric or string data or None, optional (default=None)
                The elements indicate independent realizations of  random effects / Gaussian processes
                (same values = same process realization)
            num_data : integer, optional (default=None) 
                The number of samples. This is only used for iid models. 
            likelihood_additional_param : float, optional (default=None)
                 Additional parameter for the 'likelihood' which cannot be estimated for this 'likelihood' (e.g., degrees of freedom for 'likelihood = "t_fix_df"'). 
                 This is not to be confused with any auxiliary parameters that can be estimated and 
                 accessed through the function'get_aux_pars' after estimation.
                 Note that this 'likelihood_additional_param' parameter is irrelevant for many likelihoods.
                 If 'likelihood_additional_param = None', the following default and mandatory-value rules apply:

                    - df = 2 for 'likelihood = "t_fix_df"'

                    - No default is used for likelihood = "asymmetric_laplace"; a quantile strictly between 0 and 1 is required.

                    - No default is used for the Tweedie likelihoods with a fixed power ('tweedie_fixed_p' and the other '_fixed_p' variants); the power must be supplied explicitly.

            free_raw_data : bool, optional (default=False)
                If True, the data (groups, coordinates, covariate data for random coefficients, cluster IDs, weights,
                and additional likelihood data) is freed in Python after initialization
            model_file : string or None, optional (default=None)
                Path to the model file.
            model_dict : dict or None, optional (default=None)
                Dict with model file
            vecchia_approx : bool or None, discontinued (default=None)
                This is discontinued. Use gp_approx = "none" instead
            vecchia_pred_type : string, optional (default=None)
                The type of Vecchia approximation used for making predictions.
                This is discontinued here. Use the function 'set_prediction_data' to specify this
            num_neighbors_pred : integer or None, optional (default=None)
                The number of neighbors for making predictions.
                This is discontinued here. Use the function 'set_prediction_data' to specify this

        Example
        -------
        >>> # Grouped random effects model
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> # Gaussian process model
        >>> gp_model = gpb.GPModel(gp_coords=coords, cov_function="matern", cov_fct_shape=1.5, likelihood="gaussian")
        >>> # Continuous-time RW2 prior for a time series anchored at t = 0, i.e., b(0) = b'(0) = 0
        >>> time = np.linspace(0, 1, 100)
        >>> y = np.sin(2 * np.pi * time) + np.random.normal(scale=0.2, size=100)
        >>> X = np.column_stack((np.ones(100), time))  # unpenalized intercept and linear trend
        >>> gp_model = gpb.GPModel(gp_coords=time, cov_function="hurst", cov_fct_order=2, likelihood="gaussian")
        >>> # The covariance parameters are (error variance, GP variance, H), and H = 1.5 is not estimated
        >>> gp_model.fit(y=y, X=X, params={"init_cov_pars": np.array([0.1, 1., 1.5]),
        ...                                "estimate_cov_par_index": np.array([1, 1, 0])})
        >>> gp_model.summary()
        """

        if vecchia_approx is not None:
            raise GPBoostError("The argument 'vecchia_approx' is discontinued. "
                               "Use the argument 'gp_approx' instead")
        if vecchia_pred_type is not None:
            raise GPBoostError("The argument 'vecchia_pred_type' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        if num_neighbors_pred is not None:
            raise GPBoostError("The argument 'num_neighbors_pred' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        # Initialize variables with default values
        self.handle = ctypes.c_void_p()
        self.likelihood_additional_param = -999 # default value is set in C++
        self.num_data = None
        self.num_group_re = 0
        self.num_group_rand_coef = 0
        self.num_cov_pars = 0
        self.num_gp = 0
        self.dim_coords = 2
        self.num_gp_rand_coef = 0
        self.has_covariates = False
        self.has_offset = False
        self.num_covariates = 0
        self.num_covariates_original = 0
        self.num_coef = 0
        self.group_data = None
        self.nb_groups = None
        self.group_rand_coef_data = None
        self.ind_effect_group_rand_coef = None
        self.drop_intercept_group_rand_effect = None
        self.gp_coords = None
        self.gp_coords_pred = None
        self.gp_rand_coef_data = None
        self.cov_function = "matern"
        self.is_ar1_multifidelity = False
        self.fidelity_specific_mean = False
        self.cov_fct_shape = 1.5
        self.cov_fct_order = 1
        self.gp_approx = "none"
        self.num_parallel_threads = -1
        self.GPU_use=False
        self.cov_fct_taper_range = 1.
        self.cov_fct_taper_shape = 1.
        self.num_neighbors = -1
        self.vecchia_ordering = "random"
        self.vecchia_pred_type = None
        self.num_neighbors_pred = -1
        self.cg_delta_conv_pred = -1
        self.cg_convergence_criterion_pred = None  # default: inherit the rule used for the parameter estimation
        self.cg_rel_tol_pred = -1.
        self.cg_abs_tol_pred = -1.
        self.nsim_var_pred = -1
        self.rank_pred_approx_matrix_lanczos = -1
        self.ind_points_selection = "kmeans++"
        self.num_ind_points = -1
        self.cover_tree_radius = 1.
        self.matrix_inversion_method = "default"
        self.has_weights = False
        self.weights = None
        self.additional_likelihood_data = None
        self.likelihood_learning_rate = 1.
        self.seed = 0
        self.cluster_ids = None
        self.cluster_ids_map_to_int = None
        # Labels given as 'cluster_ids_pred' to 'set_prediction_data', encoded anew when the conditioning data
        #   is replaced
        self.cluster_ids_pred = None
        self.free_raw_data = False
        self.cov_par_names = []
        self.re_comp_names = []
        self.coef_names = None
        self.num_data_pred = 0
        self.prediction_data_is_set = False
        self.model_has_been_loaded_from_saved_file = False
        self.used_in_gpboost_algorithm = False
        self.y_loaded_from_file = None
        self.cov_pars_loaded_from_file = None
        self.X_loaded_from_file = None
        self.model_fitted = False
        # True if the data has been replaced with 'set_conditioning_data' since the parameters have been estimated
        self.conditioning_data_has_been_set = False
        self.current_neg_log_likelihood_loaded_from_file = None
        self.params = {"maxit": -999, # default value is set in C++
                       "delta_rel_conv": -999., # default value is set in C++
                       "init_coef": None,
                       "lr_coef": -999., # default value is set in C++
                       "lr_cov": -999., # default value is set in C++
                       "use_nesterov_acc": True,
                       "acc_rate_coef": -999., # default value is set in C++
                       "acc_rate_cov": -999., # default value is set in C++
                       "nesterov_schedule_version": -999, # default value is set in C++
                       "momentum_offset": -999, # default value is set in C++
                       "trace": False,
                       "convergence_criterion": "default", # default value is set in C++
                       "cg_max_num_it": -999, # default value is set in C++
                       "cg_max_num_it_tridiag": -999, # default value is set in C++
                       "cg_delta_conv": -999., # default value is set in C++
                       "cg_convergence_criterion": "absolute",
                       "cg_rel_tol": -999.,
                       "cg_abs_tol": -999.,
                       "cg_multi_rhs_convergence": "average",
                       "num_rand_vec_trace": -999, # default value is set in C++
                       "reuse_rand_vec_trace": True,
                       "seed_rand_vec_trace": 1,
                       "fitc_piv_chol_preconditioner_rank": -999, # default value is set in C++
                       "estimate_aux_pars": True,
                       "init_coef_aux_pars_from_iid_model": True,
                       "estimate_cov_par_index": np.array([-1], dtype=np.int32),
                       "m_lbfgs": -999, # default value is set in C++
                       "max_num_restarts_lbfgs": -999, # default value is set in C++
                       "cold_restart_lbfgs": True,
                       "reset_modes_line_search_lbfgs": False,
                       "delta_conv_mode_finding": -999. # default value is set in C++
                       }
        self.num_sets_re = 1
        self.num_sets_fe = 1
        # Suffixes of the coefficient names of the additional fixed-effects-only predictors (blocks 2, 3, ...),
        # in the order of the location parameter blocks. Length = num_sets_fe - 1
        self.extra_fe_block_suffixes = []
        self.iid_model = False

        if (model_file is not None) or (model_dict is not None):
            if model_file is not None:
                with open(model_file, "r") as f:
                    model_dict = json.load(f)
            # Set feature data overwriting arguments for constructor
            if model_dict.get("group_data") is not None:
                group_data = np.array(model_dict.get("group_data"))
            if model_dict.get("nb_groups") is not None:
                self.nb_groups = np.array(model_dict.get("nb_groups"))
            if model_dict.get("group_rand_coef_data") is not None:
                group_rand_coef_data = np.array(model_dict.get("group_rand_coef_data"))
            if model_dict.get("ind_effect_group_rand_coef") is not None:
                ind_effect_group_rand_coef = np.array(model_dict.get("ind_effect_group_rand_coef"))
            if model_dict.get("drop_intercept_group_rand_effect") is not None:
                drop_intercept_group_rand_effect = np.array(model_dict.get("drop_intercept_group_rand_effect"))
            if model_dict.get("gp_coords") is not None:
                gp_coords = np.array(model_dict.get("gp_coords"))
            if model_dict.get("gp_rand_coef_data") is not None:
                gp_rand_coef_data = np.array(model_dict.get("gp_rand_coef_data"))
            cov_function = model_dict.get("cov_function")
            fidelity_specific_mean = bool(model_dict.get("fidelity_specific_mean", False))
            cov_fct_shape = model_dict.get("cov_fct_shape")
            cov_fct_order = model_dict.get("cov_fct_order", 1)
            gp_approx = model_dict.get("gp_approx")
            cov_fct_taper_range = model_dict.get("cov_fct_taper_range")
            cov_fct_taper_shape = model_dict.get("cov_fct_taper_shape")
            num_neighbors = model_dict.get("num_neighbors")
            vecchia_ordering = model_dict.get("vecchia_ordering")
            num_ind_points = model_dict.get("num_ind_points")
            cover_tree_radius = model_dict.get("cover_tree_radius")
            ind_points_selection = model_dict.get("ind_points_selection")
            seed = model_dict.get("seed")
            num_parallel_threads = model_dict.get("num_parallel_threads")
            GPU_use = model_dict.get("GPU_use")
            if model_dict.get("cluster_ids") is not None:
                cluster_ids = np.array(model_dict.get("cluster_ids"))
            likelihood = model_dict.get("likelihood")
            if likelihood in ("zero_inflated_gamma", "zero-inflated-gamma"):
                # A saved model always contains the canonical likelihood name, so this name identifies a model that
                # was saved with GPBoost <= 1.7.0. There, the predictor was the mean of the entire response,
                # E(y) = exp(eta), whereas the predictor of "hurdle_gamma" is the mean of the positive part,
                # E(y | y > 0) = exp(eta). The two differ by the factor 1 - p0, so loading such a model under the
                # current parameterization would change its predictions
                raise ValueError("The model was saved with the likelihood 'zero_inflated_gamma' of GPBoost <= 1.7.0, "
                                 "whose predictor was the mean of the entire response, E(y) = exp(eta). This "
                                 "likelihood is now called 'hurdle_gamma' and its predictor is the mean of the "
                                 "positive part, E(y | y > 0) = exp(eta). The model can therefore not be loaded "
                                 "unchanged. Either refit it, or convert it by adding -log(1 - p0) to the predictor "
                                 "(e.g., to the intercept coefficient or to the offset) and setting the likelihood "
                                 "to 'hurdle_gamma' in the saved file")
            if likelihood == "gaussian_heteroscedastic":
                # Up to and including the models saved with num_sets_re = 2, "gaussian_heteroscedastic" denoted the
                # likelihood whose variance predictor contains both fixed and random effects. That model is now called
                # "gaussian_heteroscedastic_fixed_and_random", and "gaussian_heteroscedastic" has a variance predictor
                # with fixed effects only (num_sets_re = 1)
                num_sets_re_saved = model_dict.get("num_sets_re")
                if num_sets_re_saved is None or num_sets_re_saved > 1:
                    likelihood = "gaussian_heteroscedastic_fixed_and_random"
            likelihood_additional_param = model_dict.get("likelihood_additional_param")
            matrix_inversion_method = model_dict.get("matrix_inversion_method")
            if model_dict.get("weights") is not None:
                weights = np.array(model_dict.get("weights"))
            if model_dict.get("additional_likelihood_data") is not None:
                additional_likelihood_data = np.array(model_dict.get("additional_likelihood_data"))
            likelihood_learning_rate = model_dict.get("likelihood_learning_rate")
            # Set additionally required data
            self.model_has_been_loaded_from_saved_file = True
            if model_dict.get("cov_pars") is not None:
                self.cov_pars_loaded_from_file = np.array(model_dict.get("cov_pars"))
            if model_dict.get("y") is not None:
                self.y_loaded_from_file = np.array(model_dict.get("y"))
            if model_dict.get("num_sets_re") is None:
                self.num_sets_re = 1 # for backwards compatibility
            else:
                self.num_sets_re = model_dict.get("num_sets_re")
            if model_dict.get("num_sets_fe") is None:
                self.num_sets_fe = 1 # for backwards compatibility
            else:
                self.num_sets_fe = model_dict.get("num_sets_fe")
            self.has_covariates = model_dict.get("has_covariates")
            if model_dict.get("has_covariates"):
                # Note: the coefficients are restored via params['init_coef'] in the pseudo call to 'fit'
                #   below and are then kept in C++ (they are read from there by 'get_coef')
                self.num_covariates = model_dict.get("num_covariates")
                self.num_covariates_original = model_dict.get("num_covariates_original", self.num_covariates)
                self.num_coef = model_dict.get("num_coef")
                if self.num_coef != self.num_covariates * self.num_sets_fe:
                    raise ValueError("incorrect 'num_coef'")
                if model_dict.get("X") is not None:
                    self.X_loaded_from_file = np.array(model_dict.get("X"))
                    _, X_names = _format_check_data(data=self.X_loaded_from_file, get_variable_names=True, data_name="X",
                                                    check_data_type=True,
                                                    convert_to_type=np.float64)
                    self.coef_names = []
                    for ii in range(self.num_covariates):
                        if X_names is None:
                            self.coef_names.append("Covariate_" + str(ii + 1))
                        else:
                            self.coef_names.append(X_names[ii])
                    # The suffixes of the additional predictors are appended below, once the likelihood is known
            self.model_fitted = model_dict.get("model_fitted")
            if self.model_fitted:
                self.current_neg_log_likelihood_loaded_from_file = model_dict.get("current_neg_log_likelihood")
            self.has_offset = model_dict.get("has_offset")

        if group_data is None and gp_coords is None:
            if num_data is None:
                raise ValueError("Both group_data and gp_coords are None. Provide at least one of them or provide 'num_data' if you want an iid model ")
            else:
                # -999 is the reserved group label used by C++ to identify an explicitly requested iid model
                group_data = np.full((num_data, 1), -999)
                self.iid_model = True
        if likelihood == "gaussian_heteroscedastic_fixed_and_random":
            self.num_sets_re = 2
            self.num_sets_fe = 2
            self.extra_fe_block_suffixes = ["_scale"]
        elif likelihood in ("gaussian_heteroscedastic", "zero_censored_power_transformed_normal_heteroscedastic"):
            # A second fixed-effects-only predictor: the log-error variance for "gaussian_heteroscedastic" and
            # the log standard deviation of the latent normal variable for the zero-censored power-transformed normal
            self.num_sets_fe = 2
            self.extra_fe_block_suffixes = ["_scale"]
        elif likelihood == "hurdle_regression_gamma_varying_shape":
            # Three predictors: the response mean (with random effects), the structural-zero logit, and log(shape)
            self.num_sets_fe = 3
            self.extra_fe_block_suffixes = ["_zero", "_shape"]
        elif likelihood.startswith("hurdle_regression_") or likelihood.startswith("zero_inflated_regression_"):
            self.num_sets_fe = 2
            self.extra_fe_block_suffixes = ["_zero"]
        elif likelihood in ("gamma_varying_shape", "hurdle_gamma_varying_shape", "zero_censored_shifted_gamma_varying_shape"):
            # A second fixed-effects-only predictor for log(shape)
            self.num_sets_fe = 2
            self.extra_fe_block_suffixes = ["_shape"]
        elif likelihood.startswith("tweedie_varying_dispersion") or likelihood.startswith("tweedie_joint_varying_dispersion"):
            # A second fixed-effects-only predictor for log(dispersion)
            self.num_sets_fe = 2
            self.extra_fe_block_suffixes = ["_dispersion"]
        if (self.model_has_been_loaded_from_saved_file and self.has_covariates
                and len(self.extra_fe_block_suffixes) > 0 and self.coef_names is not None):
            # The coefficient names of a loaded model were set to the base names above, before the likelihood was known
            self.coef_names = self._append_extra_fe_block_suffixes(self.coef_names)
        self.cov_par_names = []

        self.matrix_inversion_method = matrix_inversion_method
        self.seed = seed
        if num_parallel_threads is not None:
            if num_parallel_threads > 0:
                self.num_parallel_threads = num_parallel_threads
        if GPU_use is None:
          self.GPU_use = False
        else: 
          self.GPU_use = GPU_use
        self.likelihood_additional_param = likelihood_additional_param
        # Define default NULL values for calling C function
        group_data_c = None # ctypes.c_void_p()
        group_rand_coef_data_c = None
        ind_effect_group_rand_coef_c = None
        drop_intercept_group_rand_effect_c = None
        gp_coords_c = None
        gp_rand_coef_data_c = None
        cluster_ids_c = None
        weights_c = None
        additional_likelihood_data_c = None
        num_additional_likelihood_data = 0
        # Set data for grouped random effects
        if group_data is not None:
            group_data, group_data_names = _format_check_data(data=group_data, get_variable_names=True,
                                                              data_name="group_data", check_data_type=False,
                                                              convert_to_type=None)
            # Note: group_data is saved here in its original format and is only converted to string before
            #   sending it to C++
            self.num_group_re = group_data.shape[1]
            self.num_data = group_data.shape[0]
            self.group_data = deepcopy(group_data)
            if group_data_names is None:
                for ig in range(self.num_group_re):
                    self.cov_par_names.append('Group_' + str(ig + 1))
                    self.re_comp_names.append('Group_' + str(ig + 1))
            else:
                self.cov_par_names.extend(group_data_names)
                self.re_comp_names.extend(group_data_names)
            group_data_c = _group_data_to_c_str(group_data)
            self.nb_groups = _num_groups(group_data)
            # Set data for grouped random coefficients
            if group_rand_coef_data is not None:
                group_rand_coef_data, group_rand_coef_data_names = _format_check_data(data=group_rand_coef_data,
                                                                                      get_variable_names=True,
                                                                                      data_name="group_rand_coef_data",
                                                                                      check_data_type=True,
                                                                                      convert_to_type=np.float64)
                self.group_rand_coef_data = deepcopy(group_rand_coef_data)
                if self.group_rand_coef_data.shape[0] != self.num_data:
                    raise ValueError("Incorrect number of data points in 'group_rand_coef_data'")
                self.num_group_rand_coef = self.group_rand_coef_data.shape[1]
                if ind_effect_group_rand_coef is None:
                    raise ValueError("Indices of grouped random effects ('ind_effect_group_rand_coef') for "
                                     "random slopes in group_rand_coef_data not provided")
                ind_effect_group_rand_coef = _format_check_1D_data(ind_effect_group_rand_coef,
                                                                   data_name="ind_effect_group_rand_coef",
                                                                   check_data_type=True, check_must_be_int=True,
                                                                   convert_to_type=np.dtype(np.int32))
                self.ind_effect_group_rand_coef = deepcopy(ind_effect_group_rand_coef)
                if self.ind_effect_group_rand_coef.shape[0] != self.num_group_rand_coef:
                    raise ValueError("Number of random coefficients in 'group_rand_coef_data' does not match number "
                                     "in 'ind_effect_group_rand_coef'")
                if drop_intercept_group_rand_effect is not None:
                    drop_intercept_group_rand_effect = _format_check_1D_data(drop_intercept_group_rand_effect,
                                                                             data_name="drop_intercept_group_rand_effect",
                                                                             check_data_type=False,
                                                                             check_must_be_int=False,
                                                                             convert_to_type=np.dtype(bool))
                    if drop_intercept_group_rand_effect.shape[0] != self.num_group_re:
                        raise ValueError(
                            "Length of 'drop_intercept_group_rand_effect' does not match number of random effects")
                self.drop_intercept_group_rand_effect = deepcopy(drop_intercept_group_rand_effect)
                counter_re = np.zeros(self.num_group_re, dtype=int)
                for ii in range(self.num_group_rand_coef):
                    if group_rand_coef_data_names is None:
                        new_name = self.cov_par_names[self.ind_effect_group_rand_coef[ii] - 1] + "_rand_coef_nb_" \
                                   + str(int(counter_re[self.ind_effect_group_rand_coef[ii] - 1] + 1))
                        counter_re[self.ind_effect_group_rand_coef[ii] - 1] = counter_re[
                                                                                  self.ind_effect_group_rand_coef[
                                                                                      ii] - 1] + 1
                    else:
                        new_name = self.cov_par_names[self.ind_effect_group_rand_coef[ii] - 1] + "_rand_coef_" + \
                                   group_rand_coef_data_names[ii]
                    self.cov_par_names.append(new_name)
                    self.re_comp_names.append(new_name)
                if self.drop_intercept_group_rand_effect is not None:
                    if self.drop_intercept_group_rand_effect.sum() > 0:
                        # Delete in reverse order such that the indices of the remaining entries do not change
                        for i in np.arange(self.num_group_re - 1, -1, -1):
                            if self.drop_intercept_group_rand_effect[i]:
                                del self.cov_par_names[i]
                                del self.re_comp_names[i]
                group_rand_coef_data_c, _, _ = c_float_array(self.group_rand_coef_data.flatten(order='F'))
                ind_effect_group_rand_coef_c = self.ind_effect_group_rand_coef.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_int32))
                if self.drop_intercept_group_rand_effect is not None:
                    drop_intercept_group_rand_effect = self.drop_intercept_group_rand_effect.astype(np.int32)
                    drop_intercept_group_rand_effect_c = drop_intercept_group_rand_effect.ctypes.data_as(
                        ctypes.POINTER(ctypes.c_int32))
        # Set data for Gaussian process
        if gp_coords is not None:
            if self.num_group_re > 0 and gp_approx == "vecchia":
                gp_approx = "vecchia_latent"
            gp_coords, names_not_used = _format_check_data(data=gp_coords, get_variable_names=False,
                                                           data_name="gp_coords", check_data_type=True,
                                                           convert_to_type=np.float64)
            self.gp_coords = deepcopy(gp_coords)
            if self.num_data is None:
                self.num_data = self.gp_coords.shape[0]
            else:
                if self.gp_coords.shape[0] != self.num_data:
                    raise ValueError("Incorrect number of data points in gp_coords")
            self.num_gp = 1
            self.dim_coords = gp_coords.shape[1]
            self.cov_function = cov_function
            self.is_ar1_multifidelity = self.cov_function.startswith("ar1_mf_")
            self.fidelity_specific_mean = self.is_ar1_multifidelity and bool(fidelity_specific_mean)
            self.cov_fct_shape = cov_fct_shape
            if isinstance(cov_fct_order, bool) or not isinstance(cov_fct_order, (int, float, np.integer, np.floating)) or \
                    not float(cov_fct_order).is_integer():
                raise ValueError("'cov_fct_order' must be an integer")
            self.cov_fct_order = int(cov_fct_order)
            self.gp_approx = gp_approx
            self.cov_fct_taper_range = cov_fct_taper_range
            self.cov_fct_taper_shape = cov_fct_taper_shape
            self.vecchia_approx = vecchia_approx
            self.vecchia_ordering = vecchia_ordering
            if num_neighbors is not None:
                if num_neighbors > 0:
                    self.num_neighbors = num_neighbors
            self.ind_points_selection = ind_points_selection
            if num_ind_points is not None:
                if num_ind_points > 0:
                    self.num_ind_points = num_ind_points
            self.cover_tree_radius = cover_tree_radius
            if self.cov_function.startswith("ar1_mf_"):
                if self.dim_coords < 2:
                    raise ValueError("AR1 multifidelity covariance functions require at least one input coordinate and a fidelity indicator in the last column")
                if not np.all(np.isin(self.gp_coords[:, -1], (0., 1.))):
                    raise ValueError("The last column of gp_coords must contain only 0 (low fidelity) and 1 (high fidelity) for AR1 multifidelity covariance functions")
                base_cov_function = self.cov_function[len("ar1_mf_"):]
                if base_cov_function == "wendland":
                    raise ValueError("The Wendland covariance is not supported as a base covariance for AR1 multifidelity models")
                dim_spatial = self.dim_coords - 1
                if base_cov_function == "space_time_gneiting":
                    base_names = ["sigma2", "a", "c", "alpha", "nu", "beta", "delta"]
                elif base_cov_function == "space_time_gneiting_powered_exponential":
                    base_names = ["sigma2", "a", "c", "alpha", "gamma", "beta", "delta"]
                elif base_cov_function in ("matern_space_time", "exponential_space_time",
                                           "matern_estimate_shape"):
                    base_names = ["GP_var", "GP_range_time", "GP_range_space"] if "space_time" in base_cov_function \
                        else ["GP_var", "GP_range", "GP_smoothness"]
                elif base_cov_function == "matern_space_time_estimate_shape":
                    base_names = ["GP_var", "GP_range_time", "GP_range_space", "GP_smoothness"]
                elif base_cov_function in ("matern_ard", "gaussian_ard", "exponential_ard"):
                    base_names = ["GP_var"] + ["GP_range_" + str(i + 1) for i in range(dim_spatial)]
                elif base_cov_function == "matern_ard_estimate_shape":
                    base_names = ["GP_var"] + ["GP_range_" + str(i + 1) for i in range(dim_spatial)] + ["GP_smoothness"]
                elif base_cov_function == "linear":
                    base_names = ["GP_var"]
                elif base_cov_function in ("hurst", "hurst_ard"):
                    base_names = ["GP_var", "H"]
                    if base_cov_function == "hurst_ard":
                        base_names += ["GP_range_" + str(i + 1) for i in range(1, dim_spatial)]
                else:
                    base_names = ["GP_var", "GP_range"]
                self.cov_par_names.extend(
                    ["low_" + name for name in base_names] +
                    ["discrepancy_" + name for name in base_names] +
                    ["rho"]
                )
            elif self.cov_function == "space_time_gneiting":
                self.cov_par_names.extend(["sigma2", "a", "c", "alpha", "nu", "beta", "delta"])
            elif self.cov_function == "space_time_gneiting_powered_exponential":
                self.cov_par_names.extend(["sigma2", "a", "c", "alpha", "gamma", "beta", "delta"])
            elif self.cov_function == "matern_space_time" or self.cov_function == "exponential_space_time":
                self.cov_par_names.extend(["GP_var", "GP_range_time", "GP_range_space"])
            elif self.cov_function == "matern_space_time_estimate_shape":
                self.cov_par_names.extend(["GP_var", "GP_range_time", "GP_range_space", "GP_smoothness"])
            elif self.cov_function == "matern_ard" or self.cov_function == "gaussian_ard" or \
                    self.cov_function == "exponential_ard":
                self.cov_par_names.extend(["GP_var"] + ["GP_range_" + str(i+1) for i in range(0,self.dim_coords)])
            elif self.cov_function == "wendland" or self.cov_function == "linear" or self.cov_function == "linear_no_woodbury":
                self.cov_par_names.extend(["GP_var"])
            elif self.cov_function == "matern_estimate_shape":
                self.cov_par_names.extend(["GP_var", "GP_range", "GP_smoothness"])
            elif self.cov_function == "matern_ard_estimate_shape":
                self.cov_par_names.extend(["GP_var"] + ["GP_range_" + str(i+1) for i in range(0,self.dim_coords)] + ["GP_smoothness"])
            elif self.cov_function == "hurst" or self.cov_function == "hurst_ard":
                self.cov_par_names.extend(["GP_var", "H"])
                if self.cov_function == "hurst_ard":
                    self.cov_par_names.extend(["GP_range_" + str(i+1) for i in range(1,self.dim_coords)])
            else:
                self.cov_par_names.extend(["GP_var", "GP_range"])
            self.re_comp_names.append("GP")
            gp_coords_c, _, _ = c_float_array(self.gp_coords.flatten(order='F'))
            # Set data for GP random coefficients
            if gp_rand_coef_data is not None:
                if self.cov_function.startswith("ar1_mf_"):
                    raise ValueError("AR1 multifidelity covariance functions are not supported for random coefficient Gaussian processes")
                gp_rand_coef_data, gp_rand_coef_data_names = _format_check_data(data=gp_rand_coef_data,
                                                                                get_variable_names=True,
                                                                                data_name="gp_rand_coef_data",
                                                                                check_data_type=True,
                                                                                convert_to_type=np.float64)
                self.gp_rand_coef_data = deepcopy(gp_rand_coef_data)
                if self.gp_rand_coef_data.shape[0] != self.num_data:
                    raise ValueError("Incorrect number of data points in gp_rand_coef_data")
                self.num_gp_rand_coef = self.gp_rand_coef_data.shape[1]
                gp_rand_coef_data_c, _, _ = c_float_array(self.gp_rand_coef_data.flatten(order='F'))
                if self.cov_function in ("space_time_gneiting", "space_time_gneiting_powered_exponential"):
                    raise ValueError("The '%s' covariance function does currently not support random coefficients" % self.cov_function)
                # The covariance parameters of a random coefficient GP have the name of the random
                #   coefficient followed by the same suffixes as the ones of the corresponding intercept GP
                if self.cov_function == "matern_space_time" or self.cov_function == "exponential_space_time":
                    par_name_suffixes = ["_var", "_range_time", "_range_space"]
                elif self.cov_function == "matern_space_time_estimate_shape":
                    par_name_suffixes = ["_var", "_range_time", "_range_space", "_smoothness"]
                elif (self.cov_function == "matern_ard" or self.cov_function == "gaussian_ard" or
                      self.cov_function == "exponential_ard"):
                    par_name_suffixes = ["_var"] + ["_range_" + str(i + 1) for i in range(0, self.dim_coords)]
                elif self.cov_function == "wendland" or self.cov_function == "linear" or self.cov_function == "linear_no_woodbury":
                    par_name_suffixes = ["_var"]
                elif self.cov_function == "matern_estimate_shape":
                    par_name_suffixes = ["_var", "_range", "_smoothness"]
                elif self.cov_function == "matern_ard_estimate_shape":
                    par_name_suffixes = (["_var"] + ["_range_" + str(i + 1) for i in range(0, self.dim_coords)] +
                                         ["_smoothness"])
                elif self.cov_function == "hurst" or self.cov_function == "hurst_ard":
                    par_name_suffixes = ["_var", "_H"]
                    if self.cov_function == "hurst_ard":
                        par_name_suffixes = (par_name_suffixes +
                                             ["_range_" + str(i + 1) for i in range(1, self.dim_coords)])
                else:
                    par_name_suffixes = ["_var", "_range"]
                for ii in range(self.num_gp_rand_coef):
                    if gp_rand_coef_data_names is None:
                        rand_coef_name = "GP_rand_coef_nb_" + str(ii + 1)
                    else:
                        rand_coef_name = "GP_rand_coef_" + gp_rand_coef_data_names[ii]
                    self.cov_par_names.extend([rand_coef_name + suffix for suffix in par_name_suffixes])
                    self.re_comp_names.append(rand_coef_name)
        if self.num_sets_re == 2:
            self.cov_par_names = self.cov_par_names + [name + "_scale" for name in self.cov_par_names] 
            self.re_comp_names = self.re_comp_names + [name + "_scale" for name in self.re_comp_names]        
        if likelihood == "gaussian" and gp_approx != "vecchia_latent":
            self.cov_par_names = ["Error_var"] + self.cov_par_names
        # Set IDs for independent processes (cluster_ids)
        if cluster_ids is not None:
            cluster_ids = _format_check_1D_data(cluster_ids, data_name="cluster_ids", check_data_type=False,
                                                check_must_be_int=False, convert_to_type=None)
            self.cluster_ids = deepcopy(cluster_ids)
            if self.cluster_ids.shape[0] != self.num_data:
                raise ValueError("Incorrect number of data points in 'cluster_ids'")
            cluster_ids, self.cluster_ids_map_to_int = _cluster_ids_to_int(cluster_ids)
            cluster_ids_c = cluster_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        # Set weights
        if weights is not None:
            weights = _format_check_1D_data(weights, data_name="weights", check_data_type=True, 
                                            check_must_be_int=False, convert_to_type=np.float64)
            if weights.shape[0] != self.num_data:
                raise ValueError("Incorrect number of data points in 'weights'")
            self.weights = deepcopy(weights)
            self.has_weights = True
            weights_c = self.weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        # Set additional likelihood data (one row per data point, passed column-major)
        if additional_likelihood_data is not None:
            additional_likelihood_data = _format_check_data(additional_likelihood_data, data_name="additional_likelihood_data",
                                                            convert_to_type=np.float64)[0]
            if additional_likelihood_data.shape[0] != self.num_data:
                raise ValueError("Incorrect number of data points in 'additional_likelihood_data'")
            self.additional_likelihood_data = np.asfortranarray(deepcopy(additional_likelihood_data))
            num_additional_likelihood_data = self.additional_likelihood_data.shape[1]
            additional_likelihood_data_c = self.additional_likelihood_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.likelihood_learning_rate = likelihood_learning_rate

        self.__determine_num_cov_pars(likelihood=likelihood)
        if self.likelihood_additional_param is None:
            likelihood_additional_param_c = -999. # internal default values are used
        else:
            likelihood_additional_param_c = self.likelihood_additional_param

        cov_c    = c_str(self.cov_function)
        gp_c     = c_str(self.gp_approx)
        ord_c    = c_str(self.vecchia_ordering)
        ips_c    = c_str(self.ind_points_selection)
        lik_c    = c_str(likelihood)
        mim_c    = c_str(self.matrix_inversion_method)

        _safe_call(_LIB.GPB_CreateREModel(
            ctypes.c_int(self.num_data),
            cluster_ids_c,
            group_data_c,
            ctypes.c_int(self.num_group_re),
            group_rand_coef_data_c,
            ind_effect_group_rand_coef_c,
            ctypes.c_int(self.num_group_rand_coef),
            drop_intercept_group_rand_effect_c,
            ctypes.c_int(self.num_gp),
            gp_coords_c,
            ctypes.c_int(self.dim_coords),
            gp_rand_coef_data_c,
            ctypes.c_int(self.num_gp_rand_coef),
            cov_c,
            ctypes.c_double(self.cov_fct_shape),
            ctypes.c_int(self.cov_fct_order),
            gp_c,
            ctypes.c_double(self.cov_fct_taper_range),
            ctypes.c_double(self.cov_fct_taper_shape),
            ctypes.c_int(self.num_neighbors),
            ord_c,
            ctypes.c_int(self.num_ind_points),
            ctypes.c_double(self.cover_tree_radius),
            ips_c,
            lik_c,
            ctypes.c_double(likelihood_additional_param_c),
            mim_c,
            ctypes.c_int(self.seed),
            ctypes.c_int(self.num_parallel_threads),
            ctypes.c_bool(self.GPU_use),
            ctypes.c_bool(self.has_weights),
            weights_c,
            ctypes.c_double(self.likelihood_learning_rate),
            ctypes.c_int(num_additional_likelihood_data),
            additional_likelihood_data_c,
            ctypes.byref(self.handle)))

        # Should we free raw data?
        self.free_raw_data = free_raw_data
        if free_raw_data:
            self.group_data = None
            self.group_rand_coef_data = None
            self.gp_coords = None
            self.gp_rand_coef_data = None
            self.cluster_ids = None
            self.weights = None
            self.additional_likelihood_data = None

        if self.model_has_been_loaded_from_saved_file:
            # a copy, so that the dictionary of the caller is not changed
            params = dict(model_dict["params"])
            if params['init_cov_pars'] is not None:
                params['init_cov_pars'] = np.array(params['init_cov_pars'])
            if params['init_aux_pars'] is not None:
                params['init_aux_pars'] = np.array(params['init_aux_pars'])
            if params['init_coef'] is not None:
                params['init_coef'] = np.array(params['init_coef'])
            # Before the internal default-value sentinel was changed to -999, any non-positive value of
            #   these parameters was a request for the internal default (the former default was -1), so a
            #   saved model can contain -1, another negative number, or 0, all of which are rejected now
            for param_name, sentinel in (("delta_rel_conv", -999.), ("lr_cov", -999.),
                                         ("fitc_piv_chol_preconditioner_rank", -999), ("m_lbfgs", -999),
                                         ("delta_conv_mode_finding", -999.)):
                param_value = params.get(param_name)
                if param_value is not None and param_value <= 0:
                    params[param_name] = sentinel
            # pseudo call to fit to save things in C++
            maxit_saved = params['maxit']
            params['maxit'] = 0
            offset = None
            if self.has_offset:
                offset=np.array(model_dict.get("offset"))
            if self.has_covariates:
                X_loaded = self.X_loaded_from_file
                if self.fidelity_specific_mean and X_loaded.shape[1] == 2 * self.num_covariates_original:
                    p = self.num_covariates_original
                    X_loaded = X_loaded[:, :p] + X_loaded[:, p:]
                self.fit(y=self.y_loaded_from_file, X=X_loaded, params=params, offset=offset)
            else:
                self.fit(y=self.y_loaded_from_file, params=params, offset=offset)
            # The call to 'fit' above has reset this, see the end of 'fit'
            self.model_has_been_loaded_from_saved_file = True
            # Later fits use the saved maximal number of iterations and not the 0 of the call to 'fit' above
            self.set_optim_params(params={"maxit": maxit_saved})
            # The parameters have not been estimated with the saved data if it has been replaced with
            #   'set_conditioning_data'. The call to 'fit' above has reset this
            if model_dict.get("conditioning_data_has_been_set"):
                _safe_call(_LIB.GPB_SetConditioningDataHasBeenSet(self.handle))
                self.conditioning_data_has_been_set = True

    def __determine_num_cov_pars(self, likelihood):
        if self.cov_function.startswith("ar1_mf_"):
            base_cov_function = self.cov_function[len("ar1_mf_"):]
            dim_spatial = self.dim_coords - 1
            if base_cov_function in ("space_time_gneiting", "space_time_gneiting_powered_exponential"):
                num_par_base = 7
            elif base_cov_function in ("matern_space_time", "exponential_space_time",
                                       "matern_estimate_shape"):
                num_par_base = 3
            elif base_cov_function in ("matern_ard", "gaussian_ard", "exponential_ard",
                                       "hurst_ard"):
                num_par_base = 1 + dim_spatial
            elif base_cov_function == "matern_ard_estimate_shape":
                num_par_base = 2 + dim_spatial
            elif base_cov_function == "matern_space_time_estimate_shape":
                num_par_base = 4
            elif base_cov_function == "linear":
                num_par_base = 1
            else:
                num_par_base = 2
            num_par_per_GP = 2 * num_par_base + 1
        elif self.cov_function in ("space_time_gneiting", "space_time_gneiting_powered_exponential"):
            num_par_per_GP = 7
        elif self.cov_function == "matern_space_time" or self.cov_function == "exponential_space_time" or \
            self.cov_function == "matern_estimate_shape":
            num_par_per_GP = 3
        elif self.cov_function == "matern_ard" or self.cov_function == "gaussian_ard" or \
                self.cov_function == "exponential_ard" or self.cov_function == "hurst_ard":
            num_par_per_GP = 1 + self.dim_coords
        elif self.cov_function == "matern_ard_estimate_shape":
            num_par_per_GP = 2 + self.dim_coords
        elif self.cov_function == "matern_space_time_estimate_shape":
            num_par_per_GP = 4
        elif self.cov_function == "wendland" or self.cov_function == "linear" or self.cov_function == "linear_no_woodbury":
            num_par_per_GP = 1
        else:
            num_par_per_GP = 2
        self.num_cov_pars = self.num_group_re + self.num_group_rand_coef + \
                            num_par_per_GP * (self.num_gp + self.num_gp_rand_coef)
        if self.drop_intercept_group_rand_effect is not None:
            self.num_cov_pars = self.num_cov_pars - self.drop_intercept_group_rand_effect.sum()
        if likelihood == "gaussian" and self.gp_approx != "vecchia_latent":
            self.num_cov_pars = self.num_cov_pars + 1
        if self.num_sets_re > 1:
            self.num_cov_pars = self.num_cov_pars * self.num_sets_re

    def __update_params(self, params):
        if params is not None:
            if not isinstance(params, dict):
                raise ValueError("params needs to be a dict")
            if 'piv_chol_rank' in params:
                raise GPBoostError("The argument 'piv_chol_rank' is discontinued. Use the argument 'fitc_piv_chol_preconditioner_rank' instead ")
            if 'std_dev' in params:
                raise GPBoostError("GPModel: The argument 'std_dev' is discontinued. Standard errors are calculated directly in the 'summary()' and 'get_cov_pars()' & 'get_coef()' functions. See the 'std_err' argument of these functions ")
            if ("init_coef_aux_pars_from_iid_model" in params and
                    not isinstance(params["init_coef_aux_pars_from_iid_model"], (bool, np.bool_))):
                raise ValueError("params['init_coef_aux_pars_from_iid_model'] needs to be a bool")
            for param in params:
                if param == "init_cov_pars":
                    if params[param] is not None:
                        params[param] = _format_check_1D_data(params[param], data_name="params['init_cov_pars']",
                                                              check_data_type=True, check_must_be_int=False,
                                                              convert_to_type=np.float64)
                        if params[param].shape[0] != self.num_cov_pars:
                            raise ValueError("params['init_cov_pars'] does not contain the correct number "
                                             "of parameters")
                if param == "init_coef":
                    if params[param] is not None:
                        params[param] = _format_check_1D_data(params[param], data_name="params['init_coef']",
                                                              check_data_type=True, check_must_be_int=False,
                                                              convert_to_type=np.float64)
                        if self.num_covariates is None or self.num_covariates == 0:
                            # 'init_coef' contains one coefficient per covariate and per fixed effects predictor
                            num_coef = params["init_coef"].shape[0]
                            if num_coef % self.num_sets_fe != 0:
                                raise ValueError("params['init_coef'] does not contain a multiple of the number "
                                                 "of fixed effects predictors (" + str(self.num_sets_fe) + ")")
                            self.num_covariates = num_coef // self.num_sets_fe
                            self.num_coef = num_coef
                        if params["init_coef"].shape[0] != self.num_coef:
                            raise ValueError("params['init_coef'] does not contain the correct number of parameters")
                if param == "init_aux_pars":
                    if params[param] is not None:
                        params[param] = _format_check_1D_data(params[param], data_name="params['init_aux_pars']",
                                                              check_data_type=True, check_must_be_int=False,
                                                              convert_to_type=np.float64)
                        if params[param].shape[0] != self._get_num_aux_pars():
                            raise ValueError("params['init_aux_pars'] does not contain the correct number "
                                             "of parameters")
                if param in self.params:
                    if param == "estimate_cov_par_index":
                        params["estimate_cov_par_index"] = _format_check_1D_data(params["estimate_cov_par_index"],
                                                                        data_name="estimate_cov_par_index",
                                                                        check_data_type=True, check_must_be_int=True,
                                                                        convert_to_type=np.dtype(np.int32))
                        if params["estimate_cov_par_index"][0] >= 0 and params["estimate_cov_par_index"].shape[0] != self.num_cov_pars:
                            raise ValueError(f"params['estimate_cov_par_index'] is not equal to the number of covariance parameters ({self.num_cov_pars})")
                        self.params["estimate_cov_par_index"] = deepcopy(params["estimate_cov_par_index"])                        
                    else:
                        self.params[param] = params[param]
                elif param not in ["optimizer_cov", "optimizer_coef", "cg_preconditioner_type",
                                   "init_cov_pars", "init_aux_pars"]:
                    raise ValueError("Unknown parameter: %s" % param)
        for param, allowed_values in (("cg_convergence_criterion", ("absolute", "relative")),
                                      ("cg_multi_rhs_convergence", ("average", "max", "per_rhs"))):
            if self.params[param] is not None and self.params[param] not in allowed_values:
                raise ValueError("params['%s'] must be one of %s, found '%s'"
                                 % (param, ", ".join(allowed_values), self.params[param]))

    def __update_cov_par_names(self, likelihood):
        self.__determine_num_cov_pars(likelihood)
        if likelihood != "gaussian" and "Error_var" in self.cov_par_names:
            self.cov_par_names.remove("Error_var")
        if likelihood == "gaussian" and self.gp_approx != "vecchia_latent" and "Error_var" not in self.cov_par_names:
            self.cov_par_names.insert(0, "Error_var")

    def __del__(self):
        try:
            if self.handle is not None:
                _safe_call(_LIB.GPB_REModelFree(self.handle))
        except AttributeError:
            pass

    def _expand_fidelity_specific_covariates(self, X, fidelity, names=None, context="GPModel"):
        fidelity = np.asarray(fidelity).reshape(-1)
        if fidelity.shape[0] != X.shape[0]:
            raise ValueError("{}: number of fidelity indicators does not match covariate rows".format(context))
        if not np.all(np.isin(fidelity, (0., 1.))):
            raise ValueError("{}: the fidelity indicator must contain only 0 and 1".format(context))
        X_expanded = np.column_stack((X * (1. - fidelity[:, None]), X * fidelity[:, None]))
        if names is None:
            names = ["Covariate_{}".format(i + 1) for i in range(X.shape[1])]
        expanded_names = [str(name) + "_low" for name in names] + [str(name) + "_high" for name in names]
        return X_expanded, expanded_names

    def fit(self, y, X=None, params=None, offset=None, fixed_effects=None):
        """Fit / estimate a GPModel by maximizing the marginal likelihood

        Parameters
        ----------
        y : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Response variable data
        X : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for the fixed effects linear regression term (if there is one)
        params : dict or None, optional (default=None)
            Parameters for the estimation / optimization

                - trace : bool, optional (default = False)
                    If True, information on the progress of the parameter optimization is printed.                
                - init_cov_pars : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for covariance parameters of Gaussian process and random effects (can be None).
                    The order is the same as the order of the parameters in the summary function: first is the error
                    variance (only for "gaussian" likelihood), next follow the variances of the grouped random effects
                    (if there are any, in the order provided in 'group_data'), and then follow the marginal variance
                    and the range of the Gaussian process. If there are multiple Gaussian processes, then the variances
                    and ranges follow alternatingly. If 'init_cov_pars = None', an internatl choice is used that depends
                    on the likelihood and the random effects type and covariance function. If you select the option
                    'trace = True' in the 'params' argument, you will see the first initial covariance parameters
                    in iteration 0.
                - init_coef : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for the regression coefficients (if there are any, can be None)
                - init_aux_pars : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for additional parameters for non-Gaussian likelihoods
                    (e.g., shape parameter of a gamma or negative binomial likelihood) (can be None).
                - init_coef_aux_pars_from_iid_model : bool, optional (default = True)
                    If True, regression coefficients and auxiliary parameters are initialized from an iid model
                    (only for models with a linear regression term).
                    This option is ignored if init_coef is provided. If init_aux_pars is provided but init_coef
                    is not, only regression coefficients are initialized from an iid model.
                - estimate_cov_par_index : list, numpy 1-D array, pandas Series / one-column DataFrame with integer data or None, optional (default = -1) 
                    This allows for disabling the estimation of some (or all) covariance parameters.
                    If estimate_cov_par_index = -1, all covariance parameters are estimated.
                    If estimate_cov_par_index != -1, this should be a vector with length equal to the number of covariance parameters, 
                    and estimate_cov_par_index[i] should be of bool type indicating whether parameter number i is estimated or not. 
                    For instance, "estimate_cov_par_index": [1,1,0] means that the first two covariance parameters are estimated and the last one not. 
                    Parameters that are not estimated are kept at their initial values (see 'init_cov_pars').
                    They are treated as known constants when calculating the standard errors of the estimated parameters,
                    and their own standard errors are NaN.
                - estimate_aux_pars : bool, (default = True)
                    If True, any additional parameters for non-Gaussian likelihoods are also estimated
                    (e.g., shape parameter of a gamma or negative binomial likelihood).
                - optimizer_cov : string, optional (default = "lbfgs")
                    Optimizer used for estimating covariance parameters.
                    Options: "lbfgs", "gradient_descent", "fisher_scoring", "newton" ,"nelder_mead".
                    If there are additional auxiliary parameters for non-Gaussian likelihoods, 'optimizer_cov' is also used for those
                - optimizer_coef : string, optional (default = "wls" for Gaussian data and "lbfgs" for other likelihoods)
                    Optimizer used for estimating linear regression coefficients, if there are any
                    (for the GPBoost algorithm there are usually none).
                    Options: "gradient_descent", "lbfgs", "wls", "nelder_mead". Gradient descent steps are done simultaneously with
                    gradient descent steps for the covariance parameters. "wls" refers to doing coordinate descent
                    for the regression coefficients using weighted least squares.
                    If 'optimizer_cov' is set to "nelder_mead" or "lbfgs", 'optimizer_coef' is automatically also set to
                    the same value.
                - maxit : integer, optional (default = 1000)
                    Maximal number of iterations for optimization algorithm.
                    If maxit = -999, internal default values are used.
                - delta_rel_conv : double, optional (default = 1e-6 except for "nelder_mead" for which the default is 1e-8)
                    Convergence tolerance. The algorithm stops if the relative change in eiher the (approximate)
                    log-likelihood or the parameters is below this value. 
                    If delta_rel_conv = -999, internal default values are used.
                    Default = 1e-6 except for "nelder_mead" for which the default is 1e-8.
                - cg_max_num_it: integer, optional (default = 1000)
                    Maximal number of iterations for conjugate gradient algorithms.
                    If cg_max_num_it = -999, internal default values are used.
                - cg_max_num_it_tridiag: integer, optional (default = 1000)
                    Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm
                    for tridiagonalization.
                    If cg_max_num_it_tridiag = -999, internal default values are used.
                - cg_delta_conv: double, optional (default = 1e-2)
                    Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm
                    when being used for parameter estimation. This is the tolerance of the "absolute"
                    criterion only, the "relative" criterion is controlled by cg_rel_tol and cg_abs_tol.
                    If cg_delta_conv = -999, internal default values are used.
                - cg_convergence_criterion: string, optional (default = "absolute")
                    Stopping rule of conjugate gradient algorithms.

                        - "absolute" (= default): stop when ||r||_2 < cg_delta_conv

                        - "relative": stop when ||r||_2 <= max(cg_abs_tol, cg_rel_tol * ||b||_2), where b is the
                          right-hand side of the linear system. The cg_abs_tol floor makes this robust for
                          right-hand sides that are zero or very small
                - cg_rel_tol: double, optional (default = 1e-6)
                    Relative tolerance of the "relative" stopping rule.
                    If cg_rel_tol = -999, internal default values are used.
                - cg_abs_tol: double, optional (default = 1e-8)
                    Absolute tolerance floor of the "relative" stopping rule, which makes it robust for
                    right-hand sides that are zero or very small. This is independent of cg_delta_conv,
                    so that the two criteria can be varied separately.
                    If cg_abs_tol = -999, internal default values are used.
                - cg_multi_rhs_convergence: string, optional (default = "average")
                    How the stopping rule is aggregated over the columns of a linear system with several
                    right-hand sides, such as the stochastic Lanczos quadrature.
                    For cg_convergence_criterion = "relative", every right-hand side is normalized by its
                    own norm, i.e. q_j = ||r_j||_2 / max(cg_abs_tol, cg_rel_tol * ||b_j||_2):

                        - "average" (= default): stop when mean(q_j) <= 1

                        - "max": stop when max(q_j) <= 1

                        - "per_rhs": stop iterating on column j individually as soon as q_j <= 1

                    For cg_convergence_criterion = "absolute" there is no per-column normalization:

                        - "average" (= default): stop when mean(||r_j||_2) < cg_delta_conv. This is the
                          historic behavior

                        - "max": stop when ||r_j||_2 < cg_delta_conv for all j

                        - "per_rhs": stop iterating on column j as soon as ||r_j||_2 < cg_delta_conv
                - num_rand_vec_trace: integer, optional (default = 50)
                    Number of random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix.
                    If num_rand_vec_trace = -999, internal default values are used.
                - reuse_rand_vec_trace: boolean, optional (default = True)
                    If true, random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix
                    are sampled only once at the beginning of Newton's method for finding the mode in the Laplace
                    approximation and are then reused in later trace approximations. Otherwise they are sampled
                    every time a trace is calculated.
                - seed_rand_vec_trace: integer, optional (default = 1)
                    Seed number to generate random vectors (e.g., Rademacher).
                - cg_preconditioner_type: string, optional
                    Type of preconditioner used for conjugate gradient algorithms.

                        - Options for grouped random effects: 

                            - "ssor" (= default): SSOR preconditioner

                            - "incomplete_cholesky": zero fill-in incomplete Cholesky factorization
                        
                        - Options for likelihood != "gaussian" and gp_approx == "vecchia" or likelihood == "gaussian" and gp_approx == "vecchia_latent":

                            - "vadu" (= default): (B^T * (D^-1 + W) * B) as preconditioner for inverting (B^T * D^-1 * B + W), where B^T * D^-1 * B approx= Sigma^-1

                            - "fitc": modified predictive process preconditioner for inverting (B^-1 * D * B^-T + W^-1)
                            
                            - "pivoted_cholesky" (= default): (Lk * Lk^T + W^-1) as preconditioner for inverting (B^-1 * D * B^-T + W^-1), where Lk is a low-rank pivoted Cholesky approximation for Sigma and B^-1 * D * B^-T approx= Sigma

                            - "incomplete_cholesky": zero fill-in incomplete (reverse) Cholesky factorization of (B^T * D^-1 * B + W) using the sparsity pattern of B^T * D^-1 * B approx= Sigma^-1 

                        - Options for likelihood != "gaussian" and gp_approx == "full_scale_vecchia"

                            - "fitc" ( = default): FITC / modified predictive process preconditioner

                            - "vifdu": VIF with diagonal update preconditioner 
                        
                        - Options for likelihood == "gaussian" and gp_approx == "full_scale_tapering":

                            - "fitc" (= default): modified predictive process preconditioner

                            - "none": no preconditioner

                - fitc_piv_chol_preconditioner_rank: integer, optional 
                    Rank of the FITC and pivoted Cholesky decomposition preconditioners for iterative methods for Vecchia and VIF approximations (for full_scale_tapering, the same inducing points as in the approximation as used). If fitc_piv_chol_preconditioner_rank = -999, internal default values are used: 
                
                    - 200 for the FITC preconditioner 

                    - 50 for the pivoted Cholesky decomposition preconditioner
                
                - convergence_criterion : string, optional (default = "relative_change_in_log_likelihood", only relevant for "gradient_descent", "fisher_scoring", and "newton")
                    The convergence criterion used for terminating the optimization algorithm.
                    Options: "relative_change_in_log_likelihood" or "relative_change_in_parameters".
                    If convergence_criterion = "default", internal default values are used.
                - lr_cov : double, optional (default = 0.1 for "gradient_descent" and 1. otherwise, relevant for "gradient_descent", "fisher_scoring", "newton", and "lbfgs")
                    Initial learning rate for covariance parameters if a gradient-based optimization method is used.

                        - If lr_cov = -999, internal default values are used (0.1 for "gradient_descent" and 1. otherwise).

                        - If there are additional auxiliary parameters for non-Gaussian likelihoods, 'lr_cov' is also used for those.

                        - For "gradient_descent", "fisher_scoring", and "newton", this is the learning rate by which the search
                          direction is multiplied. It can be decreased, and increased again, during the optimization.

                        - For "lbfgs" and "lbfgs_linesearch_nocedal_wright", this is not a learning rate by which every update
                          is multiplied. It only determines the first trial step, which is the negative gradient divided by its
                          norm and multiplied by 'lr_cov', i.e., a step of length 'lr_cov'. The subsequent steps are determined
                          by the approximate Hessian of the L-BFGS algorithm and the line search. 'lr_cov' has no effect when
                          the approximate Hessian of a previous call is reused (see 'reuse_learning_rates_gp_model' of the
                          GPBoost algorithm).

                - lr_coef : double, optional (default = 0.1, only relevant for "gradient_descent", "fisher_scoring", and "newton")
                    Learning rate for fixed effect regression coefficients.
                    If lr_coef = -999, internal default values are used.
                - use_nesterov_acc : bool, optional (default = True, only relevant for "gradient_descent")
                    If True, Nesterov acceleration is used for gradient descent.
                - nesterov_schedule_version : integer, optional (default = 0, only relevant for "gradient_descent")
                    Selects the version of the Nesterov schedule (0 or 1).
                    If nesterov_schedule_version = -999, internal default values are used.
                - acc_rate_cov : double, optional (default = 0.5, only relevant for "gradient_descent")
                    Acceleration rate for covariance parameters for Nesterov acceleration.
                    If acc_rate_cov = -999, internal default values are used.
                - acc_rate_coef : double, optional (default = 0.5, only relevant for "gradient_descent")
                    Acceleration rate for regression coefficients (if there are any) for Nesterov acceleration.
                    If acc_rate_coef = -999, internal default values are used.
                - momentum_offset : integer, optional (default = 2, only relevant for "gradient_descent")
                    Number of iterations for which no momentum is applied in the beginning.
                    If momentum_offset = -999, internal default values are used.
                - m_lbfgs : integer, optional (default = 6)
                    Number of corrections to approximate the inverse Hessian matrix for the "lbfgs" optimizer.
                    If m_lbfgs = -999, internal default values are used.
                - cold_restart_lbfgs : bool, optional (default = True)
                    If True, restarts of the "lbfgs" optimizers are "cold" restarts: the regression coefficients,
                    the auxiliary parameters, and the modes of the Laplace approximations are reset to their initial
                    values and only the covariance parameters are kept. Such restarts can escape a local optimum in
                    which the optimizer is stuck. If False, "warm" restarts are done: the optimization simply continues
                    from the current parameters with a re-initialized approximate Hessian. Only relevant if
                    max_num_restarts_lbfgs > 0. Note that every cold restart is a full optimization with up to 'maxit'
                    iterations, and the number of iterations reported is the sum over all restarts.
                - max_num_restarts_lbfgs : integer, optional (default = 0)
                    Maximal number of restarts of the "lbfgs" optimizers after they have terminated. A restart continues
                    from the current parameters with a re-initialized approximate Hessian. What else is reset
                    depends on 'cold_restart_lbfgs'. Restarts are only done as long
                    as the negative log-likelihood still decreases by more than 'delta_rel_conv' and as long as the total
                    number of iterations is below 'maxit'. This can help when the line search of "lbfgs" fails and the
                    optimizer thus terminates prematurely without having converged (e.g., for the "asymmetric_laplace"
                    likelihood, whose approximate marginal likelihood is not smooth).
                    If max_num_restarts_lbfgs = -999, internal default values are used.
                - reset_modes_line_search_lbfgs : bool, optional (default = False)
                    If True, the mode finding of the Laplace approximation starts at the modes of the current parameters for every
                    trial point of the line search of the "lbfgs" optimizer, and not at the modes of the previous trial point. Only
                    relevant for non-Gaussian likelihoods and optimizer_cov = "lbfgs" or "lbfgs_linesearch_nocedal_wright".
                - delta_conv_mode_finding : double, optional (default = 1e-8)
                    Convergence tolerance in mode finding algorithm for Laplace approximation for non-Gaussian likelihoods.
                    The default is 1e-10 for the likelihood "gaussian_heteroscedastic_fixed_and_random".
                    If delta_conv_mode_finding = -999, internal default values are used.

        offset : numpy 1-D array or None, optional (default=None)
            Additional fixed effects contributions that are added to the linear predictor (= offset).
            The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
        fixed_effects : numpy 1-D array or None, optional (default=None)
            This is discontinued. Use the renamed equivalent argument 'offset' instead.

        Example
        -------
        >>> # Grouped random effects model
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> # Gaussian process model
        >>> gp_model = gpb.GPModel(gp_coords=X, cov_function="matern", cov_fct_shape=1.5, likelihood="gaussian")
        >>> gp_model.fit(y=y)
        """

        if fixed_effects is not None:
            raise GPBoostError("The argument 'fixed_effects' is discontinued. "
                               "Use the renamed equivalent argument 'offset' instead")
        if ((self.num_cov_pars == 1 and self._get_likelihood_name() == "gaussian" and self.gp_approx != "vecchia_latent") or
                (self.num_cov_pars == 0 and (self._get_likelihood_name() != "gaussian" or self.gp_approx == "vecchia_latent"))):
            raise ValueError("No random effects (grouped, spatial, etc.) have been defined")
        y = _format_check_1D_data(y, data_name="y", check_data_type=True, check_must_be_int=False,
                                  convert_to_type=np.float64)
        if y.shape[0] != self.num_data:
            raise ValueError("Incorrect number of data points in 'y'")
        y_c = y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        X_c = ctypes.c_void_p()
        offset_c = ctypes.c_void_p()

        # The offset of this fit replaces that of a previous fit
        self.has_offset = offset is not None
        if offset is not None:  ##TODO: maybe add support for pandas for offset (low prio)
            self._check_format_offset_data(offset)
            offset_c = offset.astype(np.float64)
            offset_c = offset_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        if X is not None:
            X, X_names = _format_check_data(data=X, get_variable_names=True, data_name="X", check_data_type=True,
                                            convert_to_type=np.float64)
            if X.shape[0] != self.num_data:
                raise ValueError("Incorrect number of data points in X")
            self.num_covariates_original = X.shape[1]
            if self.fidelity_specific_mean:
                if self.gp_coords is None:
                    raise ValueError("Fidelity-specific means require retained GP coordinates")
                X, X_names = self._expand_fidelity_specific_covariates(
                    X, self.gp_coords[:, -1], X_names, "fit.GPModel")
            self.has_covariates = True
            self.num_covariates = X.shape[1]
            self.num_coef = self.num_covariates * self.num_sets_fe
            X_c, _, _ = c_float_array(X.flatten(order='F'))
            self.coef_names = []
            for ii in range(self.num_covariates):
                self.coef_names.append("Covariate_" + str(ii + 1) if X_names is None else X_names[ii])
            self.coef_names = self._append_extra_fe_block_suffixes(self.coef_names)
        else:
            self.has_covariates = False
        # Set parameters for optimizer
        self.set_optim_params(params)
        # Do optimization
        if X is None:
            _safe_call(_LIB.GPB_OptimCovPar(
                self.handle,
                y_c,
                offset_c))
        else:
            _safe_call(_LIB.GPB_OptimLinRegrCoefCovPar(
                self.handle,
                y_c,
                X_c,
                ctypes.c_int(self.num_covariates),
                offset_c))
        if self.params["trace"]:
            num_it = self._get_num_optim_iter()
            print("Number of iterations until convergence: " + str(num_it))
        if self._get_num_optim_iter() > 0:
            self.model_fitted = True
        self.conditioning_data_has_been_set = False
        # The predictions and the log-likelihood of a model that has been loaded from a file are now those of this fit
        #   and no longer those of the saved model
        self.model_has_been_loaded_from_saved_file = False

        return self

    def _append_extra_fe_block_suffixes(self, base_names):
        """Append the coefficient names of the additional fixed-effects-only predictors to the base names."""
        coef_names = list(base_names)
        for block_suffix in self.extra_fe_block_suffixes:
            coef_names = coef_names + [name + block_suffix for name in base_names[:self.num_covariates]]
        return coef_names

    def neg_log_likelihood(self, cov_pars, y, fixed_effects=None, aux_pars=None):
        """Evaluate the negative log-likelihood. If there is a linear fixed effects predictor term, this needs to be
        calculated "manually" prior to calling this function (see example below)

        Parameters
        ----------
        cov_pars : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Covariance parameters of Gaussian process and random effects
        y : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Response variable data
        fixed_effects : numpy 1-D array or None, optional (default=None)
            A vector with fixed effects, e.g., containing a linear predictor.
            The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
        aux_pars : numpy array or pandas DataFrame, optional (default = None)
            Additional parameters for non-Gaussian likelihoods (e.g., shape parameter of a gamma or negative binomial likelihood) (can be None).
            They are the current values of the model afterwards (e.g., for predictions), but not initial values for a later estimation

        Returns
        -------
        result : the value of the negative log-likelihood

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> coef = [0, 0.1]
        >>> fixed_effects = X.dot(coef)
        >>> gp_model.neg_log_likelihood(y=y, cov_pars=[1.,1.], fixed_effects=fixed_effects)
        """
        if ((self.num_cov_pars == 1 and self._get_likelihood_name() == "gaussian" and self.gp_approx != "vecchia_latent") or
                (self.num_cov_pars == 0 and self._get_likelihood_name() != "gaussian")):
            raise ValueError("No random effects (grouped, spatial, etc.) have been defined")
        y = _format_check_1D_data(y, data_name="y", check_data_type=True, check_must_be_int=False,
                                  convert_to_type=np.float64)
        if y.shape[0] != self.num_data:
            raise ValueError("Incorrect number of data points in 'y'")
        y_c = y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cov_pars = _format_check_1D_data(cov_pars, data_name="cov_pars", check_data_type=True, check_must_be_int=False,
                                         convert_to_type=np.float64)
        if cov_pars.shape[0] != self.num_cov_pars:
            add_message = ""
            if self.gp_approx == "vecchia_latent" or self._get_likelihood_name() == "gaussian_latent":
                add_message = ". The error variance should be provided via the 'aux_pars' argument"
            raise ValueError("'cov_pars' does not contain the correct number of parameters" + add_message)
        cov_pars_c = cov_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        fixed_effects_c = ctypes.c_void_p()
        if fixed_effects is not None:
            if not isinstance(fixed_effects, np.ndarray):
                raise ValueError("'fixed_effects' needs to be a numpy.ndarray ")
            if len(fixed_effects.shape) != 1:
                raise ValueError("'fixed_effects' needs to be a vector / one-dimensional numpy.ndarray ")
            if fixed_effects.shape[0] != self.num_data * self.num_sets_fe:
                raise ValueError("Length of 'fixed_effects' is not correct ")
            fixed_effects_c = fixed_effects.astype(np.float64)
            fixed_effects_c = fixed_effects_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        aux_pars_c = ctypes.c_void_p()
        if aux_pars is not None:
            aux_pars = _format_check_1D_data(aux_pars, data_name="aux_pars", check_data_type=True,
                                             check_must_be_int=False, convert_to_type=np.float64)
            if aux_pars.shape[0] != self._get_num_aux_pars():
                raise ValueError("'aux_pars' does not contain the correct number of parameters")
            aux_pars_c = aux_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        negll = ctypes.c_double(0)
        _safe_call(_LIB.GPB_EvalNegLogLikelihood(
            self.handle,
            y_c,
            cov_pars_c,
            fixed_effects_c,
            aux_pars_c,
            ctypes.byref(negll)))

        return negll.value

    def set_optim_params(self, params):
        """Set parameters for estimation of the covariance parameters.

        Parameters
        ----------
         params : dict or None, optional (default=None)
            Parameters for the estimation / optimization

                - trace : bool, optional (default = False)
                    If True, information on the progress of the parameter optimization is printed.                
                - init_cov_pars : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for covariance parameters of Gaussian process and random effects (can be None).
                    The order is the same as the order of the parameters in the summary function: first is the error
                    variance (only for "gaussian" likelihood), next follow the variances of the grouped random effects
                    (if there are any, in the order provided in 'group_data'), and then follow the marginal variance
                    and the range of the Gaussian process. If there are multiple Gaussian processes, then the variances
                    and ranges follow alternatingly. If 'init_cov_pars = None', an internatl choice is used that depends
                    on the likelihood and the random effects type and covariance function. If you select the option
                    'trace = True' in the 'params' argument, you will see the first initial covariance parameters
                    in iteration 0.
                - init_coef : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for the regression coefficients (if there are any, can be None)
                - init_aux_pars : numpy array or pandas DataFrame, optional (default = None)
                    Initial values for additional parameters for non-Gaussian likelihoods
                    (e.g., shape parameter of a gamma or negative binomial likelihood) (can be None).
                - init_coef_aux_pars_from_iid_model : bool, optional (default = True)
                    If True, regression coefficients and auxiliary parameters are initialized from an iid model
                    (only for models with a linear regression term).
                    This option is ignored if init_coef is provided. If init_aux_pars is provided but init_coef
                    is not, only regression coefficients are initialized from an iid model.
                - estimate_cov_par_index : list, numpy 1-D array, pandas Series / one-column DataFrame with integer data or None, optional (default = -1) 
                    This allows for disabling the estimation of some (or all) covariance parameters.
                    If estimate_cov_par_index = -1, all covariance parameters are estimated.
                    If estimate_cov_par_index != -1, this should be a vector with length equal to the number of covariance parameters, 
                    and estimate_cov_par_index[i] should be of bool type indicating whether parameter number i is estimated or not. 
                    For instance, "estimate_cov_par_index": [1,1,0] means that the first two covariance parameters are estimated and the last one not. 
                    Parameters that are not estimated are kept at their initial values (see 'init_cov_pars').
                    They are treated as known constants when calculating the standard errors of the estimated parameters,
                    and their own standard errors are NaN.
                - estimate_aux_pars : bool, (default = True)
                    If True, any additional parameters for non-Gaussian likelihoods are also estimated
                    (e.g., shape parameter of a gamma or negative binomial likelihood).
                - optimizer_cov : string, optional (default = "lbfgs")
                    Optimizer used for estimating covariance parameters.
                    Options: "lbfgs", "gradient_descent", "fisher_scoring", "newton" ,"nelder_mead".
                    If there are additional auxiliary parameters for non-Gaussian likelihoods, 'optimizer_cov' is also used for those
                - optimizer_coef : string, optional (default = "wls" for Gaussian data and "lbfgs" for other likelihoods)
                    Optimizer used for estimating linear regression coefficients, if there are any
                    (for the GPBoost algorithm there are usually none).
                    Options: "gradient_descent", "lbfgs", "wls", "nelder_mead". Gradient descent steps are done simultaneously with
                    gradient descent steps for the covariance parameters. "wls" refers to doing coordinate descent
                    for the regression coefficients using weighted least squares.
                    If 'optimizer_cov' is set to "nelder_mead" or "lbfgs", 'optimizer_coef' is automatically also set to
                    the same value.
                - maxit : integer, optional (default = 1000)
                    Maximal number of iterations for optimization algorithm.
                    If maxit = -999, internal default values are used.
                - delta_rel_conv : double, optional (default = 1e-6 except for "nelder_mead" for which the default is 1e-8)
                    Convergence tolerance. The algorithm stops if the relative change in eiher the (approximate)
                    log-likelihood or the parameters is below this value. 
                    If delta_rel_conv = -999, internal default values are used.
                    Default = 1e-6 except for "nelder_mead" for which the default is 1e-8.
                - cg_max_num_it: integer, optional (default = 1000)
                    Maximal number of iterations for conjugate gradient algorithms.
                    If cg_max_num_it = -999, internal default values are used.
                - cg_max_num_it_tridiag: integer, optional (default = 1000)
                    Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm
                    for tridiagonalization.
                    If cg_max_num_it_tridiag = -999, internal default values are used.
                - cg_delta_conv: double, optional (default = 1e-2)
                    Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm
                    when being used for parameter estimation. This is the tolerance of the "absolute"
                    criterion only, the "relative" criterion is controlled by cg_rel_tol and cg_abs_tol.
                    If cg_delta_conv = -999, internal default values are used.
                - cg_convergence_criterion: string, optional (default = "absolute")
                    Stopping rule of conjugate gradient algorithms.

                        - "absolute" (= default): stop when ||r||_2 < cg_delta_conv

                        - "relative": stop when ||r||_2 <= max(cg_abs_tol, cg_rel_tol * ||b||_2), where b is the
                          right-hand side of the linear system. The cg_abs_tol floor makes this robust for
                          right-hand sides that are zero or very small
                - cg_rel_tol: double, optional (default = 1e-6)
                    Relative tolerance of the "relative" stopping rule.
                    If cg_rel_tol = -999, internal default values are used.
                - cg_abs_tol: double, optional (default = 1e-8)
                    Absolute tolerance floor of the "relative" stopping rule, which makes it robust for
                    right-hand sides that are zero or very small. This is independent of cg_delta_conv,
                    so that the two criteria can be varied separately.
                    If cg_abs_tol = -999, internal default values are used.
                - cg_multi_rhs_convergence: string, optional (default = "average")
                    How the stopping rule is aggregated over the columns of a linear system with several
                    right-hand sides, such as the stochastic Lanczos quadrature.
                    For cg_convergence_criterion = "relative", every right-hand side is normalized by its
                    own norm, i.e. q_j = ||r_j||_2 / max(cg_abs_tol, cg_rel_tol * ||b_j||_2):

                        - "average" (= default): stop when mean(q_j) <= 1

                        - "max": stop when max(q_j) <= 1

                        - "per_rhs": stop iterating on column j individually as soon as q_j <= 1

                    For cg_convergence_criterion = "absolute" there is no per-column normalization:

                        - "average" (= default): stop when mean(||r_j||_2) < cg_delta_conv. This is the
                          historic behavior

                        - "max": stop when ||r_j||_2 < cg_delta_conv for all j

                        - "per_rhs": stop iterating on column j as soon as ||r_j||_2 < cg_delta_conv
                - num_rand_vec_trace: integer, optional (default = 50)
                    Number of random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix.
                    If num_rand_vec_trace = -999, internal default values are used.
                - reuse_rand_vec_trace: boolean, optional (default = True)
                    If true, random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix
                    are sampled only once at the beginning of Newton's method for finding the mode in the Laplace
                    approximation and are then reused in later trace approximations. Otherwise they are sampled
                    every time a trace is calculated.
                - seed_rand_vec_trace: integer, optional (default = 1)
                    Seed number to generate random vectors (e.g., Rademacher).
                - cg_preconditioner_type: string, optional
                    Type of preconditioner used for conjugate gradient algorithms.

                        - Options for grouped random effects: 

                            - "ssor" (= default): SSOR preconditioner

                            - "incomplete_cholesky": zero fill-in incomplete Cholesky factorization
                        
                        - Options for likelihood != "gaussian" and gp_approx == "vecchia" or likelihood == "gaussian" and gp_approx == "vecchia_latent":

                            - "vadu" (= default): (B^T * (D^-1 + W) * B) as preconditioner for inverting (B^T * D^-1 * B + W), where B^T * D^-1 * B approx= Sigma^-1

                            - "fitc": modified predictive process preconditioner for inverting (B^-1 * D * B^-T + W^-1)
                            
                            - "pivoted_cholesky" (= default): (Lk * Lk^T + W^-1) as preconditioner for inverting (B^-1 * D * B^-T + W^-1), where Lk is a low-rank pivoted Cholesky approximation for Sigma and B^-1 * D * B^-T approx= Sigma

                            - "incomplete_cholesky": zero fill-in incomplete (reverse) Cholesky factorization of (B^T * D^-1 * B + W) using the sparsity pattern of B^T * D^-1 * B approx= Sigma^-1 

                        - Options for likelihood != "gaussian" and gp_approx == "full_scale_vecchia"

                            - "fitc" ( = default): FITC / modified predictive process preconditioner

                            - "vifdu": VIF with diagonal update preconditioner 
                        
                        - Options for likelihood == "gaussian" and gp_approx == "full_scale_tapering":

                            - "fitc" (= default): modified predictive process preconditioner

                            - "none": no preconditioner

                - fitc_piv_chol_preconditioner_rank: integer, optional 
                    Rank of the FITC and pivoted Cholesky decomposition preconditioners for iterative methods for Vecchia and VIF approximations (for full_scale_tapering, the same inducing points as in the approximation as used). If fitc_piv_chol_preconditioner_rank = -999, internal default values are used: 
                
                    - 200 for the FITC preconditioner 

                    - 50 for the pivoted Cholesky decomposition preconditioner
                
                - convergence_criterion : string, optional (default = "relative_change_in_log_likelihood", only relevant for "gradient_descent", "fisher_scoring", and "newton")
                    The convergence criterion used for terminating the optimization algorithm.
                    Options: "relative_change_in_log_likelihood" or "relative_change_in_parameters".
                    If convergence_criterion = "default", internal default values are used.
                - lr_cov : double, optional (default = 0.1 for "gradient_descent" and 1. otherwise, relevant for "gradient_descent", "fisher_scoring", "newton", and "lbfgs")
                    Initial learning rate for covariance parameters if a gradient-based optimization method is used.

                        - If lr_cov = -999, internal default values are used (0.1 for "gradient_descent" and 1. otherwise).

                        - If there are additional auxiliary parameters for non-Gaussian likelihoods, 'lr_cov' is also used for those.

                        - For "gradient_descent", "fisher_scoring", and "newton", this is the learning rate by which the search
                          direction is multiplied. It can be decreased, and increased again, during the optimization.

                        - For "lbfgs" and "lbfgs_linesearch_nocedal_wright", this is not a learning rate by which every update
                          is multiplied. It only determines the first trial step, which is the negative gradient divided by its
                          norm and multiplied by 'lr_cov', i.e., a step of length 'lr_cov'. The subsequent steps are determined
                          by the approximate Hessian of the L-BFGS algorithm and the line search. 'lr_cov' has no effect when
                          the approximate Hessian of a previous call is reused (see 'reuse_learning_rates_gp_model' of the
                          GPBoost algorithm).

                - lr_coef : double, optional (default = 0.1, only relevant for "gradient_descent", "fisher_scoring", and "newton")
                    Learning rate for fixed effect regression coefficients.
                    If lr_coef = -999, internal default values are used.
                - use_nesterov_acc : bool, optional (default = True, only relevant for "gradient_descent")
                    If True, Nesterov acceleration is used for gradient descent.
                - nesterov_schedule_version : integer, optional (default = 0, only relevant for "gradient_descent")
                    Selects the version of the Nesterov schedule (0 or 1).
                    If nesterov_schedule_version = -999, internal default values are used.
                - acc_rate_cov : double, optional (default = 0.5, only relevant for "gradient_descent")
                    Acceleration rate for covariance parameters for Nesterov acceleration.
                    If acc_rate_cov = -999, internal default values are used.
                - acc_rate_coef : double, optional (default = 0.5, only relevant for "gradient_descent")
                    Acceleration rate for regression coefficients (if there are any) for Nesterov acceleration.
                    If acc_rate_coef = -999, internal default values are used.
                - momentum_offset : integer, optional (default = 2, only relevant for "gradient_descent")
                    Number of iterations for which no momentum is applied in the beginning.
                    If momentum_offset = -999, internal default values are used.
                - m_lbfgs : integer, optional (default = 6)
                    Number of corrections to approximate the inverse Hessian matrix for the "lbfgs" optimizer.
                    If m_lbfgs = -999, internal default values are used.
                - cold_restart_lbfgs : bool, optional (default = True)
                    If True, restarts of the "lbfgs" optimizers are "cold" restarts: the regression coefficients,
                    the auxiliary parameters, and the modes of the Laplace approximations are reset to their initial
                    values and only the covariance parameters are kept. Such restarts can escape a local optimum in
                    which the optimizer is stuck. If False, "warm" restarts are done: the optimization simply continues
                    from the current parameters with a re-initialized approximate Hessian. Only relevant if
                    max_num_restarts_lbfgs > 0. Note that every cold restart is a full optimization with up to 'maxit'
                    iterations, and the number of iterations reported is the sum over all restarts.
                - max_num_restarts_lbfgs : integer, optional (default = 0)
                    Maximal number of restarts of the "lbfgs" optimizers after they have terminated. A restart continues
                    from the current parameters with a re-initialized approximate Hessian. What else is reset
                    depends on 'cold_restart_lbfgs'. Restarts are only done as long
                    as the negative log-likelihood still decreases by more than 'delta_rel_conv' and as long as the total
                    number of iterations is below 'maxit'. This can help when the line search of "lbfgs" fails and the
                    optimizer thus terminates prematurely without having converged (e.g., for the "asymmetric_laplace"
                    likelihood, whose approximate marginal likelihood is not smooth).
                    If max_num_restarts_lbfgs = -999, internal default values are used.
                - reset_modes_line_search_lbfgs : bool, optional (default = False)
                    If True, the mode finding of the Laplace approximation starts at the modes of the current parameters for every
                    trial point of the line search of the "lbfgs" optimizer, and not at the modes of the previous trial point. Only
                    relevant for non-Gaussian likelihoods and optimizer_cov = "lbfgs" or "lbfgs_linesearch_nocedal_wright".
                - delta_conv_mode_finding : double, optional (default = 1e-8)
                    Convergence tolerance in mode finding algorithm for Laplace approximation for non-Gaussian likelihoods.
                    The default is 1e-10 for the likelihood "gaussian_heteroscedastic_fixed_and_random".
                    If delta_conv_mode_finding = -999, internal default values are used.

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.set_optim_params(params={"optimizer_cov": "nelder_mead", "trace": True})
        """

        if self.handle is None:
            raise ValueError("Gaussian process model has not been initialized")
        self.__update_params(params=params)
        init_cov_pars_c = ctypes.c_void_p()
        optimizer_cov_c = ctypes.c_void_p()
        init_coef_c = ctypes.c_void_p()
        init_aux_pars_c = ctypes.c_void_p()
        optimizer_coef_c = ctypes.c_void_p()
        cg_preconditioner_type_c = ctypes.c_void_p()
        cg_convergence_criterion_c = ctypes.c_void_p()
        cg_multi_rhs_convergence_c = ctypes.c_void_p()
        if self.params["cg_convergence_criterion"] is not None:
            cg_convergence_criterion_c = c_str(self.params["cg_convergence_criterion"])
        if self.params["cg_multi_rhs_convergence"] is not None:
            cg_multi_rhs_convergence_c = c_str(self.params["cg_multi_rhs_convergence"])
        if params is not None:
            if "optimizer_cov" in params:
                if params["optimizer_cov"] is not None:
                    optimizer_cov_c = c_str(params["optimizer_cov"])
            if "init_cov_pars" in params:
                if params["init_cov_pars"] is not None:
                    init_cov_pars_c = params["init_cov_pars"].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if "optimizer_coef" in params:
                if params["optimizer_coef"] is not None:
                    optimizer_coef_c = c_str(params["optimizer_coef"])
            if "cg_preconditioner_type" in params:
                if params["cg_preconditioner_type"] is not None:
                    cg_preconditioner_type_c = c_str(params["cg_preconditioner_type"])
            if "init_aux_pars" in params:
                if params["init_aux_pars"] is not None:
                    init_aux_pars_c = params["init_aux_pars"].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if "init_coef" in self.params:
                if self.params["init_coef"] is not None:
                    init_coef_c = self.params["init_coef"].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _safe_call(_LIB.GPB_SetOptimConfig(
            self.handle,
            init_cov_pars_c,
            ctypes.c_double(self.params["lr_cov"]),
            ctypes.c_double(self.params["acc_rate_cov"]),
            ctypes.c_int(self.params["maxit"]),
            ctypes.c_double(self.params["delta_rel_conv"]),
            ctypes.c_bool(self.params["use_nesterov_acc"]),
            ctypes.c_int(self.params["nesterov_schedule_version"]),
            ctypes.c_bool(self.params["trace"]),
            optimizer_cov_c,
            ctypes.c_int(self.params["momentum_offset"]),
            c_str(self.params["convergence_criterion"]),
            ctypes.c_int(self.num_covariates),
            init_coef_c,
            ctypes.c_double(self.params["lr_coef"]),
            ctypes.c_double(self.params["acc_rate_coef"]),
            optimizer_coef_c,
            ctypes.c_int(self.params["cg_max_num_it"]),
            ctypes.c_int(self.params["cg_max_num_it_tridiag"]),
            ctypes.c_double(self.params["cg_delta_conv"]),
            ctypes.c_int(self.params["num_rand_vec_trace"]),
            ctypes.c_bool(self.params["reuse_rand_vec_trace"]),
            cg_preconditioner_type_c,
            ctypes.c_int(self.params["seed_rand_vec_trace"]),
            ctypes.c_int(self.params["fitc_piv_chol_preconditioner_rank"]),
            init_aux_pars_c,
            ctypes.c_bool(self.params["estimate_aux_pars"]),
            ctypes.c_bool(self.params["init_coef_aux_pars_from_iid_model"]),
            self.params["estimate_cov_par_index"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(self.params["m_lbfgs"]),
            ctypes.c_double(self.params["delta_conv_mode_finding"]),
            ctypes.c_int(self.params["max_num_restarts_lbfgs"]),
            ctypes.c_bool(self.params["cold_restart_lbfgs"]),
            cg_convergence_criterion_c,
            ctypes.c_double(self.params["cg_rel_tol"]),
            ctypes.c_double(self.params["cg_abs_tol"]),
            cg_multi_rhs_convergence_c,
            ctypes.c_bool(self.params["reset_modes_line_search_lbfgs"])))
        return self

    def _get_optim_params(self):
        # a copy, so that changes of the returned dictionary do not change the parameters of the model
        params = dict(self.params)
        buffer_len = 1 << 20
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
        tmp_out_len = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetOptimizerCovPars(
            self.handle,
            ptr_string_buffer,
            ctypes.byref(tmp_out_len)))
        params["optimizer_cov"] = string_buffer.value.decode()
        _safe_call(_LIB.GPB_GetOptimizerCoef(
            self.handle,
            ptr_string_buffer,
            ctypes.byref(tmp_out_len)))
        params["optimizer_coef"] = string_buffer.value.decode()
        _safe_call(_LIB.GPB_GetCGPreconditionerType(
            self.handle,
            ptr_string_buffer,
            ctypes.byref(tmp_out_len)))
        params["cg_preconditioner_type"] = string_buffer.value.decode()
        init_cov_pars = np.zeros(self.num_cov_pars, dtype=np.float64)
        _safe_call(_LIB.GPB_GetInitCovPar(
            self.handle,
            init_cov_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        init_cov_pars_none = -np.ones(self.num_cov_pars)
        if (init_cov_pars - init_cov_pars_none).sum() > 1e-6:
            params["init_cov_pars"] = init_cov_pars
        if self._get_num_aux_pars() > 0:
            init_aux_pars = np.zeros(self._get_num_aux_pars(), dtype=np.float64)
            _safe_call(_LIB.GPB_GetInitAuxPars(
                self.handle,
                init_aux_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            init_aux_pars_none = -np.ones(self._get_num_aux_pars())
            if (init_aux_pars - init_aux_pars_none).sum() > 1e-6:
                params["init_aux_pars"] = init_aux_pars
        return params

    def get_cov_pars(self, std_err=False, format_pandas=True):
        """Get (estimated) covariance parameters

        Parameters
        ----------
        std_err : bool (default=False)
            If True, (approximate) standard errors are calculated.
            For non-Gaussian likelihoods, no standard errors of the covariance and auxiliary parameters
            are calculated if the model is used in the GPBoost algorithm, since they require the fixed
            effects given by the tree ensemble
        format_pandas : bool (default=True)
            If True, a pandas DataFrame is returned, otherwise a numpy array is returned

        Returns
        -------
        result : pandas DataFrame
            (estimated) covariance parameters and standard errors (if std_err=True)

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.get_cov_pars()
        """
        if not self._can_calculate_standard_errors_cov_pars():
            std_err = False
        self.__update_cov_par_names(self._get_likelihood_name())
        if std_err:
            optim_pars = np.zeros(2 * self.num_cov_pars, dtype=np.float64)
        else:
            optim_pars = np.zeros(self.num_cov_pars, dtype=np.float64)
        _safe_call(_LIB.GPB_GetCovPar(
            self.handle,
            optim_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_bool(std_err)))
        if std_err:
            cov_pars = np.vstack((optim_pars[0:self.num_cov_pars],
                                  optim_pars[self.num_cov_pars:(2 * self.num_cov_pars)]))
        else:
            cov_pars = optim_pars[0:self.num_cov_pars] 
        if format_pandas:
            if std_err:
                cov_pars = pd.DataFrame(cov_pars, columns=self.cov_par_names, index=['Param.', 'Std. err.'])
            else:
                cov_pars = pd.DataFrame(cov_pars.reshape((1, -1)), columns=self.cov_par_names, index=['Param.'])
        return cov_pars

    def get_coef(self, std_err=False, format_pandas=True):
        """Get (estimated) linear regression coefficients

        Parameters
        ----------
        std_err : bool (default=False)
            If True, (approximate) standard errors are calculated.
        format_pandas : bool (default=True)
            If True, a pandas DataFrame is returned, otherwise a numpy array is returned

        Returns
        -------
        result : numpy array or pandas DataFrame
            (estimated) linear regression coefficients and standard errors (if std_err=True)

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.get_cov_pars()
        """
        if self.num_covariates is None:
            raise ValueError("'fit' has not been called")
        if not self._can_calculate_standard_errors_coef():
            std_err = False
        if std_err:
            optim_pars = np.zeros(2 * self.num_coef, dtype=np.float64)
        else:
            optim_pars = np.zeros(self.num_coef, dtype=np.float64)
        _safe_call(_LIB.GPB_GetCoef(
            self.handle,
            optim_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_bool(std_err)))
        if std_err:
            coef = np.vstack((optim_pars[0:self.num_coef],
                              optim_pars[self.num_coef:(2 * self.num_coef)]))
        else:
            coef = optim_pars[0:self.num_coef]
        if format_pandas:
            if std_err:
                coef = pd.DataFrame(coef, columns=self.coef_names, index=['Param.', 'Std. err.'])
            else:
                coef = pd.DataFrame(coef.reshape((1, -1)), columns=self.coef_names, index=['Param.'])
        return coef

    def get_aux_pars(self, std_err=False, format_pandas=True):
        """Get (estimated) auxiliary (additional) parameters of the likelihood such as the shape parameter of a gamma or
        a negative binomial distribution. Some likelihoods (e.g., bernoulli_logit or poisson) have no auxiliary parameters

        Parameters
        ----------
        std_err : bool (default=False)
            If True, (approximate) standard errors are calculated.
            For non-Gaussian likelihoods, no standard errors of the covariance and auxiliary parameters
            are calculated if the model is used in the GPBoost algorithm, since they require the fixed
            effects given by the tree ensemble
        format_pandas : bool (default=True)
            If True, a pandas DataFrame is returned, otherwise a numpy array is returned

        Returns
        -------
        result : numpy array or pandas DataFrame
            auxiliary (additional) parameters of the likelihood and standard errors (if std_err=True)

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gamma")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.get_aux_pars()
        """
        if not self._can_calculate_standard_errors_aux_pars():
            std_err = False
        num_aux_pars = self._get_num_aux_pars()
        if num_aux_pars > 0:
            if std_err:
                aux_pars = np.zeros(2 * num_aux_pars, dtype=np.float64)
            else:
                aux_pars = np.zeros(num_aux_pars, dtype=np.float64)
            buffer_len = 1 << 20
            string_buffer = ctypes.create_string_buffer(buffer_len)
            ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
            _safe_call(_LIB.GPB_GetAuxPars(
                self.handle,
                aux_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ptr_string_buffer,
                ctypes.c_bool(std_err)))
            names_str = string_buffer.value.decode()
            names = names_str.split("_SEP_")
            if len(names) != num_aux_pars:
                raise ValueError("Number of names for auxiliary parameters does not match the number of parameters")
            if std_err:
                aux_pars = np.vstack((aux_pars[0:num_aux_pars],
                                      aux_pars[num_aux_pars:(2 * num_aux_pars)]))
            if format_pandas:
                if std_err:
                    aux_pars = pd.DataFrame(aux_pars, columns=names, index=['Param.', 'Std. err.'])
                else:
                    aux_pars = pd.DataFrame(aux_pars.reshape((1, -1)), columns=names, index=['Param.'])
        else:
            aux_pars = None
        return aux_pars

    def summary(self, std_err=True):
        """Print summary of fitted model parameters.

        Parameters
        ----------
        std_err : bool (default=False)
            If True, (approximate) standard errors are calculated.
            For non-Gaussian likelihoods, no standard errors of the covariance and auxiliary parameters
            are calculated if the model is used in the GPBoost algorithm, since they require the fixed
            effects given by the tree ensemble

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.summary()
        """
        # First, perform all calculations (some of which, e.g. standard deviation calculations,
        # can trigger warning messages) before printing anything, so that any such warnings are
        # not interleaved with the output below
        cov_pars = self.get_cov_pars(std_err=std_err, format_pandas=True)
        # standard errors of the regression coefficients cannot be calculated for all likelihoods (e.g., not for
        #   "asymmetric_laplace"). 'get_coef' then returns only the estimates
        std_err_coef = std_err and self._can_calculate_standard_errors_coef()
        if self.has_covariates:
            coefs = self.get_coef(std_err=std_err_coef, format_pandas=True)
            if std_err_coef:
                z_values = np.array(coefs.iloc[0] / coefs.iloc[1])
                p_values = 2 * scipy.stats.norm.cdf(-np.abs(z_values))
        num_aux_pars = self._get_num_aux_pars()
        if num_aux_pars > 0:
            aux_pars = self.get_aux_pars(std_err=std_err, format_pandas=True)
        if self.model_fitted:
            ll = -self.get_current_neg_log_likelihood()
            npar = self.num_cov_pars
            if self.has_covariates: npar = npar + self.num_coef
            if self.iid_model: npar = npar - 1 # do not count variance component
            aic = 2 * npar - 2 * ll
            bic = npar * np.log(self.num_data) - 2 * ll
        # 0 = converged, 1 = the maximal number of iterations has been reached, 2 = no convergence since the
        #   line search of an lbfgs optimizer has not been successful and it could not be verified that nothing
        #   more can be gained (i.e., restarts have either not been done or they still improved the log-likelihood
        #   when the last one was done). Note: the number of iterations cannot be used for determining this since
        #   it is the sum over all restarts if 'max_num_restarts_lbfgs' > 0
        convergence_status = 0
        if not self.model_has_been_loaded_from_saved_file and self.model_fitted:
            convergence_status = self._get_convergence_status()

        # Now print everything
        print("=====================================================")
        print("Model summary:")
        print("Nb. observations: " + str(self.num_data))
        if not self.iid_model and (self.num_group_re + self.num_group_rand_coef) > 0:
                outstr = pd.DataFrame(self.nb_groups.reshape((1, -1)),
                                      columns=self.re_comp_names[0:self.num_group_re]).to_string(index=False)
                outstr = "Nb. groups: "
                for i in range(self.num_group_re):
                    if i > 0:
                        outstr = outstr + ", "
                    outstr = outstr + str(self.nb_groups[i]) + " (" + self.re_comp_names[i] + ")"
                print(outstr)
        if self.model_fitted:
            printout = pd.DataFrame([round(ll, 2), round(aic, 2), round(bic, 2)]).transpose()
            printout.columns = ["Log-lik", "AIC", "BIC"]
            print(printout.to_string(index=False))
            print("-----------------------------------------------------")
        if not self.iid_model:
            print("Covariance parameters (random effects):")
            print(round(cov_pars.transpose(), 4))
        elif self.iid_model and self._get_likelihood_name() == "gaussian":
            cov_pars_nug = cov_pars.transpose().iloc[:, 0:1].transpose()
            cov_pars_nug.index = ["Error_var"]
            print(round(cov_pars_nug, 4))
        if self.has_covariates:
            print("-----------------------------------------------------")
            print("Linear regression coefficients (fixed effects):")
            if std_err_coef:
                coefs_t = coefs.transpose()
                print(round(pd.concat([coefs_t, pd.DataFrame({"z value": z_values, "P(>|z|)": p_values},
                                                           index=coefs_t.index)], axis=1), 4))
            else:
                print(round(coefs.transpose(), 4))
        if num_aux_pars > 0:
            print("-----------------------------------------------------")
            print("Additional parameters:")
            print(round(aux_pars.transpose(), 4))
        if convergence_status == 1:
            print("-----------------------------------------------------")
            print("Note: no convergence after the maximal number of iterations")
        elif convergence_status == 2:
            print("-----------------------------------------------------")
            if self.params["max_num_restarts_lbfgs"] <= 0:
                print("Note: the line search of the optimizer has not been successful. The parameters can be a")
                print("      (local) optimum, but the optimizer can also have stopped prematurely. Set")
                print("      'max_num_restarts_lbfgs' to a value larger than 0 to check this")
            else:  # restarts have been done and they still improved the objective function
                print("Note: no convergence, the restarts of the optimizer still improved the log-likelihood")
                print("      when the maximal number of restarts was reached. Consider increasing")
                print("      'max_num_restarts_lbfgs'")
        print("=====================================================")
        return self

    def predict(self,
                predict_response=True,
                predict_var=False,
                predict_cov_mat=False,
                sample_posterior = False,
                sample_prior = False,
                num_post_samples = 100,
                num_prior_samples = 100,
                y=None,
                cov_pars=None,
                group_data_pred=None,
                group_rand_coef_data_pred=None,
                gp_coords_pred=None,
                gp_rand_coef_data_pred=None,
                cluster_ids_pred=None,
                X_pred=None,
                use_saved_data=False,
                offset=None,
                offset_pred=None,
                fixed_effects=None,
                fixed_effects_pred=None,
                vecchia_pred_type=None,
                num_neighbors_pred=None):
        """Make predictions for a GPModel.

        Parameters
        ----------
            predict_response : bool (default=True)
                If True, the response variable (label) is predicted, otherwise the latent random effects
            predict_var : bool (default=False)
                If True, the (posterior) predictive variances are calculated
            predict_cov_mat : bool (default=False)
                If True, the (posterior) predictive covariance is calculated in addition to the
                (posterior) predictive mean
            sample_posterior : bool (default=False)
                If True, samples from the posterior are drawn 
            sample_prior : bool (default=False)
                If True, samples from the prior are drawn 
            num_post_samples : integer (default=100)
                Number of posterior samples to draw if 'sample_posterior=True'
            num_prior_samples : integer (default=100)
                Number of prior samples to draw if 'sample_prior=True'
            y : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
                Observed response variable data (can be None, e.g. when the model has been estimated already and
                the same data is used for making predictions)
            cov_pars : numpy array or None, optional (default = None)
                A vector containing covariance parameters which are used if the gp_model has not been trained or
                if predictions should be made for other parameters than the estimated ones
            group_data_pred : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
                The elements are group levels for which predictions are made (if there are any grouped random effects
                in the model)
            group_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for grouped random coefficients (if there are some in the model)
            gp_coords_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Prediction coordinates (=features) for Gaussian process (if there is a GP in the model)
            gp_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for Gaussian process random coefficients (if there are some in the model)
            cluster_ids_pred : list, numpy 1-D array, pandas Series / one-column DataFrame with numeric or string data or None, optional (default=None)
                The elements indicating independent realizations of random effects / Gaussian processes for which
                predictions are made (set to None if you have not specified this when creating the model)
            X_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Prediction covariate data for the fixed effects linear regression term (if there is one)
            use_saved_data : bool (default=False)
                If True, predictions are done using a priory set data via the function 'set_prediction_data'
                (this option is not used by users directly)
            offset : numpy 1-D array or None, optional (default=None)
                Additional fixed effects contributions that are added to the linear predictor (= offset).
                The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
            offset_pred : numpy 1-D array or None, optional (default=None)
                Additional fixed effects contributions that are added to the linear predictor for the prediction points (= offset).
                The length of this vector needs to equal the number of prediction points times the number of fixed-effect sets.
            fixed_effects : numpy 1-D array or None, optional (default=None)
                This is discontinued. Use the renamed equivalent argument 'offset' instead
            fixed_effects_pred : numpy 1-D array or None, optional (default=None)
                This is discontinued. Use the renamed equivalent argument 'offset_pred' instead
            vecchia_pred_type : string, optional (default=None)
                The type of Vecchia approximation used for making predictions.
                This is discontinued here. Use the function 'set_prediction_data' to specify this
            num_neighbors_pred : integer or None, optional (default=None)
                The number of neighbors for making predictions.
                This is discontinued here. Use the function 'set_prediction_data' to specify this

        Returns
        -------
        result : a dict with the following entries having numpy arrays as values

            - 'mu':

                Predictive (=posterior) mean. For (generalized) linear mixed effects models,
                i.e., models with a linear regression term, this consists of the sum of
                fixed effects and random effects predictions. This is None if 'sample_prior=True'

            - 'cov':

                Predictive (=posterior) covariance matrix. This is None if 'predict_cov_mat=False'

            - 'var':

                Predictive (=posterior) variances. This is None if 'predict_var=False'

            - 'posterior_samples':

                A matrix with samples from the posterior in its columns. This is None if 'sample_posterior=False'

            - 'prior_samples':

                A matrix with samples from the prior at the training data locations in its columns.
                This is None if 'sample_prior=False'

            - 'mu_scale', 'var_scale' (and analogously with the suffixes '_zero', '_shape', and '_dispersion'):

                Only for likelihoods with several parameters that are modeled with a predictor, e.g., the log-error
                variance for "gaussian_heteroscedastic". The suffixes are those of the names of the corresponding
                regression coefficients. If 'predict_response=False', these are the predictive means and variances of
                the latent predictors of these additional parameters, and 'mu', 'cov', 'var', and 'posterior_samples'
                refer to the first parameter (e.g., the mean). Otherwise, they are None. 'var_scale' etc. are None if
                'predict_var=False'. The variances are zero for parameters with fixed effects only (all of these
                likelihoods except "gaussian_heteroscedastic_fixed_and_random"), as 'var' also does not include the
                uncertainty in the fixed effects

        Example
        -------
        >>> # Grouped random effects model
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> pred = gp_model.predict(X_pred=X_test, group_data_pred=group_test,
                                    predict_var=True, predict_response=False)
        >>> print(pred['mu']) # Predicted latent mean
        >>> print(pred['var']) # Predicted latent variance
        >>> # Gaussian process model
        >>> gp_model = gpb.GPModel(gp_coords=X, cov_function="matern", cov_fct_shape=1.5, likelihood="gaussian")
        >>> gp_model.fit(y=y)
        >>> pred = gp_model.predict(X_pred=X_test, gp_coords_pred=coords_test,
        >>>                         predict_var=True, predict_response=False)
        """

        if fixed_effects is not None:
            raise GPBoostError("The argument 'fixed_effects' is discontinued. "
                               "Use the renamed equivalent argument 'offset' instead")
        if fixed_effects_pred is not None:
            raise GPBoostError("The argument 'fixed_effects_pred' is discontinued. "
                               "Use the renamed equivalent argument 'offset_pred' instead")
        if vecchia_pred_type is not None:
            raise GPBoostError("The argument 'vecchia_pred_type' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        if num_neighbors_pred is not None:
            raise GPBoostError("The argument 'num_neighbors_pred' is discontinued. "
                               "Use the function 'set_prediction_data' to specify this")
        if self.model_has_been_loaded_from_saved_file:
            if y is None:
                y = self.y_loaded_from_file
            if cov_pars is None:
                cov_pars = self._loaded_cov_pars()
        if predict_cov_mat and predict_var:
            predict_cov_mat = True
            predict_var = False
        y_c = ctypes.c_void_p()
        if y is not None:
            y = _format_check_1D_data(y, data_name="y", check_data_type=True, check_must_be_int=False,
                                      convert_to_type=np.float64)
            if y.shape[0] != self.num_data:
                raise ValueError("Incorrect number of data points in 'y'")
            y_c = y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cov_pars_c = ctypes.c_void_p()
        if cov_pars is not None:
            cov_pars = _format_check_1D_data(cov_pars, data_name="cov_pars", check_data_type=True,
                                             check_must_be_int=False,
                                             convert_to_type=np.float64)
            if cov_pars.shape[0] != self.num_cov_pars:
                add_message = ""
                if self.gp_approx == "vecchia_latent" or self._get_likelihood_name() == "gaussian_latent":
                    add_message = ". The error variance should be provided via the 'aux_pars' argument"
                raise ValueError("'cov_pars' does not contain the correct number of parameters" + add_message)
            cov_pars_c = cov_pars.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        # Set data for linear fixed-effects regression term
        if X_pred is not None and not self.has_covariates:
            raise ValueError("Covariate data provided in 'X_pred' but model has no linear predictor")
        if self.has_covariates:
            if X_pred is None:
                raise ValueError("No covariate data is provided in 'X_pred' but model has linear predictor")
            X_pred, not_used = _format_check_data(data=X_pred,
                                                    get_variable_names=False,
                                                    data_name="X_pred",
                                                    check_data_type=True,
                                                    convert_to_type=np.float64)
            if self.iid_model:
                group_data_pred = np.zeros((X_pred.shape[0], 1))
        group_data_pred_c = ctypes.c_void_p()
        group_rand_coef_data_pred_c = ctypes.c_void_p()
        gp_coords_pred_c = ctypes.c_void_p()
        gp_rand_coef_data_pred_c = ctypes.c_void_p()
        cluster_ids_pred_c = ctypes.c_void_p()
        X_pred_c = ctypes.c_void_p()
        num_data_pred = 0
        if not use_saved_data:
            # Set data for grouped random effects
            if self.num_group_re > 0:
                if group_data_pred is None:
                    raise ValueError("The argument 'group_data_pred' is missing")
                else:
                    group_data_pred, not_used = _format_check_data(data=group_data_pred, get_variable_names=False,
                                                                   data_name="group_data_pred", check_data_type=False,
                                                                   convert_to_type=None)
                    if group_data_pred.shape[1] != self.num_group_re:
                        raise ValueError("Number of grouped random effects in group_data_pred is not correct")
                    num_data_pred = group_data_pred.shape[0]
                    group_data_pred_c = _group_data_to_c_str(group_data_pred)
            # Set data for grouped random coefficients
            if self.num_group_rand_coef > 0:
                if group_rand_coef_data_pred is None:
                    raise ValueError("The argument 'group_rand_coef_data_pred' is missing")
                else:
                    group_rand_coef_data_pred, not_used = _format_check_data(data=group_rand_coef_data_pred,
                                                                             get_variable_names=False,
                                                                             data_name="group_rand_coef_data_pred",
                                                                             check_data_type=True,
                                                                             convert_to_type=np.float64)
                    if group_rand_coef_data_pred.shape[0] != num_data_pred:
                        raise ValueError("Incorrect number of data points in group_rand_coef_data_pred")
                    if group_rand_coef_data_pred.shape[1] != self.num_group_rand_coef:
                        raise ValueError("Incorrect number of covariates in group_rand_coef_data_pred")
                    group_rand_coef_data_pred_c, _, _ = c_float_array(group_rand_coef_data_pred.flatten(order='F'))
            # Set data for Gaussian process
            if self.num_gp > 0:
                if gp_coords_pred is None:
                    raise ValueError("The argument 'gp_coords_pred' is missing")
                else:
                    gp_coords_pred, not_used = _format_check_data(data=gp_coords_pred,
                                                                  get_variable_names=False,
                                                                  data_name="gp_coords_pred",
                                                                  check_data_type=True,
                                                                  convert_to_type=np.float64)
                    if num_data_pred == 0:
                        num_data_pred = gp_coords_pred.shape[0]
                    else:
                        if gp_coords_pred.shape[0] != num_data_pred:
                            raise ValueError("Incorrect number of data points in gp_coords_pred")
                    if gp_coords_pred.shape[1] != self.dim_coords:
                        raise ValueError("Incorrect dimension / number of coordinates (=features) in gp_coords_pred")
                    self.gp_coords_pred = gp_coords_pred.copy()
                    gp_coords_pred_c, _, _ = c_float_array(gp_coords_pred.flatten(order='F'))
            # Set data for GP random coefficients
            if self.num_gp_rand_coef > 0:
                if gp_rand_coef_data_pred is None:
                    raise ValueError("The argument 'gp_rand_coef_data_pred' is missing")
                else:
                    gp_rand_coef_data_pred, not_used = _format_check_data(data=gp_rand_coef_data_pred,
                                                                          get_variable_names=False,
                                                                          data_name="gp_rand_coef_data_pred",
                                                                          check_data_type=True,
                                                                          convert_to_type=np.float64)
                    if gp_rand_coef_data_pred.shape[0] != num_data_pred:
                        raise ValueError("Incorrect number of data points in gp_rand_coef_data_pred")
                    if gp_rand_coef_data_pred.shape[1] != self.num_gp_rand_coef:
                        raise ValueError("Incorrect number of covariates in gp_rand_coef_data_pred")
                    gp_rand_coef_data_pred_c, _, _ = c_float_array(gp_rand_coef_data_pred.flatten(order='F'))
            # Set IDs for independent processes (cluster_ids_pred)
            if cluster_ids_pred is not None:
                cluster_ids_pred = _format_check_1D_data(cluster_ids_pred, data_name="cluster_ids_pred",
                                                         check_data_type=False, check_must_be_int=False,
                                                         convert_to_type=None)
                if cluster_ids_pred.shape[0] != num_data_pred:
                    raise ValueError("Incorrect number of data points in 'cluster_ids_pred'")
                cluster_ids_pred = _cluster_ids_pred_to_int(cluster_ids_pred, self.cluster_ids_map_to_int)
                cluster_ids_pred_c = cluster_ids_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            # Set data for linear fixed-effects regression term
            if self.has_covariates:
                if X_pred.shape[0] != num_data_pred:
                    raise ValueError("Incorrect number of data points in X_pred")
                if X_pred.shape[1] != self.num_covariates_original:
                    raise ValueError("Incorrect number of covariates in X_pred")
                if self.fidelity_specific_mean:
                    X_pred, _ = self._expand_fidelity_specific_covariates(
                        X_pred, self.gp_coords_pred[:, -1], context="predict.GPModel")
                X_pred_c, _, _ = c_float_array(X_pred.flatten(order='F'))
        else:
            if not self.prediction_data_is_set:
                raise ValueError("No data has been set for making predictions. Call set_prediction_data first")
            num_data_pred = self.num_data_pred

        offset_c = ctypes.c_void_p()
        offset_pred_c = ctypes.c_void_p()
        if offset is not None:
            self._check_format_offset_data(offset)
            offset_c = offset.astype(np.float64)
            offset_c = offset_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if offset_pred is not None:
            if not isinstance(offset_pred, np.ndarray):
                raise ValueError("'offset_pred' needs to be a numpy.ndarray")
            if len(offset_pred.shape) != 1:
                raise ValueError("'offset_pred' needs to be a vector / one-dimensional numpy.ndarray ")
            if offset_pred.shape[0] != (num_data_pred * self.num_sets_fe):
                raise ValueError("Incorrect length of 'offset_pred'. Expected "
                                 f"{num_data_pred * self.num_sets_fe} (= {num_data_pred} prediction data point(s) * "
                                 f"{self.num_sets_fe} fixed-effect set(s)), but got {offset_pred.shape[0]}. "
                                 "For GPBoost predictions, this often means that the random-effect prediction data "
                                 "(e.g., 'group_data_pred' or 'gp_coords_pred') has a different number of rows than "
                                 "'data' used for the tree ensemble.")
            offset_pred = offset_pred.astype(np.float64)
            offset_pred_c = offset_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        if sample_posterior:
            num_post_samples = _check_num_samples(num_post_samples, "num_post_samples")
        if sample_prior:
            num_prior_samples = _check_num_samples(num_prior_samples, "num_prior_samples")
        # The numbers of simulated vectors are checked before the memory for the output is allocated
        _safe_call(_LIB.GPB_CheckNumSimulatedVectorsPred(
            self.handle,
            ctypes.c_int(num_data_pred),
            ctypes.c_bool(predict_cov_mat),
            ctypes.c_bool(predict_var),
            ctypes.c_bool(predict_response),
            ctypes.c_bool(sample_posterior),
            ctypes.c_int(num_post_samples),
            cluster_ids_pred_c,
            ctypes.c_bool(use_saved_data)))

        # Number of location parameter blocks with predictive means and variances on the output
        num_blocks = 1 if predict_response else self.num_sets_fe
        size_allocate = 0
        if not sample_prior:
            size_allocate = size_allocate + num_data_pred * num_blocks
        if predict_var:
            size_allocate = size_allocate + num_data_pred * num_blocks
        elif predict_cov_mat:
            size_allocate = size_allocate + num_data_pred * num_data_pred
        if sample_posterior:
            size_allocate = size_allocate + num_post_samples * num_data_pred
        if sample_prior:
            size_allocate = size_allocate + num_prior_samples * self.num_data
        preds = np.zeros(size_allocate, dtype=np.float64)

        _safe_call(_LIB.GPB_PredictREModel(
            self.handle,
            y_c,
            ctypes.c_int(num_data_pred),
            preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_bool(predict_cov_mat),
            ctypes.c_bool(predict_var),
            ctypes.c_bool(predict_response),
            ctypes.c_bool(sample_posterior),
            ctypes.c_bool(sample_prior),
            ctypes.c_int(num_post_samples),
            ctypes.c_int(num_prior_samples),
            cluster_ids_pred_c,
            group_data_pred_c,
            group_rand_coef_data_pred_c,
            gp_coords_pred_c,
            gp_rand_coef_data_pred_c,
            cov_pars_c,
            X_pred_c,
            ctypes.c_bool(use_saved_data),
            offset_c,
            offset_pred_c))

        # The means of all blocks, followed by the covariance matrix of the first block or the variances of all blocks,
        # and the samples
        pred_mean = None
        pred_cov_mat = None
        pred_var = None
        posterior_samples = None
        prior_samples = None
        num_extra_blocks = len(self.extra_fe_block_suffixes)
        pred_mean_extra = [None] * num_extra_blocks
        pred_var_extra = [None] * num_extra_blocks
        idx_start_post_sample = 0
        if not sample_prior:
            pred_mean = preds[0:num_data_pred]
            for k in range(1, num_blocks):
                pred_mean_extra[k - 1] = preds[(num_data_pred * k):(num_data_pred * (k + 1))]
            idx_start_post_sample = idx_start_post_sample + num_data_pred * num_blocks
        if predict_var:
            pred_var = preds[idx_start_post_sample:(idx_start_post_sample + num_data_pred)]
            for k in range(1, num_blocks):
                pred_var_extra[k - 1] = preds[(idx_start_post_sample + num_data_pred * k):(idx_start_post_sample + num_data_pred * (k + 1))]
            idx_start_post_sample = idx_start_post_sample + num_data_pred * num_blocks
        elif predict_cov_mat:
            pred_cov_mat = preds[idx_start_post_sample:(idx_start_post_sample + num_data_pred * num_data_pred)].reshape((num_data_pred, num_data_pred))
            idx_start_post_sample = idx_start_post_sample + num_data_pred * num_data_pred
        if sample_posterior:
            posterior_samples = preds[idx_start_post_sample : idx_start_post_sample + num_data_pred * num_post_samples].reshape((num_data_pred, num_post_samples), order="F")
            idx_start_post_sample = idx_start_post_sample + num_data_pred * num_post_samples
        if sample_prior:
            prior_samples = preds[idx_start_post_sample : idx_start_post_sample + self.num_data * num_prior_samples].reshape((self.num_data, num_prior_samples), order="F")
        result = {"mu": pred_mean, "cov"  : pred_cov_mat, "var": pred_var, "posterior_samples": posterior_samples, "prior_samples": prior_samples}
        for k, suffix in enumerate(self.extra_fe_block_suffixes):
            result["mu" + suffix] = pred_mean_extra[k]
            result["var" + suffix] = pred_var_extra[k]
        return result

    def set_prediction_data(self,
                            vecchia_pred_type=None,
                            num_neighbors_pred=None,
                            cg_delta_conv_pred=None,
                            cg_convergence_criterion_pred=None,
                            cg_rel_tol_pred=None,
                            cg_abs_tol_pred=None,
                            nsim_var_pred=None,
                            rank_pred_approx_matrix_lanczos=None,
                            group_data_pred=None,
                            group_rand_coef_data_pred=None,
                            gp_coords_pred=None,
                            gp_rand_coef_data_pred=None,
                            cluster_ids_pred=None,
                            X_pred=None):
        """Set the data required for making predictions with a GPModel.

        Parameters
        ----------
            vecchia_pred_type : string, optional (default=None)
                Type of Vecchia approximation used for making predictions

                Default value if vecchia_pred_type = None: "order_obs_first_cond_obs_only"

                Available options:

                    - "order_obs_first_cond_obs_only":

                        Vecchia approximation for the observable process and observed training data is
                        ordered first and the neighbors are only observed training data points

                    - "order_obs_first_cond_all":

                        Vecchia approximation for the observable process and observed training data is
                        ordered first and the neighbors are selected among all points (training + prediction)

                    - "latent_order_obs_first_cond_obs_only":

                        Vecchia approximation for the latent process and observed data is
                        ordered first and neighbors are only observed points}

                    - "latent_order_obs_first_cond_all":

                        Vecchia approximation or the latent process and observed data is
                        ordered first and neighbors are selected among all points

                    - "order_pred_first":

                        Vecchia approximation for the observable process and prediction data is
                        ordered first for making predictions. This option is only available for Gaussian likelihoods

            num_neighbors_pred : integer or None, optional (default=None)
                Number of neighbors for the Vecchia approximation for making predictions

                Default value if None: num_neighbors_pred = 2 * num_neighbors
            cg_delta_conv_pred : double or None, optional (default=None)
                Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm
                when being used for prediction. This is the tolerance of the "absolute" criterion only,
                the "relative" criterion is controlled by cg_rel_tol_pred and cg_abs_tol_pred

                Default value if None: 1e-3
            cg_convergence_criterion_pred : string or None, optional (default=None)
                Stopping rule of conjugate gradient algorithms when being used for prediction:
                "absolute" (stop when ||r||_2 < cg_delta_conv_pred) or "relative"
                (stop when ||r||_2 <= max(cg_abs_tol_pred, cg_rel_tol_pred * ||b||_2)).

                Default value if None: the value of cg_convergence_criterion used for the parameter estimation
            cg_rel_tol_pred : double or None, optional (default=None)
                The relative tolerance of the "relative" stopping rule when being used for prediction

                Default value if None: the value of cg_rel_tol used for the parameter estimation.
                This is inherited independently of cg_convergence_criterion_pred
            cg_abs_tol_pred : double or None, optional (default=None)
                The absolute tolerance floor of the "relative" stopping rule when being used for prediction.
                This makes the rule robust for right-hand sides that are zero or very small

                Default value if None: the value of cg_abs_tol used for the parameter estimation.
                This is inherited independently of the other two prediction options
            nsim_var_pred : integer or None, optional (default=None)
                The number of samples when simulation is used for calculating predictive variances

                Internal default values if None: 
                
                    - 500 for grouped random effects
                    
                    - 1000 for gp_approx = "vecchia" and gp_approx = "full_scale_tapering"

                    - 100 for gp_approx = "full_scale_vecchia"

            rank_pred_approx_matrix_lanczos : integer or None, optional (default=None)
                The rank of the matrix for approximating predictive covariances obtained using the Lanczos algorithm

                Default value if None: 1000
            group_data_pred : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
                The elements are group levels for which predictions are made (if there are any grouped random effects
                in the model)
            group_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for grouped random coefficients (if there are some in the model)
            gp_coords_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Prediction coordinates (=features) for Gaussian process (if there is a GP in the model)
            gp_rand_coef_data_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Covariate data for Gaussian process random coefficients (if there are some in the model)
            cluster_ids_pred : list, numpy 1-D array, pandas Series / one-column DataFrame with numeric or string data
            or None, optional (default=None)
                The elements indicating independent realizations of random effects / Gaussian processes for which
                predictions are made (set to None if you have not specified this when creating the model)
            X_pred : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
                Prediction covariate data for the fixed effects linear regression term (if there is on

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> pred = gp_model.set_prediction_data(group_data_pred=group_valid)
        """
        group_data_pred_c = ctypes.c_void_p()
        group_rand_coef_data_pred_c = ctypes.c_void_p()
        gp_coords_pred_c = ctypes.c_void_p()
        gp_rand_coef_data_pred_c = ctypes.c_void_p()
        cluster_ids_pred_c = ctypes.c_void_p()
        X_pred_c = ctypes.c_void_p()
        vecchia_pred_type_c = ctypes.c_void_p()
        num_data_pred = 0
        # Set data for grouped random effects
        if group_data_pred is not None:
            group_data_pred, not_used = _format_check_data(data=group_data_pred, get_variable_names=False,
                                                           data_name="group_data_pred", check_data_type=False,
                                                           convert_to_type=None)
            if group_data_pred.shape[1] != self.num_group_re:
                raise ValueError("Number of grouped random effects in group_data_pred is not correct")
            num_data_pred = group_data_pred.shape[0]
            group_data_pred_c = _group_data_to_c_str(group_data_pred)
            # Set data for grouped random coefficients
            if group_rand_coef_data_pred is not None:
                group_rand_coef_data_pred, not_used = _format_check_data(data=group_rand_coef_data_pred,
                                                                         get_variable_names=False,
                                                                         data_name="group_rand_coef_data_pred",
                                                                         check_data_type=True,
                                                                         convert_to_type=np.float64)
                if group_rand_coef_data_pred.shape[0] != num_data_pred:
                    raise ValueError("Incorrect number of data points in group_rand_coef_data_pred")
                if group_rand_coef_data_pred.shape[1] != self.num_group_rand_coef:
                    raise ValueError("Incorrect number of covariates in group_rand_coef_data_pred")
                group_rand_coef_data_pred_c, _, _ = c_float_array(group_rand_coef_data_pred.flatten(order='F'))
        # Set data for Gaussian process
        if gp_coords_pred is not None:
            gp_coords_pred, not_used = _format_check_data(data=gp_coords_pred,
                                                          get_variable_names=False,
                                                          data_name="gp_coords_pred",
                                                          check_data_type=True,
                                                          convert_to_type=np.float64)
            if num_data_pred == 0:
                num_data_pred = gp_coords_pred.shape[0]
            else:
                if gp_coords_pred.shape[0] != num_data_pred:
                    raise ValueError("Incorrect number of data points in gp_coords_pred")
            if gp_coords_pred.shape[1] != self.dim_coords:
                raise ValueError("Incorrect dimension / number of coordinates (=features) in gp_coords_pred")
            self.gp_coords_pred = gp_coords_pred.copy()
            gp_coords_pred_c, _, _ = c_float_array(gp_coords_pred.flatten(order='F'))
            # Set data for GP random coefficients
            if gp_rand_coef_data_pred is not None:
                gp_rand_coef_data_pred, not_used = _format_check_data(data=gp_rand_coef_data_pred,
                                                                      get_variable_names=False,
                                                                      data_name="gp_rand_coef_data_pred",
                                                                      check_data_type=True,
                                                                      convert_to_type=np.float64)
                if gp_rand_coef_data_pred.shape[0] != num_data_pred:
                    raise ValueError("Incorrect number of data points in gp_rand_coef_data_pred")
                if gp_rand_coef_data_pred.shape[1] != self.num_gp_rand_coef:
                    raise ValueError("Incorrect number of covariates in gp_rand_coef_data_pred")
                gp_rand_coef_data_pred_c, _, _ = c_float_array(gp_rand_coef_data_pred.flatten(order='F'))
        # Prediction type for Vecchia approximation
        if vecchia_pred_type is not None:
            self.vecchia_pred_type = vecchia_pred_type
            vecchia_pred_type_c = c_str(vecchia_pred_type)
        # Set IDs for independent processes (cluster_ids_pred)
        if cluster_ids_pred is not None:
            cluster_ids_pred = _format_check_1D_data(cluster_ids_pred, data_name="cluster_ids_pred",
                                                     check_data_type=False, check_must_be_int=False,
                                                     convert_to_type=None)
            if cluster_ids_pred.shape[0] != num_data_pred:
                raise ValueError("Incorrect number of data points in cluster_ids_pred")
            cluster_ids_pred_int = _cluster_ids_pred_to_int(cluster_ids_pred, self.cluster_ids_map_to_int)
            cluster_ids_pred_c = cluster_ids_pred_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        # Set data for linear fixed-effects
        if X_pred is not None:
            if not self.has_covariates:
                raise ValueError("Covariate data provided in 'X_pred' but model has no linear predictor")
            X_pred, not_used = _format_check_data(data=X_pred,
                                                  get_variable_names=False,
                                                  data_name="X_pred",
                                                  check_data_type=True,
                                                  convert_to_type=np.float64)
            if X_pred.shape[0] != num_data_pred:
                raise ValueError("Incorrect number of data points in X_pred")
            if X_pred.shape[1] != self.num_covariates_original:
                raise ValueError("Incorrect number of covariates in X_pred")
            if self.fidelity_specific_mean:
                if self.gp_coords_pred is None:
                    raise ValueError("'gp_coords_pred' is required for fidelity-specific means")
                X_pred, _ = self._expand_fidelity_specific_covariates(
                    X_pred, self.gp_coords_pred[:, -1], context="set_prediction_data")
            X_pred_c, _, _ = c_float_array(X_pred.flatten(order='F'))
        # Without data, the data for predictions that has been set before is kept. Data for another number of points
        #   replaces all of it, also the parts that are not given (as in C++)
        if num_data_pred > 0:
            if num_data_pred != self.num_data_pred:
                self.cluster_ids_pred = None
            self.num_data_pred = num_data_pred
            self.prediction_data_is_set = True
        if num_neighbors_pred is not None:
            self.num_neighbors_pred = num_neighbors_pred
        if cg_delta_conv_pred is not None:
            self.cg_delta_conv_pred = cg_delta_conv_pred
        if cg_convergence_criterion_pred is not None:
            if cg_convergence_criterion_pred not in ("absolute", "relative"):
                raise ValueError("set_prediction_data: 'cg_convergence_criterion_pred' must be "
                                 "'absolute' or 'relative'")
            self.cg_convergence_criterion_pred = cg_convergence_criterion_pred
        if cg_rel_tol_pred is not None:
            self.cg_rel_tol_pred = cg_rel_tol_pred
        if cg_abs_tol_pred is not None:
            self.cg_abs_tol_pred = cg_abs_tol_pred
        if nsim_var_pred is not None:
            self.nsim_var_pred = nsim_var_pred
        if rank_pred_approx_matrix_lanczos is not None:
            self.rank_pred_approx_matrix_lanczos = rank_pred_approx_matrix_lanczos
        cg_convergence_criterion_pred_c = ctypes.c_void_p()
        if self.cg_convergence_criterion_pred is not None:
            cg_convergence_criterion_pred_c = c_str(self.cg_convergence_criterion_pred)

        _safe_call(_LIB.GPB_SetPredictionData(
            self.handle,
            ctypes.c_int(num_data_pred),
            cluster_ids_pred_c,
            group_data_pred_c,
            group_rand_coef_data_pred_c,
            gp_coords_pred_c,
            gp_rand_coef_data_pred_c,
            X_pred_c,
            vecchia_pred_type_c,
            ctypes.c_int(self.num_neighbors_pred),
            ctypes.c_double(self.cg_delta_conv_pred),
            ctypes.c_int(self.nsim_var_pred),
            ctypes.c_int(self.rank_pred_approx_matrix_lanczos),
            cg_convergence_criterion_pred_c,
            ctypes.c_double(self.cg_rel_tol_pred),
            ctypes.c_double(self.cg_abs_tol_pred)))
        if cluster_ids_pred is not None:
            self.cluster_ids_pred = cluster_ids_pred.copy()
        return self

    def predict_training_data_random_effects(self, predict_var=False, offset=None):
        """Predict ("estimate") training data random effects.

        Parameters
        ----------
            predict_var : bool (default=False)
                If True, the (posterior) predictive variances are calculated
            offset : numpy array or None, optional (default=None)
                Fixed effects for the training data. For likelihoods with multiple fixed-effect sets,
                this must contain one block per fixed-effect set.

        Returns
        -------
        result : a matrix with predicted ("estimated") training data random effects

        Example
        -------
        >>> # Grouped random effects model
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.predict_training_data_random_effects()
        >>> # The function 'predict_training_data_random_effects' returns predicted random effects for all data points.
        >>> # Unique random effects for every group can be obtained as follows
        >>> first_occurences = [np.where(group==i)[0][0] for i in np.unique(group)]
        >>> training_data_random_effects = all_training_data_random_effects.iloc[first_occurences]
        """
        if self.model_has_been_loaded_from_saved_file:
            raise ValueError("'predict_training_data_random_effects' is currently not implemented for models that have been loaded from a saved file. Use the 'predict' function instead ")
        if self.used_in_gpboost_algorithm and offset is None:
            raise ValueError("This GPModel is used in a GPBoost model. Call 'predict_training_data_random_effects' "
                             "on the Booster object instead, e.g. 'bst.predict_training_data_random_effects()'. "
                             "The Booster is needed to provide the training tree fixed effects as an offset.")
        num_re_comps = (self.num_group_re + self.num_group_rand_coef + self.num_gp + self.num_gp_rand_coef) * self.num_sets_re
        if self.drop_intercept_group_rand_effect is not None:
            num_re_comps = num_re_comps - self.drop_intercept_group_rand_effect.sum()
        offset_c = ctypes.c_void_p()
        if offset is not None:
            if not isinstance(offset, np.ndarray):
                raise ValueError("'offset' needs to be a numpy.ndarray")
            if len(offset.shape) != 1:
                raise ValueError("'offset' needs to be a vector / one-dimensional numpy.ndarray ")
            if offset.shape[0] != self.num_data * self.num_sets_fe:
                raise ValueError("Incorrect length of 'offset'. Expected "
                                 f"{self.num_data * self.num_sets_fe} (= {self.num_data} training data point(s) * "
                                 f"{self.num_sets_fe} fixed-effect set(s)), but got {offset.shape[0]}.")
            offset = offset.astype(np.float64)
            offset_c = offset.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if predict_var:
            re_preds = np.zeros(self.num_data * num_re_comps * 2, dtype=np.float64)
        else:
            re_preds = np.zeros(self.num_data * num_re_comps, dtype=np.float64)

        _safe_call(_LIB.GPB_PredictREModelTrainingDataRandomEffects(
            self.handle,
            ctypes.c_void_p(),
            ctypes.c_void_p(),
            re_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            offset_c,
            ctypes.c_bool(predict_var)))
        if predict_var:
            re_preds = re_preds.reshape((self.num_data, num_re_comps * 2), order='F')
            re_preds = pd.DataFrame(re_preds, columns=(self.re_comp_names + [el + "_var" for el in self.re_comp_names]))
        else:
            re_preds = re_preds.reshape((self.num_data, num_re_comps), order='F')
            re_preds = pd.DataFrame(re_preds, columns=self.re_comp_names)
        return re_preds

    def set_conditioning_data(self, y, group_data=None, group_rand_coef_data=None, gp_coords=None,
                              gp_rand_coef_data=None, cluster_ids=None, X=None, offset=None, weights=None,
                              additional_likelihood_data=None):
        """Set the data on which predictions are conditioned without re-estimating any parameter.

        The covariance parameters, the linear regression coefficients, and the auxiliary parameters of the likelihood
        keep their values. This can be used, e.g., for one-step-ahead predictions with a model whose parameters have
        been estimated once.

        All data on which predictions are conditioned is replaced. For an expanding window, all observations up to the
        current time point are thus given, and for a rolling window, the observations in the window. The random effects
        are set up for the new data as when a model is created, e.g., the neighbors of a Vecchia approximation and the
        inducing points are determined anew. The settings of 'set_optim_params' and 'set_prediction_data' are kept,
        including data for predictions set with 'set_prediction_data'. Predictions are thus calculated as for a new
        model that is created with the new data and the same arguments and to which the estimated parameters are
        given.

        Afterwards, standard errors and statistics of the estimation such as the log-likelihood are not available
        anymore, since they refer to the data used for estimating the parameters. For a GPModel that is used in a
        Booster, the conditioning data has to be set through the Booster.

        Parameters
        ----------
        y : list, numpy 1-D array, pandas Series / one-column DataFrame
            Response variable data on which predictions are conditioned
        group_data : numpy array or pandas DataFrame with numeric or string data or None, optional (default=None)
            Grouping variables of the grouped random effects (same format as when the GPModel is created)
        group_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for grouped random coefficients
        gp_coords : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Coordinates (= inputs / features) of the Gaussian process
        gp_rand_coef_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for Gaussian process random coefficients
        cluster_ids : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            IDs / labels indicating independent realizations of random effects / Gaussian processes
        X : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Covariate data for the linear predictor (required if and only if the model has one)
        offset : numpy 1-D array or None, optional (default=None)
            Additional fixed effects (required if the parameters have been estimated with an offset). Its length is
            the number of data points times the number of fixed-effect sets
        weights : list, numpy 1-D array, pandas Series / one-column DataFrame or None, optional (default=None)
            Sample weights (required if and only if the model has weights)
        additional_likelihood_data : numpy array or pandas DataFrame with numeric data or None, optional (default=None)
            Additional likelihood data (required if and only if the model has been created with it)

        Returns
        -------
        self : GPModel
            GPModel with the new conditioning data

        Example
        -------
        >>> gp_model = gpb.GPModel(gp_coords=coords[:400], cov_function="exponential", likelihood="gaussian")
        >>> gp_model.fit(y=y[:400])
        >>> # Condition the predictions on all observations without re-estimating the parameters
        >>> gp_model.set_conditioning_data(y=y, gp_coords=coords)
        >>> pred = gp_model.predict(gp_coords_pred=coords_test, predict_var=True)
        """
        if self.used_in_gpboost_algorithm:
            raise ValueError("This GPModel is used in a GPBoost model. Call 'set_conditioning_data' on the "
                             "Booster object instead, since the fixed effects of the tree ensemble are needed")
        self._replace_conditioning_data(y=y, group_data=group_data, group_rand_coef_data=group_rand_coef_data,
                                        gp_coords=gp_coords, gp_rand_coef_data=gp_rand_coef_data,
                                        cluster_ids=cluster_ids, X=X, offset=offset, weights=weights,
                                        additional_likelihood_data=additional_likelihood_data)
        return self

    def _replace_conditioning_data(self, y, group_data, group_rand_coef_data, gp_coords, gp_rand_coef_data, cluster_ids,
                                   X, offset, weights, additional_likelihood_data):
        """Replace the data on which predictions are conditioned, see 'set_conditioning_data'. Also used by a
        Booster with this model."""
        y = _format_check_1D_data(y, data_name="y", check_data_type=True, check_must_be_int=False,
                                  convert_to_type=np.float64)
        num_data = y.shape[0]
        if self.iid_model:
            group_data = np.full((num_data, 1), -999)
        group_data_c = None
        if self.num_group_re > 0:
            if group_data is None:
                raise ValueError("The argument 'group_data' is missing")
            group_data, _ = _format_check_data(data=group_data, data_name="group_data", check_data_type=False,
                                               convert_to_type=None)
            if group_data.shape[0] != num_data:
                raise ValueError("Incorrect number of data points in 'group_data'")
            if group_data.shape[1] != self.num_group_re:
                raise ValueError("Number of grouped random effects in 'group_data' is not correct")
            group_data_c = _group_data_to_c_str(group_data)
        group_rand_coef_data_c = None
        if self.num_group_rand_coef > 0:
            group_rand_coef_data = _conditioning_data_matrix(group_rand_coef_data, "group_rand_coef_data", num_data,
                                                             self.num_group_rand_coef)
            group_rand_coef_data_c, _, _ = c_float_array(group_rand_coef_data.flatten(order='F'))
        gp_coords_c = None
        if self.num_gp > 0:
            gp_coords = _conditioning_data_matrix(gp_coords, "gp_coords", num_data, self.dim_coords)
            gp_coords_c, _, _ = c_float_array(gp_coords.flatten(order='F'))
        gp_rand_coef_data_c = None
        if self.num_gp_rand_coef > 0:
            gp_rand_coef_data = _conditioning_data_matrix(gp_rand_coef_data, "gp_rand_coef_data", num_data,
                                                          self.num_gp_rand_coef)
            gp_rand_coef_data_c, _, _ = c_float_array(gp_rand_coef_data.flatten(order='F'))
        X_c = None
        if self.has_covariates:
            X = _conditioning_data_matrix(X, "X", num_data, self.num_covariates_original)
            if self.fidelity_specific_mean:
                X, _ = self._expand_fidelity_specific_covariates(X, gp_coords[:, -1], None, "set_conditioning_data")
            X_c, _, _ = c_float_array(X.flatten(order='F'))
        elif X is not None:
            raise ValueError("Covariate data provided in 'X' but the model has no linear predictor")
        cluster_ids_c = None
        cluster_ids_map_to_int = None
        if cluster_ids is not None:
            cluster_ids = _format_check_1D_data(cluster_ids, data_name="cluster_ids", check_data_type=False,
                                                check_must_be_int=False, convert_to_type=None)
            if cluster_ids.shape[0] != num_data:
                raise ValueError("Incorrect number of data points in 'cluster_ids'")
            cluster_ids_int, cluster_ids_map_to_int = _cluster_ids_to_int(cluster_ids)
            cluster_ids_c = cluster_ids_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        # The map of the labels of the cluster IDs to integers can change, and the cluster IDs of the data for
        #   predictions are thus encoded anew
        cluster_ids_pred_int = None
        if self.cluster_ids_pred is not None:
            cluster_ids_pred_int = _cluster_ids_pred_to_int(self.cluster_ids_pred, cluster_ids_map_to_int)
        offset_c = None
        if offset is not None:
            self._check_format_offset_data(offset, num_data=num_data)
            offset = offset.astype(np.float64)
            offset_c = offset.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        weights_c = None
        if weights is not None:
            weights = _format_check_1D_data(weights, data_name="weights", check_data_type=True,
                                            check_must_be_int=False, convert_to_type=np.float64)
            if weights.shape[0] != num_data:
                raise ValueError("Incorrect number of data points in 'weights'")
            weights_c = weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        num_additional_likelihood_data = 0
        additional_likelihood_data_c = None
        if additional_likelihood_data is not None:
            additional_likelihood_data = _format_check_data(additional_likelihood_data,
                                                            data_name="additional_likelihood_data",
                                                            convert_to_type=np.float64)[0]
            if additional_likelihood_data.shape[0] != num_data:
                raise ValueError("Incorrect number of data points in 'additional_likelihood_data'")
            additional_likelihood_data = np.asfortranarray(additional_likelihood_data)
            num_additional_likelihood_data = additional_likelihood_data.shape[1]
            additional_likelihood_data_c = additional_likelihood_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _safe_call(_LIB.GPB_SetConditioningData(
            self.handle,
            ctypes.c_int(num_data),
            cluster_ids_c,
            group_data_c,
            group_rand_coef_data_c,
            gp_coords_c,
            gp_rand_coef_data_c,
            weights_c,
            ctypes.c_int(num_additional_likelihood_data),
            additional_likelihood_data_c,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c,
            offset_c))
        if cluster_ids_pred_int is not None:
            # Only the cluster IDs are replaced: None and -1 leave the other data and the settings unchanged
            _safe_call(_LIB.GPB_SetPredictionData(
                self.handle,
                ctypes.c_int(cluster_ids_pred_int.shape[0]),
                cluster_ids_pred_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                None, None, None, None, None, None,
                ctypes.c_int(-1), ctypes.c_double(-1.), ctypes.c_int(-1), ctypes.c_int(-1), None,
                ctypes.c_double(-1.), ctypes.c_double(-1.)))
        self.num_data = num_data
        self.cluster_ids_map_to_int = cluster_ids_map_to_int
        if self.num_group_re > 0:
            self.nb_groups = _num_groups(group_data)
        if not self.free_raw_data:
            self.group_data = deepcopy(group_data)
            self.group_rand_coef_data = deepcopy(group_rand_coef_data)
            self.gp_coords = deepcopy(gp_coords)
            self.gp_rand_coef_data = deepcopy(gp_rand_coef_data)
            self.cluster_ids = deepcopy(cluster_ids)
            self.weights = deepcopy(weights)
            self.additional_likelihood_data = deepcopy(additional_likelihood_data)
        self.has_offset = offset is not None
        if self.model_has_been_loaded_from_saved_file:
            self.y_loaded_from_file = y
        # Statistics of the estimation such as the log-likelihood refer to the data used for estimating the parameters
        self.model_fitted = False
        self.conditioning_data_has_been_set = True

    def _loaded_cov_pars(self):
        """Covariance parameters with which a model that has been loaded from a file makes predictions. A Booster sets
        them to those of the iteration whose trees are used."""
        # Older versions could save the standard errors in a second row
        if len(self.cov_pars_loaded_from_file.shape) == 2:
            return self.cov_pars_loaded_from_file[0]
        return self.cov_pars_loaded_from_file

    def _get_response_data(self):
        """Get response variable data.
        Returns
        -------
        y : a numpy array with the response variable data
        """

        y = np.zeros(self.num_data, dtype=np.float64)
        _safe_call(_LIB.GPB_GetResponseData(
            self.handle,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        return y

    def _get_covariate_data(self):
        """Get covariate data.
        Returns
        -------
        y : a numpy array with the response variable data
        """

        if not self.has_covariates:
            raise ValueError("Model has no covariate data for linear predictor")
        covariate_data = np.zeros(self.num_data * self.num_covariates, dtype=np.float64)
        _safe_call(_LIB.GPB_GetCovariateData(
            self.handle,
            covariate_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        covariate_data = covariate_data.reshape((self.num_data, self.num_covariates), order='F')
        return covariate_data

    def _check_format_offset_data(self, offset, num_data=None):
        """Checks format of offset data.
        Parameters
        ----------
        offset : numpy 1-D array
            Additional fixed effects contributions that are added to the linear predictor (= offset).
            The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
        num_data : int or None, optional (default=None)
            Number of data points (if None, the number of training data points)
        """
        if num_data is None:
            num_data = self.num_data
        if not isinstance(offset, np.ndarray):
                raise ValueError("'offset' needs to be a numpy.ndarray")
        if len(offset.shape) != 1:
            raise ValueError("'offset' needs to be a vector / one-dimensional numpy.ndarray ")
        if offset.shape[0] != (num_data * self.num_sets_fe):
            raise ValueError("Incorrect length of 'offset'. Expected "
                             f"{num_data * self.num_sets_fe} (= {num_data} training data point(s) * "
                             f"{self.num_sets_fe} fixed-effect set(s)), but got {offset.shape[0]}.")

    def _get_offset_data(self):
        """Get offset data.
        Returns
        -------
        offset : a numpy array with the offset data
        """

        if not self.has_offset:
            raise ValueError("Model has no offset data ")
        offset = np.zeros(self.num_data * self.num_sets_fe, dtype=np.float64)
        _safe_call(_LIB.GPB_GetOffsetData(
            self.handle,
            offset.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        return offset

    def _set_offset_data(self, offset):
        """Set offset data.
        Parameters
        ----------
        offset : numpy 1-D array
            Additional fixed effects contributions that are added to the linear predictor (= offset).
            The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
        """

        self.has_offset = True
        self._check_format_offset_data(offset)
        offset_c = offset.astype(np.float64)
        offset_c = offset_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _safe_call(_LIB.GPB_SetOffsetData(
            self.handle,
            offset_c))
        return offset

    def model_to_dict(self, include_response_data=True):
        """Convert a GPModel to a dict for saving.

        Parameters
        ----------
        include_response_data : bool (default=False)
            If true, the response variable data is also included in the dict

        Returns
        -------
        model_dict : dict
            GPModel in dict format.
        """

        if (self.free_raw_data):
            raise ValueError("cannot convert to json when free_raw_data has been set to True")

        model_dict = {}
        # Parameters
        model_dict["params"] = self._get_optim_params()
        model_dict["likelihood"] = self._get_likelihood_name()
        model_dict["likelihood_additional_param"] = self.likelihood_additional_param
        if self.model_has_been_loaded_from_saved_file:
            model_dict["cov_pars"] = self._loaded_cov_pars()
        else:
            model_dict["cov_pars"] = self.get_cov_pars(format_pandas=False)
        model_dict["params"]["init_cov_pars"] = model_dict["cov_pars"]
        # Response data
        if include_response_data:
            model_dict["y"] = self._get_response_data()
        # Offset data
        model_dict["has_offset"] = self.has_offset
        if self.has_offset:
            model_dict["offset"] = self._get_offset_data()
        # Random effects / GP data
        model_dict["group_data"] = self.group_data
        model_dict["nb_groups"] = self.nb_groups
        model_dict["group_rand_coef_data"] = self.group_rand_coef_data
        model_dict["gp_coords"] = self.gp_coords
        model_dict["gp_rand_coef_data"] = self.gp_rand_coef_data
        model_dict["ind_effect_group_rand_coef"] = self.ind_effect_group_rand_coef
        model_dict["drop_intercept_group_rand_effect"] = self.drop_intercept_group_rand_effect
        model_dict["cluster_ids"] = self.cluster_ids
        model_dict["num_neighbors"] = self.num_neighbors
        model_dict["vecchia_ordering"] = self.vecchia_ordering
        model_dict["cov_function"] = self.cov_function
        model_dict["fidelity_specific_mean"] = self.fidelity_specific_mean
        model_dict["cov_fct_shape"] = self.cov_fct_shape
        model_dict["cov_fct_order"] = self.cov_fct_order
        model_dict["gp_approx"] = self.gp_approx
        model_dict["matrix_inversion_method"] = self.matrix_inversion_method
        model_dict["weights"] = self.weights
        model_dict["additional_likelihood_data"] = self.additional_likelihood_data
        model_dict["likelihood_learning_rate"] = self.likelihood_learning_rate
        model_dict["cov_fct_taper_range"] = self.cov_fct_taper_range
        model_dict["cov_fct_taper_shape"] = self.cov_fct_taper_shape
        model_dict["num_ind_points"] = self.num_ind_points
        model_dict["cover_tree_radius"] = self.cover_tree_radius
        model_dict["ind_points_selection"] = self.ind_points_selection
        model_dict["seed"] = self.seed
        model_dict["num_parallel_threads"] = self.num_parallel_threads
        model_dict["GPU_use"] = self.GPU_use
        model_dict["num_sets_re"] = self.num_sets_re
        model_dict["num_sets_fe"] = self.num_sets_fe
        # Covariate data
        model_dict["has_covariates"] = self.has_covariates
        if self.has_covariates:
            model_dict["coefs"] = self.get_coef(format_pandas=False)
            model_dict["params"]["init_coef"] = model_dict["coefs"]
            model_dict["num_coef"] = self.num_coef
            model_dict["num_covariates"] = self.num_covariates
            model_dict["num_covariates_original"] = self.num_covariates_original
            model_dict["X"] = self._get_covariate_data()
        # Additional likelihood parameters (e.g., shape parameter for a a gamma or negative binomial likelihood)
        model_dict["params"]["init_aux_pars"] = self.get_aux_pars(format_pandas=False)
        # Note: for simplicity, this is put into 'init_aux_pars'. When loading the model, 'init_aux_pars' are correctly set
        model_dict["model_fitted"] = self.model_fitted
        if self.model_fitted:
            model_dict["current_neg_log_likelihood"] = self.get_current_neg_log_likelihood()
        model_dict["conditioning_data_has_been_set"] = self.conditioning_data_has_been_set
        return model_dict

    def save_model(self, filename):
        """Save a GPModel to file.

        Parameters
        ----------
        filename : string
            Filename to save a GPModel.

        Returns
        -------
        self : GPModel
            Returns self.

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y, X=X)
        >>> gp_model.save_model('gp_model.json')
        """

        if (self.free_raw_data):
            raise ValueError("Cannot save when free_raw_data has been set to True")
        model_dict = self.model_to_dict()
        with open(filename, 'w+') as f:
            json.dump(model_dict, f, default=json_default_with_numpy)
        return self

    def _get_likelihood_name(self):
        buffer_len = 1 << 20
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(*[ctypes.addressof(string_buffer)])
        tmp_out_len = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetLikelihoodName(
            self.handle,
            ptr_string_buffer,
            ctypes.byref(tmp_out_len)))
        ret = string_buffer.value.decode()
        return ret

    def _set_used_in_gpboost_algorithm(self):
        # Standard errors of covariance and auxiliary parameters cannot be calculated for a model that is used
        #   in the GPBoost algorithm since they require the fixed effects given by the tree ensemble
        self.used_in_gpboost_algorithm = True
        _safe_call(_LIB.GPB_SetUsedInGPBoostAlgorithm(self.handle))

    def _set_likelihood(self, likelihood):
        self.__update_cov_par_names(likelihood)
        _safe_call(_LIB.GPB_SetLikelihood(
            self.handle,
            c_str(likelihood)))
    
    def _can_calculate_standard_errors_cov_pars(self):
        if self._get_likelihood_name() == "asymmetric_laplace":
            return False  # no standard errors for quantile regression, see '_can_calculate_standard_errors_coef'
        out = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_CanCalculateStandardErrorsCovPars(
            self.handle,
            ctypes.byref(out)))
        return bool(out.value)

    def _can_calculate_standard_errors_aux_pars(self):
        if self._get_likelihood_name() == "asymmetric_laplace":
            return False  # no standard errors for quantile regression, see '_can_calculate_standard_errors_coef'
        out = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_CanCalculateStandardErrorsAuxPars(
            self.handle,
            ctypes.byref(out)))
        return bool(out.value)

    # For quantile regression ("asymmetric_laplace"), no standard errors are calculated: the (approximate)
    #   marginal likelihood is a pseudo-likelihood which is not smooth, and standard errors obtained from its
    #   (approximated) Hessian are not valid. Standard errors also depend on the data used for estimating the
    #   parameters, which is not in the model anymore after 'set_conditioning_data'
    def _can_calculate_standard_errors_coef(self):
        return self._get_likelihood_name() != "asymmetric_laplace" and not self.conditioning_data_has_been_set

    def _get_convergence_status(self):
        convergence_status = ctypes.c_int(0)
        _safe_call(_LIB.GPB_GetConvergenceStatus(
            self.handle,
            ctypes.byref(convergence_status)))
        return convergence_status.value

    def _get_num_optim_iter(self):
        num_it = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetNumIt(
            self.handle,
            ctypes.byref(num_it)))
        return num_it.value

    def _get_num_cg_steps(self):
        num_it = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetNumCGSteps(
            self.handle,
            ctypes.byref(num_it)))
        return num_it.value
    
    def _get_num_cg_steps_tridiag(self):
        num_it = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetNumCGStepsTridiag(
            self.handle,
            ctypes.byref(num_it)))
        return num_it.value

    def _get_num_mode_finding_steps(self):
        num_it = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetNumModeFindingSteps(
            self.handle,
            ctypes.byref(num_it)))
        return num_it.value

    def _get_num_aux_pars(self):
        num_aux_pars = ctypes.c_int64(0)
        _safe_call(_LIB.GPB_GetNumAuxPars(
            self.handle,
            ctypes.byref(num_aux_pars)))
        return num_aux_pars.value

    def get_current_neg_log_likelihood(self):
        """Get the current value of the negative log-likelihood

        Returns
        -------
        result : the current value of the negative log-likelihood

        Example
        -------
        >>> gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        >>> gp_model.fit(y=y)
        >>> gp_model.get_current_neg_log_likelihood()
        """

        if self.model_has_been_loaded_from_saved_file:
            return self.current_neg_log_likelihood_loaded_from_file
        else:        
            negll = ctypes.c_double(0)
            _safe_call(_LIB.GPB_GetCurrentNegLogLikelihood(
                self.handle,
                ctypes.byref(negll)))

            return negll.value
