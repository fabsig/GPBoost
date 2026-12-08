# coding: utf-8
"""Tests of the BLAS library that is used for dense matrix calculations."""
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_info, threadpool_limits

import gpboost as gpb
from gpboost.basic import GPBoostError


def restore_blas(blas_before):
    """Restore whether the BLAS library is used as it was before a test."""
    if blas_before == "builtin":
        gpb.set_blas("builtin")
    else:
        gpb.set_blas("auto")


def run_in_new_process(code, environment_variables):
    """Run Python code in a new process and return its output.

    GPBoost and OpenBLAS read the environment variables GPBOOST_BLAS and OPENBLAS_NUM_THREADS when
    they are loaded, so they are set for a new process.
    """
    env = {name: value for name, value in os.environ.items()
           if name not in ("GPBOOST_BLAS", "OPENBLAS_NUM_THREADS")}
    env.update(environment_variables)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_blas_can_be_queried_and_switched_off():
    blas_before = gpb.get_blas()
    try:
        assert isinstance(blas_before, str)
        gpb.set_blas("builtin")
        assert gpb.get_blas() == "builtin"
        gpb.set_blas("auto")
        assert gpb.get_blas() == "builtin" or gpb.get_blas().startswith(("OpenBLAS", "Intel", "Accelerate"))
        with pytest.raises(GPBoostError):
            gpb.set_blas("openblas")
        with pytest.raises(ValueError):
            gpb.set_blas(1)
    finally:
        restore_blas(blas_before)


def test_environment_variable_keeps_gpboost_from_using_a_blas_library():
    code = "import gpboost as gpb; print(gpb.get_blas()); gpb.set_blas('auto'); print(gpb.get_blas())"
    assert run_in_new_process(code, {"GPBOOST_BLAS": "builtin"}).splitlines()[-2:] == ["builtin", "builtin"]
    # "auto" is the default, and other values are ignored with a warning
    blas_default = run_in_new_process(code, {}).splitlines()[-1]
    assert run_in_new_process(code, {"GPBOOST_BLAS": "auto"}).splitlines()[-1] == blas_default
    output_invalid_value = run_in_new_process(code, {"GPBOOST_BLAS": "openblas"})
    assert output_invalid_value.splitlines()[-1] == blas_default
    assert "environment variable GPBOOST_BLAS is ignored" in output_invalid_value


def test_openblas_that_started_with_fewer_threads_than_the_model_uses():
    # OpenBLAS before version 0.3.29 (e.g., the one of scipy 1.15) crashes with a segmentation fault when its
    # number of threads is raised above the one it started with, so GPBoost does not raise it for these
    # versions. The model uses four threads, more than the one of OpenBLAS also on a machine with fewer cores,
    # and n = 900 is large enough that OpenBLAS uses the threads of the model for the Cholesky factorization
    code = "\n".join([
        "import numpy as np",
        "import gpboost as gpb",
        "rng = np.random.default_rng(1)",
        "n = 900",
        "gp_model = gpb.GPModel(gp_coords=rng.uniform(size=(n, 2)), cov_function='exponential',",
        "                       num_parallel_threads=4)",
        "print(repr(gp_model.neg_log_likelihood(cov_pars=np.array([0.5, 1., 0.2]), y=rng.normal(size=n))))",
    ])
    nll_one_openblas_thread = float(run_in_new_process(code, {"OPENBLAS_NUM_THREADS": "1"}).splitlines()[-1])
    nll = float(run_in_new_process(code, {}).splitlines()[-1])
    assert abs(nll_one_openblas_thread - nll) / abs(nll) < 1e-10


def test_blas_library_and_builtin_code_agree_for_an_exact_gaussian_process():
    # Large enough that OpenBLAS uses several threads for the Cholesky factorization and the inverse, see
    # include/GPBoost/blas_backend.h
    n = 900
    n_pred = 50
    rng = np.random.default_rng(1)
    coords_all = rng.uniform(size=(n + n_pred, 2))
    cov_pars = np.array([0.3, 1., 0.1])  # error variance, marginal variance, range
    Sigma_all = cov_pars[1] * np.exp(-cdist(coords_all, coords_all) / cov_pars[2])
    Sigma = Sigma_all[:n, :n] + cov_pars[0] * np.eye(n)
    L = np.linalg.cholesky(Sigma)
    y = L @ rng.normal(size=n)
    # Negative log-likelihood and predictive distribution calculated with numpy
    L_inv_y = np.linalg.solve(L, y)
    nll_exact = np.sum(np.log(np.diag(L))) + 0.5 * np.sum(L_inv_y ** 2) + n / 2 * np.log(2 * np.pi)
    L_inv_Sigma_cross_t = np.linalg.solve(L, Sigma_all[:n, n:])
    pred_mean_exact = L_inv_Sigma_cross_t.T @ L_inv_y
    pred_cov_exact = (Sigma_all[n:, n:] + cov_pars[0] * np.eye(n_pred) -
                      L_inv_Sigma_cross_t.T @ L_inv_Sigma_cross_t)
    blas_before = gpb.get_blas()
    results = {}
    try:
        for blas in ["auto", "builtin"]:
            gpb.set_blas(blas)
            gp_model = gpb.GPModel(gp_coords=coords_all[:n], cov_function="exponential")
            nll = gp_model.neg_log_likelihood(cov_pars=cov_pars, y=y)
            assert abs(nll - nll_exact) / abs(nll_exact) < 1e-10
            pred = gp_model.predict(y=y, gp_coords_pred=coords_all[n:], cov_pars=cov_pars,
                                    predict_cov_mat=True, predict_response=True)
            assert np.max(np.abs(pred['mu'] - pred_mean_exact)) < 1e-10
            assert np.max(np.abs(pred['cov'] - pred_cov_exact)) < 1e-10
            # The gradient and the standard errors use the inverse of the covariance matrix
            gp_model.fit(y=y)
            results[blas] = gp_model.get_cov_pars(std_err=True).values
    finally:
        restore_blas(blas_before)
    # The estimates differ at most by the accuracy of the optimization
    assert np.max(np.abs(results["auto"] - results["builtin"])) < 1e-5


def test_concurrent_calls_restore_the_number_of_threads_of_openblas():
    # OpenBLAS with its own threads (e.g., the one of scipy) has one number of threads for the whole process, which
    # GPBoost sets for its calls. Overlapping calls from several threads have to restore the number set before them
    if gpb.get_blas() == "builtin":
        pytest.skip("GPBoost does not use OpenBLAS")
    rng = np.random.default_rng(1)
    # OpenBLAS uses one thread for n = 300 and the threads of the model for n = 900
    data = [(rng.uniform(size=(n, 2)), rng.normal(size=n)) for n in (300, 900)]
    errors = []

    def evaluate_likelihoods(num_parallel_threads):
        try:
            for coords, y in 6 * data:
                gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential",
                                       num_parallel_threads=num_parallel_threads)
                gp_model.neg_log_likelihood(cov_pars=np.array([0.5, 1., 0.2]), y=y)
        except Exception as e:  # an exception in a thread does not fail the test by itself
            errors.append(e)

    with threadpool_limits(limits=5, user_api="blas"):
        num_threads_before = [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"]
        threads = [threading.Thread(target=evaluate_likelihoods, args=(k,)) for k in (1, 2, 3, 4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        num_threads_after = [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"]
    assert errors == []
    assert num_threads_after == num_threads_before
