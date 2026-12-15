# coding: utf-8
"""API tests for GPModel.

These deliberately check the API contract - shapes, keys, types, round trips,
error handling - and only loose statistical recovery of the simulated variance
parameters. They are not a port of the R test suite and they carry no expected
values computed on a reference platform, because such values do not reproduce
bit-wise across compilers and would turn every rebuild into a golden update.

The model classes covered are chosen so that the sparse Cholesky paths are
exercised as well: crossed grouped random effects, tapering, FITC and Vecchia.
"""
import copy
import json
import pickle

import numpy as np
import pytest

import gpboost as gpb


def _sim_grouped(n=500, n_groups=50, sigma2_re=0.5, sigma2_err=0.25, seed=1):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_groups), n // n_groups)
    b = rng.normal(scale=np.sqrt(sigma2_re), size=n_groups)
    eps = rng.normal(scale=np.sqrt(sigma2_err), size=len(group))
    return group, b[group] + eps


def _sim_coords(n=200, seed=2):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(size=(n, 2))
    # a smooth field, so that a spatial model has something to find
    b = np.sin(6 * coords[:, 0]) + np.cos(5 * coords[:, 1])
    y = b + rng.normal(scale=0.3, size=n)
    return coords, y


# ---------------------------------------------------------------- basic API

def test_grouped_random_effects_fit_predict():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)

    cov_pars = gp_model.get_cov_pars()
    assert np.asarray(cov_pars).size >= 2          # error variance and group variance
    assert np.all(np.asarray(cov_pars, dtype=float) > 0)
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())

    group_test = np.array([0, 1, 2])
    pred = gp_model.predict(group_data_pred=group_test, predict_var=True)
    assert set(["mu", "var", "cov"]).issubset(pred.keys())
    assert pred["mu"].shape == (3,)
    assert pred["var"].shape == (3,)
    assert np.all(pred["var"] > 0)
    assert np.all(np.isfinite(pred["mu"]))


def test_recovers_simulated_variances_roughly():
    # loose on purpose: this guards against a broken factorization, not against
    # small numerical differences between compilers
    group, y = _sim_grouped(n=2000, n_groups=200, sigma2_re=0.8, sigma2_err=0.2, seed=7)
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    pars = np.asarray(gp_model.get_cov_pars(), dtype=float).ravel()
    err_var, re_var = pars[0], pars[1]
    assert 0.1 < err_var < 0.4
    assert 0.4 < re_var < 1.4


def test_linear_fixed_effects():
    group, y = _sim_grouped()
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(len(y)), rng.normal(size=len(y))])
    y = y + X[:, 1] * 2.0
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y, X=X)

    coef = np.asarray(gp_model.get_coef(), dtype=float).ravel()
    assert coef.size >= 2
    assert abs(coef[1] - 2.0) < 0.3                # slope is well identified


def test_neg_log_likelihood_responds_to_cov_pars():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    nll1 = gp_model.neg_log_likelihood(cov_pars=np.array([0.25, 0.5]), y=y)
    nll2 = gp_model.neg_log_likelihood(cov_pars=np.array([1.0, 2.0]), y=y)
    assert np.isfinite(nll1) and np.isfinite(nll2)
    assert nll1 != nll2

    # the fitted optimum must not be worse than an arbitrary starting point
    gp_model.fit(y=y)
    assert gp_model.get_current_neg_log_likelihood() <= max(nll1, nll2) + 1e-6


# --------------------------------------------------- sparse Cholesky paths

def test_two_crossed_grouped_random_effects():
    # no Gaussian process, so this is a sparse Cholesky
    rng = np.random.default_rng(11)
    n, m = 2000, 100
    g1 = rng.integers(0, m, n)
    g2 = rng.integers(0, m, n)
    y = (rng.normal(scale=0.7, size=m)[g1] + rng.normal(scale=0.7, size=m)[g2]
         + rng.normal(scale=0.5, size=n))
    group = np.column_stack([g1, g2])

    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    pars = np.asarray(gp_model.get_cov_pars(), dtype=float).ravel()
    assert pars.size >= 3                          # error variance and two group variances
    assert np.all(pars > 0)

    pred = gp_model.predict(group_data_pred=np.column_stack([[0, 1], [0, 1]]),
                            predict_var=True)
    assert pred["mu"].shape == (2,)
    assert np.all(pred["var"] > 0)


@pytest.mark.parametrize("gp_approx,kwargs", [
    ("none", {}),
    ("vecchia", {"num_neighbors": 15}),
    ("tapering", {"cov_fct_taper_shape": 0, "cov_fct_taper_range": 0.3}),
    ("fitc", {"num_ind_points": 50}),
])
def test_gp_approximations(gp_approx, kwargs):
    coords, y = _sim_coords()
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential",
                           likelihood="gaussian", gp_approx=gp_approx, **kwargs)
    gp_model.fit(y=y, params={"maxit": 20})
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())
    assert np.all(np.asarray(gp_model.get_cov_pars(), dtype=float) > 0)

    coords_test = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.2]])
    pred = gp_model.predict(gp_coords_pred=coords_test, predict_var=True)
    assert pred["mu"].shape == (3,)
    assert np.all(pred["var"] > 0)


def test_cuda_available_returns_a_bool():
    assert isinstance(gpb.cuda_available(), bool)


def test_gpu_operation_counts_returns_the_counts_of_all_kinds_of_operations_and_resets_them():
    counts = gpb.gpu_operation_counts(reset=True)
    assert list(counts) == ["neighbor_search", "matrix_products", "triangular_solves", "sparse_cholesky",
                            "sparse_operator_assembly", "cg", "slq"]
    assert all(0 <= count["completed"] <= count["attempted"] for count in counts.values())
    assert all(count["attempted"] == 0 for count in gpb.gpu_operation_counts().values())


@pytest.mark.skipif(not gpb.cuda_available(), reason="needs a CUDA build and a CUDA device")
@pytest.mark.parametrize("case", ["grid", "lattice_20d", "vif_residual_correlation", "vif_copies", "space_time_gneiting",
                                  "vif_space_time_gneiting", "vif_gaussian", "vif_gaussian_ard",
                                  "vif_powered_exponential"])
def test_gpu_neighbor_search_finds_the_same_neighbors(case):
    # With GPU_use = True, a CUDA build searches the nearest neighbors for many coordinates (the lattice) and those with
    # the largest residual correlations of VIF (Matern, Gneiting, Gaussian, and powered exponential) for the later
    # points on the GPU, and the likelihood and the predictions are then the same as without the GPU. The other cases
    # are searched on the CPU in both models.
    # The grid and the lattice have many equal distances, which all searches break by the index, and the absolute residual
    # correlations of the copies of a point can exceed one by rounding errors, which all searches set to one
    rng = np.random.default_rng(5)
    n, n_pred = 1500, 50
    model_args = {"gp_approx": "vecchia", "num_neighbors": 10, "vecchia_ordering": "none",
                  "cov_function": "matern", "cov_fct_shape": 1.5}
    cov_pars = np.array([0.1, 1., 0.2])
    if case == "grid":
        grid = np.array([(i, j) for i in range(40) for j in range(40)], dtype=float) / 40
        coords = grid[rng.permutation(len(grid))[:n + n_pred]]
    elif case == "lattice_20d":
        coords = rng.integers(0, 4, size=(n + n_pred, 20)).astype(float)
        model_args["cov_function"] = "exponential"
        del model_args["cov_fct_shape"]
        cov_pars = np.array([0.1, 1., 2.])
    elif case in ("vif_gaussian", "vif_gaussian_ard", "vif_powered_exponential"):
        coords = rng.uniform(size=(n + n_pred, 2))
        model_args.update(gp_approx="vif_correlation_based", num_ind_points=30, cov_function=case[4:])
        del model_args["cov_fct_shape"]
        if case == "vif_gaussian_ard":
            cov_pars = np.array([0.1, 1., 0.2, 0.3])
        if case == "vif_powered_exponential":
            model_args["cov_fct_shape"] = 1.2
    elif case in ("vif_residual_correlation", "vif_copies"):
        coords = rng.uniform(size=(n + n_pred, 2))
        if case == "vif_copies":
            # fewer copies than neighbors among the points that the GPU searches
            coords[1200:1205] = coords[1199]
        model_args.update(gp_approx="vif_correlation_based", num_ind_points=30)
    else:
        coords = np.column_stack([rng.integers(1, 21, size=n + n_pred), rng.uniform(size=(n + n_pred, 2))])
        model_args["cov_function"] = "space_time_gneiting"
        del model_args["cov_fct_shape"]
        if case == "vif_space_time_gneiting":
            model_args.update(gp_approx="vif_correlation_based", num_ind_points=30)
        # error variance, sigma2, a, c, alpha, nu, beta, delta
        cov_pars = np.array([0.1, 1., 1., 0.5, 0.5, 1.5, 0.5, 0.5])
    y = np.sin(4 * coords[:, -1]) + rng.normal(scale=0.3, size=n + n_pred)
    results = []
    gpb.gpu_operation_counts(reset=True)
    for GPU_use in (False, True):
        gp_model = gpb.GPModel(gp_coords=coords[:n], likelihood="gaussian", GPU_use=GPU_use, **model_args)
        nll = gp_model.neg_log_likelihood(cov_pars=cov_pars, y=y[:n])
        pred = gp_model.predict(y=y[:n], gp_coords_pred=coords[n:], cov_pars=cov_pars, predict_var=True)
        results.append(np.concatenate([[nll], pred["mu"], pred["var"]]))
    np.testing.assert_allclose(results[1], results[0], rtol=1e-8, atol=1e-10)
    searches = gpb.gpu_operation_counts()["neighbor_search"]
    assert searches["completed"] == searches["attempted"]
    assert (searches["completed"] > 0) == (case not in ("grid", "space_time_gneiting"))


@pytest.mark.parametrize("gp_approx", ["none", "fitc", "full_scale_vecchia", "vecchia"])
def test_predict_after_a_fit_with_maxit_zero(gp_approx):
    # A fit with maxit = 0 sets the parameters to their initial values without factorizing the covariance matrix, and the
    # predictions stopped with an error for the approximations that do not factorize it in the prediction
    coords, y = _sim_coords()
    X = np.column_stack([np.ones(len(y)), np.random.default_rng(4).uniform(size=len(y))])
    coords_pred = np.array([[0.2, 0.3], [0.5, 0.6], [0.8, 0.1]])
    X_pred = np.column_stack([np.ones(3), [0.1, 0.5, 0.9]])
    cov_pars = np.array([0.1, 1., 0.2])
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", likelihood="gaussian", gp_approx=gp_approx,
                           num_ind_points=20)
    gp_model.fit(y=y, X=X, params={"maxit": 0, "init_cov_pars": cov_pars, "init_coef": np.array([0., 1.])})
    pred = gp_model.predict(y=y, gp_coords_pred=coords_pred, X_pred=X_pred, predict_var=True)
    pred_cov_pars = gp_model.predict(y=y, gp_coords_pred=coords_pred, X_pred=X_pred, predict_var=True, cov_pars=cov_pars)
    np.testing.assert_allclose(pred["mu"], pred_cov_pars["mu"], rtol=1e-12)
    np.testing.assert_allclose(pred["var"], pred_cov_pars["var"], rtol=1e-12)




@pytest.mark.parametrize("gp_approx,kwargs,deterministic", [
    ("none", {}, True),
    ("fitc", {"num_ind_points": 8, "ind_points_selection": "random"}, True),
    ("full_scale_tapering", {"num_ind_points": 8, "ind_points_selection": "random",
                             "cov_fct_taper_range": 1e6, "cov_fct_taper_shape": 2}, False),
    ("vecchia", {"num_neighbors": 20, "vecchia_ordering": "none"}, True),
    ("full_scale_vecchia", {"num_ind_points": 8, "ind_points_selection": "random",
                            "num_neighbors": 20, "vecchia_ordering": "none"}, True),
])
def test_predict_for_a_cluster_without_observed_data(gp_approx, kwargs, deterministic):
    """A cluster in 'cluster_ids_pred' that does not occur in 'cluster_ids' has no observed data.

    The predictive distribution is then the prior, i.e. the mean is zero, the variance of the latent
    process is the marginal variance and the variance of the response additionally contains the nugget
    effect. This has to hold for every approximation. Predicting for such a cluster must not change the
    model, i.e. the predictions for the observed clusters stay the same. The predictive variances of
    'full_scale_tapering' are not deterministic (repeating the same prediction for the same model gives
    slightly different variances), hence the flag 'deterministic'.
    """
    coords, y = _sim_coords(n=100)
    cluster_ids = np.repeat([0, 1], 50)
    rng = np.random.default_rng(7)
    coords_pred = rng.uniform(size=(30, 2))
    cluster_ids_pred = np.tile([0, 1, 2], 10)      # cluster 2 has not been observed
    is_new = cluster_ids_pred == 2
    cov_pars = np.array([0.1, 1.3, 0.2])           # error variance, marginal variance, range

    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", likelihood="gaussian",
                           gp_approx=gp_approx, cluster_ids=cluster_ids, **kwargs)
    pred = gp_model.predict(y=y, cov_pars=cov_pars, gp_coords_pred=coords_pred,
                            cluster_ids_pred=cluster_ids_pred, predict_var=True,
                            predict_response=False)
    np.testing.assert_allclose(pred["mu"][is_new], 0.0, atol=1e-10)
    np.testing.assert_allclose(pred["var"][is_new], cov_pars[1], atol=1e-3)

    pred_resp = gp_model.predict(y=y, cov_pars=cov_pars, gp_coords_pred=coords_pred,
                                 cluster_ids_pred=cluster_ids_pred, predict_var=True,
                                 predict_response=True)
    np.testing.assert_allclose(pred_resp["mu"][is_new], 0.0, atol=1e-10)
    np.testing.assert_allclose(pred_resp["var"][is_new], cov_pars[1] + cov_pars[0], atol=1e-3)

    pred_obs = gp_model.predict(y=y, cov_pars=cov_pars, gp_coords_pred=coords_pred[~is_new],
                                cluster_ids_pred=cluster_ids_pred[~is_new], predict_var=True,
                                predict_response=False)
    np.testing.assert_allclose(pred["mu"][~is_new], pred_obs["mu"], atol=1e-10)
    if deterministic:
        np.testing.assert_allclose(pred["var"][~is_new], pred_obs["var"], atol=1e-10)


@pytest.mark.parametrize("cov_function,kwargs,cov_pars", [
    ("space_time_gneiting", {"ind_points_selection": "space_time_kmeans++"}, [0.1, 1., 0.5, 80., 0.5, 1.5, 0.9, 0.1]),
    ("space_time_gneiting_powered_exponential", {"ind_points_selection": "space_time_kmeans++"}, [0.1, 1., 0.5, 80., 0.5, 0.7, 0.9, 0.1]),
    ("matern", {"cov_fct_shape": 1.5}, [0.1, 1., 0.05]),
    ("matern_ard", {"cov_fct_shape": 1.5}, [0.1, 1., 0.05, 0.1, 0.15]),
])
def test_vif_residual_correlation_neighbors_of_many_and_few_prediction_points(cov_function, kwargs, cov_pars):
    # The neighbors with the largest residual correlations are found with a k-d tree for these 500 prediction points and
    # with brute force for fewer than 128 points. With neighbors among the observed points only, the predictions do not
    # depend on the other prediction points
    rng = np.random.default_rng(3)
    if cov_function.startswith("space_time_gneiting"):
        locations = rng.uniform(size=(150, 2))
        coords = np.column_stack([np.repeat(np.arange(1., 21.), 150), np.tile(locations, (20, 1))])
        coords_pred = np.column_stack([rng.integers(1, 22, size=500), rng.uniform(size=(500, 2))])
    else:
        dim = 3 if cov_function == "matern_ard" else 2
        coords = rng.uniform(size=(3000, dim))
        coords_pred = rng.uniform(size=(500, dim))
    y = rng.normal(size=len(coords))
    cov_pars = np.array(cov_pars)
    gp_model = gpb.GPModel(gp_coords=coords, cov_function=cov_function,
                           gp_approx="full_scale_vecchia_correlation_based", num_ind_points=20, num_neighbors=20,
                           **kwargs)
    pred = gp_model.predict(y=y, gp_coords_pred=coords_pred, cov_pars=cov_pars, predict_var=True)
    for first in range(0, 500, 100):
        pred_part = gp_model.predict(y=y, gp_coords_pred=coords_pred[first:first + 100], cov_pars=cov_pars,
                                     predict_var=True)
        np.testing.assert_allclose(pred["mu"][first:first + 100], pred_part["mu"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(pred["var"][first:first + 100], pred_part["var"], rtol=1e-10)

@pytest.mark.parametrize("likelihood", ["bernoulli_probit", "poisson", "gamma"])
def test_non_gaussian_likelihoods(likelihood):
    # these run the Laplace approximation, i.e. the mode finding
    rng = np.random.default_rng(23)
    group, lin_pred = _sim_grouped(n=600, n_groups=60, seed=5)
    if likelihood == "bernoulli_probit":
        y = (rng.uniform(size=len(lin_pred)) < 0.5 + 0.2 * np.sign(lin_pred)).astype(float)
    elif likelihood == "poisson":
        y = rng.poisson(np.exp(lin_pred - 0.5)).astype(float)
    else:
        y = rng.gamma(shape=2.0, scale=np.exp(lin_pred) / 2.0)

    gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
    gp_model.fit(y=y, params={"maxit": 20})
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())

    pred = gp_model.predict(group_data_pred=np.array([0, 1]), predict_var=True,
                            predict_response=True)
    assert pred["mu"].shape == (2,)
    assert np.all(np.isfinite(pred["mu"]))


# ------------------------------------------------------------- predictions

def test_predict_cov_mat_is_consistent_with_var():
    coords, y = _sim_coords()
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", likelihood="gaussian")
    gp_model.fit(y=y, params={"maxit": 20})
    coords_test = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.2]])

    pred_cov = gp_model.predict(gp_coords_pred=coords_test, predict_cov_mat=True)
    pred_var = gp_model.predict(gp_coords_pred=coords_test, predict_var=True)

    cov = np.asarray(pred_cov["cov"])
    assert cov.shape == (3, 3)
    np.testing.assert_allclose(cov, cov.T, atol=1e-8)                 # symmetric
    np.testing.assert_allclose(np.diag(cov), pred_var["var"], rtol=1e-6)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-8)                    # positive semi definite


def test_predict_training_data_random_effects():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    re = gp_model.predict_training_data_random_effects()
    arr = np.asarray(re, dtype=float)
    assert arr.shape[0] == len(y)
    assert np.all(np.isfinite(arr))


def test_predict_with_data_set_with_set_prediction_data():
    coords, y = _sim_coords()
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", cluster_ids=np.repeat([1, 2], 100))
    # A call without data does not set data
    gp_model.set_prediction_data(nsim_var_pred=50)
    with pytest.raises(ValueError, match="No data has been set for making predictions"):
        gp_model.predict(use_saved_data=True)
    gp_model.fit(y=y, params={"maxit": 20})
    coords_test = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.2]])
    cluster_ids_test = np.array([1, 2, 2])
    pred = gp_model.predict(gp_coords_pred=coords_test, cluster_ids_pred=cluster_ids_test, predict_var=True)
    gp_model.set_prediction_data(gp_coords_pred=coords_test, cluster_ids_pred=cluster_ids_test)
    # Calls without data or with data for the same number of points keep the data that is not given
    gp_model.set_prediction_data(nsim_var_pred=50)
    gp_model.set_prediction_data(gp_coords_pred=coords_test)
    pred_saved = gp_model.predict(use_saved_data=True, predict_var=True)
    np.testing.assert_allclose(pred_saved["mu"], pred["mu"], rtol=1e-10)
    np.testing.assert_allclose(pred_saved["var"], pred["var"], rtol=1e-10)
    # Data for another number of points replaces all data that has been set before
    gp_model.set_prediction_data(gp_coords_pred=coords[:50])
    with pytest.raises(gpb.basic.GPBoostError, match="Missing cluster_id data"):
        gp_model.predict(use_saved_data=True)


# ------------------------------------------------------ persistence and misc

def test_save_and_load_model_round_trip(tmp_path):
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    group_test = np.array([0, 1, 2])
    pred_before = gp_model.predict(group_data_pred=group_test, predict_var=True)

    fname = str(tmp_path / "gp_model.json")
    gp_model.save_model(fname)
    loaded = gpb.GPModel(model_file=fname)
    pred_after = loaded.predict(group_data_pred=group_test, predict_var=True)

    np.testing.assert_allclose(pred_before["mu"], pred_after["mu"], rtol=1e-10)
    np.testing.assert_allclose(pred_before["var"], pred_after["var"], rtol=1e-10)


@pytest.mark.parametrize("maxit", [-999, 5])
def test_new_fit_of_a_loaded_model_uses_the_saved_maxit(maxit, tmp_path):
    # Loading a model fits it with maxit = 0, and a new fit of the loaded model did not estimate the parameters.
    #   Further, its predictions and its log-likelihood remained those of the saved model
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y, params={"maxit": maxit})
    fname = str(tmp_path / "gp_model.json")
    gp_model.save_model(fname)
    loaded = gpb.GPModel(model_file=fname)
    assert loaded.params["maxit"] == maxit
    # The loaded model starts from the saved estimates
    gp_model.set_optim_params(params={"init_cov_pars": gp_model.get_cov_pars(format_pandas=False)})
    gp_model.fit(y=3 * y)
    loaded.fit(y=3 * y)
    assert loaded._get_num_optim_iter() > 0
    assert loaded._get_num_optim_iter() == gp_model._get_num_optim_iter()
    np.testing.assert_allclose(loaded.get_cov_pars(format_pandas=False), gp_model.get_cov_pars(format_pandas=False),
                               rtol=1e-10)
    np.testing.assert_allclose(loaded.get_current_neg_log_likelihood(), gp_model.get_current_neg_log_likelihood(),
                               rtol=1e-10)
    group_test = np.array([0, 1, 2, -1])
    pred_loaded = loaded.predict(group_data_pred=group_test, predict_var=True)
    pred = gp_model.predict(group_data_pred=group_test, predict_var=True)
    np.testing.assert_allclose(pred_loaded["mu"], pred["mu"], rtol=1e-8)
    np.testing.assert_allclose(pred_loaded["var"], pred["var"], rtol=1e-8)


def test_model_to_dict_round_trip():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    maxit = gp_model.params["maxit"]
    d = gp_model.model_to_dict(include_response_data=True)
    assert isinstance(d, dict) and len(d) > 0

    loaded = gpb.GPModel(model_dict=d)
    group_test = np.array([0, 1])
    np.testing.assert_allclose(
        gp_model.predict(group_data_pred=group_test)["mu"],
        loaded.predict(group_data_pred=group_test)["mu"], rtol=1e-10)
    # Loading set the maximal number of iterations in the dictionary to 0, and this was also the dictionary of the
    #   parameters of the original model
    assert d["params"]["maxit"] == maxit
    assert gp_model.params["maxit"] == maxit
    assert gpb.GPModel(model_dict=d).params["maxit"] == maxit


@pytest.mark.parametrize("loaded", [False, True])
def test_fit_without_offset_replaces_the_offset_of_a_previous_fit(loaded):
    # The predictions of a model that is fitted again without an offset used the offset of the previous fit
    group, y = _sim_grouped()
    offset = np.sin(group)
    group_test = np.array([0, 1])
    pred = []
    for offset_refit in (None, np.zeros(len(y))):
        gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
        gp_model.fit(y=y + offset, offset=offset)
        if loaded:
            gp_model = gpb.GPModel(model_dict=gp_model.model_to_dict())
        gp_model.fit(y=y, offset=offset_refit)
        assert gp_model.model_to_dict()["has_offset"] == (offset_refit is not None)
        pred.append(gp_model.predict(group_data_pred=group_test)["mu"])
    np.testing.assert_allclose(pred[0], pred[1], rtol=1e-10)


def _sim_several_fe_predictors(n=200, n_groups=20, seed=11):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_groups), n // n_groups)
    X = np.column_stack((np.ones(n), rng.uniform(size=n)))
    b = rng.normal(scale=np.sqrt(0.5), size=n_groups)
    mean = X @ np.array([0.3, 0.7]) + b[group]
    # second fixed effects predictor: the log-variance / log-shape
    log_scale = X @ np.array([-0.5, 1.2])
    y = {"gaussian_heteroscedastic": mean + rng.normal(size=n) * np.exp(0.5 * log_scale),
         "gamma_varying_shape": rng.gamma(shape=np.exp(log_scale), scale=np.exp(mean - log_scale))}
    return group, X, y


@pytest.mark.parametrize("likelihood,num_sets_fe", [("gamma_varying_shape", 2),
                                                    ("gaussian_heteroscedastic", 2)])
def test_save_and_load_several_fixed_effects_predictors(tmp_path, likelihood, num_sets_fe):
    # A model is loaded by passing the saved coefficients as 'init_coef' to a pseudo call to
    # 'fit' (with maxit = 0), which is why both are tested here together
    group, X, ys = _sim_several_fe_predictors()
    y = ys[likelihood]
    num_coef = X.shape[1] * num_sets_fe
    gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
    gp_model.fit(y=y, X=X, params={"maxit": 20, "optimizer_cov": "lbfgs", "optimizer_coef": "lbfgs",
                                   "init_coef_aux_pars_from_iid_model": False, "trace": False})
    coef = np.asarray(gp_model.get_coef(format_pandas=False), dtype=float).ravel()
    assert coef.shape == (num_coef,)
    assert np.all(np.isfinite(coef))
    group_test = np.array([0, 1, 999])  # the last group is not in the training data
    X_test = np.column_stack((np.ones(3), np.array([0.1, 0.4, 0.8])))
    pred = gp_model.predict(group_data_pred=group_test, X_pred=X_test,
                            predict_var=True, predict_response=True)

    fname = str(tmp_path / "gp_model.json")
    gp_model.save_model(fname)
    loaded = gpb.GPModel(model_file=fname)
    coef_loaded = np.asarray(loaded.get_coef(format_pandas=False), dtype=float).ravel()
    np.testing.assert_allclose(coef_loaded, coef, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(loaded.get_cov_pars(format_pandas=False), dtype=float).ravel(),
                               np.asarray(gp_model.get_cov_pars(format_pandas=False), dtype=float).ravel(),
                               rtol=1e-10)
    assert loaded.get_current_neg_log_likelihood() == pytest.approx(
        gp_model.get_current_neg_log_likelihood(), rel=1e-10)
    pred_loaded = loaded.predict(group_data_pred=group_test, X_pred=X_test,
                                 predict_var=True, predict_response=True)
    np.testing.assert_allclose(pred_loaded["mu"], pred["mu"], rtol=1e-10)
    np.testing.assert_allclose(pred_loaded["var"], pred["var"], rtol=1e-10)

    from_dict = gpb.GPModel(model_dict=gp_model.model_to_dict(include_response_data=True))
    np.testing.assert_allclose(np.asarray(from_dict.get_coef(format_pandas=False), dtype=float).ravel(),
                               coef, rtol=1e-10)


def test_load_heteroscedastic_model_saved_with_the_former_likelihood_name(tmp_path):
    # "gaussian_heteroscedastic" used to denote the likelihood whose variance predictor contains both
    # fixed and random effects, which is now called "gaussian_heteroscedastic_fixed_and_random". Such
    # a saved model is recognized by num_sets_re = 2 and has to be migrated when it is loaded,
    # otherwise the variance GP is silently dropped and the predictions change
    rng = np.random.default_rng(1)
    n = 60
    coords = rng.uniform(size=(n, 2))
    y = rng.normal(size=n)
    cov_pars = np.array([0.6, 0.25, 2.0, 0.35])
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", gp_approx="vecchia",
                           num_neighbors=20, likelihood="gaussian_heteroscedastic_fixed_and_random")
    # maxit = 0 keeps the covariance parameters at 'cov_pars'. A gradient descent step with a small learning rate
    # does not: whether it is accepted depends on the accuracy of the objective and thus on the platform
    gp_model.fit(y=y, params={"init_cov_pars": cov_pars, "maxit": 0,
                              "init_coef_aux_pars_from_iid_model": False, "trace": False})
    fname = str(tmp_path / "gp_model.json")
    gp_model.save_model(fname)
    coords_test = coords[:2, :]
    pred = gp_model.predict(y=y, cov_pars=cov_pars, gp_coords_pred=coords_test, predict_var=True)

    # A file written by the older version differs only in the name of the likelihood
    with open(fname) as f:
        model_dict = json.load(f)
    assert model_dict["num_sets_re"] == 2
    model_dict["likelihood"] = "gaussian_heteroscedastic"
    fname_old_name = str(tmp_path / "gp_model_old_name.json")
    with open(fname_old_name, "w") as f:
        json.dump(model_dict, f)

    loaded = gpb.GPModel(model_file=fname_old_name)
    assert loaded._get_likelihood_name() == "gaussian_heteroscedastic_fixed_and_random"
    np.testing.assert_allclose(np.asarray(loaded.get_cov_pars(format_pandas=False), dtype=float).ravel(),
                               cov_pars, rtol=1e-10)
    pred_loaded = loaded.predict(y=y, cov_pars=cov_pars, gp_coords_pred=coords_test, predict_var=True)
    np.testing.assert_allclose(pred_loaded["mu"], pred["mu"], rtol=1e-10)
    np.testing.assert_allclose(pred_loaded["var"], pred["var"], rtol=1e-10)

    # A model saved by the current version keeps its name: "gaussian_heteroscedastic" now has a
    # variance predictor with fixed effects only (num_sets_re = 1) and must not be migrated
    group, X, ys = _sim_several_fe_predictors()
    gp_model_fe = gpb.GPModel(group_data=group, likelihood="gaussian_heteroscedastic")
    gp_model_fe.fit(y=ys["gaussian_heteroscedastic"], X=X, params={"maxit": 0, "trace": False})
    fname_fe = str(tmp_path / "gp_model_fe.json")
    gp_model_fe.save_model(fname_fe)
    with open(fname_fe) as f:
        assert json.load(f)["num_sets_re"] == 1
    assert gpb.GPModel(model_file=fname_fe)._get_likelihood_name() == "gaussian_heteroscedastic"


@pytest.mark.parametrize("likelihood,num_sets_fe", [("gamma_varying_shape", 2),
                                                    ("gaussian_heteroscedastic", 2)])
def test_init_coef_covers_all_fixed_effects_predictors(likelihood, num_sets_fe):
    # 'init_coef' holds the coefficients of all fixed effects predictors, so with maxit = 0 the
    # fitted coefficients are exactly the provided initial values
    group, X, ys = _sim_several_fe_predictors()
    init_coef = np.tile([0.1, -0.2], num_sets_fe)
    gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
    gp_model.fit(y=ys[likelihood], X=X,
                 params={"maxit": 0, "init_coef": init_coef,
                         "init_coef_aux_pars_from_iid_model": False, "trace": False})
    np.testing.assert_allclose(np.asarray(gp_model.get_coef(format_pandas=False), dtype=float).ravel(),
                               init_coef, rtol=1e-10)


@pytest.mark.parametrize("likelihood,suffix", [("gamma_varying_shape", "_shape"),
                                               ("gaussian_heteroscedastic", "_scale")])
def test_latent_predictions_of_all_fixed_effects_predictors(likelihood, suffix):
    # The latent predictions of the second fixed effects predictor carry the suffix of its coefficients. It has
    # no random effects, so its predictive variances are zero
    group, X, ys = _sim_several_fe_predictors()
    init_coef = np.array([0.1, -0.2, 0.3, -0.4])
    gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
    gp_model.fit(y=ys[likelihood], X=X, params={"maxit": 0, "init_coef": init_coef,
                                                "init_coef_aux_pars_from_iid_model": False, "trace": False})
    group_test = np.array([0, 1, 999])  # the last group is not in the training data
    X_test = np.column_stack((np.ones(3), np.array([0.1, 0.4, 0.8])))
    pred = gp_model.predict(group_data_pred=group_test, X_pred=X_test, predict_var=True, predict_response=False)
    assert pred["mu"].shape == (3,)
    np.testing.assert_allclose(pred["mu" + suffix], X_test @ init_coef[2:], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(pred["var" + suffix], np.zeros(3))
    pred_mean = gp_model.predict(group_data_pred=group_test, X_pred=X_test, predict_response=False)
    np.testing.assert_allclose(pred_mean["mu"], pred["mu"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pred_mean["mu" + suffix], pred["mu" + suffix], rtol=1e-10, atol=1e-12)
    assert pred_mean["var" + suffix] is None
    pred_cov = gp_model.predict(group_data_pred=group_test, X_pred=X_test, predict_cov_mat=True, predict_response=False)
    np.testing.assert_allclose(np.diag(pred_cov["cov"]), pred["var"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pred_cov["mu" + suffix], pred["mu" + suffix], rtol=1e-10, atol=1e-12)
    pred_resp = gp_model.predict(group_data_pred=group_test, X_pred=X_test, predict_var=True, predict_response=True)
    assert pred_resp["mu" + suffix] is None
    if likelihood == "gaussian_heteroscedastic":
        np.testing.assert_allclose(pred_resp["var"], pred["var"] + np.exp(pred["mu" + suffix]), rtol=1e-10)


def test_latent_predictions_of_all_tree_ensembles():
    # For "gaussian_heteroscedastic", a second tree ensemble predicts the log-error variance
    group, X, ys = _sim_several_fe_predictors()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian_heteroscedastic")
    gp_model.set_optim_params(params={"maxit": 20, "trace": False})
    data_train = gpb.Dataset(X[:, 1:].copy(), ys["gaussian_heteroscedastic"], free_raw_data=False)
    bst = gpb.train(params={"learning_rate": 0.1, "max_depth": 2, "min_data_in_leaf": 5, "verbose": -1},
                    train_set=data_train, gp_model=gp_model, num_boost_round=5)
    group_test = np.array([0, 1, 999])
    X_test = np.array([[0.1], [0.4], [0.8]])
    pred = bst.predict(data=X_test, group_data_pred=group_test, predict_var=True, pred_latent=True)
    trees = bst.predict(data=X_test, pred_latent=True, ignore_gp_model=True)
    np.testing.assert_allclose(pred["fixed_effect"], trees[:, 0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pred["fixed_effect_scale"], trees[:, 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(pred["random_effect_mean_scale"], np.zeros(3))
    np.testing.assert_array_equal(pred["random_effect_cov_scale"], np.zeros(3))
    pred_resp = bst.predict(data=X_test, group_data_pred=group_test, predict_var=True, pred_latent=False)
    np.testing.assert_allclose(pred_resp["response_mean"], pred["fixed_effect"] + pred["random_effect_mean"],
                               rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pred_resp["response_var"],
                               pred["random_effect_cov"] + np.exp(pred["fixed_effect_scale"]), rtol=1e-10)
    assert pred_resp["fixed_effect_scale"] is None
    offset_pred = np.array([0.1, 0.2, 0.3, -0.2, 0., 0.4])
    pred_offset = bst.predict(data=X_test, group_data_pred=group_test, offset_pred=offset_pred, pred_latent=True)
    np.testing.assert_allclose(pred_offset["fixed_effect"], pred["fixed_effect"] + offset_pred[:3], rtol=1e-10)
    np.testing.assert_allclose(pred_offset["fixed_effect_scale"], pred["fixed_effect_scale"] + offset_pred[3:],
                               rtol=1e-10)
    assert pred_offset["random_effect_cov_scale"] is None


def test_init_coef_before_covariate_data_is_known():
    # The number of covariates is derived from the length of 'init_coef' and the number of
    # fixed effects predictors
    group, X, ys = _sim_several_fe_predictors()
    init_coef = np.array([0.1, -0.2, 0.3, -0.4])
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian_heteroscedastic")
    gp_model.set_optim_params(params={"init_coef": init_coef, "trace": False})
    assert gp_model.num_covariates == 2
    gp_model.fit(y=ys["gaussian_heteroscedastic"], X=X, params={"maxit": 0})
    np.testing.assert_allclose(np.asarray(gp_model.get_coef(format_pandas=False), dtype=float).ravel(),
                               init_coef, rtol=1e-10)
    with pytest.raises(ValueError, match="init_coef"):
        gpb.GPModel(group_data=group, likelihood="gaussian_heteroscedastic").set_optim_params(
            params={"init_coef": np.array([0.1, -0.2, 0.3]), "trace": False})


def test_set_optim_params_limits_iterations():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.set_optim_params(params={"maxit": 1, "trace": False})
    gp_model.fit(y=y)
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())


def test_reset_modes_line_search_lbfgs():
    # The option is off by default and is passed on to the library. For a likelihood whose posterior has a single
    # mode, the mode found for a trial point of the line search does not depend on where the mode finding starts,
    # and the option does not change the estimates
    coords, y_field = _sim_coords()
    y = np.random.default_rng(3).poisson(np.exp(0.5 * y_field))
    assert gpb.GPModel(gp_coords=coords, cov_function="exponential",
                       likelihood="poisson").params["reset_modes_line_search_lbfgs"] is False
    nll = {}
    cov_pars = {}
    for reset in (False, True):
        gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential", likelihood="poisson")
        gp_model.set_optim_params(params={"reset_modes_line_search_lbfgs": reset, "trace": False})
        assert gp_model.params["reset_modes_line_search_lbfgs"] is reset
        gp_model.fit(y=y)
        nll[reset] = gp_model.get_current_neg_log_likelihood()
        cov_pars[reset] = np.asarray(gp_model.get_cov_pars(format_pandas=False), dtype=float).ravel()
    assert nll[True] == pytest.approx(nll[False], abs=1e-3)
    np.testing.assert_allclose(cov_pars[True], cov_pars[False], atol=1e-3)


def test_summary_runs():
    group, y = _sim_grouped()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=y)
    gp_model.summary()          # must not raise


def test_invalid_input_raises():
    group, y = _sim_grouped()
    with pytest.raises(Exception):
        gpb.GPModel(likelihood="gaussian")                      # no random effect at all
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    with pytest.raises(Exception):
        gp_model.fit(y=y[:-1])                                  # y of the wrong length


@pytest.mark.parametrize("num_samples", [2 ** 31, 0, -1, 2.0, True])
def test_invalid_numbers_of_samples_raise_before_allocation(num_samples):
    # A number that does not fit into a C int wrapped around and passed the check of the library, whereas the output
    # was allocated for the original number
    coords, y = _sim_coords(n=20)
    gp_model = gpb.GPModel(gp_coords=coords, cov_function="exponential")
    kwargs = dict(y=y, gp_coords_pred=coords[:1], cov_pars=[0.1, 1., 0.3], predict_response=False)
    with pytest.raises(ValueError, match="num_post_samples"):
        gp_model.predict(**kwargs, sample_posterior=True, num_post_samples=num_samples)
    with pytest.raises(ValueError, match="num_prior_samples"):
        gp_model.predict(**kwargs, sample_prior=True, num_prior_samples=num_samples)
    pred = gp_model.predict(**kwargs, sample_posterior=True, num_post_samples=3)
    assert pred["posterior_samples"].shape == (1, 3)


def _sim_crossed(n=2000, m=100, seed=11):
    rng = np.random.default_rng(seed)
    g1 = rng.integers(0, m, n)
    g2 = rng.integers(0, m, n)
    y = (rng.normal(scale=0.7, size=m)[g1] + rng.normal(scale=0.7, size=m)[g2]
         + rng.normal(scale=0.5, size=n))
    return np.column_stack([g1, g2]), y


def _fit_iterative(group, y, **cg_params):
    params = {"cg_preconditioner_type": "ssor", "num_rand_vec_trace": 100,
              "seed_rand_vec_trace": 1, "trace": False}
    params.update(cg_params)
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian",
                           matrix_inversion_method="iterative")
    gp_model.fit(y=y, params=params)
    return gp_model


def test_cg_default_stopping_rule_is_unchanged():
    # if none of the new options are given, the behaviour must be the historic one, so passing
    # the documented defaults explicitly must give identical results
    group, y = _sim_crossed()
    default = _fit_iterative(group, y)
    explicit = _fit_iterative(group, y, cg_convergence_criterion="absolute",
                              cg_multi_rhs_convergence="average")
    np.testing.assert_allclose(np.asarray(default.get_cov_pars(), dtype=float).ravel(),
                               np.asarray(explicit.get_cov_pars(), dtype=float).ravel(), rtol=1e-12)
    assert default.get_current_neg_log_likelihood() == pytest.approx(
        explicit.get_current_neg_log_likelihood(), rel=1e-12)


@pytest.mark.parametrize("multi_rhs", ["average", "max", "per_rhs"])
def test_cg_relative_stopping_rule(multi_rhs):
    # ||r||_2 <= max(cg_abs_tol, cg_rel_tol * ||b||_2) with a tight tolerance must reproduce
    # the fit of a tight absolute rule, whichever way it is aggregated over the right-hand sides
    group, y = _sim_crossed()
    reference = _fit_iterative(group, y, cg_delta_conv=1e-6)
    relative = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_rel_tol=1e-8,
                              cg_abs_tol=1e-8, cg_multi_rhs_convergence=multi_rhs)
    np.testing.assert_allclose(np.asarray(relative.get_cov_pars(), dtype=float).ravel(),
                               np.asarray(reference.get_cov_pars(), dtype=float).ravel(),
                               rtol=0.1, atol=0.05)
    assert np.isfinite(relative.get_current_neg_log_likelihood())


def test_cg_relative_rule_handles_a_tiny_absolute_floor():
    # a right-hand side that is zero or very small must not produce NaN
    group, y = _sim_crossed()
    gp_model = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_rel_tol=1e-6,
                              cg_abs_tol=1e-30)
    assert np.all(np.isfinite(np.asarray(gp_model.get_cov_pars(), dtype=float)))
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())


def test_cg_prediction_stopping_rule():
    group, y = _sim_crossed()
    gp_model = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_rel_tol=1e-8,
                              cg_abs_tol=1e-8)
    group_pred = np.column_stack([[0, 1, 999], [1, 0, 999]])
    gp_model.set_prediction_data(cg_convergence_criterion_pred="relative",
                                 cg_rel_tol_pred=1e-10, cg_abs_tol_pred=1e-10)
    relative = gp_model.predict(group_data_pred=group_pred, predict_var=True)
    gp_model.set_prediction_data(cg_convergence_criterion_pred="absolute", cg_delta_conv_pred=1e-8)
    absolute = gp_model.predict(group_data_pred=group_pred, predict_var=True)
    np.testing.assert_allclose(relative["mu"], absolute["mu"], rtol=0, atol=1e-3)
    np.testing.assert_allclose(relative["var"], absolute["var"], rtol=0, atol=1e-2)


def test_invalid_cg_stopping_rule_options_raise():
    group, y = _sim_crossed(n=200, m=20)
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian",
                           matrix_inversion_method="iterative")
    for bad in ({"cg_convergence_criterion": "reltive"},
                {"cg_multi_rhs_convergence": "maximum"},
                {"cg_rel_tol": -1.},
                {"cg_abs_tol": 0.}):
        with pytest.raises(Exception):
            gpb.GPModel(group_data=group, likelihood="gaussian",
                        matrix_inversion_method="iterative").fit(y=y, params=dict(bad, trace=False))
    with pytest.raises(ValueError):
        gp_model.set_prediction_data(cg_convergence_criterion_pred="reltive")

def test_cg_tolerance_above_every_probe_norm_still_fits():
    # the stochastic Lanczos quadrature averages over all probe vectors, so a probe must not be
    # dropped from that average just because the zero vector satisfies the solver tolerance
    group, y = _sim_crossed()
    gp_model = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_rel_tol=1e-8,
                              cg_abs_tol=1e6)
    assert np.all(np.isfinite(np.asarray(gp_model.get_cov_pars(), dtype=float)))
    assert np.isfinite(gp_model.get_current_neg_log_likelihood())


def test_cg_prediction_options_are_inherited_independently():
    # setting one prediction option explicitly must not stop the others from following their
    # parameter estimation counterpart
    group, y = _sim_crossed()
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian",
                           matrix_inversion_method="iterative")
    gp_model.set_prediction_data(cg_rel_tol_pred=1e-6)
    gp_model.fit(y=y, params={"cg_preconditioner_type": "ssor", "num_rand_vec_trace": 100,
                              "seed_rand_vec_trace": 1, "trace": False,
                              "cg_convergence_criterion": "relative", "cg_rel_tol": 1e-3})
    group_pred = np.column_stack([[0, 1, 999], [1, 0, 999]])
    pred = gp_model.predict(group_data_pred=group_pred, predict_var=True)
    assert np.all(np.isfinite(pred["mu"])) and np.all(pred["var"] > 0)


def test_non_finite_cg_tolerances_raise():
    group, y = _sim_crossed(n=200, m=20)
    for bad in ({"cg_rel_tol": float("inf")}, {"cg_abs_tol": float("inf")},
                {"cg_delta_conv": float("inf")}):
        with pytest.raises(Exception):
            gpb.GPModel(group_data=group, likelihood="gaussian",
                        matrix_inversion_method="iterative").fit(y=y, params=dict(bad, trace=False))

def test_cg_relative_rule_has_its_own_default_tolerances():
    # cg_rel_tol and cg_abs_tol default to 1e-6 and 1e-8 and are independent of cg_delta_conv, so
    # changing cg_delta_conv must leave a "relative" fit untouched
    group, y = _sim_crossed()
    default_rel = _fit_iterative(group, y, cg_convergence_criterion="relative")
    other_delta = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_delta_conv=1e-1)
    np.testing.assert_allclose(np.asarray(default_rel.get_cov_pars(), dtype=float).ravel(),
                               np.asarray(other_delta.get_cov_pars(), dtype=float).ravel(), rtol=1e-12)
    # passing the documented defaults explicitly changes nothing
    explicit = _fit_iterative(group, y, cg_convergence_criterion="relative", cg_rel_tol=1e-6,
                              cg_abs_tol=1e-8)
    np.testing.assert_allclose(np.asarray(default_rel.get_cov_pars(), dtype=float).ravel(),
                               np.asarray(explicit.get_cov_pars(), dtype=float).ravel(), rtol=1e-12)

# no estimation routine may read any of the settings that configure predictions
_PRED_OPTS = [{"cg_rel_tol_pred": 1e-12},
              {"cg_abs_tol_pred": 1e-14},
              {"cg_convergence_criterion_pred": "absolute"},
              {"cg_delta_conv_pred": 1e-10}]


@pytest.mark.parametrize("pred_opts", _PRED_OPTS)
@pytest.mark.parametrize("likelihood", ["gaussian", "poisson"])
def test_cg_prediction_settings_do_not_change_the_fit(pred_opts, likelihood):
    # the estimation routines must not read the stopping rule configured for predictions. The
    # poisson case is the one that reaches the grouped-RE Laplace gradient, which was reading it
    group, y = _sim_crossed()
    if likelihood == "poisson":
        y = np.random.default_rng(3).poisson(np.exp(y / 2)).astype(float)
    fit_params = {"cg_preconditioner_type": "ssor", "num_rand_vec_trace": 100,
                  "seed_rand_vec_trace": 1, "trace": False,
                  "cg_convergence_criterion": "relative", "cg_rel_tol": 1e-6}
    if likelihood == "poisson":
        fit_params.update({"optimizer_cov": "gradient_descent", "lr_cov": 0.1, "maxit": 5})

    def fit(opts=None):
        gp_model = gpb.GPModel(group_data=group, likelihood=likelihood,
                               matrix_inversion_method="iterative")
        if opts is not None:
            gp_model.set_prediction_data(**opts)
        gp_model.fit(y=y, params=fit_params)
        return np.asarray(gp_model.get_cov_pars(), dtype=float).ravel()

    reference = fit()
    assert np.all(np.isfinite(reference))
    np.testing.assert_allclose(fit(pred_opts), reference, rtol=1e-12)


def test_free_raw_data_frees_additional_likelihood_data():
    # The model keeps its own copy of the additional likelihood data, it is freed in Python as the other data
    rng = np.random.default_rng(5)
    n, n_groups = 200, 20
    group = np.repeat(np.arange(n_groups), n // n_groups)
    num_events = rng.poisson(1., size=n)
    gp_model = gpb.GPModel(group_data=group, likelihood="tweedie_joint", additional_likelihood_data=num_events,
                           free_raw_data=True)
    assert gp_model.additional_likelihood_data is None
    assert gp_model.group_data is None


def test_test_neg_log_likelihood_metric_with_a_second_predictor():
    # The default validation metric of the GPBoost algorithm for a likelihood with a second, fixed-effects-only
    # predictor: a joint Tweedie likelihood with an observed number of events and a log-dispersion predictor
    rng = np.random.default_rng(3)
    n, n_groups, p = 300, 30, 1.5
    group = np.repeat(np.arange(n_groups), n // n_groups)
    x = rng.uniform(size=(n, 1))
    mu = np.exp(0.2 + 0.6 * x[:, 0] + rng.normal(scale=0.4, size=n_groups)[group])
    phi = np.exp(-0.5 + 1.2 * x[:, 0])
    num_events = rng.poisson(mu ** (2 - p) / (phi * (2 - p)))
    y = np.where(num_events > 0, rng.gamma(shape=np.maximum(num_events, 1) * (2 - p) / (p - 1), scale=phi * (p - 1) * mu ** (p - 1)), 0.)
    params = {"learning_rate": 0.1, "max_depth": 2, "min_data_in_leaf": 5, "verbose": -1}
    tr, va = np.arange(0, n, 2), np.arange(1, n, 2)
    gp_model = gpb.GPModel(group_data=group[tr], likelihood="tweedie_joint_varying_dispersion",
                           additional_likelihood_data=num_events[tr])
    gp_model.set_prediction_data(group_data_pred=group[va])
    train_set = gpb.Dataset(x[tr], y[tr])
    evals_result = {}
    gpb.train(params=params, train_set=train_set, gp_model=gp_model, num_boost_round=5,
              valid_sets=gpb.Dataset(x[va], y[va], reference=train_set), evals_result=evals_result)
    metric = evals_result["valid_0"]["test_neg_log_likelihood"]
    assert len(metric) == 5
    assert np.all(np.isfinite(metric))
    # Cross-validation subsets the number of events together with the other data
    gp_model = gpb.GPModel(group_data=group, likelihood="tweedie_joint_varying_dispersion", additional_likelihood_data=num_events)
    cv_result = gpb.cv(params=params, train_set=gpb.Dataset(x, y), gp_model=gp_model, num_boost_round=5,
                       folds=[(tr, va), (va, tr)])
    assert np.all(np.isfinite(cv_result["test_neg_log_likelihood-mean"]))


def test_tweedie_log_likelihood_for_a_small_dispersion():
    # For phi = 1e-7 and p = 1.5, the largest term of the series of the Tweedie normalizer has the index
    # y^(2-p) / (phi * (2-p)), about 2e7. The series is summed around it, wherever it is. The expected value is the
    # sum of the log-densities in 50-digit arithmetic; with a negligible random effect variance, the
    # negative log-likelihood equals it up to rounding, which grows with the index, about 1e-14 per unit of it
    y = np.array([0.8, 1.0, 1.3])
    gp_model = gpb.GPModel(group_data=np.arange(len(y)), likelihood="tweedie")
    nll = gp_model.neg_log_likelihood(cov_pars=np.array([1e-20]), y=y, fixed_effects=np.log(y),
                                      aux_pars=np.array([1e-7, 1.5]))
    assert nll == pytest.approx(-21.39091231387951, abs=1e-5)


def test_non_contiguous_one_dimensional_arrays():
    # A column of a two-dimensional array is not contiguous in memory: its elements are passed, not the elements
    # that follow the first one in memory
    group, y = _sim_grouped()
    data = np.column_stack([np.arange(len(y)), y, -y])
    assert not data[:, 1].flags.c_contiguous
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model.fit(y=data[:, 1])
    gp_model_contiguous = gpb.GPModel(group_data=group, likelihood="gaussian")
    gp_model_contiguous.fit(y=y.copy())
    np.testing.assert_array_equal(np.asarray(gp_model.get_cov_pars()), np.asarray(gp_model_contiguous.get_cov_pars()))
    cov_pars = np.array([[0.3, 0.], [0.5, 0.]])[:, 0]
    assert not cov_pars.flags.c_contiguous
    assert gp_model.neg_log_likelihood(cov_pars=cov_pars, y=data[:, 1]) == \
        gp_model.neg_log_likelihood(cov_pars=np.array([0.3, 0.5]), y=y.copy())


@pytest.mark.parametrize("likelihood", ["gaussian", "gamma"])
def test_early_stopping_sets_the_parameters_of_the_best_iteration(likelihood):
    # After early stopping, the covariance and auxiliary parameters of the gp_model are those of the best iteration,
    # as are the trees used for prediction, i.e., the same as with num_boost_round = best_iteration
    rng = np.random.default_rng(4)
    n, n_groups = 600, 30
    group = np.repeat(np.arange(n_groups), n // n_groups)
    x = rng.uniform(size=(n, 2))
    eta = np.sin(3 * x[:, 0]) + rng.normal(scale=0.7, size=n_groups)[group]
    if likelihood == "gaussian":
        y = eta + rng.normal(scale=0.5, size=n)
    else:
        y = rng.gamma(shape=2., scale=np.exp(eta) / 2.)
    tr, va = np.arange(0, n, 2), np.arange(1, n, 2)
    # Models of different trainings are compared: LightGBM otherwise chooses row-wise or column-wise histograms by timing
    #   both, which can change the splits slightly
    params = {"learning_rate": 0.5, "max_depth": 6, "min_data_in_leaf": 5, "verbose": -1, "force_col_wise": True}
    if likelihood == "gaussian":
        params["objective"] = "regression_l2"
    train_set = gpb.Dataset(x[tr], y[tr], free_raw_data=False)
    gp_model = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    gp_model.set_prediction_data(group_data_pred=group[va])
    bst = gpb.train(params=params, train_set=train_set, gp_model=gp_model, num_boost_round=100,
                    valid_sets=gpb.Dataset(x[va], y[va], reference=train_set), early_stopping_rounds=5,
                    verbose_eval=False)
    assert 0 < bst.best_iteration < bst.current_iteration()
    gp_model_best = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    bst_best = gpb.train(params=params, train_set=train_set, gp_model=gp_model_best,
                         num_boost_round=bst.best_iteration)
    # The parameters of separately trained models can differ slightly since OpenMP reductions can add the sums of
    #   the threads in a different order (e.g., by 1e-8 for the gamma likelihood on macOS)
    np.testing.assert_allclose(np.asarray(gp_model.get_cov_pars()), np.asarray(gp_model_best.get_cov_pars()),
                               rtol=1e-6)
    if likelihood == "gamma":
        np.testing.assert_allclose(np.asarray(gp_model.get_aux_pars()), np.asarray(gp_model_best.get_aux_pars()),
                                   rtol=1e-6)
    # The predictions of separately trained models are compared at the training inputs: splits on different features
    #   can divide the training data in the same way and thus have the same gain, and the rounding of the gradients
    #   then decides which one is chosen (e.g., for the gamma likelihood with three threads), which changes the
    #   predictions at other inputs only
    pred = bst.predict(data=x[tr], group_data_pred=group[tr], predict_var=True)
    pred_best = bst_best.predict(data=x[tr], group_data_pred=group[tr], predict_var=True)
    np.testing.assert_allclose(pred["response_mean"], pred_best["response_mean"], rtol=1e-6)
    np.testing.assert_allclose(pred["response_var"], pred_best["response_var"], rtol=1e-6)
    # The models of the folds of a cross-validation have the parameters of the best iteration as well
    folds = [(tr, va), (va, tr)]
    cvboosters = []
    for num_boost_round, early_stopping_rounds in ((100, 5), (None, None)):
        if num_boost_round is None:
            num_boost_round = cvboosters[0].best_iteration
        cv_result = gpb.cv(params=params, train_set=gpb.Dataset(x, y), num_boost_round=num_boost_round,
                           gp_model=gpb.GPModel(group_data=group, likelihood=likelihood), folds=folds,
                           early_stopping_rounds=early_stopping_rounds, return_cvbooster=True)
        cvboosters.append(cv_result["cvbooster"])
    assert 0 < cvboosters[0].best_iteration < cvboosters[0].boosters[0].current_iteration()
    for (train_idx, _), booster, booster_best in zip(folds, cvboosters[0].boosters, cvboosters[1].boosters):
        assert booster.best_iteration == cvboosters[0].best_iteration
        assert booster_best.best_iteration <= 0
        np.testing.assert_allclose(np.asarray(booster.gp_model.get_cov_pars()),
                                   np.asarray(booster_best.gp_model.get_cov_pars()), rtol=1e-6)
        pred = booster.predict(data=x[train_idx], group_data_pred=group[train_idx], predict_var=True)
        pred_best = booster_best.predict(data=x[train_idx], group_data_pred=group[train_idx], predict_var=True)
        np.testing.assert_allclose(pred["response_mean"], pred_best["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred["response_var"], pred_best["response_var"], rtol=1e-6)


@pytest.mark.parametrize("likelihood", ["gaussian", "gamma"])
def test_gp_model_pars_of_the_iteration_of_the_trees(likelihood):
    # Predictions, saved models, evaluations after training, and continued training use the covariance and auxiliary
    # parameters of the iteration of the trees, also when early stopping has set those of the best iteration
    rng = np.random.default_rng(4)
    n, n_groups = 600, 30
    group = np.repeat(np.arange(n_groups), n // n_groups)
    x = rng.uniform(size=(n, 2))
    eta = np.sin(3 * x[:, 0]) + rng.normal(scale=0.7, size=n_groups)[group]
    if likelihood == "gaussian":
        y = eta + rng.normal(scale=0.5, size=n)
    else:
        y = rng.gamma(shape=2., scale=np.exp(eta) / 2.)
    tr, va = np.arange(0, n, 2), np.arange(1, n, 2)
    params = {"learning_rate": 0.5, "max_depth": 6, "min_data_in_leaf": 5, "verbose": -1, "force_col_wise": True,
              "metric": "test_neg_log_likelihood"}
    if likelihood == "gaussian":
        params["objective"] = "regression_l2"
    train_set = gpb.Dataset(x[tr], y[tr], free_raw_data=False)
    gp_model = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    gp_model.set_prediction_data(group_data_pred=group[va])
    evals_result = {}
    bst = gpb.train(params=params, train_set=train_set, gp_model=gp_model, num_boost_round=100,
                    valid_sets=gpb.Dataset(x[va], y[va], reference=train_set), early_stopping_rounds=5,
                    evals_result=evals_result, verbose_eval=False)
    num_iter = bst.current_iteration()
    assert 0 < bst.best_iteration < num_iter
    cov_pars_best = np.asarray(gp_model.get_cov_pars())
    pred_best = bst.predict(data=x[va], group_data_pred=group[va], predict_var=True)

    def assert_same_as_best():
        np.testing.assert_allclose(np.asarray(gp_model.get_cov_pars()), cov_pars_best, rtol=1e-8)
        pred = bst.predict(data=x[va], group_data_pred=group[va], predict_var=True)
        np.testing.assert_allclose(pred["response_mean"], pred_best["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred["response_var"], pred_best["response_var"], rtol=1e-6)

    # Separately trained models are compared at the training inputs, see
    #   test_early_stopping_sets_the_parameters_of_the_best_iteration
    def assert_same_predictions(booster, booster_ref, num_iteration=None):
        pred = booster.predict(data=x[tr], group_data_pred=group[tr], predict_var=True, num_iteration=num_iteration)
        pred_ref = booster_ref.predict(data=x[tr], group_data_pred=group[tr], predict_var=True)
        np.testing.assert_allclose(pred["response_mean"], pred_ref["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred["response_var"], pred_ref["response_var"], rtol=1e-6)

    # The parameters of separately trained models can differ slightly since OpenMP reductions can add the sums of
    #   the threads in a different order (e.g., by 1e-8 for the gamma likelihood on macOS)
    gp_model_all = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    bst_all = gpb.train(params=params, train_set=train_set, gp_model=gp_model_all, num_boost_round=num_iter)
    # Predictions with all iterations are those of the model trained for all iterations
    assert_same_predictions(bst, bst_all, num_iteration=num_iter)
    assert_same_as_best()
    if likelihood != "gaussian":
        re_all = bst_all.predict_training_data_random_effects(predict_var=True)
        re = bst.predict_training_data_random_effects(predict_var=True, num_iteration=num_iter)
        np.testing.assert_allclose(np.asarray(re), np.asarray(re_all), rtol=1e-6)
        assert_same_as_best()
    # A model saved with all iterations has the parameters of the last iteration
    bst_loaded = gpb.Booster(model_str=bst.model_to_string(num_iteration=num_iter))
    np.testing.assert_allclose(np.asarray(bst_loaded.gp_model.get_cov_pars()),
                               np.asarray(gp_model_all.get_cov_pars()), rtol=1e-6)
    if likelihood == "gamma":
        np.testing.assert_allclose(np.asarray(bst_loaded.gp_model.get_aux_pars()),
                                   np.asarray(gp_model_all.get_aux_pars()), rtol=1e-6)
    assert_same_predictions(bst_loaded, bst_all)
    assert_same_as_best()
    # A model saved with the raw data has the parameters of all iterations, also when it is saved again after loading
    bst_loaded = gpb.Booster(model_str=bst.model_to_string(num_iteration=-1, save_raw_data=True))
    bst_loaded = gpb.Booster(model_str=bst_loaded.model_to_string(save_raw_data=True))
    for num_iteration in (bst.best_iteration, num_iter - 1, num_iter):
        pred = bst.predict(data=x[va], group_data_pred=group[va], predict_var=True, num_iteration=num_iteration)
        pred_loaded = bst_loaded.predict(data=x[va], group_data_pred=group[va], predict_var=True,
                                         num_iteration=num_iteration)
        np.testing.assert_allclose(pred_loaded["response_mean"], pred["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred_loaded["response_var"], pred["response_var"], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(bst_loaded.gp_model.get_cov_pars()),
                               np.asarray(gp_model_all.get_cov_pars()), rtol=1e-6)
    # A loaded model saved with fewer iterations has the parameters of the last of them. The covariance parameters of
    #   the last of all iterations were saved
    for save_raw_data in (True, False):
        bst_prefix = gpb.Booster(model_str=bst_loaded.model_to_string(num_iteration=bst.best_iteration,
                                                                     save_raw_data=save_raw_data))
        pred_prefix = bst_prefix.predict(data=x[va], group_data_pred=group[va], predict_var=True)
        np.testing.assert_allclose(pred_prefix["response_mean"], pred_best["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred_prefix["response_var"], pred_best["response_var"], rtol=1e-6)
    assert_same_as_best()
    # A copied or pickled model has the trees and the parameters of the best iteration
    for bst_copy in (copy.deepcopy(bst), pickle.loads(pickle.dumps(bst))):
        assert bst_copy.current_iteration() == bst.best_iteration
        np.testing.assert_allclose(np.asarray(bst_copy.gp_model.get_cov_pars()), cov_pars_best, rtol=1e-8)
        pred = bst_copy.predict(data=x[va], group_data_pred=group[va], predict_var=True)
        np.testing.assert_allclose(pred["response_mean"], pred_best["response_mean"], rtol=1e-6)
        np.testing.assert_allclose(pred["response_var"], pred_best["response_var"], rtol=1e-6)
    # The evaluation after training is that of the last iteration, also after predictions with other iterations
    nll_last = evals_result["valid_0"]["test_neg_log_likelihood"][num_iter - 1]
    assert bst.eval_valid()[0][2] == pytest.approx(nll_last, rel=1e-8)
    bst.predict(data=x[va], group_data_pred=group[va], predict_var=True, num_iteration=2)
    assert bst.eval_valid()[0][2] == pytest.approx(nll_last, rel=1e-8)
    assert_same_as_best()
    assert bst.eval_valid()[0][2] == pytest.approx(nll_last, rel=1e-8)
    gp_model_no_es = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    gp_model_no_es.set_prediction_data(group_data_pred=group[va])
    evals_result_no_es = {}
    bst_no_es = gpb.train(params=params, train_set=train_set, gp_model=gp_model_no_es, num_boost_round=5,
                          valid_sets=gpb.Dataset(x[va], y[va], reference=train_set), evals_result=evals_result_no_es,
                          verbose_eval=False)
    nll_last_no_es = evals_result_no_es["valid_0"]["test_neg_log_likelihood"][-1]
    for num_iteration in (2, 5):
        bst_no_es.predict(data=x[va], group_data_pred=group[va], predict_var=True, num_iteration=num_iteration)
        assert bst_no_es.eval_valid()[0][2] == pytest.approx(nll_last_no_es, rel=1e-8)
    # Training continues from the last iteration
    bst.update()
    gp_model_all1 = gpb.GPModel(group_data=group[tr], likelihood=likelihood)
    bst_all1 = gpb.train(params=params, train_set=train_set, gp_model=gp_model_all1, num_boost_round=num_iter + 1)
    np.testing.assert_allclose(np.asarray(gp_model.get_cov_pars()), np.asarray(gp_model_all1.get_cov_pars()),
                               rtol=1e-6)
    assert_same_predictions(bst, bst_all1, num_iteration=num_iter + 1)


# -------------------------------------------------------- conditioning data

def test_set_conditioning_data():
    # Predictions after setting new conditioning data are the same as those of a model that is created with the
    #   new data and to which the estimated parameters are given
    coords, y = _sim_coords(n=200)
    rng = np.random.default_rng(5)
    X = np.column_stack((np.ones(200), rng.uniform(size=200)))
    y = y + X.dot([0.5, 2.])
    coords_pred = rng.uniform(size=(10, 2))
    X_pred = np.column_stack((np.ones(10), rng.uniform(size=10)))
    gp_model = gpb.GPModel(gp_coords=coords[:150], cov_function="exponential", gp_approx="vecchia")
    gp_model.fit(y=y[:150], X=X[:150])
    gp_model.set_prediction_data(num_neighbors_pred=15)
    cov_pars = gp_model.get_cov_pars(format_pandas=False)
    coef = gp_model.get_coef(format_pandas=False)
    for ind in (np.arange(200), np.arange(50, 200)):  # expanding and rolling window
        gp_model.set_conditioning_data(y=y[ind], gp_coords=coords[ind], X=X[ind])
        np.testing.assert_array_equal(gp_model.get_cov_pars(format_pandas=False), cov_pars)
        np.testing.assert_array_equal(gp_model.get_coef(format_pandas=False), coef)
        pred = gp_model.predict(gp_coords_pred=coords_pred, X_pred=X_pred, predict_var=True)
        gp_model_new = gpb.GPModel(gp_coords=coords[ind], cov_function="exponential", gp_approx="vecchia")
        gp_model_new.set_prediction_data(num_neighbors_pred=15)
        pred_new = gp_model_new.predict(y=y[ind], gp_coords_pred=coords_pred, cov_pars=cov_pars,
                                        offset=X[ind].dot(coef), predict_var=True)
        np.testing.assert_allclose(pred["mu"], pred_new["mu"] + X_pred.dot(coef), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(pred["var"], pred_new["var"], rtol=1e-6)
    # Standard errors depend on the data used for estimating the parameters
    assert gp_model.get_cov_pars(std_err=True).shape[0] == 1
    assert gp_model.get_coef(std_err=True).shape[0] == 1
    gp_model.summary()
    # The model is unchanged if the data is not correct
    with pytest.raises(ValueError):
        gp_model.set_conditioning_data(y=y, gp_coords=coords)  # missing X
    y_nan = y.copy()
    y_nan[3] = np.nan
    with pytest.raises(gpb.basic.GPBoostError):
        gp_model.set_conditioning_data(y=y_nan, gp_coords=coords, X=X)
    pred_after_error = gp_model.predict(gp_coords_pred=coords_pred, X_pred=X_pred, predict_var=True)
    np.testing.assert_array_equal(pred_after_error["mu"], pred["mu"])
    # Saved models condition on the new data. The settings for predictions are not saved
    gp_model_loaded = gpb.GPModel(model_dict=json.loads(json.dumps(gp_model.model_to_dict(),
                                                                   default=gpb.basic.json_default_with_numpy)))
    gp_model_loaded.set_prediction_data(num_neighbors_pred=15)
    pred_loaded = gp_model_loaded.predict(gp_coords_pred=coords_pred, X_pred=X_pred, predict_var=True)
    np.testing.assert_allclose(pred_loaded["mu"], pred["mu"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(pred_loaded["var"], pred["var"], rtol=1e-6)
    # Loaded models have no standard errors either
    assert gp_model_loaded.get_cov_pars(std_err=True).shape[0] == 1
    assert gp_model_loaded.get_coef(std_err=True).shape[0] == 1
    assert not gp_model_loaded._can_calculate_standard_errors_cov_pars()
    # Standard errors are available again after the parameters have been estimated, also for loaded models
    gp_model.fit(y=y[50:], X=X[50:])
    gp_model_loaded = gpb.GPModel(model_dict=gp_model.model_to_dict())
    assert gp_model_loaded.get_cov_pars(std_err=True).shape[0] == 2
    assert gp_model_loaded.get_coef(std_err=True).shape[0] == 2


def test_set_conditioning_data_cluster_ids():
    # Cluster IDs that are not integers are mapped to integers anew, also those of the data for predictions that has
    #   been set with 'set_prediction_data'
    group, y = _sim_grouped(n=150, n_groups=30)
    cluster_ids = np.repeat(["a", "b"], 75)
    cluster_ids_new = np.repeat(["b", "c"], 75)
    gp_model = gpb.GPModel(group_data=group[:100], cluster_ids=cluster_ids[:100])
    gp_model.fit(y=y[:100])
    cov_pars = gp_model.get_cov_pars(format_pandas=False)
    # The clusters 'c' and 'd' are not in the data used for estimating the parameters, and 'd' is in no data
    group_pred = np.array([1, 29, 29, 30])
    cluster_ids_pred = np.array(["b", "b", "c", "d"])
    gp_model.set_prediction_data(group_data_pred=group_pred, cluster_ids_pred=cluster_ids_pred)
    gp_model.set_conditioning_data(y=y, group_data=group, cluster_ids=cluster_ids_new)
    pred_saved = gp_model.predict(use_saved_data=True, predict_var=True)
    pred = gp_model.predict(group_data_pred=group_pred, cluster_ids_pred=cluster_ids_pred, predict_var=True)
    gp_model_new = gpb.GPModel(group_data=group, cluster_ids=cluster_ids_new)
    pred_new = gp_model_new.predict(y=y, group_data_pred=group_pred, cluster_ids_pred=cluster_ids_pred,
                                    cov_pars=cov_pars, predict_var=True)
    for pred_i in (pred_saved, pred):
        np.testing.assert_allclose(pred_i["mu"], pred_new["mu"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(pred_i["var"], pred_new["var"], rtol=1e-6)
    # Cluster IDs that have been replaced by data for predictions for another number of points are not set again
    gp_model.set_prediction_data(group_data_pred=group_pred[:2])
    gp_model.set_conditioning_data(y=y, group_data=group, cluster_ids=cluster_ids)
    with pytest.raises(gpb.basic.GPBoostError, match="Missing cluster_id data"):
        gp_model.predict(use_saved_data=True)


@pytest.mark.parametrize("likelihood", ["gaussian", "bernoulli_probit"])
def test_set_conditioning_data_of_a_booster(likelihood):
    coords, y = _sim_coords(n=200)
    rng = np.random.default_rng(6)
    x = rng.uniform(size=(200, 2))
    if likelihood == "gaussian":
        label = y + 2 * x[:, 0]
    else:
        label = (y + 2 * x[:, 0] - 1 > 0).astype(np.float64)
    params = {"learning_rate": 0.1, "max_depth": 3, "min_data_in_leaf": 5, "verbose": -1}
    if likelihood == "gaussian":
        params["objective"] = "regression_l2"
    gp_model = gpb.GPModel(gp_coords=coords[:150], cov_function="exponential", likelihood=likelihood)
    bst = gpb.train(params=params, train_set=gpb.Dataset(x[:150], label[:150], free_raw_data=False),
                    gp_model=gp_model, num_boost_round=10)
    cov_pars = gp_model.get_cov_pars(format_pandas=False)
    with pytest.raises(ValueError):
        gp_model.set_conditioning_data(y=label, gp_coords=coords)  # needs the booster
    # Wrong numbers of features
    with pytest.raises(ValueError):
        bst.set_conditioning_data(data=x[:, :1], label=label, gp_coords=coords)
    with pytest.raises(ValueError):
        bst.set_conditioning_data(data=np.column_stack((x, np.zeros(200))), label=label, gp_coords=coords)
    offset = 0.3 * np.sin(np.arange(200) / 7)
    bst.set_conditioning_data(data=x, label=label, gp_coords=coords, offset=offset)
    np.testing.assert_array_equal(gp_model.get_cov_pars(format_pandas=False), cov_pars)
    x_pred = rng.uniform(size=(10, 2))
    coords_pred = rng.uniform(size=(10, 2))
    pred = bst.predict(data=x_pred, gp_coords_pred=coords_pred, predict_var=True, pred_latent=False)
    # Model created with the new data and the fixed effects of the tree ensemble
    f_cond = bst.predict(data=x, pred_latent=True, ignore_gp_model=True) + offset
    f_pred = bst.predict(data=x_pred, pred_latent=True, ignore_gp_model=True)
    gp_model_new = gpb.GPModel(gp_coords=coords, cov_function="exponential", likelihood=likelihood)
    if likelihood == "gaussian":
        pred_new = gp_model_new.predict(y=label - f_cond, gp_coords_pred=coords_pred, cov_pars=cov_pars,
                                        predict_var=True)
        pred_new["mu"] = pred_new["mu"] + f_pred
    else:
        pred_new = gp_model_new.predict(y=label, gp_coords_pred=coords_pred, cov_pars=cov_pars, offset=f_cond,
                                        offset_pred=f_pred, predict_var=True)
    np.testing.assert_allclose(pred["response_mean"], pred_new["mu"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(pred["response_var"], pred_new["var"], rtol=1e-6)
    # The booster can neither be trained nor evaluated with its training data anymore
    with pytest.raises(gpb.basic.GPBoostError):
        bst.update()
    # Copies and saved models condition on the new data
    bst_copies = [copy.deepcopy(bst), pickle.loads(pickle.dumps(bst)),
                  gpb.Booster(model_str=bst.model_to_string(save_raw_data=True)),
                  gpb.Booster(model_str=bst.model_to_string(save_raw_data=False))]
    for bst_copy in bst_copies:
        pred_copy = bst_copy.predict(data=x_pred, gp_coords_pred=coords_pred, predict_var=True, pred_latent=False)
        np.testing.assert_allclose(pred_copy["response_mean"], pred["response_mean"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(pred_copy["response_var"], pred["response_var"], rtol=1e-6)
    # The conditioning data of copies and loaded boosters can be replaced as well
    window = np.arange(50, 200)
    bst.set_conditioning_data(data=x[window], label=label[window], gp_coords=coords[window], offset=offset[window])
    pred_window = bst.predict(data=x_pred, gp_coords_pred=coords_pred, predict_var=True, pred_latent=False)
    for bst_copy in bst_copies:
        bst_copy.set_conditioning_data(data=x[window], label=label[window], gp_coords=coords[window],
                                       offset=offset[window])
        pred_copy = bst_copy.predict(data=x_pred, gp_coords_pred=coords_pred, predict_var=True, pred_latent=False)
        np.testing.assert_allclose(pred_copy["response_mean"], pred_window["response_mean"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(pred_copy["response_var"], pred_window["response_var"], rtol=1e-6)
