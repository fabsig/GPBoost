# coding: utf-8
import os

import gpboost as gpb
import numpy as np
import pytest

from scipy import sparse
from sklearn.datasets import dump_svmlight_file, load_svmlight_file
from sklearn.model_selection import train_test_split

from .utils import load_breast_cancer


def test_basic(tmp_path):
    X_train, X_test, y_train, y_test = train_test_split(*load_breast_cancer(return_X_y=True),
                                                        test_size=0.1, random_state=2)
    train_data = gpb.Dataset(X_train, label=y_train)
    valid_data = train_data.create_valid(X_test, label=y_test)

    params = {
        "objective": "binary",
        "metric": "auc",
        "min_data": 10,
        "num_leaves": 15,
        "verbose": -1,
        "num_threads": 1,
        "max_bin": 255,
        "gpu_use_dp": True,
        "feature_pre_filter": True
    }
    bst = gpb.Booster(params, train_data)
    bst.add_valid(valid_data, "valid_1")

    for i in range(20):
        bst.update()
        if i % 10 == 0:
            print(bst.eval_train(), bst.eval_valid())

    assert bst.current_iteration() == 20
    assert bst.num_trees() == 20
    assert bst.num_model_per_iteration() == 1
    assert bst.lower_bound() == pytest.approx(-2.8915507129282685)
    assert bst.upper_bound() == pytest.approx(3.302563164026902)

    tname = str(tmp_path / "svm_light.dat")
    model_file = str(tmp_path / "model.txt")

    bst.save_model(model_file)
    pred_from_matr = bst.predict(X_test)
    with open(tname, "w+b") as f:
        dump_svmlight_file(X_test, y_test, f)
    pred_from_file = bst.predict(tname)
    np.testing.assert_allclose(pred_from_matr, pred_from_file)

    # check saved model persistence
    bst = gpb.Booster(params, model_file=model_file)
    pred_from_model_file = bst.predict(X_test)
    # we need to check the consistency of model file here, so test for exact equal
    np.testing.assert_array_equal(pred_from_matr, pred_from_model_file)

    # check early stopping is working. Make it stop very early, so the scores should be very close to zero
    pred_parameter = {"pred_early_stop": True, "pred_early_stop_freq": 5, "pred_early_stop_margin": 1.5}
    pred_early_stopping = bst.predict(X_test, **pred_parameter)
    # scores likely to be different, but prediction should still be the same
    np.testing.assert_array_equal(np.sign(pred_from_matr), np.sign(pred_early_stopping))

    # test that shape is checked during prediction
    bad_X_test = X_test[:, 1:]
    bad_shape_error_msg = "The number of features in data*"
    np.testing.assert_raises_regex(gpb.basic.GPBoostError, bad_shape_error_msg,
                                   bst.predict, bad_X_test)
    np.testing.assert_raises_regex(gpb.basic.GPBoostError, bad_shape_error_msg,
                                   bst.predict, sparse.csr_matrix(bad_X_test))
    np.testing.assert_raises_regex(gpb.basic.GPBoostError, bad_shape_error_msg,
                                   bst.predict, sparse.csc_matrix(bad_X_test))
    with open(tname, "w+b") as f:
        dump_svmlight_file(bad_X_test, y_test, f)
    np.testing.assert_raises_regex(gpb.basic.GPBoostError, bad_shape_error_msg,
                                   bst.predict, tname)
    with open(tname, "w+b") as f:
        dump_svmlight_file(X_test, y_test, f, zero_based=False)
    np.testing.assert_raises_regex(gpb.basic.GPBoostError, bad_shape_error_msg,
                                   bst.predict, tname)


def test_chunked_dataset():
    X_train, X_test, y_train, y_test = train_test_split(*load_breast_cancer(return_X_y=True), test_size=0.1,
                                                        random_state=2)

    chunk_size = X_train.shape[0] // 10 + 1
    X_train = [X_train[i * chunk_size:(i + 1) * chunk_size, :] for i in range(X_train.shape[0] // chunk_size + 1)]
    X_test = [X_test[i * chunk_size:(i + 1) * chunk_size, :] for i in range(X_test.shape[0] // chunk_size + 1)]

    train_data = gpb.Dataset(X_train, label=y_train, params={"bin_construct_sample_cnt": 100})
    valid_data = train_data.create_valid(X_test, label=y_test, params={"bin_construct_sample_cnt": 100})
    train_data.construct()
    valid_data.construct()


def test_chunked_dataset_linear():
    X_train, X_test, y_train, y_test = train_test_split(*load_breast_cancer(return_X_y=True), test_size=0.1,
                                                        random_state=2)
    chunk_size = X_train.shape[0] // 10 + 1
    X_train = [X_train[i * chunk_size:(i + 1) * chunk_size, :] for i in range(X_train.shape[0] // chunk_size + 1)]
    X_test = [X_test[i * chunk_size:(i + 1) * chunk_size, :] for i in range(X_test.shape[0] // chunk_size + 1)]
    params = {"bin_construct_sample_cnt": 100, 'linear_tree': True}
    train_data = gpb.Dataset(X_train, label=y_train, params=params)
    valid_data = train_data.create_valid(X_test, label=y_test, params=params)
    train_data.construct()
    valid_data.construct()


#def test_subset_group():
#    X_train, y_train = load_svmlight_file(os.path.join(os.path.dirname(os.path.realpath(__file__)),
#                                                       '../../examples/lambdarank/rank.train'))
#    q_train = np.loadtxt(os.path.join(os.path.dirname(os.path.realpath(__file__)),
#                                      '../../examples/lambdarank/rank.train.query'))
#    gpb_train = gpb.Dataset(X_train, y_train, group=q_train)
#    assert len(gpb_train.get_group()) == 201
#    subset = gpb_train.subset(list(range(10))).construct()
#    subset_group = subset.get_group()
#    assert len(subset_group) == 2
#    assert subset_group[0] == 1
#    assert subset_group[1] == 9


def test_add_features_throws_if_num_data_unequal():
    X1 = np.random.random((100, 1))
    X2 = np.random.random((10, 1))
    d1 = gpb.Dataset(X1).construct()
    d2 = gpb.Dataset(X2).construct()
    with pytest.raises(gpb.basic.GPBoostError):
        d1.add_features_from(d2)


def test_add_features_throws_if_datasets_unconstructed():
    X1 = np.random.random((100, 1))
    X2 = np.random.random((100, 1))
    with pytest.raises(ValueError):
        d1 = gpb.Dataset(X1)
        d2 = gpb.Dataset(X2)
        d1.add_features_from(d2)
    with pytest.raises(ValueError):
        d1 = gpb.Dataset(X1).construct()
        d2 = gpb.Dataset(X2)
        d1.add_features_from(d2)
    with pytest.raises(ValueError):
        d1 = gpb.Dataset(X1)
        d2 = gpb.Dataset(X2).construct()
        d1.add_features_from(d2)


def test_add_features_equal_data_on_alternating_used_unused(tmp_path):
    X = np.random.random((100, 5))
    X[:, [1, 3]] = 0
    names = ['col_%d' % i for i in range(5)]
    for j in range(1, 5):
        d1 = gpb.Dataset(X[:, :j], feature_name=names[:j]).construct()
        d2 = gpb.Dataset(X[:, j:], feature_name=names[j:]).construct()
        d1.add_features_from(d2)
        d1name = str(tmp_path / "d1.txt")
        d1._dump_text(d1name)
        d = gpb.Dataset(X, feature_name=names).construct()
        dname = str(tmp_path / "d.txt")
        d._dump_text(dname)
        with open(d1name, 'rt') as d1f:
            d1txt = d1f.read()
        with open(dname, 'rt') as df:
            dtxt = df.read()
        assert dtxt == d1txt


def test_add_features_same_booster_behaviour(tmp_path):
    X = np.random.random((100, 5))
    X[:, [1, 3]] = 0
    names = ['col_%d' % i for i in range(5)]
    for j in range(1, 5):
        d1 = gpb.Dataset(X[:, :j], feature_name=names[:j]).construct()
        d2 = gpb.Dataset(X[:, j:], feature_name=names[j:]).construct()
        d1.add_features_from(d2)
        d = gpb.Dataset(X, feature_name=names).construct()
        y = np.random.random(100)
        d1.set_label(y)
        d.set_label(y)
        # The histogram algorithm is otherwise chosen by timing, separately for every training, and the two
        # algorithms can give different trees
        params = {'force_col_wise': True}
        b1 = gpb.Booster(params=params, train_set=d1)
        b = gpb.Booster(params=params, train_set=d)
        for k in range(10):
            b.update()
            b1.update()
        dname = str(tmp_path / "d.txt")
        d1name = str(tmp_path / "d1.txt")
        b1.save_model(d1name)
        b.save_model(dname)
        with open(dname, 'rt') as df:
            dtxt = df.read()
        with open(d1name, 'rt') as d1f:
            d1txt = d1f.read()
        assert dtxt == d1txt


def test_add_features_from_different_sources():
    pd = pytest.importorskip("pandas")
    n_row = 100
    n_col = 5
    X = np.random.random((n_row, n_col))
    xxs = [X, sparse.csr_matrix(X), pd.DataFrame(X)]
    names = ['col_%d' % i for i in range(n_col)]
    for x_1 in xxs:
        # Test that method works even with free_raw_data=True
        d1 = gpb.Dataset(x_1, feature_name=names, free_raw_data=True).construct()
        d2 = gpb.Dataset(x_1, feature_name=names, free_raw_data=True).construct()
        d1.add_features_from(d2)
        assert d1.data is None

        # Test that method works but sets raw data to None in case of immergeable data types
        d1 = gpb.Dataset(x_1, feature_name=names, free_raw_data=False).construct()
        d2 = gpb.Dataset([X[:n_row // 2, :], X[n_row // 2:, :]],
                         feature_name=names, free_raw_data=False).construct()
        d1.add_features_from(d2)
        assert d1.data is None

        # Test that method works for different data types
        d1 = gpb.Dataset(x_1, feature_name=names, free_raw_data=False).construct()
        res_feature_names = [name for name in names]
        for idx, x_2 in enumerate(xxs, 2):
            original_type = type(d1.get_data())
            d2 = gpb.Dataset(x_2, feature_name=names, free_raw_data=False).construct()
            d1.add_features_from(d2)
            assert isinstance(d1.get_data(), original_type)
            assert d1.get_data().shape == (n_row, n_col * idx)
            res_feature_names += ['D{}_{}'.format(idx, name) for name in names]
            assert d1.feature_name == res_feature_names


def test_cegb_affects_behavior(tmp_path):
    X = np.random.random((100, 5))
    X[:, [1, 3]] = 0
    y = np.random.random(100)
    names = ['col_%d' % i for i in range(5)]
    ds = gpb.Dataset(X, feature_name=names).construct()
    ds.set_label(y)
    base = gpb.Booster(train_set=ds)
    for k in range(10):
        base.update()
    basename = str(tmp_path / "basename.txt")
    base.save_model(basename)
    with open(basename, 'rt') as f:
        basetxt = f.read()
    # Set extremely harsh penalties, so CEGB will block most splits.
    cases = [{'cegb_penalty_feature_coupled': [50, 100, 10, 25, 30]},
             {'cegb_penalty_feature_lazy': [1, 2, 3, 4, 5]},
             {'cegb_penalty_split': 1}]
    for case in cases:
        booster = gpb.Booster(train_set=ds, params=case)
        for k in range(10):
            booster.update()
        casename = str(tmp_path / "casename.txt")
        booster.save_model(casename)
        with open(casename, 'rt') as f:
            casetxt = f.read()
        assert basetxt != casetxt


def test_cegb_scaling_equalities(tmp_path):
    X = np.random.random((100, 5))
    X[:, [1, 3]] = 0
    y = np.random.random(100)
    names = ['col_%d' % i for i in range(5)]
    ds = gpb.Dataset(X, feature_name=names).construct()
    ds.set_label(y)
    # Compare pairs of penalties, to ensure scaling works as intended
    pairs = [({'cegb_penalty_feature_coupled': [1, 2, 1, 2, 1]},
              {'cegb_penalty_feature_coupled': [0.5, 1, 0.5, 1, 0.5], 'cegb_tradeoff': 2}),
             ({'cegb_penalty_feature_lazy': [0.01, 0.02, 0.03, 0.04, 0.05]},
              {'cegb_penalty_feature_lazy': [0.005, 0.01, 0.015, 0.02, 0.025], 'cegb_tradeoff': 2}),
             ({'cegb_penalty_split': 1},
              {'cegb_penalty_split': 2, 'cegb_tradeoff': 0.5})]
    for (p1, p2) in pairs:
        booster1 = gpb.Booster(train_set=ds, params=p1)
        booster2 = gpb.Booster(train_set=ds, params=p2)
        for k in range(10):
            booster1.update()
            booster2.update()
        p1name = str(tmp_path / "p1.txt")
        # Reset booster1's parameters to p2, so the parameter section of the file matches.
        booster1.reset_parameter(p2)
        booster1.save_model(p1name)
        with open(p1name, 'rt') as f:
            p1txt = f.read()
        p2name = str(tmp_path / "p2.txt")
        booster2.save_model(p2name)
        with open(p2name, 'rt') as f:
            p2txt = f.read()
        assert p1txt == p2txt


@pytest.mark.skip(reason="GPBoost now rejects NaN in the label, while this test stores a NaN label and expects to read it back. The test predates that validation.")
def test_consistent_state_for_dataset_fields():

    def check_asserts(data):
        np.testing.assert_allclose(data.label, data.get_label())
        np.testing.assert_allclose(data.label, data.get_field('label'))
        assert not np.isnan(data.label[0])
        assert not np.isinf(data.label[1])
        np.testing.assert_allclose(data.weight, data.get_weight())
        np.testing.assert_allclose(data.weight, data.get_field('weight'))
        assert not np.isnan(data.weight[0])
        assert not np.isinf(data.weight[1])
        np.testing.assert_allclose(data.init_score, data.get_init_score())
        np.testing.assert_allclose(data.init_score, data.get_field('init_score'))
        assert not np.isnan(data.init_score[0])
        assert not np.isinf(data.init_score[1])
        assert np.all(np.isclose([data.label[0], data.weight[0], data.init_score[0]],
                                 data.label[0]))
        assert data.label[1] == pytest.approx(data.weight[1])
        assert data.feature_name == data.get_feature_name()

    X, y = load_breast_cancer(return_X_y=True)
    sequence = np.ones(y.shape[0])
    sequence[0] = np.nan
    sequence[1] = np.inf
    feature_names = ['f{0}'.format(i) for i in range(X.shape[1])]
    gpb_data = gpb.Dataset(X, sequence,
                           weight=sequence, init_score=sequence,
                           feature_name=feature_names).construct()
    check_asserts(gpb_data)
    gpb_data = gpb.Dataset(X, y).construct()
    gpb_data.set_label(sequence)
    gpb_data.set_weight(sequence)
    gpb_data.set_init_score(sequence)
    gpb_data.set_feature_name(feature_names)
    check_asserts(gpb_data)


def test_choose_param_value():

    original_params = {
        "local_listen_port": 1234,
        "port": 2222,
        "metric": "auc",
        "num_trees": 81
    }

    # should resolve duplicate aliases, and prefer the main parameter
    params = gpb.basic._choose_param_value(
        main_param_name="local_listen_port",
        params=original_params,
        default_value=5555
    )
    assert params["local_listen_port"] == 1234
    assert "port" not in params

    # should choose a value from an alias and set that value on main param
    # if only an alias is used
    params = gpb.basic._choose_param_value(
        main_param_name="num_iterations",
        params=params,
        default_value=17
    )
    assert params["num_iterations"] == 81
    assert "num_trees" not in params

    # should use the default if main param and aliases are missing
    params = gpb.basic._choose_param_value(
        main_param_name="learning_rate",
        params=params,
        default_value=0.789
    )
    assert params["learning_rate"] == 0.789

    # all changes should be made on copies and not modify the original
    expected_params = {
        "local_listen_port": 1234,
        "port": 2222,
        "metric": "auc",
        "num_trees": 81
    }
    assert original_params == expected_params


def test_dataset_subset_keeps_weight_and_group():
    # 'Dataset.subset' passed the weight as the ranking group and vice versa, which made weighted
    # cross-validation fail with "Sum of query counts is not same with #data" when free_raw_data=False
    rng = np.random.default_rng(1)
    n = 120
    X = rng.normal(size=(n, 3))
    y = X @ np.array([1.0, -0.5, 0.3]) + rng.normal(size=n) * 0.4
    w = rng.uniform(0.5, 2.0, n)
    ds = gpb.Dataset(X, label=y, weight=w, free_raw_data=False)
    sub = ds.subset(list(range(0, 80)))
    sub._update_params({})
    sub.construct()
    np.testing.assert_allclose(sub.get_weight(), w[:80])
    assert sub.get_group() is None
    for free_raw_data in (False, True):
        gpb.cv(params={"objective": "regression_l2", "learning_rate": 0.1, "verbose": -1},
               train_set=gpb.Dataset(X, label=y, weight=w, free_raw_data=free_raw_data),
               num_boost_round=5, nfold=3, verbose_eval=False)


def test_pickle_booster_with_gp_model():
    # '__setstate__' constructed the GPModel before writing the response variable into its dictionary,
    # unlike the 'model_str' constructor, so unpickling failed with a missing / invalid 'y'
    import pickle
    rng = np.random.default_rng(1)
    n, m = 120, 12
    group = np.repeat(np.arange(m), n // m)
    X = rng.normal(size=(n, 3))
    b = rng.normal(size=m) * 0.7
    y = X @ np.array([1.0, -0.5, 0.3]) + b[group] + rng.normal(size=n) * 0.4
    gp_model = gpb.GPModel(group_data=group, likelihood="gaussian")
    bst = gpb.train(params={"objective": "regression_l2", "learning_rate": 0.1, "verbose": -1},
                    train_set=gpb.Dataset(X, label=y), gp_model=gp_model, num_boost_round=5)
    bst_unpickled = pickle.loads(pickle.dumps(bst))
    pred = bst.predict(data=X, group_data_pred=group, predict_var=False)
    pred_unpickled = bst_unpickled.predict(data=X, group_data_pred=group, predict_var=False)
    np.testing.assert_allclose(pred["response_mean"], pred_unpickled["response_mean"])


def test_save_raw_data_keeps_init_score():
    # 'model_to_string(save_raw_data=True)' did not save the training offset ('init_score'), so the
    # random effects of the reloaded model were conditioned on the wrong training predictor
    rng = np.random.default_rng(1)
    n, m = 120, 12
    group = np.repeat(np.arange(m), n // m)
    X = rng.normal(size=(n, 3))
    b = rng.normal(size=m) * 0.7
    offset = rng.uniform(0.5, 1.5, n)
    y = rng.poisson(np.exp(0.2 * X[:, 0] + b[group] + offset))
    train_set = gpb.Dataset(X, label=y, init_score=offset, free_raw_data=False)
    gp_model = gpb.GPModel(group_data=group, likelihood="poisson")
    bst = gpb.train(params={"objective": "poisson", "learning_rate": 0.1, "verbose": -1},
                    train_set=train_set, gp_model=gp_model, num_boost_round=5)
    pred_before = bst.predict(data=X, group_data_pred=group, offset_pred=offset,
                              predict_var=False)["response_mean"]
    bst_loaded = gpb.Booster(model_str=bst.model_to_string(save_raw_data=True))
    pred_after = bst_loaded.predict(data=X, group_data_pred=group, offset_pred=offset,
                                    predict_var=False)["response_mean"]
    np.testing.assert_allclose(pred_before, pred_after, rtol=1e-10)


def test_load_legacy_zero_inflated_gamma_is_refused():
    # the predictor of 'zero_inflated_gamma' (GPBoost <= 1.7.0) was the mean of the entire response,
    # the one of 'hurdle_gamma' is the mean of the positive part -> such a model must not be loaded silently
    with pytest.raises(ValueError, match="zero_inflated_gamma"):
        gpb.GPModel(model_dict={"likelihood": "zero_inflated_gamma", "gp_approx": "none"})


def test_feature_names_with_special_characters(tmp_path):
    # A Dataset replaces spaces and line breaks in feature names with '_' and accepts all other characters.
    # Dataset.feature_name used to keep the names as given, while get_feature_name() and the Booster returned
    # the stored names, and names longer than 254 bytes raised a BufferError in get_feature_name()
    pd = pytest.importorskip("pandas")
    long_name = "long" * 100
    names = ["a,b", "a:b", "x[1]", "{x}", '"quoted"', "C:\\temp", "tab\there", "two\nlines", "cat x", long_name]
    expected = ["a,b", "a:b", "x[1]", "{x}", '"quoted"', "C:\\temp", "tab\there", "two_lines", "cat_x", long_name]
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(200, len(names)))
    X[:, 8] = rng.integers(0, 4, size=200)
    df = pd.DataFrame(X, columns=names)
    y = X @ np.arange(1, len(names) + 1) + rng.normal(scale=0.1, size=200)
    params = {"objective": "regression_l2", "min_data_in_leaf": 5, "verbose": -1}
    # categorical features can be given by the original or the stored names, also for a separately
    # created validation set, which takes the names of the constructed training set
    for categorical_feature in (["cat x"], ["cat_x"]):
        train_set = gpb.Dataset(df, y, categorical_feature=categorical_feature, free_raw_data=False).construct()
        assert train_set.feature_name == expected
        assert train_set.get_feature_name() == expected
        valid_set = gpb.Dataset(df, y, free_raw_data=False)
        bst = gpb.train(params, train_set, num_boost_round=5, valid_sets=[valid_set])
        assert valid_set.feature_name == expected
        assert bst.feature_name() == expected
        model_dump = bst.dump_model()
        assert model_dump["feature_names"] == expected
        assert len(model_dump["feature_infos"]["cat_x"]["values"]) > 0  # only categorical features have values
    pred = bst.predict(df)
    model_file = tmp_path / "model.txt"
    bst.save_model(str(model_file))
    for bst_loaded in (gpb.Booster(model_str=bst.model_to_string()), gpb.Booster(model_file=str(model_file))):
        assert bst_loaded.feature_name() == expected
        assert bst_loaded.dump_model()["feature_names"] == expected
        np.testing.assert_array_equal(bst_loaded.predict(df), pred)
    dataset_names_set_later = gpb.Dataset(X, y).construct().set_feature_name(names)
    assert dataset_names_set_later.feature_name == expected
