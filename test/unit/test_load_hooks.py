"""Post-load hooks: what runs on an estimator after its attributes are loaded, in which order.

The order is one tuple in `_load_hooks.py`; these tests pin it, the way `test_handler_order.py`
pins the save order, and check that each hook leaves estimators it isn't about alone.
"""

import inspect
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
)
from sklearn.multioutput import ClassifierChain, RegressorChain
from sklearn.svm import SVC, SVR

from openmodels.serializers.sklearn import _load_hooks
from openmodels.serializers.sklearn._load_hooks import (
    DERIVED_ATTRIBUTE_REBUILDS,
    POST_LOAD_HOOKS,
)
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


def test_post_load_order():
    assert [hook.__name__ for hook in POST_LOAD_HOOKS] == [
        "resolve_birch_leaf_links",
        "rebuild_neighbors_tree",
        "rebuild_kernel_density_tree",
        "check_feature_widths",
        "default_tree_categorical_state",
        "migrate_logistic_regression_cv",
        "default_ridge_classifier_classes",
        "default_simple_imputer_fill_dtype",
        "default_svm_effective_probability",
        "default_sparse_coder_shape",
        "refuse_removed_multi_class",
        "refuse_changed_calibration",
        "rebuild_hist_gradient_boosting_state",
        "rebuild_mlp_best_weights",
        "rebuild_gradient_boosting_state",
        "rebuild_glm_loss",
        "rebuild_label_propagation_knn",
        "restore_precomputed_svm_shape",
        "rebuild_lda_max_components",
        "rebuild_search_scorer",
        "rebuild_tuned_threshold_curve_scorer",
        "rebuild_spline_knot_mask",
        "rebuild_iterative_imputer_state",
        "check_fitted_state",
        "check_mlp_optimizer",
        "warn_unrecoverable_state",
    ]


def test_order_constraints():
    """The two dependencies the order exists for: widths are validated before any rebuild
    reads n_features_in_, and the fitted-state check runs after the rebuilds set _loss.
    """
    order = list(POST_LOAD_HOOKS)
    first_rebuild = order.index(DERIVED_ATTRIBUTE_REBUILDS[0])
    last_rebuild = order.index(DERIVED_ATTRIBUTE_REBUILDS[-1])
    assert order.index(_load_hooks.check_feature_widths) < first_rebuild
    assert order.index(_load_hooks.check_fitted_state) > last_rebuild


@pytest.mark.parametrize("hook", POST_LOAD_HOOKS, ids=lambda h: h.__name__)
def test_hook_leaves_other_estimators_alone(hook, recwarn):
    model = LinearRegression().fit(np.eye(3), [0.0, 1.0, 2.0])
    before = dict(vars(model))
    node = {"estimator_class": "LinearRegression", "attributes": {}}
    hook(SklearnSerializer(), model, node)
    assert vars(model).keys() == before.keys()
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_gradient_boosting_rng_is_the_global_one_again():
    """With random_state=None, fit draws from NumPy's global RandomState, which a file can't
    hold: the hook points `_rng` back at it."""
    model = GradientBoostingRegressor(n_estimators=2).fit(
        np.eye(4), [0.0, 1.0, 2.0, 3.0]
    )
    del model._rng
    _load_hooks.rebuild_gradient_boosting_state(SklearnSerializer(), model, {})
    assert model._rng is np.random.mtrand._rand


@pytest.mark.parametrize(
    "cls, name, placeholder, meaning",
    [
        (SVC, "probability", "deprecated", False),
        (LogisticRegressionCV, "scoring", "warn", None),
    ],
)
def test_placeholder_default_of_a_newer_version(cls, name, placeholder, meaning):
    """scikit-learn's "this param is deprecated" defaults mean nothing to an older version: it
    would take "deprecated" as a true `probability`."""
    params = {name: placeholder}
    _load_hooks.migrate_params(cls, dict(params), params)
    default = inspect.signature(cls).parameters[name].default
    assert params[name] == (placeholder if default == placeholder else meaning)


@pytest.mark.parametrize(
    "stored, name, valid_names, expected",
    [
        # Up to 1.6 only base_estimator, in 1.7 and 1.8 both, from 1.9 only estimator.
        ({"base_estimator": {}}, "base_estimator", ["estimator"], "estimator"),
        ({"estimator": {}}, "estimator", ["base_estimator"], "base_estimator"),
        (
            {"base_estimator": {}, "estimator": None},
            "base_estimator",
            ["estimator"],
            "estimator",
        ),
        # Not set: "deprecated" mustn't replace the one that is.
        (
            {"base_estimator": "deprecated", "estimator": {}},
            "base_estimator",
            ["estimator"],
            "base_estimator",
        ),
        (
            {"base_estimator": {}},
            "base_estimator",
            ["base_estimator"],
            "base_estimator",
        ),
        # A 1.7/1.8 file set base_estimator: its unset estimator is dropped on 1.9+, so it
        # doesn't overwrite the one that is set.
        (
            {"base_estimator": {}, "estimator": None},
            "estimator",
            ["estimator"],
            "base_estimator",
        ),
        (
            {"estimator": "deprecated", "base_estimator": {}},
            "estimator",
            ["estimator"],
            "base_estimator",
        ),
        (
            {"estimator": {}, "base_estimator": {}},
            "estimator",
            ["estimator"],
            "estimator",
        ),
        ({"alpha": 1.0}, "alpha", ["estimator"], "alpha"),
    ],
)
def test_chain_base_estimator_is_renamed(stored, name, valid_names, expected):
    assert _load_hooks.running_param_name(valid_names, stored, name) == expected


def test_older_regressor_chain_loads():
    model = RegressorChain(LinearRegression()).fit(np.eye(3), np.eye(3)[:, :2])
    data = SklearnSerializer().serialize(model)
    names = inspect.signature(RegressorChain.__init__).parameters
    if "estimator" in names:  # as 1.6 saved it
        for part in ("params", "param_types", "param_dtypes"):
            saved = data[part]
            saved.pop("base_estimator", None)
            if "estimator" in saved:
                saved["base_estimator"] = saved.pop("estimator")
    loaded = SklearnSerializer().deserialize(data)
    np.testing.assert_allclose(loaded.predict(np.eye(3)), model.predict(np.eye(3)))


@pytest.mark.skipif(
    "base_estimator" in inspect.signature(ClassifierChain.__init__).parameters,
    reason="up to 1.8 the class takes base_estimator itself",
)
def test_chain_saved_with_base_estimator_on_1_8_loads():
    """1.7 and 1.8 save both names; with base_estimator= set, estimator is None and comes after
    it (get_params is sorted). Loaded on 1.9+, the None mustn't replace the estimator.
    """
    X = np.random.RandomState(0).rand(20, 3)
    Y = (X[:, :2] > 0.5).astype(int)
    model = ClassifierChain(LogisticRegression()).fit(X, Y)
    data = SklearnSerializer().serialize(model)
    for part in ("params", "param_types", "param_dtypes"):
        saved = data.get(part, {})
        if "estimator" in saved:
            moved = {"base_estimator": saved.pop("estimator")}
            if part == "params":
                moved["estimator"] = None
            data[part] = {**moved, **saved}
    loaded = SklearnSerializer().deserialize(data)
    assert isinstance(loaded.get_params()["estimator"], LogisticRegression)
    clone(loaded)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


@pytest.mark.parametrize("probability", [True, False])
def test_older_sparse_svm_predicts(probability):
    """Files from before 1.9 have no `_effective_probability`."""
    X = csr_matrix(np.random.RandomState(0).rand(30, 3))
    y = np.arange(30) % 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # probability is deprecated from 1.9
        svc = SVC(probability=probability, random_state=0).fit(X, y)
    for model in (svc, SVR().fit(X, y)):
        data = SklearnSerializer().serialize(model)
        data["attributes"].pop("_effective_probability", None)
        loaded = SklearnSerializer().deserialize(data)
        np.testing.assert_allclose(loaded.predict(X), model.predict(X))
        if model is svc and probability:
            np.testing.assert_allclose(loaded.predict_proba(X), svc.predict_proba(X))
