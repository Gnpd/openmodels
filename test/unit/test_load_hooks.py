"""Post-load hooks: what runs on an estimator after its attributes are loaded, in which order.

The order is one tuple in `_load_hooks.py`; these tests pin it, the way `test_handler_order.py`
pins the save order, and check that each hook leaves estimators it isn't about alone.
"""

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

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
