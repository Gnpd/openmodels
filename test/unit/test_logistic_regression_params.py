"""LogisticRegression's and LogisticRegressionCV's params in files from before scikit-learn 1.10.

1.10 removed `penalty`, which is now told from `l1_ratio` and `C`. Dropping it on load kept the
predictions, but fitting again gave another model: an L1 one silently became L2.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GridSearchCV

from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

pytestmark = [
    pytest.mark.filterwarnings("ignore"),
    pytest.mark.skipif(
        "penalty" in LogisticRegression().get_params(),
        reason="scikit-learn before 1.10 takes penalty as saved",
    ),
]

X, y = load_iris(return_X_y=True)

# What 1.6-1.7 and 1.8-1.9 saved -> what 1.10 needs: (penalty, l1_ratio) -> (l1_ratio, C).
CASES = [
    ("l2", None, 0.0, 0.5),  # the defaults before 1.8
    ("deprecated", 0.0, 0.0, 0.5),  # the defaults in 1.8 and 1.9
    ("deprecated", None, 0.0, 0.5),
    ("deprecated", 1.0, 1.0, 0.5),
    ("deprecated", 0.3, 0.3, 0.5),
    ("l1", None, 1.0, 0.5),
    ("l1", 0.0, 1.0, 0.5),
    ("l2", 0.3, 0.0, 0.5),  # penalty decided, not l1_ratio
    ("elasticnet", 0.3, 0.3, 0.5),
    (None, None, 0.0, np.inf),
    (None, 0.0, 0.0, np.inf),
]


def _older(data: dict, **params) -> dict:
    """`data` with the params an older scikit-learn saved."""
    for name, value in params.items():
        data["params"][name] = value
        data["param_types"][name] = None if value is None else type(value).__name__
    data.pop("metadata", None)
    return data


@pytest.mark.parametrize("penalty, saved, l1_ratio, C", CASES)
@pytest.mark.parametrize("fitted", [True, False])
def test_penalty_becomes_l1_ratio_and_c(penalty, saved, l1_ratio, C, fitted):
    settings = dict(solver="saga", tol=1e-3, max_iter=1000, random_state=0)
    expected = LogisticRegression(C=C, l1_ratio=l1_ratio, **settings)
    original = LogisticRegression(C=0.5, **settings)
    if fitted:
        original.fit(X, y)
    data = _older(
        SklearnSerializer().serialize(original), penalty=penalty, l1_ratio=saved
    )
    loaded = SklearnSerializer().deserialize(data)
    assert loaded.get_params() == expected.get_params()
    np.testing.assert_array_equal(loaded.fit(X, y).coef_, expected.fit(X, y).coef_)


def test_estimator_inside_a_search():
    """The search's `estimator` isn't fitted, so it has no load hooks."""
    search = GridSearchCV(
        LogisticRegression(solver="saga", max_iter=200, random_state=0),
        {"tol": [1e-2]},
        cv=2,
    ).fit(X, y)
    data = SklearnSerializer().serialize(search)
    _older(data["params"]["estimator"], penalty="l1", l1_ratio=None)
    data.pop("metadata", None)
    assert SklearnSerializer().deserialize(data).estimator.l1_ratio == 1.0


@pytest.mark.parametrize(
    "penalty, saved, l1_ratios",
    [
        ("l2", None, (0.0,)),
        ("l1", None, (1.0,)),
        ("l1", "warn", (1.0,)),
        ("l1", (0.2, 0.5), (1.0,)),
        ("deprecated", "warn", (0.0,)),
        ("deprecated", (0.2, 0.5), (0.2, 0.5)),
        ("elasticnet", (0.2, 0.5), (0.2, 0.5)),
    ],
)
def test_unfitted_logistic_regression_cv(penalty, saved, l1_ratios):
    # 1.10 can't even save a model with l1_ratios=None, so that one is written into the file.
    ratios = {} if saved is None else {"l1_ratios": saved}
    model = LogisticRegressionCV(use_legacy_attributes="warn", **ratios)
    data = _older(SklearnSerializer().serialize(model), penalty=penalty)
    if saved is None:
        _older(data, l1_ratios=None)
    loaded = SklearnSerializer().deserialize(data)
    assert tuple(loaded.l1_ratios) == l1_ratios
    assert loaded.use_legacy_attributes is True


def test_files_from_1_10_are_unchanged():
    model = LogisticRegression(alpha=0.1, l1_ratio=0.4)
    loaded = SklearnSerializer().deserialize(SklearnSerializer().serialize(model))
    assert loaded.get_params() == model.get_params()
