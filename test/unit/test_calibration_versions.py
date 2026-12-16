"""Models another scikit-learn version would silently give other probabilities are refused.

- CalibratedClassifierCV across 1.10, which changed what its calibrators read. The files here
  are saved by the running version and marked as from the other side of 1.10. Which cases
  change was measured with files from 1.6.1, 1.9.1 and 1.10.0.
- LogisticRegression from before 1.8, which removed `multi_class`.
"""

import warnings

import numpy as np
import pytest
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

RUNNING = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
OTHER_SIDE = "1.9.1" if RUNNING >= (1, 10) else "1.10.0"
HAS_MULTI_CLASS = "multi_class" in LogisticRegression().get_params()

pytestmark = pytest.mark.filterwarnings("ignore")

X, y3 = load_iris(return_X_y=True)
y2 = (y3 == 2).astype(int)

# scores only / probabilities only / both, and both through a delegating estimator
DECISION, PROBA, BOTH = LinearSVC(), GaussianNB(), LogisticRegression()
PIPELINE = make_pipeline(StandardScaler(), LogisticRegression())
SEARCH = GridSearchCV(LogisticRegression(), {"fit_intercept": [True]}, cv=2)


def _save(model, version=None) -> dict:
    data = SklearnSerializer().serialize(model)
    if version is not None:
        data["metadata"]["domain_version"] = version
    return data


def _calibrated(estimator, method, y):
    if method == "temperature" and RUNNING < (1, 8):
        pytest.skip("temperature is new in scikit-learn 1.8")
    return CalibratedClassifierCV(estimator, method=method, cv=3).fit(X, y)


@pytest.mark.parametrize(
    "estimator, method, y",
    [
        (PROBA, "sigmoid", y2),
        (PROBA, "sigmoid", y3),
        (BOTH, "sigmoid", y3),
        (BOTH, "isotonic", y2),
        (BOTH, "isotonic", y3),
        (PIPELINE, "isotonic", y2),
        (BOTH, "temperature", y2),
    ],
)
def test_changed_calibration_is_refused(estimator, method, y):
    model = _calibrated(estimator, method, y)
    with pytest.raises(DeserializationError, match="CalibratedClassifierCV was saved"):
        SklearnSerializer().deserialize(_save(model, OTHER_SIDE))
    nested = make_pipeline(StandardScaler(), model).fit(X, y)
    with pytest.raises(DeserializationError, match="CalibratedClassifierCV was saved"):
        SklearnSerializer().deserialize(_save(nested, OTHER_SIDE))

    loaded = SklearnSerializer().deserialize(_save(model))  # same version
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize(
    "estimator, method, y",
    [
        (DECISION, "sigmoid", y2),
        (DECISION, "sigmoid", y3),
        (DECISION, "isotonic", y3),
        (DECISION, "temperature", y2),
        (PROBA, "isotonic", y2),
        (PROBA, "isotonic", y3),
        (PROBA, "temperature", y3),
        (BOTH, "sigmoid", y2),
        (PIPELINE, "sigmoid", y2),
        (SEARCH, "sigmoid", y2),
        (BOTH, "temperature", y3),
    ],
)
def test_unchanged_calibration_loads(estimator, method, y):
    model = _calibrated(estimator, method, y)
    loaded = SklearnSerializer().deserialize(_save(model, OTHER_SIDE))
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("slope, warns", [(-1.0, False), (-0.01, True)])
def test_clipping_of_extreme_scores_warns(slope, warns):
    """1.10 clips a certain classifier's scores; a steep calibrator gives 0 or 1 there anyway."""
    model = _calibrated(BOTH, "sigmoid", y2)
    for calibrated in model.calibrated_classifiers_:
        calibrated.calibrators[0].a_ = slope
        calibrated.calibrators[0].b_ = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SklearnSerializer().deserialize(_save(model, OTHER_SIDE))
    assert any("extreme scores" in str(w.message) for w in caught) == warns


# ==== multi_class ====


def _with_multi_class(model, multi_class, solver="lbfgs") -> dict:
    """`model`'s file as scikit-learn < 1.8 wrote it."""
    data = _save(model, "1.7.2")
    data["params"].update(multi_class=multi_class, solver=solver)
    data["param_types"].update(multi_class="str", solver="str")
    return data


@pytest.mark.skipif(HAS_MULTI_CLASS, reason="this version has multi_class")
@pytest.mark.parametrize("cls", [LogisticRegression, LogisticRegressionCV])
@pytest.mark.parametrize(
    "y, multi_class, solver, refused",
    [
        (y3, "ovr", "lbfgs", True),
        (y3, "deprecated", "liblinear", True),  # one-vs-rest by default
        (y3, "auto", "liblinear", True),
        (y2, "multinomial", "lbfgs", True),
        (y3, "deprecated", "lbfgs", False),
        (y3, "multinomial", "lbfgs", False),
        (y2, "ovr", "lbfgs", False),
        (y2, "deprecated", "liblinear", False),
    ],
)
def test_removed_multi_class(cls, y, multi_class, solver, refused):
    data = _with_multi_class(cls().fit(X, y), multi_class, solver)
    if refused:
        with pytest.raises(DeserializationError, match="removed multi_class"):
            SklearnSerializer().deserialize(data)
    else:
        SklearnSerializer().deserialize(data)


@pytest.mark.skipif(not HAS_MULTI_CLASS, reason="removed in scikit-learn 1.8")
@pytest.mark.parametrize("y, multi_class", [(y3, "ovr"), (y2, "multinomial")])
def test_multi_class_round_trips_where_it_exists(y, multi_class):
    model = LogisticRegression(multi_class=multi_class).fit(X, y)
    loaded = SklearnSerializer().deserialize(_save(model))
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
