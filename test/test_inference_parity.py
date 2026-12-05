"""
Post-load inference parity: for every supported estimator, every public inference method must
give the same result on the original fitted model and on its serialize -> deserialize copy.

The smoke tests (run_test_model) compare only predict/transform, and scikit-learn's conformance
battery never calls get_feature_names_out, staged_*, dbscan_clustering, ... So private state
that only those methods need could go unsaved unnoticed (see test_private_attributes.py).

`test_every_public_method_is_classified` keeps "every" true: a public method scikit-learn adds
to a supported estimator fails it until it's listed in INFERENCE_CALLS or NOT_INFERENCE.
"""

import copy
import inspect
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Dict

import numpy as np
import pytest
from sklearn.base import is_regressor
from sklearn.linear_model import LogisticRegression

from openmodels.core import SerializationManager
from openmodels.format_registry import FormatRegistry
from openmodels.serializers.sklearn.sklearn_serializer import (
    ALL_ESTIMATORS,
    NOT_SUPPORTED_ESTIMATORS,
    SklearnSerializer,
)
from openmodels.utils._inference import (  # noqa: F401 (re-exported)
    INFERENCE_CALLS,
    NOT_INFERENCE,
    _assert_same,
    _check_method,
    _has_method,
    _normalize,
)
from test._estimator_construction import construct

pytestmark = pytest.mark.filterwarnings("ignore")

# Sorted so test ids don't depend on registration order; a format registered later is covered too.
FORMATS = sorted(FormatRegistry._converters)

ESTIMATOR_NAMES = sorted(
    name
    for name in ALL_ESTIMATORS
    if not name.startswith("_") and name not in NOT_SUPPORTED_ESTIMATORS
)

# ==== which methods are compared ====

# INFERENCE_CALLS / NOT_INFERENCE and the comparison helpers live in openmodels.utils._inference,
# shared with openmodels.utils.estimator_checks; they're imported above and re-exported from here
# for the tests that import them from this module.

# Known, understood parity gaps: (estimator, method) -> reason. Each must still fail; once it
# passes, the test asks for the entry to be removed.
KNOWN_GAPS: Dict[tuple, str] = {}

# ==== data ====

rng = np.random.RandomState(0)
X = rng.rand(60, 4) + 0.1  # positive: needed by e.g. MultinomialNB, chi2, NMF
y = (X[:, 0] + X[:, 1] > 1.1).astype(int)
yr = X @ np.array([1.0, -2.0, 0.5, 3.0])
DOCS = [f"doc {i} word{i % 7} token{i % 3} shared" for i in range(60)]


def _data_for(name: str, estimator: Any) -> SimpleNamespace:
    """What to fit `estimator` on (fit_args) and what to call its methods with (X, y)."""
    target = yr if is_regressor(estimator) else y
    data = SimpleNamespace(X=X, y=target, fit_args=(X, target))
    if name.startswith("MultiTask") or name in (
        "MultiOutputRegressor",
        "RegressorChain",
    ):
        data.y = np.c_[yr, -yr]
    elif name in ("MultiOutputClassifier", "ClassifierChain"):
        data.y = np.c_[y, 1 - y]
    elif name in ("GammaRegressor", "PoissonRegressor"):
        data.y = yr - yr.min() + 1  # strictly positive
    elif name == "IsotonicRegression":
        data.X = X[:, 0]
    elif name == "KernelCenterer":
        data.X = X @ X.T
    elif name in ("CountVectorizer", "TfidfVectorizer", "HashingVectorizer"):
        data.X = DOCS
    elif name in ("DictVectorizer", "FeatureHasher"):
        data.X = [
            {"a": float(r[0]), "b": float(r[1]), f"c{i % 3}": 1.0}
            for i, r in enumerate(X)
        ]
    elif name in ("LabelEncoder", "LabelBinarizer"):
        data.X = y
        data.fit_args = (y,)
        return data
    elif name == "MultiLabelBinarizer":
        data.X = [{int(v), int(v) + 1} for v in y]
        data.fit_args = (data.X,)
        return data
    elif name == "PatchExtractor":
        data.X = rng.rand(3, 20, 20)  # the default patch size is a tenth of the image
    elif name in ("KNNImputer", "SimpleImputer", "MissingIndicator"):
        data.X = X.copy()
        data.X[::5, 1] = np.nan  # without NaNs, transform never reads the fitted data
    elif name == "ColumnTransformer":
        data.X = np.c_[X[:, :2], (X[:, 2] * 3).astype(int)]
    data.fit_args = (data.X, data.y)
    return data


def _construct(name: str) -> Any:
    cls = ALL_ESTIMATORS[name]
    if name == "SparseCoder":
        estimator = cls(dictionary=rng.rand(3, X.shape[1]))
    elif name == "FrozenEstimator":
        estimator = cls(LogisticRegression().fit(X, y))
    else:
        estimator = construct(cls)
    if "random_state" in estimator.get_params(deep=False):
        estimator.set_params(random_state=0)
    return estimator


def _positional_args(method: Callable, args: tuple) -> tuple:
    """As many of `args` as `method` takes positionally (fit(X, y) vs fit(X), likewise
    partial_fit). Decided from the signature, not by retrying after a TypeError: that retry
    also caught TypeErrors raised inside the method (e.g. a param left at None) and reported
    them as "missing 1 required positional argument"."""
    positional = [
        p
        for p in inspect.signature(method).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return args[: len(positional)]


def _fit(estimator: Any, data: SimpleNamespace) -> None:
    estimator.fit(*_positional_args(estimator.fit, data.fit_args))


@lru_cache(maxsize=None)
def _fitted(name: str) -> tuple:
    """The fitted estimator and its data, fitted once per module and never called on: each
    test calls methods on a deep copy, so seeded random state starts identical every time.
    """
    estimator = _construct(name)
    data = _data_for(name, estimator)
    _fit(estimator, data)
    return estimator, data


# ==== tests ====


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_inference_parity(name, format_name):
    pristine, data = _fitted(name)
    manager = SerializationManager(SklearnSerializer())
    loaded_pristine = manager.deserialize(
        manager.serialize(pristine, format_name), format_name
    )

    failures, stale, compared = [], [], 0
    for method in INFERENCE_CALLS:
        known = KNOWN_GAPS.get((name, method))
        # A fresh pair per method: some methods set missing private state as a side effect
        # (StackingClassifier.predict sets _n_feature_outs), which would hide a later method's
        # failure on a freshly loaded model.
        original = copy.deepcopy(pristine)
        loaded = copy.deepcopy(loaded_pristine)
        try:
            compared += _check_method(
                INFERENCE_CALLS[method], method, original, loaded, data
            )
        except AssertionError as e:
            if known is None:
                failures.append(f"{method}: {str(e).strip()[:300]}")
            continue
        except Exception as e:
            if known is None:
                failures.append(f"{method}: {type(e).__name__}: {str(e)[:300]}")
            continue
        if known is not None:
            stale.append(f"{method} ({known})")

    assert (
        not failures
    ), f"{name} [{format_name}] differs after loading:\n  " + "\n  ".join(failures)
    assert not stale, f"{name}: KNOWN_GAPS entries now pass, remove them: {stale}"
    # Guards against a data recipe that makes every method raise on both copies.
    has_any = any(_has_method(pristine, method) for method in INFERENCE_CALLS)
    assert (
        compared or not has_any
    ), f"{name}: no inference method returned a result to compare"


def test_every_public_method_is_classified():
    """A public method on a supported estimator that's neither compared nor listed as
    non-inference (e.g. one added by a new scikit-learn release) must be classified."""
    classified = set(INFERENCE_CALLS) | set(NOT_INFERENCE)
    unclassified = {}
    for name in ESTIMATOR_NAMES:
        cls = ALL_ESTIMATORS[name]
        for method in dir(cls):
            if method.startswith("_") or method in classified:
                continue
            if isinstance(inspect.getattr_static(cls, method), property):
                continue
            if callable(getattr(cls, method, None)):
                unclassified.setdefault(method, []).append(name)
    assert (
        not unclassified
    ), f"add these to INFERENCE_CALLS or NOT_INFERENCE: {unclassified}"


def test_known_gaps_are_real_pairs():
    for name, method in KNOWN_GAPS:
        assert name in ESTIMATOR_NAMES and method in INFERENCE_CALLS
