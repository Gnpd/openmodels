"""
Post-load inference parity: for every supported estimator, every public inference method must
give the same result on the original fitted model and on its serialize -> deserialize copy.

scikit-learn's conformance battery checks round-tripped models for self-consistency, not
equality with the original, and never calls get_feature_names_out, staged_*,
dbscan_clustering, ... So private state that only those methods need could go unsaved unnoticed
(see test_private_attributes.py).

`test_every_public_method_is_classified` keeps "every" true: a public method scikit-learn adds
to a supported estimator fails it until it's listed in INFERENCE_CALLS or NOT_INFERENCE.

Besides the default data (dense X, binary or continuous y), two cases change what is *fitted*,
not only what methods are called with, so they're compared on their own:

- sparse: estimators that accept sparse input are fitted on a CSR matrix (neighbors then keep a
  sparse `_fit_X` and use brute force, SVMs keep sparse `support_vectors_`, ...);
- multiclass: classifiers are fitted on a 3-class target (per-class `coef_` rows, one-vs-one
  estimators, SVC's `dual_coef_`, a tree per class in gradient boosting, ...).
"""

import copy
import inspect
import json
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Dict

import numpy as np
import pytest
from scipy import sparse  # type: ignore
from sklearn.base import is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

import openmodels
from openmodels.exceptions import SerializationError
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
y3 = (X[:, 0] * 3).astype(int) % 3  # 3 classes, 21/17/22 samples
yr = X @ np.array([1.0, -2.0, 0.5, 3.0])
# X with its values <= 0.5 dropped (~60% stored, still non-negative), except each row's largest:
# an empty row makes e.g. SpectralCoclustering divide by a zero row sum.
X_SPARSE = sparse.csr_matrix(
    np.where((X > 0.5) | (X == X.max(axis=1, keepdims=True)), X, 0.0)
)
# The same with NaNs where the imputers' dense data has them (stored explicitly, so they're
# missing values, not zeros).
_X_SPARSE_NAN = X_SPARSE.toarray()
_X_SPARSE_NAN[::5, 1] = np.nan
X_SPARSE_NAN = sparse.csr_matrix(_X_SPARSE_NAN)
# Estimators fitted on NaN data that also take it sparse (KNNImputer doesn't take sparse input).
SPARSE_WITH_NANS = ("MissingIndicator", "SimpleImputer")
DOCS = [f"doc {i} word{i % 7} token{i % 3} shared" for i in range(60)]


def _data_for(name: str, estimator: Any) -> SimpleNamespace:
    """What to fit `estimator` on (fit_args) and what to call its methods with (X, y)."""
    target = yr if is_regressor(estimator) else y
    data = SimpleNamespace(X=X, y=target, fit_args=(X, target))
    if name.startswith("MultiTask") or name in (
        "MultiOutputRegressor",
        "PLSRegression",  # 2-D y: one y_loadings_/coef_ row per target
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
    elif name == "IterativeImputer":
        data.X = X.copy()
        data.X[::5, 1] = np.nan
        data.X[1::7, 3] = np.nan
        data.X[:, 2] = np.nan  # all missing in fit: transform drops it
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


def _sparse_x(name: str, dense_x: Any) -> Any:
    """The sparse version of an estimator's default X, or None if it has none: only the shared
    2-D array and the imputers' copy of it with NaNs (not text, dicts, images, a kernel
    matrix, ...)."""
    if dense_x is X:
        return X_SPARSE
    if name in SPARSE_WITH_NANS:
        return X_SPARSE_NAN
    return None


def _sparse_data_for(name: str, estimator: Any) -> SimpleNamespace:
    """The default data with X as a CSR matrix."""
    data = _data_for(name, estimator)
    sparse_x = _sparse_x(name, data.X)
    assert sparse_x is not None, f"{name}: no sparse version of its data"
    data.X = sparse_x
    data.fit_args = (sparse_x,) + data.fit_args[1:]
    return data


def _multiclass_data_for(name: str, estimator: Any) -> SimpleNamespace:
    """The default data with a 3-class target (each column of it, for multi-output)."""
    data = _data_for(name, estimator)
    data.y = np.c_[y3, 2 - y3] if np.ndim(data.y) == 2 else y3
    data.fit_args = (data.X, data.y)
    return data


CASES: Dict[str, Callable[[str, Any], SimpleNamespace]] = {
    "dense": _data_for,
    "sparse": _sparse_data_for,
    "multiclass": _multiclass_data_for,
}


# Estimators left out of a case, with why. Each must still be one the case would otherwise
# select (test_case_exclusions_are_needed).
NOT_SPARSE: Dict[str, str] = {}
NOT_MULTICLASS: Dict[str, str] = {
    "FixedThresholdClassifier": "binary classification only (a decision threshold)",
    "TunedThresholdClassifierCV": "binary classification only (a decision threshold)",
}


def _unfitted(name: str) -> Any:
    """An instance to read tags from at collection. Not `_construct`: that draws SparseCoder's
    dictionary from the module's `rng`, which would change the data of every later fit.
    """
    if name == "SparseCoder":
        return ALL_ESTIMATORS[name](dictionary=np.ones((3, X.shape[1])))
    return _construct(name)


def _accepts_sparse(name: str) -> bool:
    estimator = _unfitted(name)
    # Tag first: _data_for draws PatchExtractor's images from `rng` (it has no sparse tag).
    return bool(
        get_tags(estimator).input_tags.sparse
        and _sparse_x(name, _data_for(name, estimator).X) is not None
    )


def _is_classifier(name: str) -> bool:
    return is_classifier(_unfitted(name))


SPARSE_NAMES = [
    n for n in ESTIMATOR_NAMES if _accepts_sparse(n) and n not in NOT_SPARSE
]
MULTICLASS_NAMES = [
    n for n in ESTIMATOR_NAMES if _is_classifier(n) and n not in NOT_MULTICLASS
]


@lru_cache(maxsize=None)
def _fitted(name: str, case: str = "dense") -> tuple:
    """The fitted estimator and its data, fitted once per module and never called on: each
    test calls methods on a deep copy, so seeded random state starts identical every time.
    """
    estimator = _construct(name)
    data = CASES[case](name, estimator)
    _fit(estimator, data)
    return estimator, data


# ==== tests ====


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_inference_parity(name, format_name):
    _assert_parity(name, format_name, "dense")


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", SPARSE_NAMES)
def test_inference_parity_sparse(name, format_name):
    _assert_parity(name, format_name, "sparse")


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", MULTICLASS_NAMES)
def test_inference_parity_multiclass(name, format_name):
    _assert_parity(name, format_name, "multiclass")


@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_inspect_finds_no_problems(name):
    """`openmodels.inspect` on every estimator's file: nothing reported that would stop it
    loading (which the parity tests show it does), and the root is the estimator itself.
    """
    pristine, _ = _fitted(name, "dense")
    data = SerializationManager(SklearnSerializer()).serialize(pristine, "json")
    report = openmodels.inspect(data)
    assert report.ok, f"{name}: {report.problems}"
    assert report.tree["estimator_class"] == type(pristine).__name__
    assert report.fingerprint["matches"] is True
    json.dumps(report.to_dict())  # plain data


_TASKS = {
    "classifier": "classification",
    "regressor": "regression",
    "clusterer": "clustering",
    "outlier_detector": "outlier_detection",
    "density_estimator": "density_estimation",
}


@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_signature_derived_from_the_file_matches_the_model(name):
    """`openmodels.signature`, read from every estimator's file, agrees with the fitted model:
    its feature count, classes and task; every method it lists exists, and every method the
    model has is listed (as always or conditionally available). The training data passes
    `check_input`."""
    from sklearn.utils import get_tags

    from openmodels.contract import SIGNATURE_METHODS

    pristine, data = _fitted(name, "dense")
    text = SerializationManager(SklearnSerializer()).serialize(pristine)
    sig = openmodels.signature(text)
    # As scikit-learn sees it: below 1.7 a stateless estimator (HashingVectorizer,
    # FeatureHasher) isn't fitted after fit, so its file stores no fitted state.
    try:
        check_is_fitted(pristine)
        fitted = True
    except NotFittedError:
        fitted = False
    assert sig["fitted"] is fitted, name
    inputs, outputs = sig.get("inputs", {}), sig.get("outputs", {})

    n_features = getattr(pristine, "n_features_in_", None)
    if isinstance(n_features, int):
        assert inputs.get("n_features") == n_features, name
    classes = getattr(pristine, "classes_", None)
    if isinstance(classes, np.ndarray) and classes.ndim == 1:
        assert outputs.get("classes") == classes.tolist(), name
    estimator_type = get_tags(pristine).estimator_type
    if estimator_type in _TASKS:
        assert outputs.get("task") == _TASKS[estimator_type], name

    listed = set(outputs.get("methods", []))
    possible = listed | set(outputs.get("conditional_methods", []))
    for method in SIGNATURE_METHODS:
        has = callable(getattr(pristine, method, None))
        if method in listed:
            assert has, f"{name}: lists {method}, which the model doesn't have"
        if has:
            assert method in possible, f"{name}: has {method}, not listed"

    if data.X is not None and getattr(data.X, "ndim", 0) == 2:
        assert openmodels.check_input(sig, data.X) == []


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_self_verifying_file_verifies(name, format_name):
    """Every estimator saved with 5 of its training rows as verification rows reproduces its
    outputs after loading, in every format: the default tolerance holds and no verified method
    is random. Estimators none of whose methods run on plain rows store nothing to verify.
    """
    pristine, data = _fitted(name, "dense")
    rows = data.X[:5] if data.X is not None else None
    if rows is None:
        pytest.skip("no sample rows")
    manager = SerializationManager(SklearnSerializer())
    try:
        text = manager.serialize(copy.deepcopy(pristine), format_name, verify=rows)
    except SerializationError as e:
        # Inputs that aren't arrays of numbers or strings (dicts, ragged label lists), or
        # no method that runs on plain rows: nothing to verify.
        unverifiable = ("none of the model's methods ran", "can't be stored", "aren't")
        assert any(u in str(e) for u in unverifiable), f"{name}: {e}"
        pytest.skip("not verifiable with plain rows")
    if format_name != "pickle":  # verify() reads only data formats
        report = openmodels.verify(text, format_name=format_name)
        assert report.verified and report.ok, f"{name}: {report.failures()}"
    manager.deserialize(text, format_name, verify=True)  # raises if outputs differ


def _assert_parity(name: str, format_name: str, case: str) -> None:
    pristine, data = _fitted(name, case)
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
    ), f"{name} [{case}, {format_name}] differs after loading:\n  " + "\n  ".join(
        failures
    )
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


def test_case_exclusions_are_needed():
    """An exclusion for an estimator the case wouldn't select anyway is stale."""
    for name in NOT_SPARSE:
        assert name in ESTIMATOR_NAMES and _accepts_sparse(name), name
    for name in NOT_MULTICLASS:
        assert name in ESTIMATOR_NAMES and _is_classifier(name), name
    # Each estimator given sparse NaN data must take sparse input and be in the case.
    for name in SPARSE_WITH_NANS:
        assert name in SPARSE_NAMES, name


def test_case_data_differs():
    """The sparse and multiclass cases fit on what they say they do."""
    _, data = _fitted("KNeighborsClassifier", "sparse")
    assert sparse.issparse(data.fit_args[0])
    _, data = _fitted("SimpleImputer", "sparse")
    assert sparse.issparse(data.fit_args[0]) and np.isnan(data.fit_args[0].data).any()
    _, data = _fitted("LogisticRegression", "multiclass")
    assert sorted(np.unique(data.fit_args[1])) == [0, 1, 2]
    _, data = _fitted("MultiOutputClassifier", "multiclass")
    assert data.fit_args[1].shape == (len(X), 2)
    assert sorted(np.unique(data.fit_args[1])) == [0, 1, 2]
