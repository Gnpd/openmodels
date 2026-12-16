"""Golden snapshots: saved files keep loading, and saving stays byte-identical.

Each snapshot in `test/unit/snapshots/` holds one fitted model as openmodels saved it (`model`), a
fixed input and the outputs the model gave on it, and the environment that wrote it. Three
checks, each ignoring the creation time and version strings:

1. `test_resave_is_identical`: load `model`, save it again, and compare with the stored
   re-save. Saving does no arithmetic, so this runs on any platform. A loaded model isn't
   always identical to the original (tuples come back as lists, see test_tuple_params.py),
   so the re-save is stored separately (`resaved`) when it differs from `model`.
2. `test_loaded_model_gives_stored_outputs`: the loaded model predicts the stored outputs,
   with a tolerance.
3. `test_fresh_save_is_identical`: fit the case again and compare its save with `model`.
   Fitted numbers depend on versions, platform and BLAS, so this only runs in the
   environment that wrote the snapshot (the one the refactor is done on), else it's skipped.

A change that alters both save and load the same way still fails 1, since the stored files
are in the old format. Any failure here during a refactor is a regression: fix the code,
don't regenerate the snapshot.

Check 1 runs on the scikit-learn minor version that wrote the snapshot (fitted attributes
differ between versions) and is skipped on the others. Check 2 runs on every version: a file
must predict the same on any (test_cross_version.py has the cases known to need converting).

To add a snapshot, add a case to CASES and run

    OPENMODELS_WRITE_SNAPSHOTS=1 poetry run pytest test/unit/test_serializer_snapshot.py

which writes the missing files only; existing ones are never overwritten.
"""

import json
import os
import platform
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy
import scipy.sparse as sp
import scipy.stats
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import Birch, BisectingKMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    TunedThresholdClassifierCV,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

SNAPSHOTS = Path(__file__).parent / "snapshots"
WRITE = os.environ.get("OPENMODELS_WRITE_SNAPSHOTS") == "1"


# --- Cases: one fitted model per handler family --------------------------------------
# Each returns (model, X, method, serializer kwargs). Keep them small: the files are stored.


def _clf_data(n=60, features=4):
    return make_classification(
        n_samples=n, n_features=features, n_informative=3, n_redundant=0, random_state=0
    )


def _reg_data(n=40, features=3):
    return make_regression(n_samples=n, n_features=features, noise=0.1, random_state=0)


def birch():
    X, _ = _clf_data()
    return Birch(n_clusters=3).fit(X), X[:5], "predict", {}


def hist_gradient_boosting_categorical():
    # functools.partial (categorical), TreePredictor, BaseLoss, np.random.Generator.
    X, y = _clf_data()
    X[:, 0] = (X[:, 0] > 0).astype(int)
    model = HistGradientBoostingClassifier(
        max_iter=3, max_features=0.5, categorical_features=[0], random_state=0
    )
    return model.fit(X, y), X[:5], "predict_proba", {}


def gradient_boosting():
    # Tree, BaseLoss, RandomState (_rng), ndarray of estimators.
    X, y = _clf_data()
    model = GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0)
    return model.fit(X, y), X[:5], "predict_proba", {}


def gaussian_process_composite_kernel():
    X, y = _reg_data(n=20)
    kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1)
    model = GaussianProcessRegressor(kernel=kernel, random_state=0)
    return model.fit(X, y), X[:5], "predict", {}


def grid_search_multimetric():
    # A scorer param (the fitted scorer_ isn't saved), a CV splitter, masked arrays in
    # cv_results_, a dict with non-string keys.
    X, y = _clf_data()
    model = GridSearchCV(
        LogisticRegression(class_weight={0: 1.0, 1: 2.0}),
        {"C": [0.1, 1.0]},
        scoring={"accuracy": "accuracy", "f1": make_scorer(f1_score)},
        refit="accuracy",
        cv=KFold(3, shuffle=True, random_state=0),
    )
    return model.fit(X, y), X[:5], "predict_proba", {}


def randomized_search_scipy_distribution():
    X, y = _reg_data()
    model = RandomizedSearchCV(
        Ridge(),
        {"alpha": scipy.stats.loguniform(1e-3, 1e1)},
        n_iter=3,
        cv=3,
        random_state=0,
    )
    return model.fit(X, y), X[:5], "predict", {}


def tuned_threshold():
    X, y = _clf_data()
    model = TunedThresholdClassifierCV(LogisticRegression(), cv=3, random_state=0)
    return model.fit(X, y), X[:5], "predict", {}


def mlp_with_training_state():
    X, y = _clf_data()
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConvergenceWarning, on purpose
        model.fit(X, y)
    return model, X[:5], "predict_proba", {"include_training_state": True}


def knn_ball_tree():
    X, y = _clf_data()
    model = KNeighborsClassifier(n_neighbors=3, algorithm="ball_tree")
    return model.fit(X, y), X[:5], "predict_proba", {}


def column_transformer_selector():
    # make_column_selector, slices in output_indices_, a type param (dtype=np.float32).
    X, _ = _clf_data(features=3)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["cat"] = np.where(X[:, 0] > 0, "x", "y")
    model = ColumnTransformer(
        [
            ("num", StandardScaler(), make_column_selector(dtype_include=np.number)),
            ("cat", OneHotEncoder(dtype=np.float32), ["cat"]),
        ]
    )
    return model.fit(df), df.iloc[:5], "transform", {}


def bisecting_kmeans():
    X, _ = _clf_data()
    model = BisectingKMeans(n_clusters=3, random_state=0)
    return model.fit(X), X[:5], "predict", {}


def spline_transformer():
    X, _ = _reg_data(n=20, features=2)
    return SplineTransformer(n_knots=4).fit(X), X[:5], "transform", {}


def isotonic_regression():
    X, y = _reg_data(n=20, features=1)
    return IsotonicRegression().fit(X.ravel(), y), X[:5].ravel(), "predict", {}


def svc_sparse():
    X, y = _clf_data()
    X = sp.csr_matrix(np.where(np.abs(X) > 0.5, X, 0.0))
    return SVC(random_state=0).fit(X, y), X[:5], "decision_function", {}


def function_transformers_numpy():
    # A ufunc (np.log1p), NumPy array functions (np.round, np.pad), and a tuple inside a
    # dict (kw_args), saved as {"tuple": [...]}.
    X = np.abs(_reg_data(n=10)[0])
    model = make_pipeline(
        FunctionTransformer(np.log1p),
        FunctionTransformer(np.round),
        FunctionTransformer(np.pad, kw_args={"pad_width": ((0, 0), (1, 1))}),
    )
    return model.fit(X), X[:5], "transform", {}


def select_k_best_function():
    # A plain Python function param (score_func), allowlisted at load.
    X, y = _clf_data()
    return SelectKBest(f_classif, k=2).fit(X, y), X[:5], "transform", {}


def calibrated_classifier():
    X, y = _clf_data()
    model = CalibratedClassifierCV(LogisticRegression(), cv=2)
    return model.fit(X, y), X[:5], "predict_proba", {}


CASES = {
    f.__name__: f
    for f in [
        birch,
        hist_gradient_boosting_categorical,
        gradient_boosting,
        gaussian_process_composite_kernel,
        grid_search_multimetric,
        randomized_search_scipy_distribution,
        tuned_threshold,
        mlp_with_training_state,
        knn_ball_tree,
        column_transformer_selector,
        bisecting_kmeans,
        spline_transformer,
        isotonic_regression,
        svc_sparse,
        function_transformers_numpy,
        select_k_best_function,
        calibrated_classifier,
    ]
}


# --- Helpers ------------------------------------------------------------------------


def _minor(version):
    return ".".join(version.split(".")[:2])


def _environment():
    """What fitted numbers depend on, beyond the case's own random_state."""
    return {
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def _canonical(data):
    """The saved dict as sorted JSON, without what changes on every save or release: the
    creation time and the version strings. Package names stay. The format version is left
    out too: test_format_version.py pins it, and a minor bump (4.1 -> 4.2 added only the
    `fingerprint` metadata key, which the manager writes, not the serializer) mustn't
    invalidate snapshots whose layout is unchanged."""
    data = json.loads(json.dumps(data))
    meta = data.get("metadata", {})
    for key in (
        "created_at",
        "producer_version",
        "domain_version",
        "openmodels_format_version",
    ):
        meta.pop(key, None)
    meta.pop("dependency_versions", None)
    if isinstance(meta.get("packages"), dict):
        meta["packages"] = sorted(meta["packages"])
    return json.dumps(data, sort_keys=True)


def _input_to_json(X):
    if isinstance(X, pd.DataFrame):
        return {"dataframe": X.to_dict(orient="list"), "columns": list(X.columns)}
    if sp.issparse(X):
        return {"csr": X.toarray().tolist()}
    return {"array": np.asarray(X).tolist()}


def _input_from_json(stored):
    if "dataframe" in stored:
        return pd.DataFrame(stored["dataframe"], columns=stored["columns"])
    if "csr" in stored:
        return sp.csr_matrix(np.array(stored["csr"]))
    return np.array(stored["array"])


def _output(model, method, X):
    result = getattr(model, method)(X)
    return result.toarray() if sp.issparse(result) else np.asarray(result)


def _save(stored_or_kwargs, model):
    kwargs = stored_or_kwargs.get("serializer_kwargs", stored_or_kwargs)
    return json.loads(json.dumps(SklearnSerializer(**kwargs).serialize(model)))


def _load_model(stored):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # version notices, ConvergenceWarning, ...
        return SklearnSerializer(**stored["serializer_kwargs"]).deserialize(
            json.loads(json.dumps(stored["model"]))
        )


def _fit(name):
    """
    Build and fit a case with the thread count scikit-learn's test setup gives a serial run
    (one per physical core): fitted numbers can depend on it (BisectingKMeans' cluster scores
    are sums whose order follows the threads, and `_n_threads` is saved). Under pytest-xdist,
    scikit-learn divides the cores among the workers, so without this a parallel run would fit
    differently from the serial run that wrote the snapshot.
    """
    with threadpool_limits(joblib.cpu_count(only_physical_cores=True)):
        return CASES[name]()


def _write(name, path):
    model, X, method, kwargs = _fit(name)
    snapshot = {
        "environment": _environment(),
        "serializer_kwargs": kwargs,
        "method": method,
        "input": _input_to_json(X),
        "expected": _output(model, method, X).tolist(),
        "model": _save(kwargs, model),
    }
    resaved = _save(kwargs, _load_model(snapshot))
    if _canonical(resaved) != _canonical(snapshot["model"]):
        snapshot["resaved"] = resaved
    path.write_text(json.dumps(snapshot, sort_keys=True, indent=1) + "\n")


def _snapshot(name):
    path = SNAPSHOTS / f"{name}.json"
    if not path.exists():
        if not WRITE:
            pytest.fail(
                f"Missing snapshot {path.name}; set OPENMODELS_WRITE_SNAPSHOTS=1 to write it."
            )
        SNAPSHOTS.mkdir(exist_ok=True)
        _write(name, path)
    return json.loads(path.read_text())


def _load_snapshot(name):
    """The snapshot, or a skip when it was written with another scikit-learn minor."""
    stored = _snapshot(name)
    written = stored["environment"]["sklearn"]
    if _minor(written) != _minor(sklearn.__version__):
        pytest.skip(
            f"snapshot written with scikit-learn {written}, running {sklearn.__version__}"
        )
    return stored


# --- Tests --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_resave_is_identical(name):
    stored = _load_snapshot(name)
    resaved = _save(stored, _load_model(stored))
    assert _canonical(resaved) == _canonical(stored.get("resaved", stored["model"]))


@pytest.mark.parametrize("name", list(CASES))
def test_fresh_save_is_identical(name):
    stored = _snapshot(name)
    if stored["environment"] != _environment():
        pytest.skip(
            f"fitting is only reproducible in the environment that wrote the snapshot: "
            f"{stored['environment']}"
        )
    model, _, _, kwargs = _fit(name)
    fresh = _without_timings(_save(kwargs, model))
    assert _canonical(fresh) == _canonical(_without_timings(stored["model"]))


_TIMINGS = re.compile(r"(mean|std)_(fit|score)_time|refit_time_")


def _without_timings(node):
    """Wall-clock timings (search CV's cv_results_ times, refit_time_) masked: they're the
    one part of a fitted model that changes between two fits in the same environment."""
    if isinstance(node, dict):
        return {
            k: "<timing>" if _TIMINGS.fullmatch(k) else _without_timings(v)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_without_timings(v) for v in node]
    return node


@pytest.mark.parametrize("name", list(CASES))
def test_loaded_model_gives_stored_outputs(name):
    stored = _snapshot(name)
    model = _load_model(stored)
    result = _output(model, stored["method"], _input_from_json(stored["input"]))
    np.testing.assert_allclose(
        result, np.array(stored["expected"]), rtol=1e-7, atol=1e-10
    )


_CONTAINER_TAGS = {"dict", "tuple", "set", "frozenset", "key_types"}


def _tags(node, inside_types=False):
    """Every type tag written in the type maps of a saved dict, nested estimators included:
    plain tags ("ndarray") and typed-container keys ({"tuple": [...]})."""
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if inside_types and key in _CONTAINER_TAGS:
                found.add(key)
            types = inside_types or key in ("param_types", "attribute_types")
            found |= _tags(value, types)
    elif isinstance(node, list):
        for value in node:
            found |= _tags(value, inside_types)
    elif inside_types and isinstance(node, str):
        found.add(node)
    return found


# Handler families the snapshots must exercise, by the load tag each one writes.
REQUIRED_TAGS = {
    # Python and NumPy/SciPy (shared)
    "slice", "type", "tuple", "dict", "function", "ufunc", "partial",
    "ndarray", "MaskedArray", "RandomState", "Generator", "_ArrayFunctionDispatcher",
    "csr_matrix", "interp1d", "BSpline", "rv_continuous_frozen",
    # scikit-learn
    "estimators_collection", "TreePredictor", "_BisectingTree", "_CalibratedClassifier",
    "_CurveScorer", "_Scorer", "_CFNode", "make_column_selector", "cv_splitter",
    "AdamOptimizer", "HalfBinomialLoss",
}  # fmt: skip


def test_snapshots_cover_the_handler_families():
    """Guards the snapshot set itself: dropping or changing a case must not silently leave a
    handler family untested."""
    found = set()
    for name in CASES:
        path = SNAPSHOTS / f"{name}.json"
        if path.exists():
            found |= _tags(json.loads(path.read_text())["model"])
    assert sorted(REQUIRED_TAGS - found) == []
