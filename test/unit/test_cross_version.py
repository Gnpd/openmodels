"""Files saved with one scikit-learn version load on another.

Each file in `test/unit/cross_version/` holds one fitted model as openmodels saved it with the
scikit-learn version in its name (`<case>-sklearn-<minor>.json`), a fixed input and the outputs
the model gave on it. Every file is loaded on the running version and must give those outputs:
the comparison is with the outputs recorded at save time, never with a refit, since fitting the
same data differs between versions.

Cases that need a newer scikit-learn than the running one (`min_sklearn`) must fail to load
with a clear `DeserializationError` instead.

Trees changed layout in scikit-learn 1.10 (categorical splits: two node fields and
`n_categories`); a tree is converted between the layouts on load, and a tree with a categorical
split is refused below 1.10.

To add a file, add a case to CASES and run, once per scikit-learn version (minor) to cover,

    OPENMODELS_WRITE_CROSS_VERSION=1 python -m pytest test/unit/test_cross_version.py

which writes the missing files for the running version only; existing ones are never
overwritten. Then list the minor in WRITTEN_WITH if it's new.

WRITTEN_WITH holds the oldest supported minor, whose files cross every later change, and both
sides of 1.10. test_serializer_snapshot.py's files (1.9) are loaded on every version too.
"""

import json
import os
import platform
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy
import scipy.sparse
import sklearn
from sklearn.base import is_regressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import SparseCoder
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer

# From the private module: sklearn.impute only has it behind an experimental flag before 1.10.
from sklearn.impute._iterative import IterativeImputer
from sklearn.linear_model import (
    LogisticRegression,
    LogisticRegressionCV,
    RidgeClassifier,
)
from sklearn.multioutput import ClassifierChain
from sklearn.preprocessing import QuantileTransformer, SplineTransformer
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

FILES = Path(__file__).parent / "cross_version"
WRITE = os.environ.get("OPENMODELS_WRITE_CROSS_VERSION") == "1"

# The scikit-learn minors the committed files were written with.
WRITTEN_WITH = ["1.6", "1.9", "1.10"]


def _minor(version: str) -> tuple:
    return tuple(int(part) for part in version.split(".")[:2])


RUNNING = _minor(sklearn.__version__)


def _data():
    """Column 0 holds integer categories 0..4; the class depends on it, so categorical trees
    split on it."""
    rng = np.random.RandomState(0)
    X = rng.rand(60, 4)
    X[:, 0] = rng.randint(0, 5, 60)
    y = (np.isin(X[:, 0], [1, 3]) ^ (X[:, 1] > 0.7)).astype(int)
    return X, y


# name: (estimator factory, method, oldest scikit-learn minor that can fit and load it)
CASES = {
    "decision_tree": (
        lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
        "predict_proba",
        (1, 6),
    ),
    "random_forest": (
        lambda: RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0),
        "predict",
        (1, 6),
    ),
    "gradient_boosting": (
        lambda: GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0),
        "predict_proba",
        (1, 6),
    ),
    # 1.10's transform reads _unique_knot_mask, which no older version has.
    "spline_transformer": (
        lambda: SplineTransformer(n_knots=4),
        "transform",
        (1, 6),
    ),
    # C_ and Cs_ became read-only properties in 1.10, next to new alpha_ and alphas_.
    "logistic_regression_cv": (
        lambda: LogisticRegressionCV(Cs=[0.1, 1.0, 10.0], cv=3),
        "predict_proba",
        (1, 6),
    ),
    # 1.10 changed what calibrators read; these two give the same either way (the others are
    # refused, see test_calibration_versions.py).
    "calibrated_linear_svc": (
        lambda: CalibratedClassifierCV(LinearSVC(random_state=0), cv=2),
        "predict_proba",
        (1, 6),
    ),
    "calibrated_logistic_regression": (
        lambda: CalibratedClassifierCV(LogisticRegression(), cv=2),
        "predict_proba",
        (1, 6),
    ),
    "iterative_imputer": (
        lambda: IterativeImputer(max_iter=3, random_state=0),
        "transform",
        (1, 6),
    ),
    # 1.8 moved dropping empty features into the initial imputer.
    "iterative_imputer_constant": (
        lambda: IterativeImputer(
            initial_strategy="constant", max_iter=3, random_state=0
        ),
        "transform",
        (1, 6),
    ),
    "hist_gradient_boosting": (
        lambda: HistGradientBoostingClassifier(max_iter=3, random_state=0),
        "predict_proba",
        (1, 6),
    ),
    # 1.10 fits other quantiles, but transforms with the saved ones as before.
    "quantile_transformer": (
        lambda: QuantileTransformer(n_quantiles=10),
        "transform",
        (1, 6),
    ),
    # 1.8 made classes_ a plain attribute.
    "ridge_classifier": (lambda: RidgeClassifier(), "predict", (1, 6)),
    # 1.8's transform reads _fill_dtype (the iterative imputer's initial_imputer_ has it too),
    # and keeps a constant fill value as an object.
    "simple_imputer": (lambda: SimpleImputer(), "transform", (1, 6)),
    "simple_imputer_constant": (
        lambda: SimpleImputer(strategy="constant", fill_value=0.5),
        "transform",
        (1, 6),
    ),
    # Fitted on sparse data, it reads _effective_probability from 1.9 on.
    "svc_sparse": (lambda: SVC(random_state=0), "decision_function", (1, 6)),
    # 1.8 replaced its n_components_ property by an attribute set in fit.
    "sparse_coder": (
        lambda: SparseCoder(dictionary=np.eye(4)[:3]),
        "get_feature_names_out",
        (1, 6),
    ),
    # 1.7 renamed base_estimator, and 1.9 removed the old name.
    "classifier_chain": (
        lambda: ClassifierChain(LogisticRegression()),
        "predict_proba",
        (1, 6),
    ),
    # From 1.8 the default threshold is read from l1_ratio (None before), not from penalty.
    "select_from_model": (
        lambda: SelectFromModel(LogisticRegression()),
        "transform",
        (1, 6),
    ),
    # split_kind 1: the categories going left, as a bitset.
    "decision_tree_categorical": (
        lambda: DecisionTreeClassifier(
            categorical_features=[0], max_depth=3, random_state=0
        ),
        "predict_proba",
        (1, 10),
    ),
    # split_kind 2: the random splitter routes categories by a hash of a stored seed.
    "extra_tree_categorical": (
        lambda: ExtraTreeClassifier(
            categorical_features=[0], max_depth=3, random_state=0
        ),
        "predict_proba",
        (1, 10),
    ),
}


def _path(name: str, minor: str) -> Path:
    return FILES / f"{name}-sklearn-{minor}.json"


def _expected_files():
    """(case, minor) for every case and every minor in WRITTEN_WITH that can fit it."""
    return [
        (name, minor)
        for name, (_, _, min_sklearn) in CASES.items()
        for minor in WRITTEN_WITH
        if _minor(minor) >= min_sklearn
    ]


def _call(model, method: str, X):
    if method == "get_feature_names_out":
        return model.get_feature_names_out()
    return getattr(model, method)(X)


def _write(name: str, path: Path) -> None:
    factory, method, min_sklearn = CASES[name]
    X, y = _data()
    if "imputer" in name:
        X[::5, 1] = np.nan
    if name.startswith("iterative_imputer"):
        X[:, 2] = np.nan  # all missing: transform drops it
    model = factory()
    if name == "classifier_chain":
        y = np.c_[y, 1 - y]
    elif is_regressor(model):
        y = y + X[:, 1]
    model.fit(scipy.sparse.csr_matrix(X) if name == "svc_sparse" else X, y)
    stored = {
        "environment": {
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": platform.python_version(),
        },
        "min_sklearn": ".".join(map(str, min_sklearn)),
        "method": method,
        "input": X.tolist(),
        "expected": _call(model, method, X).tolist(),
        "model": SklearnSerializer().serialize(model),
    }
    path.write_text(json.dumps(stored, sort_keys=True, indent=1) + "\n")


def _load(stored: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # version notices
        return SklearnSerializer().deserialize(json.loads(json.dumps(stored["model"])))


@pytest.mark.parametrize("name, minor", _expected_files())
def test_file_loads_on_running_version(name: str, minor: str):
    path = _path(name, minor)
    if not path.exists():
        if WRITE and _minor(sklearn.__version__) == _minor(minor):
            FILES.mkdir(exist_ok=True)
            _write(name, path)
        else:
            pytest.fail(
                f"{path.name} is missing: write it with scikit-learn {minor} "
                f"(see the module docstring)"
            )
    stored = json.loads(path.read_text())

    if RUNNING < _minor(stored["min_sklearn"]):
        with pytest.raises(DeserializationError, match="need scikit-learn >= "):
            _load(stored)
        return
    model = _load(stored)
    result = _call(model, stored["method"], np.array(stored["input"]))
    expected = np.array(stored["expected"])
    if expected.dtype.kind == "U":
        np.testing.assert_array_equal(result, expected)
    else:
        np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-10)


def test_files_come_from_the_version_in_their_name():
    """And there are no files left from a case or a version that's gone."""
    expected = {_path(name, minor).name for name, minor in _expected_files()}
    for path in FILES.glob("*.json"):
        assert path.name in expected, path.name
        stored = json.loads(path.read_text())
        minor = path.stem.rsplit("-", 1)[1]
        assert _minor(stored["environment"]["sklearn"]) == _minor(minor), path.name


def test_categorical_files_have_their_split_kind():
    """Otherwise the categorical cases test nothing: each 1.10 file has a categorical split of
    its kind (1: bitset, 2: hash), and the numerical ones have none."""
    for name, kind in [
        ("decision_tree", 0),
        ("decision_tree_categorical", 1),
        ("extra_tree_categorical", 2),
    ]:
        tree = json.loads(_path(name, "1.10").read_text())["model"]["attributes"][
            "tree_"
        ]
        field = [f[0] for f in tree["nodes_dtype"]].index("split_kind")
        assert max(row[field] for row in tree["state"]["nodes"]) == kind, name


def _numerical_1_10_tree() -> dict:
    model = json.loads(_path("decision_tree", "1.10").read_text())["model"]
    return model, model["attributes"]["tree_"]


@pytest.mark.skipif(RUNNING >= (1, 10), reason="loads as is from scikit-learn 1.10")
def test_categorical_split_is_refused_before_1_10():
    """A 1.10 tree loads below 1.10 only when it's numerical: one categorical node is enough to
    refuse it, as is a categorical feature in `n_categories`."""
    model, tree = _numerical_1_10_tree()
    field = [f[0] for f in tree["nodes_dtype"]].index("split_kind")
    tree["state"]["nodes"][0][field] = 2
    with pytest.raises(DeserializationError, match="categorical splits"):
        SklearnSerializer().deserialize(model)

    model, tree = _numerical_1_10_tree()
    tree["n_categories"][0] = 5
    with pytest.raises(DeserializationError, match="categorical splits"):
        SklearnSerializer().deserialize(model)


# A tree's node dtype as another platform writes it: 32-bit (the intp index fields as `<i4`, the
# only `<i8` fields) or big-endian (every field).
PLATFORMS = {
    "32-bit": lambda fmt: fmt.replace("<i8", "<i4"),
    "big-endian": lambda fmt: fmt.replace("<", ">"),
}


@pytest.mark.parametrize("platform_name", sorted(PLATFORMS))
@pytest.mark.parametrize("name", ["decision_tree", "random_forest"])
@pytest.mark.parametrize("minor", WRITTEN_WITH)
def test_tree_from_another_platform_loads(name: str, minor: str, platform_name: str):
    """scikit-learn loads a tree's nodes written on another bitness or byte order, casting them
    `same_kind`. So does openmodels, across the 1.10 layout change too."""
    stored = json.loads(_path(name, minor).read_text())
    for tree in _dicts_with_key(stored["model"], "nodes_dtype"):
        for field in tree["nodes_dtype"]:
            field[1] = PLATFORMS[platform_name](field[1])
    if RUNNING < _minor(stored["min_sklearn"]):
        pytest.skip("refused below its version")
    model = _load(stored)
    result = getattr(model, stored["method"])(np.array(stored["input"]))
    np.testing.assert_allclose(
        result, np.array(stored["expected"]), rtol=1e-7, atol=1e-10
    )


def _dicts_with_key(obj, key: str):
    if isinstance(obj, dict):
        if key in obj:
            yield obj
        for value in obj.values():
            yield from _dicts_with_key(value, key)
    elif isinstance(obj, list):
        for value in obj:
            yield from _dicts_with_key(value, key)
