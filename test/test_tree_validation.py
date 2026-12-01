"""
Crafted tree state must be rejected at load (see `openmodels/serializers/sklearn/_tree_validation.py`).

scikit-learn walks tree node arrays without bounds checks, so without these checks each case
below loads fine and then crashes, hangs or silently reads out-of-bounds memory at `predict`.

The in-process tests never call `predict` on a crafted model: if a check regresses, the load
succeeds and `pytest.raises` fails with a precise per-case message. On top of that,
`test_crafted_cases_do_not_crash_the_interpreter` loads every case and calls `predict` in a
child process, so a regression that crashes or hangs (at load or at `predict`) fails that test
instead of taking the pytest process down.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.format_registry import FormatRegistry

pytestmark = pytest.mark.filterwarnings("ignore")

# The formats documented as safe for untrusted files (pickle isn't, regardless of this check).
SAFE_FORMATS = [
    f for f in ("json", "msgpack", "yaml") if f in FormatRegistry._converters
]

X, y = load_iris(return_X_y=True)
# Two outputs, for the multi-output tree.
Y2 = np.column_stack([y, y % 2])
# Column 0 as small non-negative integer categories, for HistGradientBoosting categorical splits.
X_CAT = X.copy()
X_CAT[:, 0] = np.round(X[:, 0] * 2) - 8

# TreePredictor node fields, in the order the serializer writes them.
HGB_FIELDS = [
    "value",
    "count",
    "feature_idx",
    "num_threshold",
    "missing_go_to_left",
    "left",
    "right",
    "gain",
    "depth",
    "is_leaf",
    "bin_threshold",
    "is_categorical",
    "bitset_idx",
]
H = {name: i for i, name in enumerate(HGB_FIELDS)}

# name -> (factory, X it's fitted and predicted on, y or None). Covers both tree builders
# (depth-first, best-first via max_leaf_nodes), classifiers and regressors, multi-output, and
# HistGradientBoosting with real categorical splits: the controls must hold for every shape
# scikit-learn produces, or the checks reject valid files.
MODELS: Dict[str, tuple] = {
    "dt": (lambda: DecisionTreeClassifier(random_state=0), X, y),
    "dt_best_first": (
        lambda: DecisionTreeClassifier(max_leaf_nodes=8, random_state=0),
        X,
        y,
    ),
    "dt_regressor": (lambda: DecisionTreeRegressor(random_state=0), X, X[:, 3]),
    "dt_regressor_best_first": (
        lambda: DecisionTreeRegressor(max_leaf_nodes=8, random_state=0),
        X,
        X[:, 3],
    ),
    "dt_multi_output": (lambda: DecisionTreeClassifier(random_state=0), X, Y2),
    "hgb": (lambda: HistGradientBoostingClassifier(max_iter=3, random_state=0), X, y),
    "hgb_regressor": (
        lambda: HistGradientBoostingRegressor(max_iter=3, random_state=0),
        X,
        X[:, 3],
    ),
    "hgb_categorical": (
        lambda: HistGradientBoostingClassifier(
            max_iter=3, categorical_features=[0], random_state=0
        ),
        X_CAT,
        y,
    ),
    "rf": (lambda: RandomForestClassifier(n_estimators=3, random_state=0), X, y),
    "gb": (lambda: GradientBoostingClassifier(n_estimators=2, random_state=0), X, y),
    "iforest": (
        lambda: IsolationForest(n_estimators=3, max_features=2, random_state=0),
        X,
        None,
    ),
    "bagging": (
        lambda: BaggingClassifier(
            DecisionTreeClassifier(), n_estimators=3, max_features=2, random_state=0
        ),
        X,
        y,
    ),
}

# Models that can't be saved yet. Their tests are strict xfails, so they start failing (as a
# reminder to drop the mark) once the serializer supports them.
UNSAVEABLE = {
    "hgb_categorical": "backlog 0.3.2: HistGradientBoosting(categorical_features=...) "
    "can't be saved (_preprocessor holds a functools.partial)",
}


def _params(names: List[str], model_of: Any = lambda n: n) -> List[Any]:
    """`names` as pytest params, with a strict xfail on those whose model can't be saved yet."""
    return [
        (
            pytest.param(
                n,
                marks=pytest.mark.xfail(
                    reason=UNSAVEABLE[model_of(n)],
                    raises=SerializationError,
                    strict=True,
                ),
            )
            if model_of(n) in UNSAVEABLE
            else n
        )
        for n in names
    ]


_FITTED: Dict[str, Any] = {}


def _fitted(name: str) -> Any:
    if name not in _FITTED:
        factory, X_fit, y_fit = MODELS[name]
        est = factory()
        _FITTED[name] = est.fit(X_fit) if y_fit is None else est.fit(X_fit, y_fit)
    return _FITTED[name]


def _dicts_with(obj: Any, key: str) -> Iterator[dict]:
    """Every dict nested in `obj` that has `key`, depth first."""
    if isinstance(obj, dict):
        if key in obj:
            yield obj
        for value in obj.values():
            yield from _dicts_with(value, key)
    elif isinstance(obj, list):
        for value in obj:
            yield from _dicts_with(value, key)


def _tree(d: dict) -> dict:
    return next(_dicts_with(d, "nodes_dtype"))


def _tree_nodes(d: dict) -> List[list]:
    return _tree(d)["state"]["nodes"]


def _tree_field(d: dict, name: str) -> int:
    return [f[0] for f in _tree(d)["nodes_dtype"]].index(name)


def _set_tree(d: dict, node: int, **fields: int) -> None:
    nodes = _tree_nodes(d)
    nodes[node] = list(nodes[node])  # serialized as tuples
    for name, value in fields.items():
        nodes[node][_tree_field(d, name)] = value


def _first_leaf(d: dict) -> int:
    left = _tree_field(d, "left_child")
    return next(i for i, n in enumerate(_tree_nodes(d)) if n[left] == -1)


def _truncate_tree_values(d: dict) -> None:
    state = _tree(d)["state"]
    state["values"] = state["values"][:2]


def _predictor(d: dict) -> dict:
    return next(_dicts_with(d, "binned_left_cat_bitsets"))


def _set_hgb(d: dict, node: int, **fields: int) -> None:
    for name, value in fields.items():
        _predictor(d)["nodes"][node][H[name]] = value


def _hgb_first_leaf(d: dict) -> int:
    return next(i for i, n in enumerate(_predictor(d)["nodes"]) if n[H["is_leaf"]])


def _hgb_categorical_node(d: dict) -> int:
    return next(
        i
        for i, n in enumerate(_predictor(d)["nodes"])
        if n[H["is_categorical"]] and not n[H["is_leaf"]]
    )


def _hgb_categorical_root(d: dict) -> None:
    """Make the first predictor's root a categorical split using bitset row 0."""
    p = _predictor(d)
    p["binned_left_cat_bitsets"] = [[0] * 8]
    p["raw_left_cat_bitsets"] = [[0] * 8]
    _set_hgb(d, 0, is_categorical=1, bitset_idx=0)


def _drop_tree_n_features_in(d: dict) -> None:
    # The sub-estimator holding the tree, not some ancestor.
    owner = next(a for a in _dicts_with(d, "attributes") if "tree_" in a["attributes"])
    owner["attributes"].pop("n_features_in_")


# (estimator, mutation, expected message fragment)
CASES: Dict[str, tuple] = {
    # --- Tree node structure ---
    "dt_left_child_out_of_range": (
        "dt",
        lambda d: _set_tree(d, 0, left_child=10**6),
        "children must come after their parent",
    ),
    "dt_right_child_negative": (
        "dt",
        lambda d: _set_tree(d, 0, right_child=-5),
        "children must come after their parent",
    ),
    "dt_cycle_back_to_root": (
        "dt",
        lambda d: _set_tree(
            d, _tree_nodes(d)[0][_tree_field(d, "left_child")], left_child=0
        ),
        "children must come after their parent",
    ),
    "dt_self_loop": (
        "dt",
        lambda d: _set_tree(d, 0, left_child=0),
        "children must come after their parent",
    ),
    "dt_leaf_with_one_child": (
        "dt",
        lambda d: _set_tree(d, _first_leaf(d), right_child=len(_tree_nodes(d)) - 1),
        "left child but no right child",
    ),
    "dt_feature_out_of_range": (
        "dt",
        lambda d: _set_tree(d, 0, feature=10**6),
        "outside the tree's 4 features",
    ),
    "dt_feature_negative": (
        "dt",
        lambda d: _set_tree(d, 0, feature=-2),
        "outside the tree's 4 features",
    ),
    "dt_node_count_mismatch": (
        "dt",
        lambda d: _tree(d)["state"].__setitem__("node_count", 10**6),
        "node_count is 1000000",
    ),
    "dt_no_nodes": (
        "dt",
        lambda d: _tree(d)["state"].__setitem__("nodes", []),
        "non-empty",
    ),
    "dt_n_classes_too_short": (
        "dt",
        lambda d: _tree(d).__setitem__("n_outputs", 3),
        "n_classes must be 3",
    ),
    "dt_n_features_zero": (
        "dt",
        lambda d: _tree(d).__setitem__("n_features", 0),
        "both must be >= 1",
    ),
    "dt_values_truncated": (
        "dt",
        _truncate_tree_values,
        "Tree values has shape (2,",
    ),
    "dt_best_first_cycle_back_to_root": (
        "dt_best_first",
        lambda d: _set_tree(
            d, _tree_nodes(d)[0][_tree_field(d, "right_child")], right_child=0
        ),
        "children must come after their parent",
    ),
    "dt_regressor_feature_out_of_range": (
        "dt_regressor",
        lambda d: _set_tree(d, 0, feature=4),
        "outside the tree's 4 features",
    ),
    "dt_multi_output_n_classes_mismatch": (
        "dt_multi_output",
        lambda d: _tree(d).__setitem__("n_classes", [3]),
        "n_classes must be 2",
    ),
    # --- Tree width vs the estimator's input ---
    "dt_tree_wider_than_estimator": (
        "dt",
        lambda d: (
            _tree(d).__setitem__("n_features", 10**7),
            _set_tree(d, 0, feature=10**7 - 1),
        ),
        "has 4 input features, but its tree has 10000000",
    ),
    "dt_no_n_features_in": (
        "dt",
        _drop_tree_n_features_in,
        "no n_features_in_",
    ),
    # --- HistGradientBoosting TreePredictor ---
    "hgb_left_out_of_range": (
        "hgb",
        lambda d: _set_hgb(d, 0, left=4_000_000_000),
        "children must come after their parent",
    ),
    "hgb_right_out_of_range": (
        "hgb",
        lambda d: _set_hgb(d, 0, right=4_000_000_000),
        "children must come after their parent",
    ),
    "hgb_leaf_flagged_internal": (
        # A leaf's left/right are 0: clearing is_leaf makes traversal jump back to the root.
        "hgb",
        lambda d: _set_hgb(d, _hgb_first_leaf(d), is_leaf=0),
        "children must come after their parent",
    ),
    "hgb_regressor_feature_out_of_range": (
        "hgb_regressor",
        lambda d: _set_hgb(d, 0, feature_idx=4),
        "but the input has 4 features",
    ),
    "hgb_categorical_bitset_past_real_bitsets": (
        "hgb_categorical",
        lambda d: _set_hgb(d, _hgb_categorical_node(d), bitset_idx=10**6),
        "categorical bitset 1000000",
    ),
    "hgb_cycle_back_to_root": (
        "hgb",
        lambda d: _set_hgb(
            d, _predictor(d)["nodes"][0][H["left"]], left=0, right=0, is_leaf=0
        ),
        "children must come after their parent",
    ),
    "hgb_feature_out_of_range": (
        "hgb",
        lambda d: _set_hgb(d, 0, feature_idx=10**12),
        "but the input has 4 features",
    ),
    "hgb_feature_negative": (
        "hgb",
        lambda d: _set_hgb(d, 0, feature_idx=-1),
        "negative feature",
    ),
    "hgb_categorical_bitset_out_of_range": (
        "hgb",
        lambda d: _set_hgb(d, 0, is_categorical=1, bitset_idx=5),
        "categorical bitset 5",
    ),
    "hgb_categorical_split_on_numeric_feature": (
        "hgb",
        _hgb_categorical_root,
        "doesn't mark as categorical",
    ),
    "hgb_no_n_features_in": (
        "hgb",
        lambda d: d["attributes"].pop("n_features_in_"),
        "no n_features_in_",
    ),
    # --- Ensembles that call their trees without checking X ---
    "rf_trees_wider_than_forest": (
        "rf",
        lambda d: d["attributes"].__setitem__("n_features_in_", 2),
        "has 2 input features, but one of its trees has 4",
    ),
    "rf_no_n_features_in": (
        "rf",
        lambda d: d["attributes"].pop("n_features_in_"),
        "no n_features_in_",
    ),
    "gb_trees_wider_than_ensemble": (
        "gb",
        lambda d: d["attributes"].__setitem__("n_features_in_", 2),
        "has 2 input features, but one of its trees has 4",
    ),
    "iforest_max_features_says_full_width": (
        "iforest",
        lambda d: d["attributes"].__setitem__("_max_features", 4),
        "but _max_features is 4",
    ),
    "iforest_max_features_above_width": (
        "iforest",
        lambda d: d["attributes"].__setitem__("_max_features", 10),
        "must be in [1, 4]",
    ),
    "iforest_feature_index_out_of_range": (
        "iforest",
        lambda d: d["attributes"]["estimators_features_"][0].__setitem__(0, 10**6),
        "indexes features outside [0, 4)",
    ),
    "bagging_features_dont_match_estimator": (
        "bagging",
        lambda d: d["attributes"]["estimators_features_"][0].append(3),
        "trained on 3 selected features",
    ),
}


def _load(d: dict, format_name: str) -> Any:
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    return manager.deserialize(converter.serialize_to_format(d), format_name)


@pytest.mark.parametrize("format_name", SAFE_FORMATS)
@pytest.mark.parametrize("case", _params(sorted(CASES), lambda c: CASES[c][0]))
def test_crafted_tree_state_is_rejected_at_load(case: str, format_name: str):
    name, mutate, message = CASES[case]
    d = SklearnSerializer().serialize(_fitted(name))
    mutate(d)
    with pytest.raises(DeserializationError, match=re.escape(message)):
        _load(d, format_name)


@pytest.mark.xfail(
    reason=UNSAVEABLE["hgb_categorical"],
    raises=SerializationError,
    strict=True,
)
def test_hgb_categorical_control_has_categorical_splits():
    """Otherwise the categorical control and crafted case below test nothing."""
    d = SklearnSerializer().serialize(_fitted("hgb_categorical"))
    _hgb_categorical_node(d)  # raises StopIteration if there's none


@pytest.mark.parametrize("format_name", SAFE_FORMATS)
@pytest.mark.parametrize("name", _params(sorted(MODELS)))
def test_unmodified_tree_models_load_and_predict(name: str, format_name: str):
    """Control for the cases above: the same files, unmodified, load and predict the same."""
    original = _fitted(name)
    X_pred = MODELS[name][1]
    loaded = _load(SklearnSerializer().serialize(original), format_name)
    method = _predict_method(name)
    np.testing.assert_array_equal(
        getattr(loaded, method)(X_pred), getattr(original, method)(X_pred)
    )


def _predict_method(name: str) -> str:
    return "score_samples" if name == "iforest" else "predict"


# Generous: the child loads ~100 small files. A regression that makes `predict` loop forever
# hits this instead of hanging the test run.
SUBPROCESS_TIMEOUT = 120

# Runs in the child. Prints BEGIN before each case and the outcome after, flushing each line,
# so if the process dies the last BEGIN names the case that killed it.
_CHILD = """
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError

manifest = json.loads(Path(sys.argv[1]).read_text())
for entry in manifest:
    key = entry["key"]
    print("BEGIN", key, flush=True)
    raw = Path(entry["file"]).read_bytes()
    data = raw if entry["binary"] else raw.decode("utf-8")
    try:
        model = SerializationManager(SklearnSerializer()).deserialize(data, entry["format"])
    except DeserializationError:
        print("REJECTED", key, flush=True)
        continue
    # A regression: exercise what the check exists to protect.
    getattr(model, entry["method"])(np.load(entry["x"]))
    print("LOADED", key, flush=True)
"""


def _write_crafted_files(tmp_path: Path) -> List[dict]:
    """Every crafted case on every safe format as a file, plus the X each model predicts on."""
    manifest = []
    for name in {CASES[c][0] for c in CASES} - set(UNSAVEABLE):
        np.save(tmp_path / f"X_{name}.npy", MODELS[name][1])
    for case in sorted(CASES):
        name, mutate, _ = CASES[case]
        if name in UNSAVEABLE:
            continue
        for format_name in SAFE_FORMATS:
            d = SklearnSerializer().serialize(_fitted(name))
            mutate(d)
            data = FormatRegistry.get_converter(format_name).serialize_to_format(d)
            binary = isinstance(data, bytes)
            path = tmp_path / f"{case}.{format_name}"
            path.write_bytes(data if binary else data.encode("utf-8"))
            manifest.append(
                {
                    "key": f"{case}[{format_name}]",
                    "file": str(path),
                    "binary": binary,
                    "format": format_name,
                    "method": _predict_method(name),
                    "x": str(tmp_path / f"X_{name}.npy"),
                }
            )
    return manifest


def test_crafted_cases_do_not_crash_the_interpreter(tmp_path: Path):
    manifest = _write_crafted_files(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    keys = [entry["key"] for entry in manifest]

    try:
        result = subprocess.run(
            [sys.executable, "-c", _CHILD, str(manifest_path)],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT,
            cwd=Path(__file__).resolve().parent.parent,
        )
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, returncode = "", None

    outcomes: Dict[str, str] = {}
    last_begun = None
    for line in stdout.splitlines():
        status, _, key = line.partition(" ")
        if status == "BEGIN":
            last_begun = key
        elif status in ("REJECTED", "LOADED"):
            outcomes[key] = status

    if returncode is None:
        pytest.fail(
            f"Child process hung (> {SUBPROCESS_TIMEOUT}s), last case started: {last_begun}"
        )
    assert returncode == 0, (
        f"Child process died with exit code {returncode} while running {last_begun}.\n"
        f"stderr:\n{stderr[-2000:]}"
    )
    not_rejected = [k for k in keys if outcomes.get(k) != "REJECTED"]
    assert (
        not not_rejected
    ), f"Crafted files loaded instead of being rejected: {not_rejected}"
