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
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
)

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.format_registry import FormatRegistry
from openmodels.serializers.sklearn._tree_validation import (
    MAX_N_FEATURES_WITHOUT_CATEGORIES,
)
from test._crafted_subprocess import (
    SAFE_FORMATS,
    Crafted,
    assert_rejected_in_subprocess,
)

pytestmark = pytest.mark.filterwarnings("ignore")


X, y = load_iris(return_X_y=True)
# Two outputs, for the multi-output tree.
Y2 = np.column_stack([y, y % 2])
# Column 0 as small non-negative integer categories, for HistGradientBoosting categorical splits.
X_CAT = X.copy()
X_CAT[:, 0] = np.round(X[:, 0] * 2) - 8
# A target that depends only on the categorical column, so the trees split on it (with iris'
# own target the petal features win and there's no categorical split to test).
Y_CAT = (X_CAT[:, 0] % 3 == 0).astype(int)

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
        Y_CAT,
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

# scikit-learn 1.10+: trees and forests with categorical splits, by bitset (splitter="best",
# binary classification only) and by hash (the random splitter of ExtraTree*).
HAS_CATEGORICAL_TREES = "categorical_features" in DecisionTreeClassifier().get_params()
# 300 categories in column 0 (above the 256 a bitset split holds), and a column 0 all missing.
X_MANY_CATS = np.column_stack([np.arange(600) % 300, np.tile(X[:, 1], 4)])
Y_MANY_CATS = (np.arange(600) % 300 % 2 == 0).astype(int)
X_CAT_MISSING = X.copy()
X_CAT_MISSING[:, 0] = np.nan
if HAS_CATEGORICAL_TREES:
    MODELS.update(
        {
            "dt_categorical": (
                lambda: DecisionTreeClassifier(
                    categorical_features=[0], random_state=0
                ),
                X_CAT,
                Y_CAT,
            ),
            # No numerical column: the preprocessor's "numerical" output is empty.
            "dt_categorical_only": (
                lambda: DecisionTreeClassifier(
                    categorical_features=[0], random_state=0
                ),
                X_CAT[:, :1],
                Y_CAT,
            ),
            "et_categorical": (
                lambda: ExtraTreeClassifier(categorical_features=[0], random_state=0),
                X_CAT,
                Y_CAT,
            ),
            # Hash splits aren't bound by the bitset: up to 2**24 categories.
            "et_categorical_many_categories": (
                lambda: ExtraTreeClassifier(categorical_features=[0], random_state=0),
                X_MANY_CATS,
                Y_MANY_CATS,
            ),
            # A categorical feature all missing in fit has 0 categories.
            "dt_categorical_all_missing": (
                lambda: DecisionTreeClassifier(
                    categorical_features=[0], random_state=0
                ),
                X_CAT_MISSING,
                y % 2,
            ),
            "rf_categorical": (
                lambda: RandomForestClassifier(
                    n_estimators=3, categorical_features=[0], random_state=0
                ),
                X_CAT,
                Y_CAT,
            ),
        }
    )

# Models that can't be saved yet, name -> reason. Their tests are strict xfails, so they start
# failing (as a reminder to drop the entry) once the serializer supports them.
UNSAVEABLE: Dict[str, str] = {}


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


def _widen_tree(d: dict) -> None:
    """Say the tree has far more features than the estimator, and split on the last one. From
    scikit-learn 1.10 a tree also has `n_categories`, one entry per feature (checked against
    `n_features`), so there it's widened by one feature only: a file pays for its width.
    """
    tree = _tree(d)
    width = 10**7
    if "n_categories" in tree:
        width = tree["n_features"] + 1
        tree["n_categories"] = list(tree["n_categories"]) + [-1]
    tree["n_features"] = width
    _set_tree(d, 0, feature=width - 1)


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


def _preprocessor_entry(d: dict, name: str) -> list:
    """The (name, transformer, columns) entry `name` of a categorical HGB's
    _preprocessor.transformers_, as serialized."""
    entries = d["attributes"]["_preprocessor"]["attributes"]["transformers_"]
    return next(e for e in entries if e[0] == name)


def _preprocessor_transformer(d: dict, name: str) -> dict:
    return _preprocessor_entry(d, name)[1]


def _preprocessor_mask(d: dict, name: str) -> list:
    return _preprocessor_entry(d, name)[2]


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
        _widen_tree,
        "has 4 input features, but its tree has ",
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
    # The predictors read the preprocessor's output, so its width bounds split features.
    "hgb_categorical_preprocessor_narrowed": (
        # A split on column 3 (valid for the 4-column output), then column 3 dropped from the
        # numerical branch: the split would read past the 3 columns left.
        "hgb_categorical",
        lambda d: (
            _set_hgb(d, 0, feature_idx=3, is_categorical=0),
            _preprocessor_mask(d, "numerical").__setitem__(3, False),
        ),
        "but the input has 3 features",
    ),
    "hgb_categorical_preprocessor_other_function": (
        # A function other than check_array could change the width.
        "hgb_categorical",
        lambda d: _preprocessor_transformer(d, "numerical")["params"]["func"][
            "partial"
        ]["func"].update(module="sklearn.utils.validation", name="as_float_array"),
        "isn't the ColumnTransformer scikit-learn builds",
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

# --- Categorical splits (scikit-learn 1.10+): consistency, not memory safety (see
# `_validate_categorical_nodes`) ---


def _categorical_node(d: dict, kind: int = 1) -> int:
    """The first split of the first tree with this split_kind (1 bitset, 2 hash)."""
    field = _tree_field(d, "split_kind")
    left = _tree_field(d, "left_child")
    return next(
        i for i, n in enumerate(_tree_nodes(d)) if n[field] == kind and n[left] != -1
    )


def _set_categorical_node(d: dict, kind: int = 1, **fields: Any) -> None:
    _set_tree(d, _categorical_node(d, kind), **fields)


def _attributes(d: dict) -> dict:
    return d["attributes"]


def _preprocessor(d: dict) -> dict:
    return d["attributes"]["_preprocessor"]


def _fitted_encoder(d: dict) -> dict:
    return _preprocessor(d)["attributes"]["transformers_"][0][1]


if HAS_CATEGORICAL_TREES:
    CASES.update(
        {
            "dt_categorical_split_marked_leaf": (
                "dt_categorical",
                lambda d: _set_categorical_node(d, split_kind=-1),
                "must be 0, 1 or 2 on a split",
            ),
            "dt_categorical_unknown_split_kind": (
                "dt_categorical",
                lambda d: _set_categorical_node(d, split_kind=7),
                "must be 0, 1 or 2 on a split",
            ),
            "dt_categorical_bitset_feature_above_256": (
                "dt_categorical",
                lambda d: _tree(d)["n_categories"].__setitem__(0, 300),
                "by bitset, which holds 256 categories, but the feature has 300",
            ),
            "dt_categorical_bitset_feature_without_categories": (
                "dt_categorical",
                lambda d: _tree(d)["n_categories"].__setitem__(0, 0),
                "above its 0 categories",
            ),
            "dt_categorical_count_above_random_cap": (
                "dt_categorical",
                lambda d: _tree(d)["n_categories"].__setitem__(1, 2**24 + 1),
                "must be -1 (numerical) or 0 to 16777216",
            ),
            "dt_categorical_count_below_numerical": (
                "dt_categorical",
                lambda d: _tree(d)["n_categories"].__setitem__(1, -2),
                "must be -1 (numerical) or 0 to 16777216",
            ),
            "dt_categorical_split_on_numerical_feature": (
                "dt_categorical",
                lambda d: _set_categorical_node(d, feature=1),
                "by category, but the tree has it as numerical",
            ),
            "et_categorical_split_on_numerical_feature": (
                "et_categorical",
                lambda d: _set_categorical_node(d, kind=2, feature=1),
                "by category, but the tree has it as numerical",
            ),
            "dt_categorical_bitset_above_categories": (
                "dt_categorical",
                lambda d: _set_categorical_node(d, left_cat_bitset=[0] * 7 + [1]),
                "above its",
            ),
            "dt_categorical_counts_disagree_with_tree": (
                "dt_categorical",
                lambda d: _attributes(d)["_categorical_counts"].__setitem__(0, 3),
                "whose n_categories don't match",
            ),
            "dt_categorical_mask_disagrees_with_counts": (
                "dt_categorical",
                lambda d: _attributes(d).__setitem__(
                    "is_categorical_", [False, True, False, False]
                ),
                "doesn't give categories exactly to the features of is_categorical_",
            ),
            "dt_categorical_mask_dropped": (
                "dt_categorical",
                lambda d: _attributes(d).pop("is_categorical_"),
                "whose n_categories don't match",
            ),
            "dt_categorical_split_by_threshold": (
                "dt_categorical",
                lambda d: _set_categorical_node(d, split_kind=0, threshold=2.5),
                "by threshold, but the tree has it as categorical",
            ),
            "dt_categorical_output_indices_swapped": (
                "dt_categorical",
                lambda d: _preprocessor(d)["attributes"]["output_indices_"].update(
                    categorical={"start": 3, "stop": 4, "step": None},
                    numerical={"start": 0, "stop": 3, "step": None},
                ),
                "output_indices_ don't say where its categorical columns are",
            ),
            "rf_categorical_output_indices_missing": (
                "rf_categorical",
                lambda d: [
                    _preprocessor(d)[key].pop("output_indices_", None)
                    for key in ("attributes", "attribute_types")
                ],
                "output_indices_ don't say where its categorical columns are",
            ),
            "dt_categorical_numerical_columns_wrong": (
                "dt_categorical",
                # As many columns as before, but the categorical one instead of column 1.
                lambda d: _preprocessor(d)["attributes"]["transformers_"][
                    1
                ].__setitem__(2, [True, False, True, True]),
                "doesn't take the categorical or the numerical columns",
            ),
            "dt_categorical_unknown_value_is_a_category": (
                "dt_categorical",
                lambda d: _fitted_encoder(d)["params"].update(unknown_value=300),
                "has an unknown_value that isn't NaN",
            ),
            "dt_categorical_missing_value_is_a_category": (
                "dt_categorical",
                lambda d: _fitted_encoder(d)["params"].update(encoded_missing_value=2),
                "has an encoded_missing_value that isn't NaN",
            ),
            "rf_categorical_tree_counts_disagree": (
                "rf_categorical",
                # Above the real 8 (X_CAT's column 0 is 1-8), so the bitsets stay valid and
                # only the counts differ.
                lambda d: _tree(d)["n_categories"].__setitem__(0, 9),
                "whose n_categories don't match",
            ),
        }
    )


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


def test_crafted_cases_do_not_crash_the_interpreter(tmp_path: Path):
    crafted = []
    for case in sorted(CASES):
        name, mutate, _ = CASES[case]
        if name in UNSAVEABLE:
            continue
        d = SklearnSerializer().serialize(_fitted(name))
        mutate(d)
        crafted.append(Crafted(case, d, _predict_method(name), MODELS[name][1]))
    assert_rejected_in_subprocess(tmp_path, crafted)


@pytest.mark.skipif(
    "categorical_features" not in DecisionTreeClassifier().get_params(),
    reason="the cap applies on scikit-learn >= 1.10, which allocates per feature",
)
def test_old_tree_states_capped_width_on_categorical_versions():
    """A tree saved before 1.10 has no `n_categories`, so on 1.10 it's built with one per
    stated feature: a file stating 10**9 would take minutes and gigabytes before the width check
    against the estimator runs. Refused above `MAX_N_FEATURES_WITHOUT_CATEGORIES`."""
    path = Path(__file__).parents[1] / "unit" / "cross_version"
    d = json.loads((path / "decision_tree-sklearn-1.9.json").read_text())["model"]
    tree = _tree(d)
    assert "n_categories" not in tree
    tree["n_features"] = MAX_N_FEATURES_WITHOUT_CATEGORIES + 1
    with pytest.raises(DeserializationError, match="only up to 16777216 features"):
        SklearnSerializer().deserialize(d)


@pytest.mark.skipif(not HAS_CATEGORICAL_TREES, reason="scikit-learn 1.10+")
def test_categorical_controls_have_categorical_splits():
    """Otherwise the categorical controls and crafted cases above test nothing."""
    for name, kind in [
        ("dt_categorical", 1),
        ("et_categorical", 2),
        ("rf_categorical", 1),
        ("et_categorical_many_categories", 2),
    ]:
        d = SklearnSerializer().serialize(_fitted(name))
        _categorical_node(d, kind)  # raises StopIteration if there's none
    counts = _fitted("et_categorical_many_categories").tree_._n_categories
    assert counts[0] > 256
    assert _fitted("dt_categorical_all_missing").tree_._n_categories[0] == 0
