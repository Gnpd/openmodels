"""
Structural checks on tree state loaded from a file.

scikit-learn's Cython code walks `Tree` and `TreePredictor` node arrays without bounds checks,
so a crafted file with out-of-range or backward child/feature indices can make `predict` crash
the process, loop forever or read memory outside the arrays (returning garbage predictions).
These checks reject such files at load, with `DeserializationError`, before any of that code
runs.

Two levels, because some invariants need context the node arrays don't have:

- Per tree (`validate_tree_header`, `validate_tree_node_count`, `validate_tree`,
  `validate_tree_predictor`): every internal node's children have a higher index than the node
  itself and are below the node count (which also rules out cycles), leaves use the sentinels
  scikit-learn writes, and indices into side arrays (bitsets) are in range. They run on the
  arrays the Cython code actually reads, after construction, so dtype tricks in the file can't
  get past them.
- Per estimator (`validate_feature_widths`): split features must index columns the input `X`
  is guaranteed to have. scikit-learn checks `X` against the estimator's `n_features_in_` only
  when that attribute exists, and ensembles (forests, gradient boosting, IsolationForest) pass
  `X` to their trees with `check_input=False`, so the bound has to come from the estimator that
  validates `X`, not from the tree's own `n_features`.

All checks are vectorized: loading a large forest stays fast.
"""

import functools
from typing import Any, Optional

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    BaseEnsemble,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
)
from sklearn.ensemble._bagging import BaseBagging
from sklearn.ensemble._forest import BaseForest
from sklearn.ensemble._gb import BaseGradientBoosting
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder
from sklearn.tree._tree import Tree
from sklearn.utils.validation import check_array

from openmodels.exceptions import DeserializationError

# scikit-learn's sentinel for "no child" (sklearn.tree._tree.TREE_LEAF).
_TREE_LEAF = -1

_CORRUPT = "the file is corrupt or was crafted"


def _fail(message: str) -> None:
    raise DeserializationError(f"{message}; {_CORRUPT}.")


def _as_int(value: Any, what: str) -> int:
    """`value` as an int, rejecting bools, floats and anything else that isn't an integer."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        _fail(f"{what} must be an integer, got {value!r}")
    return int(value)


def _check_children(
    left: np.ndarray, right: np.ndarray, internal: np.ndarray, what: str
) -> None:
    """
    For every internal node i: i < left[i] < n and i < right[i] < n. Children always follow
    their parent in scikit-learn's node arrays (both the depth-first and best-first builders
    append a node's children after it), so this holds for every fitted tree, and it makes
    every walk from the root strictly increasing: no out-of-range read, no cycle.
    """
    n_nodes = left.shape[0]
    idx = np.flatnonzero(internal)
    child_left = left[idx].astype(np.int64)
    child_right = right[idx].astype(np.int64)
    bad = (
        (child_left <= idx)
        | (child_left >= n_nodes)
        | (child_right <= idx)
        | (child_right >= n_nodes)
    )
    if bad.any():
        i = int(idx[np.argmax(bad)])
        _fail(
            f"{what}: node {i} has children ({int(left[i])}, {int(right[i])}), but children "
            f"must come after their parent and be below the node count {n_nodes}"
        )


def validate_tree_header(
    n_features: Any, n_outputs: Any, n_classes: Any, n_categories: Any = None
) -> None:
    """Check the `Tree(n_features, n_classes, n_outputs[, n_categories])` constructor
    arguments, which `Tree.__cinit__` copies without bounds checks (it reads `n_classes[k]`
    for each output). `n_categories` (scikit-learn 1.10+, one entry per feature) is checked
    for shape only; what its values allow is checked with the nodes.
    """
    n_features = _as_int(n_features, "Tree n_features")
    n_outputs = _as_int(n_outputs, "Tree n_outputs")
    if n_features < 1 or n_outputs < 1:
        _fail(
            f"Tree has n_features={n_features} and n_outputs={n_outputs}, both must be >= 1"
        )
    classes = np.asarray(n_classes)
    if (
        classes.ndim != 1
        or classes.shape[0] != n_outputs
        or not np.issubdtype(classes.dtype, np.integer)
        or (classes < 1).any()
    ):
        _fail(
            f"Tree n_classes must be {n_outputs} positive integer(s) (one per output), got "
            f"{n_classes!r}"
        )
    if n_categories is not None:
        categories = np.asarray(n_categories)
        if (
            categories.ndim != 1
            or categories.shape[0] != n_features
            or not np.issubdtype(categories.dtype, np.integer)
        ):
            _fail(
                f"Tree n_categories must be {n_features} integer(s) (one per feature), got "
                f"{n_categories!r}"
            )


# The most features a tree saved before scikit-learn 1.10 may state when loaded on 1.10+.
MAX_N_FEATURES_WITHOUT_CATEGORIES = 2**24


def validate_tree_width_without_categories(n_features: int) -> None:
    """A tree saved before scikit-learn 1.10 has no `n_categories`, so on 1.10+ it's built with
    one (-1) per stated feature. `Tree.__cinit__` allocates and fills that per feature (~90 ns
    and 8 bytes each), and unlike a 1.10 file, whose `n_categories` lists every feature, the old
    file doesn't pay for the width it states: 10**9 would take minutes and gigabytes. Capped at
    `MAX_N_FEATURES_WITHOUT_CATEGORIES` (2**24, ~1.5 s and 134 MB; HashingVectorizer's default
    is 2**20). The width is checked against the estimator only after its trees are built."""
    if n_features > MAX_N_FEATURES_WITHOUT_CATEGORIES:
        raise DeserializationError(
            f"This tree was saved with scikit-learn < 1.10 and states {n_features} features. "
            f"scikit-learn >= 1.10 allocates per feature to build it, so trees from older "
            f"versions load on it only up to {MAX_N_FEATURES_WITHOUT_CATEGORIES} features. "
            f"Load this file with scikit-learn < 1.10."
        )


def validate_tree_node_count(state: dict, nodes: np.ndarray) -> None:
    """
    Before `Tree.__setstate__`: the stated node count and the values array must match the node
    array. Some scikit-learn versions take `node_count` from the state as is, and the tree's
    array viewsn (`children_left`, ...) then span `node_count` nodes of a smaller buffer.
    """
    if nodes.ndim != 1 or nodes.shape[0] < 1:
        _fail(f"Tree nodes must be a non-empty 1-D array, got shape {nodes.shape}")
    if "node_count" in state:
        node_count = _as_int(state["node_count"], "Tree node_count")
        if node_count != nodes.shape[0]:
            _fail(
                f"Tree node_count is {node_count}, but the file has {nodes.shape[0]} nodes"
            )
    # scikit-learn checks the full shape too, but with version-dependent wording; checking the
    # node dimension here keeps the error the same on every supported version.
    if "values" in state:
        values = np.asarray(state["values"])
        if values.ndim < 1 or values.shape[0] != nodes.shape[0]:
            _fail(
                f"Tree values has shape {values.shape}, but the file has {nodes.shape[0]} nodes"
            )


def validate_tree(tree: Tree) -> None:
    """Check a `Tree` after `__setstate__`, on the arrays its Cython code reads."""
    if tree.node_count < 1:
        _fail("Tree has no nodes")
    left = np.asarray(tree.children_left)
    right = np.asarray(tree.children_right)
    feature = np.asarray(tree.feature)

    internal = left != _TREE_LEAF
    # Traversal stops at a node whose left child is TREE_LEAF; scikit-learn always sets both.
    leaves = ~internal
    if (right[leaves] != _TREE_LEAF).any():
        i = int(np.flatnonzero(leaves & (right != _TREE_LEAF))[0])
        _fail(f"Tree node {i} has a left child but no right child (or vice versa)")
    _check_children(left, right, internal, "Tree")

    split_features = feature[internal]
    bad = (split_features < 0) | (split_features >= tree.n_features)
    if bad.any():
        i = int(np.flatnonzero(internal)[np.argmax(bad)])
        _fail(
            f"Tree node {i} splits on feature {int(feature[i])}, outside the tree's "
            f"{tree.n_features} features"
        )


def validate_tree_predictor(predictor: TreePredictor) -> None:
    """Check a HistGradientBoosting `TreePredictor` after construction, on the arrays its
    Cython code reads. Feature indices are checked against the estimator's width later, in
    `validate_feature_widths`."""
    nodes = predictor.nodes
    if nodes.ndim != 1 or nodes.shape[0] < 1:
        _fail(f"TreePredictor nodes must be a non-empty 1-D array, got {nodes.shape}")

    internal = nodes["is_leaf"] == 0
    _check_children(nodes["left"], nodes["right"], internal, "TreePredictor")

    feature_idx = nodes["feature_idx"]
    if (feature_idx[internal] < 0).any():
        i = int(np.flatnonzero(internal & (feature_idx < 0))[0])
        _fail(
            f"TreePredictor node {i} splits on negative feature {int(feature_idx[i])}"
        )

    # Categorical splits look up row `bitset_idx` in both bitset arrays (the column is a
    # uint8 category // 32, so always < 8).
    categorical = internal & (nodes["is_categorical"] != 0)
    if categorical.any():
        for name in ("binned_left_cat_bitsets", "raw_left_cat_bitsets"):
            bitsets = getattr(predictor, name)
            if bitsets.ndim != 2 or bitsets.shape[1] != 8:
                _fail(
                    f"TreePredictor {name} must have shape (n, 8), got {bitsets.shape}"
                )
        n_bitsets = min(
            predictor.binned_left_cat_bitsets.shape[0],
            predictor.raw_left_cat_bitsets.shape[0],
        )
        bitset_idx = nodes["bitset_idx"].astype(np.int64)
        bad = categorical & (bitset_idx >= n_bitsets)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            _fail(
                f"TreePredictor node {i} uses categorical bitset {int(bitset_idx[i])}, but "
                f"there are only {n_bitsets}"
            )


def _n_features_in(model: Any) -> int:
    """The estimator's input width, which scikit-learn checks `X` against. Required: without
    it, scikit-learn silently accepts an `X` of any width."""
    if not hasattr(model, "n_features_in_"):
        _fail(
            f"{type(model).__name__} has tree state but no n_features_in_, so the width of "
            f"its input can't be checked"
        )
    width = _as_int(model.n_features_in_, f"{type(model).__name__}.n_features_in_")
    if width < 1:
        _fail(f"{type(model).__name__}.n_features_in_ is {width}, must be >= 1")
    return width


def _sub_estimator_width(est: Any, owner: Any) -> Optional[int]:
    """A sub-estimator's `n_features_in_`, required when it holds a tree (its own check in
    `validate_feature_widths` already ran when it was loaded)."""
    if isinstance(getattr(est, "tree_", None), Tree):
        return _n_features_in(est)
    if hasattr(est, "n_features_in_"):
        return _as_int(est.n_features_in_, f"{type(owner).__name__} sub-estimator")
    return None


def _is_check_array_partial(func: Any) -> bool:
    return (
        isinstance(func, functools.partial)
        and func.func is check_array
        and not func.args
    )


def _hgb_preprocessor_width(model: Any, preprocessor: Any) -> int:
    """
    Output width of HistGradientBoosting's `_preprocessor`, which `fit` builds (with
    categorical features) as a `ColumnTransformer` of an `OrdinalEncoder` on the categorical
    columns and a `FunctionTransformer(partial(check_array, ...))` on the rest, each selected
    by a boolean mask, remainder dropped. Both map each column to one column, so the width is
    the number of selected columns. Anything else is rejected: its width can't be known without
    running it on the input, and an overestimate would let a split read past `X`'s columns.
    """
    name = type(model).__name__

    def fail() -> None:
        _fail(
            f"{name}._preprocessor isn't the ColumnTransformer HistGradientBoosting builds "
            f"for categorical features"
        )

    if not isinstance(preprocessor, ColumnTransformer):
        fail()
    n_input = _as_int(
        getattr(preprocessor, "n_features_in_", None), f"{name}._preprocessor width"
    )
    width = 0
    for entry in getattr(preprocessor, "transformers_", None) or []:
        # Loaded entries are lists; scikit-learn accepts either.
        if not (isinstance(entry, (tuple, list)) and len(entry) == 3):
            fail()
        _, transformer, columns = entry
        if isinstance(transformer, str) and transformer == "drop":
            continue
        one_to_one = isinstance(transformer, OrdinalEncoder) or (
            isinstance(transformer, FunctionTransformer)
            and _is_check_array_partial(transformer.func)
        )
        mask = np.asarray(columns)
        if not one_to_one or mask.dtype != bool or mask.shape != (n_input,):
            fail()
        width += int(mask.sum())
    if width < 1:
        fail()
    return width


def _validate_hist_gradient_boosting(model: Any) -> None:
    predictors = getattr(model, "_predictors", None)
    if not predictors:
        return
    flat = [p for iteration in predictors for p in iteration]
    if not all(isinstance(p, TreePredictor) for p in flat):
        _fail(
            f"{type(model).__name__}._predictors must hold only TreePredictor objects"
        )

    # The predictors read `X` after `_preprocess_X`: validated against n_features_in_ when
    # there's no preprocessor, otherwise the preprocessor's output.
    width = _n_features_in(model)
    preprocessor = getattr(model, "_preprocessor", None)
    if preprocessor is not None:
        width = _hgb_preprocessor_width(model, preprocessor)

    is_categorical = None
    bin_mapper = getattr(model, "_bin_mapper", None)
    if (
        bin_mapper is not None
        and getattr(bin_mapper, "is_categorical_", None) is not None
    ):
        is_categorical = np.asarray(bin_mapper.is_categorical_, dtype=bool)

    for predictor in flat:
        nodes = predictor.nodes
        internal = nodes["is_leaf"] == 0
        feature_idx = nodes["feature_idx"]
        bad = internal & (feature_idx >= width)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            _fail(
                f"{type(model).__name__} tree node {i} splits on feature "
                f"{int(feature_idx[i])}, but the input has {width} features"
            )
        # A categorical split also reads `f_idx_map[feature_idx]`, built from
        # `_bin_mapper.is_categorical_`, whose entries index the known-categories bitsets
        # only for categorical features.
        categorical = internal & (nodes["is_categorical"] != 0)
        if categorical.any():
            features = feature_idx[categorical]
            if (
                is_categorical is None
                or (features >= is_categorical.shape[0]).any()
                or not is_categorical[features].all()
            ):
                _fail(
                    f"{type(model).__name__} has a categorical split on a feature its bin "
                    f"mapper doesn't mark as categorical"
                )


def _validate_ensemble(model: BaseEnsemble) -> None:
    estimators = getattr(model, "estimators_", None)
    if estimators is None:
        return
    flat = list(np.asarray(estimators, dtype=object).ravel())
    if not any(isinstance(getattr(e, "tree_", None), Tree) for e in flat):
        return
    width = _n_features_in(model)

    if isinstance(model, IsolationForest):
        # Each tree sees X[:, features], or all of X when _max_features equals X's width.
        max_features = _as_int(
            getattr(model, "_max_features", None), "IsolationForest._max_features"
        )
        if not 1 <= max_features <= width:
            _fail(
                f"IsolationForest._max_features is {max_features}, must be in [1, {width}]"
            )
        for est in flat:
            if _sub_estimator_width(est, model) != max_features:
                _fail(
                    f"IsolationForest has a tree with {getattr(est, 'n_features_in_', None)} "
                    f"features, but _max_features is {max_features}"
                )

    if isinstance(model, BaseBagging):
        features_list = getattr(model, "estimators_features_", None)
        for est, features in zip(flat, [] if features_list is None else features_list):
            features = np.asarray(features)
            if features.ndim != 1 or not np.issubdtype(features.dtype, np.integer):
                _fail(
                    f"{type(model).__name__}.estimators_features_ must be 1-D int arrays"
                )
            if ((features < 0) | (features >= width)).any():
                _fail(
                    f"{type(model).__name__}.estimators_features_ indexes features outside "
                    f"[0, {width})"
                )
            sub_width = _sub_estimator_width(est, model)
            if sub_width is not None and sub_width != features.shape[0]:
                _fail(
                    f"{type(model).__name__} has a sub-estimator with {sub_width} features "
                    f"trained on {features.shape[0]} selected features"
                )
    elif isinstance(model, (BaseForest, BaseGradientBoosting)):
        # These validate X against their own n_features_in_ and call the trees with
        # check_input=False (or read tree_ directly, in gradient boosting's predict_stages).
        for est in flat:
            sub_width = _sub_estimator_width(est, model)
            if sub_width != width:
                _fail(
                    f"{type(model).__name__} has {width} input features, but one of its "
                    f"trees has {sub_width}"
                )


def validate_feature_widths(model: Any) -> None:
    """
    After an estimator's attributes are all set: every split feature must be a column of the
    `X` scikit-learn will pass the tree. Sub-estimators are loaded (and checked) before their
    ensemble, so each level only checks its own link.
    """
    tree = getattr(model, "tree_", None)
    if isinstance(tree, Tree):
        width = _n_features_in(model)
        if tree.n_features != width:
            _fail(
                f"{type(model).__name__} has {width} input features, but its tree has "
                f"{tree.n_features}"
            )
    if isinstance(
        model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    ):
        _validate_hist_gradient_boosting(model)
    if isinstance(model, BaseEnsemble):
        _validate_ensemble(model)
