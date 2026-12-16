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

Categorical splits (trees and forests, scikit-learn 1.10+) are checked for consistency, not
memory safety: their predict code can't read out of bounds whatever the file says (see
`_validate_categorical_nodes`), but a crafted file could still route samples by categories a
feature doesn't have.

All checks are vectorized: loading a large forest stays fast.
"""

import functools
import math
import numbers
from typing import Any, List, NoReturn, Optional, Tuple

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


def _fail(message: str) -> NoReturn:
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
    for each output). `n_categories` (scikit-learn 1.10+) needs one integer per feature, since
    `__cinit__` reads `n_categories[f]` for each; its values are checked against the nodes in
    `_validate_categorical_nodes`.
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
    is 2**20). The width is checked against the estimator only after its trees are built.
    """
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
    if hasattr(tree, "split_kind"):  # scikit-learn 1.10+
        _validate_categorical_nodes(tree, internal, feature)


# A node's `split_kind` (scikit-learn 1.10+, sklearn.tree._utils): leaf, numerical, categorical
# by the bitset of the categories going left, categorical by a hash of a seed (the random
# splitter's; the seed is in word 0 of the bitset).
_SPLIT_LEAF, _SPLIT_NUMERICAL, _SPLIT_BITSET = -1, 0, 1
_SPLIT_KINDS = (-1, 0, 1, 2)
# Categories a node's `left_cat_bitset` (8 x uint32) can name: the most a feature split by
# bitset (splitter="best") can have. Features split by hash (splitter="random") never use the
# bitset; scikit-learn caps them at 2**24 categories (`MAX_NUM_CATEGORIES_RANDOM`).
_MAX_CATEGORIES = 256
_MAX_CATEGORIES_RANDOM = 2**24


def _validate_categorical_nodes(
    tree: Tree, internal: np.ndarray, feature: np.ndarray
) -> None:
    """
    The categorical splits of scikit-learn 1.10+ agree with the tree's `n_categories` (one
    entry per feature: -1 numerical, else its number of categories, 0 when it was all missing
    in fit).

    Not a memory-safety check: `goes_left` casts the value to `uint8` before reading the
    256-bit bitset, an unknown `split_kind` sends samples right, and `n_categories` is only
    read by `fit`. Without it, though, a file could route samples by categories a feature
    doesn't have, or split a numerical feature by category or a categorical one by threshold,
    and predict silently.
    """
    kind = np.asarray(tree.split_kind)
    # Leaves are never read for their split; the best-first builder leaves the frontier's
    # nodes it doesn't split with the kind they were added with (0).
    bad = ~np.isin(kind, _SPLIT_KINDS) | (internal & (kind == _SPLIT_LEAF))
    if bad.any():
        i = int(np.argmax(bad))
        _fail(
            f"Tree node {i} has split_kind {int(kind[i])}, but it must be 0, 1 or 2 on a "
            f"split (-1 only on a leaf)"
        )
    n_categories = np.asarray(tree._n_categories)
    bad = (n_categories < -1) | (n_categories > _MAX_CATEGORIES_RANDOM)
    if bad.any():
        j = int(np.argmax(bad))
        _fail(
            f"Tree n_categories is {int(n_categories[j])} for feature {j}, but it must be -1 "
            f"(numerical) or 0 to {_MAX_CATEGORIES_RANDOM}"
        )
    categorical = internal & (kind > 0)
    counts = n_categories[feature[categorical]]
    if (counts < 0).any():
        i = int(np.flatnonzero(categorical)[np.argmax(counts < 0)])
        _fail(
            f"Tree node {i} splits feature {int(feature[i])} by category, but the tree has it "
            f"as numerical"
        )
    # scikit-learn's splitters never split a feature with categories by threshold.
    by_threshold = np.flatnonzero(internal & (kind == _SPLIT_NUMERICAL))
    bad = n_categories[feature[by_threshold]] >= 0
    if bad.any():
        i = int(by_threshold[np.argmax(bad)])
        _fail(
            f"Tree node {i} splits feature {int(feature[i])} by threshold, but the tree has "
            f"it as categorical"
        )
    # Category c goes left when bit c % 32 of word c // 32 is set (`in_bitset`).
    bitset = np.flatnonzero(internal & (kind == _SPLIT_BITSET))
    if bitset.size:
        counts = n_categories[feature[bitset]]
        if (counts > _MAX_CATEGORIES).any():
            i = int(bitset[np.argmax(counts > _MAX_CATEGORIES)])
            _fail(
                f"Tree node {i} splits feature {int(feature[i])} by bitset, which holds "
                f"{_MAX_CATEGORIES} categories, but the feature has {int(counts.max())}"
            )
        words = np.asarray(tree._left_cat_bitset)[bitset].astype(np.uint32)
        bits = (words[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
        named = bits.reshape(bitset.size, _MAX_CATEGORIES).astype(bool)
        too_high = np.arange(_MAX_CATEGORIES) >= counts[:, None]
        bad = (named & too_high).any(axis=1)
        if bad.any():
            i = int(bitset[np.argmax(bad)])
            _fail(
                f"Tree node {i} sends a category of feature {int(feature[i])} left that is "
                f"above its {int(n_categories[feature[i]])} categories"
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


def _categorical_preprocessor(model: Any, preprocessor: Any) -> Tuple[int, np.ndarray]:
    """
    The output width of the `_preprocessor` HistGradientBoosting and (from scikit-learn 1.10)
    trees and forests build in `fit` with categorical features, and the mask of the columns its
    `OrdinalEncoder` encodes. It's a `ColumnTransformer` of an `OrdinalEncoder` on the
    categorical columns and a `FunctionTransformer` of `check_array` on the rest,
    each selected by a boolean mask, remainder dropped. Both map each column to one column, so
    the width is the number of selected columns. Anything else is rejected: its width can't be
    known without running it on the input, and an overestimate would let a split read past
    `X`'s columns.
    """
    name = type(model).__name__

    def fail() -> None:
        _fail(
            f"{name}._preprocessor isn't the ColumnTransformer scikit-learn builds for "
            f"categorical features"
        )

    if not isinstance(preprocessor, ColumnTransformer):
        fail()
    n_input = _as_int(
        getattr(preprocessor, "n_features_in_", None), f"{name}._preprocessor width"
    )
    width = 0
    encoded = np.zeros(n_input, dtype=bool)
    for entry in getattr(preprocessor, "transformers_", None) or []:
        # Loaded entries are lists; scikit-learn accepts either.
        if not (isinstance(entry, (tuple, list)) and len(entry) == 3):
            fail()
        _, transformer, columns = entry
        if isinstance(transformer, str) and transformer == "drop":
            continue
        is_encoder = isinstance(transformer, OrdinalEncoder)
        # HistGradientBoosting passes check_array's arguments in a partial, trees and
        # forests as kw_args.
        one_to_one = is_encoder or (
            isinstance(transformer, FunctionTransformer)
            and (
                transformer.func is check_array
                or _is_check_array_partial(transformer.func)
            )
        )
        mask = np.asarray(columns)
        if not one_to_one or mask.dtype != bool or mask.shape != (n_input,):
            fail()
        width += int(mask.sum())
        if is_encoder:
            encoded |= mask
    if width < 1:
        fail()
    return width, encoded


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
        width, _ = _categorical_preprocessor(model, preprocessor)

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
        _validate_isolation_forest_width(model, flat, width)

    if isinstance(model, BaseBagging):
        _validate_bagging_features(model, flat, width)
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
    if isinstance(model, BaseForest):
        trees = [e.tree_ for e in flat if isinstance(getattr(e, "tree_", None), Tree)]
        _validate_categorical_state(model, trees, width)


def _validate_isolation_forest_width(
    model: IsolationForest, flat: List[Any], width: int
) -> None:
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


def _validate_bagging_features(model: BaseBagging, flat: List[Any], width: int) -> None:
    features_list = getattr(model, "estimators_features_", None)
    for est, features in zip(flat, [] if features_list is None else features_list):
        features = np.asarray(features)
        if features.ndim != 1 or not np.issubdtype(features.dtype, np.integer):
            _fail(f"{type(model).__name__}.estimators_features_ must be 1-D int arrays")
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


def _is_nan(value: Any) -> bool:
    """scikit-learn's private `is_scalar_nan`: a real number that is NaN."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        and math.isnan(value)
    )


def _check_output_indices(
    name: str, preprocessor: ColumnTransformer, is_categorical: np.ndarray
) -> None:
    """
    `predict` puts the preprocessor's output back in the input's column order with
    `output_indices_["categorical"]` and `["numerical"]`: each must be the slice its
    transformer's columns take in the output, where the transformers follow each other.
    """
    masks = {"categorical": is_categorical, "numerical": ~is_categorical}
    expected = {key: range(0) for key in masks}
    start = 0
    for key, transformer, columns in preprocessor.transformers_:
        if isinstance(
            transformer, str
        ):  # "drop", the only one _categorical_preprocessor allows
            continue
        if key not in masks or not np.array_equal(np.asarray(columns), masks[key]):
            _fail(
                f"{name}._preprocessor has a transformer {key!r} that doesn't take the "
                f"categorical or the numerical columns of is_categorical_"
            )
        stop = start + int(masks[key].sum())
        expected[key] = range(start, stop)
        start = stop
    indices = getattr(preprocessor, "output_indices_", None)
    for key, columns in expected.items():
        where = indices.get(key) if isinstance(indices, dict) else None
        # Empty ranges are equal wherever they start.
        if (
            not isinstance(where, slice)
            or not all(
                v is None or isinstance(v, numbers.Integral)
                for v in (where.start, where.stop, where.step)
            )
            or where.step == 0
            or range(is_categorical.size)[where] != columns
        ):
            _fail(
                f"{name}._preprocessor's output_indices_ don't say where its {key} columns are"
            )


def _validate_categorical_state(model: Any, trees: List[Tree], width: int) -> None:
    """
    scikit-learn 1.10+: a tree estimator's or forest's categorical state describes the
    categorical features its trees were built with (their `n_categories`):

    - `is_categorical_`: None when no feature is categorical, else a boolean mask over the
      input, true exactly where the trees have categories;
    - `_categorical_counts`: the trees' `n_categories` (None when nothing is categorical);
    - `_preprocessor` (a forest's trees have none: the forest encodes `X` for them): the
      `ColumnTransformer` scikit-learn builds, whose `OrdinalEncoder` encodes the columns of
      `is_categorical_` into as many categories as the counts say, unknown and missing ones
      into NaN, and whose `output_indices_` say where each column went.

    Consistency, as `_validate_categorical_nodes`: scikit-learn checks the encoded `X` against
    `n_features_in_` before the trees read it. A file that broke these would encode categories
    the trees don't route, or route by the wrong columns.
    """
    if not trees or not hasattr(trees[0], "_n_categories"):
        return
    name = type(model).__name__
    is_categorical = getattr(model, "is_categorical_", None)
    if is_categorical is None:
        expected = np.full(width, -1)
    else:
        is_categorical = np.asarray(is_categorical)
        if (
            is_categorical.dtype != bool
            or is_categorical.shape != (width,)
            or not is_categorical.any()
        ):
            _fail(
                f"{name}.is_categorical_ must be None or a boolean mask of its {width} "
                f"features with a True"
            )
        counts = getattr(model, "_categorical_counts", None)
        expected = np.asarray(trees[0]._n_categories if counts is None else counts)
        if expected.shape != (width,) or not np.array_equal(
            expected >= 0, is_categorical
        ):
            _fail(
                f"{name}._categorical_counts doesn't give categories exactly to the "
                f"features of is_categorical_"
            )
    for tree in trees:
        if not np.array_equal(np.asarray(tree._n_categories), expected):
            _fail(
                f"{name} has a tree whose n_categories don't match the estimator's "
                f"categorical features"
            )

    preprocessor = getattr(model, "_preprocessor", None)
    if preprocessor is None:
        return
    if is_categorical is None:
        _fail(f"{name} has a _preprocessor but no categorical features")
    preprocessor_width, encoded = _categorical_preprocessor(model, preprocessor)
    if preprocessor_width != width or not np.array_equal(encoded, is_categorical):
        _fail(
            f"{name}._preprocessor doesn't encode exactly the columns of is_categorical_ "
            f"out of {width}"
        )
    _check_output_indices(name, preprocessor, is_categorical)
    encoder = next(
        t for _, t, _ in preprocessor.transformers_ if isinstance(t, OrdinalEncoder)
    )
    # Any other value would be routed as if it were a category.
    for param in ("unknown_value", "encoded_missing_value"):
        if not _is_nan(getattr(encoder, param, None)):
            _fail(f"{name}._preprocessor's encoder has an {param} that isn't NaN")
    # As `fit` counts them: a NaN category (missing values seen in fit) is last and not counted.
    counts = [
        len(c) - 1 if len(c) and _is_nan(c[-1]) else len(c)
        for c in getattr(encoder, "categories_", [])
    ]
    if counts != [int(n) for n in expected[is_categorical]]:
        _fail(
            f"{name}._preprocessor encodes {counts} categories, but its trees have "
            f"{[int(n) for n in expected[is_categorical]]}"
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
        _validate_categorical_state(model, [tree], width)
    if isinstance(
        model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    ):
        _validate_hist_gradient_boosting(model)
    if isinstance(model, BaseEnsemble):
        _validate_ensemble(model)
