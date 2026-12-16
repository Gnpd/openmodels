"""Tree structures: decision trees, gradient-boosting predictors, search trees, bisecting trees."""

import functools
from typing import Any, Dict, Type, Union

import numpy as np
import sklearn
from sklearn.cluster._bisect_k_means import _BisectingTree
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.neighbors import BallTree, KDTree
from sklearn.tree._tree import NODE_DTYPE, TREE_LEAF, Tree

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin
from openmodels.serializers.sklearn._tree_validation import (
    validate_tree,
    validate_tree_header,
    validate_tree_node_count,
    validate_tree_predictor,
    validate_tree_width_without_categories,
)


@functools.lru_cache(maxsize=None)
def _tree_takes_n_categories() -> bool:
    """Whether the running `Tree` takes a 4th constructor argument, `n_categories` (scikit-learn
    1.10, categorical splits). Detected from the constructor itself, not the version string.
    """
    try:
        Tree(1, np.ones(1, dtype=np.intp), 1)
    except TypeError:
        return True
    return False


def _node_rows(nodes: np.ndarray) -> list:
    """`nodes.tolist()`, with sub-array fields (1.10's `left_cat_bitset`, 8 x uint32) as lists:
    `tolist()` leaves them as arrays, which no format encodes. Rows stay tuples otherwise, so
    files from older layouts are written as before."""
    rows = nodes.tolist()
    if any(nodes.dtype[name].shape for name in nodes.dtype.names or ()):
        rows = [
            [v.tolist() if isinstance(v, np.ndarray) else v for v in row]
            for row in rows
        ]
    return rows


# Node fields scikit-learn 1.10 added for categorical splits: `left_cat_bitset` (the categories
# going left, or a hash seed) and `split_kind` (-1 leaf, 0 numerical, 1 bitset, 2 hash).
_CATEGORICAL_NODE_FIELDS = {"left_cat_bitset", "split_kind"}


def _refuse_categorical_tree() -> None:
    raise DeserializationError(
        "This tree has categorical splits, which need scikit-learn >= 1.10 (it was saved "
        f"with one); running {sklearn.__version__}."
    )


def _to_running_layout(nodes: np.ndarray) -> np.ndarray:
    """Convert a file's node array, by field name, between the layouts before and after
    scikit-learn 1.10 (which added `_CATEGORICAL_NODE_FIELDS`), to the running one:

    - old to new: no category goes left, `split_kind` is -1 on leaves and 0 elsewhere;
    - new to old: the fields are dropped, and a tree with a categorical split is refused.

    Shared fields are cast as scikit-learn casts a compatible layout (`same_kind`: another
    bitness or byte order). Any other difference, or a field that doesn't cast so, is left to
    scikit-learn's own layout check in `Tree.__setstate__`."""
    names = set(nodes.dtype.names or ())
    running = [name for name in NODE_DTYPE.names if name]
    added, dropped = set(running) - names, names - set(running)
    if (added, dropped) not in (
        (_CATEGORICAL_NODE_FIELDS, set()),
        (set(), _CATEGORICAL_NODE_FIELDS),
    ) or not all(
        np.can_cast(nodes.dtype[name], NODE_DTYPE[name], casting="same_kind")
        for name in names & set(running)
    ):
        return nodes
    if dropped:
        split_kind = nodes["split_kind"]
        if not np.issubdtype(split_kind.dtype, np.integer) or (split_kind > 0).any():
            _refuse_categorical_tree()
    converted = np.zeros(nodes.shape, dtype=NODE_DTYPE)
    for name in names & set(running):
        converted[name] = nodes[name]
    if added:
        converted["split_kind"] = np.where(nodes["left_child"] == TREE_LEAF, -1, 0)
    return converted


def _dtype_descr(dtype: np.dtype) -> list:
    """`dtype.descr` as lists, sub-array shapes included (`["left_cat_bitset", "<u4", [8]]`),
    so it reads back the same from every format."""
    return [[name, fmt, *(list(s) for s in shape)] for name, fmt, *shape in dtype.descr]


class TreeSerializerMixin(SklearnTypeMixin):
    """Decision trees (`Tree`), histogram gradient boosting's `TreePredictor`, search trees
    (`KDTree`, `BallTree`) and BisectingKMeans' `_BisectingTree`. Tree arrays are validated on
    load (see `_tree_validation`): compiled code walks them without bounds checks."""

    def _get_serializer_handlers(self):
        return [
            ((KDTree, BallTree), self._serialize_search_tree),
            (Tree, self._serialize_tree),
            (TreePredictor, self._serialize_tree_predictor),
            (_BisectingTree, self._serialize_bisecting_tree),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("Tree", self._deserialize_tree),
            (
                "KDTree",
                functools.partial(self._deserialize_search_tree, tree_cls=KDTree),
            ),
            (
                "BallTree",
                functools.partial(self._deserialize_search_tree, tree_cls=BallTree),
            ),
            ("TreePredictor", self._deserialize_tree_predictor),
            ("_BisectingTree", self._deserialize_bisecting_tree),
        ] + super()._get_deserializer_handlers()

    def _serialize_tree(self, tree: Tree) -> Dict[str, Any]:
        """
        Serializes a sklearn.tree._tree.Tree object to a dictionary.

        Parameters:
            tree (sklearn.tree._tree.Tree): The internal tree structure from a fitted tree-based model (e.g., model.tree_)

        Returns:
            dict: Serialized tree attributes
        """
        # The pickle protocol: (n_features, n_classes, n_outputs), plus n_categories (one per
        # feature, -1 when numerical) from scikit-learn 1.10.
        _, args, state = tree.__reduce__()

        data = {
            "n_features": tree.n_features,
            "n_outputs": tree.n_outputs,
            "n_classes": tree.n_classes.tolist(),
            "state": {
                k: (
                    (_node_rows(v) if k == "nodes" else v.tolist())
                    if hasattr(v, "tolist")
                    else v
                )
                for k, v in state.items()
            },
            "nodes_dtype": _dtype_descr(state["nodes"].dtype),
        }
        if len(args) > 3:
            data["n_categories"] = args[3].tolist()
        return data

    def _deserialize_tree(self, tree_data: Dict[str, Any]) -> Tree:
        """
        Deserializes a dictionary representation of a tree back to a sklearn.tree._tree.Tree object.

        The node arrays are validated (see `_tree_validation`): scikit-learn walks them without
        bounds checks, so a crafted file could otherwise crash or hang `predict`.
        """
        n_categories = tree_data.get("n_categories")
        validate_tree_header(
            tree_data["n_features"],
            tree_data["n_outputs"],
            tree_data["n_classes"],
            n_categories,
        )
        n_features = tree_data["n_features"]
        args = [
            n_features,
            np.array(tree_data["n_classes"], dtype=np.intp),
            tree_data["n_outputs"],
        ]
        if _tree_takes_n_categories():
            if n_categories is None:  # saved before scikit-learn 1.10: all numerical
                validate_tree_width_without_categories(n_features)
                n_categories = np.broadcast_to(np.intp(-1), (n_features,))
            args.append(np.asarray(n_categories, dtype=np.intp))
        elif n_categories is not None and (np.asarray(n_categories) >= 0).any():
            _refuse_categorical_tree()
        tree = Tree(*args)

        state = {}
        for key, value in tree_data["state"].items():
            if key == "nodes":
                # Restore dtype
                nodes_dtype_descr = [
                    tuple(field) for field in tree_data["nodes_dtype"] if field[0] != ""
                ]
                nodes_dtype = np.dtype(nodes_dtype_descr)
                # Rows come back as lists; NumPy reads a structured row only from a tuple
                # (a sub-array field, like 1.10's left_cat_bitset, stays a list inside it).
                if isinstance(value, list) and value and isinstance(value[0], list):
                    value = [tuple(row) for row in value]
                state["nodes"] = _to_running_layout(np.array(value, dtype=nodes_dtype))
            else:
                state[key] = np.array(value)

        if "nodes" not in state:
            raise DeserializationError("Tree state has no nodes.")
        validate_tree_node_count(state, state["nodes"])
        tree.__setstate__(state)
        validate_tree(tree)
        return tree

    def _serialize_tree_predictor(self, predictor: TreePredictor) -> Dict[str, Any]:
        """
        Serialize a sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor object.
        """
        return {
            "nodes": self.convert_to_serializable(predictor.nodes),
            "binned_left_cat_bitsets": self.convert_to_serializable(
                predictor.binned_left_cat_bitsets
            ),
            "raw_left_cat_bitsets": self.convert_to_serializable(
                predictor.raw_left_cat_bitsets
            ),
        }

    def _deserialize_tree_predictor(self, data: Dict[str, Any]) -> TreePredictor:
        node_dtype = np.dtype(
            [
                ("value", "<f8"),
                ("count", "<u4"),
                ("feature_idx", "<i8"),
                ("num_threshold", "<f8"),
                ("missing_go_to_left", "u1"),
                ("left", "<u4"),
                ("right", "<u4"),
                ("gain", "<f8"),
                ("depth", "<u4"),
                ("is_leaf", "u1"),
                ("bin_threshold", "u1"),
                ("is_categorical", "u1"),
                ("bitset_idx", "<u4"),
            ]
        )
        nodes_list = [tuple(row) for row in data["nodes"]]
        nodes = np.array(nodes_list, dtype=node_dtype)

        def ensure_2d_uint32(arr):
            arr = np.array(arr, dtype="uint32")
            if arr.ndim == 1:
                # If empty, shape should be (0, 8)
                if arr.size == 0:
                    arr = arr.reshape((0, 8))
                else:
                    arr = arr.reshape((-1, 8))
            return arr

        binned_left_cat_bitsets = ensure_2d_uint32(data["binned_left_cat_bitsets"])
        raw_left_cat_bitsets = ensure_2d_uint32(data["raw_left_cat_bitsets"])

        predictor = TreePredictor(
            nodes=nodes,
            binned_left_cat_bitsets=binned_left_cat_bitsets,
            raw_left_cat_bitsets=raw_left_cat_bitsets,
        )
        validate_tree_predictor(predictor)
        return predictor

    def _serialize_search_tree(self, value: Union[KDTree, BallTree]) -> Dict[str, Any]:
        """
        Serialize a KDTree/BallTree as the inputs it's rebuilt from: its data and its sample
        weights (None when unweighted). The weights are stored only inside the tree - e.g.
        KernelDensity keeps them nowhere else. The metric and leaf_size live on the owning
        estimator, which rebuilds the tree with them on load (`_load_hooks.rebuild_neighbors_tree`,
        `rebuild_kernel_density_tree`). dtype is captured explicitly (same reasoning as
        _serialize_bisecting_tree) so non-float64 data isn't silently widened by JSON.
        """
        data = np.array(value.data)
        sample_weight = value.sample_weight
        return {
            "data": self.convert_to_serializable(data),
            "data_dtype": str(data.dtype),
            "sample_weight": (
                None
                if sample_weight is None
                else self.convert_to_serializable(np.asarray(sample_weight))
            ),
        }

    def _deserialize_search_tree(
        self, tree_data: Dict[str, Any], tree_cls: Type[Union[KDTree, BallTree]]
    ) -> Union[KDTree, BallTree]:
        """
        Rebuild a KDTree/BallTree from its data and sample weights, with the default metric
        and leaf_size. Estimators that own a tree rebuild it again with their real metric
        (see `_serialize_search_tree`). Files written before 0.2.3 have no "sample_weight".
        """
        data = np.array(tree_data["data"], dtype=tree_data.get("data_dtype"))
        sample_weight = tree_data.get("sample_weight")
        return tree_cls(
            data,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight),
        )

    def _serialize_bisecting_tree(self, tree: _BisectingTree) -> dict:
        # center/indices are serialized with an explicit dtype (rather than relying on the
        # generic convert_to_serializable, which loses dtype via a plain .tolist()) so that
        # e.g. a float32-fitted tree doesn't get silently widened to JSON's float64 on the
        # way back - predict()'s Cython inner loop requires the exact original buffer dtype.
        center = np.asarray(tree.center)
        indices = np.asarray(tree.indices)
        return {
            "center": self.convert_to_serializable(center),
            "center_dtype": str(center.dtype),
            "indices": self.convert_to_serializable(indices),
            "indices_dtype": str(indices.dtype),
            "score": self.convert_to_serializable(tree.score),
            "label": getattr(tree, "label", None),
            "left": self._serialize_bisecting_tree(tree.left) if tree.left else None,
            "right": self._serialize_bisecting_tree(tree.right) if tree.right else None,
        }

    def _deserialize_bisecting_tree(self, data: dict) -> _BisectingTree:
        if data is None:
            return None
        node = _BisectingTree(
            center=np.array(data["center"], dtype=data.get("center_dtype")),
            indices=np.array(data["indices"], dtype=data.get("indices_dtype")),
            score=data["score"],
        )
        if data.get("label") is not None:
            node.label = data["label"]
        node.left = self._deserialize_bisecting_tree(data["left"])
        node.right = self._deserialize_bisecting_tree(data["right"])
        return node
