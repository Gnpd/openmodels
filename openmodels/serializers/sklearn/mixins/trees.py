"""Tree structures: decision trees, gradient-boosting predictors, search trees, bisecting trees."""

import functools
from typing import Any, Dict, Type, Union

import numpy as np
from sklearn.cluster._bisect_k_means import _BisectingTree
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.neighbors import BallTree, KDTree
from sklearn.tree._tree import Tree

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin
from openmodels.serializers.sklearn._tree_validation import (
    validate_tree,
    validate_tree_header,
    validate_tree_node_count,
    validate_tree_predictor,
)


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
        state = tree.__getstate__()

        return {
            "n_features": tree.n_features,
            "n_outputs": tree.n_outputs,
            "n_classes": tree.n_classes.tolist(),
            "state": {
                k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in state.items()
            },
            "nodes_dtype": [list(t) for t in state["nodes"].dtype.descr],  # for JSON
        }

    def _deserialize_tree(self, tree_data: Dict[str, Any]) -> Tree:
        """
        Deserializes a dictionary representation of a tree back to a sklearn.tree._tree.Tree object.

        The node arrays are validated (see `_tree_validation`): scikit-learn walks them without
        bounds checks, so a crafted file could otherwise crash or hang `predict`.
        """
        validate_tree_header(
            tree_data["n_features"], tree_data["n_outputs"], tree_data["n_classes"]
        )
        tree = Tree(
            tree_data["n_features"],
            np.array(tree_data["n_classes"], dtype=np.intp),
            tree_data["n_outputs"],
        )

        state = {}
        for key, value in tree_data["state"].items():
            if key == "nodes":
                # Restore dtype
                nodes_dtype_descr = [
                    tuple(field) for field in tree_data["nodes_dtype"] if field[0] != ""
                ]
                nodes_dtype = np.dtype(nodes_dtype_descr)
                if isinstance(value, list) and value and isinstance(value[0], list):
                    value = [tuple(row) for row in value]
                state["nodes"] = np.array(value, dtype=nodes_dtype)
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
