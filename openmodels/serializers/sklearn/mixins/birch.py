"""Birch's clustering-feature tree, saved node by node with its leaf chain."""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.cluster._birch import _CFNode, _CFSubcluster

from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin


class BirchSerializerMixin(SklearnTypeMixin):
    """Birch's clustering-feature tree (`_CFNode`), whose leaves form a linked chain."""

    def _get_serializer_handlers(self):
        return [(_CFNode, self._serialize_cfnode)] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("_CFNode", self._deserialize_cfnode)
        ] + super()._get_deserializer_handlers()

    # --- Scratch state for one load ---
    def _pending_birch_leaf_links(self) -> List[Tuple[Any, str]]:
        """
        (node, "prev_leaf_"|"next_leaf_") pairs whose leaf-chain pointer a `_CFNode` couldn't
        resolve within its own subtree: root_ and dummy_leaf_ are independently-deserialized
        top-level attributes, so the pointer crossing between them is fixed up once both are
        set (`_resolve_birch_leaf_links`). Created on first use in the instance's `__dict__`,
        as the handler-table cache is, so the mixin needs no `__init__`.
        """
        return self.__dict__.setdefault("_birch_pending_leaf_links", [])

    def _reset_birch_leaf_links(self) -> None:
        self.__dict__["_birch_pending_leaf_links"] = []

    def _serialize_cfnode(self, node: _CFNode) -> Dict[str, Any]:
        """
        Recursively serialize a Birch _CFNode and its full subtree of _CFSubcluster/_CFNode
        descendants (a _CFSubcluster's `child_` is where the tree actually recurses one level
        down). Captures the real fitted state - not just the node's scalar config - so
        predict()/partial_fit() keep working after a round-trip.

        Also captures the doubly-linked prev_leaf_/next_leaf_ chain Birch threads across leaf
        nodes only (used by Birch._get_leaves() for fast traversal). A leaf's neighbor can live
        outside this node's own subtree - e.g. root_'s leftmost leaf's prev_leaf_ is
        Birch.dummy_leaf_, a sibling top-level attribute serialized independently - such refs
        are tagged "external" and cross-linked after deserialization by
        _resolve_birch_leaf_links, since node_id namespaces are local to each top-level
        _serialize_cfnode call.
        """
        node_ids: Dict[int, int] = {}

        def get_id(n: _CFNode) -> int:
            key = id(n)
            if key not in node_ids:
                node_ids[key] = len(node_ids)
            return node_ids[key]

        # Assign every reachable node an id up front so leaf_ref can resolve a ref to a node
        # not yet visited by the (depth-first) serialize_node walk below.
        def collect(n: _CFNode) -> None:
            get_id(n)
            for sub in n.subclusters_:
                if sub.child_ is not None:
                    collect(sub.child_)

        collect(node)

        def leaf_ref(neighbor: Optional[_CFNode]) -> Union[int, str, None]:
            if neighbor is None:
                return None
            return node_ids.get(id(neighbor), "external")

        def serialize_subcluster(sub: _CFSubcluster) -> Dict[str, Any]:
            centroid = np.asarray(sub.centroid_)
            linear_sum = np.asarray(sub.linear_sum_)
            return {
                "n_samples_": sub.n_samples_,
                # squared_sum_/sq_norm_ are np.dot(...) results - numpy scalars (e.g.
                # np.float32), not plain Python floats - so they need convert_to_serializable's
                # np.generic handling (.item()) to be JSON-safe.
                "squared_sum_": self.convert_to_serializable(sub.squared_sum_),
                "sq_norm_": self.convert_to_serializable(sub.sq_norm_),
                "linear_sum_": self.convert_to_serializable(linear_sum),
                "linear_sum_dtype": str(linear_sum.dtype),
                "centroid_": self.convert_to_serializable(centroid),
                "centroid_dtype": str(centroid.dtype),
                "child": serialize_node(sub.child_) if sub.child_ is not None else None,
            }

        def serialize_node(n: _CFNode) -> Dict[str, Any]:
            return {
                "node_id": get_id(n),
                "threshold": n.threshold,
                "branching_factor": n.branching_factor,
                "is_leaf": n.is_leaf,
                "n_features": n.n_features,
                "dtype": str(n.init_centroids_.dtype),
                "subclusters": [serialize_subcluster(sub) for sub in n.subclusters_],
                "prev_leaf_ref": leaf_ref(n.prev_leaf_) if n.is_leaf else None,
                "next_leaf_ref": leaf_ref(n.next_leaf_) if n.is_leaf else None,
            }

        return serialize_node(node)

    def _deserialize_cfnode(self, data: dict) -> Optional[_CFNode]:
        """
        Deserialize a Birch _CFNode subtree (inverse of _serialize_cfnode). Rebuilds each node
        by replaying the real _CFNode.append_subcluster()/_CFSubcluster construction path
        rather than hand-assembling the init_centroids_/centroids_ view relationship, for
        structural parity with what Birch.fit() itself produces.

        Old (pre-fix) serialized files only ever captured a node's scalar config (no
        "subclusters"/"node_id"/leaf-ref keys) - those fields are read via .get() with the
        same defaults the old stub used, so old files keep deserializing to the same
        structure-less (broken-but-non-crashing) node as before, not retroactively fixed.
        """
        if data is None:
            return None

        nodes: Dict[int, _CFNode] = {}

        def deserialize_subcluster(sub_data: dict) -> _CFSubcluster:
            linear_sum = np.array(
                self.convert_from_serializable(sub_data["linear_sum_"]),
                dtype=sub_data.get("linear_sum_dtype"),
            )
            subcluster = _CFSubcluster(linear_sum=linear_sum)
            subcluster.n_samples_ = sub_data["n_samples_"]
            subcluster.squared_sum_ = sub_data["squared_sum_"]
            subcluster.sq_norm_ = sub_data["sq_norm_"]
            subcluster.centroid_ = np.array(
                self.convert_from_serializable(sub_data["centroid_"]),
                dtype=sub_data.get("centroid_dtype"),
            )
            if sub_data.get("child") is not None:
                subcluster.child_ = deserialize_node(sub_data["child"])
            return subcluster

        def deserialize_node(node_data: dict) -> _CFNode:
            node = _CFNode(
                threshold=node_data["threshold"],
                branching_factor=node_data["branching_factor"],
                is_leaf=node_data["is_leaf"],
                n_features=node_data["n_features"],
                dtype=np.dtype(node_data.get("dtype") or np.float64),
            )
            node_id = node_data.get("node_id")
            if node_id is not None:
                nodes[node_id] = node
            for sub_data in node_data.get("subclusters", []):
                node.append_subcluster(deserialize_subcluster(sub_data))
            return node

        root = deserialize_node(data)

        # Second pass: wire up leaf refs now that every node in this subtree has been built
        # (and thus has an id in `nodes`, regardless of forward/backward reference order).
        def link_leaves(node_data: dict) -> None:
            if node_data["is_leaf"]:
                node = nodes[node_data["node_id"]]
                for ref_key, attr in (
                    ("prev_leaf_ref", "prev_leaf_"),
                    ("next_leaf_ref", "next_leaf_"),
                ):
                    ref = node_data.get(ref_key)
                    if ref is None:
                        setattr(node, attr, None)
                    elif ref == "external":
                        self._pending_birch_leaf_links().append((node, attr))
                    else:
                        setattr(node, attr, nodes[ref])
            for sub_data in node_data.get("subclusters", []):
                if sub_data.get("child") is not None:
                    link_leaves(sub_data["child"])

        if "node_id" in data:
            link_leaves(data)

        return root

    def _resolve_birch_leaf_links(self) -> None:
        """
        Cross-link the two independently-deserialized Birch._CFNode graphs (root_ and
        dummy_leaf_): dummy_leaf_.next_leaf_ always points at the current globally-leftmost
        leaf inside root_'s tree, and that leaf's prev_leaf_ points back at dummy_leaf_. Since
        root_ and dummy_leaf_ are deserialized as independent top-level attributes (in
        whichever order they appear in the serialized data), _deserialize_cfnode can't resolve
        this pointer itself - it queues each side on `_pending_birch_leaf_links()`, and this
        is called once both attributes are guaranteed to be set.
        """
        pending = self._pending_birch_leaf_links()
        self._reset_birch_leaf_links()
        prev_pending = [node for node, attr in pending if attr == "prev_leaf_"]
        next_pending = [node for node, attr in pending if attr == "next_leaf_"]
        if len(prev_pending) == 1 and len(next_pending) == 1:
            prev_pending[0].prev_leaf_ = next_pending[0]
            next_pending[0].next_leaf_ = prev_pending[0]
        elif pending:
            warnings.warn(
                "Could not resolve Birch's dummy_leaf_/root_ leaf-chain link after "
                "deserialization (unexpected pending link shape); partial_fit()/predict() may "
                "not walk the full leaf chain.",
                UserWarning,
            )
