"""Each scikit-learn family mixin works on its own, without SklearnSerializer.

A mixin is a `SerializerMixin` plus one family's handlers (and tags), so it can be
instantiated bare and round-trip its own types. That's what makes a family readable and
testable in one small module.
"""

import json

import numpy as np
import pytest
from sklearn._loss.loss import HalfPoissonLoss
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.model_selection import KFold
from sklearn.neighbors import KDTree
from sklearn.tree import DecisionTreeRegressor

from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.sklearn.mixins.cv_splitters import CVSplitterSerializerMixin
from openmodels.serializers.sklearn.mixins.kernels import KernelSerializerMixin
from openmodels.serializers.sklearn.mixins.losses import LossSerializerMixin
from openmodels.serializers.sklearn.mixins.trees import TreeSerializerMixin


def _round_trip(serializer, value):
    saved = serializer.convert_to_serializable(value)
    return serializer.convert_from_serializable(
        saved, serializer._get_nested_types(value)
    )


def test_loss_mixin_alone():
    loaded = _round_trip(LossSerializerMixin(), HalfPoissonLoss())
    assert type(loaded) is HalfPoissonLoss


def test_kernel_mixin_alone():
    kernel = ConstantKernel(2.0) * RBF(length_scale=0.5)
    loaded = _round_trip(KernelSerializerMixin(), kernel)
    assert repr(loaded) == repr(kernel)
    assert np.allclose(loaded.theta, kernel.theta)


def test_cv_splitter_mixin_alone():
    """The "cv_splitter" tag comes from the mixin's own _node_type."""
    serializer = CVSplitterSerializerMixin()
    splitter = KFold(n_splits=4, shuffle=True, random_state=0)
    assert serializer._get_nested_types(splitter) == "cv_splitter"
    loaded = _round_trip(serializer, splitter)
    assert repr(loaded) == repr(splitter)


class Trees(TreeSerializerMixin, NumpySerializerMixin):
    pass


def test_tree_mixin_with_numpy():
    """Trees load through ordinary tags ("Tree", "KDTree"). They hold arrays, so the tree
    mixin is combined with NumPy's, as in any serializer."""
    rng = np.random.RandomState(0)
    X, y = rng.rand(30, 3), rng.rand(30)
    serializer = Trees()
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y).tree_
    loaded = _round_trip(serializer, tree)
    assert np.array_equal(
        loaded.apply(X.astype(np.float32)), tree.apply(X.astype(np.float32))
    )
    search = KDTree(X)
    loaded_search = _round_trip(serializer, search)
    assert np.array_equal(loaded_search.query(X[:5])[1], search.query(X[:5])[1])


@pytest.mark.skipif(
    "categorical_features" not in DecisionTreeRegressor().get_params(),
    reason="categorical splits are new in scikit-learn 1.10",
)
def test_tree_mixin_categorical_nodes():
    """1.10 nodes hold a sub-array (`left_cat_bitset`) and the tree has `n_categories`: both
    come out as plain lists, which every format encodes, and the tree splits the same.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(60, 3)
    X[:, 0] = rng.randint(0, 5, 60)
    y = np.where(np.isin(X[:, 0], [1, 3]), 1.0, 0.0) + X[:, 1]
    serializer = Trees()
    tree = (
        DecisionTreeRegressor(categorical_features=[0], max_depth=4, random_state=0)
        .fit(X, y)
        .tree_
    )
    saved = serializer.convert_to_serializable(tree)
    json.dumps(saved)  # no ndarray left
    assert saved["n_categories"] == [5, -1, -1]
    assert ["left_cat_bitset", "<u4", [8]] in saved["nodes_dtype"]
    loaded = serializer.convert_from_serializable(
        json.loads(json.dumps(saved)), serializer._get_nested_types(tree)
    )
    X32 = X.astype(np.float32)
    assert np.array_equal(loaded.apply(X32), tree.apply(X32))
    assert np.array_equal(loaded._n_categories, tree._n_categories)
    assert np.array_equal(loaded._left_cat_bitset, tree._left_cat_bitset)
