"""Type maps: which layer gives which tag.

`SerializerMixin._get_nested_types` tags containers (dict, set, tuple, list) and falls back to
the type's name; every other tag comes from a mixin's `_node_type` hook, the way handlers come
from its `_get_serializer_handlers`. These tests build the same values with each layer to show
who owns what, and that the hooks apply at any depth.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.utils import Bunch

from openmodels.exceptions import SerializationError
from openmodels.serializers.base import SerializerMixin
from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.mixins.scipy import ScipySerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


def test_shared_layer_tags_containers_only():
    bare = SerializerMixin()
    assert bare._get_nested_types({1: (2, "a"), "s": {3, 4}}) == {
        "dict": {"1": {"tuple": ["int", "str"]}, "s": "set"},
        "key_types": {"1": "int"},
    }
    # Without the NumPy mixin, a NumPy bool is tagged by its type name ("bool" on NumPy 2,
    # Python's bool tag), which is why NumpySerializerMixin tags it "bool_".
    type_name = type(np.bool_(True)).__name__
    assert bare._get_nested_types(np.bool_(True)) == type_name
    # Dtype entries: none for an array (no NumPy), "" for a non-empty list.
    assert bare._get_dtype(np.zeros(2)) is None
    assert bare._get_dtype([1, 2]) == ""
    # NumPy scalar keys and type names are the NumPy mixin's.
    with pytest.raises(SerializationError, match="dict key"):
        bare._key_to_text(np.int64(3))
    assert NumpySerializerMixin()._key_to_text(np.int64(3)) == "3"
    with pytest.warns(UserWarning, match="loading it as float"):
        assert bare._deserialize_type({"type_name": "int64"}) is float
    assert NumpySerializerMixin()._deserialize_type({"type_name": "int64"}) is np.int64
    assert bare._get_nested_dtypes({"a": np.zeros(2)}) is None


def test_numpy_mixin_adds_its_tags_and_dtypes():
    s = NumpySerializerMixin()
    masked = np.ma.masked_array([1.0, 2.0], mask=[0, 1])
    assert s._get_nested_types([masked, np.dtype("int8"), np.bool_(True)]) == [
        "MaskedArray",
        "dtype",
        "bool_",
    ]
    assert s._get_nested_dtypes({"a": np.zeros(2, "float32"), "m": masked}) == {
        "a": "float32"
    }


def test_scipy_mixin_tags_every_sparse_container_before_dict():
    s = ScipySerializerMixin()
    dok = sp.dok_matrix((2, 2))  # a dict subclass
    assert isinstance(dok, dict)
    assert s._get_nested_types({"a": dok, "b": sp.csr_array((2, 2))}) == {
        "dict": {"a": "csr_matrix", "b": "csr_matrix"}
    }
    assert s._get_nested_dtypes({"a": dok}) is None


def test_sklearn_tags_apply_at_any_depth():
    s = SklearnSerializer()
    value = {"cv": KFold(3), "models": [LinearRegression()], "one": LinearRegression()}
    assert s._get_nested_types([value]) == [
        {
            "dict": {
                "cv": "cv_splitter",
                "models": "estimators_collection",
                "one": "LinearRegression",
            }
        }
    ]


def test_bunch_is_a_typed_dict_tag():
    bunch = Bunch(a=1)
    assert SklearnSerializer()._get_nested_types(bunch) == {"Bunch": {"a": "int"}}
    # The shared layer knows no Bunch: it's a plain dict there.
    assert SerializerMixin()._get_nested_types(bunch) == "dict"


def test_all_layers_combine_in_one_type_map():
    s = SklearnSerializer()
    types, dtypes = s._get_type_maps(
        {"coef_": np.zeros(2, "float32"), "flags": (True, 1), "m": np.dtype("int8")}
    )
    assert types == {"coef_": "ndarray", "flags": ("bool", "int"), "m": "dtype"}
    assert dtypes == {"coef_": "float32"}
