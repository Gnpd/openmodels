"""functools.partial and masked arrays belong to the shared layer.

`partial` is plain Python, so `SerializerMixin` handles it; masked arrays are NumPy's, so
`NumpySerializerMixin` does. A serializer built only on the shared layer saves and loads both.
"""

import functools

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from openmodels.exceptions import SerializationError
from openmodels.serializers.base import SerializerMixin
from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.mixins.scipy import ScipySerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


class Shared(NumpySerializerMixin, ScipySerializerMixin):
    """A serializer built only on the shared layer."""


def _round_trip(serializer, value):
    saved = serializer.convert_to_serializable(value)
    return serializer.convert_from_serializable(
        saved, serializer._get_nested_types(value)
    )


def test_partial_round_trips_without_sklearn():
    value = functools.partial(np.round, decimals=2)
    loaded = _round_trip(Shared(), value)
    assert loaded.func is np.round and loaded.keywords == {"decimals": 2}


def test_function_tags_come_from_the_layers():
    assert SerializerMixin()._function_tags() == {
        "function",
        "builtin_function_or_method",
        "method",
        "_lru_cache_wrapper",
        "cython_function_or_method",
    }
    assert {"ufunc", "_ArrayFunctionDispatcher"} <= Shared()._function_tags()


def test_partial_of_a_non_function_is_refused():
    with pytest.raises(SerializationError, match="must be a function"):
        Shared().convert_to_serializable(functools.partial(dict, a=1))


def test_masked_array_round_trips_without_sklearn():
    value = np.ma.masked_array([1.5, 2.5, 3.5], mask=[0, 1, 0])
    loaded = _round_trip(Shared(), value)
    assert isinstance(loaded, np.ma.MaskedArray)
    assert loaded.mask.tolist() == [False, True, False]
    assert loaded.compressed().tolist() == [1.5, 3.5]


def test_masked_array_of_estimators_stays_a_masked_array():
    """A search over estimators stores them in a masked object array (cv_results_'s
    param_* columns): its tag and its payload are the masked array's, not a collection's.
    """
    value = np.ma.masked_array(
        np.array([LogisticRegression(), SVC()], dtype=object), mask=[False, True]
    )
    serializer = SklearnSerializer()
    assert serializer._get_nested_types(value) == "MaskedArray"
    assert set(serializer.convert_to_serializable(value)) >= {"mask", "types"}
    loaded = _round_trip(serializer, value)
    assert isinstance(loaded, np.ma.MaskedArray)
    assert isinstance(loaded[0], LogisticRegression) and loaded.mask.tolist() == [
        False,
        True,
    ]


class EstimatorArrayHolder(LogisticRegression):
    """Holds object arrays of estimators that aren't 2-D, which couldn't be saved."""

    def fit(self, X=None, y=None):
        self.flat_ = np.empty(2, dtype=object)
        self.flat_[:] = [LogisticRegression(C=0.5), SVC()]
        self.cube_ = np.empty((1, 2, 1), dtype=object)
        self.cube_[0, :, 0] = [SVC(C=2.0), LogisticRegression()]
        return self


@pytest.mark.parametrize("fmt", ["json", "pickle", "msgpack", "yaml"])
def test_object_arrays_of_estimators_keep_their_shape(fmt):
    from openmodels import SerializationManager

    model = EstimatorArrayHolder().fit()
    manager = SerializationManager(
        SklearnSerializer(
            custom_estimators={"EstimatorArrayHolder": EstimatorArrayHolder}
        )
    )
    loaded = manager.deserialize(
        manager.serialize(model, format_name=fmt), format_name=fmt
    )
    for name in ("flat_", "cube_"):
        got, expected = getattr(loaded, name), getattr(model, name)
        assert isinstance(got, np.ndarray) and got.dtype == object, name
        assert got.shape == expected.shape, name
        for g, e in zip(got.ravel(), expected.ravel()):
            assert type(g) is type(e) and g.get_params() == e.get_params(), name
