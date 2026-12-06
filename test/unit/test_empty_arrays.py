"""
An empty array's nested lists lose every dimension after its first 0: `(0, 5)` is `[]`, which
used to load as `(0,)`, in every format. Such an array is now written as `{"shape", "dtype"}`.
Empty arrays the lists do rebuild (`(0,)`, `(2, 0)`) are still written as lists.
"""

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError

FORMATS = ["json", "pickle", "msgpack", "yaml"]

STRUCTURED = np.dtype([("left", "<i8"), ("size", "<f8")])

ARRAYS = {
    "rows0_": np.empty((0, 5)),
    "cols0_": np.empty((2, 0)),
    "flat0_": np.empty((0,)),
    "cube0_": np.empty((0, 3, 2)),
    "middle0_": np.empty((2, 0, 3)),
    "float32_": np.empty((0, 4), dtype=np.float32),
    "int_": np.empty((0, 2), dtype=np.int64),
    "uint8_": np.empty((3, 0, 1), dtype=np.uint8),
    "object_": np.empty((0, 2), dtype=object),
    "str_": np.empty((0, 2), dtype="<U5"),
    "structured_": np.empty((0,), dtype=STRUCTURED),
    "structured2d_": np.empty((0, 2), dtype=STRUCTURED),
}

LIST_OF_ARRAYS = [
    np.empty((0, 3), dtype=np.float32),
    np.zeros((2, 2)),
    np.empty((0,), dtype=np.int64),
    np.empty((0, 1, 4)),
]


class EmptyArraysHolder(BaseEstimator):
    """A custom estimator whose fitted attributes are empty arrays."""

    def fit(self, X=None, y=None):
        for name, array in ARRAYS.items():
            setattr(self, name, array.copy())
        self.list_ = [a.copy() for a in LIST_OF_ARRAYS]
        # Typed dicts (string and non-string keys, nested) and a tuple.
        self.dict_ = {"a": np.empty((0, 5)), 1: [np.empty((0, 2), dtype=np.int32)]}
        self.tuple_ = (np.empty((0, 3)), 1)
        return self


def _serializer():
    return SklearnSerializer(custom_estimators={"EmptyArraysHolder": EmptyArraysHolder})


def _assert_same_array(restored, original, name):
    assert isinstance(restored, np.ndarray), name
    assert restored.shape == original.shape, name
    assert restored.dtype == original.dtype, name
    np.testing.assert_array_equal(restored, original)


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_arrays_keep_shape_and_dtype(fmt):
    if fmt in ("msgpack", "yaml"):
        pytest.importorskip(fmt)
    model = EmptyArraysHolder().fit()
    manager = SerializationManager(_serializer())
    loaded = manager.deserialize(
        manager.serialize(model, format_name=fmt), format_name=fmt
    )
    for name, original in ARRAYS.items():
        _assert_same_array(getattr(loaded, name), original, name)
    assert len(loaded.list_) == len(LIST_OF_ARRAYS)
    for i, (restored, original) in enumerate(zip(loaded.list_, LIST_OF_ARRAYS)):
        _assert_same_array(restored, original, f"list_[{i}]")
    _assert_same_array(loaded.dict_["a"], model.dict_["a"], "dict_['a']")
    _assert_same_array(loaded.dict_[1][0], model.dict_[1][0], "dict_[1][0]")
    _assert_same_array(loaded.tuple_[0], model.tuple_[0], "tuple_[0]")


def test_lists_still_written_when_they_keep_the_shape():
    # What openmodels 0.2.x reads: only arrays the lists can't rebuild get the new form.
    attributes = _serializer().serialize(EmptyArraysHolder().fit())["attributes"]
    assert attributes["flat0_"] == []
    assert attributes["cols0_"] == [[], []]
    assert attributes["rows0_"] == {"shape": [0, 5], "dtype": "float64"}
    assert attributes["middle0_"] == {"shape": [2, 0, 3], "dtype": "float64"}
    assert attributes["list_"][0] == {"shape": [0, 3], "dtype": "float32"}
    assert attributes["list_"][1] == [[0.0, 0.0], [0.0, 0.0]]


def _load_with_rows0(value):
    data = _serializer().serialize(EmptyArraysHolder().fit())
    data["attributes"]["rows0_"] = value
    return _serializer().deserialize(data)


@pytest.mark.parametrize(
    "value, match",
    [
        ({"shape": [0, 5]}, "expected the keys"),
        ({"shape": [0, 5], "dtype": "float64", "extra": 1}, "expected the keys"),
        ({"shape": [-1, 0], "dtype": "float64"}, "non-negative integers"),
        ({"shape": [0, 1.5], "dtype": "float64"}, "non-negative integers"),
        ({"shape": [0, True], "dtype": "float64"}, "non-negative integers"),
        ({"shape": [2, 3], "dtype": "float64"}, "at least one 0"),
        ({"shape": "0,5", "dtype": "float64"}, "non-negative integers"),
        ({"shape": [0] * 100, "dtype": "float64"}, "Invalid empty array"),
        ({"shape": [0, 5], "dtype": 7}, "isn't text"),
        ({"shape": [0, 5], "dtype": "not-a-dtype"}, "Invalid dtype"),
        ({"shape": [0, 5], "dtype": "[('a', __import__)]"}, "Invalid structured dtype"),
    ],
)
def test_invalid_empty_array_is_refused(value, match):
    with pytest.raises(DeserializationError, match=match):
        _load_with_rows0(value)


def test_handlers_that_rebuild_their_own_arrays_still_get_lists():
    # A TreePredictor's empty bitsets are (0, 8); its handler rebuilds them from lists.
    model = HistGradientBoostingRegressor(max_iter=2).fit(
        np.arange(20.0).reshape(10, 2), np.arange(10.0)
    )
    manager = SerializationManager(SklearnSerializer())
    for fmt in ("json", "pickle"):
        loaded = manager.deserialize(
            manager.serialize(model, format_name=fmt), format_name=fmt
        )
        predictor = loaded._predictors[0][0]
        assert predictor.raw_left_cat_bitsets.shape == (0, 8)


class BunchHolder(BaseEstimator):
    """A custom estimator with empty arrays inside a Bunch (typed under its own name)."""

    def fit(self, X=None, y=None):
        from sklearn.utils import Bunch

        self.bunch_ = Bunch(a=np.empty((0, 5)), b=np.empty((2, 0, 3), dtype=np.int32))
        return self


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_arrays_in_a_bunch_keep_shape(fmt):
    if fmt in ("msgpack", "yaml"):
        pytest.importorskip(fmt)
    model = BunchHolder().fit()
    manager = SerializationManager(
        SklearnSerializer(custom_estimators={"BunchHolder": BunchHolder})
    )
    loaded = manager.deserialize(
        manager.serialize(model, format_name=fmt), format_name=fmt
    )
    for key in ("a", "b"):
        _assert_same_array(loaded.bunch_[key], model.bunch_[key], f"bunch_[{key}]")
