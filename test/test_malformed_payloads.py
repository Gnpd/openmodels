"""How the shared load handlers react to malformed payloads today (characterization).

These tests record current behavior, good or bad, so that moving a handler to another module
can't change it unnoticed. Some handlers validate field by field and raise a clear
`DeserializationError`; others fail with whatever Python raises (`KeyError`, `AttributeError`,
`TypeError`); a few accept anything. `SerializationManager` wraps every exception in a
`DeserializationError`, but the message is the raw one.

When a `fix(serializers)` commit makes a handler reject bad input clearly, it updates the
expectation here on purpose. Any other change to this file during the refactor is a regression.

Calls go through `SklearnSerializer`, which inherits every shared handler, so the tests keep
working wherever the handlers live. Scalar tags (`int`, `float32`, ...) are left out: they call
the type on the value, so their errors come from Python and NumPy, not from openmodels.
"""

import numpy as np
import pytest

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

# (tag, payload, exception raised today)
RAISES = [
    # --- Python types (SerializerMixin) ---
    ("slice", 5, AttributeError),
    ("slice", [1, 2], AttributeError),
    ("set", 5, TypeError),
    ("frozenset", 5, TypeError),
    ("tuple", 5, TypeError),
    ("type", 5, AttributeError),
    ("type", "int", AttributeError),
    ("function", 5, AttributeError),
    ("function", {}, DeserializationError),
    ("ufunc", {}, DeserializationError),
    ("builtin_function_or_method", {}, DeserializationError),
    ("method", {}, DeserializationError),
    # --- NumPy (NumpySerializerMixin) ---
    ("ndarray", {}, DeserializationError),
    ("ndarray", {"a": 1}, DeserializationError),
    ("dtype", 5, TypeError),
    ("dtype", {"a": 1}, TypeError),
    ("RandomState", 5, DeserializationError),
    ("RandomState", {}, DeserializationError),
    ("Generator", 5, DeserializationError),
    ("Generator", {}, DeserializationError),
    ("_ArrayFunctionDispatcher", 5, AttributeError),
    ("_ArrayFunctionDispatcher", {}, DeserializationError),
    # --- SciPy (ScipySerializerMixin) ---
    ("BSpline", 5, TypeError),
    ("BSpline", {"t": [0]}, KeyError),
    ("csr_matrix", 5, AttributeError),
    ("csr_matrix", {"data": [1]}, KeyError),
    ("interp1d", 5, TypeError),
    ("interp1d", {"x": [0, 1]}, KeyError),
    ("rv_continuous_frozen", 5, AttributeError),
    ("rv_continuous_frozen", {}, DeserializationError),
    ("rv_discrete_frozen", {}, DeserializationError),
]


@pytest.mark.parametrize(
    "tag, payload, error",
    RAISES,
    ids=[f"{t}-{p!r}" for t, p, _ in RAISES],
)
def test_malformed_payload_raises(tag, payload, error):
    # The exact class: pytest.raises alone would also accept a subclass.
    with pytest.raises(Exception) as excinfo:
        SklearnSerializer().convert_from_serializable(payload, tag)
    assert type(excinfo.value) is error


# Malformed payloads that load without an error today.
def test_slice_accepts_any_dict():
    s = SklearnSerializer()
    assert s.convert_from_serializable({}, "slice") == slice(None)
    assert s.convert_from_serializable({"a": 1}, "slice") == slice(None)


def test_type_without_a_name_loads_as_float_with_a_warning():
    with pytest.warns(UserWarning, match="Unknown type"):
        assert SklearnSerializer().convert_from_serializable({}, "type") is float


@pytest.mark.parametrize("payload", [5, "x", None])
def test_ndarray_wraps_a_non_list_payload(payload):
    result = SklearnSerializer().convert_from_serializable(payload, "ndarray")
    assert isinstance(result, np.ndarray) and result.shape == ()


def test_dtype_of_none_or_empty_dict():
    s = SklearnSerializer()
    assert s.convert_from_serializable(None, "dtype") == np.dtype("float64")
    assert s.convert_from_serializable({}, "dtype").kind == "V"
