"""How the shared load handlers react to malformed payloads.

A model file is untrusted, so every load handler rejects a malformed payload with a
`DeserializationError` that names the type and what's wrong (`require_fields`, `require_list`
in `openmodels.serializers.base`), never with whatever Python raises (`KeyError`,
`AttributeError`, ...). The few payloads that still load are recorded at the end.

Calls go through `SklearnSerializer`, which inherits every shared handler, so the tests keep
working wherever the handlers live. Scalar tags (`int`, `float32`, ...) are left out: they call
the type on the value, so their errors come from Python and NumPy, not from openmodels.
"""

import numpy as np
import pytest

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

# (tag, payload, start of the error message)
RAISES = [
    # --- Python types (SerializerMixin) ---
    ("slice", 5, "Invalid slice in the model file: expected a dict"),
    ("slice", [1, 2], "Invalid slice in the model file: expected a dict"),
    ("slice", {}, "Invalid slice in the model file: missing"),
    ("slice", {"a": 1}, "Invalid slice in the model file: missing"),
    ("set", 5, "Invalid set in the model file: expected a list"),
    ("set", [[1]], "Invalid set in the model file: unhashable element"),
    ("frozenset", [[1]], "Invalid frozenset in the model file: unhashable element"),
    ("frozenset", 5, "Invalid frozenset in the model file: expected a list"),
    ("tuple", 5, "Invalid tuple in the model file: expected a list"),
    ("type", 5, "Invalid type in the model file: expected a dict"),
    ("type", "int", "Invalid type in the model file: expected a dict"),
    ("type", {}, "Invalid type in the model file: missing ['type_name']"),
    ("function", 5, "Invalid function in the model file: expected a dict"),
    ("function", {}, "Invalid function in the model file: missing"),
    ("ufunc", {}, "Invalid function in the model file: missing"),
    ("builtin_function_or_method", {}, "Invalid function in the model file: missing"),
    ("method", {}, "Invalid function in the model file: missing"),
    # --- NumPy (NumpySerializerMixin) ---
    ("ndarray", {}, "Invalid empty array"),
    ("ndarray", {"a": 1}, "Invalid empty array"),
    ("dtype", 5, "Invalid dtype in the model file: expected text"),
    ("dtype", {"a": 1}, "Invalid dtype in the model file: expected text"),
    ("dtype", None, "Invalid dtype in the model file: expected text"),
    ("dtype", "notatype", "Invalid dtype 'notatype'"),
    ("RandomState", 5, ""),
    ("RandomState", {}, ""),
    ("Generator", 5, ""),
    ("Generator", {}, ""),
    ("_ArrayFunctionDispatcher", 5, "Invalid NumPy function in the model file"),
    ("_ArrayFunctionDispatcher", {}, "Invalid NumPy function in the model file"),
    # --- SciPy (ScipySerializerMixin) ---
    ("BSpline", 5, "Invalid BSpline in the model file: expected a dict"),
    ("BSpline", {"t": [0]}, "Invalid BSpline in the model file: missing ['c', 'k'"),
    (
        "BSpline",
        {"t": [0], "c": [1], "k": "x", "extrapolate": True},
        "Invalid BSpline in the model file:",
    ),
    ("csr_matrix", 5, "Invalid sparse matrix in the model file: expected a dict"),
    ("csr_matrix", {"data": [1]}, "Invalid sparse matrix in the model file: missing"),
    (
        "csr_matrix",
        {"data": [1], "indices": [5], "indptr": [0, 1], "shape": [1, 2]},
        # Then SciPy's own message: "indices must be < 2" ("column index values must be < 2" in
        # older SciPy).
        "Invalid sparse matrix in the model file: ",
    ),
    ("interp1d", 5, "Invalid interp1d in the model file: expected a dict"),
    ("interp1d", {"x": [0, 1]}, "Invalid interp1d in the model file: missing ['y'"),
    ("rv_continuous_frozen", 5, "Invalid distribution in the model file"),
    ("rv_continuous_frozen", {}, "Invalid distribution in the model file: missing"),
    (
        "rv_continuous_frozen",
        {"dist_name": "norm", "args": 5},
        "Invalid norm distribution in the model file",
    ),
    ("rv_discrete_frozen", {}, "Invalid distribution in the model file: missing"),
    # --- NumPy masked arrays ---
    ("MaskedArray", {"mask": []}, "Invalid MaskedArray in the model file: missing"),
    (
        "MaskedArray",
        {"shape": "x", "mask": [], "data": [], "dtype": "float64"},
        "Invalid MaskedArray in the model file: shape, mask and data must be lists",
    ),
    (
        "MaskedArray",
        {"shape": [3], "mask": [False], "data": [1.0], "dtype": "float64"},
        "Invalid MaskedArray in the model file: ",  # then NumPy's reshape message
    ),
    (
        "MaskedArray",
        {"shape": [2], "mask": [False, False], "data": [1, 2], "types": ["int"]},
        "Invalid MaskedArray in the model file: one type per element needed",
    ),
    (
        "MaskedArray",
        {"shape": [1], "mask": [False], "data": [1.0], "dtype": 5},
        "Invalid dtype in the model file: expected text",
    ),
    # --- Typed payloads with a malformed type entry ---
    ("partial", {"partial": {}, "types": {"dict": "x"}}, "Invalid functools.partial"),
    ("_Scorer", {"_Scorer": {}, "types": {"dict": "x"}}, "Invalid scorer"),
    (
        "cv_splitter",
        {
            "cv_splitter": {"class": "KFold", "params": {"n_splits": 1}},
            "types": {
                "dict": {"class": "str", "params": {"dict": {"n_splits": "int"}}}
            },
            "dtypes": None,
        },
        "Invalid params for KFold in the model file: ",  # then KFold's own message
    ),
    (
        "estimators_collection",
        {"shape": [3], "estimators": [None]},
        "Invalid array of estimators in the model file",
    ),
]


@pytest.mark.parametrize(
    "tag, payload, message",
    RAISES,
    ids=[f"{t}-{p!r}" for t, p, _ in RAISES],
)
def test_malformed_payload_raises(tag, payload, message):
    with pytest.raises(DeserializationError) as excinfo:
        SklearnSerializer().convert_from_serializable(payload, tag)
    # The exact class: pytest.raises alone would also accept a subclass.
    assert type(excinfo.value) is DeserializationError
    assert str(excinfo.value).startswith(message)


# Payloads that still load without an error.
@pytest.mark.parametrize("payload", [5, "x", None])
def test_ndarray_wraps_a_non_list_payload(payload):
    """A 0-d array is saved as its scalar (`tolist()`), so a scalar payload is valid."""
    result = SklearnSerializer().convert_from_serializable(payload, "ndarray")
    assert isinstance(result, np.ndarray) and result.shape == ()


def test_type_with_an_unknown_name_loads_as_float_with_a_warning():
    with pytest.warns(UserWarning, match="Unknown type"):
        loaded = SklearnSerializer().convert_from_serializable(
            {"type_name": "NoSuchType"}, "type"
        )
    assert loaded is float


def test_structured_dtype_round_trips():
    s = SklearnSerializer()
    dtype = np.dtype([("a", "<f4"), ("b", "<i8")])
    assert (
        s.convert_from_serializable(s.convert_to_serializable(dtype), "dtype") == dtype
    )
