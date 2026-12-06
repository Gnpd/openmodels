"""NumPy types: arrays, scalars, dtypes, random generators and NumPy functions."""

import ast
import sys
import types
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers.base import SerializerMixin, require_fields
from openmodels.serializers.mixins.numpy_random import (
    _BIT_GENERATOR_STATE,
    _is_int,
    _read_state_field,
    _write_state_field,
)

# Type of NumPy's array functions (np.mean, np.std, np.linalg.norm, ...). NumPy 1.25 gave them
# their own type (_ArrayFunctionDispatcher); before, they're plain Python functions, which must
# not be caught by the array-function handler: they're saved like any other function.
_NUMPY_ARRAY_FUNCTION_TYPE = type(np.mean)
_HAS_ARRAY_FUNCTION_TYPE = _NUMPY_ARRAY_FUNCTION_TYPE is not types.FunctionType

# NumPy's integer and float scalar types by name (int8 ... uint64, float16 ... float64, ...),
# for scalar values, which are tagged with `type(value).__name__` and written as their
# `.item()`. Some names depend on the platform (np.longlong is "int64" on Windows and
# "longlong" on Linux), so the C names are added for files written elsewhere. np.bool_ values
# are tagged "bool_" (see NumpySerializerMixin._node_type), as NumPy 2 names it "bool".
_NUMPY_SCALAR_TYPES: Dict[str, type] = {
    t.__name__: t
    for t in (
        np.dtype(code).type
        for code in np.typecodes["AllInteger"] + np.typecodes["Float"]
    )
}
for _name in ("intc", "uintc", "longlong", "ulonglong", "longdouble"):
    _NUMPY_SCALAR_TYPES.setdefault(_name, getattr(np, _name))
_NUMPY_SCALAR_TYPES["bool_"] = np.bool_

# NumPy functions a model file may never name (see SerializerMixin._denied_function_modules):
# they read or write files, download, load libraries or compile and run code, and a file can
# choose their arguments. By module, and by object for the file functions NumPy exposes as
# "numpy" (np.save.__module__ is "numpy"). Names missing from the installed NumPy are skipped.
_DENIED_NUMPY_MODULES = (
    "numpy.ctypeslib",  # load_library loads any shared library
    "numpy.distutils",
    "numpy.f2py",
    "numpy.lib._datasource",
    "numpy.lib._format_impl",
    "numpy.lib._npyio_impl",
    "numpy.lib.format",
    "numpy.lib.npyio",
    "numpy.testing",  # builds and imports C extensions, runs subprocesses
)
_DENIED_NUMPY_FUNCTIONS = tuple(
    func
    for owner, name in [
        (np, "save"),
        (np, "savez"),
        (np, "savez_compressed"),
        (np, "savetxt"),
        (np, "load"),
        (np, "loadtxt"),
        (np, "genfromtxt"),
        (np, "fromfile"),
        (np, "fromregex"),
        (np, "recfromtxt"),
        (np, "recfromcsv"),
        (np.rec, "fromfile"),
        (np.ma.core, "fromfile"),
    ]
    for func in [getattr(owner, name, None)]
    if func is not None
)


class NumpySerializerMixin(SerializerMixin):
    # --- Functions (see SerializerMixin and _function_allowlist) ---
    def _allowed_function_roots(self) -> Set[str]:
        return super()._allowed_function_roots() | {"numpy"}

    def _function_module_candidates(self) -> Tuple[str, ...]:
        # numpy.random: before NumPy 1.25, np.random.rand and the other methods of its global
        # RandomState have no __module__.
        return ("numpy", "numpy.random") + super()._function_module_candidates()

    def _function_tags(self) -> Set[str]:
        return super()._function_tags() | {"ufunc", "_ArrayFunctionDispatcher"}

    def _denied_function_modules(self) -> Tuple[str, ...]:
        return super()._denied_function_modules() + _DENIED_NUMPY_MODULES

    def _denied_functions(self) -> Tuple[Any, ...]:
        return super()._denied_functions() + _DENIED_NUMPY_FUNCTIONS

    def _is_function_object(self, obj: Any) -> bool:
        # NumPy ufuncs, NumPy's own (np.log1p) and SciPy's (scipy.special.expit).
        return isinstance(obj, np.ufunc) or super()._is_function_object(obj)

    # --- Helpers ---
    def _node_type(self, item: Any) -> Any:
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        # Before any ndarray check: a masked array is an ndarray subclass.
        if isinstance(item, np.ma.MaskedArray):
            return "MaskedArray"
        if isinstance(item, np.dtype):
            # Normalize to a single stable tag: concrete np.dtype instances are actually
            # instances of numpy-internal per-dtype subclasses (Float64DType, Int64DType,
            # BoolDType, ...), so type(item).__name__ is not a stable/registrable tag.
            return "dtype"
        if isinstance(item, np.bool_):
            # NumPy 2 names the type "bool", the tag of Python's bool; NumPy 1 named it "bool_".
            return "bool_"
        return None

    def _get_nested_dtypes(self, item: Any) -> Any:
        if isinstance(item, np.ma.MaskedArray):
            return None  # records its own
        if isinstance(item, np.ndarray):
            return str(item.dtype)
        return super()._get_nested_dtypes(item)

    def _get_dtype(self, value: Any) -> Any:
        """
        The dtype entry of a numpy array, or of a non-empty list/tuple ("" when there's no
        hint). A list of arrays gets one dtype per element (see `_get_element_dtypes`).
        """
        if isinstance(value, np.ndarray):
            return str(value.dtype)  # Get the actual numpy dtype
        elif isinstance(value, (list, tuple)) and value:
            # If it's a list/tuple that will become an ndarray, check its elements
            first_elem = value[0]
            if isinstance(first_elem, np.ndarray):
                return self._get_element_dtypes(value)
            if isinstance(first_elem, (int, np.integer)):
                return "int32"  # Use int32 for integer lists
            elif isinstance(first_elem, (float, np.floating)):
                return "float64"  # Use float64 for float lists
            return ""
        return super()._get_dtype(value)

    def _plain_key(self, key: Any) -> Any:
        if isinstance(key, (np.integer, np.floating, np.bool_)):
            return key.item()
        return super()._plain_key(key)

    def _numeric_key_kind(self, key_type: str) -> Optional[str]:
        scalar_type = _NUMPY_SCALAR_TYPES.get(key_type)
        if scalar_type is not None and issubclass(scalar_type, np.integer):
            return "int"
        if scalar_type is not None and issubclass(scalar_type, np.floating):
            return "float"
        return super()._numeric_key_kind(key_type)

    def _resolve_type_name(self, name: Any) -> Optional[type]:
        """
        After Python's builtins, a NumPy scalar type (e.g. a `dtype=np.int64` param). Only
        canonical NumPy names (`np.dtype(name).type.__name__ == name`) are accepted, since
        that's all the writer produces; aliases like "f8" and structured specs like "i4,f8"
        are not. `np.dtype` only parses the name - nothing is imported or called. NumPy's
        abstract scalar types (`np.number`, `np.integer`, ...), which aren't dtypes, are
        resolved as `np.<name>` when that is an `np.generic` subclass with that exact name.
        """
        resolved = super()._resolve_type_name(name)
        if resolved is not None:
            return resolved
        try:
            numpy_type = np.dtype(name).type
        except (TypeError, ValueError):
            numpy_type = None
        if (
            numpy_type is not None
            and numpy_type is not np.void
            and numpy_type.__name__ == name
        ):
            return numpy_type
        abstract_type = (
            getattr(np, name, None)
            if isinstance(name, str) and not name.startswith("_")
            else None
        )
        if (
            isinstance(abstract_type, type)
            and issubclass(abstract_type, np.generic)
            and abstract_type is not np.void
            and abstract_type.__name__ == name
        ):
            return abstract_type
        return None

    def _get_element_dtypes(self, value: Any) -> Any:
        """
        One dtype per element of a list of arrays (e.g. MLP's `coefs_`), None for non-array
        elements, so a float32 model isn't widened to float64 on load. Written only when an
        array's values alone would rebuild it with another dtype (float32, int8, uint*, ...);
        otherwise "", as before, because openmodels 0.2.2 can't read a dtype list. Arrays of
        other kinds (object, strings) are rebuilt from their values, as before.
        """

        def inferred(array: np.ndarray) -> np.dtype:
            # What np.array() makes of the array's values: float64 for floats, the default
            # int for ints, bool for bools.
            return (
                np.array(array.ravel()[:1].tolist()).dtype
                if array.size
                else np.dtype(float)
            )

        if not any(
            isinstance(v, np.ndarray)
            and v.dtype.kind in "biuf"
            and v.dtype != inferred(v)
            for v in value
        ):
            return ""
        return [str(v.dtype) if isinstance(v, np.ndarray) else None for v in value]

    # --- NumPy specific serializers/deserializers ---
    def _serialize_ndarray(self, value: np.ndarray):
        """Any ndarray; a masked array keeps its mask (see `_serialize_masked_array`)."""
        if isinstance(value, np.ma.MaskedArray):
            return self._serialize_masked_array(value)
        return self.convert_to_serializable(value.tolist())

    def _serialize_masked_array(self, value: np.ma.MaskedArray) -> Dict[str, Any]:
        """
        A masked array (a search's cv_results_["param_*"] columns): data, mask, shape and
        dtype. Masked slots are written as the array's fill value, or None for object arrays,
        whose elements (strings, None, dicts, estimators, ...) are typed one by one.
        """
        mask = np.ma.getmaskarray(value).ravel()
        serialized: Dict[str, Any] = {
            "mask": mask.tolist(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        if value.dtype == np.dtype("O"):
            items = [
                None if masked else item
                for item, masked in zip(value.data.ravel().tolist(), mask)
            ]
            serialized["data"] = self.convert_to_serializable(items)
            serialized["types"] = [
                self._get_nested_types(item, in_dict=True) for item in items
            ]
        else:
            serialized["data"] = self.convert_to_serializable(value.filled().ravel())
        return serialized

    def _deserialize_masked_array(self, data: Dict[str, Any]) -> np.ma.MaskedArray:
        fields = ("shape", "mask", "data") + (() if "types" in data else ("dtype",))
        data = require_fields(data, "MaskedArray", fields)
        shape, mask_list, items_in = data["shape"], data["mask"], data["data"]
        if not (
            isinstance(shape, list)
            and all(isinstance(n, int) and not isinstance(n, bool) for n in shape)
            and isinstance(mask_list, list)
            and isinstance(items_in, list)
        ):
            raise DeserializationError(
                "Invalid MaskedArray in the model file: shape, mask and data must be lists"
            )
        try:
            mask = np.array(mask_list, dtype=bool).reshape(shape)
            values: np.ndarray
            if "types" in data:
                types = data["types"]
                if not isinstance(types, list) or len(types) != len(items_in):
                    raise DeserializationError(
                        "Invalid MaskedArray in the model file: one type per element needed"
                    )
                items = [
                    self.convert_from_serializable(item, item_type)
                    for item, item_type in zip(items_in, types)
                ]
                # Filled one by one: np.array would turn list or tuple elements into
                # dimensions.
                values = np.empty(len(items), dtype=object)
                for i, item in enumerate(items):
                    values[i] = item
            else:
                values = np.array(
                    items_in, dtype=self._deserialize_dtype(data["dtype"])
                )
            return np.ma.MaskedArray(values.reshape(shape), mask=mask)
        except DeserializationError:
            raise
        except (TypeError, ValueError) as e:
            # Lengths that don't fit the shape, or values that don't fit the dtype.
            raise DeserializationError(
                f"Invalid MaskedArray in the model file: {e}"
            ) from e

    @staticmethod
    def _empty_ndarray_form(value: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        `{"shape", "dtype"}` for an empty array its nested lists can't rebuild: they lose
        every dimension after the first 0, so (0, 5) is [], which loads as (0,). None for
        any other array, including the empty ones the lists do rebuild, (0,) or (2, 0).

        Only written where the reader decodes the value by its `ndarray` tag, which the
        serializer decides (`SklearnSerializer._keep_empty_array_shapes`); handlers that rebuild their own
        arrays (Tree, TreePredictor, ...) keep getting lists.
        """
        if value.size == 0 and np.shape(value.tolist()) != value.shape:
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        return None

    @staticmethod
    def _parse_dtype(text: str) -> np.dtype:
        """
        A dtype from its `str(dtype)`. A structured dtype (e.g. HDBSCAN's
        `_single_linkage_tree_`) is written as a list of `(name, type)` tuples, which is a
        plain literal: it's parsed with `ast.literal_eval`, never `eval`.
        """
        structured = text.startswith("[")
        try:
            return np.dtype(ast.literal_eval(text) if structured else text)
        except (ValueError, TypeError, SyntaxError) as e:
            kind = "structured dtype" if structured else "dtype"
            raise DeserializationError(f"Invalid {kind} {text!r}: {e}") from e

    def _deserialize_dtype(self, value: Any) -> np.dtype:
        """A dtype saved as its `str(dtype)`: a plain one ("float32") or a structured one."""
        if not isinstance(value, str):
            raise DeserializationError(
                f"Invalid dtype in the model file: expected text, got {type(value).__name__}"
            )
        return self._parse_dtype(value)

    def _deserialize_empty_ndarray(self, value: dict) -> np.ndarray:
        """Inverse of the `{"shape", "dtype"}` form `_serialize_ndarray` writes for an empty
        array whose nested lists can't keep its shape."""
        if set(value) != {"shape", "dtype"}:
            raise DeserializationError(
                f"Invalid empty array in the model file: expected the keys "
                f"['dtype', 'shape'], got {sorted(map(str, value))}"
            )
        shape, dtype = value["shape"], value["dtype"]
        if (
            not isinstance(shape, (list, tuple))
            or not all(_is_int(n) and n >= 0 for n in shape)
            or 0 not in shape
        ):
            raise DeserializationError(
                f"Invalid empty array in the model file: shape {shape!r} must be a list of "
                "non-negative integers with at least one 0"
            )
        if not isinstance(dtype, str):
            raise DeserializationError(
                f"Invalid empty array in the model file: dtype {dtype!r} isn't text"
            )
        parsed = self._parse_dtype(dtype)
        try:
            return np.empty(tuple(int(n) for n in shape), dtype=parsed)
        except (ValueError, TypeError, OverflowError) as e:
            # More dimensions than NumPy supports, or a dimension wider than intp.
            raise DeserializationError(
                f"Invalid empty array in the model file: shape {shape!r}: {e}"
            ) from e

    def _deserialize_ndarray(self, value, value_dtype=None):
        """
        Rebuild an array from its nested lists and the `str(dtype)` written next to it, or an
        empty array from its `{"shape", "dtype"}`. A structured array's rows go back to
        tuples, as NumPy requires for records. Only 1-D structured arrays are supported, which
        is what scikit-learn stores.
        """
        if isinstance(value, dict):
            return self._deserialize_empty_ndarray(value)
        if value_dtype and value_dtype.startswith("["):
            dtype = self._parse_dtype(value_dtype)
            return np.array([tuple(row) for row in value], dtype=dtype)
        return np.array(value, dtype=(value_dtype or None))

    def _serialize_generic(self, value: np.generic):
        return value.item()

    def _deserialize_randomstate(self, value):
        """
        A RandomState is saved as its `get_state()` tuple: ("MT19937", key, pos, has_gauss,
        cached_gaussian). Each field is checked before `set_state`, which doesn't check `pos`
        (see `_BIT_GENERATOR_STATE`).
        """
        if not isinstance(value, (list, tuple)) or len(value) != 5:
            raise DeserializationError(
                "Invalid RandomState in the model file: expected 5 fields"
            )
        name, key, pos, has_gauss, gauss = value
        if name != "MT19937":
            raise DeserializationError(
                f"Invalid RandomState in the model file: bit generator {name!r}"
            )
        mt = _read_state_field(
            {"key": key, "pos": pos},
            _BIT_GENERATOR_STATE["MT19937"]["state"],
            "RandomState",
        )
        has_gauss = _read_state_field(has_gauss, ("int", 0, 1), "RandomState.has_gauss")
        if not isinstance(gauss, (int, float)) or isinstance(gauss, bool):
            raise DeserializationError(
                "Invalid RandomState in the model file: cached gaussian isn't a number"
            )
        rs = np.random.RandomState()
        rs.set_state((name, mt["key"], mt["pos"], has_gauss, float(gauss)))
        return rs

    def _serialize_generator(self, value: np.random.Generator) -> Dict[str, Any]:
        """
        A `np.random.Generator` as its bit generator's class name and state, field by field
        (`_BIT_GENERATOR_STATE`). Only NumPy's own bit generators are supported.
        """
        bit_generator = value.bit_generator
        name = type(bit_generator).__name__
        spec = _BIT_GENERATOR_STATE.get(name)
        if spec is None or type(bit_generator) is not getattr(np.random, name, None):
            raise SerializationError(
                f"Can't serialize a Generator using {type(bit_generator).__qualname__}: only "
                f"NumPy's {', '.join(sorted(_BIT_GENERATOR_STATE))} are supported"
            )
        state = bit_generator.state
        return {
            "bit_generator": name,
            "state": {
                key: _write_state_field(state[key], sub) for key, sub in spec.items()
            },
        }

    def _deserialize_generator(self, value: Any) -> np.random.Generator:
        """
        Inverse of `_serialize_generator`. The bit generator's name must be one of NumPy's
        (looked up on the already-imported `numpy.random`), and every state field is checked
        before NumPy sets it.
        """
        name = value.get("bit_generator") if isinstance(value, dict) else None
        spec = _BIT_GENERATOR_STATE.get(name) if isinstance(name, str) else None
        if spec is None or not isinstance(name, str):
            raise DeserializationError(
                f"Unknown random bit generator {name!r} in the model file"
            )
        state = _read_state_field(value.get("state"), spec, name)
        bit_generator = getattr(np.random, name)(0)
        try:
            bit_generator.state = {"bit_generator": name, **state}
        except (TypeError, ValueError, OverflowError) as e:
            raise DeserializationError(
                f"Invalid {name} state in the model file: {e}"
            ) from e
        return np.random.Generator(bit_generator)

    def _serialize_numpy_function(self, value):
        # NumPy array functions (np.std, np.linalg.norm, ...). The module is recorded because
        # the name alone can't find submodule functions (and np.fft is a module, not np.fft.fft).
        name = getattr(value, "__name__", None)
        if not isinstance(name, str):
            raise SerializationError(
                f"Can't serialize NumPy function {value!r}: no name"
            )
        self._refuse_denied_at_save(value)
        return {"numpy_function": name, "module": value.__module__}

    def _deserialize_numpy_function(self, value):
        """
        Resolve a NumPy array function by name, from its recorded module (`"numpy"` for files
        written before the module was recorded). Only already-imported `numpy` modules are
        searched (nothing is imported), private names are refused, and the result must be a
        NumPy array function, which rules out modules (e.g. `np.fft`), classes and the like.
        """
        name = require_fields(value, "NumPy function", ("numpy_function",))[
            "numpy_function"
        ]
        module_name = value.get("module", "numpy")
        obj = None
        if (
            isinstance(name, str)
            and not name.startswith("_")
            and isinstance(module_name, str)
            and module_name.split(".")[0] == "numpy"
        ):
            obj = getattr(sys.modules.get(module_name), name, None)
        if not isinstance(obj, _NUMPY_ARRAY_FUNCTION_TYPE):
            raise DeserializationError(
                f"Unknown NumPy function '{module_name}.{name}' in the model file"
            )
        if self._is_denied_function(obj, getattr(obj, "__module__", None)):
            raise DeserializationError(
                f"function '{module_name}.{name}' is never loaded from a model file: it "
                f"reads or writes files, downloads or runs code, with arguments the file "
                f"could choose"
            )
        return obj

    # --- Handlers ---
    def _get_serializer_handlers(self):
        return [
            (np.ndarray, self._serialize_ndarray),
            (np.generic, self._serialize_generic),
            (np.dtype, str),
            (
                np.random.RandomState,
                lambda v: [self.convert_to_serializable(x) for x in v.get_state()],
            ),
            (np.random.Generator, self._serialize_generator),
            *(
                [(_NUMPY_ARRAY_FUNCTION_TYPE, self._serialize_numpy_function)]
                if _HAS_ARRAY_FUNCTION_TYPE
                else []
            ),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("ndarray", self._deserialize_ndarray),
            ("generic", lambda v: np.array(v).item()),
            *_NUMPY_SCALAR_TYPES.items(),
            ("dtype", self._deserialize_dtype),
            # A dtype's class name, its tag before "dtype" (pre-0.1.0 files only).
            ("Float64DType", np.dtype),
            ("RandomState", self._deserialize_randomstate),
            ("Generator", self._deserialize_generator),
            ("_ArrayFunctionDispatcher", self._deserialize_numpy_function),
            ("MaskedArray", self._deserialize_masked_array),
            # NumPy ufuncs (np.log1p, scipy.special.expit) are tagged "ufunc" and loaded
            # by name under the function allowlist.
            ("ufunc", self._deserialize_function),
        ] + super()._get_deserializer_handlers()
