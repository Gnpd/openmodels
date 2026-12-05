"""
Mixins for extensible serialization of Python, NumPy, and SciPy objects.

This module provides a flexible mixin-based architecture for converting complex objects
(such as slices, types, NumPy arrays, and SciPy structures) into JSON-serializable formats.
Each mixin implements handlers for specific types, allowing easy extension and modular
support for new serialization targets.
"""

import ast
import importlib
import inspect
import sys
import warnings
from collections import UserList
from types import ModuleType

import numpy as np
import scipy.sparse as sp  # type: ignore
from scipy.sparse import csr_matrix, csr_array  # type: ignore
from scipy.interpolate import interp1d, BSpline  # type: ignore
from scipy.stats._distn_infrastructure import rv_frozen  # type: ignore
import scipy.stats  # type: ignore

from typing import Any, Optional, Callable, Dict, List, Set, Union

from openmodels.exceptions import DeserializationError, SerializationError

# SciPy sparse formats, each with a *_matrix and a *_array class.
_SPARSE_FORMATS = ("csr", "csc", "coo", "lil", "bsr", "dia", "dok")
_SPARSE_MATRIX_TYPES = tuple(getattr(sp, f"{f}_matrix") for f in _SPARSE_FORMATS)
_SPARSE_ARRAY_TYPES = tuple(getattr(sp, f"{f}_array") for f in _SPARSE_FORMATS)
_SPARSE_TYPES = _SPARSE_MATRIX_TYPES + _SPARSE_ARRAY_TYPES

# Top-level packages whose (already-imported) functions a model file may reference, e.g. a
# ufunc such as numpy.log1p. A serializer adds its own framework's package (SklearnSerializer
# adds "sklearn", for score functions such as sklearn.feature_selection.chi2) by overriding
# `_allowed_function_roots`.
DEFAULT_FUNCTION_ROOTS = frozenset({"numpy", "scipy"})

# Type of NumPy's array functions (np.mean, np.std, np.linalg.norm, ...).
_NUMPY_ARRAY_FUNCTION_TYPE = type(np.mean)

# Modules searched for a function that doesn't record its own `__module__` (SciPy's ufuncs,
# e.g. scipy.special.expit). Only already-imported modules are searched.
_FUNCTION_MODULE_CANDIDATES = ("numpy", "scipy.special")


def _find_function_module(func: Any) -> Optional[str]:
    """Name of the module (among `_FUNCTION_MODULE_CANDIDATES`) that exposes `func` under its
    own `__name__`, or None."""
    name = getattr(func, "__name__", None)
    if not isinstance(name, str):
        return None
    for module_name in _FUNCTION_MODULE_CANDIDATES:
        if getattr(sys.modules.get(module_name), name, None) is func:
            return module_name
    return None


# Keys of a saved slice (see SerializerMixin._serialize_slice).
_SLICE_KEYS = frozenset({"start", "stop", "step"})

# Keys of a saved frozen SciPy distribution (see ScipySerializerMixin._serialize_scipy_dist).
_SCIPY_DIST_KEYS = frozenset({"dist_name", "args", "kwargs"})

# Python builtin types a type-valued param (e.g. `dtype=float`) may name; NumPy scalar types
# are resolved separately (see SerializerMixin._deserialize_type).
_BUILTIN_TYPES: Dict[str, type] = {
    t.__name__: t
    for t in (int, float, bool, str, bytes, complex, tuple, list, dict, object)
}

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


def _key_to_text(key: Any) -> str:
    """
    A dict key as the text JSON requires for object keys: strings unchanged; ints, floats,
    bools, None and NumPy scalars as `str()`. Their type is recorded in the dict's type entry
    ("key_types") and restored by `SerializerMixin._text_to_key`. Dicts in values written
    without a type entry (kernels, Birch nodes, tree predictors, ...) only ever have string
    keys. Other keys (tuples, ...) can't be written.
    """
    if isinstance(key, str):
        return key
    if isinstance(key, (np.integer, np.floating, np.bool_)):
        key = key.item()
    if key is None or isinstance(key, (int, float)):  # bool is an int
        return str(key)
    raise SerializationError(
        f"Can't serialize dict key {key!r} of type {type(key).__name__}: only str, int, "
        f"float, bool and None keys are supported"
    )


def _set_items(value: Union[set, frozenset]) -> List[Any]:
    """A set's elements in the order they're written: sorted, so the same set always gives
    the same file, or sorted by repr when the elements can't be compared (e.g. 1 and "x").
    The element types (SerializerMixin._get_set_types) use this same order."""
    try:
        return sorted(value)
    except TypeError:
        return sorted(value, key=repr)


# Type tags whose saved values every format gives back unchanged: a dict whose values all have
# one of these (or are lists of them) needs no per-key types and keeps the "dict" tag.
_PLAIN_TYPES = frozenset({"str", "int", "float", "bool", "NoneType"})


def _is_plain_type(tag: Any) -> bool:
    if isinstance(tag, str):
        return tag in _PLAIN_TYPES
    if isinstance(tag, list):
        return all(_is_plain_type(t) for t in tag)
    return False


class UnsupportedValueError(SerializationError):
    """A value no handler serializes. `SklearnSerializer` re-raises it as a
    `SerializationError` naming the estimator param or attribute that holds it."""

    def __init__(self, value: Any):
        self.type_name = f"{type(value).__module__}.{type(value).__qualname__}"
        super().__init__(
            f"Can't serialize a {self.type_name} object: no handler for this type"
        )


class SerializerMixin:
    """
    Base mixin providing recursive serialization and native Python object
    serialization with a dispatch mechanism. Other mixins only need to implement
    `_get_handlers()` and serialization helpers.
    """

    def convert_to_serializable(self, value):
        """Recursively convert values into JSON-serializable types."""
        # First check custom handlers
        for typ, handler in self._handler_tables()[0]:
            if isinstance(value, typ):
                return handler(value)

        # Recursive case: dict, list, tuple
        if isinstance(value, dict):
            # Keys are written as text, as JSON requires; a non-string key's type is recorded
            # in the dict's type entry ("key_types", see SerializerMixin._get_dict_types).
            serialized = {
                _key_to_text(k): self.convert_to_serializable(v)
                for k, v in value.items()
            }
            if len(serialized) != len(value):
                raise SerializationError(
                    f"Can't serialize a dict whose keys have the same text "
                    f"(e.g. 1 and '1'): {list(value)!r}"
                )
            return serialized

        if isinstance(value, (list, tuple)):
            return [self.convert_to_serializable(v) for v in value]

        # A UserList isn't a list subclass; it's saved, and loads, as its plain list. E.g.
        # scikit-learn 1.6's ColumnTransformer keeps its remainder columns in one that warns
        # when indexed, so its `.data` is read directly.
        if isinstance(value, UserList):
            return self.convert_to_serializable(value.data)

        # What every format writes natively. Anything else has no handler: refused here, so
        # pickle doesn't store the object silently, nor JSON/msgpack/YAML fail with a raw
        # TypeError.
        if value is None or isinstance(value, (str, int, float)):  # bool is an int
            return value
        raise UnsupportedValueError(value)

    def convert_from_serializable(
        self, value: Any, value_type: Any = "none", value_dtype: Optional[str] = None
    ) -> Any:

        # Type maps hold tuples for tuple values (e.g. a Pipeline step's ("str", "<Class>"))
        # when the dict stays in memory or goes through pickle; JSON-like formats have already
        # turned them into lists. Both describe the same nested structure.
        if isinstance(value_type, (list, tuple)) and isinstance(value, (list, tuple)):
            # A list inside a typed dict has one dtype per element (see the "dict" case below).
            value_dtypes = (
                value_dtype
                if isinstance(value_dtype, list)
                else [value_dtype] * len(value)
            )
            return [
                self.convert_from_serializable(v, t, d)
                for v, t, d in zip(value, value_type, value_dtypes)
            ]

        # Typed containers, written for dicts whose values or keys need restoring: {"dict":
        # {key: type}} (plus "key_types" for non-string keys) with a dtype dict mirroring it,
        # and {"tuple": [types]} for a tuple inside one.
        if isinstance(value_type, dict):
            if (
                isinstance(value_type.get("dict"), dict)
                and set(value_type) <= {"dict", "key_types"}
                and isinstance(value, dict)
            ):
                return self._deserialize_typed_dict(
                    value,
                    value_type["dict"],
                    value_dtype,
                    value_type.get("key_types"),
                )
            if (
                len(value_type) == 1
                and isinstance(value_type.get("tuple"), list)
                and isinstance(value, list)
            ):
                return tuple(
                    self.convert_from_serializable(
                        value, value_type["tuple"], value_dtype
                    )
                )
            # A set whose elements need restoring (NumPy scalars, tuples, ...): {"set": [types]}
            # or {"frozenset": [types]}, in the order `_set_items` wrote the elements.
            set_kind = next(iter(value_type)) if len(value_type) == 1 else None
            if (
                set_kind in ("set", "frozenset")
                and isinstance(value_type[set_kind], list)
                and isinstance(value, list)
            ):
                items = self.convert_from_serializable(
                    value, value_type[set_kind], value_dtype
                )
                return set(items) if set_kind == "set" else frozenset(items)

        if isinstance(value_type, str):
            handler = self._handler_tables()[1].get(value_type)
            if handler is not None:
                if value_type == "ndarray":
                    return handler(value, value_dtype)
                return handler(value)

        return value

    # --- Python-native specific serializers/deserializers ---
    def _serialize_slice(self, value: slice):
        return {"start": value.start, "stop": value.stop, "step": value.step}

    def _deserialize_slice(self, value):
        # slice() takes positional arguments only.
        return slice(value.get("start"), value.get("stop"), value.get("step"))

    def _serialize_set(self, value: Union[set, frozenset]) -> List[Any]:
        """A set or frozenset as a list (JSON and MessagePack have no set type), in
        `_set_items` order. Its type entry says which it was."""
        return [self.convert_to_serializable(v) for v in _set_items(value)]

    def _deserialize_set(self, value: Any) -> set:
        # A list, or a native set in YAML files written before sets were saved as lists.
        return set(value)

    def _deserialize_frozenset(self, value: Any) -> frozenset:
        return frozenset(value)

    def _serialize_type(self, value: type):
        return {"type_name": value.__name__}

    def _deserialize_type(self, value):
        """
        Resolve a type written by `_serialize_type` (its `__name__`, e.g. a `dtype=np.int64`
        param) back to the type: a Python builtin from `_BUILTIN_TYPES`, else a NumPy scalar
        type. Only canonical NumPy names (`np.dtype(name).type.__name__ == name`) are
        accepted, since that's all the writer produces; aliases like "f8" and structured specs
        like "i4,f8" are not. `np.dtype` only parses the name - nothing is imported or called.
        NumPy's abstract scalar types (`np.number`, `np.integer`, ...), which aren't dtypes, are
        resolved as `np.<name>` when that is an `np.generic` subclass with that exact name.
        An unknown name falls back to `float`, as before, but with a warning.
        """
        name = value.get("type_name")
        if name in _BUILTIN_TYPES:
            return _BUILTIN_TYPES[name]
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
        warnings.warn(
            f"Unknown type '{name}' in the model file; loading it as float. The loaded "
            f"model may behave differently from the original.",
            UserWarning,
        )
        return float

    def _serialize_function(self, func: Callable) -> Dict[str, str]:
        """Serialize a Python function by its module and name."""
        name = getattr(func, "__name__", None)
        module = getattr(func, "__module__", None) or _find_function_module(func)
        if not isinstance(name, str) or module is None:
            raise SerializationError(
                f"Can't serialize callable {func!r}: it has no importable module and name"
            )
        # A bound method can only be saved by name when its module exposes that very method
        # (np.random.rand is the global RandomState's); otherwise the object it's bound to,
        # e.g. a fitted scaler's fit_transform, would be lost.
        if (
            inspect.ismethod(func)
            and getattr(sys.modules.get(module), name, None) is not func
        ):
            raise SerializationError(
                f"Can't serialize bound method {func!r}: only functions a module exposes by "
                f"name can be saved, not methods of an object"
            )
        return {"module": module, "name": name}

    def _allowed_function_roots(self) -> Set[str]:
        """Top-level packages whose already-imported modules may provide deserialized
        functions. Subclasses extend this (e.g. with the packages of registered estimators).
        """
        return set(DEFAULT_FUNCTION_ROOTS)

    def _is_trusted_function_module(self, module_name: str) -> bool:
        """Whether the user explicitly trusted this module, allowing it to be imported.
        Nothing is trusted by default."""
        return False

    def _deserialize_function(self, data: Dict[str, str]) -> Callable:
        """
        Deserialize a Python function from its module and name.

        The file names the module, so it is untrusted: the function is only looked up in a
        module that is already imported and belongs to an allowed top-level package
        (`_allowed_function_roots`), and only modules the user explicitly trusted
        (`_is_trusted_function_module`) may be imported. Importing an arbitrary module would
        run its import-time side effects. Private names, ``__main__`` modules and anything
        that isn't a plain function, builtin, NumPy ufunc or a bound method the module exposes
        by name (np.random.rand) are refused.

        The function's own module (its ``__module__``) must be allowed the same way, since
        allowed modules re-export functions from elsewhere: sklearn.datasets._base.makedirs
        is os.makedirs, and sklearn.utils._testing.check_output is subprocess.check_output.
        """
        module_name, name = data.get("module"), data.get("name")
        obj = None
        if (
            isinstance(module_name, str)
            and isinstance(name, str)
            and not name.startswith("_")
            and "__main__" not in module_name.split(".")
        ):
            module: Optional[ModuleType] = None
            if self._is_trusted_function_module(module_name):
                module = importlib.import_module(module_name)
            elif module_name.split(".")[0] in self._allowed_function_roots():
                module = sys.modules.get(module_name)
            obj = getattr(module, name, None) if module is not None else None
        if not (
            inspect.isfunction(obj)
            or inspect.isbuiltin(obj)
            or isinstance(obj, np.ufunc)
            or inspect.ismethod(obj)
        ):
            raise DeserializationError(
                f"function '{module_name}.{name}' is not allowed; pass "
                f"trusted_function_modules=[...] to permit it"
            )
        own_module = getattr(obj, "__module__", None) or _find_function_module(obj)
        if not (
            isinstance(own_module, str)
            and "__main__" not in own_module.split(".")
            and (
                self._is_trusted_function_module(own_module)
                or own_module.split(".")[0] in self._allowed_function_roots()
            )
        ):
            raise DeserializationError(
                f"function '{module_name}.{name}' is defined in '{own_module}', which is "
                f"not allowed; pass trusted_function_modules=[...] to permit it"
            )
        return obj

    # --- Type maps (save side; the load side is _deserialize_typed_dict and the handlers) ---
    def _node_type(self, item: Any) -> Any:
        """
        Hook: the type tag of a value a mixin knows (e.g. "MaskedArray", "csr_matrix", an
        estimator's class name), or None to let `_get_nested_types` tag it as a container or
        by its type name. An override checks its own types after `super()._node_type(item)`
        returns None, so lower layers' tags come first.
        """
        return None

    def _typed_dict_tag(self, item: dict) -> Optional[str]:
        """
        Hook: the tag of a dict subclass that is always saved typed and comes back as that
        class (e.g. "Bunch"), so `_get_dict_types` writes {tag: {key: type}}; None otherwise.
        """
        return None

    def _get_dtype(self, value: Any) -> Any:
        """Hook: the dtype hint of a top-level value; "" (none). NumPy adds array dtypes."""
        return ""

    def _get_nested_types(self, item: Any, in_dict: bool = False) -> Any:
        """
        Recursively determine the type of elements within nested lists and dicts.

        Parameters
        ----------
        item : Any
            The item to inspect for nested types.
        in_dict : bool
            Whether `item` sits inside a typed dict, where a tuple is typed {"tuple": [...]}
            so it comes back as a tuple. Elsewhere a tuple is typed as a tuple of its
            elements' types, which formats save as a list, as before v4.

        Returns
        -------
        Any
            A nested list representing the types of elements in the input item.

        Examples
        ---------

        [1, [1, 2, [1, 2, 3]], 2] -> ['int',['int','int','ndarray'],'int']
        {"a": np.zeros(2), "b": (1, 2)} -> {"dict": {"a": "ndarray", "b": {"tuple": ["int", "int"]}}}
        {"a": 1, "b": [1.0, 2.0]} -> "dict"

        """
        # Before the container checks: the mixins' own types (a dok_matrix is a dict subclass,
        # a list of estimators is a collection, ...).
        tag = self._node_type(item)
        if tag is not None:
            return tag

        if isinstance(item, dict):
            return self._get_dict_types(item)

        if isinstance(item, (set, frozenset)):
            return self._get_set_types(item)

        # Handle tuples explicitly
        if isinstance(item, tuple):
            if in_dict:
                return {"tuple": [self._get_nested_types(s, True) for s in item]}
            return tuple(self._get_nested_types(subitem) for subitem in item)

        # Handle lists; a UserList is saved as its plain list (see convert_to_serializable).
        if isinstance(item, UserList):
            item = item.data
        if isinstance(item, list):
            return [self._get_nested_types(subitem, in_dict) for subitem in item]

        # Return the type name if it's not a list or it's an empty list
        return type(item).__name__

    def _get_set_types(self, item: Union[set, frozenset]) -> Any:
        """Type of a set, saved as a list in `_set_items` order: "set"/"frozenset" when its
        elements are plain JSON values, else {"set": [element types]} so they're restored.
        """
        kind = "frozenset" if isinstance(item, frozenset) else "set"
        element_types = [self._get_nested_types(e, True) for e in _set_items(item)]
        if all(_is_plain_type(t) for t in element_types):
            return kind
        return {kind: element_types}

    def _get_dict_types(self, item: dict) -> Any:
        """
        Type of a dict: {"dict": {key: type}} when a value needs restoring on load, plus
        {"key_types": {key: type}} for its non-string keys, which are saved as text (see
        `_key_to_text`); "dict" when every key is a string and every value plain JSON. A dict
        subclass with a `_typed_dict_tag` (a Bunch) is always typed {tag: {...}}, so it comes
        back as that class.
        """
        value_types = {
            _key_to_text(key): self._get_nested_types(value, in_dict=True)
            for key, value in item.items()
        }
        key_types = {
            _key_to_text(key): self._get_nested_types(key)
            for key in item
            if not isinstance(key, str)
        }
        tag = self._typed_dict_tag(item)
        if tag is not None:
            return {tag: value_types}
        if key_types:
            return {"dict": value_types, "key_types": key_types}
        if all(_is_plain_type(t) for t in value_types.values()):
            return "dict"
        return {"dict": value_types}

    def _get_nested_dtypes(self, item: Any) -> Any:
        """dtypes for the values of a typed dict, mirroring it: a dict of them for a nested
        dict, a list of them for a list. None when nothing inside needs one. NumPy adds the
        arrays' dtypes (a masked array or sparse matrix records its own).
        """
        if isinstance(item, dict):
            dtypes = {
                _key_to_text(key): dtype
                for key, value in item.items()
                if (dtype := self._get_nested_dtypes(value)) is not None
            }
            return dtypes or None
        if isinstance(item, (list, tuple)):
            dtypes_list = [self._get_nested_dtypes(value) for value in item]
            return dtypes_list if any(d is not None for d in dtypes_list) else None
        return None

    def _get_type_maps(self, values_dict: dict) -> tuple[dict, dict]:
        """
        Given a dict of raw values (e.g. model attributes or params),
        builds the corresponding types/dtypes maps.
        """
        types_map = {
            key: self._get_nested_types(value) for key, value in values_dict.items()
        }
        dtypes_map = {
            key: self._get_dtype(value)
            for key, value in values_dict.items()
            if isinstance(value, np.ndarray)
            or (isinstance(value, (list, tuple)) and value)  # non-empty list/tuple
        }

        # Ensure tuples are not included in dtypes_map
        for key, value in values_dict.items():
            if isinstance(value, tuple):
                dtypes_map.pop(key, None)  # Remove tuples from dtypes_map

        # A typed dict's dtypes mirror its values (see _get_nested_dtypes).
        for key, value in values_dict.items():
            if isinstance(types_map[key], dict):
                dict_dtypes = self._get_nested_dtypes(value)
                if dict_dtypes is not None:
                    dtypes_map[key] = dict_dtypes

        return types_map, dtypes_map

    def _deserialize_typed_dict(
        self,
        value: Dict[str, Any],
        value_types: Dict[str, Any],
        value_dtypes: Any,
        key_types: Optional[Dict[str, str]] = None,
    ) -> Dict[Any, Any]:
        """Restore each value of a dict from its own type (and dtype, for arrays), and each
        key listed in `key_types` from its text. A key without a type falls back to
        `_restore_dict_value`."""
        dtypes = value_dtypes if isinstance(value_dtypes, dict) else {}
        key_types = key_types if isinstance(key_types, dict) else {}
        return {
            (self._text_to_key(k, key_types[k]) if k in key_types else k): (
                self.convert_from_serializable(v, value_types[k], dtypes.get(k))
                if k in value_types
                else self._restore_dict_value(v)
            )
            for k, v in value.items()
        }

    def _text_to_key(self, text: str, key_type: str) -> Any:
        """Inverse of `_key_to_text` for a key of type `key_type` (e.g. "int", "float64",
        "bool", "NoneType"): the text is parsed, then restored with that type's handler.
        """
        try:
            if key_type == "NoneType" and text == "None":
                return None
            if key_type in ("bool", "bool_") and text in ("True", "False"):
                parsed: Any = text == "True"
            elif key_type.startswith(("int", "uint")):
                parsed = int(text)
            elif key_type.startswith("float"):
                parsed = float(text)
            else:
                raise ValueError("unsupported key type")
        except (AttributeError, TypeError, ValueError) as e:
            raise DeserializationError(
                f"Invalid dict key {text!r} of type {key_type!r} in the model file"
            ) from e
        return self.convert_from_serializable(parsed, key_type)

    def _restore_dict_value(self, value: Any) -> Any:
        """Hook for restoring a value inside a plain string-keyed dict, whose values carry no
        type tags of their own, recognised by its exact saved shape: slices here (e.g.
        ColumnTransformer's output_indices_), more in mixins (see ScipySerializerMixin).
        Anything else is returned unchanged. Since format v4, dicts whose values need
        restoring are typed per key instead; this is for files written before that."""
        if isinstance(value, dict) and set(value) == _SLICE_KEYS:
            return self._deserialize_slice(value)
        return value

    def _deserialize_dict(self, value: Any) -> Any:
        """Deserialize a dict tagged "dict". Files written before format v4 saved dicts with
        non-string keys as an `__openmodels_dict__` keys/values envelope, rebuilt here with
        its key types (newer files type such keys in the dict's type entry instead, see
        `_deserialize_typed_dict`). Values of plain string-keyed dicts go through
        `_restore_dict_value`, which leaves them unchanged unless a mixin recognises them.
        """
        if isinstance(value, dict) and value.get("__openmodels_dict__"):
            allowed_key_types = {"int": int, "float": float, "bool": bool, "str": str}
            return {
                allowed_key_types.get(kt, lambda x: x)(
                    k
                ): self.convert_from_serializable(v)
                for k, kt, v in zip(value["keys"], value["key_types"], value["values"])
            }
        if isinstance(value, dict):
            return {k: self._restore_dict_value(v) for k, v in value.items()}
        return value

    # --- Handlers ---
    def _handler_tables(self):
        """The save list and the tag -> handler lookup, built once per serializer.

        Rebuilding them for every converted value took a large share of save and load time.
        They're built on first use, not in __init__ (the mixins have none, and
        SklearnSerializer's load tags come from the estimator registry its __init__ sets
        up), from `_get_serializer_handlers` / `_get_deserializer_handlers`, so overriding
        those still works. The first handler listed for a tag wins, as in the list walk this
        replaces.
        """
        tables = self.__dict__.get("_handler_tables_cache")
        if tables is None:
            load: Dict[str, Callable] = {}
            for tag, handler in self._get_deserializer_handlers():
                load.setdefault(tag, handler)
            tables = (tuple(self._get_serializer_handlers()), load)
            self._handler_tables_cache = tables
        return tables

    def __getstate__(self):
        """Pickle and copy a serializer without its cached handler tables: they hold
        lambdas, which can't be pickled, and they're bound to this instance, so a copy
        would keep calling the original. The copy rebuilds them on first use."""
        state = self.__dict__.copy()
        state.pop("_handler_tables_cache", None)
        return state

    def _get_serializer_handlers(self):
        """Each mixin extends this list."""
        return [
            (slice, self._serialize_slice),
            ((set, frozenset), self._serialize_set),
            (type, self._serialize_type),
            (Callable, self._serialize_function),
        ]

    def _get_deserializer_handlers(self):
        return [
            ("bool", bool),
            ("float", float),
            ("int", int),
            ("slice", self._deserialize_slice),
            ("set", self._deserialize_set),
            ("frozenset", self._deserialize_frozenset),
            ("str", str),
            ("type", self._deserialize_type),
            ("tuple", tuple),
            ("dict", self._deserialize_dict),
            ("function", self._deserialize_function),
            # NumPy ufuncs (np.log1p, scipy.special.expit) and C builtins (abs) are tagged by
            # their own type name, and bound methods (np.random.rand) "method";
            # _deserialize_function accepts them under the allowlist.
            ("ufunc", self._deserialize_function),
            ("builtin_function_or_method", self._deserialize_function),
            ("method", self._deserialize_function),
        ]


# Random generator state, field by field. NumPy doesn't check a state's buffer index when it's
# set: an MT19937 `pos` outside 0-624 or a Philox `buffer_pos` outside 0-4 makes the next draw
# read outside the buffer (and can crash the process), so every field is checked on load before
# NumPy sees it. Field specs: ("uint32"|"uint64", length) for an array, ("int", low, high) for a
# bounded integer, ("bigint", bits) for an unsigned integer too wide for msgpack (PCG64's
# 128-bit state and increment), written as a decimal string.
_MT19937_KEY_LENGTH = 624
_PCG64_STATE = {
    "state": {"state": ("bigint", 128), "inc": ("bigint", 128)},
    "has_uint32": ("int", 0, 1),
    "uinteger": ("int", 0, 2**32 - 1),
}
_BIT_GENERATOR_STATE: Dict[str, Dict[str, Any]] = {
    "MT19937": {
        "state": {
            "key": ("uint32", _MT19937_KEY_LENGTH),
            "pos": ("int", 0, _MT19937_KEY_LENGTH),
        }
    },
    "PCG64": _PCG64_STATE,
    "PCG64DXSM": _PCG64_STATE,
    "Philox": {
        "state": {"counter": ("uint64", 4), "key": ("uint64", 2)},
        "buffer": ("uint64", 4),
        "buffer_pos": ("int", 0, 4),
        "has_uint32": ("int", 0, 1),
        "uinteger": ("int", 0, 2**32 - 1),
    },
    "SFC64": {
        "state": {"state": ("uint64", 4)},
        "has_uint32": ("int", 0, 1),
        "uinteger": ("int", 0, 2**32 - 1),
    },
}
_UINT_BITS = {"uint32": 32, "uint64": 64}


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _write_state_field(value: Any, spec: Any) -> Any:
    """A bit generator state field, as `_BIT_GENERATOR_STATE` describes it, in plain values."""
    if isinstance(spec, dict):
        return {key: _write_state_field(value[key], sub) for key, sub in spec.items()}
    if spec[0] in _UINT_BITS:
        return [int(v) for v in np.asarray(value).ravel()]
    if spec[0] == "bigint":
        return str(int(value))
    return int(value)


def _read_state_field(value: Any, spec: Any, where: str) -> Any:
    """Inverse of `_write_state_field`, checking every value against the spec."""

    def invalid(why: str) -> DeserializationError:
        return DeserializationError(f"Invalid random generator state: {where} {why}")

    if isinstance(spec, dict):
        if not isinstance(value, dict) or set(value) != set(spec):
            raise invalid(f"must have exactly the keys {sorted(spec)}")
        return {
            key: _read_state_field(value[key], sub, f"{where}.{key}")
            for key, sub in spec.items()
        }
    kind = spec[0]
    if kind in _UINT_BITS:
        if (
            not isinstance(value, (list, tuple))
            or len(value) != spec[1]
            or not all(_is_int(v) and 0 <= v < 2 ** _UINT_BITS[kind] for v in value)
        ):
            raise invalid(f"must be {spec[1]} {kind} values")
        return np.array(value, dtype=kind)
    if kind == "bigint":
        if (
            not isinstance(value, str)
            or not value.isdigit()
            or not value.isascii()
            or len(value) > 40
            or int(value) >= 2 ** spec[1]
        ):
            raise invalid(f"must be an unsigned {spec[1]}-bit integer, as decimal text")
        return int(value)
    if not _is_int(value) or not spec[1] <= value <= spec[2]:
        raise invalid(f"must be an integer from {spec[1]} to {spec[2]}")
    return int(value)


class NumpySerializerMixin(SerializerMixin):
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
        Get the dtype of a numpy array, otherwise return empty string. A list of arrays gets
        one dtype per element (see `_get_element_dtypes`).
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
        return self.convert_to_serializable(value.tolist())

    @staticmethod
    def _empty_ndarray_form(value: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        `{"shape", "dtype"}` for an empty array its nested lists can't rebuild: they lose
        every dimension after the first 0, so (0, 5) is [], which loads as (0,). None for
        any other array, including the empty ones the lists do rebuild, (0,) or (2, 0).

        Only written where the reader decodes the value by its `ndarray` tag (see
        `SklearnSerializer._keep_empty_array_shapes`); handlers that rebuild their own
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
        return {"numpy_function": name, "module": value.__module__}

    def _deserialize_numpy_function(self, value, value_dtype=None):
        """
        Resolve a NumPy array function by name, from its recorded module (`"numpy"` for files
        written before the module was recorded). Only already-imported `numpy` modules are
        searched (nothing is imported), private names are refused, and the result must be a
        NumPy array function, which rules out modules (e.g. `np.fft`), classes and the like.
        """
        name = value.get("numpy_function")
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
        return obj

    # --- Handlers ---
    def _get_serializer_handlers(self):
        return [
            (np.ndarray, self._serialize_ndarray),
            (np.generic, self._serialize_generic),
            (np.dtype, str),
            (type(np.dtype("float64")), str),
            (
                np.random.RandomState,
                lambda v: [self.convert_to_serializable(x) for x in v.get_state()],
            ),
            (np.random.Generator, self._serialize_generator),
            (type(np.mean), self._serialize_numpy_function),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("ndarray", self._deserialize_ndarray),
            ("generic", lambda v: np.array(v).item()),
            *_NUMPY_SCALAR_TYPES.items(),
            ("dtype", np.dtype),
            ("Float64DType", np.dtype),
            ("RandomState", self._deserialize_randomstate),
            ("Generator", self._deserialize_generator),
            ("_ArrayFunctionDispatcher", self._deserialize_numpy_function),
        ] + super()._get_deserializer_handlers()


class ScipySerializerMixin(SerializerMixin):
    # --- Type maps ---
    def _node_type(self, item: Any) -> Any:
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        # Every SciPy sparse container gets the one tag this mixin registers;
        # _serialize_csr_matrix records its actual format and container.
        return "csr_matrix" if sp.issparse(item) else None

    def _get_nested_dtypes(self, item: Any) -> Any:
        if sp.issparse(item):
            return None  # records its own; a dok_matrix is a dict subclass
        return super()._get_nested_dtypes(item)

    # --- SciPy specific serializers/deserializers  ---
    def _serialize_csr_matrix(self, value: Any) -> Dict[str, Any]:
        """
        Any SciPy sparse matrix or array, as CSR data (the one encoding on the wire) plus the
        original `format` ("csr", "coo", ...) and `container` ("matrix" for the *_matrix
        classes, "array" for *_array), and a BSR's `blocksize`, so it loads back as the same
        class. Readers older than format 4.1 ignore the extra keys and load a csr_matrix.
        """
        if value.ndim != 2:
            raise SerializationError(
                f"Can't serialize a {value.ndim}-D sparse array: only 2-D is supported"
            )
        csr_value = csr_matrix(value)
        serialized = {
            "data": self.convert_to_serializable(csr_value.data),
            "indptr": self.convert_to_serializable(csr_value.indptr.astype(np.int32)),
            "indices": self.convert_to_serializable(csr_value.indices.astype(np.int32)),
            "shape": self.convert_to_serializable(csr_value.shape),
            "dtype": str(csr_value.data.dtype),
            "format": value.format,
            "container": (
                "array" if isinstance(value, _SPARSE_ARRAY_TYPES) else "matrix"
            ),
        }
        if value.format == "bsr":
            serialized["blocksize"] = [int(b) for b in value.blocksize]
        return serialized

    def _deserialize_csr_matrix(self, value, value_dtype=None):
        dtype = value.get("dtype", None) or value_dtype or np.float64
        matrix = csr_matrix(
            (
                np.array(value["data"], dtype=dtype),
                np.array(value["indices"], dtype=np.int32),
                np.array(value["indptr"], dtype=np.int32),
            ),
            shape=tuple(value["shape"]),
        )
        # The constructor only checks the index arrays' lengths; scipy's C++ kernels (e.g. a
        # matrix-vector product at predict) then read x[indices[j]] unchecked. The full check
        # also range-checks every column index and that indptr is non-decreasing.
        matrix.check_format(full_check=True)
        # Files written before format 4.1 have neither key: they always meant csr_matrix.
        sparse_format = value.get("format", "csr")
        container = value.get("container", "matrix")
        if sparse_format not in _SPARSE_FORMATS or container not in ("matrix", "array"):
            raise DeserializationError(
                f"Unknown sparse format {sparse_format!r} or container {container!r} in "
                f"the model file"
            )
        result: Any = csr_array(matrix) if container == "array" else matrix
        # Restoring the format the user chose: SciPy's efficiency warnings (e.g. a DIA matrix
        # with many diagonals) were already shown when they built it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
            if sparse_format == "bsr" and value.get("blocksize") is not None:
                # tobsr checks that the block size divides the shape.
                return result.tobsr(blocksize=tuple(int(b) for b in value["blocksize"]))
            return result.asformat(sparse_format)

    def _serialize_interp1d(self, value: interp1d):
        fill_value = getattr(value, "fill_value", np.nan)
        if isinstance(fill_value, np.ndarray):
            fill_value = self.convert_to_serializable(fill_value)
        return {
            "x": self.convert_to_serializable(value.x),
            "y": self.convert_to_serializable(value.y),
            "kind": getattr(value, "_kind", "linear"),
            "fill_value": fill_value,
            "bounds_error": getattr(value, "bounds_error", None),
            "assume_sorted": getattr(value, "assume_sorted", False),
            "axis": getattr(value, "axis", -1),
            "copy": getattr(value, "copy", True),
        }

    def _deserialize_interp1d(self, value, value_dtype=None):
        return interp1d(
            x=value["x"],
            y=value["y"],
            kind=value["kind"],
            fill_value=value["fill_value"],
            bounds_error=value["bounds_error"],
            assume_sorted=value["assume_sorted"],
            axis=value["axis"],
            copy=value["copy"],
        )

    def _serialize_scipy_dist(self, value: rv_frozen):
        # Continuous and discrete frozen distributions (uniform(0, 1), randint(1, 10), ...).
        return {
            "dist_name": value.dist.name,
            "args": self.convert_to_serializable(value.args),
            "kwargs": self.convert_to_serializable(value.kwds),
        }

    def _deserialize_scipy_dist(self, value, value_dtype=None):
        """
        Rebuild a frozen distribution by calling the named `scipy.stats` distribution generator
        with the stored args. The name comes from the file, so it must name a distribution
        generator (`rv_continuous`/`rv_discrete` instance), never any other `scipy.stats`
        callable (e.g. `describe`), and private names are refused.
        """
        name = value.get("dist_name")
        generator = (
            getattr(scipy.stats, name, None)
            if isinstance(name, str) and not name.startswith("_")
            else None
        )
        if not isinstance(
            generator, (scipy.stats.rv_continuous, scipy.stats.rv_discrete)
        ):
            raise DeserializationError(
                f"Unknown distribution '{name}' in the model file"
            )
        return generator(*value.get("args", []), **value.get("kwargs", {}))

    def _restore_dict_value(self, value: Any) -> Any:
        # Distributions sit inside dict params (RandomizedSearchCV's param_distributions),
        # whose values have no type tags; they're recognised by their exact saved shape.
        if isinstance(value, dict) and set(value) == _SCIPY_DIST_KEYS:
            return self._deserialize_scipy_dist(value)
        return super()._restore_dict_value(value)

    def _serialize_bspline(self, spline: BSpline) -> Dict[str, Any]:
        """
        Serialize a scipy.interpolate.BSpline object.
        """
        return {
            "t": spline.t.tolist(),  # Knots
            "c": spline.c.tolist(),  # Coefficients
            "k": spline.k,  # Degree
            "extrapolate": spline.extrapolate,
        }

    def _deserialize_bspline(self, data: Dict[str, Any]) -> BSpline:
        """
        Deserialize a dictionary back into a scipy.interpolate.BSpline object.
        """
        return BSpline(
            t=np.array(data["t"]),
            c=np.array(data["c"]),
            k=data["k"],
            extrapolate=data["extrapolate"],
        )

    # --- Handlers ---
    def _get_serializer_handlers(self):
        return [
            (BSpline, self._serialize_bspline),
            # Every SciPy sparse class, *_matrix and *_array: written as CSR data plus its format
            # and container (see _serialize_csr_matrix). Before the dict handling in super():
            # dok_matrix is a dict subclass.
            (_SPARSE_TYPES, self._serialize_csr_matrix),
            (interp1d, self._serialize_interp1d),
            (rv_frozen, self._serialize_scipy_dist),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("BSpline", self._deserialize_bspline),
            ("csr_matrix", self._deserialize_csr_matrix),
            ("interp1d", self._deserialize_interp1d),
            ("rv_continuous_frozen", self._deserialize_scipy_dist),
            ("rv_discrete_frozen", self._deserialize_scipy_dist),
        ] + super()._get_deserializer_handlers()
