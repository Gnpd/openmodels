"""
The serialization engine: `SerializerMixin`.

It dispatches each value to a handler (`convert_to_serializable`, `convert_from_serializable`),
builds and reads the type maps that record what each saved value was, and handles Python's own
types (slice, set, type, functions, functools.partial). Mixins add handlers and type tags for
other libraries' types by subclassing it: NumPy's and SciPy's are in
`openmodels.serializers.mixins`, scikit-learn's in `openmodels.serializers.sklearn.mixins`.

This module knows no library: it imports neither NumPy, SciPy nor scikit-learn
(test_layering.py checks it).
"""

import functools
import importlib
import sys
import warnings
from collections import UserList
from typing import (
    AbstractSet,
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers._function_allowlist import (
    function_reference,
    is_python_function,
    resolve_function,
)

# Keys of a saved slice (see SerializerMixin._serialize_slice).
_SLICE_KEYS = frozenset({"start", "stop", "step"})

# Python builtin types a type-valued param (e.g. `dtype=float`) may name; NumPy scalar types
# are resolved by NumpySerializerMixin._resolve_type_name.
_BUILTIN_TYPES: Dict[str, type] = {
    t.__name__: t
    for t in (int, float, bool, str, bytes, complex, tuple, list, dict, object)
}


# The C type of functools.lru_cache wrappers (their pure-Python fallback is a function).
_LRU_CACHE_WRAPPER: type = getattr(functools, "_lru_cache_wrapper", type(None))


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


def require_fields(value: Any, tag: str, fields: Collection[str]) -> Dict[str, Any]:
    """
    `value`, if it's a dict holding every one of `fields`; else a `DeserializationError` that
    names the tag and what's wrong. For load handlers: the file is untrusted, and the
    `KeyError` or `AttributeError` the handler would hit doesn't say which value was bad.
    """
    if not isinstance(value, dict):
        raise DeserializationError(
            f"Invalid {tag} in the model file: expected a dict, got {type(value).__name__}"
        )
    missing = [field for field in fields if field not in value]
    if missing:
        raise DeserializationError(
            f"Invalid {tag} in the model file: missing {missing}"
        )
    return value


def require_list(value: Any, tag: str) -> list:
    """`value`, if it's a list; else a `DeserializationError` naming the tag."""
    if not isinstance(value, list):
        raise DeserializationError(
            f"Invalid {tag} in the model file: expected a list, got {type(value).__name__}"
        )
    return value


class UnsupportedValueError(SerializationError):
    """A value no handler serializes. A serializer may re-raise it with more context
    (`SklearnSerializer` names the estimator param or attribute that holds it)."""

    def __init__(self, value: Any):
        self.type_name = f"{type(value).__module__}.{type(value).__qualname__}"
        super().__init__(
            f"Can't serialize a {self.type_name} object: no handler for this type"
        )


class SerializerMixin:
    """
    The dispatch engine and Python's own types. Every mixin subclasses it.

    **Handlers.** A mixin adds a type by returning its pairs before its bases':

        def _get_serializer_handlers(self):
            return [(MyType, self._serialize_my_type)] + super()._get_serializer_handlers()

        def _get_deserializer_handlers(self):
            return [("MyType", self._deserialize_my_type)] + super()._get_deserializer_handlers()

    Saving walks the save list and the first `isinstance` match wins; loading looks the type
    tag up, and the first handler listed for a tag wins. So a class's own handlers come
    before its bases', and in a class combining mixins the order of its base classes is the
    save order (`SklearnSerializer` documents and tests its list, see test_handler_order.py).
    The tables are built once per instance (`_handler_tables`).

    **Type tags.** What a value is saved as is recorded in the type maps. A mixin whose type
    isn't tagged by its class name overrides `_node_type` (and, for dict subclasses written as
    dicts, `_typed_dict_tag`), returning its tag or `super()`'s.

    **Other hooks**, each cooperative (`super()` first, so the shared layers answer first or
    extend the answer): `_get_dtype` and `_get_nested_dtypes` (dtype entries), `_plain_key`
    (dict keys of library scalar types), `_resolve_type_name` (type-valued params),
    `_restore_dict_value` (pre-v4 untyped dict values), and the function policy:
    `_allowed_function_roots`, `_is_trusted_function_module`, `_is_function_object`,
    `_function_module_candidates`, `_function_tags`, `_denied_function_modules`,
    `_denied_functions`. A mixin that grants trust in a package
    is the one that knows it (NumPy's mixin trusts "numpy").

    A mixin has no `__init__`; one that needs another's method declares it as a bare
    annotation (e.g. `_deserialize_core: Callable[...]`), which mypy checks.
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
                self._key_to_text(k): self.convert_to_serializable(v)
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
                # Only an array's handler takes the dtype entry (from the type map).
                if value_type == "ndarray":
                    return handler(value, value_dtype)
                return handler(value)

        # No type entry ("none", or a value with no types map): plain JSON data, as written.
        if value_type is None or value_type == "none":
            return value
        if value_type == "NoneType" and value is None:
            return None
        # A tag no loader reads (a type this version doesn't know, a newer openmodels', or a
        # crafted one): refused, not handed back as the raw data a model would then use.
        raise DeserializationError(
            f"Can't load a value of type {value_type!r}: no loader for it in this version "
            f"of openmodels (got {type(value).__name__})"
        )

    # --- Dict keys ---
    def _plain_key(self, key: Any) -> Any:
        """Hook: a library's scalar dict key as the Python value it stands for (NumPy turns
        np.int64(3) into 3); other keys unchanged."""
        return key

    def _key_to_text(self, key: Any) -> str:
        """
        A dict key as the text JSON requires for object keys: strings unchanged; ints, floats,
        bools and None (and, through `_plain_key`, library scalars such as NumPy's) as `str()`.
        Their type is recorded in the dict's type entry ("key_types") and restored by
        `_text_to_key`. Dicts in values written without a type entry (kernels, Birch nodes,
        tree predictors, ...) only ever have string keys. Other keys (tuples, ...) can't be
        written.
        """
        if isinstance(key, str):
            return key
        key = self._plain_key(key)
        if key is None or isinstance(key, (int, float)):  # bool is an int
            return str(key)
        raise SerializationError(
            f"Can't serialize dict key {key!r} of type {type(key).__name__}: only str, int, "
            f"float, bool and None keys are supported"
        )

    # --- Python-native specific serializers/deserializers ---
    def _serialize_slice(self, value: slice):
        return {"start": value.start, "stop": value.stop, "step": value.step}

    def _deserialize_slice(self, value):
        require_fields(value, "slice", ("start", "stop", "step"))
        # slice() takes positional arguments only.
        return slice(value["start"], value["stop"], value["step"])

    def _serialize_set(self, value: Union[set, frozenset]) -> List[Any]:
        """A set or frozenset as a list (JSON and MessagePack have no set type), in
        `_set_items` order. Its type entry says which it was."""
        return [self.convert_to_serializable(v) for v in _set_items(value)]

    def _deserialize_tuple(self, value: Any) -> tuple:
        return tuple(require_list(value, "tuple"))

    @staticmethod
    def _set_elements(value: Any, tag: str) -> Any:
        # A list, or a native set in YAML files written before sets were saved as lists.
        if not isinstance(value, (list, set, frozenset)):
            raise DeserializationError(
                f"Invalid {tag} in the model file: expected a list, got {type(value).__name__}"
            )
        return value

    def _deserialize_set(self, value: Any) -> set:
        try:
            return set(self._set_elements(value, "set"))
        except TypeError as e:  # an unhashable element, e.g. a list
            raise DeserializationError(
                f"Invalid set in the model file: unhashable element ({e})"
            ) from e

    def _deserialize_frozenset(self, value: Any) -> frozenset:
        try:
            return frozenset(self._set_elements(value, "frozenset"))
        except TypeError as e:
            raise DeserializationError(
                f"Invalid frozenset in the model file: unhashable element ({e})"
            ) from e

    def _serialize_type(self, value: type):
        return {"type_name": value.__name__}

    def _resolve_type_name(self, name: Any) -> Optional[type]:
        """Hook: the type a saved type name stands for, or None if unknown. Here, Python's
        builtins (`_BUILTIN_TYPES`); NumPy adds its scalar types."""
        return _BUILTIN_TYPES[name] if name in _BUILTIN_TYPES else None

    def _deserialize_type(self, value):
        """
        Resolve a type written by `_serialize_type` (its `__name__`, e.g. a `dtype=float` or
        `dtype=np.int64` param) back to the type, through `_resolve_type_name`. An unknown
        name falls back to `float`, as before, but with a warning.
        """
        name = require_fields(value, "type", ("type_name",))["type_name"]
        resolved = self._resolve_type_name(name)
        if resolved is not None:
            return resolved
        warnings.warn(
            f"Unknown type '{name}' in the model file; loading it as float. The loaded "
            f"model may behave differently from the original.",
            UserWarning,
        )
        return float

    # --- Functions (the policy's hooks; the rules are in _function_allowlist) ---
    def _allowed_function_roots(self) -> Set[str]:
        """Top-level packages whose already-imported modules may provide deserialized
        functions: none here. Each mixin adds its library's (NumPy "numpy", SciPy "scipy",
        every scikit-learn mixin "sklearn"); `SklearnSerializer` adds the packages of
        registered estimators."""
        return set()

    def _is_trusted_function_module(self, module_name: str) -> bool:
        """Whether the user explicitly trusted this module, allowing it to be imported.
        Nothing is trusted by default."""
        return False

    def _is_function_object(self, obj: Any) -> bool:
        """What a loaded function may be: a plain function, a builtin or a bound method, a
        `functools.lru_cache` wrapper, or a Cython function, here; NumPy adds its ufuncs,
        SciPy its uarray and multi-ufunc functions."""
        return (
            is_python_function(obj)
            or isinstance(obj, _LRU_CACHE_WRAPPER)
            or type(obj).__name__ == "cython_function_or_method"
        )

    def _function_module_candidates(self) -> Tuple[str, ...]:
        """Modules searched, in order, for a function without a `__module__` of its own:
        none here; NumPy adds "numpy", SciPy "scipy.special" (its ufuncs have none)."""
        return ()

    def _denied_function_modules(self) -> Tuple[str, ...]:
        """Modules (and their submodules) whose functions are never loaded, even from an
        allowed or trusted package: they read or write files, download or run code, and a
        file can choose a function's arguments (a partial's, a `FunctionTransformer`'s
        `kw_args`). None here; each mixin adds its library's (e.g. SciPy "scipy.io")."""
        return ()

    def _denied_functions(self) -> Tuple[Any, ...]:
        """Functions never loaded, as objects, for ones whose module is otherwise allowed
        (`np.save`'s module is "numpy"). None here; NumPy adds its file functions."""
        return ()

    def _is_denied_function(self, obj: Any, module_name: Optional[str]) -> bool:
        if any(obj is denied for denied in self._denied_functions()):
            return True
        return isinstance(module_name, str) and any(
            module_name == prefix or module_name.startswith(prefix + ".")
            for prefix in self._denied_function_modules()
        )

    def _serialize_function(self, func: Callable) -> Dict[str, str]:
        """Serialize a Python function by its module and name. A function loading would
        refuse (`_denied_functions`) is refused here already, and so is a callable whose type
        tag no loader reads back as a function (it would load as its reference dict)."""
        tag = self._node_type(func) or type(func).__name__
        if tag not in self._function_tags():
            raise SerializationError(
                f"Can't serialize {func!r}: callables of type {tag!r} can't be loaded back "
                f"as functions"
            )
        reference = function_reference(func, self._function_module_candidates())
        self._refuse_denied_at_save(func)
        return reference

    def _refuse_denied_at_save(self, func: Any) -> None:
        if self._is_denied_function(func, getattr(func, "__module__", None)):
            raise SerializationError(
                f"Can't serialize {func!r}: functions that read or write files, download "
                f"or run code are never loaded from a model file, so they aren't saved"
            )

    def _deserialize_function(self, data: Dict[str, str]) -> Callable:
        """A saved function, under this serializer's policy (see `_function_allowlist`)."""
        return resolve_function(
            require_fields(data, "function", ("module", "name")),
            roots=self._allowed_function_roots(),
            is_trusted=self._is_trusted_function_module,
            is_function_object=self._is_function_object,
            candidates=self._function_module_candidates(),
            is_denied=self._is_denied_function,
        )

    def _function_reference_status(
        self, data: Any, pending_roots: AbstractSet[str] = frozenset()
    ) -> Tuple[str, Optional[str]]:
        """Whether a saved function reference would load, without loading or importing
        anything: ``("allowed", None)``, ``("refused", reason)``, or ``("unchecked", reason)``
        for a module that isn't imported yet but loading would import: one the user trusted,
        or one of `pending_roots`, the packages whose plugins loading the file imports first
        (their modules then provide functions as registered packages' do). Used by
        `openmodels.inspect`."""
        module_name = data.get("module") if isinstance(data, dict) else None
        if isinstance(module_name, str) and module_name not in sys.modules:
            if self._is_trusted_function_module(module_name):
                return (
                    "unchecked",
                    f"'{module_name}' is trusted but not imported; loading imports it",
                )
            if module_name.split(".")[0] in pending_roots:
                return (
                    "unchecked",
                    f"'{module_name}' isn't imported; loading imports its plugin first",
                )
        try:
            resolve_function(
                require_fields(data, "function", ("module", "name")),
                roots=self._allowed_function_roots() | set(pending_roots),
                is_trusted=self._is_trusted_function_module,
                is_function_object=self._is_function_object,
                candidates=self._function_module_candidates(),
                is_denied=self._is_denied_function,
                import_module=sys.modules.__getitem__,
            )
        except DeserializationError as e:
            return "refused", str(e)
        return "allowed", None

    def _function_tags(self) -> Set[str]:
        """Type tags a saved function may have: the tags whose loader is a function loader
        under the allowlist. A `partial`'s (or a scorer's) function must have one of them, so
        a file can't make it some other callable. NumPy adds its ufuncs and array functions.
        """
        return {
            "function",
            "builtin_function_or_method",
            "method",
            "_lru_cache_wrapper",
            "cython_function_or_method",
        }

    # --- Typed payloads: an object saved as a typed dict of its parts ---
    def _to_typed_payload(self, key: str, parts: Dict[str, Any]) -> Dict[str, Any]:
        """
        `{key: parts, "types", "dtypes"}`: a dict of an object's parts saved as a typed dict,
        so each part is saved and restored like any other value (arrays, NumPy scalars,
        RandomState, tuples...). The shape of the `partial` and `cv_splitter` tags.
        """
        return {
            key: self.convert_to_serializable(parts),
            "types": self._get_nested_types(parts),
            "dtypes": self._get_nested_dtypes(parts),
        }

    def _from_typed_payload(self, key: str, value: Any) -> Dict[str, Any]:
        """Inverse of `_to_typed_payload`: the restored parts dict."""
        if not isinstance(value, dict) or not isinstance(value.get(key), dict):
            raise DeserializationError(f"Invalid {key} in the model file")
        try:
            parts = self.convert_from_serializable(
                value[key], value.get("types", "dict"), value.get("dtypes")
            )
        except DeserializationError:
            raise
        except (TypeError, ValueError, OverflowError) as e:
            # A value that doesn't fit its own type entry (e.g. null typed as float).
            raise DeserializationError(f"Invalid {key} in the model file: {e}") from e
        if not isinstance(parts, dict):
            raise DeserializationError(f"Invalid {key} in the model file")
        return parts

    def _serialize_partial(self, value: functools.partial) -> Dict[str, Any]:
        """
        Serialize a `functools.partial` (e.g. HistGradientBoosting's categorical
        `_preprocessor` holds `FunctionTransformer(partial(check_array, ...))`) as a typed dict
        of its function, positional args and keywords, so each part is saved and restored like
        any other value. The function must be one `_deserialize_function` can load: a partial
        is a way of calling a function, not of storing other callable objects.

        Only keyword arguments are saved: a positional one would let a file fix an argument
        the estimator never passes itself, such as `np.save`'s path. scikit-learn's own
        partials take keywords only. `args` is still written, always empty, for older readers.
        """
        if value.args:
            raise SerializationError(
                f"Can't serialize {value!r}: a partial with positional arguments can't be "
                f"saved; pass them as keywords (partial(func, name=value))"
            )
        parts = {
            "func": value.func,
            "args": list(value.args),
            "keywords": dict(value.keywords),
        }
        typed = self._to_typed_payload("partial", parts)
        types = typed["types"]
        func_type = types["dict"]["func"] if isinstance(types, dict) else None
        if func_type not in self._function_tags():
            raise SerializationError(
                f"Can't serialize {value!r}: a partial's function must be a function, not "
                f"{type(value.func).__name__}"
            )
        return typed

    def _deserialize_partial(self, value: Any) -> functools.partial:
        """
        Inverse of `_serialize_partial`. The function goes through the same allowlist as any
        function reference (`_deserialize_function`); its tag is checked first, so the file
        can't make it some other callable. The keywords are the file's, as for a
        `FunctionTransformer`'s `kw_args`; positional args are refused, as at save.
        """
        types = value.get("types") if isinstance(value, dict) else None
        part_types = types.get("dict") if isinstance(types, dict) else None
        func_type = part_types.get("func") if isinstance(part_types, dict) else None
        if func_type not in self._function_tags() or not isinstance(
            value.get("partial"), dict
        ):
            raise DeserializationError(
                f"Invalid functools.partial in the model file (function type {func_type!r})"
            )
        parts = self._from_typed_payload("partial", value)
        func, args, keywords = (
            parts.get("func"),
            parts.get("args", []),
            parts.get("keywords", {}),
        )
        if (
            not callable(func)
            or not isinstance(args, (list, tuple))
            or not isinstance(keywords, dict)
            or not all(isinstance(k, str) for k in keywords)
        ):
            raise DeserializationError("Invalid functools.partial in the model file")
        if args:
            raise DeserializationError(
                "Invalid functools.partial in the model file: positional arguments are "
                "never loaded, only keywords"
            )
        return functools.partial(func, **keywords)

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
        """
        Hook: the dtype entry of a top-level value in the dtypes map, or None for no entry.
        A non-empty list gets "" (no hint); NumPy gives arrays and lists of numbers theirs.
        """
        if isinstance(value, (list, tuple)) and value:
            return ""
        return None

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
            self._key_to_text(key): self._get_nested_types(value, in_dict=True)
            for key, value in item.items()
        }
        key_types = {
            self._key_to_text(key): self._get_nested_types(key)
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
                self._key_to_text(key): dtype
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
        dtypes_map = {}
        for key, value in values_dict.items():
            # A top-level tuple never gets a dtype entry.
            if not isinstance(value, tuple):
                dtype = self._get_dtype(value)
                if dtype is not None:
                    dtypes_map[key] = dtype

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

    def _numeric_key_kind(self, key_type: str) -> Optional[str]:
        """Hook: "int" or "float" for a numeric dict key's type tag, else None. Here by name
        ("int", "float"); NumPy's mixin knows its scalar types whatever their name
        (np.longlong is "longlong" on Linux)."""
        if key_type.startswith(("int", "uint")):
            return "int"
        if key_type.startswith("float"):
            return "float"
        return None

    def _text_to_key(self, text: str, key_type: str) -> Any:
        """Inverse of `_key_to_text` for a key of type `key_type` (e.g. "int", "float64",
        "bool", "NoneType"): the text is parsed, then restored with that type's handler.
        """
        try:
            if key_type == "NoneType" and text == "None":
                return None
            kind = self._numeric_key_kind(key_type)
            if key_type in ("bool", "bool_") and text in ("True", "False"):
                parsed: Any = text == "True"
            elif kind == "int":
                parsed = int(text)
            elif kind == "float":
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
        They're built on first use, not in __init__ (the mixins have none, and a
        serializer's load tags may come from state its __init__ sets up, like
        SklearnSerializer's estimator registry), from `_get_serializer_handlers` / `_get_deserializer_handlers`, so overriding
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
            # Callable: before the generic function handler.
            (functools.partial, self._serialize_partial),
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
            ("tuple", self._deserialize_tuple),
            ("dict", self._deserialize_dict),
            ("partial", self._deserialize_partial),
            ("function", self._deserialize_function),
            # C builtins (abs) are tagged by their own type name, and bound methods
            # (np.random.rand) "method"; _deserialize_function accepts them under the
            # allowlist. NumPy adds "ufunc".
            ("builtin_function_or_method", self._deserialize_function),
            ("method", self._deserialize_function),
            # functools.lru_cache wrappers (scipy.fft.next_fast_len) and Cython functions
            # (scipy.special's): saved by name since 0.1, loaded as functions since 0.4.
            ("_lru_cache_wrapper", self._deserialize_function),
            ("cython_function_or_method", self._deserialize_function),
        ]


# NumpySerializerMixin and ScipySerializerMixin were defined here up to 0.3. They now live in
# openmodels.serializers.mixins and stay importable from here. The import is lazy (PEP 562,
# module __getattr__): those modules import SerializerMixin from this one, so importing them
# here, at the top or the bottom, would be circular.
_MOVED_TO_MIXINS = {
    "NumpySerializerMixin": "openmodels.serializers.mixins.numpy",
    "ScipySerializerMixin": "openmodels.serializers.mixins.scipy",
}


def __getattr__(name: str) -> Any:
    if name in _MOVED_TO_MIXINS:
        return getattr(importlib.import_module(_MOVED_TO_MIXINS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
