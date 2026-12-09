"""
Reading a model document from what users pass: a dict, serialized data, or a file.

Shared by `openmodels.inspect` and `openmodels.fingerprint`. Nothing here imports anything at
call time (`inspect` guarantees that), so every import is at module level.
"""

import os
from itertools import chain
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from .exceptions import DeserializationError, UnsupportedFormatError
from .format_registry import FormatRegistry

#: File suffixes and the format they mean, when no format is given.
SUFFIX_FORMATS = {
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".msgpack": "msgpack",
    ".mpk": "msgpack",
    ".pkl": "pickle",
    ".pickle": "pickle",
}

_PICKLE_REFUSED = (
    "Pickle data can't be read without running it: unpickling imports and calls whatever "
    "the data names. Load a trusted pickle yourself and pass the model, or save it in "
    'another format ("json", "yaml", "msgpack") first.'
)


def is_node(value: Any) -> bool:
    """An estimator node of a model document: a dict with ``estimator_class`` and
    ``params`` or ``attributes``."""
    return (
        isinstance(value, dict)
        and isinstance(value.get("estimator_class"), str)
        and ("params" in value or "attributes" in value)
    )


def iter_nodes(value: Any, nested: bool = True) -> Iterator[Dict[str, Any]]:
    """Every estimator node (`is_node`) in `value`, in document order: `value` itself if it
    is one, then those inside it. Arrays' values (`is_data_array`) hold none and aren't
    walked. With ``nested=False`` a node's own params and attributes aren't searched: only
    the outermost nodes are yielded.

    The one walk over a model document's estimators; what each caller does with the nodes
    (their packages, a node's children, whether there are any) is up to it.
    """
    if is_node(value):
        yield value
        if not nested:
            return
    if isinstance(value, dict):
        for item in value.values():
            yield from iter_nodes(item, nested)
    elif isinstance(value, (list, tuple)) and not is_data_array(value):
        for item in value:
            yield from iter_nodes(item, nested)


_NUMBERS = frozenset({bool, int, float})
_SEQUENCES = frozenset({list, tuple})


def is_data_array(value: Any) -> bool:
    """A non-empty (nested) list or tuple of numbers and booleans only: an array's values,
    which hold no estimators or functions, so it isn't walked. Every element is checked,
    not just the first: ``[0, {function}]`` (a `FunctionTransformer`'s ``kw_args``, or a
    crafted file) must be walked, or `openmodels.inspect` would miss the function. Each
    nesting level is flattened and type-checked in C, so a large array costs a few C passes,
    not a Python step per number. Anything holding a string, null, dict or empty row is
    walked: a pipeline step is ``[name, estimator]``.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return False
    level = value
    while True:
        types = set(map(type, level))
        if types <= _NUMBERS:
            return True
        if not types <= _SEQUENCES:
            return False
        level = list(chain.from_iterable(level))
        if not level:
            return False


def is_path(obj: Any) -> bool:
    """Whether `obj` names a file: any `os.PathLike`, or a one-line `str` that isn't JSON
    and names an existing file."""
    if isinstance(obj, os.PathLike):
        return True
    return (
        isinstance(obj, str)
        and "\n" not in obj
        and not obj.lstrip().startswith(("{", "["))
        and os.path.isfile(obj)
    )


def detect_format(data: Any) -> str:
    """The format of serialized data, from its first bytes: pickle (protocol 2 and later
    start with 0x80), msgpack (a map header), JSON (an object), else YAML."""
    if isinstance(data, (bytes, bytearray)):
        first = data[:1]
        if first == b"\x80":
            return "pickle"
        if first and (0x81 <= first[0] <= 0x8F or first[0] in (0xDE, 0xDF)):
            return "msgpack"
        data = bytes(data).decode("utf-8", errors="replace")
    return "json" if str(data).lstrip().startswith("{") else "yaml"


def read_document(
    obj: Any, format_name: Optional[str] = None, allow_pickle: bool = True
) -> Tuple[Dict[str, Any], Optional[str]]:
    """A model document and the format it was read from (None for a dict).

    Parameters
    ----------
    obj : dict, str, bytes or os.PathLike
        A document; serialized data; or a file (see `is_path`).
    format_name : str, optional
        The format of the data or file. Default: from the file's suffix, else detected from
        the data's first bytes (see `detect_format`).
    allow_pickle : bool
        Whether pickle data may be read (it runs code). `inspect` passes False.

    Raises
    ------
    TypeError
        If `obj` isn't one of the above, or the data isn't a document (a dict).
    UnsupportedFormatError
        For pickle data when `allow_pickle` is False, or an unknown format.
    """
    if isinstance(obj, dict):
        return obj, format_name
    if is_path(obj):
        path = Path(obj)
        raw: Any = path.read_bytes()
        format_name = (
            format_name or SUFFIX_FORMATS.get(path.suffix.lower()) or detect_format(raw)
        )
    elif isinstance(obj, (str, bytes, bytearray)):
        raw = obj
        format_name = format_name or detect_format(raw)
    else:
        raise TypeError(
            "Expected a model document (dict), serialized data (str or bytes) or a path, "
            f"got {type(obj).__name__}"
        )
    if format_name == "pickle" and not allow_pickle:
        raise UnsupportedFormatError(_PICKLE_REFUSED)
    converter = FormatRegistry.get_converter(format_name)
    if converter.is_binary and isinstance(raw, str):
        raw = raw.encode("utf-8")
    elif not converter.is_binary and isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8")
    try:
        doc = converter.deserialize_from_format(raw)
    except Exception as e:
        raise DeserializationError(f"Can't read the data as {format_name}: {e}") from e
    if not isinstance(doc, dict):
        raise TypeError(f"A model document is a dict, got {type(doc).__name__}")
    return doc, format_name
