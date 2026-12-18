"""
Canonical encoding and content fingerprint of a model document (wire format 4.2).

The fingerprint identifies what a file holds, independently of when or where it was written
and of the encoding (JSON, YAML, msgpack or pickle): it is the SHA-256 of the document's
canonical JSON, without the volatile metadata fields. It's stored in the file as
``metadata.fingerprint = {"algorithm": "sha256", "value": "<hex>"}`` and checked on load.
See docs/format.md, "Canonical form and fingerprint".

This module imports no machine-learning library: it works on the plain dict a serializer
produces or a format converter reads back.
"""

import hashlib
import json
import warnings
from typing import Any, Dict, Optional

from .exceptions import DeserializationError, FingerprintError
from .serializers._metadata import openmodels_metadata

#: The only algorithm written and checked. A file naming another one loads with a warning.
FINGERPRINT_ALGORITHM = "sha256"

#: Metadata fields left out of the fingerprint: they change when the same model is saved
#: again at another time or with other openmodels/Python/NumPy/SciPy releases, and the
#: fingerprint can't cover itself. Everything else, user metadata included, is covered.
VOLATILE_METADATA_KEYS = frozenset(
    {"created_at", "dependency_versions", "producer_version", "fingerprint"}
)


def canonical_json(doc: Any) -> str:
    """The canonical JSON text of a document.

    Keys sorted by code point at every level, no whitespace, non-ASCII characters written as
    themselves (encode the result as UTF-8), floats in their shortest round-trip form (as
    Python's ``repr``), integers exactly, and non-finite floats as ``NaN``, ``Infinity`` and
    ``-Infinity``, as openmodels' JSON files already write them. Tuples are written as lists.

    Parameters
    ----------
    doc : Any
        A JSON-compatible value, usually a whole model document.

    Returns
    -------
    str
        The canonical text. Equal documents always give the same text.
    """
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True
    )


def _content(doc: Dict[str, Any]) -> Dict[str, Any]:
    """`doc` without the volatile metadata fields (a shallow copy; `doc` isn't changed)."""
    metadata = doc.get("metadata")
    if not isinstance(metadata, dict):
        return doc
    return {
        **doc,
        "metadata": {
            k: v for k, v in metadata.items() if k not in VOLATILE_METADATA_KEYS
        },
    }


def compute_fingerprint(doc: Dict[str, Any]) -> str:
    """SHA-256 hex digest of a document's canonical JSON, without its volatile metadata.

    Parameters
    ----------
    doc : dict
        A model document, as a serializer returns it or a format converter reads it back.

    Returns
    -------
    str
        64 lowercase hex characters.
    """
    return hashlib.sha256(content_bytes(doc)).hexdigest()


def content_bytes(doc: Dict[str, Any]) -> bytes:
    """The bytes the fingerprint hashes: the UTF-8 canonical JSON of `doc` without its
    volatile metadata fields."""
    text = canonical_json(_content(doc))
    # surrogatepass: a lone surrogate (only possible from a "\\ud800"-style JSON escape) still
    # hashes instead of failing; it can't occur in a file openmodels wrote.
    return text.encode("utf-8", "surrogatepass")


def fingerprint_block(doc: Dict[str, Any]) -> Dict[str, str]:
    """The ``metadata.fingerprint`` value for `doc`."""
    return {"algorithm": FINGERPRINT_ALGORITHM, "value": compute_fingerprint(doc)}


def _stored_fingerprint(doc: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """The document's ``metadata.fingerprint``, or None if it has none (or no metadata
    object, or is older than format 4.2, where the key is user metadata). Raises
    `DeserializationError` if it isn't ``{"algorithm": str, "value": str}``.
    """
    metadata = openmodels_metadata(doc)
    if "fingerprint" not in metadata:
        return None
    stored = metadata["fingerprint"]
    if not (
        isinstance(stored, dict)
        and isinstance(stored.get("algorithm"), str)
        and isinstance(stored.get("value"), str)
    ):
        raise DeserializationError(
            "Malformed metadata.fingerprint: expected "
            '{"algorithm": "sha256", "value": "<hex>"}, got '
            f"{type(stored).__name__} {str(stored)[:80]}"
        )
    return stored


def fingerprint_problem(doc: Dict[str, Any]) -> Optional[str]:
    """Why a document fails a strict fingerprint check, or None if its stored fingerprint
    matches its content. Stricter than loading (`check_fingerprint`): a file without a
    fingerprint, or with one in an algorithm this openmodels can't compute, fails, since its
    content can't be verified. Used by ``openmodels fingerprint --check``.

    Parameters
    ----------
    doc : dict
        A model document, as a converter reads it back.

    Returns
    -------
    str or None
        The reason the check fails, or None.
    """
    try:
        stored = _stored_fingerprint(doc)
    except DeserializationError as e:
        return str(e)
    if stored is None:
        return "no stored fingerprint"
    if stored["algorithm"] != FINGERPRINT_ALGORITHM:
        return (
            f"the stored fingerprint uses algorithm {stored['algorithm']!r}, which this "
            f"openmodels can't compute ({FINGERPRINT_ALGORITHM!r} only), so the content "
            "can't be checked"
        )
    if stored["value"] != compute_fingerprint(doc):
        return f"stored fingerprint differs: {stored['value']}"
    return None


def check_fingerprint(doc: Dict[str, Any]) -> None:
    """Check a document against the fingerprint it stores, if any.

    Does nothing for a file without ``metadata.fingerprint`` (every file written before format
    4.2, and files from other tools). Runs before any object is built from the document.

    Raises
    ------
    FingerprintError
        If the stored fingerprint doesn't match the content.
    DeserializationError
        If ``metadata.fingerprint`` isn't ``{"algorithm": str, "value": str}``.
    """
    stored = _stored_fingerprint(doc)
    if stored is None:
        return
    if stored["algorithm"] != FINGERPRINT_ALGORITHM:
        warnings.warn(
            f"This file's fingerprint uses algorithm {stored['algorithm']!r}, which this "
            f"installed openmodels doesn't know ({FINGERPRINT_ALGORITHM!r} only); its "
            "content isn't checked.",
            UserWarning,
        )
        return
    actual = compute_fingerprint(doc)
    if actual != stored["value"]:
        raise FingerprintError(
            "The file's content doesn't match its fingerprint (stored "
            f"{stored['value'][:16]}..., computed {actual[:16]}...): it was changed after it "
            "was saved, or damaged. If you edited it on purpose (e.g. its metadata), load the "
            "original and save it again with the change, or remove metadata.fingerprint."
        )


def fingerprint(
    obj: Any,
    format_name: Optional[str] = None,
    serializer: Any = None,
) -> str:
    """The content fingerprint of a model, a model document or a saved file.

    Parameters
    ----------
    obj : dict, str, bytes, os.PathLike or model
        - a document (``dict``), as a serializer returns it or a converter reads it back;
        - a path: any ``os.PathLike``, or a one-line ``str`` naming an existing file;
        - serialized data (``str`` or ``bytes``);
        - anything else is taken as a fitted model and serialized with `serializer`.
    format_name : str, optional
        Format of the data or file. Default: from the file's suffix, else detected from the
        data. Pickle is refused, as `inspect` and `verify` refuse it: reading it runs code. For
        a pickle you trust, unpickle it yourself and pass the document,
        ``fingerprint(pickle.loads(data))``.
    serializer : ModelSerializer, optional
        Serializer for a model. Default ``SklearnSerializer()``; pass one with your
        ``custom_estimators`` for third-party estimators.

    Returns
    -------
    str
        SHA-256 hex digest, the ``value`` that ``metadata.fingerprint`` stores. Volatile
        metadata (creation time, writer versions) doesn't affect it, so the same model saved
        at another time, or in another format, has the same fingerprint. A model's
        fingerprint is that of a file saved without ``metadata``, ``input_example`` or
        ``feature_names``, which are part of the content.

    Raises
    ------
    UnsupportedFormatError
        For pickle data or a pickle file, or an unknown format.

    Examples
    --------
    >>> openmodels.fingerprint(model)
    >>> openmodels.fingerprint("model.json")
    >>> openmodels.fingerprint(msgpack_bytes, format_name="msgpack")
    """
    from ._documents import is_path, read_document

    if isinstance(obj, (dict, str, bytes, bytearray)) or is_path(obj):
        doc, _ = read_document(obj, format_name, allow_pickle=False)
    else:
        if serializer is None:
            from .serializers import SklearnSerializer

            serializer = SklearnSerializer()
        doc = serializer.serialize(obj)
    return compute_fingerprint(doc)


__all__ = [
    "FINGERPRINT_ALGORITHM",
    "VOLATILE_METADATA_KEYS",
    "canonical_json",
    "check_fingerprint",
    "compute_fingerprint",
    "content_bytes",
    "fingerprint",
    "fingerprint_block",
    "fingerprint_problem",
]
