"""The metadata envelope at the root of every saved model, and the version checks on load.

Shared by every serializer: nothing here is specific to a framework. The framework's own name
and version (the "domain", e.g. "sklearn") are passed in by the serializer.
"""

import platform
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from typing import Any, Callable, Dict, Optional

import numpy as np
import scipy  # type: ignore

# Version of openmodels's own wire format (the shape of the serialized dict), independent of
# scikit-learn's version (domain_version) and of the writing tool's release version
# (producer_version, informational only). It's a number readers compare, never a string:
# - major (4 -> 5) when the structure or the meaning of existing fields changes;
# - minor (4 -> 4.1) when new type tags or keys appear that older readers would misread.
# Readers warn on a newer version either way. Minor stops at 9: as numbers, 4.10 == 4.1.
# v2: producer_version/producer_name/domain/openmodels_format_version/openmodels_version moved
# from flat top-level keys into a single nested "metadata" dict, present once at the true root
# (not duplicated on every nested/composite sub-estimator as in v1).
# v3: producer_name/producer_version follow ONNX and name the tool that wrote the file
# ("openmodels", or e.g. an R exporter), not the outermost model's package + scikit-learn's
# version; scikit-learn's version moved to the new domain_version field, and "producers" was
# renamed "packages" (always including the domain package). Readers fall back to
# producer_version as the scikit-learn version, and to "producers", for v1/v2 files only.
# openmodels_version was dropped: producer_version holds the same value.
# v4: every estimator node (root and nested) records "estimator_package" (the class's top-level
# package) next to "estimator_class", and classes are resolved by (package, class name), so
# same-named classes from different packages coexist. Files without it (v1-v3) resolve by bare
# name, custom estimators winning. Also in v4: a dict whose values need restoring (arrays,
# tuples, estimators, ...) is typed per key, as {"dict": {key: type}} ({"Bunch": ...} for a
# scikit-learn Bunch), with a matching {key: dtype} dtypes entry; a tuple inside it is typed
# {"tuple": [types]}, and a masked array (cv_results_'s param_* columns) "MaskedArray". Non-string
# keys (e.g. class_weight={0: 1.0}) are written as text, with their types in a "key_types"
# entry next to "dict"; v1-v3 files wrote such dicts as an `__openmodels_dict__` envelope,
# which is still read. Dicts of plain JSON values with string keys keep the "dict" tag. v3
# readers still load v4 files but don't know these types: values load as their saved JSON,
# and non-string keys as strings.
# v4.1 (openmodels 0.3.0): same layout as v4, plus new type tags and keys. Tags "partial"
# ({"partial": {func, args, keywords}, "types", "dtypes"}), "cv_splitter" ({"cv_splitter":
# {class, params}, "types", "dtypes"}), "_Scorer" ({"scorer": {score_func, sign, kwargs,
# response_method}, "types", "dtypes"}), "Generator" ({"bit_generator", "state"}),
# "SGDOptimizer"/"AdamOptimizer" ({"optimizer": {fields}, "types", "dtypes"}),
# "set"/"frozenset" (a sorted list, or {"set": [types]} when its elements need restoring); the "csr_matrix" tag gains "format", "container" and, for
# BSR, "blocksize", and holds any 2-D SciPy sparse matrix or array. v4 readers warn, load the
# new tags' values as their saved JSON, and sparse values as csr_matrix.
# v4.2 (openmodels 0.4.0): same layout as v4.1, plus the "fingerprint" metadata key
# ({"algorithm": "sha256", "value": hex}), the SHA-256 of the document's canonical JSON
# without its volatile metadata fields (openmodels.integrity). Readers from 0.4.0 check it on
# load; older readers warn about the newer version and ignore the key.
OPENMODELS_FORMAT_VERSION = 4.2


#: Root metadata keys openmodels writes itself since format 4.2. Before 4.2, user metadata
#: was merged into the same object and nothing reserved these names, so in an older file
#: they're the user's own: `openmodels_metadata` leaves them out.
KEYS_SINCE_4_2 = ("fingerprint", "inputs", "verification")


def openmodels_metadata(doc: Any) -> Dict[str, Any]:
    """The document's root ``metadata``, without `KEYS_SINCE_4_2` unless the file is format
    4.2 or newer: what openmodels itself means by those keys. Empty when there's no
    ``metadata`` object (format 1, or not a document). Read the fingerprint, verification
    rows and declared inputs through this, never from ``doc["metadata"]`` directly.
    """
    metadata = doc.get("metadata") if isinstance(doc, dict) else None
    if not isinstance(metadata, dict):
        return {}
    version = metadata.get("openmodels_format_version")
    if (
        isinstance(version, (int, float))
        and not isinstance(version, bool)
        and version >= 4.2
    ):
        return metadata
    return {k: v for k, v in metadata.items() if k not in KEYS_SINCE_4_2}


def openmodels_version() -> str:
    """Installed openmodels release version, read from package metadata so pyproject.toml
    stays the single source of truth. Falls back to "unknown" for editable/from-source
    installs without proper metadata."""
    try:
        return _package_version("openmodels")
    except PackageNotFoundError:
        return "unknown"


def resolve_package_version(name: str) -> str:
    """
    Best-effort version lookup for a top-level package name (e.g. "sklearn",
    "chemotools"). Prefers the already-imported module's own `__version__` attribute -
    the only option for a package like scikit-learn, whose import name ("sklearn")
    differs from its distribution name ("scikit-learn"), so it has no
    `importlib.metadata` entry under "sklearn" - falling back to package metadata for
    packages where the import name does match the distribution name. Returns "unknown"
    if neither resolves, mirroring `openmodels_version`'s own fallback.
    """
    module = sys.modules.get(name)
    version = getattr(module, "__version__", None)
    if version:
        return str(version)
    try:
        return _package_version(name)
    except PackageNotFoundError:
        return "unknown"


def build_metadata(
    domain: str, domain_version: str, packages: Dict[str, str]
) -> Dict[str, Any]:
    """The "metadata" block written once, at the root of a saved model.

    `domain` is the framework the model belongs to (e.g. "sklearn") and `domain_version` its
    installed version; `packages` maps every top-level package whose classes the file needs
    (the domain's included) to its version.
    """
    return {
        # ONNX-style: the tool that wrote this file, not the model's own package.
        "producer_name": "openmodels",
        "producer_version": openmodels_version(),
        "domain": domain,
        "domain_version": domain_version,
        "packages": packages,
        "openmodels_format_version": OPENMODELS_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dependency_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def check_package_versions(
    packages: Optional[Dict[str, str]],
    skip: str,
    resolve: Callable[[str], str] = resolve_package_version,
) -> None:
    """
    Check the stored version of every package whose classes the file needs (the "packages"
    metadata field) against the installed one.

    Parameters
    ----------
    packages : dict
        ``{package_name: version}`` recorded during serialization.
    skip : str
        The domain package, checked by the serializer itself (e.g. against the versions it
        was tested under).
    resolve : callable
        Installed version of a package name; `resolve_package_version` by default.

    Notes
    -----
    - Issues a warning per package whose stored version doesn't exactly match the
      installed one.
    - Skips entries whose stored or installed version is "unknown" (nothing to compare).
    - Does nothing if no packages are stored (files predating this field).
    """
    if not packages:
        return

    for name, stored_version in packages.items():
        if name == skip or stored_version == "unknown":
            continue
        current_version = resolve(name)
        if current_version != "unknown" and stored_version != current_version:
            warnings.warn(
                f"Version mismatch detected for package '{name}':\n"
                f"- Model serialized with {name} {stored_version}\n"
                f"- Current environment: {name} {current_version}",
                UserWarning,
            )


def check_format_version(stored_version: Any) -> None:
    """
    Check compatibility between the stored openmodels wire-format version and the version
    this installed openmodels understands.

    Parameters
    ----------
    stored_version : int or float
        The openmodels wire-format version recorded during serialization (4, 4.1, ...).

    Notes
    -----
    - Issues a warning if the stored version is newer than what this installation
      understands (the file may use a structure introduced after this release).
    - Does nothing if no version is stored - true for every file written before this field
      existed, which all have the version-1 (flat, unversioned) shape.
    """
    if stored_version is None:
        return  # No format version info available - pre-versioning file.

    if isinstance(stored_version, bool) or not isinstance(stored_version, (int, float)):
        warnings.warn(
            f"This file records an unrecognised openmodels wire-format version "
            f"{stored_version!r}; this installed openmodels writes version "
            f"{OPENMODELS_FORMAT_VERSION}. Deserialization may fail or produce incorrect "
            f"results.",
            UserWarning,
        )
        return

    if stored_version > OPENMODELS_FORMAT_VERSION:
        warnings.warn(
            f"This file was serialized with openmodels wire-format version "
            f"{stored_version}, newer than the format version this installed openmodels "
            f"understands ({OPENMODELS_FORMAT_VERSION}). Deserialization may fail or "
            f"produce incorrect results - consider upgrading openmodels.",
            UserWarning,
        )
