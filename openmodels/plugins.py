"""
Estimator plugins: installed packages that register their classes with openmodels.

A package declares an entry point in the ``openmodels.estimators`` group, named after the
top-level package its classes come from, pointing to its list of ``(name, class)`` pairs or a
callable returning one (the forms ``custom_estimators`` accepts)::

    [project.entry-points."openmodels.estimators"]
    chemotools = "chemotools.utils.discovery:all_estimators"

Plugins are loaded lazily: only when a file names a class from that package
(``estimator_package``), at most once per process. A file can't trigger an install or an
import of anything else, and a plugin only registers classes of its own package.
"""

import warnings
from importlib import metadata
from typing import Any, Dict, List, Optional, Tuple, Type

#: Entry-point group estimator plugins register in.
ENTRY_POINT_GROUP = "openmodels.estimators"

_entry_points_cache: Optional[Dict[str, List[Any]]] = None
_loaded: Dict[str, Tuple[List[Tuple[str, Type]], Optional[str]]] = {}


def _entry_points() -> List[Any]:
    return list(metadata.entry_points(group=ENTRY_POINT_GROUP))


def available() -> Dict[str, List[Any]]:
    """Installed plugins by package name, from package metadata. Imports nothing."""
    global _entry_points_cache
    if _entry_points_cache is None:
        found: Dict[str, List[Any]] = {}
        for ep in _entry_points():
            found.setdefault(ep.name, []).append(ep)
        _entry_points_cache = found
    return _entry_points_cache


def describe(package: str) -> Optional[str]:
    """``"chemotools (chemotools 0.5.1)"``-style text for an installed plugin, or None."""
    eps = available().get(package)
    if not eps:
        return None
    sources = []
    for ep in eps:
        dist = getattr(ep, "dist", None)
        sources.append(f"{dist.name} {dist.version}" if dist is not None else ep.value)
    return f"{package} ({', '.join(sources)})"


def load(
    package: str, base_class: type
) -> Tuple[List[Tuple[str, Type]], Optional[str]]:
    """The ``(name, class)`` pairs the installed plugin(s) for ``package`` provide, and an
    error message if one failed to load (it's also warned, once). Classes from another
    package are ignored, so a plugin can't replace scikit-learn's or another package's.
    """
    if package in _loaded:
        return _loaded[package]
    from .serializers._registry import iter_custom_classes, package_of

    pairs: List[Tuple[str, Type]] = []
    errors: List[str] = []
    for ep in available().get(package, []):
        try:
            source = ep.load()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the package's own discovery noise
                found = list(iter_custom_classes(source, base_class))
        except Exception as e:
            message = f"openmodels plugin {package!r} ({ep.value}) failed to load: {type(e).__name__}: {e}"
            warnings.warn(message, UserWarning, stacklevel=2)
            errors.append(message)
            continue
        pairs.extend((n, c) for n, c in found if package_of(c) == package)
    result = (pairs, "; ".join(errors) or None)
    _loaded[package] = result
    return result


def plugin_list() -> List[Dict[str, Any]]:
    """Every installed plugin: ``package``, ``entry_point`` and ``distribution`` (name and
    version). Imports nothing."""
    rows = []
    for package, eps in sorted(available().items()):
        for ep in eps:
            dist = getattr(ep, "dist", None)
            rows.append(
                {
                    "package": package,
                    "entry_point": ep.value,
                    "distribution": (
                        f"{dist.name} {dist.version}" if dist is not None else None
                    ),
                }
            )
    return rows


def _reset() -> None:
    """Forget cached lookups and loaded plugins (for tests)."""
    global _entry_points_cache
    _entry_points_cache = None
    _loaded.clear()


__all__ = ["ENTRY_POINT_GROUP", "available", "describe", "load", "plugin_list"]
