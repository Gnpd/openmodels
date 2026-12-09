"""The classes a serializer may create on load, and how custom ones are registered.

A saved model names its classes ("estimator_class", and since format v4 "estimator_package");
only classes registered here can be created from a file, so nothing the file names is ever
imported. Shared by every serializer: the framework's base class and built-in classes are
passed in.
"""

import inspect
from types import ModuleType
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

# What users pass as custom classes: a callable returning pairs or a dict, a dict
# {name: class}, an iterable of (name, class) pairs, or a list of such sources.
CustomSources = Union[Callable[..., Any], List[Any], Tuple[Any, ...], Dict[str, Any]]


def package_of(cls: type) -> str:
    """Top-level package of a class (e.g. "sklearn", "chemotools", "__main__"). The full
    module path isn't used: scikit-learn's real modules are private and renamed between
    releases."""
    return cls.__module__.split(".")[0]


def is_valid_class(name: str, cls: Any, base_class: type) -> bool:
    """Check whether (name, cls) is a name and a subclass of `base_class`."""

    if not isinstance(name, str):
        return False
    if not inspect.isclass(cls):
        return False
    try:
        return issubclass(cls, base_class)
    except TypeError:
        return False


def _is_pair(item: Any) -> bool:
    """Whether `item` has the shape of one (name, class) pair rather than a source of pairs.
    No source (a callable, a dict or an iterable of pairs) starts with a string, so a
    2-item tuple/list starting with one is a pair; its class is validated later."""
    return (
        isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str)
    )


def normalize_sources(sources: CustomSources) -> List[Any]:
    """Normalize input into a flat list of sources, each a callable, a dict or an iterable of
    (name, class) pairs. A single pair, or a pair given as an element of a list of sources, is
    wrapped into a one-pair source of its own."""
    if _is_pair(sources):
        return [[sources]]
    if not isinstance(sources, (list, tuple, set)):
        return [sources]
    return [[src] if _is_pair(src) else src for src in sources]


def iter_custom_classes(
    sources: CustomSources, base_class: type
) -> Iterator[Tuple[str, Type]]:
    """Yield every valid (name, class) pair from user-provided classes, in order and
    without merging pairs that share a name."""
    for src in normalize_sources(sources):
        try:
            items = src() if callable(src) else src
        except Exception:
            warnings.warn("Failed to call custom_estimator(); skipping.", UserWarning)
            continue

        if items is None:
            continue

        try:
            iterator = iter(items.items() if isinstance(items, dict) else items)
        except TypeError:
            warnings.warn("Unexpected custom_estimator format; skipping.", UserWarning)
            continue

        for item in iterator:
            try:
                name, cls = item
            except Exception:
                warnings.warn(
                    "Unexpected custom_estimator format; skipping.", UserWarning
                )
                continue

            if not is_valid_class(name, cls, base_class):
                continue

            yield name, cls


def load_custom_classes(
    sources: CustomSources, builtin: Dict[str, Type], base_class: type
) -> Dict[str, Type]:
    """Convert user-provided classes into a dictionary of valid ones."""
    extra = {}
    for name, cls in iter_custom_classes(sources, base_class):
        if name in builtin and builtin[name] is not cls:
            warnings.warn(
                f"Estimator '{name}' conflicts with built-in one; the custom version wins "
                f"only for files without estimator_package (format v1-v3). Files written by "
                f"openmodels >= 0.2.3 record each class's package and keep both.",
                UserWarning,
            )

        extra[name] = cls

    return extra


class ClassRegistry:
    """The classes a serializer can create, indexed two ways.

    - `by_id`: (package, class name) -> class. Used for files that record each class's
      package (format v4 and later), so same-named classes from different packages coexist.
    - `by_name`: class name -> class, custom classes winning. Only for files without
      "estimator_package" (format v1-v3).

    `custom_packages` holds the custom classes' packages (except "__main__"), whose functions
    a serializer may allow on load since those packages are already imported.

    Classes added later by a plugin (`add_plugin_class`) are only in `by_id`: files without
    "estimator_package" never use plugins, so they don't make a bare name ambiguous.
    """

    def __init__(
        self,
        builtin: Dict[str, Type],
        custom: Optional[CustomSources],
        base_class: type,
    ) -> None:
        custom_pairs = list(iter_custom_classes(custom, base_class)) if custom else []
        # Wrapped in a list: load_custom_classes treats each list element as one source.
        extra = (
            load_custom_classes([custom_pairs], builtin, base_class)
            if custom_pairs
            else {}
        )
        self.by_name: Dict[str, Type] = {**builtin, **extra}
        # Built from the raw pairs (not `extra`, which merges same-named classes from
        # different packages and keys by the caller-supplied name).
        self.by_id: Dict[Tuple[str, str], Type] = {
            (package_of(cls), cls.__name__): cls for cls in builtin.values()
        }
        for _, cls in custom_pairs:
            key = (package_of(cls), cls.__name__)
            if key in self.by_id and self.by_id[key] is not cls:
                warnings.warn(
                    f"Estimator '{key[0]}.{key[1]}' is registered by two different classes; "
                    f"preferring the later one.",
                    UserWarning,
                )
            self.by_id[key] = cls
        self.custom_packages: Set[str] = {
            package_of(cls) for _, cls in custom_pairs
        } - {"__main__"}
        # What a bare name can reach (`is_ambiguous`): fixed here, plugins never add to it.
        self._bare_name_ids = frozenset(self.by_id)

    def add_plugin_class(self, cls: Type) -> None:
        """Register a plugin's class by (package, class name) only, unless a class was
        registered for that id already (custom estimators win over a plugin's)."""
        self.by_id.setdefault((package_of(cls), cls.__name__), cls)

    def is_ambiguous(self, name: str) -> bool:
        """Whether more than one registered package has a class with this name, so a file
        without "estimator_package" can't say which one it meant."""
        return sum(1 for _, other in self._bare_name_ids if other == name) > 1


def class_by_name(
    module: ModuleType, name: Any, base: Union[type, Tuple[type, ...]]
) -> Optional[type]:
    """
    The class a file names, if it may be built: the public, concrete class `module.<name>`
    that subclasses `base` (a class or a tuple of them, never one of those itself), else None.
    `name` comes from the file, so it's only looked up as an attribute of the already-imported
    `module`: nothing is imported, and nothing but such a class is returned.
    """
    if not isinstance(name, str) or name.startswith("_"):
        return None
    cls = getattr(module, name, None)
    bases = base if isinstance(base, tuple) else (base,)
    if (
        isinstance(cls, type)
        and issubclass(cls, bases)
        and cls not in bases
        and not inspect.isabstract(cls)
    ):
        return cls
    return None
