"""The shared serializer layer doesn't import scikit-learn.

`openmodels/serializers/` holds two layers: the shared one (every module outside
`serializers/sklearn/`), meant for any framework, and the scikit-learn one. Shared modules
must not import `sklearn` or `openmodels.serializers.sklearn`, not even inside a function, so
the check walks the whole syntax tree (`ast.walk`), not just the top-level statements.

Only static imports are checked. The function allowlist (`base.py`) imports modules named in a
file at runtime, `sklearn` among them when allowed; that's data, not a dependency.

`serializers/__init__.py` is exempt: it's the package's public entry point, whose job is to
expose `SklearnSerializer`, not shared code.
"""

import ast
from pathlib import Path

import pytest

import openmodels.serializers as serializers_pkg

PACKAGE = "openmodels.serializers"
ROOT = Path(serializers_pkg.__file__).parent
FORBIDDEN = ("sklearn", "openmodels.serializers.sklearn")
EXEMPT = {"__init__.py": "public entry point that re-exports SklearnSerializer"}


def _module_name(path):
    parts = path.relative_to(ROOT).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join((PACKAGE,) + parts)


def _resolve(node, module_name, is_package):
    """The absolute module names an import statement loads."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    # `from . import x` in package a.b names a.b.x; in module a.b.c it names a.b.x.
    base = module_name.split(".")
    if node.level:
        base = base[: len(base) - node.level + (1 if is_package else 0)]
        target = ".".join(base + ([node.module] if node.module else []))
    else:
        target = node.module
    if node.module is None:  # `from . import x`: each x may be a submodule
        return [f"{target}.{alias.name}" for alias in node.names]
    return [target]


def forbidden_imports(source, module_name, is_package=False, forbidden=FORBIDDEN):
    """(line, imported module) for every import of a forbidden module in `source`."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in _resolve(node, module_name, is_package):
                if any(name == f or name.startswith(f + ".") for f in forbidden):
                    found.append((node.lineno, name))
    return found


def _shared_modules():
    return sorted(
        p
        for p in ROOT.rglob("*.py")
        if "sklearn" not in p.relative_to(ROOT).parts[:-1]
        and str(p.relative_to(ROOT)) not in EXEMPT
    )


@pytest.mark.parametrize(
    "path", _shared_modules(), ids=lambda p: str(p.relative_to(ROOT))
)
def test_shared_module_does_not_import_sklearn(path):
    found = forbidden_imports(
        path.read_text(encoding="utf-8"),
        _module_name(path),
        is_package=path.name == "__init__.py",
    )
    assert found == [], f"{path.relative_to(ROOT)} imports {found}"


def test_shared_layer_is_not_empty():
    """Guards the module discovery itself: an empty list would pass vacuously."""
    assert "base.py" in {p.name for p in _shared_modules()}


@pytest.mark.parametrize(
    "source",
    [
        "import sklearn",
        "import sklearn.base as b",
        "from sklearn.base import BaseEstimator",
        "def f():\n    from sklearn.base import BaseEstimator",
        "class C:\n    def m(self):\n        import sklearn.utils",
        "from openmodels.serializers.sklearn import sklearn_serializer",
        "from .sklearn.sklearn_serializer import SklearnSerializer",
        "from . import sklearn",
    ],
)
def test_check_catches_forbidden_imports(source):
    """The check itself works, including imports inside functions and relative ones."""
    assert forbidden_imports(source, "openmodels.serializers.base") != []


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np",
        "import sklearnish",
        "from openmodels.exceptions import SerializationError",
        "from . import base",
        "from .mixins.numpy import NumpySerializerMixin",
        "ROOTS = {'numpy', 'scipy', 'sklearn'}",
    ],
)
def test_check_allows_other_imports(source):
    assert forbidden_imports(source, "openmodels.serializers.base") == []


def test_exempt_entry_point_really_imports_sklearn():
    """The exemption is still needed: if __init__.py stops re-exporting the sklearn
    serializer, drop it from EXEMPT."""
    init = ROOT / "__init__.py"
    found = forbidden_imports(
        init.read_text(encoding="utf-8"), PACKAGE, is_package=True
    )
    assert found != []


# The engine and the function allowlist know no library at all: NumPy's and SciPy's types,
# tags and function roots come from their mixins (openmodels.serializers.mixins).
PURE_PYTHON = ("base.py", "_function_allowlist.py")


@pytest.mark.parametrize("name", PURE_PYTHON)
def test_engine_imports_no_library(name):
    found = forbidden_imports(
        (ROOT / name).read_text(encoding="utf-8"),
        _module_name(ROOT / name),
        forbidden=FORBIDDEN + ("numpy", "scipy", "openmodels.serializers.mixins"),
    )
    assert found == [], f"{name} imports {found}"
