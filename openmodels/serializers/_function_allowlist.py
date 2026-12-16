"""Which functions a model file may name, and how they're found. Security-relevant.

A saved function is a reference, `{"module": ..., "name": ...}`. The file is untrusted, so
loading one never imports a module the user didn't trust and never returns anything but a
function. The policy is the caller's, passed in as parameters, so the rules here can be read
and tested on their own:

- `roots`: top-level packages whose already-imported modules may provide functions. The
  serializer's mixins contribute them (NumPy "numpy", SciPy "scipy", scikit-learn "sklearn").
- `is_trusted`: modules the user explicitly trusted, which may be imported.
- `is_function_object`: what counts as a function (NumPy adds its ufuncs).
- `candidates`: modules searched for a function that doesn't record its own `__module__`
  (SciPy's ufuncs, e.g. scipy.special.expit), in order. Only already-imported ones.
- `is_denied`: functions refused even in an allowed or trusted package, because a file can
  choose their arguments (a partial's, a `FunctionTransformer`'s `kw_args`): ones that read
  or write files, download, or run code (`np.save`, `np.load`, `sklearn.datasets`,
  `numpy.ctypeslib`, ...). The mixins list them.
"""

import importlib
import inspect
import sys
from types import ModuleType
from typing import Any, Callable, Collection, Dict, Optional, Sequence

from openmodels.exceptions import DeserializationError, SerializationError


def is_python_function(obj: Any) -> bool:
    """A plain function, a builtin, or a bound method (e.g. np.random.rand)."""
    return inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.ismethod(obj)


def is_bound_method(obj: Any) -> bool:
    """A method bound to an object: a Python method, or a builtin whose `__self__` is an
    object rather than its module (NumPy before 1.25 makes RandomState's methods builtins).
    """
    owner = getattr(obj, "__self__", None)
    return inspect.ismethod(obj) or (
        inspect.isbuiltin(obj)
        and owner is not None
        and not isinstance(owner, ModuleType)
    )


def find_function_module(func: Any, candidates: Sequence[str]) -> Optional[str]:
    """Name of the module (among `candidates`, in order) that exposes `func` under its own
    `__name__`, or None."""
    name = getattr(func, "__name__", None)
    if not isinstance(name, str):
        return None
    for module_name in candidates:
        if getattr(sys.modules.get(module_name), name, None) is func:
            return module_name
    return None


def function_reference(func: Callable, candidates: Sequence[str]) -> Dict[str, str]:
    """A function as the module and name it's saved by."""
    name = getattr(func, "__name__", None)
    module = getattr(func, "__module__", None) or find_function_module(func, candidates)
    # A bound method can only be saved by name when its module exposes that very method
    # (np.random.rand is the global RandomState's); otherwise the object it's bound to,
    # e.g. a fitted scaler's fit_transform, would be lost.
    if (
        isinstance(name, str)
        and is_bound_method(func)
        and (module is None or getattr(sys.modules.get(module), name, None) is not func)
    ):
        raise SerializationError(
            f"Can't serialize bound method {func!r}: only functions a module exposes by "
            f"name can be saved, not methods of an object"
        )
    if not isinstance(name, str) or module is None:
        raise SerializationError(
            f"Can't serialize callable {func!r}: it has no importable module and name"
        )
    return {"module": module, "name": name}


def resolve_function(
    data: Dict[str, str],
    roots: Collection[str],
    is_trusted: Callable[[str], bool],
    is_function_object: Callable[[Any], bool],
    candidates: Sequence[str],
    is_denied: Callable[[Any, Optional[str]], bool] = lambda obj, module: False,
    import_module: Callable[[str], ModuleType] = importlib.import_module,
) -> Callable:
    """
    The function a saved reference names, if the policy allows it.

    The file names the module, so it is untrusted: the function is only looked up in a
    module that is already imported and belongs to an allowed top-level package (`roots`),
    and only modules the user explicitly trusted (`is_trusted`) may be imported. Importing an
    arbitrary module would run its import-time side effects. Private names, ``__main__``
    modules and anything that isn't a function (`is_function_object`) are refused.

    The function's own module (its ``__module__``) must be allowed the same way, since
    allowed modules re-export functions from elsewhere: sklearn.datasets._base.makedirs
    is os.makedirs, and sklearn.utils._testing.check_output is subprocess.check_output.

    Last, `is_denied` refuses a function by its object or by its own module, whatever the user
    trusted. The module the file names doesn't matter: a re-export is the same function.

    `import_module` is how a trusted module is imported; `openmodels.inspect` passes a lookup
    in `sys.modules` so it never imports anything.
    """
    module_name, name = data.get("module"), data.get("name")
    obj: Any = None
    if (
        isinstance(module_name, str)
        and isinstance(name, str)
        and not name.startswith("_")
        and "__main__" not in module_name.split(".")
    ):
        module: Optional[ModuleType] = None
        if is_trusted(module_name):
            module = import_module(module_name)
        elif module_name.split(".")[0] in roots:
            module = sys.modules.get(module_name)
        obj = getattr(module, name, None) if module is not None else None
    if not is_function_object(obj):
        raise DeserializationError(
            f"function '{module_name}.{name}' is not allowed; pass "
            f"trusted_function_modules=[...] to permit it"
        )
    own_module = getattr(obj, "__module__", None) or find_function_module(
        obj, candidates
    )
    if not (
        isinstance(own_module, str)
        and "__main__" not in own_module.split(".")
        and (is_trusted(own_module) or own_module.split(".")[0] in roots)
    ):
        raise DeserializationError(
            f"function '{module_name}.{name}' is defined in '{own_module}', which is "
            f"not allowed; pass trusted_function_modules=[...] to permit it"
        )
    if is_denied(obj, own_module):
        raise DeserializationError(
            f"function '{module_name}.{name}' is never loaded from a model file: it reads "
            f"or writes files, downloads or runs code, with arguments the file could choose"
        )
    return obj
