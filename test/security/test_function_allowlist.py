"""The function allowlist's rules, with a policy of the test's own.

`resolve_function` gets its policy (allowed roots, trusted modules, what counts as a function,
where to look for a function's module) as parameters, so each rule can be shown without a
serializer. The modules here are made up and registered in `sys.modules`, as if imported.
"""

import sys
import types

import pytest

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers._function_allowlist import (
    find_function_module,
    function_reference,
    is_python_function,
    resolve_function,
)


def _module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _func(module_name, name="f"):
    def f():
        pass

    f.__module__, f.__name__ = module_name, name
    return f


def _resolve(data, roots=("goodpkg",), trusted=()):
    return resolve_function(
        data,
        roots=set(roots),
        is_trusted=lambda m: m in trusted,
        is_function_object=is_python_function,
        candidates=(),
    )


def test_loads_a_function_from_an_imported_module_under_an_allowed_root(monkeypatch):
    f = _func("goodpkg.tools")
    _module(monkeypatch, "goodpkg.tools", f=f)
    assert _resolve({"module": "goodpkg.tools", "name": "f"}) is f


def test_never_imports_an_untrusted_module():
    assert "goodpkg.not_imported" not in sys.modules
    with pytest.raises(DeserializationError, match="not allowed"):
        _resolve({"module": "goodpkg.not_imported", "name": "f"})
    assert "goodpkg.not_imported" not in sys.modules


def test_refuses_a_root_that_is_not_allowed(monkeypatch):
    _module(monkeypatch, "otherpkg", f=_func("otherpkg"))
    with pytest.raises(DeserializationError, match="not allowed"):
        _resolve({"module": "otherpkg", "name": "f"})


def test_refuses_a_reexport_from_a_module_that_is_not_allowed(monkeypatch):
    """Allowed modules re-export functions from elsewhere (sklearn re-exports os.makedirs)."""
    _module(monkeypatch, "goodpkg", makedirs=_func("os", "makedirs"))
    with pytest.raises(DeserializationError, match="is defined in 'os'"):
        _resolve({"module": "goodpkg", "name": "makedirs"})


@pytest.mark.parametrize(
    "data",
    [
        {"module": "goodpkg", "name": "_private"},
        {"module": "goodpkg.__main__", "name": "f"},
        {"module": "goodpkg", "name": "NotAFunction"},
        {"module": ["goodpkg"], "name": "f"},
    ],
    ids=["private", "main", "class", "not-a-string"],
)
def test_refuses_what_isnt_a_public_function(monkeypatch, data):
    _module(monkeypatch, "goodpkg", _private=_func("goodpkg"), NotAFunction=type)
    _module(monkeypatch, "goodpkg.__main__", f=_func("goodpkg.__main__"))
    with pytest.raises(DeserializationError, match="not allowed"):
        _resolve(data)


def test_a_trusted_module_is_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "colorsys", raising=False)
    import colorsys

    loaded = _resolve(
        {"module": "colorsys", "name": "rgb_to_hsv"}, trusted=["colorsys"]
    )
    assert loaded is colorsys.rgb_to_hsv


def test_candidates_are_searched_in_order(monkeypatch):
    f = _func("ignored")
    del f.__module__  # like a SciPy ufunc, which has no __module__
    _module(monkeypatch, "first", f=f)
    _module(monkeypatch, "second", f=f)
    assert find_function_module(f, ("first", "second")) == "first"
    assert find_function_module(f, ("second", "first")) == "second"
    assert function_reference(f, ("second",)) == {"module": "second", "name": "f"}


def test_a_method_of_an_object_cant_be_saved():
    """Only the object's module and the method's name would be saved, not the object."""

    class Scaler:
        def fit_transform(self):
            pass

    with pytest.raises(SerializationError, match="bound method"):
        function_reference(Scaler().fit_transform, ())
