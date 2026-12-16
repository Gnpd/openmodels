"""
Functions that read or write files, download or run code are never loaded from a model file,
even though their packages (numpy, scipy, sklearn) are allowed: a file chooses some of a
function's arguments (a `FunctionTransformer`'s `kw_args`, a partial's keywords), so
`FunctionTransformer(func=dump_svmlight_file, kw_args={"f": path})` would write `path` on
`transform`. They're refused at save too, so no file holds one. See `_denied_function_modules`
and `_denied_functions` in `openmodels.serializers.base` and the mixins.
"""

import functools
import json

import numpy as np
import pytest
import scipy.io
import scipy.sparse
import scipy.special
from sklearn.datasets import dump_svmlight_file
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils import check_array

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError

X = np.random.RandomState(0).rand(4, 3)

DENIED = [
    np.save,
    np.load,
    np.savetxt,
    np.loadtxt,
    np.genfromtxt,
    np.fromfile,
    dump_svmlight_file,
    scipy.io.savemat,
    scipy.io.loadmat,
    scipy.sparse.save_npz,
    scipy.sparse.load_npz,
]
ALLOWED = [np.mean, np.log1p, scipy.special.expit, check_array, mean_squared_error]


def _name(func):
    return f"{getattr(func, '__module__', None) or 'ufunc'}.{func.__name__}"


def _manager():
    return SerializationManager(SklearnSerializer())


def _file_with(func_reference, func_type, kw_args=None):
    """A saved FunctionTransformer whose func the test replaces, as a crafted file would."""
    model = FunctionTransformer(func=np.log1p, kw_args=kw_args).fit(X)
    data = json.loads(_manager().serialize(model))
    data["metadata"].pop("fingerprint")  # crafted: as an attacker would, drop it
    data["params"]["func"] = func_reference
    data["param_types"]["func"] = func_type
    return json.dumps(data)


@pytest.mark.parametrize("func", DENIED, ids=_name)
def test_denied_function_refused_at_save(func):
    with pytest.raises(SerializationError, match="never loaded from a model file"):
        _manager().serialize(FunctionTransformer(func=func))


@pytest.mark.parametrize("func", DENIED, ids=_name)
def test_denied_function_partial_refused_at_save(func):
    with pytest.raises(SerializationError, match="never loaded from a model file"):
        _manager().serialize(FunctionTransformer(func=functools.partial(func)))


@pytest.mark.parametrize(
    "module, name",
    [
        ("numpy", "load"),
        ("numpy", "fromfile"),
        ("sklearn.datasets", "dump_svmlight_file"),
        ("sklearn.datasets._svmlight_format_io", "dump_svmlight_file"),
        ("sklearn.datasets", "fetch_openml"),
        ("scipy.io", "savemat"),
        ("scipy.sparse", "save_npz"),
    ],
)
def test_denied_function_in_a_file_refused(module, name):
    crafted = _file_with({"module": module, "name": name}, "function")
    with pytest.raises(DeserializationError, match="never loaded from a model file"):
        _manager().deserialize(crafted)


@pytest.mark.parametrize("name", ["save", "savez", "savetxt"])
def test_denied_numpy_array_function_in_a_file_refused(name):
    """NumPy 1.25+ saves its array functions under their own tag and loader."""
    if not hasattr(np, name) or type(getattr(np, name)) is type(_name):
        pytest.skip("not an array function in this NumPy")
    crafted = _file_with(
        {"numpy_function": name, "module": "numpy"}, "_ArrayFunctionDispatcher"
    )
    with pytest.raises(DeserializationError, match="never loaded from a model file"):
        _manager().deserialize(crafted)


def test_kw_args_cant_make_a_file_write_one(tmp_path):
    """The case found in review, which loaded and wrote the file in 0.2.4."""
    target = tmp_path / "written.svm"
    crafted = _file_with(
        {"module": "sklearn.datasets", "name": "dump_svmlight_file"},
        "function",
        kw_args={"y": [0, 1, 0, 1], "f": str(target)},
    )
    with pytest.raises(DeserializationError, match="never loaded from a model file"):
        _manager().deserialize(crafted).transform(X)
    assert not target.exists()


@pytest.mark.parametrize("func", ALLOWED, ids=_name)
def test_ordinary_functions_still_load(func):
    model = FunctionTransformer(func=func, validate=False)
    loaded = _manager().deserialize(_manager().serialize(model))
    assert loaded.func is func
