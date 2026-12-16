"""
Functions passed as parameters must load as the identical object: NumPy/SciPy ufuncs
(`np.log1p`, `scipy.special.expit`), NumPy array functions (`np.std`, `np.linalg.norm`) and
plain functions. Builtins are outside the function allowlist unless explicitly trusted.
"""

import functools
import importlib
import json

import numpy as np
import pytest
import scipy.fft
import scipy.special
from sklearn.cluster import FeatureAgglomeration
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils import check_array

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError

rng = np.random.RandomState(0)
X = rng.rand(30, 4) + 0.1  # positive, so log1p/logit-friendly transforms are defined
X_UNIT = rng.rand(30, 4) * 0.8 + 0.1  # in (0, 1), for logit


def _roundtrip(model, serializer=None):
    manager = SerializationManager(serializer or SklearnSerializer())
    return manager.deserialize(manager.serialize(model))


def _transformer_roundtrip(func, data=X):
    model = FunctionTransformer(func=func).fit(data)
    loaded = _roundtrip(model)
    assert loaded.func is func
    np.testing.assert_array_equal(loaded.transform(data), model.transform(data))


# ==== ufuncs ====


@pytest.mark.parametrize("func", [np.log1p, np.exp, np.sqrt, np.abs, np.expm1])
def test_numpy_ufunc_roundtrips(func):
    _transformer_roundtrip(func)


@pytest.mark.parametrize("func", [scipy.special.expit, scipy.special.logit])
def test_scipy_ufunc_roundtrips(func):
    _transformer_roundtrip(func, X_UNIT)


@pytest.mark.parametrize(
    "func, inverse_func, y",
    [
        (np.log1p, np.expm1, X @ np.array([1.0, 2.0, 0.5, 3.0])),
        (scipy.special.logit, scipy.special.expit, X_UNIT[:, 0]),
    ],
    ids=["log1p-expm1", "logit-expit"],
)
def test_transformed_target_regressor_roundtrips(func, inverse_func, y):
    model = TransformedTargetRegressor(
        regressor=LinearRegression(), func=func, inverse_func=inverse_func
    ).fit(X, y)
    loaded = _roundtrip(model)
    assert loaded.func is func and loaded.inverse_func is inverse_func
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))


def test_ufunc_written_by_earlier_versions_loads():
    # 0.2.x writes exactly this shape for np.log1p.
    serializer = SklearnSerializer()
    loaded = serializer.convert_from_serializable(
        {"module": "numpy", "name": "log1p"}, "ufunc"
    )
    assert loaded is np.log1p


def test_unlocatable_ufunc_fails_at_save_with_serialization_error():
    vectorized = np.frompyfunc(lambda a: a, 1, 1)  # no __module__, not in numpy/scipy
    with pytest.raises(SerializationError, match="Can't serialize callable"):
        SklearnSerializer().serialize(FunctionTransformer(func=vectorized))


# ==== builtins: refused unless trusted ====


def test_builtin_refused_by_default():
    with pytest.raises(DeserializationError, match="builtins.abs"):
        _roundtrip(FunctionTransformer(func=abs).fit(X))


def test_builtin_allowed_when_trusted():
    trusted = SklearnSerializer(trusted_function_modules=["builtins"])
    loaded = _roundtrip(FunctionTransformer(func=abs).fit(X), trusted)
    assert loaded.func is abs


# ==== re-exports: the function's own module must be allowed ====

# Allowed modules that re-export functions from modules outside the allowlist.
REEXPORTS = [
    ("sklearn.datasets._base", "makedirs"),  # os.makedirs
    ("sklearn.utils._testing", "check_output"),  # subprocess.check_output
    ("scipy._lib.deprecation", "import_module"),  # importlib.import_module
]


def _reexported(module_name, name):
    try:
        func = getattr(importlib.import_module(module_name), name)
    except (ImportError, AttributeError):
        pytest.skip(f"{module_name}.{name} doesn't exist in this version")
    return func


@pytest.mark.parametrize("module_name, name", REEXPORTS)
def test_reexported_function_refused(module_name, name):
    func = _reexported(module_name, name)
    with pytest.raises(DeserializationError, match=f"defined in '{func.__module__}'"):
        SklearnSerializer().convert_from_serializable(
            {"module": module_name, "name": name}, "function"
        )


def test_reexported_function_in_a_file_refused():
    _reexported("sklearn.datasets._base", "makedirs")
    manager = SerializationManager(SklearnSerializer())
    data = json.loads(manager.serialize(FunctionTransformer(func=np.log1p).fit(X)))
    data["metadata"].pop("fingerprint")  # crafted: as an attacker would, drop it
    data["params"]["func"] = {"module": "sklearn.datasets._base", "name": "makedirs"}
    data["param_types"]["func"] = "function"
    with pytest.raises(DeserializationError, match="defined in 'os'"):
        manager.deserialize(json.dumps(data))


@pytest.mark.parametrize("module_name, name", REEXPORTS)
def test_reexported_function_allowed_when_its_module_is_trusted(module_name, name):
    func = _reexported(module_name, name)
    trusted = SklearnSerializer(trusted_function_modules=[func.__module__])
    loaded = trusted.convert_from_serializable(
        {"module": module_name, "name": name}, "function"
    )
    assert loaded is func


# ==== bound methods ====


class _Holder:
    def method(self, x):
        return x

    @classmethod
    def class_method(cls, x):
        return x


@pytest.mark.parametrize("func", [np.random.rand, np.random.normal])
def test_module_level_bound_method_roundtrips(func):
    # np.random.rand is a method of NumPy's global RandomState that numpy.random exposes.
    model = FunctionTransformer(func=func)
    assert _roundtrip(model).func is func


@pytest.mark.parametrize(
    "func",
    [
        FunctionTransformer().fit_transform,
        _Holder().method,
        _Holder.class_method,
        np.random.RandomState(0).rand,
        [].append,
    ],
    ids=[
        "estimator-method",
        "instance-method",
        "classmethod",
        "other-randomstate",
        "builtin-method",
    ],
)
def test_method_of_an_object_fails_at_save(func):
    with pytest.raises(SerializationError, match="Can't serialize bound method"):
        SklearnSerializer().serialize(FunctionTransformer(func=func))


def test_method_written_by_earlier_versions_loads_or_raises():
    # Earlier versions saved any bound method by its module and name, and loaded it as a raw
    # dict. One its module exposes loads; others, which lost their object, raise.
    serializer = SklearnSerializer()
    loaded = serializer.convert_from_serializable(
        {"module": "numpy.random", "name": "rand"}, "method"
    )
    assert loaded is np.random.rand
    with pytest.raises(DeserializationError, match="sklearn.base.fit_transform"):
        serializer.convert_from_serializable(
            {"module": "sklearn.base", "name": "fit_transform"}, "method"
        )


# ==== NumPy array functions ====


@pytest.mark.parametrize(
    "func", [np.mean, np.std, np.clip, np.percentile, np.linalg.norm]
)
def test_numpy_array_function_roundtrips(func):
    model = FunctionTransformer(func=func)
    serialized = json.loads(json.dumps(SklearnSerializer().serialize(model)))
    assert SklearnSerializer().deserialize(serialized).func is func


def test_feature_agglomeration_pooling_func_roundtrips():
    model = FeatureAgglomeration(n_clusters=2, pooling_func=np.std).fit(X)
    loaded = _roundtrip(model)
    assert loaded.pooling_func is np.std
    np.testing.assert_allclose(loaded.transform(X), model.transform(X))


@pytest.mark.parametrize("name, expected", [("std", np.std), ("mean", np.mean)])
def test_array_function_written_by_earlier_versions_loads(name, expected):
    # 0.2.x wrote only the name, no module.
    serializer = SklearnSerializer()
    loaded = serializer.convert_from_serializable(
        {"numpy_function": name}, "_ArrayFunctionDispatcher"
    )
    assert loaded is expected


@pytest.mark.parametrize(
    "value",
    [
        {"numpy_function": "fft"},  # resolves to the np.fft *module*
        {"numpy_function": "_private"},
        {"numpy_function": "std", "module": "notnumpy"},
        {"numpy_function": "ndarray"},  # a class
        {"numpy_function": None},
    ],
)
def test_array_function_refused(value):
    with pytest.raises(DeserializationError, match="Unknown NumPy function"):
        SklearnSerializer().convert_from_serializable(value, "_ArrayFunctionDispatcher")


# ==== functools.partial ====
# HistGradientBoosting with categorical features holds FunctionTransformer(partial(check_array,
# ...)). A partial is saved as its function (through the same allowlist as any function) plus
# its keywords, typed like any other value. Positional args are refused at save and at load:
# a file could use them to fix an argument the estimator never passes, such as a path.


def _partial_roundtrip(func, data=X):
    model = FunctionTransformer(func=func).fit(data)
    loaded = _roundtrip(model)
    assert isinstance(loaded.func, functools.partial)
    np.testing.assert_array_equal(loaded.transform(data), model.transform(data))
    assert loaded.transform(data).dtype == model.transform(data).dtype
    return loaded.func


def test_partial_with_keywords_roundtrips():
    original = functools.partial(
        check_array, dtype=[np.float64], ensure_all_finite=False
    )
    loaded = _partial_roundtrip(original)
    assert loaded.func is check_array
    assert loaded.args == ()
    assert loaded.keywords == original.keywords


def test_partial_with_positional_args_refused_at_save():
    model = FunctionTransformer(func=functools.partial(np.power, 2.0)).fit(X)
    with pytest.raises(SerializationError, match="positional arguments"):
        SerializationManager(SklearnSerializer()).serialize(model)


def test_partial_with_positional_args_in_a_file_refused():
    manager = SerializationManager(SklearnSerializer())
    model = FunctionTransformer(func=functools.partial(np.round, decimals=2)).fit(X)
    data = json.loads(manager.serialize(model))
    data["metadata"].pop("fingerprint")  # crafted: as an attacker would, drop it
    data["params"]["func"]["partial"]["args"] = [2]
    data["params"]["func"]["types"]["dict"]["args"] = ["int"]
    with pytest.raises(DeserializationError, match="positional arguments"):
        manager.deserialize(json.dumps(data))


def test_partial_with_an_array_keyword_keeps_its_dtype():
    bound = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    loaded = _partial_roundtrip(
        functools.partial(np.clip, a_min=None, a_max=bound), data=X.astype(np.float32)
    )
    assert loaded.keywords["a_max"].dtype == np.float32
    np.testing.assert_array_equal(loaded.keywords["a_max"], bound)


def test_partial_of_a_disallowed_function_in_a_file_refused():
    _reexported("sklearn.datasets._base", "makedirs")
    manager = SerializationManager(SklearnSerializer())
    model = FunctionTransformer(func=functools.partial(np.round, decimals=2)).fit(X)
    data = json.loads(manager.serialize(model))
    data["metadata"].pop("fingerprint")  # crafted: as an attacker would, drop it
    data["params"]["func"]["partial"]["func"] = {
        "module": "sklearn.datasets._base",
        "name": "makedirs",
    }
    data["params"]["func"]["types"]["dict"]["func"] = "function"
    with pytest.raises(DeserializationError, match="defined in 'os'"):
        manager.deserialize(json.dumps(data))


# ==== other callable types: uarray, multi-ufuncs, lru_cache wrappers, Cython ====
# They used to save under their class name, which no loader read: the loaded model's func
# was the reference dict, and the first transform raised TypeError.


def _first_of_type(module, type_name):
    for name in dir(module):
        value = getattr(module, name, None)
        if not name.startswith("_") and type(value).__name__ == type_name:
            return value
    return None


_OTHER_CALLABLES = {
    "_Function": scipy.fft.fft,  # uarray: scipy.fft.fft's own type
    "_lru_cache_wrapper": scipy.fft.next_fast_len,
    "MultiUFunc": _first_of_type(scipy.special, "MultiUFunc"),  # newer SciPy only
    "cython_function_or_method": _first_of_type(
        scipy.special, "cython_function_or_method"
    ),
}


@pytest.mark.parametrize("tag", sorted(_OTHER_CALLABLES))
def test_other_callable_types_load_as_the_same_function(tag):
    func = _OTHER_CALLABLES[tag]
    if func is None:
        pytest.skip(f"this SciPy has no {tag}")
    manager = SerializationManager(SklearnSerializer())
    text = manager.serialize(FunctionTransformer(func=func))
    assert json.loads(text)["param_types"]["func"] == tag  # as 0.3 wrote them
    assert manager.deserialize(text).func is func


def test_fft_transformer_works_after_loading():
    model = FunctionTransformer(func=scipy.fft.fft).fit(X)
    loaded = _roundtrip(model)
    assert loaded.func is scipy.fft.fft
    np.testing.assert_array_equal(loaded.transform(X), model.transform(X))


@pytest.mark.parametrize("tag", ["_Function", "_lru_cache_wrapper"])
def test_other_callable_tags_keep_the_denylist(tag):
    manager = SerializationManager(SklearnSerializer())
    data = json.loads(manager.serialize(FunctionTransformer(func=scipy.fft.fft)))
    data["metadata"].pop("fingerprint")  # crafted: as an attacker would, drop it
    data["params"]["func"] = {"module": "scipy.io", "name": "loadmat"}
    data["param_types"]["func"] = tag
    with pytest.raises(DeserializationError, match="loadmat"):
        manager.deserialize(json.dumps(data))


class _CallableObject:
    """A callable that names a real function but isn't one of the function types."""

    __module__ = "scipy.fft"
    __name__ = "fft"

    def __call__(self, X):
        return X


def test_callable_of_an_unloadable_type_fails_at_save():
    with pytest.raises(SerializationError, match="can't be loaded back as functions"):
        SklearnSerializer().serialize(FunctionTransformer(func=_CallableObject()))


@pytest.mark.parametrize(
    "tag, value",
    [
        ("_SomeNewType", {"module": "scipy.fft", "name": "fft"}),
        ("NoneType", {"module": "scipy.fft", "name": "fft"}),
    ],
    ids=["unknown_tag", "NoneType_with_a_value"],
)
def test_a_value_no_loader_reads_is_refused(tag, value):
    """It used to come back as its raw data (here a dict where a function belongs)."""
    manager = SerializationManager(SklearnSerializer())
    data = json.loads(manager.serialize(FunctionTransformer(func=np.log1p)))
    data["metadata"].pop("fingerprint")
    data["params"]["func"] = value
    data["param_types"]["func"] = tag
    with pytest.raises(DeserializationError, match=repr(tag)):
        manager.deserialize(json.dumps(data))
