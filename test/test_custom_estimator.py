import inspect
import warnings

import numpy as np

import pytest
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR as SklearnSVR

from openmodels import SerializationManager
from openmodels.exceptions import SerializationError
from openmodels.serializers.sklearn import _custom_estimator
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


class DummyEstimator:
    pass


class NotEstimator:
    pass


# ==== is_valid_estimator ====


def test_is_valid_estimator_true():
    from sklearn.base import BaseEstimator

    class MyEstimator(BaseEstimator):
        pass

    assert _custom_estimator.is_valid_estimator("MyEstimator", MyEstimator)


def test_is_valid_estimator_false():
    assert not _custom_estimator.is_valid_estimator(123, DummyEstimator)
    assert not _custom_estimator.is_valid_estimator("NotEstimator", NotEstimator)


def test_is_valid_estimator_not_a_class():
    # name ok, but cls is a lambda or None
    assert not _custom_estimator.is_valid_estimator("func", lambda x: x)
    assert not _custom_estimator.is_valid_estimator("none", None)


def test_is_valid_estimator_typeerror():
    # cls is an instance, triggering TypeError inside issubclass
    class Fake:
        pass

    fake_instance = Fake()
    assert not _custom_estimator.is_valid_estimator("FakeInstance", fake_instance)


# ==== normalize_estimators ====


def test_normalize_estimators_list():
    ests = [DummyEstimator, DummyEstimator]
    result = _custom_estimator.normalize_estimators(ests)
    assert result == ests


def test_normalize_estimators_single():
    est = DummyEstimator
    result = _custom_estimator.normalize_estimators(est)
    assert result == [est]


def test_normalize_estimators_tuple_and_set():
    ests_tuple = (DummyEstimator, DummyEstimator)
    ests_set = {DummyEstimator}
    assert _custom_estimator.normalize_estimators(ests_tuple) == list(ests_tuple)
    assert set(_custom_estimator.normalize_estimators(ests_set)) == ests_set


# ==== load_custom_estimators ====


def test_load_custom_estimators_dict():
    from sklearn.base import BaseEstimator

    class MyEstimator(BaseEstimator):
        pass

    custom = {"MyEstimator": MyEstimator}
    all_estimators = {}
    result = _custom_estimator.load_custom_estimators(custom, all_estimators)
    assert "MyEstimator" in result
    assert result["MyEstimator"] is MyEstimator


def test_load_custom_estimators_callable():
    from sklearn.base import BaseEstimator

    class MyEstimator(BaseEstimator):
        pass

    def custom_callable():
        return [("MyEstimator", MyEstimator)]

    all_estimators = {}
    result = _custom_estimator.load_custom_estimators(custom_callable, all_estimators)
    assert "MyEstimator" in result
    assert result["MyEstimator"] is MyEstimator


def test_load_custom_estimators_invalid():
    def bad_callable():
        return [("Bad", NotEstimator)]

    all_estimators = {}
    result = _custom_estimator.load_custom_estimators(bad_callable, all_estimators)
    assert result == {}


def test_load_custom_estimators_callable_raises():
    # Covers line 36-38: callable raises exception
    def bad_callable():
        raise ValueError("fail")

    all_estimators = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = _custom_estimator.load_custom_estimators(bad_callable, all_estimators)
        assert result == {}
        assert any("Failed to call" in str(x.message) for x in w)


def test_load_custom_estimators_callable_returns_none():
    # Covers line 41: callable returns None
    def none_callable():
        return None

    all_estimators = {}
    result = _custom_estimator.load_custom_estimators(none_callable, all_estimators)
    assert result == {}


def test_load_custom_estimators_item_unpack_fail():
    # Covers lines 51-55: bad iterable unpacking
    def weird_callable():
        return [["badformat"]]

    all_estimators = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = _custom_estimator.load_custom_estimators(
            weird_callable, all_estimators
        )
        assert result == {}
        assert any("Unexpected" in str(x.message) for x in w)


def test_load_custom_estimators_conflict_warning():
    # Covers line 61: estimator name conflict
    from sklearn.base import BaseEstimator

    class MyEstimator(BaseEstimator):
        pass

    def custom_callable():
        return [("MyEstimator", MyEstimator)]

    all_estimators = {"MyEstimator": object}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = _custom_estimator.load_custom_estimators(
            custom_callable, all_estimators
        )
        assert "MyEstimator" in result
        assert any("conflicts" in str(x.message) for x in w)


def test_is_valid_estimator_typeerror_branch(monkeypatch):
    # Force inspect.isclass to return True so code reaches issubclass
    monkeypatch.setattr(inspect, "isclass", lambda x: True)

    # Passing an instance so issubclass(...) raises TypeError
    class Dummy:
        pass

    dummy_instance = Dummy()
    result = _custom_estimator.is_valid_estimator("BadEstimator", dummy_instance)
    assert result is False


# ==== (name, class) pairs ====


class PairEstimatorA(BaseEstimator):
    pass


class PairEstimatorB(BaseEstimator):
    pass


def _pair_sources():
    return [("PairEstimatorB", PairEstimatorB)]


def _registered(serializer):
    return {
        name: cls
        for name, cls in serializer._by_name.items()
        if cls in (PairEstimatorA, PairEstimatorB)
    }


def _no_warnings(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


@pytest.mark.parametrize(
    "custom",
    [
        [("PairEstimatorA", PairEstimatorA), ("PairEstimatorB", PairEstimatorB)],
        (("PairEstimatorA", PairEstimatorA), ("PairEstimatorB", PairEstimatorB)),
        [("PairEstimatorA", PairEstimatorA), _pair_sources],
        [["PairEstimatorA", PairEstimatorA], {"PairEstimatorB": PairEstimatorB}],
    ],
    ids=["list_of_pairs", "tuple_of_pairs", "pair_and_callable", "list_pair_and_dict"],
)
def test_serializer_registers_pairs(custom):
    serializer = _no_warnings(lambda: SklearnSerializer(custom_estimators=custom))
    assert _registered(serializer) == {
        "PairEstimatorA": PairEstimatorA,
        "PairEstimatorB": PairEstimatorB,
    }


def test_serializer_registers_single_pair():
    serializer = _no_warnings(
        lambda: SklearnSerializer(custom_estimators=("PairEstimatorA", PairEstimatorA))
    )
    assert _registered(serializer) == {"PairEstimatorA": PairEstimatorA}


@pytest.mark.parametrize(
    "custom",
    [
        _pair_sources,
        {"PairEstimatorB": PairEstimatorB},
        [{"PairEstimatorA": PairEstimatorA}, {"PairEstimatorB": PairEstimatorB}],
        [lambda: [("PairEstimatorA", PairEstimatorA)], _pair_sources],
    ],
    ids=["callable", "dict", "list_of_dicts", "list_of_callables"],
)
def test_existing_source_forms_still_register(custom):
    serializer = _no_warnings(lambda: SklearnSerializer(custom_estimators=custom))
    expected = {"PairEstimatorB": PairEstimatorB}
    if not callable(custom) and not isinstance(custom, dict):
        expected["PairEstimatorA"] = PairEstimatorA
    assert _registered(serializer) == expected


def test_normalize_estimators_wraps_pairs():
    pair_a = ("PairEstimatorA", PairEstimatorA)
    assert _custom_estimator.normalize_estimators(pair_a) == [[pair_a]]
    assert _custom_estimator.normalize_estimators([pair_a, _pair_sources]) == [
        [pair_a],
        _pair_sources,
    ]


def test_pair_with_invalid_class_is_skipped_silently():
    result = _no_warnings(
        lambda: _custom_estimator.load_custom_estimators([("Bad", NotEstimator)], {})
    )
    assert result == {}


@pytest.mark.parametrize(
    "element", [42, ["badformat"]], ids=["not_iterable", "not_a_pair"]
)
def test_malformed_element_warns(element):
    with pytest.warns(UserWarning, match="Unexpected custom_estimator format"):
        result = _custom_estimator.load_custom_estimators(
            [("PairEstimatorA", PairEstimatorA), element], {}
        )
    assert result == {"PairEstimatorA": PairEstimatorA}


# ==== values without a handler are refused at save ====


class OpaqueState:
    """An object openmodels has no handler for."""


class HoldsOpaqueState(BaseEstimator):
    def fit(self, X=None, y=None):
        self.state_ = OpaqueState()
        return self


def _opaque_manager():
    return SerializationManager(
        SklearnSerializer(custom_estimators={"HoldsOpaqueState": HoldsOpaqueState})
    )


@pytest.mark.parametrize("format_name", ["json", "pickle", "msgpack", "yaml"])
def test_attribute_without_handler_is_refused_on_every_format(format_name):
    # Pickle used to store the object silently; JSON/msgpack/YAML failed with a raw TypeError.
    if format_name in ("msgpack", "yaml"):
        pytest.importorskip(format_name)
    with pytest.raises(
        SerializationError,
        match=r"Can't serialize HoldsOpaqueState\.state_ \(.*\.OpaqueState\): no handler",
    ):
        _opaque_manager().serialize(HoldsOpaqueState().fit(), format_name=format_name)


def test_value_without_handler_is_refused_inside_containers():
    model = HoldsOpaqueState().fit()
    model.state_ = {"nested": [1, OpaqueState()]}
    with pytest.raises(SerializationError, match=r"HoldsOpaqueState\.state_"):
        _opaque_manager().serialize(model, format_name="pickle")


def test_refusal_names_the_innermost_estimator():
    pipeline = Pipeline([("scale", StandardScaler()), ("opaque", HoldsOpaqueState())])
    pipeline.fit([[0.0], [1.0]])
    with pytest.raises(SerializationError) as exc_info:
        _opaque_manager().serialize(pipeline, format_name="pickle")
    message = str(exc_info.value)
    assert "HoldsOpaqueState.state_" in message
    assert "Pipeline." not in message


# ==== ATTRIBUTE_EXCEPTIONS apply only to scikit-learn classes and their subclasses ====


class PLSRegression(BaseEstimator):
    """Not scikit-learn's PLSRegression: only its name matches (as chemotools' does)."""

    def fit(self, X=None, y=None):
        self.coef_ = np.ones(2)
        self._x_mean = np.zeros(2)  # one of scikit-learn PLSRegression's private names
        return self


class SVR(SklearnSVR):
    """A subclass of scikit-learn's SVR with the same name, in another package."""


class MySVR(SklearnSVR):
    """A subclass of scikit-learn's SVR with another name."""


def test_same_name_non_sklearn_class_gets_no_attribute_exceptions():
    serializer = SklearnSerializer(custom_estimators={"PLSRegression": PLSRegression})
    attributes = serializer.serialize(PLSRegression().fit())["attributes"]
    assert "coef_" in attributes
    assert "_x_mean" not in attributes


@pytest.mark.filterwarnings("ignore:Estimator 'SVR' conflicts with built-in one")
@pytest.mark.parametrize("cls", [SVR, MySVR], ids=["same_name", "other_name"])
@pytest.mark.parametrize("format_name", ["json", "pickle"])
def test_sklearn_subclass_gets_its_parents_attribute_exceptions(cls, format_name):
    X = np.arange(20.0).reshape(10, 2)
    y = np.arange(10.0)
    model = cls().fit(X, y)
    manager = SerializationManager(
        SklearnSerializer(custom_estimators={cls.__name__: cls})
    )
    data = manager.serialize(model, format_name=format_name)
    loaded = manager.deserialize(data, format_name=format_name)
    assert type(loaded) is cls
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
