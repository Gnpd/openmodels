"""
An MLP's optimizer (`_optimizer`, saved with `include_training_state=True`): `SGDOptimizer`
(learning rate, schedule, momentum, velocities) or `AdamOptimizer` (learning rate, betas,
epsilon, step count, first and second moments), each under its class name as type tag.

Loading checks every field, and that the optimizer has one array per weight and bias, each the
same shape: NumPy would broadcast a mismatched one into the update and train a wrong model
without an error.
"""

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError
from openmodels.format_registry import FormatRegistry

FORMATS = sorted(FormatRegistry._converters)
rng = np.random.RandomState(0)
X = rng.rand(80, 4)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

SERIALIZER = SklearnSerializer(include_training_state=True)


def _fitted(solver: str, dtype=np.float64) -> MLPClassifier:
    return MLPClassifier((5, 3), solver=solver, max_iter=20, random_state=0).fit(
        X.astype(dtype), y
    )


def _saved(solver: str) -> dict:
    data = SERIALIZER.serialize(_fitted(solver))
    assert data["attribute_types"]["_optimizer"] == (
        "AdamOptimizer" if solver == "adam" else "SGDOptimizer"
    )
    return data


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("solver", ["adam", "sgd"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_optimizer_round_trips(solver, dtype, format_name):
    model = _fitted(solver, dtype)
    manager = SerializationManager(SERIALIZER)
    loaded = manager.deserialize(manager.serialize(model, format_name), format_name)
    original, restored = model._optimizer, loaded._optimizer
    assert type(restored) is type(original)
    arrays = ("ms", "vs") if solver == "adam" else ("velocities",)
    for key, value in vars(original).items():
        if key in arrays:
            assert len(getattr(restored, key)) == len(value)
            for a, b in zip(getattr(restored, key), value):
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(a, b)
        else:
            assert getattr(restored, key) == value, key


def _opt(data: dict) -> dict:
    return data["attributes"]["_optimizer"]["optimizer"]


def _set(field, value, type_tag=None):
    """Set a field, and its type too: a crafted file controls both."""

    def mutate(d):
        _opt(d)[field] = value
        if type_tag is not None:
            d["attributes"]["_optimizer"]["types"]["dict"][field] = type_tag

    return mutate


def _append_array(field):
    def mutate(d):
        payload = d["attributes"]["_optimizer"]
        payload["optimizer"][field].append([[0.0]])
        payload["types"]["dict"][field].append("ndarray")
        payload["dtypes"][field].append("float64")

    return mutate


def _first_array(field, fn):
    def mutate(d):
        arrays = _opt(d)[field]
        arrays[0] = fn(arrays[0])

    return mutate


CRAFTED = {
    # (solver, mutation)
    "adam_ms_one_short": ("adam", lambda d: _opt(d)["ms"].pop()),
    "adam_vs_extra": ("adam", _append_array("vs")),
    "adam_ms_wrong_shape": (
        "adam",
        _first_array("ms", lambda a: [row[:1] for row in a]),
    ),
    "adam_vs_scalar_shape": ("adam", _first_array("vs", lambda a: [[0.0]])),
    "adam_t_negative": ("adam", _set("t", -1)),
    "adam_t_float": ("adam", _set("t", 1.5, "float")),
    "adam_t_bool": ("adam", _set("t", True, "bool")),
    "adam_beta_string": ("adam", _set("beta_1", "0.9", "str")),
    "adam_epsilon_nan": ("adam", _set("epsilon", float("nan"))),
    "adam_learning_rate_inf": ("adam", _set("learning_rate", float("inf"))),
    "adam_missing_field": ("adam", lambda d: _opt(d).pop("t")),
    "adam_extra_field": ("adam", _set("params", [])),
    "sgd_velocities_short": ("sgd", lambda d: _opt(d)["velocities"].pop()),
    "sgd_velocities_wrong_shape": (
        "sgd",
        _first_array("velocities", lambda a: a[:1]),
    ),
    "sgd_lr_schedule_unknown": ("sgd", _set("lr_schedule", "warp")),
    "sgd_nesterov_not_bool": ("sgd", _set("nesterov", 1, "int")),
    "sgd_momentum_none": ("sgd", _set("momentum", None, "NoneType")),
    "sgd_momentum_none_typed_float": ("sgd", _set("momentum", None)),
    "payload_not_a_dict": (
        "adam",
        lambda d: d["attributes"].__setitem__("_optimizer", [1, 2]),
    ),
}


@pytest.mark.parametrize("case", sorted(CRAFTED))
def test_crafted_optimizer_is_rejected(case):
    solver, mutate = CRAFTED[case]
    data = _saved(solver)
    mutate(data)
    with pytest.raises(DeserializationError):
        SERIALIZER.deserialize(data)


def test_optimizer_type_must_match_the_payload():
    """An SGD payload under the Adam tag (or the reverse) is refused, not half-built."""
    data = _saved("sgd")
    data["attribute_types"]["_optimizer"] = "AdamOptimizer"
    with pytest.raises(DeserializationError):
        SERIALIZER.deserialize(data)


def test_unmodified_files_load_with_either_option():
    """A file with an optimizer loads with the default serializer too (the option only
    controls saving)."""
    for solver in ("adam", "sgd"):
        loaded = SklearnSerializer().deserialize(_saved(solver))
        assert isinstance(loaded._optimizer, (AdamOptimizer, SGDOptimizer))
