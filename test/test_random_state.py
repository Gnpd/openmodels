"""
Random generators in model files: `np.random.RandomState` (params like `random_state=
RandomState(0)`, fitted attributes like `random_state_` and gradient boosting's `_rng`) and
`np.random.Generator` (HistGradientBoosting's `_feature_subsample_rng`).

A generator's state is an index into its own buffer plus that buffer, and NumPy doesn't check
the index when the state is set: an MT19937 `pos` outside 0-624 (the legacy RandomState is an
MT19937) or a Philox `buffer_pos` outside 0-4 makes the next draw read memory outside the
buffer, and can crash the process. Loading checks every field, so a crafted file is refused.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError
from openmodels.format_registry import FormatRegistry
from test._crafted_subprocess import Crafted, assert_rejected_in_subprocess

FORMATS = sorted(FormatRegistry._converters)
X = np.random.RandomState(0).rand(60, 3)

BIT_GENERATORS = ["MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"]


def _generator(name: str) -> np.random.Generator:
    """A generator part-way through its stream, with a half-used 32-bit buffer (has_uint32)
    and, for Philox, a part-used output buffer, so every state field is exercised."""
    g = np.random.Generator(getattr(np.random, name)(12345))
    g.random(7)
    g.integers(0, 2**32, size=3, dtype=np.uint32)
    return g


def _round_trip(value, format_name):
    """A value inside a param, through a whole model file (params are typed like attributes)."""
    model = KMeans(n_clusters=2, n_init=1)
    model.set_params(random_state=0)
    serializer = SklearnSerializer()
    data = serializer.serialize(model)
    data["params"]["random_state"] = serializer.convert_to_serializable(value)
    data["param_types"]["random_state"] = serializer._get_nested_types(value)
    converter = FormatRegistry.get_converter(format_name)
    manager = SerializationManager(serializer)
    return manager.deserialize(
        converter.serialize_to_format(data), format_name
    ).random_state


def _draws(g: np.random.Generator):
    return (
        g.random(5).tolist(),
        g.integers(0, 2**32, size=5, dtype=np.uint32).tolist(),
        g.integers(0, 2**63, size=3).tolist(),
    )


# ---- Generator round trip ----


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", BIT_GENERATORS)
def test_generator_round_trips_and_draws_the_same(name, format_name):
    original = _generator(name)
    loaded = _round_trip(original, format_name)
    assert type(loaded) is np.random.Generator
    assert type(loaded.bit_generator).__name__ == name
    assert _draws(loaded) == _draws(original)


def test_generator_128_bit_state_survives_msgpack():
    """PCG64's state and increment are 128-bit integers; msgpack holds at most 64 bits."""
    original = _generator("PCG64")
    assert original.bit_generator.state["state"]["state"] >= 2**64
    loaded = _round_trip(original, "msgpack")
    assert loaded.bit_generator.state == original.bit_generator.state


# ---- crafted Generator states ----


def _generator_payload(name: str) -> dict:
    serializer = SklearnSerializer()
    return json.loads(json.dumps(serializer.convert_to_serializable(_generator(name))))


def _load_generator(payload) -> np.random.Generator:
    return SklearnSerializer().convert_from_serializable(payload, "Generator")


def _state(p):
    return p["state"]


CRAFTED_GENERATORS = {
    "mt_pos_huge": ("MT19937", lambda p: _state(p)["state"].__setitem__("pos", 10**8)),
    "mt_pos_negative": ("MT19937", lambda p: _state(p)["state"].__setitem__("pos", -1)),
    "mt_key_short": (
        "MT19937",
        lambda p: _state(p)["state"].__setitem__("key", [1] * 10),
    ),
    "mt_key_out_of_range": (
        "MT19937",
        lambda p: _state(p)["state"].__setitem__("key", [2**33] * 624),
    ),
    "philox_buffer_pos_huge": (
        "Philox",
        lambda p: _state(p).__setitem__("buffer_pos", 10**6),
    ),
    "philox_buffer_pos_negative": (
        "Philox",
        lambda p: _state(p).__setitem__("buffer_pos", -3),
    ),
    "philox_counter_short": (
        "Philox",
        lambda p: _state(p)["state"].__setitem__("counter", [0]),
    ),
    "sfc64_state_short": (
        "SFC64",
        lambda p: _state(p)["state"].__setitem__("state", [0]),
    ),
    "pcg64_state_too_big": (
        "PCG64",
        lambda p: _state(p)["state"].__setitem__("state", str(2**200)),
    ),
    "pcg64_state_negative": (
        "PCG64",
        lambda p: _state(p)["state"].__setitem__("state", -1),
    ),
    "pcg64_state_not_a_number": (
        "PCG64",
        lambda p: _state(p)["state"].__setitem__("state", "0x10"),
    ),
    "pcg64_has_uint32_two": ("PCG64", lambda p: _state(p).__setitem__("has_uint32", 2)),
    "pcg64_missing_inc": ("PCG64", lambda p: _state(p)["state"].pop("inc")),
    "unknown_bit_generator": (
        "PCG64",
        lambda p: p.__setitem__("bit_generator", "RandomState"),
    ),
    "private_bit_generator": (
        "PCG64",
        lambda p: p.__setitem__("bit_generator", "_pickle"),
    ),
    "state_not_a_dict": ("PCG64", lambda p: p.__setitem__("state", [1, 2])),
}


@pytest.mark.parametrize("case", sorted(CRAFTED_GENERATORS))
def test_crafted_generator_state_is_rejected(case):
    name, mutate = CRAFTED_GENERATORS[case]
    payload = _generator_payload(name)
    mutate(payload)
    with pytest.raises(DeserializationError):
        _load_generator(payload)


def test_generator_payload_not_a_dict_is_rejected():
    with pytest.raises(DeserializationError):
        _load_generator("PCG64")


_CHILD = """
import json, sys, warnings
warnings.filterwarnings("ignore")
from openmodels import SklearnSerializer
from openmodels.exceptions import DeserializationError
for case, payload in json.loads(open(sys.argv[1]).read()).items():
    print("BEGIN", case, flush=True)
    try:
        g = SklearnSerializer().convert_from_serializable(payload, "Generator")
    except DeserializationError:
        print("REJECTED", case, flush=True)
        continue
    g.random(100000); g.integers(0, 2**32, size=100000, dtype="uint32")
    print("LOADED", case, flush=True)
"""


def test_crafted_generators_do_not_crash_the_interpreter(tmp_path: Path):
    payloads = {}
    for case, (name, mutate) in sorted(CRAFTED_GENERATORS.items()):
        payload = _generator_payload(name)
        mutate(payload)
        payloads[case] = payload
    manifest = tmp_path / "generators.json"
    manifest.write_text(json.dumps(payloads))
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(manifest)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[1],
    )
    lines = result.stdout.splitlines()
    last = [line for line in lines if line.startswith("BEGIN")][-1:]
    assert result.returncode == 0, f"exit {result.returncode}, last case: {last}"
    assert [line for line in lines if line.startswith("REJECTED")] == [
        f"REJECTED {case}" for case in sorted(CRAFTED_GENERATORS)
    ], (result.stdout + result.stderr)


# ---- RandomState ----


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("pos", [0, 300, 624])
def test_random_state_round_trips_at_any_valid_position(pos, format_name):
    original = np.random.RandomState(0)
    state = list(original.get_state())
    state[2] = pos
    original.set_state(tuple(state))
    original.standard_normal()  # has_gauss=1 with a cached value
    loaded = _round_trip(original, format_name)
    assert loaded.random_sample(5).tolist() == original.random_sample(5).tolist()
    assert loaded.standard_normal(3).tolist() == original.standard_normal(3).tolist()


def _kmeans_with_random_state_param() -> dict:
    model = KMeans(2, n_init=1, random_state=np.random.RandomState(0)).fit(X)
    data = SklearnSerializer().serialize(model)
    assert data["param_types"]["random_state"] == "RandomState"
    return data


def _rs(index, value):
    def mutate(d):
        d["params"]["random_state"][index] = value

    return mutate


CRAFTED_RANDOM_STATES = {
    "random_state_pos_huge": _rs(2, 10**8),
    "random_state_pos_negative": _rs(2, -1),
    "random_state_key_short": _rs(1, [1] * 10),
    "random_state_key_out_of_range": _rs(1, [-1] * 624),
    "random_state_not_mt19937": _rs(0, "PCG64"),
    "random_state_has_gauss_two": _rs(3, 2),
    "random_state_too_short": lambda d: d["params"].__setitem__(
        "random_state", ["MT19937"]
    ),
    "random_state_not_a_list": lambda d: d["params"].__setitem__("random_state", 7),
}


@pytest.mark.parametrize("case", sorted(CRAFTED_RANDOM_STATES))
def test_crafted_random_state_is_rejected(case):
    data = _kmeans_with_random_state_param()
    CRAFTED_RANDOM_STATES[case](data)
    with pytest.raises(DeserializationError):
        SklearnSerializer().deserialize(data)


def test_unmodified_random_state_param_loads_and_refits():
    data = _kmeans_with_random_state_param()
    loaded = SklearnSerializer().deserialize(data)
    original = SklearnSerializer().deserialize(_kmeans_with_random_state_param())
    np.testing.assert_array_equal(
        clone(loaded).fit(X).cluster_centers_, clone(original).fit(X).cluster_centers_
    )


def test_crafted_random_states_do_not_crash_the_interpreter(tmp_path: Path):
    """Refitting a loaded model draws from its random_state param: KMeans.fit(X) does."""
    crafted = []
    for case in sorted(CRAFTED_RANDOM_STATES):
        data = _kmeans_with_random_state_param()
        CRAFTED_RANDOM_STATES[case](data)
        crafted.append(Crafted(case, data, "fit", X))
    assert_rejected_in_subprocess(tmp_path, crafted)
