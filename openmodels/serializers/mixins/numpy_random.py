"""Random generator state, written and read field by field.

Plain functions `NumpySerializerMixin` calls for RandomState and Generator values. Reading is
security-relevant validation: NumPy doesn't bounds-check a state's buffer index when it's set,
so every field is checked here first.
"""

from typing import Any, Dict

import numpy as np

from openmodels.exceptions import DeserializationError

# Random generator state, field by field. NumPy doesn't check a state's buffer index when it's
# set: an MT19937 `pos` outside 0-624 or a Philox `buffer_pos` outside 0-4 makes the next draw
# read outside the buffer (and can crash the process), so every field is checked on load before
# NumPy sees it. Field specs: ("uint32"|"uint64", length) for an array, ("int", low, high) for a
# bounded integer, ("bigint", bits) for an unsigned integer too wide for msgpack (PCG64's
# 128-bit state and increment), written as a decimal string.
_MT19937_KEY_LENGTH = 624
_PCG64_STATE = {
    "state": {"state": ("bigint", 128), "inc": ("bigint", 128)},
    "has_uint32": ("int", 0, 1),
    "uinteger": ("int", 0, 2**32 - 1),
}
_BIT_GENERATOR_STATE: Dict[str, Dict[str, Any]] = {
    "MT19937": {
        "state": {
            "key": ("uint32", _MT19937_KEY_LENGTH),
            "pos": ("int", 0, _MT19937_KEY_LENGTH),
        }
    },
    "PCG64": _PCG64_STATE,
    "PCG64DXSM": _PCG64_STATE,
    "Philox": {
        "state": {"counter": ("uint64", 4), "key": ("uint64", 2)},
        "buffer": ("uint64", 4),
        "buffer_pos": ("int", 0, 4),
        "has_uint32": ("int", 0, 1),
        "uinteger": ("int", 0, 2**32 - 1),
    },
    "SFC64": {
        "state": {"state": ("uint64", 4)},
        "has_uint32": ("int", 0, 1),
        "uinteger": ("int", 0, 2**32 - 1),
    },
}
_UINT_BITS = {"uint32": 32, "uint64": 64}


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _write_state_field(value: Any, spec: Any) -> Any:
    """A bit generator state field, as `_BIT_GENERATOR_STATE` describes it, in plain values."""
    if isinstance(spec, dict):
        return {key: _write_state_field(value[key], sub) for key, sub in spec.items()}
    if spec[0] in _UINT_BITS:
        return [int(v) for v in np.asarray(value).ravel()]
    if spec[0] == "bigint":
        return str(int(value))
    return int(value)


def _read_state_field(value: Any, spec: Any, where: str) -> Any:
    """Inverse of `_write_state_field`, checking every value against the spec."""

    def invalid(why: str) -> DeserializationError:
        return DeserializationError(f"Invalid random generator state: {where} {why}")

    if isinstance(spec, dict):
        if not isinstance(value, dict) or set(value) != set(spec):
            raise invalid(f"must have exactly the keys {sorted(spec)}")
        return {
            key: _read_state_field(value[key], sub, f"{where}.{key}")
            for key, sub in spec.items()
        }
    kind = spec[0]
    if kind in _UINT_BITS:
        if (
            not isinstance(value, (list, tuple))
            or len(value) != spec[1]
            or not all(_is_int(v) and 0 <= v < 2 ** _UINT_BITS[kind] for v in value)
        ):
            raise invalid(f"must be {spec[1]} {kind} values")
        return np.array(value, dtype=kind)
    if kind == "bigint":
        if (
            not isinstance(value, str)
            or not value.isdigit()
            or not value.isascii()
            or len(value) > 40
            or int(value) >= 2 ** spec[1]
        ):
            raise invalid(f"must be an unsigned {spec[1]}-bit integer, as decimal text")
        return int(value)
    if not _is_int(value) or not spec[1] <= value <= spec[2]:
        raise invalid(f"must be an integer from {spec[1]} to {spec[2]}")
    return int(value)
