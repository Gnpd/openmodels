"""
Options sweep (opt-in: `pytest -m sweep`, or `task test:sweep`): every estimator's options, one
at a time, through save -> load on every format, with the same inference-parity comparison as
`test_inference_parity.py`.

The parity test proves estimators work at their defaults. This proves their options do: for
each param scikit-learn constrains to string options (`StrOptions`), every other non-deprecated
value; for each boolean param, the flipped value. One param at a time doesn't cover
combinations (e.g. loss="quantile" with a quantile=...), and a value that needs a companion
param or other data fails at `fit` and is reported as skipped, not tested (backlog 0.3.4).

Slow (minutes), so it's deselected by default and runs in the scikit-learn compatibility
workflow on every supported scikit-learn version.
"""

import copy
import inspect
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
from sklearn.utils._param_validation import StrOptions

from openmodels.core import SerializationManager
from openmodels.serializers.sklearn.sklearn_serializer import (
    ALL_ESTIMATORS,
    SklearnSerializer,
)
from test.test_inference_parity import (
    ESTIMATOR_NAMES,
    FORMATS,
    INFERENCE_CALLS,
    _assert_same,
    _construct,
    _data_for,
    _has_method,
    _normalize,
)

pytestmark = [pytest.mark.sweep, pytest.mark.filterwarnings("ignore")]

# Configurations that fail after loading for an understood reason:
# (estimator, param, value) -> reason. Each must still fail; once it passes, the test asks for
# the entry to be removed.
KNOWN_GAPS: Dict[Tuple[str, str, Any], str] = {}


def _options(cls: type) -> List[Tuple[str, Any]]:
    """(param, value) pairs to try: every non-default, non-deprecated StrOptions value, and the
    flipped value of each boolean param."""
    constraints = getattr(cls, "_parameter_constraints", {})
    defaults = {
        name: p.default
        for name, p in inspect.signature(cls.__init__).parameters.items()
        if name != "self"
    }
    pairs = []
    for param, param_constraints in constraints.items():
        if param not in defaults:
            continue
        default = defaults[param]
        values = set()
        for constraint in param_constraints:
            if isinstance(constraint, StrOptions):
                values |= set(constraint.options) - set(constraint.deprecated)
            elif constraint == "boolean" and isinstance(default, bool):
                values.add(not default)
        values.discard(default)
        pairs += [(param, value) for value in sorted(values, key=repr)]
    return pairs


CONFIGURATIONS = [
    (name, param, value)
    for name in ESTIMATOR_NAMES
    for param, value in _options(ALL_ESTIMATORS[name])
]


def _fit(name: str, param: str, value: Any) -> tuple:
    estimator = _construct(name)
    estimator.set_params(**{param: value})
    # A copy: options like copy=False change the data in place, and _data_for hands out the
    # parity test's module-level arrays, shared by every test.
    data = copy.deepcopy(_data_for(name, estimator))
    try:
        try:
            estimator.fit(*data.fit_args)
        except TypeError:  # fit(X) only
            estimator.fit(data.fit_args[0])
    except Exception as e:
        pytest.skip(f"fit failed (backlog 0.3.4): {type(e).__name__}: {str(e)[:150]}")
    return estimator, data


def _check(method: str, original: Any, loaded: Any, data: SimpleNamespace) -> None:
    """As test_inference_parity's _check_method, but each call gets its own copy of the data,
    so an in-place option (copy=False) can't change the input between the two calls."""
    has = _has_method(original, method)
    assert _has_method(loaded, method) == has, f"available: loaded {not has}"
    if not has:
        return
    call = INFERENCE_CALLS[method]
    try:
        expected = _normalize(call(original, copy.deepcopy(data)))
    except Exception as e:
        with pytest.raises(type(e)):
            _normalize(call(loaded, copy.deepcopy(data)))
        return
    _assert_same(call(loaded, copy.deepcopy(data)), expected)


@pytest.mark.parametrize(
    "name, param, value",
    CONFIGURATIONS,
    ids=[f"{n}-{p}={v!r}" for n, p, v in CONFIGURATIONS],
)
def test_option_survives_save_and_load(name: str, param: str, value: Any):
    pristine, data = _fit(name, param, value)
    known = KNOWN_GAPS.get((name, param, value))
    failures = []
    for format_name in FORMATS:
        manager = SerializationManager(SklearnSerializer())
        try:
            loaded_pristine = manager.deserialize(
                manager.serialize(pristine, format_name), format_name
            )
        except Exception as e:
            failures.append(f"[{format_name}] save/load: {type(e).__name__}: {e}")
            continue
        for method in INFERENCE_CALLS:
            original = copy.deepcopy(pristine)
            loaded = copy.deepcopy(loaded_pristine)
            try:
                _check(method, original, loaded, data)
            except Exception as e:
                failures.append(
                    f"[{format_name}] {method}: {type(e).__name__}: {str(e)[:200]}"
                )

    if known is not None:
        assert failures, f"KNOWN_GAPS entry now passes, remove it: {known}"
        return
    assert (
        not failures
    ), f"{name}({param}={value!r}) differs after loading:\n  " + "\n  ".join(
        failures[:10]
    )


def test_known_gaps_are_swept_configurations():
    configurations = set(CONFIGURATIONS)
    stray = [key for key in KNOWN_GAPS if key not in configurations]
    assert not stray, f"KNOWN_GAPS entries the sweep never runs: {stray}"
