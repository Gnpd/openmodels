"""
Package-agnostic round-trip harness for third-party scikit-learn-compatible packages used through
``custom_estimators``.

A package plugs in with one ``PackageSpec``: how to discover its estimators, how to construct the
ones that need constructor arguments, what data to fit them on, and which failures are known. The
test module for that package then parametrizes ``check_roundtrip_parity`` over
``estimator_cases(spec)`` and every format.

Each failure is meant to be triaged into ``spec.known_gaps`` with an owner:

- ``"upstream"``: the package breaks a scikit-learn convention openmodels relies on (logic in
  ``__init__``, fitted state set outside ``fit``, ...) - report it to the package.
- ``"openmodels"``: openmodels lacks support for a value type the package legitimately uses - add a
  handler in openmodels, with a regression test in the core suite.

Known gaps are strict where openmodels owns them: once one passes, the test asks for the entry to
be removed. An upstream gap that passes (the package fixed it, e.g. in an unreleased version) skips
the test instead, naming it, so the same list works with the package's release and its development
version: remove the entry once a release has the fix. A gap may also name an estimator the
installed version doesn't have yet, if ``spec.newer_estimators`` lists it. A gap with a ``match``
also fails the test when the check fails differently (e.g. a raw ``TypeError`` instead of
openmodels' ``SerializationError``).

The first check, ``"roundtrip"``, saves and loads the fitted estimator. When it fails, nothing
else can be compared, so the other checks of that case don't run.

The method comparison reuses ``openmodels.utils._inference`` (``INFERENCE_CALLS``,
``NOT_INFERENCE`` and the comparison helpers), so third-party estimators are held to exactly the
same standard as scikit-learn's own.

``check_conventions`` runs the public checks a package author would run
(``openmodels.utils.estimator_checks.check_estimator``) on each case, on scikit-learn's check
data rather than the package's, and classifies each failure itself:

- ``check_inference_state_is_public`` fails: the estimator keeps state inference needs outside
  its params and public ``*_`` attributes, a convention break -> ``"upstream"``.
- ``check_estimators_openmodels`` refuses a value type: a type from NumPy, SciPy, scikit-learn or
  the standard library is one openmodels should handle -> ``"openmodels"``; a type of the
  package's own (a solver or helper object) belongs in public arrays instead -> ``"upstream"``.
- ``check_estimators_openmodels`` fails otherwise: a consequence of the convention break when
  ``check_inference_state_is_public`` failed too -> ``"upstream"``, else ``"openmodels"``.

A known gap on one of these checks must have the owner the classification gives.
"""

import copy
import inspect
import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from openmodels.core import SerializationManager
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer
from openmodels.utils import estimator_checks as om
from openmodels.utils._inference import (
    INFERENCE_CALLS,
    NOT_INFERENCE,
    _assert_same,
    _check_method,
    _has_method,
)
from test.roundtrip.test_inference_parity import FORMATS, _positional_args

__all__ = ["CHECKS", "CONVENTION_CHECKS", "FORMATS", "Gap", "PackageSpec", "Case"]

Call = Callable[[Any, SimpleNamespace], Any]
# (estimator name, check) where check is one of CHECKS or an inference method name.
GapKey = Tuple[str, str]

CHECKS = ("roundtrip", "params", "attributes")
# The public checks check_conventions runs, in the order check_estimator runs them.
CONVENTION_CHECKS = (
    "check_inference_methods_known",
    "check_inference_state_is_public",
    "check_estimators_openmodels",
)


@dataclass(frozen=True)
class Gap:
    reason: str
    owner: Literal["upstream", "openmodels"]
    link: Optional[str] = None
    # A regex the failure ("ExceptionName: message") must match, so a gap can't hide a
    # different failure of the same check.
    match: Optional[str] = None

    def __str__(self) -> str:
        link = f" ({self.link})" if self.link else ""
        return f"[{self.owner}] {self.reason}{link}"


@dataclass
class PackageSpec:
    name: str
    # Returns (name, class) pairs. Passed as is to SklearnSerializer(custom_estimators=...), so
    # the suite exercises exactly what a user of the package would write.
    discover: Callable[[], List[Tuple[str, type]]]
    # Data for one estimator: X, y, fit_args and any extra fields the call overrides read.
    data: Callable[[BaseEstimator], SimpleNamespace]
    # name -> {variant id -> factory of constructor kwargs}. Factories, so fitted sub-models are
    # built fresh for each case. Classes absent here are constructed with no arguments.
    constructor_args: Dict[str, Dict[str, Callable[[], Dict[str, Any]]]] = field(
        default_factory=dict
    )
    # Inference methods the package adds on top of INFERENCE_CALLS.
    extra_calls: Dict[str, Call] = field(default_factory=dict)
    # Public non-inference methods the package adds on top of NOT_INFERENCE: name -> why.
    extra_not_inference: Dict[str, str] = field(default_factory=dict)
    # (estimator name, method) -> call, for estimators whose method needs other arguments.
    call_overrides: Dict[GapKey, Call] = field(default_factory=dict)
    known_gaps: Dict[GapKey, Gap] = field(default_factory=dict)
    # Estimators known gaps may name although the installed version doesn't have them (added
    # after the package's latest release): name -> when it was added, for the reader.
    newer_estimators: Dict[str, str] = field(default_factory=dict)
    # A warning from `discover` matching this means part of the package was skipped (e.g. an
    # optional dependency is missing), so coverage would drop silently.
    skipped_warning: Optional[str] = None
    # The extra fields the calls read (beyond X and y), for check_conventions' data: X, y ->
    # {field: value}.
    check_data: Callable[[Any, Any], Dict[str, Any]] = lambda X, y: {}

    @property
    def calls(self) -> Dict[str, Call]:
        return {**INFERENCE_CALLS, **self.extra_calls}

    @property
    def not_inference(self) -> Dict[str, str]:
        return {**NOT_INFERENCE, **self.extra_not_inference}


@dataclass(frozen=True)
class Case:
    name: str
    cls: type
    variant: str
    kwargs_factory: Callable[[], Dict[str, Any]]

    @property
    def id(self) -> str:
        return self.name if self.variant == "default" else f"{self.name}-{self.variant}"


# ==== discovery ====


def discover_strict(spec: PackageSpec) -> Tuple[List[Tuple[str, type]], List[str]]:
    """The discovered estimators, plus the messages of warnings saying part of the package was
    skipped."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimators = list(spec.discover())
    skipped = [
        str(w.message)
        for w in caught
        if spec.skipped_warning and re.search(spec.skipped_warning, str(w.message))
    ]
    return estimators, skipped


def required_params(cls: type) -> List[str]:
    """Constructor parameters without a default (``*args``/``**kwargs`` don't count)."""
    return [
        p.name
        for p in inspect.signature(cls.__init__).parameters.values()
        if p.name != "self"
        and p.default is p.empty
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


def estimator_cases(spec: PackageSpec) -> List[Case]:
    cases = []
    for name, cls in discover_strict(spec)[0]:
        variants = spec.constructor_args.get(name) or {"default": dict}
        for variant, factory in variants.items():
            cases.append(Case(name, cls, variant, factory))
    return cases


def unknown_gap_keys(spec: PackageSpec) -> List[GapKey]:
    """Known gaps that name no check, or no case of the installed version (an estimator listed
    in ``spec.newer_estimators`` may be missing)."""
    ids = {case.id for case in estimator_cases(spec)}
    checks = set(CHECKS) | set(CONVENTION_CHECKS) | set(spec.calls)
    return [
        (name, check)
        for name, check in spec.known_gaps
        if check not in checks
        or (name not in ids and name.split("-", 1)[0] not in spec.newer_estimators)
    ]


def _report_stale(case_id: str, stale: List[Tuple[str, Gap]]) -> None:
    """Fail for known gaps openmodels owns that now pass."""
    ours = [f"{check} ({gap})" for check, gap in stale if gap.owner == "openmodels"]
    assert not ours, f"{case_id}: known_gaps entries now pass, remove them: {ours}"


def _skip_if_fixed_upstream(case_id: str, stale: List[Tuple[str, Gap]]) -> None:
    """Skip, naming them, when upstream gaps now pass: the installed version fixed them (a
    development version, or a release the list doesn't know yet)."""
    theirs = [f"{check} ({gap})" for check, gap in stale if gap.owner == "upstream"]
    if theirs:
        pytest.skip(
            f"{case_id}: known gaps fixed upstream, remove them once a release has the "
            f"fix: {theirs}"
        )


def unclassified_methods(spec: PackageSpec) -> Dict[str, List[str]]:
    """Public methods of discovered estimators that are neither compared nor listed as
    non-inference: method -> estimator names."""
    classified = set(spec.calls) | set(spec.not_inference)
    unclassified: Dict[str, List[str]] = {}
    for name, cls in discover_strict(spec)[0]:
        for method in dir(cls):
            if method.startswith("_") or method in classified:
                continue
            if isinstance(inspect.getattr_static(cls, method), property):
                continue
            if callable(getattr(cls, method, None)):
                unclassified.setdefault(method, []).append(name)
    return unclassified


# ==== round trip ====


@lru_cache(maxsize=None)
def _manager(spec_name: str, discover: Callable) -> SerializationManager:
    return SerializationManager(SklearnSerializer(custom_estimators=discover))


def roundtrip(spec: PackageSpec, estimator: Any, format_name: str) -> Any:
    manager = _manager(spec.name, spec.discover)
    return manager.deserialize(
        manager.serialize(estimator, format_name=format_name), format_name=format_name
    )


def fit_case(spec: PackageSpec, case: Case) -> Tuple[Any, SimpleNamespace]:
    estimator = case.cls(**case.kwargs_factory())
    if "random_state" in estimator.get_params(deep=False):
        estimator.set_params(random_state=0)
    data = spec.data(estimator)
    estimator.fit(*_positional_args(estimator.fit, data.fit_args))
    return estimator, data


# ==== comparisons ====


def _assert_same_param(got: Any, expected: Any, path: str) -> None:
    if isinstance(expected, BaseEstimator):
        assert type(got) is type(expected), f"{path}: {type(got)} != {type(expected)}"
        _assert_same_params(got, expected, path)
    elif isinstance(expected, dict):
        assert isinstance(got, dict) and set(got) == set(
            expected
        ), f"{path}: {got!r} != {expected!r}"
        for key in expected:
            _assert_same_param(got[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)) and any(
        isinstance(v, BaseEstimator) for v in expected
    ):
        assert type(got) is type(expected) and len(got) == len(
            expected
        ), f"{path}: {got!r} != {expected!r}"
        for i, (g, e) in enumerate(zip(got, expected)):
            _assert_same_param(g, e, f"{path}[{i}]")
    elif isinstance(expected, float) and np.isnan(expected):
        assert isinstance(got, float) and np.isnan(got), f"{path}: {got!r} != nan"
    else:
        try:
            _assert_same(got, expected)
        except AssertionError as e:
            raise AssertionError(f"{path}: {e}") from None


def _assert_same_params(
    got: BaseEstimator, expected: BaseEstimator, path: str = ""
) -> None:
    got_params, expected_params = got.get_params(deep=False), expected.get_params(
        deep=False
    )
    assert set(got_params) == set(
        expected_params
    ), f"{path or 'params'}: {sorted(got_params)} != {sorted(expected_params)}"
    for key, value in expected_params.items():
        _assert_same_param(got_params[key], value, f"{path}.{key}" if path else key)


_COMPARABLE = (np.ndarray, np.generic, int, float, str, bool, type(None))


def _assert_same_attributes(got: Any, expected: Any) -> None:
    """Same instance attribute names, and the same value for every array/scalar attribute.
    Other values (fitted sub-estimators, callables, ...) are covered by the method parity.
    """
    got_vars, expected_vars = vars(got), vars(expected)
    missing = sorted(set(expected_vars) - set(got_vars))
    extra = sorted(set(got_vars) - set(expected_vars))
    assert (
        not missing and not extra
    ), f"missing after load: {missing}, extra after load: {extra}"
    params = expected.get_params(deep=False)
    for key, value in expected_vars.items():
        if key in params or not isinstance(value, _COMPARABLE):
            continue
        if isinstance(value, np.ndarray) and value.dtype == object:
            continue
        try:
            _assert_same(got_vars[key], value)
        except AssertionError as e:
            raise AssertionError(f"{key}: {str(e).strip()[:300]}") from None


def check_roundtrip_parity(spec: PackageSpec, case: Case, format_name: str) -> None:
    pristine, data = fit_case(spec, case)
    gaps = {
        check: gap for (name, check), gap in spec.known_gaps.items() if name == case.id
    }

    failures: List[str] = []
    stale: List[Tuple[str, Gap]] = []
    compared = 0

    def run(check: str, fn: Callable[[], Any]) -> Any:
        try:
            result = fn()
        except Exception as e:
            detail = (
                str(e).strip()
                if isinstance(e, AssertionError)
                else f"{type(e).__name__}: {e}"
            )
            gap = gaps.get(check)
            if gap is None:
                failures.append(f"{check}: {detail[:400]}")
            elif gap.match and not re.search(gap.match, detail):
                failures.append(
                    f"{check}: fails unlike its known gap {gap}: {detail[:400]}"
                )
            return None
        if check in gaps:
            stale.append((check, gaps[check]))
        return result

    def report() -> None:
        assert (
            not failures
        ), f"{case.id} [{format_name}] differs after loading:\n  " + "\n  ".join(
            failures
        )
        _report_stale(case.id, stale)

    loaded_pristine = run("roundtrip", lambda: roundtrip(spec, pristine, format_name))
    if loaded_pristine is None:  # Saving or loading failed: nothing to compare.
        report()
        _skip_if_fixed_upstream(case.id, stale)
        return

    run("params", lambda: _assert_same_params(loaded_pristine, pristine))
    run("attributes", lambda: _assert_same_attributes(loaded_pristine, pristine))
    for method, default_call in spec.calls.items():
        call = spec.call_overrides.get((case.name, method), default_call)
        # A fresh pair per method: a method may set state as a side effect, or advance a seeded
        # random generator, which must start identical on both copies.
        original, loaded = copy.deepcopy(pristine), copy.deepcopy(loaded_pristine)
        compared += bool(
            run(method, lambda: _check_method(call, method, original, loaded, data))
        )

    report()
    # Methods covered by a known gap fail by design, so they don't count.
    has_any = any(_has_method(pristine, m) and m not in gaps for m in spec.calls)
    assert (
        compared or not has_any
    ), f"{case.id}: no inference method returned a result to compare"
    _skip_if_fixed_upstream(case.id, stale)


# ==== the public checks (openmodels.utils.estimator_checks) ====

# Root packages whose types openmodels is meant to handle: a value of one of them it can't save is
# an openmodels gap, not the package's.
_OPENMODELS_TYPE_ROOTS = {
    "builtins",
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "numpy",
    "pathlib",
    "scipy",
    "sklearn",
}
_REFUSED_TYPE = re.compile(r"Can't serialize \S+ \(([\w.]+)\)")


def convention_extra_calls(spec: PackageSpec, case: Case) -> Dict[str, Any]:
    """The spec's calls for this case, as the public checks take them: call(estimator, X, y),
    with the extra fields from ``spec.check_data``."""
    calls = {
        **spec.extra_calls,
        **{m: c for (n, m), c in spec.call_overrides.items() if n == case.name},
    }
    return {
        method: (
            lambda e, X, y, call=call: call(
                e, SimpleNamespace(X=X, y=y, **spec.check_data(X, y))
            )
        )
        for method, call in calls.items()
    }


def _holds_fitted_estimator(kwargs: Dict[str, Any]) -> Optional[str]:
    """The name of a constructor argument holding a fitted estimator, if any."""
    for key, value in kwargs.items():
        if isinstance(value, BaseEstimator):
            try:
                check_is_fitted(value)
            except Exception:
                continue
            return key
    return None


def classify(failed: Dict[str, str]) -> Dict[str, Optional[str]]:
    """The owner of each failed public check (check name -> failure), as the module docstring
    describes. None: not a gap of either side (the spec misses a method)."""
    owners: Dict[str, Optional[str]] = {}
    state_failed = "check_inference_state_is_public" in failed
    for check, detail in failed.items():
        if check == "check_inference_state_is_public":
            owners[check] = "upstream"
        elif check == "check_estimators_openmodels":
            refused = _REFUSED_TYPE.search(detail)
            if refused:
                root = refused.group(1).split(".")[0]
                owners[check] = (
                    "openmodels" if root in _OPENMODELS_TYPE_ROOTS else "upstream"
                )
            else:
                owners[check] = "upstream" if state_failed else "openmodels"
        else:
            owners[check] = None
    return owners


def _detail(e: BaseException) -> str:
    text = str(e).strip()
    return text if isinstance(e, AssertionError) else f"{type(e).__name__}: {text}"


def check_conventions(spec: PackageSpec, case: Case) -> None:
    """Run openmodels' public checks on the case, as a package author would, and hold each
    failure to its known gap, with the owner ``classify`` gives."""
    kwargs = case.kwargs_factory()
    held = _holds_fitted_estimator(kwargs)
    if held:
        # The checks clone the estimator, as scikit-learn's do, which unfits it.
        pytest.skip(f"{case.id}: `{held}` holds a fitted estimator, which clone unfits")
    results = om.check_estimator(
        case.cls(**kwargs),
        on_fail=None,
        on_skip=None,
        formats=FORMATS,
        custom_estimators=spec.discover,
        extra_calls=convention_extra_calls(spec, case),
        not_inference=list(spec.extra_not_inference),
    )
    assert results, f"{case.id}: the public checks don't apply (see its tags)"

    # One outcome per check: check_estimators_openmodels runs once per format, and a failure in
    # only some formats is an openmodels bug, never a known gap.
    by_check: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        by_check.setdefault(result["check_name"], []).append(result)
    failures: List[str] = []
    failed: Dict[str, str] = {}
    for check, check_results in by_check.items():
        errors = [r for r in check_results if r["status"] != "passed"]
        if errors and len(errors) < len(check_results):
            failures.append(
                f"{check}: fails only in some formats (an openmodels bug): "
                + "; ".join(_detail(r["exception"])[:300] for r in errors)
            )
        elif errors:
            failed[check] = _detail(errors[0]["exception"])

    gaps = {
        check: gap
        for (name, check), gap in spec.known_gaps.items()
        if name == case.id and check in CONVENTION_CHECKS
    }
    owners = classify(failed)
    for check, detail in failed.items():
        gap, owner = gaps.get(check), owners[check]
        if gap is None:
            failures.append(f"{check} [{owner or 'spec'}]: {detail[:500]}")
        elif gap.match and not re.search(gap.match, detail):
            failures.append(
                f"{check}: fails unlike its known gap {gap}: {detail[:500]}"
            )
        elif gap.owner != owner:
            failures.append(
                f"{check}: known gap {gap} is owned by {owner}, judging by: {detail[:300]}"
            )
    stale = [(check, gap) for check, gap in gaps.items() if check not in failed]
    assert (
        not failures
    ), f"{case.id} fails openmodels' public checks:\n  " + "\n  ".join(failures)
    _report_stale(case.id, stale)
    _skip_if_fixed_upstream(case.id, stale)
