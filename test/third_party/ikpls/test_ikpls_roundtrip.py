"""
Opt-in conformance check for ikpls' scikit-learn ``PLS`` used through ``custom_estimators``. It's
the backend of chemotools' ``PLSRegression`` and ``PLSDA``.

openmodels has no handler for ikpls: third-party estimators are supported through the generic
contract (fitted state in public ``*_`` attributes of supported types), and gaps are fixed
upstream. Today ``PLS.fit`` keeps an ``ikpls.numpy.PLS`` object in ``inner_`` (and a private
``_y_1d``), so every case is a strict ``upstream`` known gap: saving is refused with a clear
``SerializationError``, in every format, and openmodels' public checks
(``openmodels.utils.estimator_checks``) report both ``inner_`` and ``_y_1d``. When ikpls ships the
fix, the gaps fail and ask to be
removed, and the full parity comparison runs.

Deselected by default (the ``third_party`` marker). Run with ``task test:ikpls``, after
installing ikpls into the openmodels venv (``poetry run pip install ikpls``).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from test.third_party._harness import (
    CHECKS,
    CONVENTION_CHECKS,
    FORMATS,
    Gap,
    PackageSpec,
    check_conventions,
    check_roundtrip_parity,
    discover_strict,
    estimator_cases,
    unclassified_methods,
)

pytestmark = pytest.mark.filterwarnings("ignore")

ikpls_sklearn = pytest.importorskip("ikpls.sklearn")

_rng = np.random.RandomState(0)
X = _rng.rand(40, 10)
Y_2D = X @ _rng.rand(10, 3) + _rng.normal(scale=0.01, size=(40, 3))
Y_1D = Y_2D[:, 0]


def _discover():
    return [("PLS", ikpls_sklearn.PLS)]


CONSTRUCTOR_ARGS = {
    "PLS": {
        "alg1": lambda: {"algorithm": 1, "n_components": 3},
        "alg2": lambda: {"algorithm": 2, "n_components": 3},
    }
}

EXTRA_CALLS = {
    "predict_all_components": lambda e, d: e.predict_all_components(d.X),
}

INNER_GAP = Gap(
    "fit keeps an ikpls.numpy.PLS object in inner_ (and a private _y_1d); expose the fitted "
    "arrays as public *_ attributes and build inner_ from them when needed",
    owner="upstream",
    match=r"SerializationError: Can't serialize PLS\.inner_ \(ikpls\.numpy\.PLS\)",
)


# The public checks fit on a 1D y, as their data has.
Y_1D_GAP = Gap(
    "fit keeps a private _y_1d, which predict reads; it isn't saved",
    owner="upstream",
    match=r"_y_1d",
)


def _spec(y: np.ndarray) -> PackageSpec:
    """One spec per target shape: the harness gives every case of a spec the same data."""
    spec = PackageSpec(
        name=f"ikpls-y{y.ndim}d",
        discover=_discover,
        data=lambda estimator: SimpleNamespace(X=X, y=y, fit_args=(X, y)),
        constructor_args=CONSTRUCTOR_ARGS,
        extra_calls=EXTRA_CALLS,
    )
    spec.known_gaps = {
        (case.id, check): gap
        for case in estimator_cases(spec)
        for check, gap in (
            ("roundtrip", INNER_GAP),
            ("check_estimators_openmodels", INNER_GAP),
            ("check_inference_state_is_public", Y_1D_GAP),
        )
    }
    return spec


SPECS = [_spec(Y_1D), _spec(Y_2D)]
CASES = [(spec, case) for spec in SPECS for case in estimator_cases(spec)]


def test_discovery_finds_pls():
    estimators, skipped = discover_strict(SPECS[0])
    assert estimators == [("PLS", ikpls_sklearn.PLS)] and not skipped


def test_every_public_method_is_classified():
    unclassified = unclassified_methods(SPECS[0])
    assert (
        not unclassified
    ), f"add these to EXTRA_CALLS or the harness's NOT_INFERENCE: {unclassified}"


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_known_gaps_are_real_cases(spec):
    ids = {case.id for case in estimator_cases(spec)}
    checks = set(CHECKS) | set(CONVENTION_CHECKS) | set(spec.calls)
    bad = [key for key in spec.known_gaps if key[0] not in ids or key[1] not in checks]
    assert not bad, f"known_gaps entries that match no case/check: {bad}"


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "spec, case", CASES, ids=[f"{spec.name}-{case.id}" for spec, case in CASES]
)
def test_roundtrip_parity(spec, case, format_name):
    check_roundtrip_parity(spec, case, format_name)


@pytest.mark.parametrize("case", estimator_cases(SPECS[0]), ids=lambda c: c.id)
def test_conventions(case):
    # The public checks use their own data, so one spec (the target shape) is enough.
    check_conventions(SPECS[0], case)
