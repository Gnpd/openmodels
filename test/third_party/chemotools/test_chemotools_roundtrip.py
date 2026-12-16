"""
Opt-in round-trip suite for chemotools used through ``custom_estimators``.

Every estimator chemotools' own ``chemotools.utils.discovery.all_estimators`` finds is fitted on
synthetic spectra, saved and loaded in every registered format with
``SklearnSerializer(custom_estimators=all_estimators)``, and compared with the original: params,
instance attributes and every inference method.

Deselected by default (the ``third_party`` marker). Run with ``task test:chemotools``, after installing chemotools into the
openmodels venv (for the local checkout: ``poetry run pip install -e ../chemotools``).

Each case also runs openmodels' public checks (``openmodels.utils.estimator_checks``), as a
chemotools developer would, which classify each failure as chemotools' or openmodels'.

Failures are triaged into ``KNOWN_GAPS`` with an owner, see ``test/third_party/_harness.py``.
"""

import re
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, is_classifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

from test.third_party._harness import (
    CONVENTION_CHECKS,
    FORMATS,
    Gap,
    PackageSpec,
    check_conventions,
    check_roundtrip_parity,
    discover_strict,
    estimator_cases,
    required_params,
    unclassified_methods,
    unknown_gap_keys,
)

pytestmark = pytest.mark.filterwarnings("ignore")

discovery = pytest.importorskip("chemotools.utils.discovery")

# ==== data: smooth positive spectra on a wavenumber axis ====

_rng = np.random.RandomState(0)
N_SAMPLES, N_FEATURES = 40, 100
X_AXIS = np.linspace(1000.0, 2000.0, N_FEATURES)


def _spectra() -> tuple:
    def peak(center: float, width: float) -> np.ndarray:
        return np.exp(-0.5 * ((X_AXIS - center) / width) ** 2)

    heights = _rng.uniform(0.5, 2.0, size=(N_SAMPLES, 3))
    peaks = np.stack([peak(1250, 30), peak(1500, 50), peak(1750, 25)])
    baseline = _rng.uniform(0.0, 0.3, (N_SAMPLES, 1)) + np.outer(
        _rng.uniform(0.0, 1e-4, N_SAMPLES), X_AXIS - X_AXIS[0]
    )
    scatter = _rng.uniform(0.8, 1.2, (N_SAMPLES, 1))
    X = scatter * (heights @ peaks) + baseline + 0.1
    X += _rng.normal(scale=1e-3, size=X.shape)
    y = heights[:, 0] - 0.5 * heights[:, 1]
    return X, y


X, Y = _spectra()
Y_CLASS = (Y > np.median(Y)).astype(int)


def _check_data(X: np.ndarray, y: np.ndarray) -> dict:
    """The extra fields the calls read, for the public checks' data (2 features)."""
    return {"x_axis": np.linspace(1000.0, 2000.0, X.shape[1]), "reference": X[:1]}


def _data(estimator: BaseEstimator) -> SimpleNamespace:
    y = Y_CLASS if is_classifier(estimator) else Y
    return SimpleNamespace(X=X, y=y, x_axis=X_AXIS, reference=X[:1], fit_args=(X, y))


def _fitted_pls() -> PLSRegression:
    return PLSRegression(n_components=2).fit(X, Y)


def _fitted_chemotools_pls() -> BaseEstimator:
    # chemotools' own PLSRegression (ikpls backend), as its users would pass it.
    return (
        import_module("chemotools.regression").PLSRegression(n_components=2).fit(X, Y)
    )


def _fitted_pca() -> PCA:
    return PCA(n_components=2).fit(X)


# ==== spec ====

_LATENT_DETECTORS = ("DModX", "HotellingT2", "QResiduals")
_PLS_ONLY = ("Leverage", "StudentizedResiduals")
_SELECTORS = ("SRSelector", "VIPSelector")

CONSTRUCTOR_ARGS = {
    **{
        name: {
            "pls": lambda: {"model": _fitted_pls()},
            "chemotools_pls": lambda: {"model": _fitted_chemotools_pls()},
            "pca": lambda: {"model": _fitted_pca()},
        }
        for name in _LATENT_DETECTORS
    },
    **{
        name: {
            "pls": lambda: {"model": _fitted_pls()},
            "chemotools_pls": lambda: {"model": _fitted_chemotools_pls()},
        }
        for name in _PLS_ONLY + _SELECTORS
    },
    "XAxisInterpolator": {
        "default": lambda: {"common_x_axis": np.linspace(1100.0, 1900.0, 50)}
    },
    # The documented use: one of chemotools' own metadata-aware functions.
    "MetadataFunctionTransformer": {
        "subtract_reference": lambda: {
            "func": import_module("chemotools.adaptation.functions").subtract_reference,
            "metadata": ("reference",),
        }
    },
}

EXTRA_CALLS = {
    "predict_residuals": lambda e, d: e.predict_residuals(d.X, d.y),
    "predict_all_components": lambda e, d: e.predict_all_components(d.X),
}

EXTRA_NOT_INFERENCE = {
    "fit_predict_residuals": "training",
}

CALL_OVERRIDES = {
    ("StudentizedResiduals", "predict"): lambda e, d: e.predict(d.X, d.y),
    ("XAxisInterpolator", "transform"): lambda e, d: e.transform(d.X, x_axis=d.x_axis),
    ("XAxisInterpolator", "inverse_transform"): lambda e, d: e.inverse_transform(
        e.transform(d.X, x_axis=d.x_axis)
    ),
    ("MetadataFunctionTransformer", "transform"): lambda e, d: e.transform(
        d.X, reference=d.reference
    ),
}

# ==== known gaps (0.5 findings), the same in every format ====

# 1: chemotools' PLS models subclass ikpls.sklearn.PLS, whose fit keeps an ikpls.numpy.PLS object
# in inner_ (and a private _y_1d). Saving is refused; the outer estimator of a nested one too.
_IKPLS_INNER = Gap(
    "ikpls.sklearn.PLS.fit keeps an ikpls.numpy.PLS object in inner_ (and a private _y_1d)",
    owner="upstream",
    match=r"SerializationError: Can't serialize (PLSRegression|PLSDA)\.inner_ \(ikpls\.numpy\.PLS\)",
)
# 3: solver_ holds a BandedSolver object; it can be rebuilt from lam + DtD_.
_BANDED_SOLVER = Gap(
    "solver_ holds a BandedSolver object (rebuildable from lam and DtD_)",
    owner="upstream",
    match=r"SerializationError: Can't serialize \w+\.solver_ \(chemotools\.utils\._whittaker_solvers\.BandedSolver\)",
)


def _private_state(name: str) -> Gap:
    """2, 4, 5: fitted state kept in a private attribute, which openmodels doesn't save."""
    return Gap(
        f"fit sets the private {name}, which isn't saved; fitted state belongs in public *_ "
        "attributes",
        owner="upstream",
        match=re.escape(name),
    )


_AUGMENTERS = (
    "AddNoise",
    "BaselineShift",
    "FractionalShift",
    "GaussianBroadening",
    "IndexShift",
    "ScatterShift",
    "SpectrumScale",
)
_WHITTAKER = ("AirPls", "ArPls", "AsLs", "WhittakerSmooth")
_WINDOW_FILTERS = ("SavitzkyGolayFilter", "ModifiedSincFilter")
_MFT = "MetadataFunctionTransformer-subtract_reference"

# (estimator case id, check) -> Gap. Check is one of CHECKS or an inference method.
KNOWN_GAPS: dict = {
    **{(name, "roundtrip"): _IKPLS_INNER for name in ("PLSRegression", "PLSDA")},
    **{
        (f"{name}-chemotools_pls", "roundtrip"): _IKPLS_INNER
        for name in _LATENT_DETECTORS + _PLS_ONLY + _SELECTORS
    },
    **{(name, "roundtrip"): _BANDED_SOLVER for name in _WHITTAKER},
    # The public checks find the same gaps, each with the owner they classify it as.
    **{
        (name, "check_estimators_openmodels"): _IKPLS_INNER
        for name in ("PLSRegression", "PLSDA")
    },
    ("PLSRegression", "check_inference_state_is_public"): _private_state("_y_1d"),
    **{(name, "check_estimators_openmodels"): _BANDED_SOLVER for name in _WHITTAKER},
    **{
        (name, check): _private_state(attribute)
        for names, attribute in ((_AUGMENTERS, "_rng"), (_WINDOW_FILTERS, "_half_"))
        for name in names
        for check in CONVENTION_CHECKS[1:]
    },
    **{
        (name, check): _private_state("_rng")
        for name in _AUGMENTERS
        for check in ("attributes", "transform")
    },
    **{
        (name, check): _private_state("_half_")
        for name in _WINDOW_FILTERS
        for check in ("attributes", "transform")
    },
    (_MFT, "attributes"): _private_state("_is_fitted"),
    (_MFT, "transform"): Gap(
        "fit sets the private _is_fitted, which transform checks; it isn't saved",
        owner="upstream",
        match=r"NotFittedError",
    ),
    # 4 (MetadataFunctionTransformer), seen by the public checks too.
    (_MFT, "check_inference_state_is_public"): _private_state("_is_fitted"),
    (_MFT, "check_estimators_openmodels"): _private_state("_is_fitted"),
    # Sets _is_fitted too, but never reads it: only the attribute comparison differs.
    ("IndexSelector", "attributes"): _private_state("_is_fitted"),
    # 6: by design, a tuple param comes back as a list unless _parameter_constraints require a
    # tuple. chemotools only reads `metadata`, so behaviour is the same.
    (_MFT, "params"): Gap(
        "tuple param `metadata` loads as a list (by design)",
        owner="openmodels",
        match=r"metadata: \['reference'\] != \('reference',\)",
    ),
}

CHEMOTOOLS = PackageSpec(
    name="chemotools",
    discover=discovery.all_estimators,
    data=_data,
    constructor_args=CONSTRUCTOR_ARGS,
    extra_calls=EXTRA_CALLS,
    extra_not_inference=EXTRA_NOT_INFERENCE,
    call_overrides=CALL_OVERRIDES,
    known_gaps=KNOWN_GAPS,
    # On chemotools' main branch, not in 0.5.0 (the latest release): drop once released.
    newer_estimators={"PLSDA": "after 0.5.0 (chemotools #298)"},
    check_data=_check_data,
    # inspector/plotting need matplotlib (chemotools[viz]) and hold displays, not estimators.
    skipped_warning=r"Skipping '(?!chemotools\.(?:inspector|plotting)')[^']*' during discovery",
)

CASES = estimator_cases(CHEMOTOOLS)


# ==== tests ====


def test_discovery_is_complete():
    """A chemotools submodule skipped for a missing optional dependency would silently drop its
    estimators from every test below."""
    estimators, skipped = discover_strict(CHEMOTOOLS)
    assert not skipped, (
        "chemotools discovery skipped submodules (install their dependencies):\n  "
        + "\n  ".join(skipped)
    )
    assert estimators, "chemotools discovery found no estimators"


def test_constructor_args_cover_required_params():
    missing = {
        name: required_params(cls)
        for name, cls in discover_strict(CHEMOTOOLS)[0]
        if required_params(cls) and name not in CONSTRUCTOR_ARGS
    }
    assert not missing, f"add these to CONSTRUCTOR_ARGS: {missing}"


def test_every_public_method_is_classified():
    unclassified = unclassified_methods(CHEMOTOOLS)
    assert (
        not unclassified
    ), f"add these to EXTRA_CALLS or EXTRA_NOT_INFERENCE: {unclassified}"


def test_known_gaps_are_real_cases():
    bad = unknown_gap_keys(CHEMOTOOLS)
    assert not bad, f"KNOWN_GAPS entries that match no case/check: {bad}"
    assert all(isinstance(gap, Gap) for gap in KNOWN_GAPS.values())


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_roundtrip_parity(case, format_name):
    check_roundtrip_parity(CHEMOTOOLS, case, format_name)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_conventions(case):
    check_conventions(CHEMOTOOLS, case)
