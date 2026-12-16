"""The harness's own logic, independent of any package."""

from types import SimpleNamespace

import pytest
from sklearn.base import BaseEstimator

from test.third_party._harness import (
    Gap,
    PackageSpec,
    _report_stale,
    _skip_if_fixed_upstream,
    classify,
    unknown_gap_keys,
)

_STATE = (
    "X needs state beyond its params and public fitted attributes ending in '_': ..."
)


def test_classify_convention_break_is_upstream():
    owners = classify(
        {
            "check_inference_state_is_public": _STATE,
            "check_estimators_openmodels": "X differs after an openmodels round trip ...",
        }
    )
    assert owners == {
        "check_inference_state_is_public": "upstream",
        "check_estimators_openmodels": "upstream",
    }


def test_classify_refused_type_by_its_package():
    def owner(type_path: str) -> str:
        detail = f"X can't be saved: SerializationError: Can't serialize X.a_ ({type_path}): ..."
        return classify({"check_estimators_openmodels": detail})[
            "check_estimators_openmodels"
        ]

    assert owner("chemotools.utils._whittaker_solvers.BandedSolver") == "upstream"
    assert owner("numpy.random._generator.Generator") == "openmodels"
    assert owner("scipy.interpolate._bsplines.BSpline") == "openmodels"


def test_classify_roundtrip_failure_without_convention_break_is_openmodels():
    detail = "X differs after an openmodels round trip (json): ..."
    assert classify({"check_estimators_openmodels": detail}) == {
        "check_estimators_openmodels": "openmodels"
    }


def test_classify_unknown_method_is_nobodys_gap():
    assert classify({"check_inference_methods_known": "..."}) == {
        "check_inference_methods_known": None
    }


# ==== known gaps across the package's versions ====

UPSTREAM = Gap("fixed in the package's development version", owner="upstream")
OURS = Gap("a value type openmodels lacks", owner="openmodels")


def test_an_openmodels_gap_that_passes_fails():
    with pytest.raises(AssertionError, match="now pass, remove them"):
        _report_stale("Est", [("roundtrip", OURS)])


def test_an_upstream_gap_that_passes_skips_naming_it():
    _report_stale("Est", [("roundtrip", UPSTREAM)])  # not a failure
    with pytest.raises(pytest.skip.Exception, match="fixed upstream.*roundtrip"):
        _skip_if_fixed_upstream("Est", [("roundtrip", UPSTREAM)])
    _skip_if_fixed_upstream("Est", [("roundtrip", OURS)])  # nothing to skip for


class Est(BaseEstimator):
    pass


def _spec(**kwargs):
    return PackageSpec(
        name="pkg",
        discover=lambda: [("Est", Est)],
        data=lambda e: SimpleNamespace(),
        **kwargs,
    )


def test_gap_keys_must_name_a_case_and_a_check():
    spec = _spec(
        known_gaps={
            ("Est", "roundtrip"): UPSTREAM,
            ("Est", "no_such_check"): UPSTREAM,
            ("Typo", "roundtrip"): UPSTREAM,
        }
    )
    assert unknown_gap_keys(spec) == [("Est", "no_such_check"), ("Typo", "roundtrip")]


def test_a_newer_estimator_may_be_missing():
    spec = _spec(
        known_gaps={("Newer", "roundtrip"): UPSTREAM, ("Newer-v", "params"): UPSTREAM},
        newer_estimators={"Newer": "after 1.0"},
    )
    assert unknown_gap_keys(spec) == []
