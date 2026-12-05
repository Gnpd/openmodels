"""The harness's own logic, independent of any package."""

from test.third_party._harness import classify

_STATE = "X needs state beyond its params and public fitted attributes ending in '_': ..."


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
