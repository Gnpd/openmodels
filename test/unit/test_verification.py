"""
Self-verifying files: ``verify=`` rows stored at save, rerun on load.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import openmodels
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import (
    DeserializationError,
    FingerprintError,
    SerializationError,
    VerificationError,
)
from openmodels.integrity import fingerprint_block
from openmodels.verification import MAX_ROWS, build_block, run_block

rng = np.random.RandomState(0)
SPECTRA = rng.rand(40, 60)
PLS = make_pipeline(StandardScaler(), PLSRegression(3)).fit(SPECTRA, SPECTRA[:, 0])
FRAME = pd.DataFrame(rng.rand(30, 3), columns=["a", "b", "c"])
LABELS = np.array(["fail", "pass"] * 15)
CLASSIFIER = LogisticRegression().fit(FRAME, LABELS)


def _manager():
    return SerializationManager(SklearnSerializer())


def _tamper(text, edit):
    """Edit a saved document and re-stamp its fingerprint, as a deliberate edit would."""
    doc = json.loads(text)
    edit(doc)
    del doc["metadata"]["fingerprint"]
    doc["metadata"]["fingerprint"] = fingerprint_block(doc)
    return json.dumps(doc)


def _shift_coef(doc):
    doc["params"]["steps"][1][1]["attributes"]["coef_"][0][0] += 0.5


# --- What is stored -----------------------------------------------------------------------


def test_nothing_is_stored_by_default():
    assert "verification" not in json.loads(_manager().serialize(PLS))["metadata"]


def test_block_holds_rows_outputs_and_tolerance():
    block = json.loads(_manager().serialize(PLS, verify=SPECTRA[:3]))["metadata"][
        "verification"
    ]
    assert block["inputs"]["dtype"] == "float64"
    assert np.array_equal(block["inputs"]["values"], SPECTRA[:3])
    assert set(block["outputs"]) == {"predict", "transform", "inverse_transform"}
    np.testing.assert_array_equal(
        block["outputs"]["predict"]["values"], PLS.predict(SPECTRA[:3])
    )
    assert block["rtol"] == 1e-7 and "atol" not in block


def test_explicit_methods_and_tolerances():
    block = json.loads(
        _manager().serialize(
            PLS,
            verify=SPECTRA[:2],
            verify_methods=["predict"],
            verify_rtol=1e-5,
            verify_atol=1e-9,
        )
    )["metadata"]["verification"]
    assert list(block["outputs"]) == ["predict"]
    assert block["rtol"] == 1e-5 and block["atol"] == 1e-9


def test_dataframe_rows_and_label_outputs():
    text = _manager().serialize(CLASSIFIER, verify=FRAME.head(3))
    block = json.loads(text)["metadata"]["verification"]
    assert block["inputs"]["columns"] == ["a", "b", "c"]
    assert block["inputs"]["dtypes"] == ["float64"] * 3
    assert (
        block["outputs"]["predict"]["values"]
        == CLASSIFIER.predict(FRAME.head(3)).tolist()
    )
    assert openmodels.verify(text).ok


def test_sparse_outputs_are_stored_sparse():
    docs = ["red spectra", "blue spectra band", "noise"]
    text = _manager().serialize(HashingVectorizer(n_features=2**20), verify=docs)
    output = json.loads(text)["metadata"]["verification"]["outputs"]["transform"]
    assert output["sparse"] is True and output["shape"] == [3, 2**20]
    assert len(output["values"]) < 10
    assert openmodels.verify(text).ok


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"verify": SPECTRA[: MAX_ROWS + 1]}, f"at most {MAX_ROWS}"),
        ({"verify": SPECTRA[:0]}, "no rows"),
        ({"verify": SPECTRA[:2], "verify_methods": ["predict_proba"]}, "has no"),
        ({"verify": SPECTRA[:2], "verify_methods": ["fit"]}, "isn't one of"),
        ({"verify_methods": ["predict"]}, "needs verify=rows"),
        ({"verify": SPECTRA[:2, :10]}, "don't fit the model: X has 10 features"),
    ],
)
def test_refused_at_save(kwargs, match):
    with pytest.raises(SerializationError, match=match):
        _manager().serialize(PLS, **kwargs)


def test_rows_that_dont_fit_are_refused_with_the_reason():
    with pytest.raises(SerializationError, match="different order"):
        _manager().serialize(CLASSIFIER, verify=FRAME[["b", "a", "c"]].head(2))


def test_unfitted_model_has_nothing_to_verify():
    with pytest.raises(SerializationError, match="none of the model's methods ran"):
        _manager().serialize(LinearRegression(), verify=SPECTRA[:2])


def test_block_is_fingerprinted():
    plain = json.loads(_manager().serialize(PLS))["metadata"]["fingerprint"]
    verified = json.loads(_manager().serialize(PLS, verify=SPECTRA[:2]))["metadata"][
        "fingerprint"
    ]
    assert plain != verified


# --- On load ------------------------------------------------------------------------------


@pytest.mark.parametrize("format_name", ["json", "msgpack", "yaml", "pickle"])
def test_verified_on_load_in_every_format(format_name):
    data = _manager().serialize(PLS, format_name, verify=SPECTRA[:3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _manager().deserialize(data, format_name)
    np.testing.assert_allclose(model.predict(SPECTRA), PLS.predict(SPECTRA))


def test_a_changed_model_fails_to_load():
    """A coefficient edited by hand, with the fingerprint re-stamped: loads, but differs."""
    text = _tamper(_manager().serialize(PLS, verify=SPECTRA[:3]), _shift_coef)
    with pytest.raises(VerificationError, match="predict differs on 3 of 3 rows") as e:
        _manager().deserialize(text)
    assert isinstance(e.value, DeserializationError)
    assert not e.value.report.ok
    failed = {m["method"] for m in e.value.report.methods if not m["ok"]}
    assert failed == {"predict"}  # transform doesn't use coef_


def test_an_edit_without_restamping_is_a_fingerprint_error_first():
    doc = json.loads(_manager().serialize(PLS, verify=SPECTRA[:3]))
    _shift_coef(doc)
    with pytest.raises(FingerprintError):
        _manager().deserialize(json.dumps(doc))


def test_warn_and_skip():
    text = _tamper(_manager().serialize(PLS, verify=SPECTRA[:3]), _shift_coef)
    with pytest.warns(UserWarning, match="doesn't reproduce"):
        _manager().deserialize(text, verify="warn")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _manager().deserialize(text, verify=False)


def _set_outputs(doc):
    doc["metadata"]["verification"]["outputs"] = "not a dict"


def _set_inputs(doc):
    doc["metadata"]["verification"]["inputs"] = {"garbage": True}


def _set_rtol(doc):
    doc["metadata"]["verification"]["rtol"] = "tight"


@pytest.mark.parametrize("edit", [_set_outputs, _set_inputs, _set_rtol])
def test_warn_covers_a_block_that_cant_be_run(edit):
    """verify="warn" never raises for verification: a malformed block warns too, and the
    model is returned. Without "warn" it's a VerificationError."""
    text = _tamper(_manager().serialize(PLS, verify=SPECTRA[:3]), edit)
    with pytest.warns(UserWarning, match="Can't verify"):
        model = _manager().deserialize(text, verify="warn")
    np.testing.assert_allclose(model.predict(SPECTRA[:3]), PLS.predict(SPECTRA[:3]))
    with pytest.raises(VerificationError):
        _manager().deserialize(text)


def test_warn_covers_rows_that_need_pandas_when_it_is_missing(monkeypatch):
    import sys

    text = _manager().serialize(CLASSIFIER, verify=FRAME.iloc[:3])
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.warns(UserWarning, match="Can't verify.*pandas"):
        _manager().deserialize(text, verify="warn")
    with pytest.raises(VerificationError, match="pandas"):
        _manager().deserialize(text)


def test_verify_true_warns_when_there_is_nothing_to_verify():
    text = _manager().serialize(PLS)
    with pytest.warns(UserWarning, match="Nothing to verify"):
        _manager().deserialize(text, verify=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _manager().deserialize(text)  # default: silent


@pytest.mark.parametrize("value", ["yes", 0, 1, 0.0, np.False_, np.True_])
def test_invalid_verify_value(value):
    """Only None, True, False and "warn": 0 == False, but verify=0 used to pass the check
    and then verify (the branches test `is False`)."""
    with pytest.raises(ValueError, match="verify must be"):
        _manager().deserialize(_manager().serialize(PLS), verify=value)


def test_load_verifies(tmp_path):
    path = tmp_path / "m.json"
    _manager().save(PLS, path, verify=SPECTRA[:2])
    path.write_text(_tamper(path.read_text(), _shift_coef))
    with pytest.raises(VerificationError):
        _manager().load(path)
    _manager().load(path, verify=False)


def test_tolerance_lets_rounding_through_but_not_change():
    block = build_block(PLS, SPECTRA[:3], ["predict"])
    expected = np.asarray(block["outputs"]["predict"]["values"])

    class Fake:
        def __init__(self, delta):
            self.delta = delta

        def predict(self, X):
            return expected * (1 + self.delta)

    assert run_block(Fake(1e-12), block).ok
    assert not run_block(Fake(1e-5), block).ok


def test_labels_must_match_exactly():
    block = build_block(CLASSIFIER, FRAME.head(4), ["predict"])

    class Flipped:
        def predict(self, X):
            out = CLASSIFIER.predict(X).copy()
            out[0] = "pass" if out[0] == "fail" else "fail"
            return out

    report = run_block(Flipped(), block)
    assert not report.ok and report.methods[0]["rows_failed"] == 1


def test_a_method_that_raises_is_a_failure():
    block = build_block(PLS, SPECTRA[:2], ["predict"])

    class Broken:
        def predict(self, X):
            raise RuntimeError("boom")

    report = run_block(Broken(), block)
    assert not report.ok and "RuntimeError: boom" in report.methods[0]["error"]


# --- openmodels.verify and inspect --------------------------------------------------------


def test_verify_report(tmp_path):
    path = tmp_path / "m.json"
    _manager().save(PLS, path, verify=SPECTRA[:4])
    report = openmodels.verify(path)
    assert report.verified and report.ok and report.rows == 4
    assert "Verified 4 rows" in str(report) and "predict: ok" in str(report)
    json.dumps(report.to_dict())


def test_verify_reports_failures_without_raising():
    text = _tamper(_manager().serialize(PLS, verify=SPECTRA[:3]), _shift_coef)
    report = openmodels.verify(text)
    assert not report.ok
    assert "predict differs on 3 of 3 rows" in str(report)


def test_verify_without_rows():
    with pytest.warns(UserWarning, match="Nothing to verify"):
        report = openmodels.verify(_manager().serialize(PLS))
    assert not report.verified


def test_inspect_shows_verification_without_running_it():
    report = openmodels.inspect(_manager().serialize(CLASSIFIER, verify=FRAME.head(3)))
    assert report.verification == {
        "rows": 3,
        "methods": ["decision_function", "predict", "predict_proba"],
        "rtol": 1e-7,
    }
    assert "Verification: 3 rows" in str(report)
    assert openmodels.inspect(_manager().serialize(PLS)).verification is None
