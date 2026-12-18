"""
The ``openmodels`` command line: commands, exit codes and the ``openmodels.cli`` plugin group.
"""

import csv
import errno
import io
import json
import pickle
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from openmodels import SerializationManager, SklearnSerializer, _predict, cli
from openmodels.integrity import fingerprint_block

rng = np.random.RandomState(0)
SPECTRA = rng.rand(30, 20)
MODEL = make_pipeline(StandardScaler(), PLSRegression(2)).fit(SPECTRA, SPECTRA[:, 0])


class Doubler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X) * 2


CUSTOM = [("Doubler", Doubler)]
CUSTOM_DICT = {"Doubler": Doubler}
NOT_PAIRS = [("Doubler", 42)]
NUMBER = 42


def custom_function():
    return CUSTOM


def broken_function():
    raise RuntimeError("boom")


def _manager(**kwargs):
    return SerializationManager(SklearnSerializer(**kwargs))


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.json"
    _manager().save(MODEL, path, verify=SPECTRA[:3])
    return path


def _run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _restamped(path, edit):
    doc = json.loads(path.read_text())
    edit(doc)
    del doc["metadata"]["fingerprint"]
    doc["metadata"]["fingerprint"] = fingerprint_block(doc)
    path.write_text(json.dumps(doc))


def _shift_coef(doc):
    doc["params"]["steps"][1][1]["attributes"]["coef_"][0][0] += 0.5


# --- General ------------------------------------------------------------------------------


def test_help_and_version(capsys):
    code, out, _ = _run(capsys, "--help")
    assert code == 0
    for command in ("inspect", "signature", "fingerprint", "verify", "convert"):
        assert command in out
    code, out, _ = _run(capsys, "--version")
    assert code == 0 and out.startswith("openmodels ")


def test_no_command_is_a_usage_error(capsys):
    code, out, _ = _run(capsys)
    assert code == 2 and "usage:" in out


def test_inspect_fails_on_a_malformed_fingerprint(capsys, model_file):
    doc = json.loads(model_file.read_text())
    doc["metadata"]["fingerprint"] = "abc"
    model_file.write_text(json.dumps(doc))
    code, out, _ = _run(capsys, "inspect", model_file)
    assert code == cli.CHECK_FAILED and "Malformed metadata.fingerprint" in out


def test_unknown_option_is_a_usage_error(capsys):
    code, _, err = _run(capsys, "inspect", "--nope", "x.json")
    assert code == 2 and "unrecognized arguments" in err


def test_missing_file(capsys, tmp_path):
    code, _, err = _run(capsys, "inspect", tmp_path / "nope.json")
    assert code == 2 and "no such file" in err


@pytest.mark.parametrize("command", ["push", "pull", "store", "login", "deploy"])
def test_hub_commands_point_to_the_hub_package(capsys, command):
    code, _, err = _run(capsys, command, "x")
    assert code == 2 and 'pip install "openmodels[hub]"' in err


def test_python_dash_m(model_file):
    result = subprocess.run(
        [sys.executable, "-m", "openmodels", "fingerprint", str(model_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and len(result.stdout.strip()) == 64


# --- inspect / signature / fingerprint ----------------------------------------------------


def test_inspect(capsys, model_file):
    code, out, _ = _run(capsys, "inspect", model_file)
    assert code == 0
    assert "Pipeline (sklearn) fitted" in out and "Problems: none found" in out


def test_inspect_json(capsys, model_file):
    code, out, _ = _run(capsys, "inspect", model_file, "--json")
    assert code == 0 and json.loads(out)["tree"]["estimator_class"] == "Pipeline"


def test_inspect_problem_exits_1_with_a_hint(capsys, tmp_path):
    path = tmp_path / "custom.json"
    _manager(custom_estimators=CUSTOM).save(Doubler().fit(SPECTRA), path)
    code, out, err = _run(capsys, "inspect", path)
    assert code == 1 and "not registered" in out and "--estimators" in err


@pytest.mark.parametrize("attr", ["CUSTOM", "CUSTOM_DICT", "custom_function"])
def test_estimators_option(capsys, tmp_path, attr):
    """A list of pairs, a dict (as custom_estimators takes) or a function returning one."""
    path = tmp_path / "custom.json"
    _manager(custom_estimators=CUSTOM).save(Doubler().fit(SPECTRA), path)
    code, out, _ = _run(capsys, "inspect", path, "--estimators", f"{__name__}:{attr}")
    assert code == 0, out


@pytest.mark.parametrize(
    "spec, message",
    [
        ("nomodule", "module:attribute"),
        ("no_such_module_xyz:x", "No module named"),
        # Used to register nothing silently, or fail with a bare TypeError.
        (f"{__name__}:Doubler", "got the class Doubler"),
        (f"{__name__}:NUMBER", "got int"),
        (f"{__name__}:NOT_PAIRS", "isn't a (name, estimator class) pair"),
        (f"{__name__}:broken_function", "calling it raised RuntimeError('boom')"),
    ],
)
def test_bad_estimators_option(capsys, model_file, spec, message):
    code, _, err = _run(capsys, "inspect", model_file, "--estimators", spec)
    assert code == 2 and message in err


def test_signature(capsys, model_file):
    code, out, _ = _run(capsys, "signature", model_file)
    assert code == 0
    sig = json.loads(out)
    assert sig["inputs"]["n_features"] == 20 and sig["outputs"]["task"] == "regression"


def test_fingerprint_and_check(capsys, model_file):
    stored = json.loads(model_file.read_text())["metadata"]["fingerprint"]["value"]
    code, out, _ = _run(capsys, "fingerprint", model_file, "--check")
    assert code == 0 and out.strip() == stored


def test_fingerprint_check_fails_on_an_edited_file(capsys, model_file):
    doc = json.loads(model_file.read_text())
    _shift_coef(doc)
    model_file.write_text(json.dumps(doc))
    code, _, err = _run(capsys, "fingerprint", model_file, "--check")
    assert code == 1 and "differs" in err


def _metadata_not_a_dict(doc):
    doc["metadata"] = "not a dict"


def _other_algorithm(doc):
    # A SHA-256 value under another algorithm's name used to pass: only the value was compared.
    doc["metadata"]["fingerprint"]["algorithm"] = "blake3"


def _malformed(doc):
    doc["metadata"]["fingerprint"]["value"] = 123


@pytest.mark.parametrize(
    "edit, message",
    [
        (_metadata_not_a_dict, "no stored fingerprint"),
        (_other_algorithm, "algorithm 'blake3'"),
        (_malformed, "Malformed metadata.fingerprint"),
    ],
)
def test_fingerprint_check_fails_when_it_cant_verify(capsys, model_file, edit, message):
    """--check fails, with the reason and no traceback, whenever it can't confirm the
    content: it's a gate, so it never passes what it didn't compare."""
    doc = json.loads(model_file.read_text())
    edit(doc)
    model_file.write_text(json.dumps(doc))
    code, out, err = _run(capsys, "fingerprint", model_file, "--check")
    assert code == 1 and message in err
    assert len(out.strip()) == 64  # the content's fingerprint is still printed


def test_pickle_is_refused_for_reading_commands(capsys, tmp_path):
    path = tmp_path / "model.pkl"
    _manager().save(MODEL, path, format_name="pickle")
    code, _, err = _run(capsys, "inspect", path)
    assert code == 1 and "pickle" in err.lower()


# --- verify -------------------------------------------------------------------------------


def test_verify(capsys, model_file):
    code, out, _ = _run(capsys, "verify", model_file)
    assert code == 0 and "Verified 3 rows" in out


def test_verify_json(capsys, model_file):
    code, out, _ = _run(capsys, "verify", model_file, "--json")
    assert code == 0 and json.loads(out)["ok"] is True


def test_verify_failure_exits_1(capsys, model_file):
    _restamped(model_file, _shift_coef)
    code, out, _ = _run(capsys, "verify", model_file)
    assert code == 1 and "predict differs on 3 of 3 rows" in out


def test_verify_without_rows(capsys, tmp_path):
    path = tmp_path / "plain.json"
    _manager().save(MODEL, path)
    code, out, err = _run(capsys, "verify", path)
    assert code == 0 and "Nothing to verify" in out and "warning" not in err
    code, _, _ = _run(capsys, "verify", path, "--require")
    assert code == 1


# --- predict ------------------------------------------------------------------------------

FRAME = pd.DataFrame(rng.rand(40, 3), columns=["a", "b", "c"])
LABELS = np.array(["no", "yes"] * 20)
CLASSIFIER = make_pipeline(StandardScaler(), LogisticRegression()).fit(FRAME, LABELS)
AXIS = [float(4000 - i) for i in range(SPECTRA.shape[1])]


def _csv(path, X, columns=None, ids=None):
    frame = pd.DataFrame(X, columns=columns)
    if ids is not None:
        frame.insert(0, "id", ids)
    frame.to_csv(path, index=False, header=columns is not None)
    return path


def _rows(out):
    return list(csv.reader(io.StringIO(out)))


def test_predict_csv_to_stdout(capsys, model_file, tmp_path):
    data = _csv(tmp_path / "x.csv", SPECTRA[:5], [f"f{i}" for i in range(20)])
    code, out, err = _run(capsys, "predict", model_file, data)
    assert code == 0, err
    rows = _rows(out)
    assert rows[0] == ["prediction"]
    np.testing.assert_array_equal(
        [float(r[0]) for r in rows[1:]], MODEL.predict(SPECTRA[:5]).ravel()
    )
    assert err == ""


def test_predict_classifier_with_ids_and_reordered_columns(capsys, tmp_path):
    model = tmp_path / "clf.json"
    _manager().save(CLASSIFIER, model)
    data = _csv(
        tmp_path / "x.csv",
        FRAME[["c", "a", "b"]].values[:3],
        ["c", "a", "b"],
        ["s1", "s2", "s3"],
    )
    code, out, err = _run(
        capsys,
        "predict",
        model,
        data,
        "--id-column",
        "id",
        "--method",
        "predict",
        "--method",
        "predict_proba",
    )
    assert code == 0, err
    rows = _rows(out)
    assert rows[0] == ["id", "prediction", "proba_no", "proba_yes"]
    assert [r[0] for r in rows[1:]] == ["s1", "s2", "s3"]
    expected = CLASSIFIER.predict_proba(FRAME[:3])
    np.testing.assert_array_equal(
        [[float(v) for v in r[2:]] for r in rows[1:]], expected
    )
    assert "reordered to match" in err


def test_predict_missing_column_exits_1(capsys, tmp_path):
    model = tmp_path / "clf.json"
    _manager().save(CLASSIFIER, model)
    data = _csv(tmp_path / "x.csv", FRAME.values[:3, :2], ["a", "b"])
    code, out, err = _run(capsys, "predict", model, data)
    assert code == 1 and out == ""
    assert "missing columns: 'c'" in err and "--no-check" in err


def test_predict_shifted_axis_exits_1(capsys, tmp_path):
    model = tmp_path / "pls.json"
    _manager().save(MODEL, model, feature_names=AXIS)
    good = _csv(tmp_path / "good.csv", SPECTRA[:3], [str(a) for a in AXIS])
    shifted = _csv(tmp_path / "shifted.csv", SPECTRA[:3], [str(a - 100) for a in AXIS])
    assert _run(capsys, "predict", model, good)[0] == 0
    code, _, err = _run(capsys, "predict", model, shifted)
    assert code == 1 and "the axis is shifted by -100" in err


def test_predict_numeric_names_written_differently(capsys, tmp_path):
    """Fitted on a DataFrame named 4000.0, ...: a header 4000, ... passes the axis check and
    must reach scikit-learn with the model's names, which it compares as text."""
    names = ["4000.0", "3999.0", "3998.0"]
    fitted = LinearRegression().fit(
        pd.DataFrame(SPECTRA[:, :3], columns=names), SPECTRA[:, 0]
    )
    model = tmp_path / "lr.json"
    _manager().save(fitted, model)
    written = _csv(tmp_path / "x.csv", SPECTRA[:3, :3], ["4000", "3999", "3998"])
    code, out, err = _run(capsys, "predict", model, written)
    assert code == 0, err
    assert "renamed to the model's" in err and "'4000' for '4000.0'" in err
    expected = fitted.predict(pd.DataFrame(SPECTRA[:3, :3], columns=names))
    # Equal up to rounding: the model gets the CSV's rows as a row-major array, which older
    # NumPy (1.23) sums in another order than the DataFrame (last-bit differences).
    np.testing.assert_allclose(
        [float(r[0]) for r in _rows(out)[1:]], expected, rtol=1e-12
    )
    shifted = _csv(tmp_path / "s.csv", SPECTRA[:3, :3], ["3900", "3899", "3898"])
    code, _, err = _run(capsys, "predict", model, shifted)
    assert code == 1 and "the axis is shifted by -100" in err


def test_predict_inverse_transform(capsys, tmp_path):
    """inverse_transform takes the transformed space: PCA(2) on 3 features takes 2 columns."""
    frame = pd.DataFrame(SPECTRA[:, :3], columns=["a", "b", "c"])
    pca = PCA(2).fit(frame)
    model = tmp_path / "pca.json"
    _manager().save(pca, model)
    scores = _csv(tmp_path / "scores.csv", pca.transform(frame[:5]), ["pca0", "pca1"])
    code, out, err = _run(
        capsys, "predict", model, scores, "--method", "inverse_transform"
    )
    assert code == 0, err
    rows = _rows(out)
    assert rows[0] == ["a", "b", "c"]
    np.testing.assert_allclose(
        [[float(v) for v in r] for r in rows[1:]],
        pca.inverse_transform(pca.transform(frame[:5])),
    )
    code, _, err = _run(
        capsys,
        "predict",
        model,
        scores,
        "--method",
        "transform",
        "--method",
        "inverse_transform",
    )
    assert code == 2 and "run it on its own" in err


class _ClosedPipe(io.StringIO):
    """stdout after the reader stopped (| head -1)."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def write(self, text):
        raise self.error


@pytest.mark.parametrize(
    "error, platform, expected",
    [
        (BrokenPipeError(errno.EPIPE, "Broken pipe"), "linux", 0),
        (OSError(errno.EINVAL, "Invalid argument"), "win32", 0),  # Windows' closed pipe
        (OSError(errno.EINVAL, "Invalid argument"), "linux", 2),  # a real error there
    ],
)
def test_predict_into_a_closed_pipe_exits_0_quietly(
    capsys, model_file, tmp_path, monkeypatch, error, platform, expected
):
    data = _csv(tmp_path / "x.csv", SPECTRA[:5], [f"f{i}" for i in range(20)])
    monkeypatch.setattr(sys, "stdout", _ClosedPipe(error))
    monkeypatch.setattr(sys, "platform", platform)
    code = cli.main(["predict", str(model_file), str(data)])
    err = capsys.readouterr().err
    assert code == expected
    assert (err == "") == (expected == 0), err


def test_predict_writes_utf8_to_a_windows_stdout(tmp_path, monkeypatch):
    """Piped on Windows, stdout is cp1252 with CRLF line ends: alpha can't be encoded and
    n-tilde would be a byte UTF-8 readers can't read. stdout gets the bytes -o would write.
    """
    X = np.random.RandomState(3).rand(40, 2)
    fitted = LogisticRegression().fit(X, np.where(X[:, 0] > 0.5, "α-pinene", "Säure"))
    model = tmp_path / "clf.json"
    _manager().save(fitted, model)
    data = _csv(tmp_path / "x.csv", X[:2], ["a", "b"], ["muestra-ñ", "試料-2"])
    expected = tmp_path / "expected.csv"
    args = ["predict", str(model), str(data), "--id-column", "id", "--method"]
    args += ["predict_proba"]  # class names in the header
    assert cli.main([*args, "-o", str(expected)]) == 0
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp1252", newline="\r\n")
    monkeypatch.setattr(sys, "stdout", stdout)
    assert cli.main(args) == 0
    stdout.flush()
    assert raw.getvalue() == expected.read_bytes()
    assert "α-pinene".encode("utf-8") in raw.getvalue()
    assert "muestra-ñ".encode("utf-8") in raw.getvalue()
    assert b"\r\n" not in raw.getvalue()


def test_predict_checks_names_without_pandas(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    model = tmp_path / "pls.json"
    _manager().save(MODEL, model, feature_names=AXIS)
    shifted = _csv(tmp_path / "shifted.csv", SPECTRA[:3], [str(a - 100) for a in AXIS])
    code, _, err = _run(capsys, "predict", model, shifted)
    assert code == 1 and "the axis is shifted by -100" in err


def test_predict_wrong_feature_count_exits_1(capsys, model_file, tmp_path):
    data = _csv(tmp_path / "x.csv", SPECTRA[:3, :5])
    code, _, err = _run(capsys, "predict", model_file, data, "--no-header")
    assert code == 1 and "X has 5 features, the model expects 20" in err
    code, _, err = _run(
        capsys, "predict", model_file, data, "--no-header", "--no-check"
    )
    assert code == 1 and "predict failed on the data" in err  # scikit-learn's own error


def test_predict_npy_in_and_out(capsys, model_file, tmp_path):
    np.save(tmp_path / "x.npy", SPECTRA[:4])
    out_path = tmp_path / "out.npy"
    code, _, err = _run(
        capsys, "predict", model_file, tmp_path / "x.npy", "-o", out_path
    )
    assert code == 0 and "predicted 4 rows with predict" in err
    np.testing.assert_array_equal(
        np.load(out_path).ravel(), MODEL.predict(SPECTRA[:4]).ravel()
    )


def test_predict_from_stdin(capsys, model_file, monkeypatch):
    text = (
        "\n".join(",".join(repr(float(v)) for v in row) for row in SPECTRA[:2]) + "\n"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    code, out, err = _run(capsys, "predict", model_file, "-", "--no-header")
    assert code == 0, err
    np.testing.assert_array_equal(
        [float(r[0]) for r in _rows(out)[1:]], MODEL.predict(SPECTRA[:2]).ravel()
    )


def test_predict_refuses_a_model_that_fails_verification(capsys, model_file, tmp_path):
    _restamped(model_file, _shift_coef)
    data = _csv(tmp_path / "x.csv", SPECTRA[:2])
    out_path = tmp_path / "out.csv"
    code, _, err = _run(
        capsys, "predict", model_file, data, "--no-header", "-o", out_path
    )
    assert code == 1 and "VerificationError" in err
    assert not out_path.exists()
    code, _, err = _run(
        capsys,
        "predict",
        model_file,
        data,
        "--no-header",
        "-o",
        out_path,
        "--no-verify",
    )
    assert code == 0 and out_path.exists()


def test_predict_refuses_an_edited_file(capsys, model_file, tmp_path):
    doc = json.loads(model_file.read_text())
    _shift_coef(doc)
    model_file.write_text(json.dumps(doc))
    data = _csv(tmp_path / "x.csv", SPECTRA[:2])
    code, _, err = _run(
        capsys, "predict", model_file, data, "--no-header", "--no-verify"
    )
    assert code == 1 and "FingerprintError" in err


def test_predict_refuses_pickle(capsys, tmp_path):
    path = tmp_path / "model.pkl"
    _manager().save(MODEL, path, format_name="pickle")
    data = _csv(tmp_path / "x.csv", SPECTRA[:2])
    code, _, err = _run(capsys, "predict", path, data, "--no-header")
    assert code == 1 and "pickle" in err.lower()  # as the other reading commands


def test_predict_forwards_warnings(capsys, model_file, tmp_path):
    _restamped(model_file, lambda doc: doc["metadata"].update(domain_version="0.0.1"))
    data = _csv(tmp_path / "x.csv", SPECTRA[:2])
    code, _, err = _run(capsys, "predict", model_file, data, "--no-header")
    assert code == 0 and "warning:" in err and "0.0.1" in err


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--method", "predict_proba"], "no usable method 'predict_proba'"),
        (["--method", "fit"], "no usable method 'fit' (available: predict, transform"),
        (["-o", "out.xlsx"], "can't tell the output format"),
    ],
)
def test_predict_usage_errors(capsys, model_file, tmp_path, extra, message):
    data = _csv(tmp_path / "x.csv", SPECTRA[:2])
    code, _, err = _run(capsys, "predict", model_file, data, "--no-header", *extra)
    assert code == 2 and message in err


def test_predict_checks_the_data_file_before_loading(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "read_document", lambda *a, **k: pytest.fail("model was read")
    )
    code, _, err = _run(
        capsys, "predict", tmp_path / "model.json", tmp_path / "missing.csv"
    )
    assert code == 2 and "missing.csv: no such file" in err
    code, _, err = _run(
        capsys, "predict", tmp_path / "model.json", tmp_path / "data.xlsx"
    )
    assert code == 2 and "can't tell the data format" in err


@pytest.mark.parametrize(
    "data_name, extra, no_pandas, no_engine, message",
    [
        (
            "x.csv",
            ["-o", "out.npy", "--method", "predict", "--method", "transform"],
            False,
            False,
            "can't take several methods",
        ),
        (
            "x.csv",
            ["-o", "out.npy", "--id-column", "id"],
            False,
            False,
            "can't take several methods or --id-column",
        ),
        (
            "x.csv",
            ["--id-column", "id", "--no-header"],
            False,
            False,
            "needs a header row",
        ),
        (
            "x.npy",
            ["--id-column", "id"],
            False,
            False,
            "needs a file with column names",
        ),
        (
            "x.csv",
            ["--method", "inverse_transform", "--method", "transform"],
            False,
            False,
            "run it on its own",
        ),
        (
            "x.csv",
            ["-o", "out.parquet"],
            True,
            False,
            "writing Parquet needs pandas and pyarrow",
        ),
        ("x.csv", ["-o", "out.parquet"], False, True, "writing Parquet needs pyarrow"),
        ("x.parquet", [], False, True, "reading Parquet needs pyarrow"),
    ],
)
def test_predict_checks_options_before_loading(
    capsys, tmp_path, monkeypatch, data_name, extra, no_pandas, no_engine, message
):
    data = tmp_path / data_name
    data.write_bytes(b"a,b\n1,2\n")  # only its existence matters here
    monkeypatch.setattr(
        cli, "read_document", lambda *a, **k: pytest.fail("model was read")
    )
    if no_pandas:
        monkeypatch.setattr(_predict, "_pandas", lambda: None)
    if no_engine:
        monkeypatch.setattr(_predict, "_parquet_engine", lambda: False)
    extra = [str(tmp_path / e) if e.startswith("out.") else e for e in extra]
    code, out, err = _run(capsys, "predict", tmp_path / "model.json", data, *extra)
    assert code == 2 and message in err, err
    assert not any(p.name.startswith("out.") for p in tmp_path.iterdir())


def test_predict_refuses_to_overwrite_an_input(capsys, model_file, tmp_path):
    data = _csv(tmp_path / "x.csv", SPECTRA[:3], [f"f{i}" for i in range(20)])
    (tmp_path / "sub").mkdir()
    before = model_file.read_bytes(), data.read_bytes()
    for target in (model_file, data, tmp_path / "sub" / ".." / "model.json"):
        code, out, err = _run(capsys, "predict", model_file, data, "-o", target)
        assert code == 2 and "is the input file" in err, err
    assert (model_file.read_bytes(), data.read_bytes()) == before


# --- convert ------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".yaml", ".msgpack", ".json"])
def test_convert_between_formats_keeps_the_fingerprint(capsys, model_file, suffix):
    out_path = model_file.with_name("out" + suffix)
    code, _, _ = _run(capsys, "convert", model_file, out_path)
    assert code == 0
    _, original, _ = _run(capsys, "fingerprint", model_file)
    _, converted, _ = _run(capsys, "fingerprint", out_path)
    assert original == converted
    code, _, _ = _run(capsys, "verify", out_path)
    assert code == 0


def test_convert_canonical_is_stable(capsys, model_file, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _run(capsys, "convert", model_file, a, "--canonical")
    _run(capsys, "convert", a, b, "--canonical")
    assert a.read_bytes() == b.read_bytes()
    assert "created_at" not in json.loads(a.read_text())["metadata"]


def test_convert_refuses_an_edited_file(capsys, model_file, tmp_path):
    doc = json.loads(model_file.read_text())
    _shift_coef(doc)
    model_file.write_text(json.dumps(doc))
    code, _, err = _run(capsys, "convert", model_file, tmp_path / "out.yaml")
    assert code == 1 and "FingerprintError" in err


def test_convert_refuses_an_edited_document_saved_as_pickle(
    capsys, model_file, tmp_path
):
    """An openmodels document pickled is re-encoded like any other: checked first. It used
    to be converted unchecked, its stale fingerprint copied to the new file."""
    doc = json.loads(model_file.read_text())
    _shift_coef(doc)
    path = tmp_path / "doc.pkl"
    path.write_bytes(pickle.dumps(doc))
    out_path = tmp_path / "out.yaml"
    code, _, err = _run(capsys, "convert", path, out_path, "--trust-input")
    assert code == 1 and "FingerprintError" in err and not out_path.exists()


def test_convert_canonical_pickle_is_a_usage_error(capsys, model_file, tmp_path):
    code, _, err = _run(
        capsys, "convert", model_file, tmp_path / "out.pkl", "--canonical"
    )
    assert code == 2 and "Canonical output isn't available" in err


def test_convert_unknown_output_suffix(capsys, model_file, tmp_path):
    code, _, err = _run(capsys, "convert", model_file, tmp_path / "out.bin")
    assert code == 2 and "--to" in err


@pytest.mark.parametrize("fmt", ["pickle", "joblib"])
def test_convert_from_pickle_or_joblib_needs_trust(capsys, tmp_path, fmt):
    path = tmp_path / ("model.pkl" if fmt == "pickle" else "model.joblib")
    if fmt == "pickle":
        path.write_bytes(pickle.dumps(MODEL))
    else:
        joblib.dump(MODEL, path)
    out_path = tmp_path / "model.json"
    code, _, err = _run(capsys, "convert", path, out_path)
    assert code == 2 and "--trust-input" in err and not out_path.exists()
    code, _, err = _run(capsys, "convert", path, out_path, "--trust-input")
    assert code == 0 and "can run code" in err
    loaded = _manager().load(out_path)
    np.testing.assert_allclose(loaded.predict(SPECTRA), MODEL.predict(SPECTRA))


def test_convert_openmodels_pickle_document(capsys, tmp_path):
    """openmodels' own pickle format holds a document, not a model: it's re-encoded."""
    path = tmp_path / "model.pkl"
    _manager().save(MODEL, path, format_name="pickle")
    out_path = tmp_path / "model.json"
    code, _, _ = _run(capsys, "convert", path, out_path, "--trust-input")
    assert code == 0
    assert _manager().load(out_path).predict(SPECTRA).shape == (30,)


def test_convert_custom_estimator_from_pickle(capsys, tmp_path, monkeypatch):
    path = tmp_path / "custom.pkl"
    path.write_bytes(pickle.dumps(Doubler().fit(SPECTRA)))
    monkeypatch.setattr(sys.modules[__name__], "CUSTOM", CUSTOM, raising=False)
    code, _, err = _run(
        capsys,
        "convert",
        path,
        tmp_path / "custom.json",
        "--trust-input",
        "--estimators",
        f"{__name__}:CUSTOM",
    )
    assert code == 0, err


def test_convert_from_skops(capsys, tmp_path):
    sio = pytest.importorskip("skops.io")
    path = tmp_path / "model.skops"
    sio.dump(MODEL, path)
    code, _, err = _run(capsys, "convert", path, tmp_path / "out.json", "--trust-input")
    assert code == 0, err


def test_convert_from_skops_without_skops(capsys, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "skops", None)
    path = tmp_path / "model.skops"
    path.write_bytes(b"not really")
    code, _, err = _run(capsys, "convert", path, tmp_path / "out.json")
    assert code == 2 and "pip install skops" in err


# --- Plugins (openmodels.cli entry points) ------------------------------------------------


class _EntryPoint:
    def __init__(self, name, register):
        self.name, self.value, self._register = name, f"tests:{name}", register

    def load(self):
        if isinstance(self._register, Exception):
            raise self._register
        return self._register


def _hello_plugin(sub):
    p = sub.add_parser("hello", help="say hello")
    p.add_argument("--to", default="world")
    p.set_defaults(func=lambda args: print(f"hello {args.to}") or 0)


def test_plugin_adds_a_command(capsys, monkeypatch):
    monkeypatch.setattr(
        cli, "_entry_points", lambda: [_EntryPoint("hello", _hello_plugin)]
    )
    code, out, _ = _run(capsys, "--help")
    assert "hello" in out
    code, out, _ = _run(capsys, "hello", "--to", "spectra")
    assert code == 0 and out.strip() == "hello spectra"


def test_plugin_can_provide_a_hub_command(capsys, monkeypatch):
    def plugin(sub):
        sub.add_parser("pull").set_defaults(func=lambda args: 0)

    monkeypatch.setattr(cli, "_entry_points", lambda: [_EntryPoint("hub", plugin)])
    code, _, err = _run(capsys, "pull")
    assert code == 0 and "openmodels-hub" not in err


@pytest.mark.parametrize(
    "broken",
    [ImportError("no module"), lambda sub: 1 / 0],
    ids=["fails to load", "fails to register"],
)
def test_broken_plugin_is_skipped_with_a_warning(
    capsys, monkeypatch, model_file, broken
):
    monkeypatch.setattr(
        cli,
        "_entry_points",
        lambda: [_EntryPoint("broken", broken), _EntryPoint("hello", _hello_plugin)],
    )
    code, _, err = _run(capsys, "fingerprint", model_file)
    assert code == 0
    assert "skipping openmodels CLI plugin 'broken'" in err
    code, out, _ = _run(capsys, "hello")
    assert code == 0 and "hello world" in out
