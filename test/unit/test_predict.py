"""
`openmodels._predict`: what ``openmodels predict`` reads, runs and writes.
"""

import builtins
import csv
import datetime
import io
import json
import os
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.multioutput import ClassifierChain
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

from openmodels import _predict
from openmodels._predict import (
    available_methods,
    choose_methods,
    prepare,
    read_data,
    run,
    write_output,
)
from openmodels.cli import UsageError

CSV = "sample_id,4000.0,3999.0,3998.0\ns1,0.5,0.25,1e-07\ns2,1.5,,2.0\n"
VALUES = np.array([[0.5, 0.25, 1e-07], [1.5, np.nan, 2.0]])


@pytest.fixture(params=["pandas", "plain"])
def reader(request, monkeypatch):
    """Run each reading test with pandas and with the stdlib fallback."""
    if request.param == "plain":
        monkeypatch.setattr(_predict, "_pandas", lambda: None)
    return request.param


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _values(X):
    return np.asarray(X, dtype=float)


# --- Formats ------------------------------------------------------------------------------


def test_csv_with_header_and_id_column(tmp_path, reader):
    data = read_data(_write(tmp_path, "x.csv", CSV), id_column="sample_id")
    np.testing.assert_array_equal(_values(data.X), VALUES)
    assert data.columns == ["4000.0", "3999.0", "3998.0"]  # numeric names kept as text
    assert data.ids == ["s1", "s2"]
    if reader == "pandas":
        assert isinstance(data.X, pd.DataFrame)
        assert list(data.X.columns) == data.columns
    else:
        assert isinstance(data.X, np.ndarray)


@pytest.mark.usefixtures("reader")
def test_floats_are_read_exactly(tmp_path):
    values = np.random.RandomState(1).rand(200, 5) * 10.0 ** np.arange(-3, 2)
    lines = [",".join(repr(float(v)) for v in row) for row in values]
    text = "\n".join(["a,b,c,d,e", *lines]) + "\n"
    data = read_data(_write(tmp_path, "x.csv", text))
    np.testing.assert_array_equal(
        _values(data.X), values
    )  # bit-exact, not approximately


@pytest.mark.parametrize(
    "version, options",
    [
        ("2.2.0", {"float_precision": "round_trip"}),
        ("3.0.6", {"float_precision": "round_trip"}),
        ("3.1.0", {}),  # exact by default; the option is deprecated (Pandas4Warning)
        ("3.1.2", {}),
        ("4.0.0.dev0+123", {}),
        ("unusual", {}),
    ],
)
def test_exact_floats_option_follows_the_pandas_version(version, options):
    class FakePandas:
        __version__ = version

    assert _predict._exact_floats(FakePandas) == options


def test_reading_csv_gives_no_pandas_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_data(_write(tmp_path, "x.csv", "a,b\n0.1,0.2\n"))


def test_arrays_are_row_major(tmp_path, reader):
    """pandas gives column-major arrays; BLAS can round differently for them (CI on Linux)."""
    path = _write(tmp_path, "x.csv", "1,2,3\n4,5,6\n")
    data = read_data(path, header=False)
    assert data.X.flags.c_contiguous
    np.save(tmp_path / "f.npy", np.asfortranarray(np.arange(6.0).reshape(2, 3)))
    assert read_data(str(tmp_path / "f.npy")).X.flags.c_contiguous
    # A header read with pandas gives a DataFrame; a model fitted on an array gets an array.
    with_header = read_data(_write(tmp_path, "h.csv", "a,b\n1,2\n3,4\n"))
    on_array = PCA(1).fit(np.arange(6.0).reshape(3, 2))
    X, _, _ = prepare(on_array, None, with_header)
    assert isinstance(X, np.ndarray) and X.flags.c_contiguous, reader


@pytest.mark.usefixtures("reader")
def test_id_column_can_be_anywhere(tmp_path):
    text = "a,id,b\n1,x,2\n3,y,4\n"
    data = read_data(_write(tmp_path, "x.csv", text), id_column="id")
    np.testing.assert_array_equal(_values(data.X), [[1, 2], [3, 4]])
    assert data.columns == ["a", "b"]
    assert data.ids == ["x", "y"]


IDS = ["001", "NA", "12345678901234567890", ""]


@pytest.mark.usefixtures("reader")
@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_ids_are_kept_as_written(tmp_path, suffix):
    """pandas would read 001 as 1.0, NA as NaN and the barcode as a rounded float."""
    text = "sid,a\n" + "".join(f"{sid},{i}\n" for i, sid in enumerate(IDS))
    data = read_data(_write(tmp_path, "x.csv", text), id_column="sid")
    assert data.ids == IDS
    out = tmp_path / f"out{suffix}"
    write_output(str(out), ["prediction"], [_values(data.X)], data.ids, "sid")
    written = out.read_text(encoding="utf-8")
    if suffix == ".json":
        assert [row[0] for row in json.loads(written)["rows"]] == IDS
    else:
        assert [row[0] for row in _read_csv(written)[1:]] == IDS


@pytest.mark.usefixtures("reader")
def test_missing_values_still_read_as_nan_next_to_an_id_column(tmp_path):
    data = read_data(_write(tmp_path, "x.csv", "sid,a,b\nNA,NA,1\n"), id_column="sid")
    assert data.ids == ["NA"]
    values = _values(data.X)
    assert np.isnan(values[0, 0]) and values[0, 1] == 1


@pytest.mark.usefixtures("reader")
@pytest.mark.parametrize("text", ["a,b,c\n1,2,3,\n4,5,6,\n", "a,b,c\n1,2,3,\n4,5,6\n"])
def test_a_trailing_delimiter_does_not_shift_columns(tmp_path, text):
    data = read_data(_write(tmp_path, "x.csv", text))
    assert data.columns == ["a", "b", "c"]
    np.testing.assert_array_equal(_values(data.X), [[1, 2, 3], [4, 5, 6]])


@pytest.mark.usefixtures("reader")
def test_an_extra_value_is_an_error_not_a_dropped_value(tmp_path):
    with pytest.raises(ValueError, match="more values than the header|3 values"):
        read_data(_write(tmp_path, "x.csv", "a,b\n1,2,9\n"))


@pytest.mark.usefixtures("reader")
def test_a_byte_order_mark_is_dropped(tmp_path):
    text = "﻿sid,a,b\ns1,1,2\n"
    path = tmp_path / "x.csv"
    path.write_bytes(text.encode("utf-8"))
    for data in (
        read_data(str(path), id_column="sid"),
        read_data("-", id_column="sid", stdin=io.StringIO(text)),
    ):
        assert data.columns == ["a", "b"] and data.ids == ["s1"]
        np.testing.assert_array_equal(_values(data.X), [[1, 2]])


@pytest.mark.usefixtures("reader")
def test_csv_without_header(tmp_path):
    data = read_data(_write(tmp_path, "x.csv", "1,2\n3,4\n"), header=False)
    np.testing.assert_array_equal(_values(data.X), [[1, 2], [3, 4]])
    assert data.columns is None and data.ids is None
    assert isinstance(data.X, np.ndarray)  # no names to keep


@pytest.mark.usefixtures("reader")
def test_tsv_input(tmp_path):
    data = read_data(_write(tmp_path, "x.tsv", "a\tb\n1\t2\n"))
    np.testing.assert_array_equal(_values(data.X), [[1, 2]])
    assert data.columns == ["a", "b"]


@pytest.mark.usefixtures("reader")
def test_stdin_is_csv():
    data = read_data("-", stdin=io.StringIO("a,b\n1,2\n3,4\n"))
    np.testing.assert_array_equal(_values(data.X), [[1, 2], [3, 4]])
    assert data.columns == ["a", "b"]


def test_npy(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, VALUES)
    data = read_data(str(path))
    np.testing.assert_array_equal(data.X, VALUES)
    assert data.columns is None and data.ids is None


def test_npy_with_objects_is_refused(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, np.array([[1, "a"]], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="holds Python objects"):
        read_data(str(path))


def test_text_columns_need_pandas_only_without_it(tmp_path, reader):
    path = _write(tmp_path, "x.csv", "colour,size\nred,1\nblue,2\n")
    if reader == "pandas":
        data = read_data(path)
        assert data.X["colour"].tolist() == ["red", "blue"]
    else:
        with pytest.raises(
            UsageError, match=r"line 2: 'red' isn't a number.*pip install pandas"
        ):
            read_data(path)


def test_parquet_without_pandas_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    path = tmp_path / "x.parquet"
    path.write_bytes(b"PAR1")
    with pytest.raises(UsageError, match="pandas and pyarrow"):
        read_data(str(path))


def test_parquet_without_an_engine_is_a_usage_error(tmp_path, monkeypatch):
    def no_engine(*_args, **_kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", no_engine)
    path = tmp_path / "x.parquet"
    path.write_bytes(b"PAR1")
    with pytest.raises(UsageError, match="needs pyarrow"):
        read_data(str(path))


def test_pandas_is_imported_only_to_read_text(tmp_path, monkeypatch):
    path = tmp_path / "x.npy"
    np.save(path, VALUES)
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "pandas", "reading .npy imported pandas"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    read_data(str(path))


# --- Problems -----------------------------------------------------------------------------


@pytest.mark.usefixtures("reader")
@pytest.mark.parametrize(
    "name, kwargs, message",
    [
        ("x.xlsx", {}, "can't tell the data format"),
        ("missing.csv", {}, "no such file"),
        ("x.csv", {"id_column": "nope"}, r"no column 'nope'; columns: 'a', 'b'"),
        ("x.csv", {"id_column": "a", "header": False}, "needs a header row"),
        ("x.npy", {"id_column": "a"}, "needs a file with column names"),
    ],
)
def test_usage_errors(tmp_path, name, kwargs, message):
    if name != "missing.csv":
        if name.endswith(".npy"):
            np.save(tmp_path / name, VALUES)
        else:
            _write(tmp_path, name, "a,b\n1,2\n")
    with pytest.raises(UsageError, match=message):
        read_data(str(tmp_path / name), **kwargs)


@pytest.mark.usefixtures("reader")
@pytest.mark.parametrize(
    "text, message",
    [
        ("a,b\n", "no rows to predict on"),
        ("", "no rows to predict on|No columns to parse"),
    ],
)
def test_empty_data(tmp_path, text, message):
    with pytest.raises((UsageError, ValueError), match=message):
        read_data(_write(tmp_path, "x.csv", text))


@pytest.mark.usefixtures("reader")
@pytest.mark.parametrize("text", ["", "\n\n", "sid,a\n"])
def test_empty_data_with_an_id_column_is_a_usage_error(tmp_path, text):
    with pytest.raises(UsageError, match="no rows to predict on"):
        read_data(_write(tmp_path, "x.csv", text), id_column="sid")


def test_line_numbers_count_blank_lines_without_pandas(tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    with pytest.raises(ValueError, match="line 4: 1 values, expected 2"):
        read_data(_write(tmp_path, "x.csv", "a,b\n\n1,2\n3\n"))


def test_one_dimensional_npy_is_a_usage_error(tmp_path):
    np.save(tmp_path / "x.npy", np.arange(3.0))
    with pytest.raises(UsageError, match=r"must be 2-D .* got shape \(3,\)"):
        read_data(str(tmp_path / "x.npy"))


def test_ragged_csv_without_pandas_names_the_line(tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    with pytest.raises(ValueError, match="line 3: 1 values, expected 2"):
        read_data(_write(tmp_path, "x.csv", "a,b\n1,2\n3\n"))


def test_missing_cells_read_as_nan_without_pandas(tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    data = read_data(_write(tmp_path, "x.csv", "a,b,c\nNA,,null\n"))
    assert np.isnan(data.X).all()


# --- Choosing methods ---------------------------------------------------------------------

rng = np.random.RandomState(0)
X3 = rng.rand(40, 3)
LABELS = np.array(["no", "yes"] * 20)
LABELS3 = np.array(["a", "b", "c", "d"] * 10)[:40]


def test_default_is_predict_else_transform():
    assert choose_methods(LinearRegression().fit(X3, X3[:, 0])) == ["predict"]
    assert choose_methods(PCA(2).fit(X3)) == ["transform"]
    assert choose_methods(KMeans(2, n_init=2, random_state=0).fit(X3)) == ["predict"]


def test_no_default_method_lists_the_available_ones():
    with pytest.raises(
        UsageError, match=r"neither predict nor transform.*available: score_samples"
    ):
        choose_methods(KernelDensity().fit(X3))


def test_requested_methods_keep_order_once_each():
    model = LogisticRegression().fit(X3, LABELS)
    assert choose_methods(model, ["predict_proba", "predict", "predict_proba"]) == [
        "predict_proba",
        "predict",
    ]


def test_unavailable_method_is_a_usage_error():
    model = LinearRegression().fit(X3, X3[:, 0])
    with pytest.raises(
        UsageError, match=r"no usable method 'predict_proba' \(available: predict\)"
    ):
        choose_methods(model, ["predict_proba"])


def test_methods_that_depend_on_steps_follow_available_if():
    without = make_pipeline(StandardScaler(), LinearSVC()).fit(X3, LABELS)
    with_proba = make_pipeline(StandardScaler(), LogisticRegression()).fit(X3, LABELS)
    assert "predict_proba" not in available_methods(without)
    assert "predict_proba" in available_methods(with_proba)


# --- Running them and naming the columns ----------------------------------------------------


def test_regressor_prediction_column():
    model = LinearRegression().fit(X3, X3[:, 0])
    columns, blocks = run(model, X3, ["predict"])
    assert columns == ["prediction"]
    np.testing.assert_array_equal(blocks[0][:, 0], model.predict(X3))


def test_several_targets():
    model = PLSRegression(2).fit(X3, X3[:, :2])
    columns, blocks = run(model, X3, ["predict"])
    assert columns == ["prediction_0", "prediction_1"]
    np.testing.assert_array_equal(blocks[0], model.predict(X3))


def test_classifier_columns_are_named_by_class():
    model = LogisticRegression().fit(X3, LABELS)
    columns, blocks = run(
        model,
        X3,
        ["predict", "predict_proba", "predict_log_proba", "decision_function"],
    )
    assert columns == [
        "prediction",
        "proba_no",
        "proba_yes",
        "log_proba_no",
        "log_proba_yes",
        "decision",
    ]
    assert blocks[0][:, 0].tolist() == model.predict(X3).tolist()
    np.testing.assert_array_equal(blocks[1], model.predict_proba(X3))


def test_multiclass_decision_function_per_class():
    model = LogisticRegression().fit(X3, LABELS3)
    columns, _ = run(model, X3, ["decision_function"])
    assert columns == ["decision_a", "decision_b", "decision_c", "decision_d"]


SEPARATE = np.vstack(
    [rng.randn(10, 2) + c for c in ([0, 0], [10, 0], [0, 10])]
)  # classes a, b, c far apart, so each pair's sign is clear
SEPARATE_LABELS = np.repeat(["a", "b", "c"], 10)


@pytest.mark.parametrize("pipeline", [False, True])
def test_one_vs_one_decision_columns_are_named_by_pair(pipeline):
    svc = SVC(decision_function_shape="ovo")
    model = make_pipeline(StandardScaler(), svc) if pipeline else svc
    model.fit(SEPARATE, SEPARATE_LABELS)
    columns, blocks = run(model, np.array([[0, 0], [10, 0]]), ["decision_function"])
    assert columns == ["decision_a_vs_b", "decision_a_vs_c", "decision_b_vs_c"]
    # scikit-learn's order, a positive value favouring the pair's first class: a point of
    # class a wins both of a's pairs, a point of class b loses a_vs_b and wins b_vs_c.
    assert blocks[0][0, 0] > 0 and blocks[0][0, 1] > 0
    assert blocks[0][1, 0] < 0 and blocks[0][1, 2] > 0


def test_one_vs_rest_decision_columns_keep_class_names():
    model = SVC(decision_function_shape="ovr").fit(SEPARATE, SEPARATE_LABELS)
    columns, _ = run(model, SEPARATE, ["decision_function"])
    assert columns == ["decision_a", "decision_b", "decision_c"]


def test_classifier_chain_columns_are_numbered_per_output(tmp_path):
    """classes_ is one array per output, but predict_proba is one 2-D array."""
    Y = np.column_stack([LABELS == "yes", X3[:, 0] > 0.5]).astype(int)
    model = ClassifierChain(LogisticRegression()).fit(X3, Y)
    columns, blocks = run(model, X3, ["predict_proba", "decision_function"])
    assert columns == ["proba_0", "proba_1", "decision_0", "decision_1"]
    out = io.StringIO()
    write_output(None, columns, blocks, stdout=out)
    assert _read_csv(out.getvalue())[0] == columns
    pytest.importorskip("pyarrow")  # Parquet refuses duplicate names
    path = tmp_path / "out.parquet"
    write_output(str(path), columns, blocks)
    assert list(pd.read_parquet(path).columns) == columns


def test_classes_that_are_the_same_as_text_are_numbered():
    assert _predict._names(None, "predict_proba", 2, [1, "1"]) == ["proba_0", "proba_1"]


def test_multi_output_classifier_probabilities():
    y = np.column_stack([LABELS, LABELS3])
    model = RandomForestClassifier(5, random_state=0).fit(X3, y)
    columns, blocks = run(model, X3, ["predict", "predict_proba"])
    assert columns == [
        "prediction_0",
        "prediction_1",
        "proba_0_no",
        "proba_0_yes",
        "proba_1_a",
        "proba_1_b",
        "proba_1_c",
        "proba_1_d",
    ]
    assert blocks[1].shape == (40, 6)


def test_transform_uses_feature_names_out():
    model = PCA(2).fit(X3)
    columns, blocks = run(model, X3, ["transform", "score_samples"])
    assert columns == ["pca0", "pca1", "score"]
    np.testing.assert_array_equal(blocks[0], model.transform(X3))


def test_inverse_transform_names_the_input_features():
    frame = pd.DataFrame(X3, columns=["a", "b", "c"])
    on_frame = PCA(3).fit(frame)
    assert run(on_frame, on_frame.transform(frame), ["inverse_transform"])[0] == [
        "a",
        "b",
        "c",
    ]
    on_array = PCA(3).fit(X3)
    assert run(on_array, X3, ["inverse_transform"])[0] == [
        "inverse_transform_0",
        "inverse_transform_1",
        "inverse_transform_2",
    ]


class _Unnamed(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, :2]


class _ListLabels(BaseEstimator):
    """A custom estimator whose predict returns a plain list, not an array."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return ["a" if row[0] > 0.5 else "b" for row in np.asarray(X)]


def test_a_list_of_labels_is_one_prediction_column():
    columns, blocks = run(_ListLabels().fit(X3), X3, ["predict"])
    assert columns == ["prediction"]
    assert blocks[0].shape == (40, 1)
    assert blocks[0][:, 0].tolist() == _ListLabels().predict(X3)


def test_inverse_transform_runs_alone():
    model = PCA(2).fit(X3)
    assert choose_methods(model, ["inverse_transform"]) == ["inverse_transform"]
    with pytest.raises(UsageError, match="run it on its own"):
        choose_methods(model, ["transform", "inverse_transform"])


def test_inverse_transform_data_is_not_checked_against_the_input():
    model = PCA(2).fit(pd.DataFrame(X3, columns=["a", "b", "c"]))
    scores = pd.DataFrame(model.transform(pd.DataFrame(X3, columns=["a", "b", "c"])))
    data = _predict.Data(scores, ["pca0", "pca1"], None)
    contract = {"inputs": {"n_features": 3, "feature_names": ["a", "b", "c"]}}
    X, notes, problems = prepare(model, contract, data, ["inverse_transform"])
    assert problems == [] and notes == []
    assert isinstance(X, np.ndarray) and X.shape == (40, 2)


def test_transform_without_names_is_numbered():
    assert run(_Unnamed().fit(X3), X3, ["transform"])[0] == [
        "transform_0",
        "transform_1",
    ]


def test_sparse_output_is_made_dense():
    cats = np.array([["x"], ["y"], ["z"], ["x"]])
    model = OneHotEncoder().fit(cats)
    columns, blocks = run(model, cats, ["transform"])
    assert columns == ["x0_x", "x0_y", "x0_z"]
    assert isinstance(blocks[0], np.ndarray)
    np.testing.assert_array_equal(blocks[0], model.transform(cats).toarray())


def test_too_large_sparse_output_is_refused(monkeypatch):
    monkeypatch.setattr(_predict, "MAX_OUTPUT_VALUES", 5)
    cats = np.array([["x"], ["y"], ["z"]])
    with pytest.raises(UsageError, match="9 values, too many"):
        run(OneHotEncoder().fit(cats), cats, ["transform"])


def test_method_failing_on_the_data_is_a_value_error():
    model = LinearRegression().fit(X3, X3[:, 0])
    with pytest.raises(
        ValueError, match="predict failed on the data: ValueError: .*features"
    ):
        run(model, rng.rand(2, 5), ["predict"])


# --- Writing the output ---------------------------------------------------------------------

FLOATS = np.array([[0.1, 1 / 3], [1e-300, -2.5e16], [np.nan, np.inf]])
LABEL_BLOCK = np.array([["yes"], ["no"], ["yes"]])


def _read_csv(text, delimiter=","):
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))


def test_csv_on_stdout_round_trips_floats_exactly():
    out = io.StringIO()
    n = write_output(None, ["label", "p0", "p1"], [LABEL_BLOCK, FLOATS], stdout=out)
    assert n == 3
    rows = _read_csv(out.getvalue())
    assert rows[0] == ["label", "p0", "p1"]
    assert [r[0] for r in rows[1:]] == ["yes", "no", "yes"]
    back = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    np.testing.assert_array_equal(back, FLOATS)  # NaN == NaN here, and bit-exact floats


def test_float32_round_trips_exactly():
    block = np.array([[0.1], [1 / 3]], dtype=np.float32)
    out = io.StringIO()
    write_output("-", ["x"], [block], stdout=out)
    back = np.array(
        [float(r[0]) for r in _read_csv(out.getvalue())[1:]], dtype=np.float32
    )
    np.testing.assert_array_equal(back, block[:, 0])


def test_ids_come_first(tmp_path):
    path = tmp_path / "out.csv"
    write_output(
        str(path), ["prediction"], [np.array([[1.5], [2.5]])], ["s1", "s2"], "sample_id"
    )
    assert _read_csv(path.read_text(encoding="utf-8")) == [
        ["sample_id", "prediction"],
        ["s1", "1.5"],
        ["s2", "2.5"],
    ]


def test_numpy_ids_are_written_plainly():
    out = io.StringIO()
    write_output(None, ["p"], [np.array([[1.0]])], [np.int64(7)], "id", stdout=out)
    assert _read_csv(out.getvalue())[1] == ["7", "1.0"]


def test_tsv_output(tmp_path):
    path = tmp_path / "out.tsv"
    write_output(str(path), ["a", "b"], [np.array([[1, 2]])])
    assert path.read_text(encoding="utf-8") == "a\tb\n1\t2\n"


def test_json_is_strict(tmp_path):
    path = tmp_path / "out.json"
    write_output(
        str(path), ["label", "p0", "p1"], [LABEL_BLOCK, FLOATS], ["a", "b", "c"], "id"
    )
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    doc = json.loads(text)
    assert doc["columns"] == ["id", "label", "p0", "p1"]
    assert doc["rows"][0] == ["a", "yes", 0.1, 1 / 3]
    assert doc["rows"][2] == ["c", "yes", None, None]


def test_npy_holds_one_bare_array(tmp_path):
    path = tmp_path / "out.npy"
    assert write_output(str(path), ["p0", "p1"], [FLOATS]) == 3
    np.testing.assert_array_equal(np.load(path), FLOATS)


def test_npy_with_an_upper_case_suffix_is_written_as_named(tmp_path):
    path = tmp_path / "OUT.NPY"
    write_output(str(path), ["p0", "p1"], [FLOATS])
    assert [p.name for p in tmp_path.iterdir()] == ["OUT.NPY"]  # not OUT.NPY.npy
    np.testing.assert_array_equal(np.load(path), FLOATS)


def test_json_takes_ids_of_any_type(tmp_path):
    ids = [
        pd.Timestamp("2024-01-02 03:04:05"),
        datetime.date(2024, 1, 2),
        np.datetime64("2024-01-02"),
        Decimal("1.10"),
        b"ab",
        pd.NaT,
        pd.NA,
        np.float64("nan"),
    ]
    path = tmp_path / "out.json"
    write_output(str(path), ["p"], [np.zeros((len(ids), 1))], ids, "id")
    assert [row[0] for row in json.loads(path.read_text(encoding="utf-8"))["rows"]] == [
        "2024-01-02T03:04:05",
        "2024-01-02",
        "2024-01-02",
        "1.10",
        "ab",
        None,
        None,
        None,
    ]


@pytest.mark.parametrize("name", ["out.csv", "out.json", "out.npy"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_failed_write_leaves_no_partial_file(tmp_path, monkeypatch, name, existing):
    path = tmp_path / name
    if existing:
        path.write_text("before", encoding="utf-8")
    real_open = builtins.open

    class Failing:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def write(self, data):
            self.f.write(data[: len(data) // 2])  # part of it, then the disk fills up
            raise OSError("No space left on device")

    def failing_open(file, mode="r", *args, **kwargs):
        if str(file).endswith(".part"):
            return Failing(real_open(file, mode, *args, **kwargs))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)
    with pytest.raises(OSError, match="No space"):
        write_output(str(path), ["p0", "p1"], [FLOATS])
    monkeypatch.undo()
    assert [p.name for p in tmp_path.iterdir()] == ([name] if existing else [])
    if existing:
        assert path.read_text(encoding="utf-8") == "before"


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_output_files_get_the_usual_mode(tmp_path):
    path = tmp_path / "out.csv"
    write_output(str(path), ["p0", "p1"], [FLOATS])
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask


def test_npy_string_labels_without_pickle(tmp_path):
    path = tmp_path / "out.npy"
    write_output(str(path), ["label"], [LABEL_BLOCK.astype(object)])
    assert np.load(path, allow_pickle=False).tolist() == LABEL_BLOCK.tolist()


@pytest.mark.parametrize(
    "blocks, ids, message",
    [
        ([LABEL_BLOCK, FLOATS], None, "can't take several methods"),
        ([FLOATS], ["a", "b", "c"], "can't take several methods or --id-column"),
        ([np.array([[{"a": 1}]], dtype=object)], None, "Python objects"),
    ],
)
def test_npy_refusals(tmp_path, blocks, ids, message):
    with pytest.raises(UsageError, match=message):
        write_output(str(tmp_path / "out.npy"), ["x"], blocks, ids)
    assert not (tmp_path / "out.npy").exists()


def test_unknown_output_suffix(tmp_path):
    with pytest.raises(UsageError, match="can't tell the output format"):
        write_output(str(tmp_path / "out.xlsx"), ["x"], [FLOATS])


def test_parquet_without_pandas(tmp_path, monkeypatch):
    monkeypatch.setattr(_predict, "_pandas", lambda: None)
    with pytest.raises(UsageError, match="pandas and pyarrow"):
        write_output(str(tmp_path / "out.parquet"), ["p0", "p1"], [FLOATS])


def test_parquet_without_an_engine(tmp_path, monkeypatch):
    def no_engine(*_args, **_kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", no_engine)
    with pytest.raises(UsageError, match="needs pyarrow"):
        write_output(str(tmp_path / "out.parquet"), ["p0", "p1"], [FLOATS])
