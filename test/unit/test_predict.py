"""
`openmodels._predict`: what ``openmodels predict`` reads, runs and writes.
"""

import builtins
import io

import numpy as np
import pandas as pd
import pytest

from openmodels import _predict
from openmodels._predict import read_data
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


def test_id_column_can_be_anywhere(tmp_path, reader):
    text = "a,id,b\n1,x,2\n3,y,4\n"
    data = read_data(_write(tmp_path, "x.csv", text), id_column="id")
    np.testing.assert_array_equal(_values(data.X), [[1, 2], [3, 4]])
    assert data.columns == ["a", "b"]
    assert data.ids == ["x", "y"]


def test_csv_without_header(tmp_path, reader):
    data = read_data(_write(tmp_path, "x.csv", "1,2\n3,4\n"), header=False)
    np.testing.assert_array_equal(_values(data.X), [[1, 2], [3, 4]])
    assert data.columns is None and data.ids is None
    assert isinstance(data.X, np.ndarray)  # no names to keep


def test_tsv(tmp_path, reader):
    data = read_data(_write(tmp_path, "x.tsv", "a\tb\n1\t2\n"))
    np.testing.assert_array_equal(_values(data.X), [[1, 2]])
    assert data.columns == ["a", "b"]


def test_stdin_is_csv(reader):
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
    def no_engine(*args, **kwargs):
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
def test_usage_errors(tmp_path, reader, name, kwargs, message):
    if name != "missing.csv":
        if name.endswith(".npy"):
            np.save(tmp_path / name, VALUES)
        else:
            _write(tmp_path, name, "a,b\n1,2\n")
    with pytest.raises(UsageError, match=message):
        read_data(str(tmp_path / name), **kwargs)


@pytest.mark.parametrize(
    "text, message",
    [
        ("a,b\n", "no rows to predict on"),
        ("", "no rows to predict on|No columns to parse"),
    ],
)
def test_empty_data(tmp_path, reader, text, message):
    with pytest.raises((UsageError, ValueError), match=message):
        read_data(_write(tmp_path, "x.csv", text))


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
