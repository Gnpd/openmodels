"""
Running a saved model on a data file: the logic behind ``openmodels predict``.

Kept out of ``cli.py`` and free of argparse, so each piece can be tested on its own. pandas is
optional: with it, CSV keeps column names and types and Parquet can be read; without it, ``.npy``
and numeric CSV still work. It's imported only when a text or Parquet file is read.
"""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, TextIO

import numpy as np

from .cli import UsageError

#: Data formats by file suffix; ``-`` (stdin) is CSV.
DATA_SUFFIXES = {".csv": "csv", ".tsv": "tsv", ".npy": "npy", ".parquet": "parquet"}

# Cells read as missing (NaN) by the CSV reader without pandas, as pandas reads them by default.
_MISSING = {"", "na", "n/a", "nan", "null", "none"}


@dataclass
class Data:
    """Data read for prediction.

    `X` is 2-D: a DataFrame when read with pandas and a header, else an ndarray. `columns`
    holds the header's names (also when read without pandas, so they can still be checked
    against the model), or None. `ids` holds the ``--id-column`` values, kept out of `X`.
    """

    X: Any
    columns: Optional[List[str]]
    ids: Optional[List[Any]]


def _pandas() -> Any:
    try:
        import pandas as pd  # type: ignore[import-untyped]
    except ImportError:
        return None
    return pd


def data_format(source: str) -> str:
    """The data format of `source`, from its suffix (``-`` is CSV on stdin)."""
    if source == "-":
        return "csv"
    fmt = DATA_SUFFIXES.get(Path(source).suffix.lower())
    if fmt is None:
        raise UsageError(
            f"{source}: can't tell the data format from its suffix; "
            f"use {', '.join(DATA_SUFFIXES)}, or - for CSV on stdin"
        )
    return fmt


def read_data(
    source: str,
    header: bool = True,
    id_column: Optional[str] = None,
    stdin: Optional[TextIO] = None,
) -> Data:
    """Read the rows to predict on from a file, or CSV from stdin when `source` is ``-``.

    Raises `UsageError` for what the user can fix by changing the call or installing a package
    (an unknown suffix, a missing file, an id column that isn't there, text without pandas)
    and `ValueError` for a malformed file.
    """
    fmt = data_format(source)
    if source != "-" and not Path(source).is_file():
        raise UsageError(f"{source}: no such file")
    if id_column is not None and not header:
        raise UsageError("--id-column needs a header row to find the column by name")
    if fmt == "npy":
        if id_column is not None:
            raise UsageError(f"{source}: --id-column needs a file with column names")
        data = Data(_read_npy(source), None, None)
    elif fmt == "parquet":
        data = _read_parquet(source, id_column)
    else:
        text = (stdin or sys.stdin) if source == "-" else source
        delimiter = "\t" if fmt == "tsv" else ","
        data = _read_text(text, source, delimiter, header, id_column)
    _check_shape(data.X, source)
    return data


def _read_npy(source: str) -> np.ndarray:
    try:
        return np.load(source, allow_pickle=False)
    except ValueError as e:
        if "allow_pickle" in str(e):
            raise ValueError(
                f"{source} holds Python objects, which aren't read (it could run code); "
                "save it with a numeric or string dtype"
            ) from None
        raise


def _read_parquet(source: str, id_column: Optional[str]) -> Data:
    pd = _pandas()
    if pd is None:
        raise UsageError(
            "reading Parquet needs pandas and pyarrow: pip install pandas pyarrow"
        )
    try:
        frame = pd.read_parquet(source)
    except ImportError as e:
        raise UsageError(
            f"reading Parquet needs pyarrow: pip install pyarrow ({e})"
        ) from None
    return _from_frame(frame, source, id_column)


def _read_text(
    text: Any, source: str, delimiter: str, header: bool, id_column: Optional[str]
) -> Data:
    pd = _pandas()
    if pd is None:
        return _read_text_plain(text, source, delimiter, header, id_column)
    frame = pd.read_csv(text, sep=delimiter, header=0 if header else None)
    if not header:
        return Data(frame.to_numpy(), None, None)
    frame.columns = [str(c) for c in frame.columns]
    return _from_frame(frame, source, id_column)


def _from_frame(frame: Any, source: str, id_column: Optional[str]) -> Data:
    ids = None
    if id_column is not None:
        if id_column not in frame.columns:
            raise UsageError(
                f"{source}: no column {id_column!r}; {_some(frame.columns)}"
            )
        ids = frame[id_column].tolist()
        frame = frame.drop(columns=id_column)
    return Data(frame, [str(c) for c in frame.columns], ids)


def _read_text_plain(
    text: Any, source: str, delimiter: str, header: bool, id_column: Optional[str]
) -> Data:
    """CSV/TSV without pandas: numbers only, into a float array."""
    if isinstance(text, str):
        with open(text, newline="", encoding="utf-8") as f:
            rows = [row for row in csv.reader(f, delimiter=delimiter) if row]
    else:
        rows = [row for row in csv.reader(text, delimiter=delimiter) if row]
    columns = [c.strip() for c in rows.pop(0)] if header and rows else None
    width = len(columns) if columns is not None else (len(rows[0]) if rows else 0)
    ids: Optional[List[Any]] = None
    id_index: Optional[int] = None
    if id_column is not None:
        assert columns is not None  # read_data refuses --id-column without a header
        if id_column not in columns:
            raise UsageError(f"{source}: no column {id_column!r}; {_some(columns)}")
        id_index = columns.index(id_column)
        ids = []
    values = []
    for line, row in enumerate(rows, start=2 if header else 1):
        if len(row) != width:
            raise ValueError(
                f"{source}, line {line}: {len(row)} values, expected {width}"
            )
        if id_index is not None and ids is not None:
            ids.append(row[id_index])
            row = row[:id_index] + row[id_index + 1 :]
        values.append([_number(cell, source, line, columns) for cell in row])
    if columns is not None and id_index is not None:
        columns = columns[:id_index] + columns[id_index + 1 :]
    X = np.array(values, dtype=float).reshape(
        len(values), width - (id_index is not None)
    )
    return Data(X, columns, ids)


def _number(cell: str, source: str, line: int, columns: Optional[List[str]]) -> float:
    cell = cell.strip()
    if cell.lower() in _MISSING:
        return float("nan")
    try:
        return float(cell)
    except ValueError:
        raise UsageError(
            f"{source}, line {line}: {cell!r} isn't a number; reading text columns needs "
            "pandas: pip install pandas"
        ) from None


def _some(columns: Any, limit: int = 8) -> str:
    names = [str(c) for c in columns]
    shown = ", ".join(repr(n) for n in names[:limit])
    more = f", ... ({len(names)} in all)" if len(names) > limit else ""
    return f"columns: {shown}{more}" if names else "it has no columns"


def _check_shape(X: Any, source: str) -> None:
    shape = tuple(X.shape)
    if len(shape) != 2:
        raise UsageError(
            f"{source}: the data must be 2-D (rows, features), got shape {shape}"
        )
    if shape[0] == 0:
        raise UsageError(f"{source}: no rows to predict on")
    if shape[1] == 0:
        raise UsageError(f"{source}: no feature columns")


__all__ = ["DATA_SUFFIXES", "Data", "data_format", "read_data"]
