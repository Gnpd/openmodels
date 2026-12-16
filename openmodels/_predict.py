"""
Running a saved model on a data file: the logic behind ``openmodels predict``.

Kept out of ``cli.py`` and free of argparse, so each piece can be tested on its own. pandas is
optional: with it, CSV keeps column names and types and Parquet can be read; without it, ``.npy``
and numeric CSV still work. It's imported only when a text or Parquet file is read.
"""

import csv
import datetime
import io
import json
import math
import os
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, TextIO, Tuple

import numpy as np

from .cli import UsageError

#: The methods ``predict`` can run, in the order they're listed.
METHODS = (
    "predict",
    "predict_proba",
    "predict_log_proba",
    "decision_function",
    "transform",
    "inverse_transform",
    "score_samples",
)

#: The most values a method's output may have: a sparse output is made dense to be written.
MAX_OUTPUT_VALUES = 10_000_000

#: Output formats by file suffix; no ``-o`` (or ``-``) is CSV on stdout.
OUTPUT_SUFFIXES = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".npy": "npy",
    ".parquet": "parquet",
}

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


_NO_HEADER_ID = "--id-column needs a header row to find the column by name"
_INVERSE_ALONE = (
    "inverse_transform takes data in the transformed space, the other methods take "
    "the model's input: run it on its own"
)


def _npy_one_array(target: str) -> str:
    return (
        f"{target}: .npy holds one bare array, so it can't take several methods or "
        "--id-column; write .csv, .json or .parquet instead"
    )


def check_options(
    source: str,
    target: Optional[str],
    methods: Optional[Sequence[str]] = None,
    id_column: Optional[str] = None,
    header: bool = True,
) -> None:
    """Raise `UsageError` for options that can't work together, or need a package that
    isn't installed, before anything is read: the formats from the suffixes, ``.npy``
    output with several methods or ``--id-column``, ``--id-column`` without a header,
    ``inverse_transform`` with other methods, and Parquet without pandas and an engine.
    `read_data`, `choose_methods` and `write_output` check the same again when they run.
    """
    fmt, out = data_format(source), output_format(target)
    requested = set(methods or ())
    if id_column is not None and not header:
        raise UsageError(_NO_HEADER_ID)
    if id_column is not None and fmt == "npy":
        raise UsageError(f"{source}: --id-column needs a file with column names")
    if out == "npy" and (len(requested) > 1 or id_column is not None):
        raise UsageError(_npy_one_array(str(target)))
    if "inverse_transform" in requested and len(requested) > 1:
        raise UsageError(_INVERSE_ALONE)
    for parquet, action in ((fmt, "reading"), (out, "writing")):
        if parquet == "parquet":
            _check_parquet(action)


def _check_parquet(action: str) -> None:
    if _pandas() is None:
        raise UsageError(
            f"{action} Parquet needs pandas and pyarrow: pip install pandas pyarrow"
        )
    if not _parquet_engine():
        raise UsageError(f"{action} Parquet needs pyarrow: pip install pyarrow")


def _parquet_engine() -> bool:
    """Whether pandas has an engine for Parquet (it uses pyarrow, else fastparquet)."""
    from importlib.util import find_spec

    return any(find_spec(name) is not None for name in ("pyarrow", "fastparquet"))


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
        raise UsageError(_NO_HEADER_ID)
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
    if isinstance(data.X, np.ndarray):
        data.X = np.ascontiguousarray(data.X)  # see _row_major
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
    options: Dict[str, Any] = {
        "sep": delimiter,
        "header": 0 if header else None,
        # Data rows ending with a delimiter would otherwise make the first column the
        # index, shifting every value one column over; this drops the empty last field.
        "index_col": False,
        **_exact_floats(pd),
    }
    with warnings.catch_warnings():
        # pandas warns, and drops the values, when a row has more fields than the header.
        warnings.simplefilter("error", pd.errors.ParserWarning)
        try:
            if id_column is not None:
                text = _ids_as_written(pd, text, options, id_column)
            frame = pd.read_csv(text, **options)
        except pd.errors.ParserWarning:
            raise ValueError(
                f"{source}: some rows have more values than the header has names"
            ) from None
        except pd.errors.EmptyDataError:
            raise UsageError(f"{source}: no rows to predict on") from None
    if not header:
        return Data(frame.to_numpy(), None, None)
    frame.columns = [str(c) for c in frame.columns]
    return _from_frame(frame, source, id_column)


#: pandas' default missing-value strings, as documented for `read_csv` (its own list is
#: private); used when pandas doesn't expose it.
_PANDAS_NA = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
    "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
)  # fmt: skip


def _ids_as_written(pd: Any, text: Any, options: Dict[str, Any], id_column: str) -> Any:
    """Set `options` so the id column is read as written: as text (no guessed type: 001 to
    1.0, long barcodes losing digits) and with no missing values (``NA`` stays ``NA``),
    while the other columns keep pandas' missing values. `converters` can't do it: from
    pandas 3.1, missing values are found before converters run. The header is read first, to
    find the column's position (positions, as names can repeat); stdin is read into memory
    for that. Returns what to read the data from. An unknown name is refused later.
    """
    if not isinstance(text, str):  # stdin can be read only once
        text = io.StringIO(text.read())
    names = list(
        pd.read_csv(text, sep=options["sep"], nrows=0, index_col=False).columns
    )
    if not isinstance(text, str):
        text.seek(0)
    if id_column in names:
        position = names.index(id_column)
        defaults = getattr(getattr(pd, "_libs", None), "parsers", None)
        na = sorted(getattr(defaults, "STR_NA_VALUES", _PANDAS_NA))
        options["keep_default_na"] = False
        options["na_values"] = {i: na for i in range(len(names)) if i != position}
        options["dtype"] = {id_column: str}
    return text


def _exact_floats(pd: Any) -> Dict[str, str]:
    """`read_csv` options that read floats exactly. Before pandas 3.1, the default parser can
    be off by one unit in the last place, and ``float_precision="round_trip"`` fixes it; from
    3.1 the default is exact and the option is deprecated (to be removed in pandas 4).
    """
    try:
        major, minor = (int(part) for part in pd.__version__.split(".")[:2])
    except ValueError:  # an unusual version string: assume a recent pandas
        return {}
    return {"float_precision": "round_trip"} if (major, minor) < (3, 1) else {}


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
    """CSV/TSV without pandas: numbers only, into a float array. Read as pandas reads it: a
    byte-order mark (Excel's "CSV UTF-8") is dropped, and so is an empty last field after a
    trailing delimiter."""
    if isinstance(text, str):
        with open(text, newline="", encoding="utf-8-sig") as f:
            rows = _csv_rows(f, delimiter)
    else:
        rows = _csv_rows(text, delimiter)
    if rows and rows[0][1][0].startswith("﻿"):  # stdin isn't opened as utf-8-sig
        rows[0][1][0] = rows[0][1][0][1:]
    columns = [c.strip() for c in rows.pop(0)[1]] if header and rows else None
    if not rows:
        raise UsageError(f"{source}: no rows to predict on")
    width = len(columns) if columns is not None else len(rows[0][1])
    ids: Optional[List[Any]] = None
    id_index: Optional[int] = None
    if id_column is not None:
        if columns is None:  # read_data refuses this first
            raise UsageError(_NO_HEADER_ID)
        if id_column not in columns:
            raise UsageError(f"{source}: no column {id_column!r}; {_some(columns)}")
        id_index = columns.index(id_column)
        ids = []
    values = []
    for line, row in rows:
        if columns is not None and len(row) == width + 1 and not row[-1].strip():
            row = row[:-1]
        if len(row) != width:
            raise ValueError(
                f"{source}, line {line}: {len(row)} values, expected {width}"
            )
        if id_index is not None and ids is not None:
            ids.append(row[id_index])
            row = row[:id_index] + row[id_index + 1 :]
        values.append([_number(cell, source, line) for cell in row])
    if columns is not None and id_index is not None:
        columns = columns[:id_index] + columns[id_index + 1 :]
    X = np.array(values, dtype=float).reshape(
        len(values), width - (id_index is not None)
    )
    return Data(X, columns, ids)


def _csv_rows(f: Any, delimiter: str) -> List[Tuple[int, List[str]]]:
    """The non-blank rows, each with the line it ends on (blank lines still count)."""
    reader = csv.reader(f, delimiter=delimiter)
    return [(reader.line_num, row) for row in reader if row]


def _number(cell: str, source: str, line: int) -> float:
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


# --- Matching the data to the model ---------------------------------------------------------


def prepare(
    model: Any,
    contract: Optional[Dict[str, Any]],
    data: Data,
    methods: Sequence[str] = (),
) -> Tuple[Any, List[str], List[str]]:
    """Get `data` ready for `model`. Returns ``(X, notes, problems)``.

    With a `contract` (the model's `signature`), the data is checked with `check_input`, and
    the header's names too when the data was read without pandas. Columns that are only in
    another order than the model's are put in its order, with a note, as data files often
    list columns differently. Names that differ from the model's only in how a number is
    written (``4000`` and ``4000.0``, a spectral axis) are renamed to the model's, with a
    note. Without a contract (``--no-check``) nothing is checked.

    ``inverse_transform`` (alone: `choose_methods` refuses to mix it) takes data in the
    transformed space, which the model's input contract doesn't describe: it isn't checked,
    and is given as an array.

    A model fitted on an array (no ``feature_names_in_``, e.g. a spectral model whose axis
    was declared with ``feature_names``) is given an array, so scikit-learn doesn't warn
    about column names it never had.
    """
    from .contract import _name_problems, check_input

    X, columns = data.X, data.columns
    notes: List[str] = []
    problems: List[str] = []
    if "inverse_transform" in methods:
        contract = None
        if hasattr(X, "columns"):
            X = X.to_numpy()
    if contract is not None:
        inputs = contract.get("inputs")
        expected = inputs.get("feature_names") if isinstance(inputs, dict) else None
        if (
            isinstance(expected, list)
            and columns is not None
            and columns != expected
            and len(set(columns)) == len(columns)
            and sorted(columns) == sorted(expected)
        ):
            X = (
                X[expected]
                if hasattr(X, "columns")
                else X[:, [columns.index(n) for n in expected]]
            )
            columns = list(expected)
            notes.append(
                "the columns were in another order than the model's; reordered to match"
            )
        problems = check_input(contract, X, raise_on_mismatch=False)
        if (
            not hasattr(X, "columns")
            and columns is not None
            and isinstance(expected, list)
        ):
            problems.extend(_name_problems(columns, expected))
        if not problems:
            X = _same_axis_names(model, X, notes)
    if hasattr(X, "columns") and not hasattr(model, "feature_names_in_"):
        X = X.to_numpy()
    if isinstance(X, np.ndarray):
        X = np.ascontiguousarray(X)  # see _row_major
    return X, notes, problems


def _same_axis_names(model: Any, X: Any, notes: List[str]) -> Any:
    """`X` with the model's own column names, when they differ only as numbers written
    differently: the check compares them as an axis, but scikit-learn compares the text.
    """
    from .contract import _as_axis, _axis_problems

    names_in = getattr(model, "feature_names_in_", None)
    if not hasattr(X, "columns") or names_in is None:
        return X
    got, expected = [str(c) for c in X.columns], [str(n) for n in names_in]
    if got == expected:
        return X
    got_axis, expected_axis = _as_axis(got), _as_axis(expected)
    if (
        got_axis is None
        or expected_axis is None
        or _axis_problems(got_axis, expected_axis)
    ):
        return X
    i = next(i for i, (g, e) in enumerate(zip(got, expected)) if g != e)
    notes.append(
        "the column names are the model's axis written differently "
        f"({got[i]!r} for {expected[i]!r}, ...); renamed to the model's"
    )
    return X.set_axis(list(names_in), axis=1)


# _row_major: pandas hands back column-major (Fortran-order) arrays, and BLAS can round a
# matrix product differently for each layout, so predictions could differ in the last bit
# from predicting on the same rows as a NumPy array in Python. The model is always given
# row-major (C-order) arrays, as NumPy makes them.


# --- Methods ------------------------------------------------------------------------------


def available_methods(model: Any) -> List[str]:
    """The `METHODS` this model has. `hasattr` follows scikit-learn's `available_if`, so a
    method that depends on params or steps (``SVC.predict_proba``) counts only when usable.
    """
    return [m for m in METHODS if hasattr(model, m)]


def choose_methods(model: Any, requested: Optional[Sequence[str]] = None) -> List[str]:
    """The methods to run: `requested` (in order, once each), else ``predict``, else
    ``transform``. Raises `UsageError` naming the available methods otherwise, and for
    ``inverse_transform`` with other methods: it takes other data (the transformed space).
    """
    available = available_methods(model)
    listed = ", ".join(available) or "none"
    if not requested:
        for default in ("predict", "transform"):
            if default in available:
                return [default]
        raise UsageError(
            f"{type(model).__name__} has neither predict nor transform; "
            f"choose one with --method (available: {listed})"
        )
    chosen: List[str] = []
    for method in requested:
        if method not in available:
            raise UsageError(
                f"{type(model).__name__} has no usable method {method!r} "
                f"(available: {listed})"
            )
        if method not in chosen:
            chosen.append(method)
    if "inverse_transform" in chosen and len(chosen) > 1:
        raise UsageError(_INVERSE_ALONE)
    return chosen


def run(
    model: Any, X: Any, methods: Sequence[str]
) -> Tuple[List[str], List[np.ndarray]]:
    """Run each method on `X`. Returns the output's column names and one 2-D block of
    values per method, in order (blocks are kept apart because their dtypes can differ:
    labels next to probabilities). A method that fails on the data raises `ValueError`.
    """
    columns: List[str] = []
    blocks: List[np.ndarray] = []
    for method in methods:
        try:
            output = getattr(model, method)(X)
        except Exception as e:
            raise ValueError(
                f"{method} failed on the data: {type(e).__name__}: {e}"
            ) from e
        names, block = _named_block(model, method, output)
        columns.extend(names)
        blocks.append(block)
    return columns, blocks


def _named_block(model: Any, method: str, output: Any) -> Tuple[List[str], np.ndarray]:
    if (
        isinstance(output, list)
        and output
        and all(getattr(part, "ndim", 0) >= 1 for part in output)
    ):  # one array per output of a multi-output classifier, not a list of labels
        all_classes = getattr(model, "classes_", None)
        names: List[str] = []
        parts = []
        for i, part in enumerate(output):
            classes = all_classes[i] if isinstance(all_classes, list) else None
            part = _as_2d(part, method)
            names.extend(_names(model, method, part.shape[1], classes, prefix_index=i))
            parts.append(part)
        return names, np.hstack(parts)
    block = _as_2d(output, method)
    return (
        _names(model, method, block.shape[1], getattr(model, "classes_", None)),
        block,
    )


def _as_2d(output: Any, method: str) -> np.ndarray:
    if hasattr(output, "toarray"):  # a SciPy sparse matrix or array
        size = output.shape[0] * output.shape[1]
        if size > MAX_OUTPUT_VALUES:
            raise UsageError(
                f"{method} returned a sparse output of {size:,} values, too many to write "
                f"densely (limit {MAX_OUTPUT_VALUES:,}); predict on fewer rows at a time"
            )
        output = output.toarray()
    array = np.asarray(output)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(
            f"{method} returned shape {array.shape}, which can't be a table"
        )
    return array


def _names(
    model: Any,
    method: str,
    width: int,
    classes: Any,
    prefix_index: Optional[int] = None,
) -> List[str]:
    """Output column names: see the table in ``docs/cli.md``."""
    tag = "" if prefix_index is None else f"{prefix_index}_"
    labels = _class_labels(classes)
    per_class = labels is not None and len(labels) == width
    if method == "predict":
        return (
            ["prediction"] if width == 1 else [f"prediction_{i}" for i in range(width)]
        )
    if method in ("predict_proba", "predict_log_proba"):
        stem = "proba" if method == "predict_proba" else "log_proba"
        if per_class:
            return [f"{stem}_{tag}{c}" for c in labels or ()]
        return [f"{stem}_{tag}{i}" for i in range(width)]
    if method == "decision_function":
        if width == 1:
            return ["decision"]
        pairs = _one_vs_one_pairs(model, labels, width)
        if pairs is not None:
            return [f"decision_{a}_vs_{b}" for a, b in pairs]
        if per_class:
            return [f"decision_{c}" for c in labels or ()]
        return [f"decision_{i}" for i in range(width)]
    if method == "score_samples":
        return ["score"]
    if method == "transform":
        names = _feature_names_out(model)
        if names is not None and len(names) == width:
            return names
    if method == "inverse_transform":
        names_in = getattr(model, "feature_names_in_", None)
        if names_in is not None and len(names_in) == width:
            return [str(n) for n in names_in]
    return [f"{method}_{i}" for i in range(width)]


def _class_labels(classes: Any) -> Optional[List[str]]:
    """`classes` as column labels, or None when they can't name columns: not a flat list
    of scalars (`ClassifierChain` has one array per output, but gives one 2-D output), or
    not distinct as text (``1`` and ``"1"``)."""
    if classes is None:
        return None
    try:
        if not all(np.ndim(c) == 0 for c in classes):
            return None
    except TypeError:  # not iterable
        return None
    labels = [str(c) for c in classes]
    return labels if len(set(labels)) == len(labels) else None


def _one_vs_one_pairs(
    model: Any, labels: Optional[List[str]], width: int
) -> Optional[List[Tuple[str, str]]]:
    """The class pairs of a one-vs-one ``decision_function`` (SVC or NuSVC with
    ``decision_function_shape="ovo"``, also as a pipeline's last step), in scikit-learn's
    order: (0, 1), (0, 2), ..., (1, 2), ... A positive value favours the first class."""
    final = model
    while hasattr(final, "steps"):
        final = final.steps[-1][1]
    if getattr(final, "decision_function_shape", None) != "ovo" or labels is None:
        return None
    pairs = [
        (labels[i], labels[j])
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
    ]
    return pairs if len(pairs) == width else None


def _feature_names_out(model: Any) -> Optional[List[str]]:
    try:
        return [str(n) for n in model.get_feature_names_out()]
    except Exception:  # not every transformer has it, and some refuse when unfit for it
        return None


# --- Output -------------------------------------------------------------------------------


def output_format(target: Optional[str]) -> str:
    """The output format of `target`, from its suffix; None or ``-`` is CSV on stdout."""
    if target is None or target == "-":
        return "csv"
    fmt = OUTPUT_SUFFIXES.get(Path(target).suffix.lower())
    if fmt is None:
        raise UsageError(
            f"{target}: can't tell the output format from its suffix; "
            f"use {', '.join(OUTPUT_SUFFIXES)}, or leave out -o for CSV on stdout"
        )
    return fmt


def write_output(
    target: Optional[str],
    columns: Sequence[str],
    blocks: Sequence[np.ndarray],
    ids: Optional[Sequence[Any]] = None,
    id_name: Optional[str] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    """Write the results of `run` to `target` (None or ``-``: CSV on stdout); returns the
    number of rows. Floats are written in their shortest form that reads back as the same
    value. ``.npy`` holds one method's bare array, so it refuses several methods or ids.

    A file is written to a temporary file next to it and renamed into place when complete,
    so a failure never leaves a partial file, and an existing one stays as it was.
    """
    fmt = output_format(target)
    if fmt == "npy":
        _write_npy(str(target), blocks, ids)
        return len(blocks[0])
    header = ([id_name or "id"] if ids is not None else []) + list(columns)
    rows = _rows(blocks, ids)
    if target is None or target == "-":
        _write_text(stdout or sys.stdout, header, rows, ",")
    elif fmt == "parquet":
        _write_parquet(target, header, rows)
    elif fmt == "json":
        # Built whole first: a value json can't take must not stop it halfway.
        text = json.dumps(
            {"columns": header, "rows": _json_rows(rows)}, allow_nan=False
        )
        with _replacing(target) as part, open(part, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        with _replacing(target) as part:
            with open(part, "w", newline="", encoding="utf-8") as f:
                _write_text(f, header, rows, "\t" if fmt == "tsv" else ",")
    return len(rows)


@contextmanager
def _replacing(target: str) -> Iterator[str]:
    """A temporary path in `target`'s folder, renamed to `target` when the block ends
    without an error and removed when it doesn't."""
    path = Path(target)
    handle, part = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part"
    )
    os.close(handle)
    try:
        # mkstemp makes it private (0600); give it the mode open() would.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(part, 0o666 & ~umask)
        yield part
        os.replace(part, path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise


def _rows(
    blocks: Sequence[np.ndarray], ids: Optional[Sequence[Any]]
) -> List[List[Any]]:
    """Rows of plain Python values (`tolist` turns NumPy scalars into int, float, str)."""
    parts = [block.tolist() for block in blocks]
    n = len(parts[0]) if parts else 0
    rows = []
    for i in range(n):
        row: List[Any] = [_plain(ids[i])] if ids is not None else []
        for part in parts:
            row.extend(part[i])
        rows.append(row)
    return rows


def _plain(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _json_rows(rows: List[List[Any]]) -> List[List[Any]]:
    return [[_json_value(v) for v in row] for row in rows]


def _json_value(value: Any) -> Any:
    """A value strict JSON can hold: NaN, infinities and missing values (NaT, pd.NA) as
    null, dates and times as ISO text, anything else that isn't a JSON type as text (a
    `Decimal`, `bytes`, an object an estimator returned)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if type(value).__name__ in ("NaTType", "NAType"):
        return None
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else str(value)
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", "backslashreplace")
    return str(value)


def _write_text(
    f: TextIO, header: List[str], rows: List[List[Any]], delimiter: str
) -> None:
    writer = csv.writer(f, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)  # str(float) is the shortest form that reads back the same


def _write_npy(
    target: str, blocks: Sequence[np.ndarray], ids: Optional[Sequence[Any]]
) -> None:
    if len(blocks) != 1 or ids is not None:
        raise UsageError(_npy_one_array(target))
    block = blocks[0]
    if block.dtype == object:
        if not all(isinstance(v, str) for v in block.flat):
            raise UsageError(
                f"{target}: the output holds Python objects, which .npy can't store without "
                "pickle; write .csv or .json instead"
            )
        block = block.astype(str)
    # Through a file: np.save adds .npy to a name that doesn't end in lower-case .npy.
    with _replacing(target) as part, open(part, "wb") as f:
        np.save(f, block, allow_pickle=False)


def _write_parquet(target: str, header: List[str], rows: List[List[Any]]) -> None:
    pd = _pandas()
    if pd is None:
        raise UsageError(
            "writing Parquet needs pandas and pyarrow: pip install pandas pyarrow"
        )
    frame = pd.DataFrame(rows, columns=header)
    try:
        with _replacing(target) as part:
            frame.to_parquet(part, index=False)
    except ImportError as e:
        raise UsageError(
            f"writing Parquet needs pyarrow: pip install pyarrow ({e})"
        ) from None


__all__ = [
    "DATA_SUFFIXES",
    "OUTPUT_SUFFIXES",
    "MAX_OUTPUT_VALUES",
    "METHODS",
    "Data",
    "available_methods",
    "check_options",
    "choose_methods",
    "data_format",
    "output_format",
    "prepare",
    "read_data",
    "run",
    "write_output",
]
