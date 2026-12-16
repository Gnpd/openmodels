"""
Self-verifying files: a few input rows and the outputs the model gave for them when it was
saved, stored in ``metadata.verification`` and rerun after loading. The fingerprint proves the
file is unchanged; verification proves the loaded model still computes what the saved one did,
in this environment (another scikit-learn, another machine, another device).

Opt-in only: the rows are data, so nothing is embedded unless ``verify=`` is given at save.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse  # type: ignore

from .exceptions import SerializationError, VerificationError
from .serializers._metadata import openmodels_metadata

#: Most rows a verification sample can have. A few rows catch drift as well as many; wide
#: data (1000-point spectra) costs ~20 KB of JSON per row.
MAX_ROWS = 20

#: Most values one stored output can have: a method whose output is larger (a transform to
#: millions of columns) isn't verified by default, and is refused when asked for.
MAX_OUTPUT_ELEMENTS = 1_000_000

#: Default relative tolerance for float outputs: far above cross-platform rounding (~1e-15),
#: far below a change that matters.
DEFAULT_RTOL = 1e-7

#: Methods verified by default, when the model has them. ``inverse_transform`` is run on the
#: output of ``transform``.
VERIFY_METHODS = (
    "predict",
    "predict_proba",
    "decision_function",
    "transform",
    "score_samples",
    "inverse_transform",
)


def _is_frame(X: Any) -> bool:
    cls = type(X)
    return cls.__module__.split(".")[0] == "pandas" and cls.__name__ == "DataFrame"


def _sparse_output(values: Any, what: str) -> Dict[str, Any]:
    """A sparse matrix as its nonzeros: ``{"sparse": true, "dtype", "shape", "rows",
    "cols", "values"}``."""
    coo = sparse.coo_matrix(values)
    if coo.nnz > MAX_OUTPUT_ELEMENTS:
        raise SerializationError(f"{what} has {coo.nnz} nonzeros; too large to store")
    if coo.dtype.kind not in "biuf":
        raise SerializationError(f"{what} has dtype {coo.dtype}, which can't be stored")
    return {
        "sparse": True,
        "dtype": str(coo.dtype),
        "shape": list(coo.shape),
        "rows": coo.row.tolist(),
        "cols": coo.col.tolist(),
        "values": coo.data.tolist(),
    }


def _plain_array(values: Any, what: str) -> Dict[str, Any]:
    """``{"dtype", "values"}`` for an array of numbers, booleans or strings."""
    try:
        array = np.asarray(values)
    except ValueError as e:  # ragged lists
        raise SerializationError(f"{what} can't be stored: {e}") from e
    if array.size > MAX_OUTPUT_ELEMENTS:
        raise SerializationError(f"{what} has {array.size} values; too large to store")
    if array.dtype.kind not in "biufUSO":
        raise SerializationError(
            f"{what} has dtype {array.dtype}, which can't be stored"
        )
    listed = array.tolist()
    if array.dtype.kind == "O" and not _all_plain(listed):
        raise SerializationError(f"{what} holds values that aren't numbers or strings")
    return {"dtype": str(array.dtype), "values": listed}


def _all_plain(value: Any) -> bool:
    if isinstance(value, list):
        return all(_all_plain(v) for v in value)
    return value is None or isinstance(value, (str, int, float, bool))


def _encode_input(X: Any) -> Dict[str, Any]:
    if _is_frame(X):
        columns = list(X.columns)
        if not _all_plain(columns):
            raise SerializationError(
                "verify: DataFrame column names must be plain values"
            )
        encoded = [
            _plain_array(X[c].to_numpy(), f"verify column {c!r}") for c in columns
        ]
        return {
            "columns": columns,
            "dtypes": [str(dt) for dt in X.dtypes],
            "values": [e["values"] for e in encoded],
        }
    return _plain_array(X, "verify")


def _decode_input(block: Dict[str, Any]) -> Any:
    if "columns" in block:
        try:
            import pandas as pd  # type: ignore[import-untyped]
        except (
            ImportError
        ) as e:  # pragma: no cover - pandas comes with the DataFrame users
            raise VerificationError(
                "The verification rows are a DataFrame; verifying needs pandas"
            ) from e
        return pd.DataFrame(
            {
                c: pd.Series(v, dtype=dt)
                for c, v, dt in zip(block["columns"], block["values"], block["dtypes"])
            },
            columns=block["columns"],
        )
    return np.asarray(block["values"], dtype=block["dtype"])


def _call(model: Any, method: str, X: Any) -> Any:
    if method == "inverse_transform":
        return model.inverse_transform(model.transform(X))
    return getattr(model, method)(X)


def _n_rows(X: Any) -> int:
    shape = getattr(X, "shape", None)
    return int(shape[0]) if shape else len(X)


def build_block(
    model: Any,
    X: Any,
    methods: Optional[Sequence[str]] = None,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
) -> Dict[str, Any]:
    """The ``metadata.verification`` block for `model` on the sample `X`.

    Parameters
    ----------
    model : estimator
        The fitted model being saved.
    X : array-like or DataFrame
        At most `MAX_ROWS` rows. Stored in the file: use synthetic or anonymized rows for a
        model you share.
    methods : sequence of str, optional
        Methods to verify. Default: those of `VERIFY_METHODS` the model has and that run on
        `X`.
    rtol, atol : float, optional
        Tolerances for float outputs. Default `DEFAULT_RTOL`, and an absolute floor of `rtol`
        times each output's largest magnitude.

    Raises
    ------
    SerializationError
        If `X` has too many rows or can't be stored, or a requested method fails.
    """
    if sparse.issparse(X):
        raise SerializationError("verify: pass dense rows, not a sparse matrix")
    n_rows = _n_rows(X)
    if n_rows > MAX_ROWS:
        raise SerializationError(
            f"verify has {n_rows} rows; at most {MAX_ROWS} are stored (a few are enough)"
        )
    if n_rows == 0:
        raise SerializationError("verify has no rows")
    explicit = methods is not None
    candidates = list(methods) if methods is not None else list(VERIFY_METHODS)
    outputs: Dict[str, Any] = {}
    errors: List[str] = []
    for method in candidates:
        if method not in VERIFY_METHODS:
            raise SerializationError(
                f"verify_methods: {method!r} isn't one of {', '.join(VERIFY_METHODS)}"
            )
        if not callable(getattr(model, method, None)):
            if explicit:
                raise SerializationError(f"verify_methods: the model has no {method}")
            continue
        try:
            result = _call(model, method, X)
            what = f"{method} output"
            outputs[method] = (
                _sparse_output(result, what)
                if sparse.issparse(result)
                else _plain_array(result, what)
            )
        except Exception as e:
            if explicit:
                if isinstance(e, SerializationError):
                    raise
                raise SerializationError(
                    f"verify_methods: {method} failed on the rows: {e}"
                ) from e
            # A method that doesn't apply to these rows (or this fitted state) isn't verified.
            errors.append(f"{method}: {type(e).__name__}: {str(e)[:200]}")
    if not outputs:
        raise SerializationError(
            "verify: none of the model's methods ran on the rows"
            + (" (" + "; ".join(errors) + ")" if errors else "")
        )
    block: Dict[str, Any] = {
        "inputs": _encode_input(X),
        "outputs": outputs,
        "rtol": DEFAULT_RTOL if rtol is None else float(rtol),
    }
    if atol is not None:
        block["atol"] = float(atol)
    return block


def _compare(
    got: Any, expected: Dict[str, Any], rtol: float, atol: Any
) -> Dict[str, Any]:
    """``ok``, ``max_difference`` and ``rows_failed`` for one method's output."""
    if expected.get("sparse"):
        return _compare_sparse(got, expected, rtol, atol)
    if sparse.issparse(got):
        got = got.toarray()
    got = np.asarray(got)
    want = np.asarray(expected["values"], dtype=expected["dtype"])
    result: Dict[str, Any] = {"max_difference": None, "rows_failed": 0}
    if got.shape != want.shape:
        result.update(ok=False, error=f"shape {got.shape}, expected {want.shape}")
        result["rows_failed"] = int(want.shape[0]) if want.ndim else 1
        return result
    rows = want.reshape(want.shape[0], -1) if want.ndim else want.reshape(1, 1)
    got_rows = got.reshape(rows.shape)
    if want.dtype.kind in "fc" and got.dtype.kind in "biufc":
        finite = np.abs(want[np.isfinite(want)])
        floor = rtol * float(finite.max()) if finite.size else 0.0
        tol = floor if atol is None else max(float(atol), floor)
        close = np.isclose(got_rows, rows, rtol=rtol, atol=tol, equal_nan=True)
        both = np.isfinite(got_rows) & np.isfinite(rows)
        diff = np.abs(got_rows.astype(float) - rows.astype(float))
        result["max_difference"] = float(diff[both].max()) if both.any() else 0.0
    else:
        # Labels, integers, strings: exactly equal (an int32/int64 difference doesn't count).
        close = got_rows == rows
        if not isinstance(close, np.ndarray):  # numpy couldn't compare elementwise
            close = np.zeros(rows.shape, dtype=bool)
    failed = ~close.all(axis=1)
    result["rows_failed"] = int(failed.sum())
    result["ok"] = not failed.any()
    return result


def _compare_sparse(
    got: Any, expected: Dict[str, Any], rtol: float, atol: Any
) -> Dict[str, Any]:
    shape = tuple(expected["shape"])
    want = sparse.csr_matrix(
        (
            np.asarray(expected["values"], dtype=expected["dtype"]),
            (expected["rows"], expected["cols"]),
        ),
        shape=shape,
    )
    got = sparse.csr_matrix(got)
    if got.shape != shape:
        return {
            "ok": False,
            "max_difference": None,
            "rows_failed": shape[0],
            "error": f"shape {got.shape}, expected {shape}",
        }
    floor = rtol * float(np.abs(want.data).max()) if want.nnz else 0.0
    tol = floor if atol is None else max(float(atol), floor)
    diff = abs(got.astype(float) - want.astype(float)).tocsr()
    bound = (abs(want.astype(float)) * rtol).tocsr()
    # Positions where |got - want| > tol + rtol * |want|, over the nonzeros of either.
    excess = (diff - bound).tocoo()
    bad = excess.data > tol
    failed_rows = np.unique(excess.row[bad])
    return {
        "ok": failed_rows.size == 0,
        "max_difference": float(diff.data.max()) if diff.nnz else 0.0,
        "rows_failed": int(failed_rows.size),
    }


class VerificationReport:
    """The result of rerunning a file's verification rows.

    Attributes
    ----------
    verified : bool
        Whether the file has verification rows (False: nothing was checked).
    rows : int
        Number of rows rerun.
    methods : list of dict
        One per method: ``method``, ``ok``, ``max_difference`` (float outputs; None for exact
        ones), ``rows_failed``, and ``error`` if the method raised or changed shape.
    rtol, atol : float or None
        The tolerances used.
    """

    def __init__(
        self,
        verified: bool,
        rows: int = 0,
        methods: Optional[List[Dict[str, Any]]] = None,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
    ) -> None:
        self.verified = verified
        self.rows = rows
        self.methods = methods or []
        self.rtol = rtol
        self.atol = atol

    @property
    def ok(self) -> bool:
        """Whether every verified method reproduced its stored outputs (True when there was
        nothing to verify: check `verified`)."""
        return all(m["ok"] for m in self.methods)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified": self.verified,
            "ok": self.ok,
            "rows": self.rows,
            "methods": self.methods,
            "rtol": self.rtol,
            "atol": self.atol,
        }

    def failures(self) -> List[str]:
        out = []
        for m in self.methods:
            if m["ok"]:
                continue
            if m.get("error"):
                out.append(f"{m['method']}: {m['error']}")
            else:
                diff = m["max_difference"]
                detail = f" (largest difference {diff:.3g})" if diff is not None else ""
                out.append(
                    f"{m['method']} differs on {m['rows_failed']} of {self.rows} rows"
                    f"{detail}"
                )
        return out

    def __repr__(self) -> str:
        return f"<VerificationReport verified={self.verified} ok={self.ok}>"

    def __str__(self) -> str:
        if not self.verified:
            return "Nothing to verify: the file has no verification rows"
        lines = [f"Verified {self.rows} rows (rtol {self.rtol:g}):"]
        for m in self.methods:
            if m["ok"]:
                diff = m["max_difference"]
                note = f"max difference {diff:.3g}" if diff is not None else "exact"
                lines.append(f"  {m['method']}: ok ({note})")
        lines.extend(f"  {f}" for f in self.failures())
        return "\n".join(lines)


#: The warning when verification is asked for but the file has no rows.
NOTHING_TO_VERIFY = (
    "Nothing to verify: the file has no verification rows (save with verify=...)"
)


def _stored_block(doc: Dict[str, Any]) -> Any:
    """The document's ``metadata.verification``, or None (also before format 4.2, where the
    key is user metadata)."""
    return openmodels_metadata(doc).get("verification")


def run_block(model: Any, block: Any) -> VerificationReport:
    """Rerun a ``metadata.verification`` block on a loaded model. A block that can't be run
    (malformed, or rows needing pandas when it's missing) raises `VerificationError`; a
    method that fails or raises is a failure in the report."""
    if not isinstance(block, dict) or not isinstance(block.get("outputs"), dict):
        raise VerificationError("metadata.verification is malformed")
    try:
        X = _decode_input(block["inputs"])
    except VerificationError:
        raise
    except Exception as e:
        raise VerificationError(f"Can't rebuild the verification rows: {e}") from e
    try:
        rtol = float(block.get("rtol", DEFAULT_RTOL))
        atol = None if block.get("atol") is None else float(block["atol"])
    except (TypeError, ValueError) as e:
        raise VerificationError(
            f"metadata.verification has a bad tolerance: {e}"
        ) from e
    methods = []
    for method, expected in block["outputs"].items():
        entry: Dict[str, Any] = {"method": method}
        if method not in VERIFY_METHODS:
            entry.update(ok=False, max_difference=None, rows_failed=0)
            entry["error"] = "not a verifiable method"
        else:
            try:
                entry.update(_compare(_call(model, method, X), expected, rtol, atol))
            except Exception as e:
                entry.update(ok=False, max_difference=None, rows_failed=0)
                entry["error"] = f"raised {type(e).__name__}: {e}"
        methods.append(entry)
    return VerificationReport(True, _n_rows(X), methods, rtol, atol)


def verify(
    source: Any, format_name: Optional[str] = None, serializer: Any = None
) -> VerificationReport:
    """Load a model file and rerun its verification rows.

    Parameters
    ----------
    source : str, bytes, dict or os.PathLike
        A model file (path or data) or document. Pickle is refused.
    format_name : str, optional
        Format of the data or file; default from the suffix, else detected.
    serializer : ModelSerializer, optional
        Default ``SklearnSerializer()``; pass yours for ``custom_estimators``.

    Returns
    -------
    VerificationReport
        ``ok`` and per-method results; ``verified`` is False (with a warning) if the file has
        no verification rows.

    Examples
    --------
    >>> report = openmodels.verify("model.json")
    >>> print(report)
    """
    import warnings

    from ._documents import read_document
    from .core import SerializationManager

    if serializer is None:
        from .serializers import SklearnSerializer

        serializer = SklearnSerializer()
    doc, _ = read_document(source, format_name, allow_pickle=False)
    block = _stored_block(doc)
    if block is None:
        warnings.warn(NOTHING_TO_VERIFY, UserWarning, stacklevel=2)
        return VerificationReport(False)
    model = SerializationManager(serializer)._load_document(doc, verify=False)
    return run_block(model, block)


__all__ = [
    "DEFAULT_RTOL",
    "MAX_ROWS",
    "VERIFY_METHODS",
    "VerificationReport",
    "build_block",
    "NOTHING_TO_VERIFY",
    "run_block",
    "verify",
]
