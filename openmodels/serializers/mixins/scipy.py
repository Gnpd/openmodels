"""SciPy types: sparse matrices and arrays, interp1d, BSpline, frozen distributions."""

import warnings
from typing import Any, Dict, Set, Tuple

import numpy as np
import scipy.sparse as sp  # type: ignore
import scipy.stats  # type: ignore
from scipy.interpolate import BSpline, interp1d  # type: ignore
from scipy.sparse import csr_array, csr_matrix  # type: ignore
from scipy.stats._distn_infrastructure import rv_frozen  # type: ignore

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers.base import SerializerMixin, require_fields

try:  # SciPy's uarray-dispatched functions (scipy.fft.fft, dct, ...)
    from scipy._lib._uarray import _Function as _UarrayFunction  # type: ignore
except ImportError:  # pragma: no cover
    _UarrayFunction = None
try:  # scipy.special functions with several ufunc loops (newer SciPy)
    from scipy.special._multiufuncs import MultiUFunc  # type: ignore
except ImportError:  # pragma: no cover
    MultiUFunc = None
_SCIPY_FUNCTION_TYPES = tuple(t for t in (_UarrayFunction, MultiUFunc) if t is not None)

# SciPy sparse formats, each with a *_matrix and a *_array class.
_SPARSE_FORMATS = ("csr", "csc", "coo", "lil", "bsr", "dia", "dok")
_SPARSE_MATRIX_TYPES = tuple(getattr(sp, f"{f}_matrix") for f in _SPARSE_FORMATS)
_SPARSE_ARRAY_TYPES = tuple(getattr(sp, f"{f}_array") for f in _SPARSE_FORMATS)
_SPARSE_TYPES = _SPARSE_MATRIX_TYPES + _SPARSE_ARRAY_TYPES

# Keys of a saved frozen SciPy distribution (see ScipySerializerMixin._serialize_scipy_dist).
_SCIPY_DIST_KEYS = frozenset({"dist_name", "args", "kwargs"})
# An interp1d's saved fields, all written since 0.1.0: its constructor arguments.
_INTERP1D_FIELDS = (
    "x",
    "y",
    "kind",
    "fill_value",
    "bounds_error",
    "assume_sorted",
    "axis",
    "copy",
)


class ScipySerializerMixin(SerializerMixin):
    # --- Functions (see SerializerMixin and _function_allowlist) ---
    def _allowed_function_roots(self) -> Set[str]:
        return super()._allowed_function_roots() | {"scipy"}

    def _function_module_candidates(self) -> Tuple[str, ...]:
        # SciPy's ufuncs have no __module__ of their own.
        return ("scipy.special",) + super()._function_module_candidates()

    def _function_tags(self) -> Set[str]:
        return super()._function_tags() | {"_Function", "MultiUFunc"}

    def _is_function_object(self, obj: Any) -> bool:
        return isinstance(obj, _SCIPY_FUNCTION_TYPES) or super()._is_function_object(
            obj
        )

    def _denied_function_modules(self) -> Tuple[str, ...]:
        # File readers and writers (savemat, loadmat, wavfile, mmwrite, ...), dataset
        # downloads, and the test helpers, which run subprocesses.
        return super()._denied_function_modules() + (
            "scipy._lib._testutils",
            "scipy.datasets",
            "scipy.io",
            "scipy.misc",
            "scipy.sparse._matrix_io",  # save_npz, load_npz
        )

    # --- Type maps ---
    def _node_type(self, item: Any) -> Any:
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        # Every SciPy sparse container gets the one tag this mixin registers;
        # _serialize_csr_matrix records its actual format and container.
        return "csr_matrix" if sp.issparse(item) else None

    def _get_nested_dtypes(self, item: Any) -> Any:
        if sp.issparse(item):
            return None  # records its own; a dok_matrix is a dict subclass
        return super()._get_nested_dtypes(item)

    # --- SciPy specific serializers/deserializers  ---
    def _serialize_csr_matrix(self, value: Any) -> Dict[str, Any]:
        """
        Any SciPy sparse matrix or array, as CSR data (the one encoding on the wire) plus the
        original `format` ("csr", "coo", ...) and `container` ("matrix" for the *_matrix
        classes, "array" for *_array), and a BSR's `blocksize`, so it loads back as the same
        class. Readers older than format 4.1 ignore the extra keys and load a csr_matrix.
        """
        if value.ndim != 2:
            raise SerializationError(
                f"Can't serialize a {value.ndim}-D sparse array: only 2-D is supported"
            )
        csr_value = csr_matrix(value)
        serialized = {
            "data": self.convert_to_serializable(csr_value.data),
            "indptr": self.convert_to_serializable(csr_value.indptr.astype(np.int32)),
            "indices": self.convert_to_serializable(csr_value.indices.astype(np.int32)),
            "shape": self.convert_to_serializable(csr_value.shape),
            "dtype": str(csr_value.data.dtype),
            "format": value.format,
            "container": (
                "array" if isinstance(value, _SPARSE_ARRAY_TYPES) else "matrix"
            ),
        }
        if value.format == "bsr":
            serialized["blocksize"] = [int(b) for b in value.blocksize]
        return serialized

    def _deserialize_csr_matrix(self, value):
        require_fields(value, "sparse matrix", ("data", "indices", "indptr", "shape"))
        dtype = value.get("dtype", None) or np.float64
        try:
            matrix = csr_matrix(
                (
                    np.array(value["data"], dtype=dtype),
                    np.array(value["indices"], dtype=np.int32),
                    np.array(value["indptr"], dtype=np.int32),
                ),
                shape=tuple(value["shape"]),
            )
            # The constructor only checks the index arrays' lengths; scipy's C++ kernels (e.g.
            # a matrix-vector product at predict) then read x[indices[j]] unchecked. The full
            # check also range-checks every column index and that indptr is non-decreasing.
            matrix.check_format(full_check=True)
        except (TypeError, ValueError, OverflowError) as e:
            raise DeserializationError(
                f"Invalid sparse matrix in the model file: {e}"
            ) from e
        # Files written before format 4.1 have neither key: they always meant csr_matrix.
        sparse_format = value.get("format", "csr")
        container = value.get("container", "matrix")
        if sparse_format not in _SPARSE_FORMATS or container not in ("matrix", "array"):
            raise DeserializationError(
                f"Unknown sparse format {sparse_format!r} or container {container!r} in "
                f"the model file"
            )
        result: Any = csr_array(matrix) if container == "array" else matrix
        # Restoring the format the user chose: SciPy's efficiency warnings (e.g. a DIA matrix
        # with many diagonals) were already shown when they built it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
            if sparse_format == "bsr" and value.get("blocksize") is not None:
                # tobsr checks that the block size divides the shape.
                return result.tobsr(blocksize=tuple(int(b) for b in value["blocksize"]))
            return result.asformat(sparse_format)

    def _serialize_interp1d(self, value: interp1d):
        fill_value = getattr(value, "fill_value", np.nan)
        if isinstance(fill_value, np.ndarray):
            fill_value = self.convert_to_serializable(fill_value)
        return {
            "x": self.convert_to_serializable(value.x),
            "y": self.convert_to_serializable(value.y),
            "kind": getattr(value, "_kind", "linear"),
            "fill_value": fill_value,
            "bounds_error": getattr(value, "bounds_error", None),
            "assume_sorted": getattr(value, "assume_sorted", False),
            "axis": getattr(value, "axis", -1),
            "copy": getattr(value, "copy", True),
        }

    def _deserialize_interp1d(self, value):
        require_fields(value, "interp1d", _INTERP1D_FIELDS)
        try:
            return interp1d(**{field: value[field] for field in _INTERP1D_FIELDS})
        except (TypeError, ValueError) as e:
            raise DeserializationError(
                f"Invalid interp1d in the model file: {e}"
            ) from e

    def _serialize_scipy_dist(self, value: rv_frozen):
        # Continuous and discrete frozen distributions (uniform(0, 1), randint(1, 10), ...).
        return {
            "dist_name": value.dist.name,
            "args": self.convert_to_serializable(value.args),
            "kwargs": self.convert_to_serializable(value.kwds),
        }

    def _deserialize_scipy_dist(self, value):
        """
        Rebuild a frozen distribution by calling the named `scipy.stats` distribution generator
        with the stored args. The name comes from the file, so it must name a distribution
        generator (`rv_continuous`/`rv_discrete` instance), never any other `scipy.stats`
        callable (e.g. `describe`), and private names are refused.
        """
        name = require_fields(value, "distribution", ("dist_name",))["dist_name"]
        generator = (
            getattr(scipy.stats, name, None)
            if isinstance(name, str) and not name.startswith("_")
            else None
        )
        if not isinstance(
            generator, (scipy.stats.rv_continuous, scipy.stats.rv_discrete)
        ):
            raise DeserializationError(
                f"Unknown distribution '{name}' in the model file"
            )
        args, kwargs = value.get("args", []), value.get("kwargs", {})
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            raise DeserializationError(f"Invalid {name} distribution in the model file")
        try:
            return generator(*args, **kwargs)
        except (TypeError, ValueError) as e:
            raise DeserializationError(
                f"Invalid {name} distribution in the model file: {e}"
            ) from e

    def _restore_dict_value(self, value: Any) -> Any:
        # Distributions sit inside dict params (RandomizedSearchCV's param_distributions),
        # whose values have no type tags; they're recognised by their exact saved shape.
        if isinstance(value, dict) and set(value) == _SCIPY_DIST_KEYS:
            return self._deserialize_scipy_dist(value)
        return super()._restore_dict_value(value)

    def _serialize_bspline(self, spline: BSpline) -> Dict[str, Any]:
        """
        Serialize a scipy.interpolate.BSpline object.
        """
        return {
            "t": spline.t.tolist(),  # Knots
            "c": spline.c.tolist(),  # Coefficients
            "k": spline.k,  # Degree
            "extrapolate": spline.extrapolate,
        }

    def _deserialize_bspline(self, data: Dict[str, Any]) -> BSpline:
        """
        Deserialize a dictionary back into a scipy.interpolate.BSpline object.

        SciPy's constructor refuses knots that are all the same value, which
        `SplineTransformer` fits on a constant feature, with the unchecked `construct_fast`.
        Such a spline is checked with increasing knots in their place (so its sizes, degree and
        coefficients are), then built the same way.
        """
        require_fields(data, "BSpline", ("t", "c", "k", "extrapolate"))
        try:
            t = np.array(data["t"])
            same_knots = (
                t.ndim == 1 and t.size > 0 and np.isfinite(t[0]) and np.all(t == t[0])
            )
            spline = BSpline(
                t=np.arange(t.size) if same_knots else t,
                c=np.array(data["c"]),
                k=data["k"],
                extrapolate=data["extrapolate"],
            )
            if not same_knots:
                return spline
            return BSpline.construct_fast(
                t.astype(np.float64), spline.c, spline.k, extrapolate=spline.extrapolate
            )
        except (TypeError, ValueError) as e:
            raise DeserializationError(f"Invalid BSpline in the model file: {e}") from e

    # --- Handlers ---
    def _get_serializer_handlers(self):
        return [
            (BSpline, self._serialize_bspline),
            # Every SciPy sparse class, *_matrix and *_array: written as CSR data plus its format
            # and container (see _serialize_csr_matrix). Before the dict handling in super():
            # dok_matrix is a dict subclass.
            (_SPARSE_TYPES, self._serialize_csr_matrix),
            (interp1d, self._serialize_interp1d),
            (rv_frozen, self._serialize_scipy_dist),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("BSpline", self._deserialize_bspline),
            ("csr_matrix", self._deserialize_csr_matrix),
            ("interp1d", self._deserialize_interp1d),
            ("rv_continuous_frozen", self._deserialize_scipy_dist),
            ("rv_discrete_frozen", self._deserialize_scipy_dist),
            # scipy.fft's uarray functions and scipy.special's multi-ufuncs: saved by name
            # since 0.1, loaded as functions since 0.4 (they loaded as their reference dict).
            ("_Function", self._deserialize_function),
            ("MultiUFunc", self._deserialize_function),
        ] + super()._get_deserializer_handlers()
