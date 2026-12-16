"""
A model's input and output contract, derived from its document: how many features it takes,
their names, what it returns. Nothing is loaded, imported or built, so it works on any
openmodels file, including those saved before this function existed.

.. code-block:: python

    >>> openmodels.signature("model.json")
    {"fitted": True,
     "inputs":  {"n_features": 1000, "feature_names": ["4000.0", ..., "1000.0"],
                 "dtype": "float64"},
     "outputs": {"task": "regression", "methods": ["predict", "transform"]}}

Only what the file can't tell is stored, in ``metadata.inputs``, and only when the author
declares it at save: the feature names of a model fitted on an array (a spectral model's
wavelength axis), and the input dtypes (from ``input_example``).
"""

import inspect as _pyinspect
import os
import warnings
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
from sklearn import base

from ._documents import is_node, iter_nodes, read_document
from .exceptions import InputMismatchError, SerializationError
from .serializers._metadata import openmodels_metadata

#: Inference methods listed in ``outputs.methods``, when the model has them: the ones a caller
#: sends samples to.
SIGNATURE_METHODS = (
    "predict",
    "predict_proba",
    "predict_log_proba",
    "decision_function",
    "transform",
    "inverse_transform",
    "score_samples",
)

# How many names an error message lists before "... (N in all)".
_SHOWN = 5

# Pipeline-like steps that aren't estimators.
_NOT_A_STEP = (None, "passthrough", "drop")


def _task_of(cls: type) -> Optional[str]:
    """``outputs.task`` from the class's scikit-learn mixins; no instance needed."""
    for mixin, task in (
        (base.ClassifierMixin, "classification"),
        (base.RegressorMixin, "regression"),
        (base.ClusterMixin, "clustering"),
        (base.OutlierMixin, "outlier_detection"),
        (base.DensityMixin, "density_estimation"),
        (base.TransformerMixin, "transformation"),
    ):
        if issubclass(cls, mixin):
            return task
    return None


def _methods_of(cls: type) -> Dict[str, List[str]]:
    """The class's inference methods: always there, or there depending on its params or
    steps (scikit-learn's ``available_if``: ``SVC.predict_proba`` needs
    ``probability=True``)."""
    always, conditional = [], []
    for name in SIGNATURE_METHODS:
        attr = _pyinspect.getattr_static(cls, name, None)
        if attr is None:
            continue
        if type(attr).__name__ == "_AvailableIfDescriptor":
            conditional.append(name)
        elif callable(attr) or isinstance(attr, (staticmethod, classmethod)):
            always.append(name)
    return {"methods": always, "conditional_methods": conditional}


def _steps(node: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """A pipeline's estimator steps in order (``[name, estimator]`` lists in
    ``params.steps``), or None if `node` isn't a pipeline."""
    params = node.get("params")
    steps = params.get("steps") if isinstance(params, dict) else None
    if not isinstance(steps, list):
        return None
    found = []
    for step in steps:
        if not (isinstance(step, list) and len(step) == 2):
            return None
        if is_node(step[1]):
            found.append(step[1])
        elif step[1] not in _NOT_A_STEP:
            return None
    return found


def _dictionary_width(node: Dict[str, Any]) -> Optional[int]:
    """A fitted ``SparseCoder``'s input width, from its ``dictionary`` param (n_components,
    n_features): before scikit-learn 1.8 its ``n_features_in_`` is a property over it, so
    files from those versions don't store it."""
    if node.get("estimator_class") != "SparseCoder":
        return None
    if node.get("estimator_package", "sklearn") != "sklearn":
        return None
    if not isinstance(node.get("attributes"), dict):
        return None
    params = node.get("params")
    dictionary = params.get("dictionary") if isinstance(params, dict) else None
    if (
        isinstance(dictionary, list)
        and dictionary
        and all(isinstance(row, list) for row in dictionary)
        and len({len(row) for row in dictionary}) == 1
    ):
        return len(dictionary[0])
    return None


def _input_node(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The node recording the model's input: the node itself when it stores
    ``n_features_in_`` (or is a ``SparseCoder`` from before scikit-learn 1.8, see
    `_dictionary_width`); a pipeline's first step; else, for a model whose
    ``n_features_in_`` is a property (``FeatureUnion``, a search's ``best_estimator_``), the
    first estimator inside it that stores one."""
    attributes = node.get("attributes")
    if isinstance(attributes, dict) and "n_features_in_" in attributes:
        return node
    if _dictionary_width(node) is not None:
        return node
    steps = _steps(node)
    if steps is not None:
        return _input_node(steps[0]) if steps else None
    for kind in ("params", "attributes"):
        for child in iter_nodes(node.get(kind), nested=False):
            found = _input_node(child)
            if found is not None:
                return found
    return None


def _output_node(node: Dict[str, Any]) -> Dict[str, Any]:
    """The node producing the model's output: a pipeline's last step; a fitted search's
    ``best_estimator_``; else the node."""
    steps = _steps(node)
    if steps:
        return _output_node(steps[-1])
    attributes = node.get("attributes")
    if isinstance(attributes, dict) and is_node(attributes.get("best_estimator_")):
        return _output_node(attributes["best_estimator_"])
    return node


def _labels(value: Any) -> Optional[list]:
    """Class labels as stored (a list of plain values, or one list per output)."""
    plain = (str, int, float, bool)
    if isinstance(value, list) and all(isinstance(v, plain) for v in value):
        return value
    if isinstance(value, list) and all(
        isinstance(v, list) and all(isinstance(x, plain) for x in v) for v in value
    ):
        return value
    return None


def _inputs(doc: Dict[str, Any]) -> Dict[str, Any]:
    inputs: Dict[str, Any] = {}
    source = _input_node(doc)
    if source is not None:
        attributes = source["attributes"]
        n_features = attributes.get("n_features_in_", _dictionary_width(source))
        if isinstance(n_features, int) and not isinstance(n_features, bool):
            inputs["n_features"] = n_features
        names = attributes.get("feature_names_in_")
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            inputs["feature_names"] = names
    declared = openmodels_metadata(doc).get("inputs")  # user metadata before 4.2
    if isinstance(declared, dict):
        for key in ("feature_names", "dtype", "dtypes"):
            if key in declared:
                inputs.setdefault(key, declared[key])
        names = inputs.get("feature_names")
        if isinstance(names, list):
            inputs.setdefault("n_features", len(names))
    return inputs


def _delegates(node: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """The node, then the fitted estimator it wraps, and so on: ``estimator_`` (RFE,
    threshold classifiers) or a fitted ``estimator`` param (``FrozenEstimator``). Their
    ``classes_`` and task are often properties forwarding to the wrapped one."""
    current: Optional[Dict[str, Any]] = node
    for _ in range(20):  # wrappers nest a few deep at most
        if current is None:
            return
        yield current
        attributes, params = current.get("attributes"), current.get("params")
        inner: Any = (
            attributes.get("estimator_") if isinstance(attributes, dict) else None
        )
        if not is_node(inner) and isinstance(params, dict):
            inner = params.get("estimator")
        fitted = is_node(inner) and isinstance(inner.get("attributes"), dict)
        current = inner if fitted else None


def _outputs(doc: Dict[str, Any], serializer: Any) -> Dict[str, Any]:
    resolve = getattr(serializer, "_registered_class", None)
    outputs: Dict[str, Any] = {}
    chain = list(_delegates(_output_node(doc)))
    classes = [resolve(node) if resolve is not None else None for node in chain]
    # A wrapper that also transforms (RFE) still predicts what it wraps predicts.
    tasks = [t for t in (_task_of(c) for c in classes if c is not None) if t]
    task = next(
        (t for t in tasks if t != "transformation"), tasks[0] if tasks else None
    )
    if task is not None:
        outputs["task"] = task
    for node in chain:
        attributes = node.get("attributes")
        if isinstance(attributes, dict) and "classes_" not in attributes:
            # RidgeClassifier before scikit-learn 1.8: a property over its label binarizer's.
            binarizer = attributes.get("_label_binarizer")
            attributes = (
                binarizer.get("attributes") if isinstance(binarizer, dict) else None
            )
        if isinstance(attributes, dict) and "classes_" in attributes:
            labels = _labels(attributes["classes_"])
            if labels is not None:
                outputs["classes"] = labels
            break
    cls = classes[0]
    if cls is None or resolve is None:
        return outputs
    methods = _methods_of(cls)
    if not (methods["methods"] or methods["conditional_methods"]):
        # Forwards everything (FrozenEstimator's __getattr__): the wrapped model's methods.
        known = [c for c in classes[1:] if c is not None]
        if known:
            methods = _methods_of(known[0])
    steps = _steps(doc)
    if steps and "inverse_transform" in methods["methods"]:
        # A pipeline inverts only if every step does.
        step_classes = [resolve(step) for step in steps]
        if not all(hasattr(c, "inverse_transform") for c in step_classes):
            methods["methods"].remove("inverse_transform")
    for key, names in methods.items():
        if names:
            outputs[key] = names
    return outputs


def _from_document(doc: Dict[str, Any], serializer: Any) -> Dict[str, Any]:
    if not is_node(doc):
        return {}
    signature: Dict[str, Any] = {"fitted": isinstance(doc.get("attributes"), dict)}
    inputs, outputs = _inputs(doc), _outputs(doc, serializer)
    if inputs:
        signature["inputs"] = inputs
    if outputs:
        signature["outputs"] = outputs
    return signature


def signature(
    source: Any, format_name: Optional[str] = None, serializer: Any = None
) -> Dict[str, Any]:
    """What a model takes and returns, read from its document without loading it.

    Inputs come from the first estimator (a pipeline's first step) that records
    ``n_features_in_`` and ``feature_names_in_``, plus what the file declares in
    ``metadata.inputs``; outputs from the last step: its class's task and inference methods,
    and its ``classes_``.

    Parameters
    ----------
    source : dict, str, bytes, os.PathLike or model
        A model file (path or data) or document, or a model, which is serialized first so
        that a model and the file saved from it give the same signature. Pickle is refused.
    format_name : str, optional
        Format of the data or file; default from the suffix, else detected.
    serializer : ModelSerializer, optional
        Resolves classes (for ``task`` and ``methods``) against its registry. Default
        ``SklearnSerializer()``; pass yours for ``custom_estimators``.

    Returns
    -------
    dict
        ``fitted`` (bool) and, where known:

        - ``inputs``: ``n_features``, ``feature_names`` (strings, in order), ``dtype`` (all
          columns) or ``dtypes`` (one per column);
        - ``outputs``: ``task`` (``"classification"``, ``"regression"``, ``"clustering"``,
          ``"outlier_detection"``, ``"density_estimation"`` or ``"transformation"``),
          ``classes``, ``methods`` (always available) and ``conditional_methods``
          (available depending on params, e.g. ``SVC.predict_proba``).

    Examples
    --------
    >>> openmodels.signature("model.json")["inputs"]["n_features"]
    1000
    """
    if serializer is None:
        from .serializers import SklearnSerializer

        serializer = SklearnSerializer()
    if isinstance(source, (dict, str, bytes, bytearray, os.PathLike)):
        doc, _ = read_document(source, format_name, allow_pickle=False)
    else:
        doc = serializer.serialize(source)
    use_plugins = getattr(serializer, "_use_plugins_for", None)
    if use_plugins is not None:
        use_plugins(doc)  # the derived signature needs the classes
    return _from_document(doc, serializer)


def declared_inputs(
    model: Any,
    input_example: Any = None,
    feature_names: Optional[Sequence[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """The ``metadata.inputs`` block `SerializationManager.serialize` stores: what the author
    declares and the model doesn't record. Feature names only for a model without
    ``feature_names_in_``; dtypes from `input_example`.

    Raises
    ------
    SerializationError
        If `input_example` or `feature_names` contradict the fitted model: a different
        number of features, or names other than the ones it was fitted with.
    """
    if input_example is None and feature_names is None:
        return None
    known: Dict[str, Any] = {}
    try:
        n_features = getattr(model, "n_features_in_", None)
        fitted_names = getattr(model, "feature_names_in_", None)
    except Exception:
        n_features = fitted_names = None
    if isinstance(n_features, (int, np.integer)) and not isinstance(n_features, bool):
        known["n_features"] = int(n_features)
    if fitted_names is not None:
        known["feature_names"] = _names(fitted_names)
    inputs = dict(known)
    if input_example is not None:
        _merge(inputs, _describe_input(input_example), "input_example")
    if feature_names is not None:
        if isinstance(feature_names, str):
            raise SerializationError("feature_names must be a sequence of names")
        _merge(
            inputs,
            {"n_features": len(feature_names), "feature_names": _names(feature_names)},
            "feature_names",
        )
    stored = {
        k: v
        for k, v in inputs.items()
        if k in ("dtype", "dtypes")
        or (k == "feature_names" and "feature_names" not in known)
    }
    return stored or None


def _describe_input(X: Any) -> Dict[str, Any]:
    """n_features, feature_names and dtype(s) of example data."""
    found: Dict[str, Any] = {}
    columns = getattr(X, "columns", None)
    if columns is not None and hasattr(X, "dtypes"):  # a DataFrame
        found["n_features"] = len(columns)
        found["feature_names"] = [str(c) for c in columns]
        dtypes = [str(dt) for dt in X.dtypes]
        if len(set(dtypes)) == 1:
            found["dtype"] = dtypes[0]
        elif dtypes:
            found["dtypes"] = dtypes
        return found
    if not hasattr(X, "shape") or not hasattr(X, "dtype"):
        X = np.asarray(X)
    if len(X.shape) != 2:
        raise SerializationError(
            f"input_example must be 2-D (n_samples, n_features), got shape {X.shape}"
        )
    found["n_features"] = int(X.shape[1])
    found["dtype"] = str(X.dtype)
    return found


def _names(values: Any) -> List[str]:
    return [str(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]


def _merge(inputs: Dict[str, Any], given: Dict[str, Any], source: str) -> None:
    """Add what `given` knows to `inputs`, refusing a contradiction."""
    if "n_features" in inputs and inputs["n_features"] != given["n_features"]:
        raise SerializationError(
            f"{source} has {given['n_features']} features, the model was fitted with "
            f"{inputs['n_features']}"
        )
    if "feature_names" in inputs and "feature_names" in given:
        problems = _name_problems(given["feature_names"], inputs["feature_names"])
        if problems:
            raise SerializationError(
                f"{source} doesn't match the features the model was fitted with: "
                + "; ".join(problems)
            )
    for key, value in given.items():
        inputs.setdefault(key, value)


def _shown(names: List[str]) -> str:
    text = ", ".join(repr(n) for n in names[:_SHOWN])
    if len(names) > _SHOWN:
        text += f", ... ({len(names)} in all)"
    return text


#: Numeric names (a spectral axis) match when they differ by at most this, relative to the
#: axis's largest magnitude: float noise and formatting ("4000" vs "4000.0"), not a real shift.
AXIS_RTOL = 1e-9


def _as_axis(names: List[str]) -> Optional[np.ndarray]:
    """The names as numbers, if every one is a finite number; else None."""
    try:
        values = np.array([float(n) for n in names], dtype=float)
    except (TypeError, ValueError):
        return None
    return values if values.size and np.isfinite(values).all() else None


def _axis_text(values: np.ndarray) -> str:
    return f"{values[0]:.10g} to {values[-1]:.10g} ({values.size} points)"


def _axis_problems(got: np.ndarray, expected: np.ndarray) -> List[str]:
    """How a numeric axis differs from the model's, in the axis's terms."""
    scale = max(np.abs(got).max(), np.abs(expected).max(), 1.0)
    tol = AXIS_RTOL * scale
    if got.size == expected.size:
        diff = got - expected
        if np.all(np.abs(diff) <= tol):
            return []
        if np.all(np.abs(got[::-1] - expected) <= tol):
            return [
                f"the axis is reversed: {_axis_text(got)}, the model expects "
                f"{_axis_text(expected)}"
            ]
        if np.all(np.abs(diff - diff[0]) <= max(tol, 1e-6 * np.abs(diff[0]))):
            return [
                f"the axis is shifted by {diff[0]:+.10g}: {_axis_text(got)}, the model "
                f"expects {_axis_text(expected)}"
            ]
        i = int(np.argmax(np.abs(diff) > tol))
        return [
            f"the axis differs from position {i}: {got[i]:.10g}, the model expects "
            f"{expected[i]:.10g}"
        ]
    return [f"the axis is {_axis_text(got)}, the model expects {_axis_text(expected)}"]


def _name_problems(got: List[str], expected: List[str]) -> List[str]:
    if got == expected:
        return []
    got_axis, expected_axis = _as_axis(got), _as_axis(expected)
    if got_axis is not None and expected_axis is not None:
        # Wavelengths or wavenumbers: compared as numbers, not text.
        return _axis_problems(got_axis, expected_axis)
    problems = []
    got_set, expected_set = set(got), set(expected)
    missing = [n for n in expected if n not in got_set]
    extra = [n for n in got if n not in expected_set]
    if missing:
        problems.append(f"missing columns: {_shown(missing)}")
    if extra:
        problems.append(f"unexpected columns: {_shown(extra)}")
    for i, (g, e) in enumerate(zip(got, expected)):
        if g != e:
            what = "in a different order" if not (missing or extra) else "different"
            problems.append(
                f"columns are {what} from position {i}: {g!r}, the model expects {e!r}"
            )
            break
    return problems


def _kind(dtype: Any) -> Optional[str]:
    """numpy's dtype kind (``"f"``, ``"i"``, ``"O"`` ...), or None if unknown."""
    if isinstance(dtype, str):
        try:
            return np.dtype(dtype).kind
        except TypeError:
            return None  # a pandas extension dtype ("Int64", "category")
    return getattr(dtype, "kind", None)


def _dtype_problem(column: str, got: Any, expected: str) -> Optional[str]:
    expected_kind, got_kind = _kind(expected), _kind(got)
    numeric = "biuf"
    if (
        expected_kind is not None
        and expected_kind in numeric
        and got_kind is not None
        and got_kind not in numeric
    ):
        return f"{column} is {got}, the model expects {expected}"
    return None


def check_input(
    source: Any, X: Any, raise_on_mismatch: bool = True, serializer: Any = None
) -> List[str]:
    """Check data against a model's input contract before predicting.

    Catches what scikit-learn misses or reports obscurely: a different number of features,
    missing, extra or reordered columns (with a DataFrame), and columns of the wrong kind
    (text where numbers are expected, when the file declares dtypes). For a spectral model
    saved with ``feature_names``, a spectrum on another wavelength grid shows up as
    different columns. Works on any openmodels file, old ones included.

    Parameters
    ----------
    source : estimator, dict, str, bytes or os.PathLike
        A model, a model file (path or data) or document, or a signature from
        `signature` (compute it once to check many batches: deriving it walks the model).
    X : array-like or DataFrame
        The data, shaped (n_samples, n_features). Column names are compared when `X` is a
        DataFrame; an array is checked by its shape and dtype only.
    raise_on_mismatch : bool, default True
        Raise `InputMismatchError` listing every mismatch; otherwise return the list.
    serializer : ModelSerializer, optional
        Passed to `signature`.

    Returns
    -------
    list of str
        The mismatches; empty when the data fits.

    Warns
    -----
    UserWarning
        If the model isn't fitted: there's no input to compare with yet, and the model can't
        predict.

    Raises
    ------
    InputMismatchError
        If there are mismatches and `raise_on_mismatch` is True.

    Examples
    --------
    >>> openmodels.check_input("model.json", X_new)
    >>> problems = openmodels.check_input(model, X_new, raise_on_mismatch=False)
    """
    if (
        isinstance(source, dict)
        and not is_node(source)
        and ("inputs" in source or "outputs" in source or "fitted" in source)
    ):
        contract = source  # a signature itself
    else:
        contract = signature(source, serializer=serializer)
    if contract.get("fitted") is False:
        warnings.warn(
            "The model isn't fitted: X was checked only for its shape, and the model can't "
            "predict until it's fitted",
            UserWarning,
            stacklevel=2,
        )
    inputs = contract.get("inputs")
    inputs = inputs if isinstance(inputs, dict) else {}
    problems: List[str] = []

    columns = getattr(X, "columns", None)
    is_frame = columns is not None and hasattr(X, "dtypes")
    if not is_frame and not (hasattr(X, "shape") and hasattr(X, "dtype")):
        X = np.asarray(X)
    shape = tuple(X.shape)
    if "n_features" not in inputs and "feature_names" not in inputs:
        pass  # nothing recorded about columns (a text vectorizer takes documents)
    elif len(shape) != 2:
        problems.append(
            f"X must be 2-D (n_samples, n_features), got shape {shape}"
            + ("; for one sample use X.reshape(1, -1)" if len(shape) == 1 else "")
        )
    else:
        expected_n = inputs.get("n_features")
        if isinstance(expected_n, int) and shape[1] != expected_n:
            problems.append(
                f"X has {shape[1]} features, the model expects {expected_n}"
            )
        expected_names = inputs.get("feature_names")
        if is_frame and columns is not None and isinstance(expected_names, list):
            got_names = [str(c) for c in columns]
            problems.extend(_name_problems(got_names, expected_names))
        problems.extend(_dtype_problems(X, is_frame, inputs, expected_names))

    if problems and raise_on_mismatch:
        raise InputMismatchError(problems)
    return problems


def _dtype_problems(
    X: Any, is_frame: bool, inputs: Dict[str, Any], expected_names: Any
) -> List[str]:
    problems = []
    dtype, dtypes = inputs.get("dtype"), inputs.get("dtypes")
    if is_frame:
        got = list(zip((str(c) for c in X.columns), X.dtypes))
        if isinstance(dtypes, list):
            # Per-column types: matched by name when known, else by position.
            by_name = (
                dict(zip(expected_names, dtypes))
                if isinstance(expected_names, list)
                else None
            )
            for i, (name, got_dtype) in enumerate(got):
                expected = (
                    by_name.get(name)
                    if by_name
                    else (dtypes[i] if i < len(dtypes) else None)
                )
                if isinstance(expected, str):
                    problem = _dtype_problem(f"column {name!r}", got_dtype, expected)
                    if problem:
                        problems.append(problem)
        elif isinstance(dtype, str):
            for name, got_dtype in got:
                problem = _dtype_problem(f"column {name!r}", got_dtype, dtype)
                if problem:
                    problems.append(problem)
    elif isinstance(dtype, str):
        problem = _dtype_problem("X", X.dtype, dtype)
        if problem:
            problems.append(problem)
    if len(problems) > _SHOWN:
        problems = problems[:_SHOWN] + [
            f"... and {len(problems) - _SHOWN} more columns of the wrong type"
        ]
    return problems


__all__ = ["SIGNATURE_METHODS", "check_input", "declared_inputs", "signature"]
