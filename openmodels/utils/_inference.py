"""
Which public methods of an estimator are inference, how each is called, and how a loaded model's
results are compared with the original's. Shared by ``openmodels.utils.estimator_checks`` and
openmodels' own test suite, so third-party estimators are held to the same standard as
scikit-learn's.
"""

import inspect
from types import GeneratorType, SimpleNamespace
from typing import Any, Callable, Dict

import numpy as np
from scipy import sparse  # type: ignore

Call = Callable[[Any, SimpleNamespace], Any]

# Inference methods: read the fitted state, leave it unchanged. Each entry calls the method
# with the estimator's data `d`: d.X/d.y for methods taking samples.
INFERENCE_CALLS: Dict[str, Call] = {
    "predict": lambda e, d: e.predict(d.X),
    "predict_proba": lambda e, d: e.predict_proba(d.X),
    "predict_log_proba": lambda e, d: e.predict_log_proba(d.X),
    "predict_joint_log_proba": lambda e, d: e.predict_joint_log_proba(d.X),
    "decision_function": lambda e, d: e.decision_function(d.X),
    "transform": lambda e, d: e.transform(d.X),
    "inverse_transform": lambda e, d: e.inverse_transform(e.transform(d.X)),
    "score": lambda e, d: e.score(d.X, d.y),
    "score_samples": lambda e, d: e.score_samples(d.X),
    "staged_predict": lambda e, d: e.staged_predict(d.X),
    "staged_predict_proba": lambda e, d: e.staged_predict_proba(d.X),
    "staged_decision_function": lambda e, d: e.staged_decision_function(d.X),
    "staged_score": lambda e, d: e.staged_score(d.X, d.y),
    "apply": lambda e, d: e.apply(d.X),
    "decision_path": lambda e, d: e.decision_path(d.X),
    "get_feature_names_out": lambda e, d: e.get_feature_names_out(),
    "get_support": lambda e, d: e.get_support(),
    "kneighbors": lambda e, d: e.kneighbors(d.X),
    "kneighbors_graph": lambda e, d: e.kneighbors_graph(d.X),
    "radius_neighbors": lambda e, d: e.radius_neighbors(d.X),
    "radius_neighbors_graph": lambda e, d: e.radius_neighbors_graph(d.X),
    "dbscan_clustering": lambda e, d: e.dbscan_clustering(0.3),
    "mahalanobis": lambda e, d: e.mahalanobis(d.X),
    "error_norm": lambda e, d: e.error_norm(np.eye(d.X.shape[1])),
    "get_covariance": lambda e, d: e.get_covariance(),
    "get_precision": lambda e, d: e.get_precision(),
    "get_depth": lambda e, d: e.get_depth(),
    "get_n_leaves": lambda e, d: e.get_n_leaves(),
    "aic": lambda e, d: e.aic(d.X),
    "bic": lambda e, d: e.bic(d.X),
    "perplexity": lambda e, d: e.perplexity(d.X),
    "reconstruction_error": lambda e, d: e.reconstruction_error(),
    "log_marginal_likelihood": lambda e, d: e.log_marginal_likelihood(),
    "latent_mean_and_variance": lambda e, d: e.latent_mean_and_variance(d.X),
    "get_indices": lambda e, d: e.get_indices(0),
    "get_shape": lambda e, d: e.get_shape(0),
    "get_submatrix": lambda e, d: e.get_submatrix(0, d.X),
    # Random, but seeded: from random_state=0 (set on every estimator that has it), from the
    # method's own random_state argument, or from the fitted random_state_, which the copy
    # restores in the same state the original has before the call.
    "sample": lambda e, d: (
        e.sample(5, random_state=0)
        if "random_state" in inspect.signature(e.sample).parameters
        else e.sample(5)
    ),
    "sample_y": lambda e, d: e.sample_y(d.X[:5]),
    "gibbs": lambda e, d: e.gibbs(d.X),
}

# Public methods that aren't inference, so aren't compared.
NOT_INFERENCE: Dict[str, str] = {
    "fit": "training",
    "fit_predict": "training",
    "fit_transform": "training",
    "partial_fit": "training",
    "path": "training (a static method computing a regularization path from data)",
    "cost_complexity_pruning_path": "training (fits a new tree from the params)",
    "get_params": "configuration",
    "set_params": "configuration",
    "set_output": "configuration",
    "set_callbacks": "configuration",
    "get_metadata_routing": "configuration",
    "set_fit_request": "configuration",
    "set_partial_fit_request": "configuration",
    "set_predict_request": "configuration",
    "set_score_request": "configuration",
    "set_transform_request": "configuration",
    "set_inverse_transform_request": "configuration",
    "densify": "changes the fitted state (coef_ storage)",
    "sparsify": "changes the fitted state (coef_ storage)",
    "restrict": "changes the fitted state (DictVectorizer vocabulary)",
    "correct_covariance": "changes the fitted state (rescales dist_; part of fit)",
    "reweight_covariance": "changes the fitted state (part of fit)",
    "build_analyzer": "depends only on params (returns a function)",
    "build_preprocessor": "depends only on params (returns a function)",
    "build_tokenizer": "depends only on params (returns a function)",
    "get_stop_words": "depends only on params",
    "decode": "depends only on params",
}


def _is_pandas(value: Any) -> bool:
    """A pandas DataFrame or Series, recognized without importing pandas (not a dependency)."""
    cls = type(value)
    return cls.__module__.split(".")[0] == "pandas" and cls.__name__ in (
        "DataFrame",
        "Series",
    )


def _normalize(value: Any) -> Any:
    """Turn a method's result into nested lists/arrays that can be compared directly."""
    if isinstance(value, GeneratorType):
        return [_normalize(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalize(v) for v in value)
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if sparse.issparse(value):
        return ("sparse", value.format, _normalize(value.toarray()))
    if _is_pandas(value):
        return (
            "pandas",
            list(getattr(value, "columns", [value.name])),
            _normalize(value.to_numpy()),
        )
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [_normalize(v) for v in value.ravel()] + [("shape", value.shape)]
    return value


def _assert_same(got: Any, expected: Any) -> None:
    got, expected = _normalize(got), _normalize(expected)
    if isinstance(expected, (tuple, list)):
        assert type(got) is type(expected) and len(got) == len(
            expected
        ), f"{got!r} != {expected!r}"
        for g, e in zip(got, expected):
            _assert_same(g, e)
        return
    if isinstance(expected, (np.ndarray, np.generic)):
        got_arr, expected_arr = np.asarray(got), np.asarray(expected)
        assert (
            got_arr.dtype == expected_arr.dtype
        ), f"dtype {got_arr.dtype} != {expected_arr.dtype}"
        if np.issubdtype(expected_arr.dtype, np.inexact):
            np.testing.assert_allclose(
                got_arr,
                expected_arr,
                rtol=1e-12,
                atol=_rounding_atol(expected_arr),
                equal_nan=True,
            )
        else:
            np.testing.assert_array_equal(got_arr, expected_arr)
        return
    if isinstance(expected, float):
        assert isinstance(got, float) and np.isclose(
            got, expected, rtol=1e-12, atol=0, equal_nan=True
        ), f"{got!r} != {expected!r}"
        return
    assert got == expected, f"{got!r} != {expected!r}"


def _rounding_atol(expected: np.ndarray, rtol: float = 1e-12) -> float:
    """An absolute tolerance of `rtol` times the array's largest finite magnitude. Rounding
    error scales with the values a result is computed from, not with each element: an element
    near zero after cancellation can differ by a few ulp of the array's scale (e.g. a BLAS
    product summed in another order for another memory layout, which a loaded array can have).
    """
    finite = np.abs(expected[np.isfinite(expected)])
    return float(rtol * finite.max()) if finite.size else 0.0


def _has_method(estimator: Any, method: str) -> bool:
    # callable: some names are also params on other estimators (TSNE's perplexity is an int).
    return callable(getattr(estimator, method, None))


def _check_method(
    call: Call, method: str, original: Any, loaded: Any, data: SimpleNamespace
) -> bool:
    """The loaded copy must expose the method iff the original does, raise the same type of
    error if the original raises, and otherwise return the same result. Returns whether
    results were compared (not just both missing, or both raising)."""
    has = _has_method(original, method)
    assert (
        _has_method(loaded, method) == has
    ), f"available: loaded {not has}, original {has}"
    if not has:
        return False
    try:
        # Normalized at once: drains generators while the original's state is current.
        expected = _normalize(call(original, data))
    except Exception as e:
        try:
            _normalize(call(loaded, data))
        except type(e):
            return False
        raise AssertionError(
            f"original raises {type(e).__name__}: {str(e)[:200]}, loaded doesn't"
        )
    _assert_same(call(loaded, data), expected)
    return True
