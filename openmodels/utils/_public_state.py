"""
``check_inference_state_is_public`` and what it needs. This module imports only scikit-learn,
NumPy and SciPy, never openmodels (``test/conformance/test_utils_estimator_checks.py`` enforces it), so it
can be proposed to scikit-learn as is. ``openmodels.utils.estimator_checks`` re-exports the check
and reuses the data and fitting steps.

The convention it checks: everything an estimator's inference methods need is in its params or
in public fitted attributes ending in ``_``. scikit-learn's own checks don't ask this: they allow
private fitted state (``check_dont_overwrite_parameters``), and ``check_estimators_pickle`` can't
see it because pickle copies the whole ``__dict__``.

One deliberate difference from scikit-learn's checks: the estimator is cloned keeping the fitted
estimators its params hold (``_clone_keeping_fitted``), so an estimator that takes a prefitted
model as a param can be checked. ``make_check_data`` gives the data to fit that model on.
"""

import copy
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from unittest import SkipTest

import numpy as np
from scipy import sparse  # type: ignore
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import make_blobs
from sklearn.metrics.pairwise import linear_kernel, pairwise_distances, rbf_kernel
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

# A call to make on the fitted estimator: call(estimator, X, y) -> result.
Call = Callable[[Any, Any, Any], Any]

# The inference methods compared, and how each is called: those check_estimators_pickle
# compares, plus the other common ones that read the fitted state and take only X.
DEFAULT_INFERENCE_CALLS: Dict[str, Call] = {
    "predict": lambda e, X, y: e.predict(X),
    "predict_proba": lambda e, X, y: e.predict_proba(X),
    "predict_log_proba": lambda e, X, y: e.predict_log_proba(X),
    "decision_function": lambda e, X, y: e.decision_function(X),
    "transform": lambda e, X, y: e.transform(X),
    "inverse_transform": lambda e, X, y: e.inverse_transform(e.transform(X)),
    "score_samples": lambda e, X, y: e.score_samples(X),
}


def check_inference_state_is_public(
    name: str,
    estimator_orig: BaseEstimator,
    *,
    allowed_private: Iterable[str] = (),
    extra_calls: Optional[Mapping[str, Call]] = None,
) -> None:
    """Test that inference needs only params and public fitted attributes ending in ``_``.

    Fits a clone of ``estimator_orig`` (params that are fitted estimators stay fitted), then
    rebuilds it: a new instance built from copies of
    the fitted estimator's params, given copies of only its public fitted attributes ending in
    ``_`` (plus ``allowed_private``). Every inference method of the fitted estimator must give
    the same result on the rebuilt one. No serialization is involved: a failure means the
    estimator keeps state inference needs elsewhere, e.g. ``self._rng`` or ``self.model``,
    which a tool that saves params and public fitted attributes (openmodels, ONNX
    converters, ...) loses.

    Params are copied whole, so a fitted estimator held as a param (a prefitted model, a
    fitted ``Pipeline`` step) keeps its private state here: only a round trip shows that
    state missing.

    Parameters
    ----------
    name : str
        Name of the estimator, used in messages.
    estimator_orig : estimator object
        Unfitted estimator instance; a clone of it is fitted. A fitted estimator it holds as
        a param is kept fitted (fit it on ``make_check_data``).
    allowed_private : iterable of str, default=()
        Other attribute names to copy, for estimators that keep needed state elsewhere on
        purpose (e.g. scikit-learn's ``PLSRegression._x_mean``).
    extra_calls : dict of str to callable, default=None
        Inference methods to call besides ``predict``, ``predict_proba``,
        ``predict_log_proba``, ``decision_function``, ``transform``, ``inverse_transform``
        and ``score_samples``, as ``{method: call(estimator, X, y)}``. A listed method's entry
        replaces how it's called, e.g. ``{"predict": lambda e, X, y: e.predict(X, y)}``.

    Raises
    ------
    AssertionError
        If an inference method fails or differs on the rebuilt estimator (the message names
        the attributes that weren't copied), or if the estimator has inference methods but
        none returned a result to compare.
    SkipTest
        If the estimator doesn't take 2D arrays (``input_tags.two_d_array=False``).
    """
    estimator, X, y = _fit_on_check_data(name, estimator_orig)
    allowed = set(allowed_private)
    calls = {**DEFAULT_INFERENCE_CALLS, **(extra_calls or {})}

    # Built from the fitted estimator's params as they are after fit, not from a clone: a
    # meta-estimator such as Pipeline fits the estimators its params hold, in place.
    params = estimator.get_params(deep=False)
    rebuilt = type(estimator)(**copy.deepcopy(params))
    for key, value in vars(estimator).items():
        if key not in params and (_is_public_fitted(key) or key in allowed):
            setattr(rebuilt, key, copy.deepcopy(value))

    failures: List[str] = []
    raised_on_both: List[str] = []
    compared = 0
    for method, call in calls.items():
        if not callable(getattr(estimator, method, None)):
            continue
        # A fresh pair per method: a method that changes state (seeded sampling, or caching
        # state) must not affect the next one.
        original, candidate = copy.deepcopy(estimator), copy.deepcopy(rebuilt)
        try:
            expected = call(original, X, y)
        except Exception as e:
            try:
                call(candidate, X, y)
            except Exception as rebuilt_error:
                if isinstance(rebuilt_error, type(e)):
                    raised_on_both.append(
                        f"{method}: {type(e).__name__}: {str(e)[:200]}"
                    )
                else:
                    failures.append(
                        f"{method}: original raises {type(e).__name__}, rebuilt raises "
                        f"{type(rebuilt_error).__name__}: {str(rebuilt_error)[:200]}"
                    )
                continue
            failures.append(
                f"{method}: original raises {type(e).__name__}, rebuilt doesn't"
            )
            continue
        try:
            _assert_same_result(call(candidate, X, y), expected)
        except AssertionError as e:
            failures.append(f"{method}: {str(e).strip()[:300]}")
        except Exception as e:
            failures.append(f"{method}: {type(e).__name__}: {str(e)[:300]}")
        else:
            compared += 1

    if failures:
        not_copied = sorted(set(vars(estimator)) - set(vars(rebuilt)))
        raise AssertionError(
            f"{name} needs state beyond its params and public fitted attributes ending in "
            "'_':\n  "
            + "\n  ".join(failures)
            + f"\nattributes not copied: {', '.join(not_copied) or '(none)'}"
        )
    if raised_on_both and not compared:
        raise AssertionError(_nothing_compared(name, raised_on_both))


def _is_public_fitted(key: str) -> bool:
    return not key.startswith("_") and key.endswith("_") and not key.endswith("__")


def _nothing_compared(name: str, raised_on_both: List[str]) -> str:
    """The message for an estimator whose every inference method raised the same error on
    both copies, so nothing was compared and a pass would mean nothing."""
    return (
        f"{name}: no inference method returned a result to compare; each raised the same "
        "error on both copies:\n  "
        + "\n  ".join(raised_on_both)
        + "\nPass `extra_calls` for methods that take other arguments, e.g. "
        "{'predict': lambda e, X, y: e.predict(X, y)}."
    )


def _assert_same_result(got: Any, expected: Any) -> None:
    if isinstance(expected, (tuple, list)):
        assert type(got) is type(expected) and len(got) == len(expected), (
            f"{type(got).__name__} of {len(got)} != "
            f"{type(expected).__name__} of {len(expected)}"
        )
        for g, e in zip(got, expected):
            _assert_same_result(g, e)
        return
    if sparse.issparse(expected):
        assert sparse.issparse(got), "result isn't sparse"
        got, expected = got.toarray(), expected.toarray()
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.shape == expected.shape, f"shape {got.shape} != {expected.shape}"
    if np.issubdtype(expected.dtype, np.inexact):
        np.testing.assert_allclose(
            got, expected, rtol=1e-12, atol=_rounding_atol(expected), equal_nan=True
        )
    else:
        np.testing.assert_array_equal(got, expected)


def _rounding_atol(expected: np.ndarray, rtol: float = 1e-12) -> float:
    """An absolute tolerance of `rtol` times the array's largest finite magnitude. Rounding
    error scales with the values a result is computed from, not with each element: an element
    near zero after cancellation can differ by a few ulp of the array's scale (e.g. a BLAS
    product summed in another order for another memory layout, which a loaded array can have).
    """
    finite = np.abs(expected[np.isfinite(expected)])
    return float(rtol * finite.max()) if finite.size else 0.0


def make_check_data(estimator: BaseEstimator) -> Tuple[Any, Any]:
    """The data the checks fit `estimator` on, as ``(X, y)``.

    The data of scikit-learn's ``check_estimators_pickle`` (30 samples, 3 features), adjusted
    to the estimator's tags as the checks adjust it. Use it to fit a model the estimator takes
    as a param, so that model sees data of the same shape::

        X, y = make_check_data(HotellingT2(model=PCA(2)))
        check_estimator(HotellingT2(model=PCA(2).fit(X)))

    Parameters
    ----------
    estimator : estimator object
        The estimator to be checked; only its tags are read.

    Returns
    -------
    X : ndarray
        The samples.
    y : ndarray
        The targets.
    """
    X, y = make_blobs(
        n_samples=30,
        centers=[[0, 0, 0], [1, 1, 1]],
        random_state=0,
        n_features=2,
        cluster_std=0.1,
    )
    X = _enforce_estimator_tags_X(estimator, X, kernel=rbf_kernel)
    if get_tags(estimator).input_tags.allow_nan:
        # set randomly 10 elements to np.nan
        rng = np.random.RandomState(42)
        mask = rng.choice(X.size, 10, replace=False)
        X.reshape(-1)[mask] = np.nan
    return X, _enforce_estimator_tags_y(estimator, y)


def _fit_on_check_data(
    name: str, estimator_orig: BaseEstimator
) -> Tuple[BaseEstimator, Any, Any]:
    """A fitted clone of `estimator_orig` and the data it was fitted on: the data and steps of
    scikit-learn's check_estimators_pickle, so a check built on them differs from it only in
    what it does with the fitted estimator, and in keeping the fitted estimators its params
    hold (`_clone_keeping_fitted`)."""
    if not get_tags(estimator_orig).input_tags.two_d_array:
        raise SkipTest(f"{name} doesn't take 2D arrays (input_tags.two_d_array=False)")

    X, y = make_check_data(estimator_orig)
    estimator = _clone_keeping_fitted(estimator_orig)
    set_random_state(estimator)
    estimator.fit(X, y)
    return estimator, X, y


def _clone_keeping_fitted(estimator: Any, *, safe: bool = True) -> Any:
    """scikit-learn's ``clone``, except that a param that is a fitted estimator, at any depth,
    is deep-copied instead of cloned.

    The estimator itself is still returned unfitted. But an estimator that takes a prefitted
    model as a param (an outlier detector wrapping a fitted PCA, a selector wrapping a fitted
    PLS) keeps that model fitted, so it can be fitted and checked; ``clone`` unfits it, so
    scikit-learn's checks can't test such estimators. Every other value is cloned as ``clone``
    clones it, and an estimator's own ``__sklearn_clone__`` (e.g. ``FrozenEstimator``'s) is
    respected. Params are deep-copied, never shared, so fitting the clone can't change the
    original's.
    """
    if not safe and _is_fitted_estimator(estimator):
        return copy.deepcopy(estimator)
    estimator_type = type(estimator)
    if estimator_type is dict:
        return {k: _clone_keeping_fitted(v, safe=safe) for k, v in estimator.items()}
    if estimator_type in (list, tuple, set, frozenset):
        return estimator_type([_clone_keeping_fitted(e, safe=safe) for e in estimator])
    if isinstance(estimator, type) or not hasattr(estimator, "get_params"):
        # clone raises the error scikit-learn gives for an object it can't clone.
        return copy.deepcopy(estimator) if not safe else clone(estimator)
    if _has_own_clone(estimator):
        return estimator.__sklearn_clone__()

    params = estimator.get_params(deep=False)
    new_params = {
        name: _clone_keeping_fitted(param, safe=False) for name, param in params.items()
    }
    new_object = type(estimator)(**new_params)
    try:
        new_object._metadata_request = copy.deepcopy(estimator._metadata_request)
    except AttributeError:
        pass
    # The sanity check of scikit-learn's clone: __init__ must store params as given.
    params_set = new_object.get_params(deep=False)
    for name, param in new_params.items():
        if param is not params_set[name]:
            raise RuntimeError(
                f"Cannot clone object {estimator!r}, as the constructor either does not set "
                f"or modifies parameter {name}"
            )
    # As scikit-learn's clone: keep what set_output configured.
    if hasattr(estimator, "_sklearn_output_config"):
        new_object._sklearn_output_config = copy.deepcopy(
            estimator._sklearn_output_config
        )
    return new_object


def _is_fitted_estimator(value: Any) -> bool:
    # A stateless estimator (requires_fit=False) counts as fitted, so it's deep-copied rather
    # than cloned: the two give the same estimator.
    if isinstance(value, type) or not hasattr(value, "get_params"):
        return False
    try:
        check_is_fitted(value)
    except Exception:
        # NotFittedError, or any error from an estimator's own __sklearn_is_fitted__ (one
        # reading a fitted attribute before fit raises AttributeError): not fitted, so it's
        # cloned, as scikit-learn's clone would.
        return False
    return True


def _has_own_clone(estimator: Any) -> bool:
    """Whether `estimator` overrides ``__sklearn_clone__``, as ``FrozenEstimator`` does. The
    default one clones params with scikit-learn's ``clone``, which unfits them."""
    own = getattr(type(estimator), "__sklearn_clone__", None)
    return own is not None and own is not getattr(
        BaseEstimator, "__sklearn_clone__", None
    )


# ==== copied from sklearn/utils/_testing.py (scikit-learn afe5bcd80) ====
# sklearn.utils.estimator_checks only re-imports it, so it's private too.


def set_random_state(estimator: Any, random_state: Any = 0) -> None:
    """Set random state of an estimator if it has the `random_state` param."""
    if "random_state" in estimator.get_params():
        estimator.set_params(random_state=random_state)


# ==== copied from sklearn/utils/estimator_checks.py (scikit-learn afe5bcd80) ====
# Private there, and their shape has changed across the scikit-learn versions openmodels
# supports, so they're copied rather than imported.


def _is_pairwise_metric(estimator: Any) -> bool:
    metric = getattr(estimator, "metric", None)
    return bool(metric == "precomputed")


def _enforce_estimator_tags_y(estimator: Any, y: np.ndarray) -> np.ndarray:
    # Estimators with a `requires_positive_y` tag only accept strictly positive
    # data
    tags = get_tags(estimator)
    if tags.target_tags.positive_only:
        # Create strictly positive y. The minimal increment above 0 is 1, as
        # y could be of integer dtype.
        y += 1 + abs(y.min())
    if (
        tags.classifier_tags is not None
        and not tags.classifier_tags.multi_class
        and y.size > 0
    ):
        y = np.where(y == y.min(), y, y.min() + 1)
    # Estimators in mono_output_task_error raise ValueError if y is of 1-D
    # Convert into a 2-D y for those estimators.
    if tags.target_tags.multi_output and not tags.target_tags.single_output:
        return np.reshape(y, (-1, 1))
    return y


def _enforce_estimator_tags_X(
    estimator: Any,
    X: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    kernel: Any = linear_kernel,
) -> Any:
    # Estimators with `1darray` in `X_types` tag only accept
    # X of shape (`n_samples`,)
    if get_tags(estimator).input_tags.one_d_array:
        X = X[:, 0]
        if X_test is not None:
            X_test = X_test[:, 0]  # pragma: no cover
    # Estimators with a `requires_positive_X` tag only accept
    # strictly positive data
    if get_tags(estimator).input_tags.positive_only:
        X = X - X.min()
        if X_test is not None:
            X_test = X_test - X_test.min()  # pragma: no cover
    if get_tags(estimator).input_tags.categorical:
        dtype = np.float64 if get_tags(estimator).input_tags.allow_nan else np.int32
        X = np.round((X - X.min())).astype(dtype)
        if X_test is not None:
            X_test = np.round((X_test - X_test.min())).astype(dtype)  # pragma: no cover

    if estimator.__class__.__name__ == "SkewedChi2Sampler":
        # SkewedChi2Sampler requires X > -skewdness in transform
        X = X - X.min()
        if X_test is not None:
            X_test = X_test - X_test.min()  # pragma: no cover

    X_res = X

    # Pairwise estimators only accept
    # X of shape (`n_samples`, `n_samples`)
    if _is_pairwise_metric(estimator):
        X_res = pairwise_distances(X, metric="euclidean")
        if X_test is not None:
            X_test = pairwise_distances(
                X_test, X, metric="euclidean"
            )  # pragma: no cover
    elif get_tags(estimator).input_tags.pairwise:
        X_res = kernel(X, X)
        if X_test is not None:
            X_test = kernel(X_test, X)  # pragma: no cover
    if X_test is not None:
        return X_res, X_test
    return X_res
