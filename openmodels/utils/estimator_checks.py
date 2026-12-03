"""
Checks that an estimator works with openmodels, laid out like scikit-learn's
``sklearn.utils.estimator_checks``. Each check has scikit-learn's signature,
``check_x(name, estimator_orig, **options)``: it makes its own data, adjusts it to the
estimator's tags, then clones and fits the estimator, so it runs unchanged in a test suite that
already uses scikit-learn's checks::

    from openmodels.utils.estimator_checks import check_estimators_openmodels

    def test_openmodels(estimator):
        check_estimators_openmodels(type(estimator).__name__, estimator)

- ``check_estimators_openmodels``: the fitted estimator survives an openmodels save and load.
- ``check_inference_state_is_public``: inference needs only params and public fitted attributes
  ending in ``_``, the convention openmodels relies on. It involves no openmodels code, and
  explains the most common reason the first check fails.
- ``check_inference_methods_known``: every public method is either compared by the checks above
  or declared not to be inference, so a package's own inference method can't go untested.

The checks that call inference methods take ``extra_calls``, ``{method: call(estimator, X, y)}``,
for methods they don't call by default or that take other arguments.

A check that can't run for an estimator (e.g. one that doesn't take 2D arrays) raises
``unittest.SkipTest``, which pytest reports as skipped.
"""

import copy
import inspect
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from unittest import SkipTest

from sklearn.base import BaseEstimator
from sklearn.utils import get_tags

from ..core import SerializationManager
from ..serializers.sklearn.sklearn_serializer import SklearnSerializer
from ._inference import INFERENCE_CALLS, NOT_INFERENCE, _check_method, _has_method
from ._public_state import (
    Call,
    _fit_on_check_data,
    _nothing_compared,
    check_inference_state_is_public,
)

__all__ = [
    "check_estimators_openmodels",
    "check_inference_methods_known",
    "check_inference_state_is_public",
]


def check_estimators_openmodels(
    name: str,
    estimator_orig: BaseEstimator,
    format_name: str = "json",
    custom_estimators: Any = None,
    *,
    extra_calls: Optional[Mapping[str, Call]] = None,
) -> None:
    """Test that a fitted estimator survives an openmodels save and load.

    Modelled on scikit-learn's ``check_estimators_pickle``, with the same data and steps, so
    when that check passes and this one fails, the difference is the serialization. The loaded
    model must give the same result as the original for every inference method the original
    has (``predict``, ``transform``, ``predict_proba``, ``score_samples``,
    ``inverse_transform``, ...).

    Parameters
    ----------
    name : str
        Name of the estimator, used in messages.
    estimator_orig : estimator object
        Unfitted estimator instance; a clone of it is fitted.
    format_name : str, default="json"
        The openmodels format to save and load with.
    custom_estimators : callable, list, tuple or dict, default=None
        Passed to ``SklearnSerializer(custom_estimators=...)``. By default, the classes of the
        fitted estimator and of every estimator found in its params and fitted attributes,
        skipping scikit-learn's, which openmodels supports already.
    extra_calls : dict of str to callable, default=None
        Inference methods to compare besides openmodels' list (``INFERENCE_CALLS``), as
        ``{method: call(estimator, X, y)}``. A listed method's entry replaces how it's called,
        e.g. ``{"predict": lambda e, X, y: e.predict(X, y)}``.

    Raises
    ------
    AssertionError
        If the fitted estimator can't be saved or loaded, or the loaded model differs. The
        message names the cause: the param or attribute and the type openmodels has no
        handler for, or the attributes the original has and the loaded model lacks
        (openmodels saves params and public attributes ending in ``_``). Also if the
        estimator has inference methods but none returned a result to compare.
    SkipTest
        If the estimator doesn't take 2D arrays (``input_tags.two_d_array=False``).
    """
    estimator, X, y = _fit_on_check_data(name, estimator_orig)

    if custom_estimators is None:
        custom_estimators = _custom_estimators(estimator)
    manager = SerializationManager(
        SklearnSerializer(custom_estimators=custom_estimators)
    )
    try:
        saved = manager.serialize(estimator, format_name=format_name)
    except Exception as e:
        raise AssertionError(
            f"{name} can't be saved with openmodels ({format_name}): "
            f"{type(e).__name__}: {e}"
        ) from e
    try:
        loaded = manager.deserialize(saved, format_name=format_name)
    except Exception as e:
        raise AssertionError(
            f"{name} can't be loaded with openmodels ({format_name}): "
            f"{type(e).__name__}: {e}"
        ) from e

    data = SimpleNamespace(X=X, y=y)
    calls = {**INFERENCE_CALLS, **_as_data_calls(extra_calls)}
    failures: List[str] = []
    raised_on_both: List[str] = []
    compared = 0
    for method, call in calls.items():
        # A fresh pair per method: a method that changes state (seeded sampling, or caching
        # missing private state) must not affect the next one.
        try:
            if _check_method(
                call, method, copy.deepcopy(estimator), copy.deepcopy(loaded), data
            ):
                compared += 1
            elif _has_method(estimator, method):
                raised_on_both.append(_error_of(call, estimator, data, method))
        except AssertionError as e:
            failures.append(f"{method}: {str(e).strip()[:300]}")
        except Exception as e:
            failures.append(f"{method}: {type(e).__name__}: {str(e)[:300]}")

    if failures:
        message = (
            f"{name} differs after an openmodels round trip ({format_name}):\n  "
            + "\n  ".join(failures)
        )
        missing = sorted(set(vars(estimator)) - set(vars(loaded)))
        if missing:
            message += (
                "\nattributes not saved (openmodels saves params and public attributes "
                f"ending in '_'): {', '.join(missing)}"
            )
        raise AssertionError(message)
    if raised_on_both and not compared:
        raise AssertionError(_nothing_compared(name, raised_on_both))


def check_inference_methods_known(
    name: str,
    estimator_orig: BaseEstimator,
    *,
    extra_calls: Optional[Mapping[str, Call]] = None,
    not_inference: Iterable[str] = (),
) -> None:
    """Test that every public method is compared or declared not to be inference.

    ``check_estimators_openmodels`` compares the inference methods it knows (openmodels'
    ``INFERENCE_CALLS`` plus ``extra_calls``). A method of the package's own that isn't among
    them is never called, so state only it needs could go unsaved unnoticed. This check lists
    such methods, so each is either passed in ``extra_calls`` (to the other checks too) or
    declared in ``not_inference`` (training, configuration, ...). openmodels' own list of
    non-inference methods (``NOT_INFERENCE``: ``fit``, ``get_params``, ``set_output``, ...)
    counts already.

    Parameters
    ----------
    name : str
        Name of the estimator, used in messages.
    estimator_orig : estimator object
        Estimator instance; only its class is inspected.
    extra_calls : dict of str to callable, default=None
        The same ``extra_calls`` passed to the other checks.
    not_inference : iterable of str, default=()
        Public methods that aren't inference: they train, configure, or don't read the fitted
        state.

    Raises
    ------
    AssertionError
        If a public method is neither known inference nor declared not inference.
    SkipTest
        If the estimator doesn't take 2D arrays (``input_tags.two_d_array=False``), as the
        other checks skip it.
    """
    if not get_tags(estimator_orig).input_tags.two_d_array:
        raise SkipTest(f"{name} doesn't take 2D arrays (input_tags.two_d_array=False)")
    known = (
        set(INFERENCE_CALLS)
        | set(NOT_INFERENCE)
        | set(extra_calls or {})
        | set(not_inference)
    )
    cls = type(estimator_orig)
    unknown = sorted(
        method
        for method in dir(cls)
        if not method.startswith("_")
        and method not in known
        and not isinstance(inspect.getattr_static(cls, method), property)
        and callable(getattr(cls, method, None))
    )
    assert not unknown, (
        f"{name} has public methods the checks don't call: {', '.join(unknown)}. Pass the "
        "inference ones in `extra_calls`, e.g. "
        f"{{'{unknown[0]}': lambda e, X, y: e.{unknown[0]}(X)}}, and list the others in "
        "`not_inference`."
    )


def _as_data_calls(extra_calls: Optional[Mapping[str, Call]]) -> Dict[str, Any]:
    """`extra_calls` (call(estimator, X, y)) in INFERENCE_CALLS' form, call(estimator, data)."""
    return {
        method: (lambda e, d, call=call: call(e, d.X, d.y))
        for method, call in (extra_calls or {}).items()
    }


def _error_of(call: Any, estimator: Any, data: SimpleNamespace, method: str) -> str:
    """The error `method` raised (on both copies), for the "nothing compared" message."""
    try:
        call(copy.deepcopy(estimator), data)
    except Exception as e:
        return f"{method}: {type(e).__name__}: {str(e)[:200]}"
    return (
        f"{method}: raised on both copies"  # pragma: no cover (it raised just before)
    )


def _custom_estimators(estimator: BaseEstimator) -> List[Tuple[str, type]]:
    """(name, class) pairs for the classes of `estimator` and of every estimator reachable from
    it through params and fitted attributes (and the lists, tuples and dicts they hold),
    skipping scikit-learn's own."""
    classes: Dict[type, None] = {}  # ordered set
    seen: Set[int] = set()

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, BaseEstimator):
            cls = type(value)
            if cls.__module__.split(".")[0] != "sklearn":
                classes[cls] = None
            for item in vars(value).values():  # params and fitted attributes
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(estimator)
    return [(cls.__name__, cls) for cls in classes]
