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

Unlike scikit-learn's ``clone``, the checks' clone keeps fitted the estimators an estimator holds
as params, so an estimator that takes a prefitted model can be checked. Fit that model on
``make_check_data(estimator)``, the data the checks use::

    X, y = make_check_data(HotellingT2(model=PCA(2)))
    check_estimators_openmodels("HotellingT2", HotellingT2(model=PCA(2).fit(X)))

A check that can't run for an estimator (e.g. one that doesn't take 2D arrays) raises
``unittest.SkipTest``, which pytest reports as skipped.

To run them all, as with scikit-learn's ``check_estimator`` / ``parametrize_with_checks``::

    from openmodels.utils import estimator_checks as om

    om.check_estimator(MyEstimator())

    @om.parametrize_with_checks([MyEstimator(), MyOtherEstimator()])
    def test_openmodels(estimator, check):
        check(estimator)

Both are built on ``estimator_checks_generator``, which yields the checks in order: the
convention checks, which need no openmodels code and explain round-trip failures, then the
round trip in each format.
"""

import copy
import inspect
import warnings
from functools import partial, wraps
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from unittest import SkipTest

from sklearn.base import BaseEstimator
from sklearn.exceptions import EstimatorCheckFailedWarning, SkipTestWarning
from sklearn.utils import get_tags

from ..core import SerializationManager
from ..format_registry import FormatRegistry
from ..serializers.sklearn._attributes import (
    GENERIC_PRIVATE_ATTRIBUTES,
    attribute_exceptions,
    restored_on_load,
)
from ..serializers.sklearn.sklearn_serializer import SklearnSerializer
from ._inference import INFERENCE_CALLS, NOT_INFERENCE, _check_method, _has_method
from ._testing import _get_check_estimator_ids
from ._public_state import (
    Call,
    _fit_on_check_data,
    _nothing_compared,
    check_inference_state_is_public,
    make_check_data,
)

__all__ = [
    "check_estimator",
    "check_estimators_openmodels",
    "check_inference_methods_known",
    "check_inference_state_is_public",
    "estimator_checks_generator",
    "make_check_data",
    "parametrize_with_checks",
]

# extra_calls / not_inference for one estimator, or (parametrize_with_checks, several
# estimators) a function of the estimator returning them.
ExtraCalls = Optional[Mapping[str, Call]]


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
        Unfitted estimator instance; a clone of it is fitted. A fitted estimator it holds as
        a param is kept fitted (fit it on ``make_check_data``).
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
        missing = _missing_attributes(estimator, loaded)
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


def _missing_attributes(original: Any, loaded: Any, prefix: str = "") -> List[str]:
    """Attributes `original` has and `loaded` lacks, also in the estimators it holds (params
    and fitted attributes, and the lists and tuples they're in), named by their path, e.g.
    ``model._scale`` or ``steps[0][1]._scale``: a fitted model passed as a param loses its
    private state too."""
    missing = [prefix + key for key in sorted(set(vars(original)) - set(vars(loaded)))]
    for key, value in vars(original).items():
        if key in vars(loaded):
            for path, inner, inner_loaded in _estimator_pairs(
                value, vars(loaded)[key], prefix + key
            ):
                missing += _missing_attributes(inner, inner_loaded, path + ".")
    return missing


def _estimator_pairs(
    value: Any, loaded: Any, path: str
) -> Iterator[Tuple[str, Any, Any]]:
    """The estimators in `value` with their counterparts in `loaded`, and their paths."""
    if isinstance(value, BaseEstimator) and isinstance(loaded, BaseEstimator):
        yield path, value, loaded
    elif (
        isinstance(value, (list, tuple))
        and isinstance(loaded, (list, tuple))
        and len(value) == len(loaded)
    ):
        for i, (item, item_loaded) in enumerate(zip(value, loaded)):
            yield from _estimator_pairs(item, item_loaded, f"{path}[{i}]")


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


# ==== running the checks, as scikit-learn's check_estimator / parametrize_with_checks ====


def _installed_formats() -> List[str]:
    """Registered formats whose dependencies are installed (msgpack and PyYAML are optional)."""
    formats = []
    for format_name in sorted(FormatRegistry._converters):
        try:
            FormatRegistry.get_converter(format_name).serialize_to_format({})
        except ImportError:
            continue
        formats.append(format_name)
    return formats


def _openmodels_allowed_private(cls: type) -> List[str]:
    """Private state openmodels saves or rebuilds on load for `cls`, so the convention check
    doesn't report what openmodels handles: scikit-learn's own estimators (and subclasses)
    keep some private state on purpose."""
    return (
        attribute_exceptions(cls) + GENERIC_PRIVATE_ATTRIBUTES + restored_on_load(cls)
    )


def _yield_all_checks(
    estimator: BaseEstimator,
    *,
    formats: Sequence[str],
    custom_estimators: Any,
    extra_calls: ExtraCalls,
    not_inference: Iterable[str],
) -> Iterator[Callable]:
    """The checks for `estimator`, each taking (name, estimator) once given its options: the
    convention checks first, as their failures explain the round trip's."""
    name = type(estimator).__name__
    tags = get_tags(estimator)
    if not tags.input_tags.two_d_array:
        warnings.warn(
            f"Can't test estimator {name} which requires input of type "
            f"{tags.input_tags}",
            SkipTestWarning,
        )
        return
    if getattr(tags, "_skip_test", False):
        warnings.warn(
            f"Explicit SKIP via _skip_test tag for estimator {name}.", SkipTestWarning
        )
        return

    yield partial(
        check_inference_methods_known,
        extra_calls=extra_calls,
        not_inference=list(not_inference),
    )
    yield partial(
        check_inference_state_is_public,
        extra_calls=extra_calls,
        allowed_private=_openmodels_allowed_private(type(estimator)),
    )
    for format_name in formats:
        options: Dict[str, Any] = {
            "format_name": format_name,
            "extra_calls": extra_calls,
        }
        if custom_estimators is not None:
            options["custom_estimators"] = custom_estimators
        yield partial(check_estimators_openmodels, **options)


def estimator_checks_generator(
    estimator: BaseEstimator,
    *,
    expected_failed_checks: Optional[Dict[str, str]] = None,
    mark: Literal["xfail", "skip", None] = None,
    xfail_strict: Optional[bool] = None,
    formats: Optional[Sequence[str]] = None,
    custom_estimators: Any = None,
    extra_calls: ExtraCalls = None,
    not_inference: Iterable[str] = (),
) -> Iterator[Any]:
    """Iteratively yield all openmodels check callables for an estimator.

    As scikit-learn's ``estimator_checks_generator``, with the same parameters, plus the
    checks' own options. Used by ``check_estimator`` and ``parametrize_with_checks``.

    Parameters
    ----------
    estimator : estimator object
        Estimator instance for which to generate checks.
    expected_failed_checks : dict[str, str], default=None
        ``{check_name: reason}`` for checks that are expected to fail. A check name covers
        every format, e.g. ``"check_estimators_openmodels"``.
    mark : {"xfail", "skip"} or None, default=None
        Whether to mark the checks that are expected to fail as xfail (``pytest.mark.xfail``)
        or skip. Marking a check as "skip" wraps it in a function that raises
        ``unittest.SkipTest``.
    xfail_strict : bool, default=None
        With ``mark="xfail"``: whether a check expected to fail that passes fails the test
        (strict). None keeps pytest's configured default.
    formats : sequence of str, default=None
        Formats to run ``check_estimators_openmodels`` in. By default, every registered
        format whose dependencies are installed.
    custom_estimators : callable, list, tuple or dict, default=None
        Passed to ``check_estimators_openmodels``. By default, it finds the classes itself.
    extra_calls : dict of str to callable, default=None
        Passed to the checks that call inference methods, and to
        ``check_inference_methods_known``.
    not_inference : iterable of str, default=()
        Passed to ``check_inference_methods_known``.

    Yields
    ------
    (estimator, check) tuples, or ``pytest.param`` for checks marked xfail.
    """
    pytest: Any = None
    if mark == "xfail":
        import pytest

    name = type(estimator).__name__
    for check in _yield_all_checks(
        estimator,
        formats=_installed_formats() if formats is None else formats,
        custom_estimators=custom_estimators,
        extra_calls=extra_calls,
        not_inference=not_inference,
    ):
        yield _maybe_mark(
            estimator,
            partial(check, name),
            expected_failed_checks=expected_failed_checks,
            mark=mark,
            pytest=pytest,
            xfail_strict=xfail_strict,
        )


def check_estimator(
    estimator: BaseEstimator,
    *,
    expected_failed_checks: Optional[Dict[str, str]] = None,
    on_skip: Optional[Literal["warn"]] = "warn",
    on_fail: Optional[Literal["raise", "warn"]] = "raise",
    callback: Optional[Callable] = None,
    formats: Optional[Sequence[str]] = None,
    custom_estimators: Any = None,
    extra_calls: ExtraCalls = None,
    not_inference: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Check that an estimator works with openmodels.

    As scikit-learn's ``check_estimator``: same parameters, behavior and results, running
    openmodels' checks (``check_inference_methods_known``,
    ``check_inference_state_is_public``, then ``check_estimators_openmodels`` in each
    format). With the default ``on_fail="raise"``, the first failing check raises; the
    convention checks run first, so that's the cause of a round-trip failure rather than its
    symptom. With ``on_fail=None``, every check runs and the results say which failed.

    Parameters
    ----------
    estimator : estimator object
        Estimator instance to check.
    expected_failed_checks : dict, default=None
        ``{check_name: reason}`` for checks that are expected to fail.
    on_skip : "warn" or None, default="warn"
        "warn" warns (``SkipTestWarning``) when a check is skipped; None doesn't.
    on_fail : {"raise", "warn"} or None, default="raise"
        "raise" raises the first unexpected failure; "warn" warns
        (``EstimatorCheckFailedWarning``) and continues; None continues silently.
    callback : callable, default=None
        Called with each check's result (the keys of the dicts returned). Can't be combined
        with ``on_fail="raise"``.
    formats, custom_estimators, extra_calls, not_inference
        See ``estimator_checks_generator``.

    Returns
    -------
    test_results : list of dict
        One per check: ``estimator``, ``check_name``, ``exception``, ``status`` (one of
        "xfail", "failed", "skipped", "passed"), ``expected_to_fail``,
        ``expected_to_fail_reason``.
    """
    if isinstance(estimator, type):
        raise TypeError("Pass an estimator instance, not a class.")
    if on_fail == "raise" and callback is not None:
        raise ValueError("callback cannot be provided together with on_fail='raise'")

    name = type(estimator).__name__
    test_results = []
    for estimator, check in estimator_checks_generator(
        estimator,
        expected_failed_checks=expected_failed_checks,
        # Not marking checks to be skipped here: they run, and an expected failure is
        # reported as xfail.
        mark=None,
        formats=formats,
        custom_estimators=custom_estimators,
        extra_calls=extra_calls,
        not_inference=not_inference,
    ):
        test_can_fail, reason = _should_be_skipped_or_marked(
            estimator, check, expected_failed_checks
        )
        exception: Optional[BaseException] = None
        try:
            check(estimator)
        except SkipTest as e:
            exception, status = e, "skipped"
            if on_skip == "warn":
                warnings.warn(
                    f"Skipping check {_check_name(check)} for {name} because it raised "
                    f"{type(e).__name__}: {e}",
                    SkipTestWarning,
                )
        except Exception as e:
            if on_fail == "raise" and not test_can_fail:
                raise
            exception, status = e, ("xfail" if test_can_fail else "failed")
        else:
            status = "passed"

        check_result = {
            "estimator": estimator,
            "check_name": _check_name(check),
            "exception": exception,
            "status": status,
            "expected_to_fail": test_can_fail,
            "expected_to_fail_reason": reason,
        }
        if status == "failed" and on_fail == "warn":
            warnings.warn(EstimatorCheckFailedWarning(**check_result))
        test_results.append(check_result)
        if callback:
            callback(**check_result)
    return test_results


def parametrize_with_checks(
    estimators: Sequence[BaseEstimator],
    *,
    expected_failed_checks: Optional[Callable[[Any], Dict[str, str]]] = None,
    xfail_strict: Optional[bool] = None,
    formats: Optional[Sequence[str]] = None,
    custom_estimators: Any = None,
    extra_calls: Union[ExtraCalls, Callable[[Any], ExtraCalls]] = None,
    not_inference: Union[Iterable[str], Callable[[Any], Iterable[str]]] = (),
) -> Any:
    """Pytest decorator that runs openmodels' checks on each estimator, one test per check.

    As scikit-learn's ``parametrize_with_checks``: same parameters and the same
    ``"estimator, check"`` arguments, so the test body is ``check(estimator)`` for both::

        from openmodels.utils import estimator_checks as om

        @om.parametrize_with_checks([MyEstimator()])
        def test_openmodels(estimator, check):
            check(estimator)

    Parameters
    ----------
    estimators : list of estimators
        Estimator instances to generate checks for.
    expected_failed_checks : callable, default=None
        Called with each estimator, returning ``{check_name: reason}`` for its checks that are
        expected to fail, which are marked xfail.
    xfail_strict : bool, default=None
        Whether a check expected to fail that passes fails the test. None keeps pytest's
        configured default.
    formats, custom_estimators
        See ``estimator_checks_generator``.
    extra_calls, not_inference
        As in ``estimator_checks_generator``, or a callable returning them for each
        estimator.
    """
    import pytest

    if any(isinstance(est, type) for est in estimators):
        raise TypeError("Pass estimator instances, not classes.")

    def per_estimator(value: Any, estimator: Any) -> Any:
        return value(estimator) if callable(value) else value

    def checks() -> Iterator[Any]:
        for estimator in estimators:
            yield from estimator_checks_generator(
                estimator,
                expected_failed_checks=(
                    expected_failed_checks(estimator)
                    if callable(expected_failed_checks)
                    else None
                ),
                mark="xfail",
                xfail_strict=xfail_strict,
                formats=formats,
                custom_estimators=custom_estimators,
                extra_calls=per_estimator(extra_calls, estimator),
                not_inference=per_estimator(not_inference, estimator),
            )

    return pytest.mark.parametrize(
        "estimator, check", list(checks()), ids=_get_check_ids
    )


def _get_check_ids(obj: Any) -> Optional[str]:
    """pytest ids: scikit-learn's, except that a check shows only its format, so ids stay
    short and the same on every run (other options can hold functions, whose repr has an
    address)."""
    if isinstance(obj, partial):
        format_name = obj.keywords.get("format_name")
        suffix = f"(format_name={format_name})" if format_name else ""
        return f"{obj.func.__name__}{suffix}"
    return _get_check_estimator_ids(obj)


# ==== copied from sklearn/utils/estimator_checks.py (scikit-learn afe5bcd80) ====


def _check_name(check: Any) -> str:
    if hasattr(check, "__wrapped__"):
        return _check_name(check.__wrapped__)
    return check.func.__name__ if isinstance(check, partial) else check.__name__


def _maybe_mark(
    estimator: Any,
    check: Any,
    expected_failed_checks: Optional[Dict[str, str]] = None,
    mark: Literal["xfail", "skip", None] = None,
    pytest: Any = None,
    xfail_strict: Optional[bool] = None,
) -> Any:
    """Mark the test as xfail or skip if needed."""
    should_be_marked, reason = _should_be_skipped_or_marked(
        estimator, check, expected_failed_checks
    )
    if not should_be_marked or mark is None:
        return estimator, check

    estimator_name = estimator.__class__.__name__
    if mark == "xfail":
        assert pytest is not None, "pytest must be passed when mark='xfail'"
        # With xfail_strict=None we want the value from the pytest config to
        # take precedence and that means not passing strict to the xfail
        # mark at all.
        if xfail_strict is None:
            xfail = pytest.mark.xfail(reason=reason)
        else:
            xfail = pytest.mark.xfail(reason=reason, strict=xfail_strict)
        return pytest.param(estimator, check, marks=xfail)
    else:

        @wraps(check)
        def wrapped(*args: Any, **kwargs: Any) -> None:
            raise SkipTest(
                f"Skipping {_check_name(check)} for {estimator_name}: {reason}"
            )

        return estimator, wrapped


def _should_be_skipped_or_marked(
    estimator: Any, check: Any, expected_failed_checks: Optional[Dict[str, str]] = None
) -> Tuple[bool, str]:
    """Check whether a check should be skipped or marked as xfail."""

    expected_failed_checks = expected_failed_checks or {}

    check_name = _check_name(check)
    if check_name in expected_failed_checks:
        return True, expected_failed_checks[check_name]

    return False, "Check is not expected to fail"
