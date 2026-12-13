"""
Tests for openmodels.utils.estimator_checks, the checks package authors run on their own
estimators (backlog 1.5).

- Every scikit-learn estimator openmodels supports passes every check, run through
  om.parametrize_with_checks as a package author would.
- Small third-party-style estimators that break the contract fail, with the cause named: state
  inference needs that isn't a param or a public `*_` attribute, a value openmodels has no
  handler for, or a public method the checks don't call.
- The runner (estimator_checks_generator, check_estimator, parametrize_with_checks) behaves as
  scikit-learn's.
"""

import ast
import inspect
import warnings
from functools import partial
from unittest import SkipTest

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.exceptions import EstimatorCheckFailedWarning, SkipTestWarning
from sklearn.feature_selection import SelectFromModel
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.utils.discovery import all_estimators
from sklearn.utils.validation import check_is_fitted

import openmodels.utils._inference as _inference_module
import openmodels.utils._public_state as public_state_module
from openmodels.format_registry import FormatRegistry
from openmodels.serializers.sklearn._attributes import RESTORED_ON_LOAD
from openmodels.serializers.sklearn.sklearn_serializer import NOT_SUPPORTED_ESTIMATORS
from openmodels.utils import estimator_checks as om
from openmodels.utils.estimator_checks import (
    _get_check_ids,
    _installed_formats,
    _openmodels_allowed_private,
    check_estimators_openmodels,
    check_inference_methods_known,
    check_inference_state_is_public,
    make_check_data,
)
from openmodels.utils._public_state import _clone_keeping_fitted
from test._estimator_construction import NOT_CHECKED, construct

pytestmark = pytest.mark.filterwarnings("ignore")

FORMATS = sorted(FormatRegistry._converters)

SKLEARN_ESTIMATORS = [
    (name, cls)
    for name, cls in all_estimators()
    if name not in NOT_SUPPORTED_ESTIMATORS and name not in NOT_CHECKED
]

# Estimators that don't take 2D arrays: no checks, as scikit-learn's own checks skip them.
ONE_D_OR_TEXT = {"CountVectorizer", "IsotonicRegression", "TfidfVectorizer"}


# ==== third-party-style estimators ====


class CenterTransformer(TransformerMixin, BaseEstimator):
    """Follows the contract: everything transform needs is a public `*_` array."""

    def fit(self, X, y=None):
        self.mean_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X) - self.mean_


class PrivateScaleTransformer(TransformerMixin, BaseEstimator):
    """Keeps state transform needs in a private attribute, which openmodels doesn't save."""

    def fit(self, X, y=None):
        self.mean_ = np.asarray(X).mean(axis=0)
        self._scale = np.asarray(X).std(axis=0) + 1.0
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean_) / self._scale


class PublicNoSuffixTransformer(TransformerMixin, BaseEstimator):
    """Keeps state transform needs in a public attribute without the trailing `_`, which
    openmodels doesn't save either."""

    def fit(self, X, y=None):
        self.mean_ = np.asarray(X).mean(axis=0)
        self.scale = np.asarray(X).std(axis=0) + 1.0
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean_) / self.scale


class _Helper:
    def __init__(self, offset):
        self.offset = offset


class HelperObjectTransformer(TransformerMixin, BaseEstimator):
    """Stores a helper object of a type openmodels has no handler for. Its state is public,
    so it follows the convention: only the type is missing."""

    def fit(self, X, y=None):
        self.helper_ = _Helper(np.asarray(X).mean(axis=0))
        return self

    def transform(self, X):
        return np.asarray(X) - self.helper_.offset


class WrappingTransformer(TransformerMixin, BaseEstimator):
    """Holds a fitted third-party estimator in a fitted attribute, not in a param."""

    def fit(self, X, y=None):
        self.inner_ = CenterTransformer().fit(X)
        return self

    def transform(self, X):
        return self.inner_.transform(X)


class TextOnlyTransformer(CenterTransformer):
    """Declares that it doesn't take 2D arrays, like scikit-learn's text vectorizers."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags


# ==== scikit-learn's own estimators, as a package author would run the checks ====


@om.parametrize_with_checks([construct(cls) for _, cls in SKLEARN_ESTIMATORS])
def test_sklearn_estimators(estimator, check):
    """Every check passes on every supported estimator, in every installed format. The
    generator gives check_inference_state_is_public the private state openmodels saves or
    rebuilds (ATTRIBUTE_EXCEPTIONS, GENERIC_PRIVATE_ATTRIBUTES, RESTORED_ON_LOAD): a failure
    there is private state openmodels doesn't know about."""
    check(estimator)


# Tagged _skip_test by scikit-learn, so the runner gives them no checks, as scikit-learn's
# does. They work with openmodels' checks, so they're checked directly, not to lose coverage.
SKIP_TEST_TAGGED = {"ClassifierChain", "MultiOutputClassifier"}


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", sorted(SKIP_TEST_TAGGED))
def test_skip_test_tagged_estimators_pass_when_called_directly(name, format_name):
    cls = dict(SKLEARN_ESTIMATORS)[name]
    with pytest.warns(SkipTestWarning, match="_skip_test"):
        assert list(om.estimator_checks_generator(construct(cls))) == []
    check_inference_methods_known(name, construct(cls))
    check_inference_state_is_public(
        name, construct(cls), allowed_private=_openmodels_allowed_private(cls)
    )
    check_estimators_openmodels(name, construct(cls), format_name)


@pytest.mark.parametrize("name", sorted(ONE_D_OR_TEXT))
def test_estimators_without_2d_input_get_no_checks(name):
    estimator = construct(dict(SKLEARN_ESTIMATORS)[name])
    with pytest.warns(SkipTestWarning, match=f"Can't test estimator {name}"):
        assert list(om.estimator_checks_generator(estimator)) == []


# ==== check_estimators_openmodels: third-party-style estimators ====


@pytest.mark.parametrize("format_name", FORMATS)
def test_conforming_estimator_passes(format_name):
    check_estimators_openmodels(
        "CenterTransformer", CenterTransformer(), format_name=format_name
    )


def test_custom_estimator_nested_in_params_is_registered_by_default():
    pipeline = make_pipeline(StandardScaler(), CenterTransformer())
    check_estimators_openmodels("Pipeline", pipeline)


def test_custom_estimator_in_fitted_attribute_is_registered_by_default():
    check_estimators_openmodels("WrappingTransformer", WrappingTransformer())


def test_private_state_is_named():
    with pytest.raises(AssertionError) as excinfo:
        check_estimators_openmodels(
            "PrivateScaleTransformer", PrivateScaleTransformer()
        )
    message = str(excinfo.value)
    assert (
        "PrivateScaleTransformer differs after an openmodels round trip (json)"
        in message
    )
    assert "transform: AttributeError" in message
    assert "attributes not saved" in message and "_scale" in message


def test_public_state_without_suffix_is_named():
    with pytest.raises(AssertionError, match=r"attributes not saved .*: scale$"):
        check_estimators_openmodels(
            "PublicNoSuffixTransformer", PublicNoSuffixTransformer()
        )


def test_unsupported_type_is_named():
    with pytest.raises(
        AssertionError, match=r"can't be saved with openmodels \(json\)"
    ) as excinfo:
        check_estimators_openmodels(
            "HelperObjectTransformer", HelperObjectTransformer()
        )
    message = str(excinfo.value)
    assert "HelperObjectTransformer.helper_" in message
    assert "_Helper" in message


@pytest.mark.parametrize("format_name", FORMATS)
def test_unsupported_type_fails_in_every_format(format_name):
    with pytest.raises(AssertionError, match="helper_"):
        check_estimators_openmodels(
            "HelperObjectTransformer",
            HelperObjectTransformer(),
            format_name=format_name,
        )


def test_custom_estimators_argument_is_used():
    # An explicit value replaces the default, so a class left out of it can't be loaded.
    with pytest.raises(AssertionError, match="can't be loaded .*not registered"):
        check_estimators_openmodels(
            "CenterTransformer",
            CenterTransformer(),
            custom_estimators=[("StandardScaler", StandardScaler)],
        )
    check_estimators_openmodels(
        "CenterTransformer",
        CenterTransformer(),
        custom_estimators=[("CenterTransformer", CenterTransformer)],
    )


# ==== check_inference_state_is_public ====


def test_restored_on_load_entries_are_needed():
    """Each RESTORED_ON_LOAD entry is still needed: without it, the estimator fails."""
    for name, attributes in RESTORED_ON_LOAD.items():
        if name == "SplineTransformer" and not hasattr(
            SplineTransformer().fit([[0.0], [1.0]]), "_unique_knot_mask"
        ):
            continue  # transform reads its _unique_knot_mask from 1.10
        cls = dict(SKLEARN_ESTIMATORS)[name]
        allowed = [a for a in _openmodels_allowed_private(cls) if a not in attributes]
        with pytest.raises(AssertionError, match=attributes[0]):
            check_inference_state_is_public(
                name, construct(cls), allowed_private=allowed
            )


@pytest.mark.parametrize(
    "estimator",
    [CenterTransformer(), WrappingTransformer(), HelperObjectTransformer()],
    ids=type,
)
def test_public_state_passes(estimator):
    # HelperObjectTransformer keeps its state public: its failure in openmodels is a missing
    # handler, not this convention.
    check_inference_state_is_public(type(estimator).__name__, estimator)


def test_fitted_estimators_in_params_count_as_params():
    # Pipeline fits the estimators in its `steps` param, in place.
    pipeline = make_pipeline(StandardScaler(), CenterTransformer())
    check_inference_state_is_public("Pipeline", pipeline)


def test_private_state_fails_naming_it():
    with pytest.raises(AssertionError) as excinfo:
        check_inference_state_is_public(
            "PrivateScaleTransformer", PrivateScaleTransformer()
        )
    message = str(excinfo.value)
    assert "PrivateScaleTransformer needs state beyond its params" in message
    assert "transform: AttributeError" in message
    assert message.endswith("attributes not copied: _scale")


def test_public_state_without_suffix_fails_naming_it():
    with pytest.raises(AssertionError, match="attributes not copied: scale$"):
        check_inference_state_is_public(
            "PublicNoSuffixTransformer", PublicNoSuffixTransformer()
        )


def test_allowed_private_is_copied():
    check_inference_state_is_public(
        "PrivateScaleTransformer",
        PrivateScaleTransformer(),
        allowed_private=["_scale"],
    )


def test_public_state_module_imports_nothing_from_openmodels():
    """The module is meant to be proposed to scikit-learn as is."""
    tree = ast.parse(inspect.getsource(public_state_module))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (
                node.level == 0
            ), f"relative import: from {'.' * node.level}{node.module}"
            assert not (node.module or "").startswith("openmodels"), node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("openmodels"), alias.name


# ==== both checks ====

CHECKS = [
    check_estimators_openmodels,
    check_inference_state_is_public,
    check_inference_methods_known,
]


@pytest.mark.parametrize("check", CHECKS)
def test_estimator_without_2d_input_is_skipped(check):
    with pytest.raises(SkipTest, match="two_d_array=False"):
        check("TextOnlyTransformer", TextOnlyTransformer())


@pytest.mark.parametrize("check", CHECKS)
def test_estimator_is_cloned_not_fitted(check):
    estimator = CenterTransformer()
    check("CenterTransformer", estimator)
    assert not hasattr(estimator, "mean_")


# ==== estimators that take a fitted estimator as a param ====


class PrefitModelTransformer(TransformerMixin, BaseEstimator):
    """Takes an already fitted model as a param, like an outlier detector wrapping a fitted
    PCA: fit refuses an unfitted one, so scikit-learn's clone would make it uncheckable.
    """

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y=None):
        check_is_fitted(self.model)
        self.offset_ = self.model.transform(X).mean(axis=0)
        return self

    def transform(self, X):
        return self.model.transform(X) - self.offset_


def _prefit(model):
    X, y = make_check_data(PrefitModelTransformer())
    return model.fit(X, y)


@pytest.mark.parametrize(
    "model", [StandardScaler(), CenterTransformer()], ids=type
)  # a scikit-learn model, and a third-party one that must be registered
def test_fitted_param_passes_every_check(model):
    results = om.check_estimator(PrefitModelTransformer(model=_prefit(model)))
    assert {r["status"] for r in results} == {"passed"}


@pytest.mark.parametrize("check", CHECKS)
def test_fitted_param_nested_in_a_pipeline(check):
    # The Pipeline is unfitted and cloned; the fitted model two levels down is kept.
    pipeline = make_pipeline(
        StandardScaler(), PrefitModelTransformer(model=_prefit(CenterTransformer()))
    )
    check("Pipeline", pipeline)


def test_scikit_learn_prefit_estimator_passes():
    X, y = make_check_data(SelectFromModel(LinearRegression()))
    selector = SelectFromModel(LinearRegression().fit(X, y), prefit=True)
    results = om.check_estimator(selector)
    assert {r["status"] for r in results} == {"passed"}


@pytest.mark.parametrize("check", CHECKS)
def test_fitted_param_is_copied_not_changed(check):
    model = _prefit(CenterTransformer())
    mean = model.mean_.copy()
    estimator = PrefitModelTransformer(model=model)
    check("PrefitModelTransformer", estimator)
    assert estimator.model is model
    np.testing.assert_array_equal(model.mean_, mean)
    assert not hasattr(estimator, "offset_")


def test_clone_keeping_fitted():
    fitted = _prefit(CenterTransformer())
    frozen = FrozenEstimator(_prefit(StandardScaler()))
    unfitted = CenterTransformer()
    holder = PrefitModelTransformer(model=fitted)
    pipeline = make_pipeline(holder, PrefitModelTransformer(model=frozen))

    clone = _clone_keeping_fitted(pipeline)

    first, second = clone.steps[0][1], clone.steps[1][1]
    # The unfitted estimators holding fitted params are cloned.
    assert clone is not pipeline and first is not holder
    # A fitted param is a deep copy, still fitted.
    assert first.model is not fitted
    np.testing.assert_array_equal(first.model.mean_, fitted.mean_)
    assert second.model is not frozen and second.model.estimator.mean_ is not None
    # An unfitted param is cloned as scikit-learn clones it.
    wrapper = _clone_keeping_fitted(PrefitModelTransformer(model=unfitted))
    assert wrapper.model is not unfitted and not hasattr(wrapper.model, "mean_")
    # As scikit-learn's clone, a fitted estimator itself comes back unfitted.
    assert not hasattr(_clone_keeping_fitted(fitted), "mean_")


def test_clone_keeping_fitted_respects_own_sklearn_clone():
    frozen = FrozenEstimator(_prefit(StandardScaler()))
    assert _clone_keeping_fitted(frozen) is frozen  # as sklearn.base.clone


def test_clone_keeping_fitted_keeps_set_output():
    pipeline = make_pipeline(StandardScaler(), PCA()).set_output(transform="pandas")
    clone = _clone_keeping_fitted(pipeline)
    for (_, step), (_, cloned_step) in zip(pipeline.steps, clone.steps):
        assert cloned_step._sklearn_output_config == step._sklearn_output_config


class ReadsFittedStateInIsFitted(BaseEstimator):
    """Its own __sklearn_is_fitted__ reads a fitted attribute, so it raises before fit."""

    def fit(self, X, y=None):
        self.inner_ = 1
        return self

    def __sklearn_is_fitted__(self):
        return self.inner_ is not None


def test_clone_keeping_fitted_clones_a_param_whose_is_fitted_raises():
    param = ReadsFittedStateInIsFitted()
    clone = _clone_keeping_fitted(PrefitModelTransformer(model=param))
    assert clone.model is not param and not hasattr(clone.model, "inner_")


def test_private_state_of_a_fitted_param_is_named_by_its_path():
    estimator = PrefitModelTransformer(model=_prefit(PrivateScaleTransformer()))
    # Params are copied whole, private state included: only the round trip shows it.
    check_inference_state_is_public("PrefitModelTransformer", estimator)
    with pytest.raises(AssertionError, match=r"attributes not saved .*: model\._scale"):
        check_estimators_openmodels("PrefitModelTransformer", estimator)


def test_clone_keeping_fitted_refuses_what_clone_refuses():
    with pytest.raises(TypeError, match="Cannot clone object"):
        _clone_keeping_fitted(CenterTransformer)
    with pytest.raises(TypeError, match="Cannot clone object"):
        _clone_keeping_fitted(object())


@pytest.mark.parametrize(
    "estimator",
    [StandardScaler(), MultinomialNB(), PrefitModelTransformer()],
    ids=type,  # plain data; positive-only X; a third-party estimator
)
def test_make_check_data_is_what_the_checks_fit_on(estimator, monkeypatch):
    fitted_on = []

    def recording_fit(self, X, y=None):
        fitted_on.append((X, y))
        raise SkipTest("recorded")

    monkeypatch.setattr(type(estimator), "fit", recording_fit)
    with pytest.raises(SkipTest):
        check_inference_state_is_public(type(estimator).__name__, estimator)
    X, y = make_check_data(estimator)
    np.testing.assert_array_equal(fitted_on[0][0], X)
    np.testing.assert_array_equal(fitted_on[0][1], y)
    assert X.shape == (30, 3)


# ==== methods the checks don't call by default (extra_calls, check_inference_methods_known) ====


class ShiftTransformer(CenterTransformer):
    """Has an inference method of its own, `shift`, which alone needs private state."""

    def fit(self, X, y=None):
        super().fit(X)
        self._shift = 2.0
        return self

    def shift(self, X):
        return self.transform(X) + self._shift


class TargetAwarePredictor(BaseEstimator):
    """predict takes y too, so the checks' default predict(X) raises on both copies."""

    def fit(self, X, y=None):
        self.mean_ = np.asarray(X).mean(axis=0)
        self._bias = 1.0
        return self

    def predict(self, X, y):
        return (np.asarray(X) - self.mean_).sum(axis=1) + np.asarray(y) * self._bias


SHIFT_CALLS = {"shift": lambda e, X, y: e.shift(X)}
PREDICT_WITH_Y = {"predict": lambda e, X, y: e.predict(X, y)}
BOTH_CHECKS = [check_estimators_openmodels, check_inference_state_is_public]


@pytest.mark.parametrize("check", BOTH_CHECKS)
def test_extra_calls_compares_a_method_of_the_package(check):
    # Without extra_calls, `shift` is never called, so its private state goes unnoticed.
    check("ShiftTransformer", ShiftTransformer())
    with pytest.raises(AssertionError, match=r"(?s)shift: AttributeError.*_shift"):
        check("ShiftTransformer", ShiftTransformer(), extra_calls=SHIFT_CALLS)


@pytest.mark.parametrize("check", BOTH_CHECKS)
def test_nothing_compared_fails(check):
    with pytest.raises(
        AssertionError,
        match=r"(?s)no inference method returned a result to compare.*predict: TypeError"
        r".*extra_calls",
    ):
        check("TargetAwarePredictor", TargetAwarePredictor())


@pytest.mark.parametrize("check", BOTH_CHECKS)
def test_extra_calls_replaces_how_a_listed_method_is_called(check):
    with pytest.raises(AssertionError, match=r"(?s)predict: AttributeError.*_bias"):
        check(
            "TargetAwarePredictor", TargetAwarePredictor(), extra_calls=PREDICT_WITH_Y
        )


def test_estimator_without_inference_methods_passes():
    class Fitter(BaseEstimator):
        def fit(self, X, y=None):
            self.mean_ = np.asarray(X).mean(axis=0)
            return self

    check_inference_state_is_public("Fitter", Fitter())


class FlaggedTransformer(CenterTransformer):
    """transform raises ValueError on the original, but AttributeError on a copy that lacks
    the private flag: a different error is a failure, not a match."""

    def fit(self, X, y=None):
        super().fit(X)
        self._refuse = True
        return self

    def transform(self, X):
        if self._refuse:
            raise ValueError("refused")
        return super().transform(X)  # pragma: no cover


def test_different_error_on_rebuilt_copy_fails():
    with pytest.raises(
        AssertionError,
        match=r"transform: original raises ValueError, rebuilt raises AttributeError",
    ):
        check_inference_state_is_public("FlaggedTransformer", FlaggedTransformer())


def test_unknown_method_is_named():
    with pytest.raises(
        AssertionError,
        match=r"ShiftTransformer has public methods the checks don't call: shift\. "
        r"Pass the inference ones in `extra_calls`",
    ):
        check_inference_methods_known("ShiftTransformer", ShiftTransformer())


@pytest.mark.parametrize(
    "kwargs",
    [{"extra_calls": SHIFT_CALLS}, {"not_inference": ["shift"]}],
    ids=["extra_calls", "not_inference"],
)
def test_declared_method_is_known(kwargs):
    check_inference_methods_known("ShiftTransformer", ShiftTransformer(), **kwargs)


# ==== the runner: estimator_checks_generator, check_estimator, parametrize_with_checks ====

ROUNDTRIP = "check_estimators_openmodels"
STATE = "check_inference_state_is_public"
METHODS = "check_inference_methods_known"


def _statuses(results):
    return [(r["check_name"], r["status"]) for r in results]


def test_check_estimator_runs_convention_checks_then_each_format():
    results = om.check_estimator(CenterTransformer())
    assert _statuses(results) == [(METHODS, "passed"), (STATE, "passed")] + [
        (ROUNDTRIP, "passed") for _ in _installed_formats()
    ]
    assert set(results[0]) == {
        "estimator",
        "check_name",
        "exception",
        "status",
        "expected_to_fail",
        "expected_to_fail_reason",
    }


def test_installed_formats_are_the_default():
    assert {"json", "pickle"} <= set(_installed_formats()) <= set(FORMATS)


def test_formats_option():
    results = om.check_estimator(CenterTransformer(), formats=["json"])
    assert [r["check_name"] for r in results] == [METHODS, STATE, ROUNDTRIP]


def test_check_estimator_raises_the_cause_first():
    # The convention check runs before the round trip, so the first failure raised is the
    # cause (private state), not its symptom (an AttributeError after loading).
    with pytest.raises(AssertionError, match="needs state beyond its params"):
        om.check_estimator(PrivateScaleTransformer())


def test_check_estimator_on_fail_none_reports_every_check():
    results = om.check_estimator(PrivateScaleTransformer(), on_fail=None)
    statuses = dict(_statuses(results)[:2])
    assert statuses == {METHODS: "passed", STATE: "failed"}
    assert {status for name, status in _statuses(results)[2:]} == {"failed"}
    assert isinstance(results[1]["exception"], AssertionError)


def test_check_estimator_on_fail_warn():
    with pytest.warns(EstimatorCheckFailedWarning):
        om.check_estimator(PrivateScaleTransformer(), on_fail="warn", formats=["json"])


def test_check_estimator_expected_failures_are_xfail():
    results = om.check_estimator(
        PrivateScaleTransformer(),
        expected_failed_checks={STATE: "keeps _scale", ROUNDTRIP: "keeps _scale"},
        formats=["json"],
    )
    assert _statuses(results) == [
        (METHODS, "passed"),
        (STATE, "xfail"),
        (ROUNDTRIP, "xfail"),
    ]
    assert results[1]["expected_to_fail_reason"] == "keeps _scale"


def test_check_estimator_callback():
    seen = []
    om.check_estimator(
        CenterTransformer(),
        on_fail=None,
        callback=lambda **result: seen.append(result["check_name"]),
        formats=["json"],
    )
    assert seen == [METHODS, STATE, ROUNDTRIP]
    with pytest.raises(ValueError, match="callback"):
        om.check_estimator(CenterTransformer(), callback=print)


def test_check_estimator_refuses_a_class():
    with pytest.raises(TypeError, match="instance"):
        om.check_estimator(CenterTransformer)


def test_options_reach_the_checks():
    with pytest.raises(AssertionError, match="public methods the checks don't call"):
        om.check_estimator(ShiftTransformer())
    # extra_calls reaches every check: `shift` is then compared, and its private state found.
    results = om.check_estimator(
        ShiftTransformer(), extra_calls=SHIFT_CALLS, on_fail=None, formats=["json"]
    )
    assert _statuses(results) == [
        (METHODS, "passed"),
        (STATE, "failed"),
        (ROUNDTRIP, "failed"),
    ]
    results = om.check_estimator(
        ShiftTransformer(), not_inference=["shift"], formats=["json"]
    )
    assert {status for _, status in _statuses(results)} == {"passed"}


def test_custom_estimators_option_reaches_the_round_trip():
    results = om.check_estimator(
        CenterTransformer(),
        custom_estimators=[("StandardScaler", StandardScaler)],
        on_fail=None,
        formats=["json"],
    )
    assert results[2]["status"] == "failed"
    assert "not registered" in str(results[2]["exception"])


def test_generator_skip_mark_wraps_expected_failures():
    checks = list(
        om.estimator_checks_generator(
            PrivateScaleTransformer(),
            expected_failed_checks={STATE: "keeps _scale"},
            mark="skip",
            formats=["json"],
        )
    )
    estimator, state_check = checks[1]
    with pytest.raises(SkipTest, match="keeps _scale"):
        state_check(estimator)


def test_estimator_with_skip_test_tag_gets_no_checks():
    class Skipped(CenterTransformer):
        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags._skip_test = True
            return tags

    with pytest.warns(SkipTestWarning, match="_skip_test"):
        assert list(om.estimator_checks_generator(Skipped())) == []


def test_check_ids_are_short_and_stable():
    check = partial(
        check_estimators_openmodels,
        "ShiftTransformer",
        format_name="json",
        extra_calls=SHIFT_CALLS,
    )
    assert _get_check_ids(check) == f"{ROUNDTRIP}(format_name=json)"
    assert (
        _get_check_ids(partial(check_inference_state_is_public, "X", extra_calls=None))
        == STATE
    )
    assert _get_check_ids(CenterTransformer()) == "CenterTransformer()"


def test_parametrize_with_checks_refuses_classes():
    with pytest.raises(TypeError, match="instances"):
        om.parametrize_with_checks([CenterTransformer])


@om.parametrize_with_checks(
    [CenterTransformer(), make_pipeline(StandardScaler(), CenterTransformer())]
)
def test_parametrize_with_checks_conforming(estimator, check):
    check(estimator)


@om.parametrize_with_checks(
    [PrivateScaleTransformer(), HelperObjectTransformer(), ShiftTransformer()],
    expected_failed_checks=lambda est: {
        "PrivateScaleTransformer": {STATE: "keeps _scale", ROUNDTRIP: "keeps _scale"},
        # Its state is public: only the round trip fails (no handler for _Helper).
        "HelperObjectTransformer": {ROUNDTRIP: "no handler for _Helper"},
        "ShiftTransformer": {STATE: "keeps _shift", ROUNDTRIP: "keeps _shift"},
    }[type(est).__name__],
    xfail_strict=True,
    extra_calls=lambda est: SHIFT_CALLS if isinstance(est, ShiftTransformer) else None,
)
def test_parametrize_with_checks_expected_failures(estimator, check):
    # Strict: each listed check must fail, and every other check must pass.
    check(estimator)


def test_runner_warnings_dont_leak():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        om.check_estimator(CenterTransformer(), formats=["json"])


@pytest.mark.parametrize(
    "assert_same",
    [_inference_module._assert_same, public_state_module._assert_same_result],
    ids=["inference", "public_state"],
)
def test_comparison_allows_rounding_at_the_arrays_scale(assert_same):
    """Isomap's transform on Linux OpenBLAS: the loaded copy's eigenvectors_ is C-ordered, the
    original's Fortran-ordered, so BLAS sums in another order and elements near zero differ in
    the last bits of the array's scale. That passes; a real difference doesn't."""
    expected = np.array([[0.5, 2.2084071748911487e-05], [-0.4, -5.124017320872643e-05]])
    got = expected.copy()
    got[:, 1] = [2.20840717488624e-05, -5.1240173208289e-05]
    assert_same(got, expected)

    got[0, 1] += 1e-11
    with pytest.raises(AssertionError):
        assert_same(got, expected)
