"""
Tests for openmodels.utils.estimator_checks, the checks package authors run on their own
estimators (backlog 1.5).

- Every scikit-learn estimator openmodels supports passes check_estimators_openmodels, in every
  format, and passes check_inference_state_is_public once given the private state openmodels
  saves or rebuilds for it.
- Small third-party-style estimators that break the contract fail, with the cause named: state
  inference needs that isn't a param or a public `*_` attribute, or a value openmodels has no
  handler for.
"""

import ast
import inspect
from typing import Dict, List
from unittest import SkipTest

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.discovery import all_estimators

import openmodels.utils._public_state as public_state_module
from openmodels.format_registry import FormatRegistry
from openmodels.serializers.sklearn.sklearn_serializer import (
    GENERIC_PRIVATE_ATTRIBUTES,
    NOT_SUPPORTED_ESTIMATORS,
    _attribute_exceptions,
)
from openmodels.utils.estimator_checks import (
    check_estimators_openmodels,
    check_inference_methods_known,
    check_inference_state_is_public,
)
from test._estimator_construction import NOT_CHECKED, construct

pytestmark = pytest.mark.filterwarnings("ignore")

FORMATS = sorted(FormatRegistry._converters)

SKLEARN_ESTIMATORS = [
    (name, cls)
    for name, cls in all_estimators()
    if name not in NOT_SUPPORTED_ESTIMATORS and name not in NOT_CHECKED
]
SKLEARN_IDS = [name for name, _ in SKLEARN_ESTIMATORS]

# Estimators that don't take 2D arrays: skipped, as scikit-learn's own checks skip them.
ONE_D_OR_TEXT = {"CountVectorizer", "IsotonicRegression", "TfidfVectorizer"}

# Private state inference needs that openmodels doesn't save but rebuilds on load
# (SklearnSerializer._rebuild_neighbors_tree): the third way, after ATTRIBUTE_EXCEPTIONS and
# GENERIC_PRIVATE_ATTRIBUTES, that a scikit-learn estimator's private state survives loading.
RESTORED_ON_LOAD: Dict[str, List[str]] = {
    "HistGradientBoostingClassifier": ["_loss"],
    "KNeighborsRegressor": ["_tree"],
    "LinearDiscriminantAnalysis": ["_max_components"],
    "RadiusNeighborsRegressor": ["_tree"],
}


def _allowed_private(name: str, cls: type) -> List[str]:
    return (
        _attribute_exceptions(cls)
        + GENERIC_PRIVATE_ATTRIBUTES
        + RESTORED_ON_LOAD.get(name, [])
    )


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


# ==== check_estimators_openmodels: scikit-learn's own estimators ====


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name, cls", SKLEARN_ESTIMATORS, ids=SKLEARN_IDS)
def test_sklearn_estimators_pass(name, cls, format_name):
    if name in ONE_D_OR_TEXT:
        with pytest.raises(SkipTest):
            check_estimators_openmodels(name, construct(cls), format_name)
        return
    check_estimators_openmodels(name, construct(cls), format_name)


def test_skipped_set_is_current():
    names = {name for name, _ in SKLEARN_ESTIMATORS}
    assert ONE_D_OR_TEXT <= names, f"not supported anymore: {ONE_D_OR_TEXT - names}"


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


@pytest.mark.parametrize("name, cls", SKLEARN_ESTIMATORS, ids=SKLEARN_IDS)
def test_sklearn_estimators_state_is_public_given_openmodels_exceptions(name, cls):
    """With the private state openmodels saves or rebuilds for it, every supported
    scikit-learn estimator passes. A failure here is private state openmodels doesn't know
    about: a missing ATTRIBUTE_EXCEPTIONS entry, or a RESTORED_ON_LOAD entry to add."""
    if name in ONE_D_OR_TEXT:
        with pytest.raises(SkipTest):
            check_inference_state_is_public(name, construct(cls))
        return
    check_inference_state_is_public(
        name, construct(cls), allowed_private=_allowed_private(name, cls)
    )


def test_restored_on_load_entries_are_needed():
    """Each RESTORED_ON_LOAD entry is still needed: without it, the estimator fails."""
    for name, attributes in RESTORED_ON_LOAD.items():
        cls = dict(SKLEARN_ESTIMATORS)[name]
        allowed = [a for a in _allowed_private(name, cls) if a not in attributes]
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


@pytest.mark.parametrize("name, cls", SKLEARN_ESTIMATORS, ids=SKLEARN_IDS)
def test_sklearn_estimators_methods_are_known(name, cls):
    if name in ONE_D_OR_TEXT:
        with pytest.raises(SkipTest):
            check_inference_methods_known(name, construct(cls))
        return
    check_inference_methods_known(name, construct(cls))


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
