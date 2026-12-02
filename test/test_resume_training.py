"""
Resuming training on a loaded model: for every supported estimator that can continue training
(`partial_fit`, or `warm_start=True` and fit again), continuing on the loaded copy must give the
same model as continuing on the original. Compared with every inference method, as in
test_inference_parity.py.

Loaded models are meant for inference; resuming works for most estimators because their
training state is part of their fitted state. KNOWN_FAILURES lists the ones whose running
training state (optimizer momentum, running sums, random generator position, ...) isn't saved.
They're strict xfails: once one is supported, the test asks for its entry to be removed.

The two models are fitted separately with the same seed, never copied: copy.deepcopy doesn't
keep NumPy views, which some estimators update through during training (Birch's CF-tree nodes),
so a deep copy of a fitted model can continue differently from the model itself.
"""

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.linear_model import SGDClassifier, SGDRegressor

from openmodels.core import SerializationManager
from openmodels.serializers.sklearn.sklearn_serializer import (
    ALL_ESTIMATORS,
    SklearnSerializer,
)
from test import test_inference_parity as parity

pytestmark = pytest.mark.filterwarnings("ignore")

# Params grown between the two fits of a warm start, so the second fit does more work.
WARM_START_GROWN = ("max_iter", "n_estimators")

_NOT_SAVED = "running training state isn't saved: "
KNOWN_FAILURES: Dict[Tuple[str, str], str] = {
    ("MiniBatchDictionaryLearning", "partial_fit"): _NOT_SAVED
    + "_random_state, _A, _B, ...",
    ("MiniBatchKMeans", "partial_fit"): _NOT_SAVED
    + "_counts, _n_since_last_reassign, ...",
    ("MiniBatchNMF", "partial_fit"): _NOT_SAVED + "_components_numerator, ...",
    ("MLPClassifier", "partial_fit"): _NOT_SAVED
    + "_optimizer, _no_improvement_count, ...",
    ("MLPRegressor", "partial_fit"): _NOT_SAVED
    + "_optimizer, _no_improvement_count, ...",
    ("HistGradientBoostingClassifier", "warm_start"): _NOT_SAVED + "_random_seed, ...",
    ("HistGradientBoostingRegressor", "warm_start"): _NOT_SAVED + "_random_seed, ...",
}


def _construct(name: str) -> Any:
    """parity._construct, except that a meta-estimator whose partial_fit is only available
    when its wrapped estimator has one (OneVsRestClassifier, MultiOutputRegressor,
    SelectFromModel, ...) wraps an SGD model, so its partial_fit is tested too."""
    estimator = parity._construct(name)
    if hasattr(ALL_ESTIMATORS[name], "partial_fit") and not hasattr(
        estimator, "partial_fit"
    ):
        inner = SGDRegressor if is_regressor(estimator) else SGDClassifier
        estimator.set_params(estimator=inner(random_state=0))
    return estimator


def _resumable() -> List[Tuple[str, str]]:
    cases = []
    for name in parity.ESTIMATOR_NAMES:
        estimator = _construct(name)
        if hasattr(estimator, "partial_fit"):
            cases.append((name, "partial_fit"))
        if "warm_start" in estimator.get_params(deep=False):
            cases.append((name, "warm_start"))
    return cases


RESUMABLE = _resumable()


def _fit(name: str, kind: str) -> Tuple[Any, SimpleNamespace]:
    estimator = _construct(name)
    if kind == "warm_start":
        estimator.set_params(warm_start=True)
    data = parity._data_for(name, estimator)
    parity._fit(estimator, data)
    return estimator, data


def _continue(estimator: Any, kind: str, data: SimpleNamespace) -> None:
    if kind == "partial_fit":
        kwargs = {}
        if is_classifier(estimator):
            y = np.asarray(data.y)
            kwargs["classes"] = (
                [np.unique(col) for col in y.T] if y.ndim == 2 else np.unique(y)
            )
        estimator.partial_fit(
            *parity._positional_args(estimator.partial_fit, data.fit_args), **kwargs
        )
        return
    params = estimator.get_params(deep=False)
    estimator.set_params(
        **{
            key: params[key] * 2
            for key in WARM_START_GROWN
            if isinstance(params.get(key), int) and not isinstance(params[key], bool)
        }
    )
    parity._fit(estimator, data)


@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize(
    "name, kind", RESUMABLE, ids=[f"{name}-{kind}" for name, kind in RESUMABLE]
)
def test_resume_training(name, kind, format_name, request):
    reason = KNOWN_FAILURES.get((name, kind))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    original, data = _fit(name, kind)
    to_save, _ = _fit(name, kind)
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(manager.serialize(to_save, format_name), format_name)

    _continue(original, kind, data)
    _continue(loaded, kind, data)

    failures, compared = [], 0
    for method in parity.INFERENCE_CALLS:
        try:
            compared += parity._check_method(method, original, loaded, data)
        except Exception as e:
            failures.append(f"{method}: {type(e).__name__}: {str(e)[:300]}")
    assert (
        not failures
    ), f"{name} [{kind}, {format_name}] differs after resuming:\n  " + "\n  ".join(
        failures
    )
    assert compared, f"{name}: no inference method returned a result to compare"


def _same_after_resuming(original, loaded, data, label):
    failures, compared = [], 0
    for method in parity.INFERENCE_CALLS:
        try:
            compared += parity._check_method(method, original, loaded, data)
        except Exception as e:
            failures.append(f"{method}: {type(e).__name__}: {str(e)[:300]}")
    assert not failures, f"{label} differs after resuming:\n  " + "\n  ".join(failures)
    assert compared, f"{label}: no inference method returned a result to compare"


# Gradient boosting draws from `_rng` while growing more stages; subsample and the
# n_iter_no_change validation split are the options that consume it.
GB_CONFIGS = {
    "subsample": dict(subsample=0.7),
    "n_iter_no_change": dict(n_iter_no_change=2, validation_fraction=0.2),
    "subsample_max_features": dict(subsample=0.7, max_features=2),
    # `_rng` is then the same object as the param; the validation split draws from the param.
    "random_state_object": dict(
        subsample=0.7, n_iter_no_change=2, validation_fraction=0.2
    ),
}


@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize("config", GB_CONFIGS)
@pytest.mark.parametrize(
    "name", ["GradientBoostingClassifier", "GradientBoostingRegressor"]
)
def test_resume_gradient_boosting_options(name, config, format_name):
    def fit():
        estimator = _construct(name)
        estimator.set_params(warm_start=True, n_estimators=10, **GB_CONFIGS[config])
        if config == "random_state_object":
            estimator.set_params(random_state=np.random.RandomState(0))
        data = parity._data_for(name, estimator)
        parity._fit(estimator, data)
        return estimator, data

    original, data = fit()
    to_save, _ = fit()
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(manager.serialize(to_save, format_name), format_name)
    if config == "random_state_object":
        assert loaded._rng is loaded.random_state

    _continue(original, "warm_start", data)
    _continue(loaded, "warm_start", data)
    _same_after_resuming(original, loaded, data, f"{name} [{config}, {format_name}]")


@pytest.mark.parametrize(
    "name", ["GradientBoostingClassifier", "GradientBoostingRegressor"]
)
def test_gradient_boosting_global_rng_stays_global(name):
    """With random_state=None, `_rng` is NumPy's global RandomState, so a stored copy would
    freeze it. It isn't stored, and a loaded model draws from the global one again, as the
    original does. Files that never stored `_rng` (before 0.3.0) get the same."""
    estimator = _construct(name)
    estimator.set_params(warm_start=True, n_estimators=5, random_state=None)
    data = parity._data_for(name, estimator)
    parity._fit(estimator, data)
    assert estimator._rng is np.random.mtrand._rand

    serializer = SklearnSerializer()
    saved = serializer.serialize(estimator)
    assert "_rng" not in saved["attributes"]
    loaded = serializer.deserialize(saved)
    assert loaded._rng is np.random.mtrand._rand
    _continue(loaded, "warm_start", data)
    assert loaded.estimators_.shape[0] == 10


@pytest.mark.parametrize(
    "name", ["GradientBoostingClassifier", "GradientBoostingRegressor"]
)
def test_gradient_boosting_seeded_rng_is_saved(name):
    """With a seed, `_rng` has advanced past it during fit, so it can't be rebuilt from the
    param: it's stored (and a file without it still can't resume)."""
    original, _ = _fit(name, "warm_start")
    saved = SklearnSerializer().serialize(original)
    assert saved["attribute_types"]["_rng"] == "RandomState"
    del saved["attributes"]["_rng"]
    loaded = SklearnSerializer().deserialize(saved)
    assert not hasattr(loaded, "_rng")


def test_known_failures_are_real_cases():
    for case in KNOWN_FAILURES:
        assert case in RESUMABLE, case
