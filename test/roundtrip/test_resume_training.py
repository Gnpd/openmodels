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

import copy
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import f1_score, make_scorer, mean_absolute_error

from openmodels.core import SerializationManager
from openmodels.serializers.sklearn.sklearn_serializer import (
    ALL_ESTIMATORS,
    SklearnSerializer,
)
from test.roundtrip import test_inference_parity as parity
from test.roundtrip import test_options_sweep as options_sweep

pytestmark = pytest.mark.filterwarnings("ignore")

# Params grown between the two fits of a warm start, so the second fit does more work.
WARM_START_GROWN = ("max_iter", "n_estimators")

# With the default serializer, an MLP's optimizer isn't saved (it's one or two more copies of the
# weights; see SklearnSerializer's include_training_state), so partial_fit on a loaded MLP starts
# a fresh optimizer and continues differently. test_resume_mlp_with_training_state covers it
# with the option on.
_OPTIMIZER_NOT_SAVED = (
    "the MLP optimizer is only saved with include_training_state=True"
)
KNOWN_FAILURES: Dict[Tuple[str, str], str] = {
    ("MLPClassifier", "partial_fit"): _OPTIMIZER_NOT_SAVED,
    ("MLPRegressor", "partial_fit"): _OPTIMIZER_NOT_SAVED,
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
    for method, call in parity.INFERENCE_CALLS.items():
        try:
            compared += parity._check_method(call, method, original, loaded, data)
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
    for method, call in parity.INFERENCE_CALLS.items():
        try:
            compared += parity._check_method(call, method, original, loaded, data)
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


# HistGradientBoosting reuses `_random_seed` (the train/validation split) and draws from
# `_feature_subsample_rng` (max_features) on each warm-start fit; with early stopping on a metric,
# it scores with `_scorer`, built on the first fit only.
HGB_CONFIGS = {
    "early_stopping_loss": dict(early_stopping=True, validation_fraction=0.2),
    "early_stopping_metric": dict(
        early_stopping=True, validation_fraction=0.2, scoring="METRIC"
    ),
    "early_stopping_scorer_object": dict(
        early_stopping=True, validation_fraction=0.2, scoring="SCORER"
    ),
    "max_features": dict(max_features=0.5),
    "categorical": dict(categorical_features=[0]),
    "random_state_none": dict(random_state=None, max_features=0.5),
}


@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize("config", HGB_CONFIGS)
@pytest.mark.parametrize(
    "name", ["HistGradientBoostingClassifier", "HistGradientBoostingRegressor"]
)
def test_resume_hist_gradient_boosting_options(name, config, format_name):
    params = dict(HGB_CONFIGS[config])
    regressor = name.endswith("Regressor")
    if params.get("scoring") == "METRIC":
        params["scoring"] = "r2" if regressor else "accuracy"
    elif params.get("scoring") == "SCORER":
        params["scoring"] = make_scorer(
            mean_absolute_error if regressor else f1_score,
            **({"greater_is_better": False} if regressor else {"average": "macro"}),
        )

    def fit(estimator):
        estimator.set_params(warm_start=True, max_iter=5, **params)
        data = parity._data_for(name, estimator)
        if config == "categorical":
            X = np.array(data.X, dtype=float)
            X[:, 0] = np.floor(X[:, 0] * 5) % 5
            data = SimpleNamespace(X=X, y=data.y, fit_args=(X, data.y))
        if config == "random_state_none":
            np.random.seed(0)  # the first fit draws its seeds from the global generator
        parity._fit(estimator, data)
        return estimator, data

    original, data = fit(_construct(name))
    to_save, _ = fit(_construct(name))
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(manager.serialize(to_save, format_name), format_name)

    _continue(original, "warm_start", data)
    _continue(loaded, "warm_start", data)
    assert loaded.n_iter_ == original.n_iter_
    _same_after_resuming(original, loaded, data, f"{name} [{config}, {format_name}]")


MLP_CONFIGS = {
    "adam": dict(solver="adam"),
    "sgd_nesterov": dict(solver="sgd", momentum=0.9, nesterovs_momentum=True),
    "sgd_plain_momentum": dict(solver="sgd", momentum=0.5, nesterovs_momentum=False),
    "sgd_invscaling": dict(solver="sgd", learning_rate="invscaling"),
    "sgd_adaptive": dict(solver="sgd", learning_rate="adaptive", n_iter_no_change=1),
}


def _mlp_data(name):
    data = parity._data_for(name, _construct(name))
    return data


@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize("config", MLP_CONFIGS)
@pytest.mark.parametrize("name", ["MLPClassifier", "MLPRegressor"])
def test_resume_mlp_with_training_state(name, config, format_name):
    """With include_training_state=True, partial_fit on a loaded MLP continues exactly like the
    original, across several save -> load -> partial_fit cycles."""

    def fit():
        estimator = _construct(name)
        estimator.set_params(max_iter=5, **MLP_CONFIGS[config])
        data = _mlp_data(name)
        parity._fit(estimator, data)
        return estimator, data

    original, data = fit()
    loaded, _ = fit()
    manager = SerializationManager(SklearnSerializer(include_training_state=True))
    for _ in range(3):
        loaded = manager.deserialize(
            manager.serialize(loaded, format_name), format_name
        )
        _continue(original, "partial_fit", data)
        _continue(loaded, "partial_fit", data)
    _same_after_resuming(original, loaded, data, f"{name} [{config}, {format_name}]")


@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize("name", ["MLPClassifier", "MLPRegressor"])
def test_resume_mlp_warm_start_with_early_stopping(name, format_name):
    """warm_start with early_stopping restores the best weights at the end of each fit. After
    an early-stopping fit they're the very arrays of coefs_ (training updates both), and needs
    _no_improvement_count: both work with the default serializer."""

    def fit(seed):
        estimator = _construct(name)
        estimator.set_params(
            warm_start=True,
            early_stopping=True,
            n_iter_no_change=3,
            max_iter=20,
            random_state=seed,
        )
        data = _mlp_data(name)
        parity._fit(estimator, data)
        return estimator, data

    for seed in range(4):
        original, data = fit(seed)
        to_save, _ = fit(seed)
        manager = SerializationManager(SklearnSerializer())
        loaded = manager.deserialize(
            manager.serialize(to_save, format_name), format_name
        )
        _continue(original, "warm_start", data)
        _continue(loaded, "warm_start", data)
        _same_after_resuming(original, loaded, data, f"{name} [seed {seed}]")


def _resume_and_compare(original, loaded, kind, data, label):
    """Continue both; if the original can't (an option that rules out the method), the loaded
    copy must fail the same way."""
    try:
        _continue(original, kind, copy.deepcopy(data))
    except Exception as e:
        with pytest.raises(type(e)):
            _continue(loaded, kind, copy.deepcopy(data))
        return
    _continue(loaded, kind, copy.deepcopy(data))
    _same_after_resuming(original, loaded, data, label)


# ---- every resumable case, saved and resumed twice in a row ----


def _smaller(estimator):
    """At most 10 trees or iterations (doubled on each warm_start), not 100-1000: the resume path
    is the same, and these two tests run hundreds of cases on every format."""
    params = estimator.get_params(deep=False)
    for key in ("n_estimators", "max_iter"):
        if isinstance(params.get(key), int) and not isinstance(params[key], bool):
            estimator.set_params(**{key: min(params[key], 10)})
    return estimator


@pytest.mark.parametrize(
    "name, kind", RESUMABLE, ids=[f"{name}-{kind}" for name, kind in RESUMABLE]
)
def test_resume_twice_across_two_saves(name, kind):
    """save -> load -> resume -> save -> load -> resume gives the model of resuming twice in
    memory. With include_training_state=True, so the MLP optimizer is saved too. JSON only:
    test_resume_training covers every format, and repeating the cycle doesn't depend on it.
    """
    format_name = "json"

    def fit():
        estimator = _smaller(_construct(name))
        if kind == "warm_start":
            estimator.set_params(warm_start=True)
        data = parity._data_for(name, estimator)
        parity._fit(estimator, data)
        return estimator, data

    original, data = fit()
    loaded, _ = fit()
    manager = SerializationManager(SklearnSerializer(include_training_state=True))
    for _ in range(2):
        loaded = manager.deserialize(
            manager.serialize(loaded, format_name), format_name
        )
        _continue(original, kind, data)
        _continue(loaded, kind, data)
    _same_after_resuming(original, loaded, data, f"{name} [{kind}, {format_name}]")


# ---- the estimators whose training state 0.3.0 saves, across their options ----

RESUME_SUPPORTED = {
    "MiniBatchKMeans",
    "MiniBatchNMF",
    "MiniBatchDictionaryLearning",
    "MLPClassifier",
    "MLPRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
}
RESUME_OPTIONS = [
    (name, param, value, kind)
    for name, param, value in options_sweep.CONFIGURATIONS
    if name in RESUME_SUPPORTED
    for kind in ("partial_fit", "warm_start")
    if (kind == "partial_fit" and hasattr(ALL_ESTIMATORS[name], "partial_fit"))
    or (kind == "warm_start" and "warm_start" in _construct(name).get_params())
    if not (param == "warm_start" and kind == "partial_fit")
]


@pytest.mark.sweep
@pytest.mark.parametrize("format_name", parity.FORMATS)
@pytest.mark.parametrize(
    "name, param, value, kind",
    RESUME_OPTIONS,
    ids=[f"{n}-{p}={v!r}-{k}" for n, p, v, k in RESUME_OPTIONS],
)
def test_resume_with_options(name, param, value, kind, format_name):
    """Each string option and flipped boolean of the estimators 0.3.0 made resumable (the
    options sweep's configurations), one at a time. Configurations that fail at fit are skipped,
    as in the sweep (backlog 0.3.4)."""

    def fit():
        estimator = _smaller(_construct(name))
        estimator.set_params(**{param: value})
        if kind == "warm_start":
            estimator.set_params(warm_start=True)
        data = copy.deepcopy(parity._data_for(name, estimator))
        parity._fit(estimator, data)
        return estimator, data

    try:
        original, data = fit()
    except Exception as e:
        pytest.skip(f"fit failed: {type(e).__name__}: {str(e)[:120]}")
    if kind == "partial_fit" and not hasattr(original, "partial_fit"):
        pytest.skip("the option rules out partial_fit (e.g. solver='lbfgs')")
    to_save, _ = fit()
    manager = SerializationManager(SklearnSerializer(include_training_state=True))
    loaded = manager.deserialize(manager.serialize(to_save, format_name), format_name)
    _resume_and_compare(
        original,
        loaded,
        kind,
        data,
        f"{name}({param}={value!r}) [{kind}, {format_name}]",
    )


def test_known_failures_are_real_cases():
    for case in KNOWN_FAILURES:
        assert case in RESUMABLE, case
