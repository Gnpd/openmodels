"""
Estimators that failed to save or load outside their default settings (backlog 0.3.2). Each
case round-trips through every format and must give the same outputs as the original.
"""

import warnings
from typing import Any, Dict

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_regression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError
from openmodels.format_registry import FormatRegistry

FORMATS = [f for f in ("json", "msgpack", "yaml") if f in FormatRegistry._converters]

X_IRIS, y_IRIS = load_iris(return_X_y=True)
X_BIN, y_BIN = X_IRIS[y_IRIS < 2], y_IRIS[y_IRIS < 2]
X_REG, y_REG = make_regression(120, 4, noise=5.0, random_state=0)
X_POS, y_POS = np.abs(X_REG), np.abs(y_REG) + 1.0  # GLMs with a log link need y > 0


def _load(d: dict, format_name: str) -> Any:
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    return manager.deserialize(converter.serialize_to_format(d), format_name)


def _roundtrip(est: Any, format_name: str) -> Any:
    return _load(SklearnSerializer().serialize(est), format_name)


# name -> (fitted estimator factory, X, y, methods compared after loading)
CASES: Dict[str, tuple] = {
    "gbr_huber": (
        lambda: GradientBoostingRegressor(
            loss="huber", alpha=0.8, n_estimators=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    "gbc_exponential": (
        lambda: GradientBoostingClassifier(
            loss="exponential", n_estimators=5, random_state=0
        ),
        X_BIN,
        y_BIN,
        ("predict", "predict_proba", "decision_function"),
    ),
    "gbr_quantile": (
        lambda: GradientBoostingRegressor(
            loss="quantile", alpha=0.3, n_estimators=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    "hgbr_quantile": (
        lambda: HistGradientBoostingRegressor(
            loss="quantile", quantile=0.3, max_iter=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    # power only lives in the loss's compiled object; it was saved as 0.0, so score() (which
    # uses the loss's deviance) silently changed after loading.
    "tweedie_power_1_5": (
        lambda: TweedieRegressor(power=1.5),
        X_POS,
        y_POS,
        ("predict", "score"),
    ),
    "tweedie_power_1_5_identity": (
        lambda: TweedieRegressor(power=1.5, link="identity"),
        X_POS,
        y_POS,
        ("predict", "score"),
    ),
    "poisson": (lambda: PoissonRegressor(), X_POS, y_POS, ("predict", "score")),
    "gamma": (lambda: GammaRegressor(), X_POS, y_POS, ("predict", "score")),
}

_FITTED: Dict[str, Any] = {}


def _fitted(name: str) -> Any:
    if name not in _FITTED:
        factory, X, y, _ = CASES[name]
        _FITTED[name] = factory().fit(X, y)
    return _FITTED[name]


def _assert_same_outputs(original: Any, loaded: Any, name: str) -> None:
    _, X, y, methods = CASES[name]
    for method in methods:
        args = (X, y) if method == "score" else (X,)
        np.testing.assert_allclose(
            getattr(loaded, method)(*args),
            getattr(original, method)(*args),
            err_msg=f"{name}.{method}",
        )


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", sorted(CASES))
def test_option_roundtrip(name: str, format_name: str):
    original = _fitted(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a correct file must load without warnings
        loaded = _roundtrip(original, format_name)
    _assert_same_outputs(original, loaded, name)


# --- Losses -----------------------------------------------------------------------------


def _loss_params(d: dict) -> dict:
    attrs = d["attributes"]
    key = "_loss" if "_loss" in attrs else "_base_loss"
    return attrs[key]["params"]


@pytest.mark.parametrize(
    "name, param, expected",
    [
        ("gbr_quantile", "quantile", 0.3),
        ("hgbr_quantile", "quantile", 0.3),
        ("gbr_huber", "quantile", 0.8),
        ("tweedie_power_1_5", "power", 1.5),
    ],
)
def test_loss_params_kept_only_in_the_compiled_loss_are_saved(name, param, expected):
    """quantile/power live on the loss's compiled `closs`, not as Python attributes."""
    assert _loss_params(SklearnSerializer().serialize(_fitted(name)))[param] == expected


def test_runtime_array_api_args_are_not_saved():
    """`xp`/`device` (scikit-learn >= 1.9 loss constructors) aren't fitted state, and older
    scikit-learn versions reject them."""
    params = _loss_params(SklearnSerializer().serialize(_fitted("gbr_quantile")))
    assert "xp" not in params and "device" not in params


@pytest.mark.parametrize("name", ["gbr_quantile", "hgbr_quantile", "tweedie_power_1_5"])
def test_files_with_lost_loss_params_are_repaired(name: str):
    """Files written before this fix: quantile saved as null, Tweedie power as 0.0. The loss is
    rebuilt from the estimator's own params on load, as fit builds it."""
    original = _fitted(name)
    d = SklearnSerializer().serialize(original)
    params = _loss_params(d)
    if "quantile" in params:
        params["quantile"] = None
    if "power" in params:
        params["power"] = 0.0
    params.update(xp=None, device=None)  # as written by scikit-learn 1.9
    loaded = _load(d, "json")
    _assert_same_outputs(original, loaded, name)


def test_gradient_boosting_init_failure_is_not_reported_as_tampering():
    """A model whose init step can't run (here, an init estimator missing its fitted state)
    can't be loaded, but that alone doesn't mean the file was crafted."""
    d = SklearnSerializer().serialize(_fitted("gbr_quantile"))
    d["attributes"]["init_"]["attributes"].pop("constant_")
    with pytest.raises(DeserializationError, match="its init step fails") as excinfo:
        _load(d, "json")
    assert "crafted" not in str(excinfo.value)


def test_unknown_loss_params_are_ignored():
    """A file from a newer scikit-learn may carry loss constructor params this one lacks."""
    original = _fitted("gbr_quantile")
    d = SklearnSerializer().serialize(original)
    _loss_params(d)["some_future_param"] = 1
    _assert_same_outputs(original, _load(d, "json"), "gbr_quantile")
