"""LogisticRegressionCV's chosen and candidate penalties across scikit-learn 1.10.

1.10 replaced `C_`/`Cs_` by `alpha_`/`alphas_` (`alpha = 1 / C`) and left the old names as
deprecated read-only properties over `_C_`/`_Cs_`. Whatever version wrote the file, the loaded
model has the names of the running one.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegressionCV

from openmodels.core import SerializationManager
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

FILES = Path(__file__).parent / "cross_version"
USES_ALPHAS = "alphas" in LogisticRegressionCV().get_params()

pytestmark = pytest.mark.filterwarnings("ignore")

X, y = load_iris(return_X_y=True)


def _penalties(model) -> dict:
    names = ("C_", "Cs_") + (("alpha_", "alphas_") if USES_ALPHAS else ())
    return {name: getattr(model, name) for name in names}


def _assert_same_penalties(loaded, model):
    for name, expected in _penalties(model).items():
        result = getattr(loaded, name)
        assert type(result) is type(expected), name
        np.testing.assert_allclose(result, expected, rtol=1e-12, err_msg=name)


CONFIGS = [{"Cs": 3}, {"Cs": 3, "refit": False}, {}]
if USES_ALPHAS:
    CONFIGS += [
        {"alphas": [0.1, 1.0]},
        {"alphas": [0.0]},  # no penalty: C_ is infinite
        {"Cs": 3, "use_legacy_attributes": True},  # an alpha_ per class
    ]


@pytest.mark.parametrize("format_name", ["json", "pickle"])
@pytest.mark.parametrize("params", CONFIGS, ids=str)
def test_round_trip_keeps_penalties(params, format_name):
    model = LogisticRegressionCV(**params).fit(X, y)
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(
        manager.serialize(model, format_name=format_name), format_name=format_name
    )
    _assert_same_penalties(loaded, model)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("minor", ["1.9", "1.10"])
def test_file_from_either_side_has_the_running_names(minor):
    path = FILES / f"logistic_regression_cv-sklearn-{minor}.json"
    data = json.loads(path.read_text())["model"]
    loaded = SklearnSerializer().deserialize(data)
    attributes = data["attributes"]
    prefix = "" if minor == "1.9" else "_"
    np.testing.assert_array_equal(loaded.C_, attributes[f"{prefix}C_"])
    np.testing.assert_array_equal(loaded.Cs_, [0.1, 1.0, 10.0])
    if USES_ALPHAS:
        np.testing.assert_allclose(loaded.alpha_, 1 / np.asarray(loaded.C_))
        np.testing.assert_allclose(loaded.alphas_, [10.0, 1.0, 0.1])

    again = SklearnSerializer().deserialize(SklearnSerializer().serialize(loaded))
    _assert_same_penalties(again, loaded)


@pytest.mark.skipif(not USES_ALPHAS, reason="alphas are new in scikit-learn 1.10")
@pytest.mark.parametrize("params", [{"Cs": 3}, {"alphas": [0.0, 1.0]}], ids=str)
def test_1_10_file_without_the_private_cs(params):
    """As openmodels saved it before 0.4.0: alpha_ and alphas_ only."""
    model = LogisticRegressionCV(**params).fit(X, y)
    data = SklearnSerializer().serialize(model)
    for name in ("_C_", "_Cs_"):
        del data["attributes"][name]
    _assert_same_penalties(SklearnSerializer().deserialize(data), model)


@pytest.mark.skipif(not USES_ALPHAS, reason="older versions take these values")
@pytest.mark.parametrize("penalty, ratio", [("l2", 0.0), ("l1", 1.0), (None, 0.0)])
@pytest.mark.parametrize("l1_ratios", [None, "warn"])
def test_older_l1_ratios_default_is_replaced(l1_ratios, penalty, ratio):
    """None was the default before 1.8, and 1.10's predict raises with it."""
    stored = json.loads((FILES / "logistic_regression_cv-sklearn-1.9.json").read_text())
    model = stored["model"]
    assert model["params"]["use_legacy_attributes"] == "warn"
    model["params"].update(l1_ratios=l1_ratios, penalty=penalty)
    for name, value in (("l1_ratios", l1_ratios), ("penalty", penalty)):
        model["param_types"][name] = None if value is None else "str"
    loaded = SklearnSerializer().deserialize(stored["model"])
    assert loaded.l1_ratios == (ratio,)
    np.testing.assert_allclose(
        loaded.predict_proba(np.array(stored["input"])), stored["expected"], rtol=1e-7
    )
    assert loaded.use_legacy_attributes is True
    loaded.set_params(solver="saga")  # takes an l1 penalty, unlike lbfgs
    loaded.fit(X, y)  # 1.10 takes every other param as loaded
