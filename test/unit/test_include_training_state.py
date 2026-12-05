"""
`SklearnSerializer(include_training_state=True)`: training state too large to save by default,
only needed to resume training (backlog 0.4). Today that's the MLP's optimizer (Adam's two
moment arrays, SGD's velocities: one or two more copies of the weights). Every other
estimator's training state is small and always saved, whatever the option.

An MLP's best-weights copies are never saved: after an early-stopping fit scikit-learn makes
`_best_coefs` the very list `coefs_` is, and training updates both in place, so they're linked
again on load instead.
"""

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from openmodels import SerializationManager, SklearnSerializer
from openmodels.format_registry import FormatRegistry
from test.roundtrip import test_resume_training as resume

FORMATS = sorted(FormatRegistry._converters)
rng = np.random.RandomState(0)
X = rng.rand(80, 4)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

BEST = ("_best_coefs", "_best_intercepts")


def _mlp(cls=MLPClassifier, **params):
    params.setdefault("random_state", 0)
    params.setdefault("max_iter", 30)
    return cls(hidden_layer_sizes=(5,), **params).fit(
        X, y if cls is MLPClassifier else X[:, 0]
    )


def test_default_is_off():
    assert SklearnSerializer()._include_training_state is False


@pytest.mark.parametrize("solver", ["adam", "sgd"])
@pytest.mark.parametrize("cls", [MLPClassifier, MLPRegressor])
def test_optimizer_saved_only_with_the_option(cls, solver):
    model = _mlp(cls, solver=solver)
    default = SklearnSerializer().serialize(model)["attributes"]
    with_option = SklearnSerializer(include_training_state=True).serialize(model)[
        "attributes"
    ]
    assert "_optimizer" not in default
    assert "_optimizer" in with_option


def test_lbfgs_has_no_optimizer_to_save():
    model = _mlp(solver="lbfgs")
    attributes = SklearnSerializer(include_training_state=True).serialize(model)[
        "attributes"
    ]
    assert "_optimizer" not in attributes


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("early_stopping", [False, True])
def test_best_weights_never_saved(early_stopping, option):
    attributes = SklearnSerializer(include_training_state=option).serialize(
        _mlp(early_stopping=early_stopping)
    )["attributes"]
    assert not set(BEST) & set(attributes)


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("cls", [MLPClassifier, MLPRegressor])
def test_best_weights_linked_to_the_weights_on_load(cls, format_name):
    model = _mlp(cls, early_stopping=True)
    assert model._best_coefs is model.coefs_  # what scikit-learn leaves after fit
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(manager.serialize(model, format_name), format_name)
    assert loaded._best_coefs is loaded.coefs_
    assert loaded._best_intercepts is loaded.intercepts_


def test_option_applies_to_nested_estimators():
    pipe = make_pipeline(
        StandardScaler(), MLPClassifier((5,), random_state=0, max_iter=30)
    )
    pipe.fit(X, y)
    for option in (False, True):
        data = SklearnSerializer(include_training_state=option).serialize(pipe)
        mlp_attributes = set(data["params"]["steps"][1][1]["attributes"])
        assert ("_optimizer" in mlp_attributes) is option


ALWAYS_SAVED = [
    (name, kind)
    for name, kind in resume.RESUMABLE
    if name.startswith(("GradientBoosting", "HistGradientBoosting", "MiniBatch"))
    and (name, kind) not in resume.KNOWN_FAILURES
]


def test_always_saved_cases_are_the_seven_from_the_plan():
    names = {name for name, _ in ALWAYS_SAVED}
    assert names >= {
        "GradientBoostingClassifier",
        "GradientBoostingRegressor",
        "HistGradientBoostingClassifier",
        "HistGradientBoostingRegressor",
        "MiniBatchKMeans",
        "MiniBatchNMF",
        "MiniBatchDictionaryLearning",
    }


@pytest.mark.parametrize(
    "name, kind", ALWAYS_SAVED, ids=[f"{n}-{k}" for n, k in ALWAYS_SAVED]
)
def test_other_training_state_doesnt_depend_on_the_option(name, kind):
    model, _ = resume._fit(name, kind)
    without = SklearnSerializer().serialize(model)
    with_option = SklearnSerializer(include_training_state=True).serialize(model)
    without.pop("metadata"), with_option.pop("metadata")  # created_at differs
    assert without == with_option


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_option_must_be_a_bool(value):
    with pytest.raises(TypeError, match="include_training_state"):
        SklearnSerializer(include_training_state=value)
