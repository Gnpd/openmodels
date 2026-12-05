"""
Scorer objects as params (`scoring=make_scorer(fbeta_score, beta=2)`, `get_scorer("roc_auc")`):
saved as their metric function (through the function allowlist), sign, kwargs and response
method, and rebuilt with `make_scorer`. Before this, any model holding one couldn't be saved
(BUG_AUDIT #16/#28 leftover).

`TunedThresholdClassifierCV` also keeps a `_CurveScorer` built from `scoring`, which `predict`
reads (`pos_label`); it's rebuilt on load from the loaded `scoring`, as `fit` builds it.
"""

import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import (
    LogisticRegression,
    LogisticRegressionCV,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    get_scorer,
    make_scorer,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.metrics._scorer import _Scorer
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TunedThresholdClassifierCV,
)

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.format_registry import FormatRegistry

FORMATS = sorted(FormatRegistry._converters)

X_IRIS, y_IRIS = load_iris(return_X_y=True)
X_BIN, y_BIN = X_IRIS[y_IRIS < 2], y_IRIS[y_IRIS < 2]
X_REG, y_REG = make_regression(80, 4, noise=5.0, random_state=0)


def _round_trip(model, format_name):
    manager = SerializationManager(SklearnSerializer())
    return manager.deserialize(manager.serialize(model, format_name), format_name)


def _same_scorer(loaded, original):
    assert type(loaded) is _Scorer
    assert loaded._score_func is original._score_func
    assert loaded._sign == original._sign
    assert loaded._response_method == original._response_method
    assert loaded._kwargs.keys() == original._kwargs.keys()
    for key, value in original._kwargs.items():
        np.testing.assert_array_equal(loaded._kwargs[key], value)
        assert type(loaded._kwargs[key]) is type(value)


SCORERS = {
    "fbeta": make_scorer(fbeta_score, beta=2),
    "loss": make_scorer(mean_squared_error, greater_is_better=False),
    "response_tuple": make_scorer(
        roc_auc_score, response_method=("decision_function", "predict_proba")
    ),
    "registered": get_scorer("roc_auc"),
    "array_kwarg": make_scorer(f1_score, average="macro", labels=np.array([0, 1])),
}


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("key", SCORERS)
def test_scorer_param_round_trips(key, format_name):
    scorer = SCORERS[key]
    if key == "loss":
        model = GridSearchCV(Ridge(), {"alpha": [0.1, 10.0]}, scoring=scorer, cv=3)
        X, y = X_REG, y_REG
    else:
        model = GridSearchCV(
            LogisticRegression(max_iter=500), {"C": [0.01, 1.0]}, scoring=scorer, cv=3
        )
        X, y = X_BIN, y_BIN
    model.fit(X, y)

    loaded = _round_trip(model, format_name)

    _same_scorer(loaded.scoring, scorer)
    assert loaded.score(X, y) == model.score(X, y)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    refit = clone(loaded).fit(X, y)
    assert refit.best_params_ == model.best_params_
    assert refit.best_score_ == model.best_score_


@pytest.mark.parametrize("format_name", FORMATS)
def test_multimetric_scoring_with_scorer_objects(format_name):
    scoring = {"f2": make_scorer(fbeta_score, beta=2), "acc": "accuracy"}
    model = RandomizedSearchCV(
        LogisticRegression(max_iter=500),
        {"C": [0.01, 0.1, 1.0]},
        n_iter=2,
        scoring=scoring,
        refit="f2",
        cv=3,
        random_state=0,
    ).fit(X_BIN, y_BIN)

    loaded = _round_trip(model, format_name)

    _same_scorer(loaded.scoring["f2"], scoring["f2"])
    assert loaded.scoring["acc"] == "accuracy"
    assert loaded.score(X_BIN, y_BIN) == model.score(X_BIN, y_BIN)
    assert clone(loaded).fit(X_BIN, y_BIN).best_params_ == model.best_params_


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "model, X, y",
    [
        (
            LogisticRegressionCV(
                Cs=3, cv=3, scoring=make_scorer(fbeta_score, beta=2), max_iter=500
            ),
            X_BIN,
            y_BIN,
        ),
        (
            RidgeCV(scoring=make_scorer(mean_squared_error, greater_is_better=False)),
            X_REG,
            y_REG,
        ),
    ],
    ids=["LogisticRegressionCV", "RidgeCV"],
)
def test_cv_estimators_with_scorer(model, X, y, format_name):
    model = clone(model).fit(X, y)
    loaded = _round_trip(model, format_name)

    _same_scorer(loaded.scoring, model.scoring)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded.score(X, y) == model.score(X, y)
    np.testing.assert_array_equal(clone(loaded).fit(X, y).predict(X), model.predict(X))


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "scoring",
    [
        "balanced_accuracy",
        make_scorer(fbeta_score, beta=2),
        # predict reads pos_label from the curve scorer: a saved name would lose it.
        make_scorer(fbeta_score, beta=2, pos_label=0),
    ],
    ids=["registered_name", "make_scorer", "make_scorer_pos_label"],
)
def test_tuned_threshold_classifier_with_scorer(scoring, format_name):
    model = TunedThresholdClassifierCV(
        LogisticRegression(max_iter=500), scoring=scoring, cv=3
    ).fit(X_BIN, y_BIN)

    loaded = _round_trip(model, format_name)

    np.testing.assert_array_equal(loaded.predict(X_BIN), model.predict(X_BIN))
    assert loaded._curve_scorer._get_pos_label() == model._curve_scorer._get_pos_label()
    assert loaded._curve_scorer._kwargs == model._curve_scorer._kwargs
    np.testing.assert_array_equal(
        clone(loaded).fit(X_BIN, y_BIN).predict(X_BIN), model.predict(X_BIN)
    )


# ---- refused at save ----


def test_scorer_subclass_is_refused():
    class MyScorer(_Scorer):
        pass

    scorer = MyScorer(fbeta_score, 1, {"beta": 2}, "predict")
    with pytest.raises(SerializationError, match="MyScorer"):
        SklearnSerializer().serialize(GridSearchCV(Ridge(), {}, scoring=scorer))


def test_scorer_with_metadata_request_is_refused():
    with sklearn.config_context(enable_metadata_routing=True):
        scorer = make_scorer(fbeta_score, beta=2).set_score_request(sample_weight=True)
        with pytest.raises(SerializationError, match="set_score_request"):
            SklearnSerializer().serialize(
                GridSearchCV(LogisticRegression(), {}, scoring=scorer)
            )


class _CallableMetric:
    def __call__(self, y_true, y_pred):
        return 0.0


def test_scorer_of_a_callable_object_is_refused():
    scorer = make_scorer(_CallableMetric())
    with pytest.raises(SerializationError, match="_CallableMetric"):
        SklearnSerializer().serialize(GridSearchCV(Ridge(), {}, scoring=scorer))


# ---- crafted files ----


def _saved_scoring():
    serializer = SklearnSerializer()
    data = serializer.serialize(
        GridSearchCV(Ridge(), {}, scoring=make_scorer(fbeta_score, beta=2))
    )
    assert data["param_types"]["scoring"] == "_Scorer"
    return serializer, data


@pytest.mark.parametrize(
    "tamper",
    [
        # The function reference becomes a plain dict, not a function tag.
        lambda p: p["types"]["dict"].__setitem__("score_func", "dict"),
        # A function outside the allowlist.
        lambda p: p["scorer"]["score_func"].update(module="os", name="system"),
        lambda p: p["scorer"].__setitem__("sign", 5),
        lambda p: p["scorer"].__setitem__("response_method", "fit"),
        lambda p: p["scorer"].__setitem__("kwargs", ["beta", 2]),
        lambda p: p.__setitem__("scorer", "fbeta"),
    ],
    ids=[
        "score_func_not_a_function",
        "function_not_allowed",
        "bad_sign",
        "bad_response_method",
        "kwargs_not_a_dict",
        "payload_not_a_dict",
    ],
)
def test_crafted_scorer_is_rejected(tamper):
    serializer, data = _saved_scoring()
    tamper(data["params"]["scoring"])
    with pytest.raises(DeserializationError):
        serializer.deserialize(data)
