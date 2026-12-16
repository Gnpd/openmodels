"""IterativeImputer's private state: saved, and rebuilt for files from before it was.

`transform` needs which features were all missing in fit (`_is_empty_feature`), the limits
imputed values are clipped to, and `imputation_sequence_`'s entries as named tuples.
"""

import warnings

import numpy as np
import pytest

# From the private module: sklearn.impute only has it behind an experimental flag before 1.10.
from sklearn.impute._iterative import IterativeImputer

from openmodels.core import SerializationManager
from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

STATE = ("_is_empty_feature", "_min_value", "_max_value")

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _data(empty: bool = True) -> np.ndarray:
    rng = np.random.RandomState(0)
    X = rng.rand(40, 4) + 0.1
    X[::5, 1] = np.nan
    X[1::7, 3] = np.nan
    if empty:
        X[:, 2] = np.nan
    return X


def _fit(X: np.ndarray, **params) -> IterativeImputer:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # "constant" before 1.8
        return IterativeImputer(max_iter=2, random_state=0, **params).fit(X)


def _as_older_file(model: IterativeImputer) -> dict:
    """`model` as openmodels saved it before 0.4: without the private state."""
    data = SklearnSerializer().serialize(model)
    for block in ("attributes", "attribute_types", "attribute_dtypes"):
        for name in STATE:
            data.get(block, {}).pop(name, None)
    return data


def _assert_same_transform(loaded, model, X):
    np.testing.assert_array_equal(loaded.transform(X), model.transform(X))


@pytest.mark.parametrize("format_name", ["json", "pickle"])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"keep_empty_features": True},
        {"initial_strategy": "constant"},
        {"min_value": 0.4, "max_value": 0.6},
        {"min_value": [0, 0.5, 0, 0.5], "max_value": [1, 0.6, 1, 0.6]},
        {"sample_posterior": True},
        {"max_iter": 0},
    ],
    ids=str,
)
def test_round_trip(params, format_name):
    X = _data()
    max_iter = params.get("max_iter")
    model = (
        IterativeImputer(max_iter=max_iter).fit(X)
        if max_iter is not None
        else _fit(X, **params)
    )
    manager = SerializationManager(SklearnSerializer())
    loaded = manager.deserialize(
        manager.serialize(model, format_name=format_name), format_name=format_name
    )
    _assert_same_transform(loaded, model, X)


@pytest.mark.parametrize(
    "params, empty",
    [
        ({}, True),
        ({}, False),
        ({"min_value": [0, 0.5, 0, 0.5], "max_value": [1, 0.6, 1, 0.6]}, True),
        ({"keep_empty_features": True}, False),
    ],
    ids=str,
)
def test_older_file_is_rebuilt(params, empty, recwarn):
    X = _data(empty)
    model = _fit(X, **params)
    recwarn.clear()
    loaded = SklearnSerializer().deserialize(_as_older_file(model))
    assert not recwarn.list
    for name in STATE:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
    _assert_same_transform(loaded, model, X)


@pytest.mark.parametrize(
    "params",
    [
        {"keep_empty_features": True},
        {"keep_empty_features": True, "initial_strategy": "constant"},
    ],
    ids=str,
)
def test_older_file_that_does_not_tell_warns(params):
    """A kept empty feature has the same statistic as one observed as 0 (or, with "constant",
    as any other)."""
    data = _as_older_file(_fit(_data(), **params))
    with pytest.warns(UserWarning, match="IterativeImputer was saved before"):
        SklearnSerializer().deserialize(data)


def test_malformed_imputation_sequence_is_rejected():
    data = SklearnSerializer().serialize(_fit(_data()))
    data["attributes"]["imputation_sequence_"][0] = [0]
    data["attribute_types"]["imputation_sequence_"] = None
    with pytest.raises(DeserializationError, match="imputation_sequence_"):
        SklearnSerializer().deserialize(data)
