"""A file's params the running scikit-learn doesn't take are dropped on load: with a warning
when the file comes from a newer version (loading there is best effort), silently otherwise
(older versions' removed params are migrated or refused elsewhere)."""

import warnings

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
y = np.array([0, 0, 1, 1])


def _nodes(data):
    """Every estimator dict in a serialized model, root first."""
    if isinstance(data, dict):
        if "estimator_class" in data:
            yield data
        for value in data.values():
            yield from _nodes(value)
    elif isinstance(data, list):
        for value in data:
            yield from _nodes(value)


def _load(model, version, **extra_params):
    data = SklearnSerializer().serialize(model)
    data["metadata"]["domain_version"] = version
    for node in _nodes(data):
        if node["estimator_class"].endswith("LogisticRegression"):
            node["params"].update(extra_params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = SklearnSerializer().deserialize(data)
    dropped = [w for w in caught if "dropped" in str(w.message)]
    return loaded, dropped


@pytest.mark.parametrize(
    "model",
    [
        LogisticRegression().fit(X, y),
        make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y),
    ],
    ids=["estimator", "nested"],
)
def test_a_newer_file_warns_about_the_params_it_drops(model):
    loaded, dropped = _load(model, "99.0.0", future_param=0.5, other_param="x")
    assert len(dropped) == 1
    message = str(dropped[0].message)
    assert "LogisticRegression" in message and "99.0.0" in message
    assert "params 'future_param', 'other_param': they were dropped" in message
    assert "future_param" not in loaded.get_params()
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_unset_params_of_a_newer_file_dont_warn():
    _, dropped = _load(
        LogisticRegression().fit(X, y),
        "99.0.0",
        future_param=None,
        announced="deprecated",
        changing="warn",
    )
    assert dropped == []


@pytest.mark.parametrize("version", ["1.0.0", None])
def test_an_older_or_unversioned_file_drops_params_silently(version):
    _, dropped = _load(LogisticRegression().fit(X, y), version, removed_param=0.5)
    assert dropped == []


def test_a_newer_file_with_only_known_params_doesnt_warn():
    _, dropped = _load(LogisticRegression().fit(X, y), "99.0.0")
    assert dropped == []


def test_one_dropped_param_is_named_in_the_singular():
    _, dropped = _load(LogisticRegression().fit(X, y), "99.0.0", future_param=0.5)
    assert "param 'future_param': it was dropped" in str(dropped[0].message)


def test_private_helper_classes_dont_warn():
    model = HistGradientBoostingClassifier(max_iter=2).fit(X, y)
    data = SklearnSerializer().serialize(model)
    data["metadata"]["domain_version"] = "99.0.0"
    for node in _nodes(data):
        if node["estimator_class"].endswith("_BinMapper"):
            node["params"]["future_param"] = 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SklearnSerializer().deserialize(data)
    assert not [w for w in caught if "dropped" in str(w.message)]
