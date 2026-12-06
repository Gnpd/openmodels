"""
Tests for openmodels.test_helpers itself: roundtrip_fit must leave an instance with exactly the
state a loaded model has.
"""

import inspect

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from openmodels import test_helpers

rng = np.random.RandomState(0)
X = rng.rand(60, 3)
Y = X @ np.array([1.0, -2.0, 0.5])


def test_roundtrip_fit_drops_fitted_state_that_isnt_saved():
    """An attribute fit creates but openmodels doesn't save (KMeans' training-only _tol) is
    missing afterwards, as on a loaded model. Saved state is the loaded copy's."""
    plain = KMeans(n_clusters=2, n_init=1, random_state=0).fit(X)
    assert hasattr(plain, "_tol")

    model = KMeans(n_clusters=2, n_init=1, random_state=0)
    with test_helpers.roundtrip_fit(KMeans):
        model.fit(X)
    assert not hasattr(model, "_tol")
    np.testing.assert_array_equal(model.cluster_centers_, plain.cluster_centers_)
    np.testing.assert_array_equal(model.predict(X), plain.predict(X))


def test_roundtrip_fit_keeps_params_and_untouched_configuration():
    hidden = (3,)
    model = MLPRegressor(hidden_layer_sizes=hidden, max_iter=5, random_state=0)
    with test_helpers.roundtrip_fit(MLPRegressor):
        model.fit(X, Y)
    assert model.hidden_layer_sizes is hidden  # JSON would have made it a list

    scaler = StandardScaler().set_output(transform="pandas")
    with test_helpers.roundtrip_fit(StandardScaler):
        scaler.fit(X)
    assert isinstance(scaler.transform(X), pd.DataFrame)


def test_roundtrip_fit_restores_methods_and_keeps_signature():
    original_fit = KMeans.__dict__["fit"]
    with test_helpers.roundtrip_fit(KMeans):
        # scikit-learn's check_fit_score_takes_y inspects fit's signature
        params = list(inspect.signature(KMeans(n_init=1).fit).parameters)
        assert params[:2] == ["X", "y"]
    assert KMeans.__dict__["fit"] is original_fit
