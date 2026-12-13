"""SplineTransformer on a constant feature: its splines, whose knots are all the same, load, and
`_unique_knot_mask` (scikit-learn 1.10+) is rebuilt from the knots."""

import numpy as np
import pytest
from sklearn.preprocessing import SplineTransformer

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


@pytest.mark.parametrize("extrapolation", ["constant", "periodic"])
def test_knot_mask_is_rebuilt(extrapolation):
    X = np.random.RandomState(0).rand(30, 3)
    X[:, 1] = 0.3  # constant: all its knots are the same
    model = SplineTransformer(n_knots=5, extrapolation=extrapolation).fit(X)
    data = SklearnSerializer().serialize(model)
    assert "_unique_knot_mask" not in data["attributes"]

    loaded = SklearnSerializer().deserialize(data)
    assert loaded._unique_knot_mask.tolist() == [False, True, False]
    if hasattr(model, "_unique_knot_mask"):
        np.testing.assert_array_equal(loaded._unique_knot_mask, model._unique_knot_mask)
    # Equal NaNs: what the constant feature gives below 1.10 (zeros from it on).
    np.testing.assert_array_equal(loaded.transform(X), model.transform(X))


@pytest.mark.parametrize(
    "change",
    [
        {"c": [[1.0]]},  # fewer coefficients than the knots and degree need
        {"k": 50},  # degree too high for the knots
        {"k": -1},
        {"t": []},
        {"t": [float("nan")] * 11},
        {"t": [float("inf")] * 11},
        {"t": [0.3]},
    ],
    ids=str,
)
def test_crafted_spline_with_equal_knots_is_rejected(change):
    """Equal knots skip only SciPy's check that they differ: the others protect its compiled
    evaluation."""
    model = SplineTransformer(n_knots=5).fit(np.full((30, 1), 0.3))
    data = SklearnSerializer().serialize(model)
    data["attributes"]["bsplines_"][0].update(change)
    with pytest.raises(DeserializationError, match="Invalid BSpline"):
        SklearnSerializer().deserialize(data)
