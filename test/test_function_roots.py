"""Which packages' functions a model file may name, per serializer.

A saved function is resolved on load only from an already-imported module under an allowed
top-level package (see SerializerMixin._deserialize_function). The shared layer allows NumPy
and SciPy (DEFAULT_FUNCTION_ROOTS); each serializer adds its own framework's package, and
SklearnSerializer also the packages of registered custom estimators.
"""

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.feature_selection import f_classif

from openmodels.exceptions import DeserializationError
from openmodels.serializers.base import DEFAULT_FUNCTION_ROOTS, SerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

F_CLASSIF = {
    "module": "sklearn.feature_selection._univariate_selection",
    "name": "f_classif",
}
LOG1P = {"module": "numpy", "name": "log1p"}


def test_shared_roots_are_numpy_and_scipy():
    assert DEFAULT_FUNCTION_ROOTS == {"numpy", "scipy"}


def test_sklearn_serializer_allows_numpy_scipy_and_sklearn():
    """The effective allowlist, unchanged by moving "sklearn" out of the shared roots."""
    assert SklearnSerializer()._allowed_function_roots() == {
        "numpy",
        "scipy",
        "sklearn",
    }


def test_custom_estimator_packages_are_added_except_main():
    in_pkg = type("Boosted", (BaseEstimator,), {"__module__": "mypkg.models"})
    in_main = type("Script", (BaseEstimator,), {"__module__": "__main__"})
    s = SklearnSerializer(custom_estimators=[("Boosted", in_pkg), ("Script", in_main)])
    assert s._allowed_function_roots() == {"numpy", "scipy", "sklearn", "mypkg"}


def test_sklearn_serializer_loads_a_sklearn_function():
    assert (
        SklearnSerializer().convert_from_serializable(F_CLASSIF, "function")
        is f_classif
    )


def test_shared_layer_doesnt_trust_sklearn():
    """A serializer built only on the shared layer loads NumPy functions, not sklearn's."""
    bare = SerializerMixin()
    assert bare.convert_from_serializable(LOG1P, "ufunc") is np.log1p
    with pytest.raises(DeserializationError, match="not allowed"):
        bare.convert_from_serializable(F_CLASSIF, "function")
