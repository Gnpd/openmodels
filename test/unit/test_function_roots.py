"""Which packages' functions a model file may name, per serializer.

A saved function is resolved on load only from an already-imported module under an allowed
top-level package (see `_function_allowlist.resolve_function`). Each layer adds its own
library's package through `_allowed_function_roots`, the way it adds its handlers: none for
the bare engine, "numpy" and "scipy" for their mixins, "sklearn" for SklearnSerializer, which
also adds the packages of registered custom estimators.
"""

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.feature_selection import f_classif

from openmodels.exceptions import DeserializationError
from openmodels.serializers.base import SerializerMixin
from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.mixins.scipy import ScipySerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

F_CLASSIF = {
    "module": "sklearn.feature_selection._univariate_selection",
    "name": "f_classif",
}
LOG1P = {"module": "numpy", "name": "log1p"}


class Shared(NumpySerializerMixin, ScipySerializerMixin):
    """A serializer built only on the shared layer."""


@pytest.mark.parametrize(
    "serializer, roots",
    [
        (SerializerMixin(), set()),
        (NumpySerializerMixin(), {"numpy"}),
        (ScipySerializerMixin(), {"scipy"}),
        (Shared(), {"numpy", "scipy"}),
    ],
    ids=["engine", "numpy", "scipy", "shared"],
)
def test_each_layer_adds_its_own_root(serializer, roots):
    assert serializer._allowed_function_roots() == roots


def test_module_candidates_keep_numpy_first():
    """The order decides which module a function without __module__ is saved under."""
    assert Shared()._function_module_candidates() == ("numpy", "scipy.special")
    assert SklearnSerializer()._function_module_candidates() == (
        "numpy",
        "scipy.special",
    )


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
    shared = Shared()
    assert shared.convert_from_serializable(LOG1P, "ufunc") is np.log1p
    with pytest.raises(DeserializationError, match="not allowed"):
        shared.convert_from_serializable(F_CLASSIF, "function")


def test_bare_engine_trusts_no_package():
    with pytest.raises(DeserializationError, match="not allowed"):
        SerializerMixin()._deserialize_function(LOG1P)


def test_every_sklearn_mixin_trusts_sklearn():
    """The "sklearn" root comes from SklearnTypeMixin, so a family mixin works alone: a bare
    ScorerSerializerMixin loads a scorer whose metric is a scikit-learn function."""
    from sklearn.metrics import f1_score, make_scorer

    from openmodels.serializers.sklearn.mixins.scorers import ScorerSerializerMixin

    scorers = ScorerSerializerMixin()
    assert scorers._allowed_function_roots() == {"sklearn"}
    saved = scorers.convert_to_serializable(make_scorer(f1_score))
    assert scorers.convert_from_serializable(saved, "_Scorer")._score_func is f1_score
