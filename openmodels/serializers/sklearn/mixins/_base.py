"""The base of every scikit-learn family mixin."""

from typing import Any, Callable, Dict, Set

from openmodels.serializers.base import SerializerMixin


class SklearnTypeMixin(SerializerMixin):
    """
    What every scikit-learn family needs, whichever families a serializer combines:

    - scikit-learn's own functions are trusted (a scorer's metric, a partial's function),
      as NumPy's mixin trusts NumPy's: the layer that knows a package grants trust in it;
    - estimators nested in a family's values (a calibrated classifier's estimator) are
      rebuilt by `SklearnSerializer._deserialize_core`, declared here once.
    """

    # Provided by SklearnSerializer (an annotation only: no runtime effect).
    _deserialize_core: Callable[[Dict[str, Any]], Any]

    def _allowed_function_roots(self) -> Set[str]:
        return super()._allowed_function_roots() | {"sklearn"}
