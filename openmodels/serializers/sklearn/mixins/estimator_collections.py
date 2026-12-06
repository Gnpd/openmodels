"""Collections of estimators: lists, tuples and object arrays of them."""

from typing import Any, Callable, Dict, List, Union

import numpy as np
from sklearn.base import BaseEstimator

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin


class EstimatorCollectionSerializerMixin(SklearnTypeMixin):
    """Lists and object arrays of estimators (a forest's `estimators_`, a one-vs-rest's
    estimators). Its `np.ndarray` handler catches every array and hands the ones that aren't
    collections (plain and masked arrays) to NumPy's `_serialize_ndarray`."""

    # Provided by NumpySerializerMixin (an annotation only: no runtime effect).
    _serialize_ndarray: Callable[[np.ndarray], Any]

    def _node_type(self, item: Any) -> Any:
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        # Handle np.ndarray of estimators
        if (
            isinstance(item, np.ndarray)
            and item.dtype == np.dtype("O")
            and item.size > 0
            and isinstance(item.ravel()[0], BaseEstimator)
        ):
            return "estimators_collection"
        # Handle lists or tuple of estimators
        if (
            isinstance(item, (list, tuple))
            and item
            and isinstance(item[0], BaseEstimator)
        ):
            return "estimators_collection"
        return None

    def _get_serializer_handlers(self):
        return [
            (np.ndarray, self._serialize_estimators_collection)
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("estimators_collection", self._deserialize_estimators_collection)
        ] + super()._get_deserializer_handlers()

    def _serialize_estimators_collection(
        self, value: Union[np.ndarray, List[BaseEstimator]]
    ) -> Union[List[Any], Dict[str, Any]]:
        # Accept both numpy arrays and lists of estimators
        if isinstance(value, np.ndarray):
            # The value's type tag decides (see _node_type), so the payload matches it: a
            # masked array is tagged "MaskedArray" even when it holds estimators (a search's
            # cv_results_["param_clf"]), and NumPy's _serialize_ndarray writes it.
            if self._node_type(value) != "estimators_collection":
                return self._serialize_ndarray(value)
            if value.ndim == 2:
                # Gradient boosting's estimators_: a list of rows, as every file has it.
                return [
                    [self.convert_to_serializable(est) for est in row] for row in value
                ]
            # Any other shape (e.g. 1-D): its elements in order and the shape, so it loads
            # back as an array, not a list.
            return {
                "shape": list(value.shape),
                "estimators": [
                    self.convert_to_serializable(est) for est in value.ravel()
                ],
            }

        if (
            isinstance(value, (list, tuple))
            and value
            and isinstance(value[0], BaseEstimator)
        ):
            return [self.convert_to_serializable(est) for est in value]
        return value

    def _deserialize_estimators_collection(
        self, value: List[Any]
    ) -> Union[np.ndarray, List[BaseEstimator]]:
        if isinstance(value, dict) and set(value) == {"shape", "estimators"}:
            return self._deserialize_estimator_array(
                value["shape"], value["estimators"]
            )
        # Handle list of lists (array) or flat list (meta-estimator)
        if isinstance(value, list) and value:
            if isinstance(value[0], list):
                # 2D array
                arr = []
                for row in value:
                    arr.append(
                        [
                            (
                                self._deserialize_core(est)
                                if isinstance(est, dict) and "estimator_class" in est
                                else est
                            )
                            for est in row
                        ]
                    )
                return np.array(arr, dtype=object)
            else:
                # Flat list
                return [
                    (
                        self._deserialize_core(est)
                        if isinstance(est, dict) and "estimator_class" in est
                        else est
                    )
                    for est in value
                ]
        return value

    def _deserialize_estimator_array(self, shape: Any, items: Any) -> np.ndarray:
        """An object array of estimators of any shape but 2-D, from its elements in order."""
        if not (
            isinstance(shape, list)
            and all(
                isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in shape
            )
            and isinstance(items, list)
            and len(items) == int(np.prod(shape, dtype=np.int64))
        ):
            raise DeserializationError(
                "Invalid array of estimators in the model file: its elements don't fit its "
                "shape"
            )
        # Filled one by one: np.array would look inside the estimators.
        array = np.empty(len(items), dtype=object)
        for i, est in enumerate(items):
            array[i] = (
                self._deserialize_core(est)
                if isinstance(est, dict) and "estimator_class" in est
                else est
            )
        return array.reshape(shape)
