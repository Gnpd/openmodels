"""Single scikit-learn types with no family: calibrated classifiers, column selectors, DistanceMetric."""

from typing import Callable, Any, Dict, NoReturn, Optional

from sklearn.calibration import _CalibratedClassifier
from sklearn.compose import make_column_selector
from sklearn.metrics import DistanceMetric
from sklearn.metrics import _dist_metrics

import numpy as np

from openmodels.exceptions import SerializationError
from openmodels.serializers.base import SerializerMixin


def _distance_metric_name(cls: type) -> Optional[str]:
    """The metric name scikit-learn maps to a DistanceMetric class, e.g. "minkowski"."""
    for mapping_name in ("METRIC_MAPPING64", "METRIC_MAPPING32"):
        for name, metric_cls in getattr(_dist_metrics, mapping_name, {}).items():
            if metric_cls is cls:
                return name
    return None


class SklearnMiscSerializerMixin(SerializerMixin):
    """`_CalibratedClassifier`, `make_column_selector` (callable: before the generic
    function handler) and `DistanceMetric` (refused, with the metric's name to use instead).
    """

    # Provided by SklearnSerializer (an annotation only: no runtime effect).
    _deserialize_core: Callable[[Dict[str, Any]], Any]

    def _get_serializer_handlers(self):
        return [
            (_CalibratedClassifier, self._serialize_calibrated_classifier),
            # Callable, so it must come before the generic function handler in super().
            (make_column_selector, self._serialize_column_selector),
            (DistanceMetric, self._refuse_distance_metric),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("_CalibratedClassifier", self._deserialize_calibrated_classifier),
            ("make_column_selector", self._deserialize_column_selector),
        ] + super()._get_deserializer_handlers()

    def _serialize_calibrated_classifier(
        self, obj: _CalibratedClassifier
    ) -> Dict[str, Any]:
        # Serialize estimator, calibrators (list), classes, and method
        return {
            "estimator": self.convert_to_serializable(obj.estimator),
            "calibrators": self.convert_to_serializable(obj.calibrators),
            "classes": self.convert_to_serializable(obj.classes),
            "method": obj.method,
        }

    def _deserialize_calibrated_classifier(
        self, data: Dict[str, Any]
    ) -> _CalibratedClassifier:
        estimator = self._deserialize_core(data["estimator"])
        calibrators = [self._deserialize_core(c) for c in data["calibrators"]]
        classes = np.array(data["classes"])
        method = data["method"]
        return _CalibratedClassifier(
            estimator, calibrators, classes=classes, method=method
        )

    def _serialize_column_selector(
        self, selector: make_column_selector
    ) -> Dict[str, Any]:
        """
        Serialize a ColumnTransformer `make_column_selector` as its three settings. A dtype
        spec is a string ("number"), a type (np.number, float) or a list of these; types are
        written as `_serialize_type` does.
        """

        def dtype_spec(spec: Any) -> Any:
            if isinstance(spec, (list, tuple)):
                return [dtype_spec(s) for s in spec]
            if isinstance(spec, type):
                return self._serialize_type(spec)
            return spec

        return {
            "pattern": selector.pattern,
            "dtype_include": dtype_spec(selector.dtype_include),
            "dtype_exclude": dtype_spec(selector.dtype_exclude),
        }

    def _deserialize_column_selector(
        self, data: Dict[str, Any]
    ) -> make_column_selector:
        """Rebuild a `make_column_selector` from its saved settings. Only this fixed class is
        constructed, and type names go through `_deserialize_type`."""

        def dtype_spec(spec: Any) -> Any:
            if isinstance(spec, list):
                return [dtype_spec(s) for s in spec]
            if isinstance(spec, dict) and "type_name" in spec:
                return self._deserialize_type(spec)
            return spec

        return make_column_selector(
            pattern=data.get("pattern"),
            dtype_include=dtype_spec(data.get("dtype_include")),
            dtype_exclude=dtype_spec(data.get("dtype_exclude")),
        )

    def _refuse_distance_metric(self, value: DistanceMetric) -> NoReturn:
        """
        A `DistanceMetric` object (`metric=DistanceMetric.get_metric("minkowski", p=3)`) keeps
        its params only in compiled state, so it can't be saved without handing file arrays to
        unchecked Cython code on load. The same model is expressed by the metric's name plus
        `metric_params`, which saves; say so at save time, for every format (pickle would
        otherwise write a file that fails on load).
        """
        name = _distance_metric_name(type(value))
        if name == "pyfunc":
            hint = "pass the function itself as metric=..."
        else:
            hint = f"use metric={name or '<name>'!r} with its parameters in metric_params={{...}}"
        raise SerializationError(
            f"Can't serialize a DistanceMetric object ({type(value).__name__}): {hint} instead"
        )
