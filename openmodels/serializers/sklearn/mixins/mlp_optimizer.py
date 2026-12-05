"""An MLP's solver state (SGD velocities, Adam moments), for resuming training."""

from typing import Any, Dict

from sklearn.base import BaseEstimator
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer

import numpy as np

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin

# An MLP optimizer's fields, by class: what `vars()` holds on scikit-learn 1.6.1-1.9.1. "number"
# is a finite real number, "count" an integer >= 0, "arrays" a list of float arrays (one per
# weight and bias, checked against the model in `_check_mlp_optimizer`). `init` are the
# constructor's arguments; the rest are set after construction.
_OPTIMIZER_FIELDS: Dict[type, Dict[str, str]] = {
    SGDOptimizer: {
        "learning_rate_init": "number",
        "learning_rate": "number",
        "lr_schedule": "schedule",
        "momentum": "number",
        "nesterov": "bool",
        "power_t": "number",
        "velocities": "arrays",
    },
    AdamOptimizer: {
        "learning_rate_init": "number",
        "learning_rate": "number",
        "beta_1": "number",
        "beta_2": "number",
        "epsilon": "number",
        "t": "count",
        "ms": "arrays",
        "vs": "arrays",
    },
}
_OPTIMIZER_INIT = {
    SGDOptimizer: [
        "learning_rate_init",
        "lr_schedule",
        "momentum",
        "nesterov",
        "power_t",
    ],
    AdamOptimizer: ["learning_rate_init", "beta_1", "beta_2", "epsilon"],
}
_LR_SCHEDULES = {"constant", "invscaling", "adaptive"}


def _valid_optimizer_field(value: Any, kind: str) -> bool:
    if kind == "number":
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and bool(np.isfinite(value))
        )
    if kind == "count":
        return (
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            and bool(value >= 0)
        )
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "schedule":
        return isinstance(value, str) and value in _LR_SCHEDULES
    return isinstance(value, list) and all(
        isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating) for a in value
    )


class MLPOptimizerSerializerMixin(SklearnTypeMixin):
    """`SGDOptimizer`/`AdamOptimizer`, checked field by field on load."""

    def _get_serializer_handlers(self):
        return [
            ((SGDOptimizer, AdamOptimizer), self._serialize_mlp_optimizer)
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            (
                "SGDOptimizer",
                lambda v: self._deserialize_mlp_optimizer(v, SGDOptimizer),
            ),
            (
                "AdamOptimizer",
                lambda v: self._deserialize_mlp_optimizer(v, AdamOptimizer),
            ),
        ] + super()._get_deserializer_handlers()

    def _serialize_mlp_optimizer(self, value: Any) -> Dict[str, Any]:
        """
        An MLP's optimizer (`SGDOptimizer`/`AdamOptimizer`), saved only with
        `include_training_state=True`: its fields as a typed dict, so the moment and velocity
        arrays keep their dtype. Refused if it holds fields this version doesn't know (a
        scikit-learn version that changed the class), rather than saving it incompletely.
        """
        cls = type(value)
        fields = _OPTIMIZER_FIELDS.get(cls)
        if fields is None or set(vars(value)) != set(fields):
            raise SerializationError(
                f"Can't serialize the MLP optimizer {cls.__qualname__} with fields "
                f"{sorted(vars(value))}"
            )
        return self._to_typed_payload(
            "optimizer", {key: getattr(value, key) for key in fields}
        )

    def _deserialize_mlp_optimizer(self, value: Any, cls: type) -> Any:
        """
        Inverse of `_serialize_mlp_optimizer`: exactly the class's fields, each checked
        (`_OPTIMIZER_FIELDS`), then built through the constructor (with no params) and its
        running state set. Whether the arrays fit the model is checked once the model is
        complete (`_check_mlp_optimizer`).
        """
        name = cls.__name__
        parts = self._from_typed_payload("optimizer", value)
        fields = _OPTIMIZER_FIELDS[cls]
        if set(parts) != set(fields):
            raise DeserializationError(
                f"Invalid {name} in the model file: expected the fields {sorted(fields)}"
            )
        for key, kind in fields.items():
            if not _valid_optimizer_field(parts[key], kind):
                raise DeserializationError(
                    f"Invalid {name} in the model file: bad {key} {parts[key]!r}"[:200]
                )
        optimizer = cls([], **{key: parts[key] for key in _OPTIMIZER_INIT[cls]})
        for key in fields:
            if key not in _OPTIMIZER_INIT[cls]:
                setattr(optimizer, key, parts[key])
        return optimizer

    @staticmethod
    def _check_mlp_optimizer(model: BaseEstimator) -> None:
        """
        An MLP optimizer updates `coefs_ + intercepts_` pairwise with its arrays (`zip`), so
        a missing, extra or differently shaped array would make NumPy skip or broadcast an
        update and train a wrong model without an error. One array per parameter, in order,
        each its parameter's shape.
        """
        optimizer = getattr(model, "_optimizer", None)
        if not isinstance(model, BaseMultilayerPerceptron) or optimizer is None:
            return
        params = list(getattr(model, "coefs_", [])) + list(
            getattr(model, "intercepts_", [])
        )
        expected = [np.shape(p) for p in params]
        names = (
            ("ms", "vs") if isinstance(optimizer, AdamOptimizer) else ("velocities",)
        )
        for name in names:
            shapes = [np.shape(a) for a in getattr(optimizer, name)]
            if shapes != expected:
                raise DeserializationError(
                    f"{type(model).__name__}._optimizer.{name} has shapes {shapes}, "
                    f"expected the weights' and biases' {expected}; the file is corrupt or "
                    "was crafted."
                )
