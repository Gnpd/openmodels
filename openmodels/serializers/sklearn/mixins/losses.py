"""scikit-learn's loss objects (`BaseLoss`): saved by class name, rebuilt from `LOSS_CLASS_REGISTRY`."""

import functools
import inspect
from typing import Any, Dict

from sklearn._loss.loss import (
    AbsoluteError,
    BaseLoss,
    ExponentialLoss,
    HalfBinomialLoss,
    HalfGammaLoss,
    HalfMultinomialLoss,
    HalfPoissonLoss,
    HalfSquaredError,
    HalfTweedieLoss,
    HalfTweedieLossIdentity,
    HuberLoss,
    PinballLoss,
)

from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin

LOSS_CLASS_REGISTRY = {
    "AbsoluteError": AbsoluteError,
    "ExponentialLoss": ExponentialLoss,
    "HalfBinomialLoss": HalfBinomialLoss,
    "HalfGammaLoss": HalfGammaLoss,
    "HalfMultinomialLoss": HalfMultinomialLoss,
    "HalfPoissonLoss": HalfPoissonLoss,
    "HalfSquaredError": HalfSquaredError,
    "HalfTweedieLoss": HalfTweedieLoss,
    "HalfTweedieLossIdentity": HalfTweedieLossIdentity,
    "HuberLoss": HuberLoss,
    "PinballLoss": PinballLoss,
}

# Loss constructor args that aren't fitted state: the array API namespace and device
# (scikit-learn >= 1.9). Never saved; older scikit-learn constructors reject them.
_LOSS_RUNTIME_ARGS = {"xp", "device"}


class LossSerializerMixin(SklearnTypeMixin):
    """Gradient boosting's and GLMs' loss objects."""

    def _get_serializer_handlers(self):
        return [(BaseLoss, self._serialize_loss)] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            (loss_name, functools.partial(self._deserialize_loss, loss_name=loss_name))
            for loss_name in LOSS_CLASS_REGISTRY.keys()
        ] + super()._get_deserializer_handlers()

    def _serialize_loss(self, value: BaseLoss) -> Dict[str, Any]:
        """
        Serialize a scikit-learn loss object as its constructor parameters.

        Some parameters (`PinballLoss`'s `quantile`, `HuberLoss`'s `delta`, `HalfTweedieLoss`'s
        `power`) are kept only on the loss's compiled `closs` object, not as Python attributes,
        so they're read from there when the attribute is missing. The array API runtime args
        aren't saved (see `_LOSS_RUNTIME_ARGS`).
        """
        closs = getattr(value, "closs", None)
        params = {}
        for k in inspect.signature(type(value).__init__).parameters:
            if k == "self" or k in _LOSS_RUNTIME_ARGS:
                continue
            v = getattr(value, k, None)
            if v is None and closs is not None:
                v = getattr(closs, k, None)
            params[k] = v
        return {"params": params}

    def _deserialize_loss(self, value: Dict[str, Any], loss_name: str) -> BaseLoss:
        """
        Rebuild a loss from its saved constructor parameters, keeping only those the running
        scikit-learn accepts (a file may come from another version). A parameter saved as
        null whose constructor default isn't None (`quantile` in files written before 0.3.0)
        falls back to the default; estimators that own a loss rebuild it from their own params
        afterwards anyway (`_load_hooks`).
        """
        loss_cls = LOSS_CLASS_REGISTRY[loss_name]
        accepted = inspect.signature(loss_cls.__init__).parameters
        params = {
            k: v
            for k, v in (value.get("params") or {}).items()
            if k in accepted
            and k not in _LOSS_RUNTIME_ARGS
            and not (v is None and accepted[k].default is not None)
        }
        return loss_cls(**params)
