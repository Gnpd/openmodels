"""Gaussian-process kernels, saved as {"kernel_type", "params"} and rebuilt by class name."""

from typing import Any, Dict, Optional

from sklearn.gaussian_process import kernels as _gp_kernels
from sklearn.gaussian_process.kernels import Kernel

from openmodels.exceptions import DeserializationError
from openmodels.serializers._registry import class_by_name
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin


class KernelSerializerMixin(SklearnTypeMixin):
    """Gaussian-process kernels, nested kernels included."""

    def convert_from_serializable(
        self, value: Any, value_type: Any = "none", value_dtype: Optional[str] = None
    ) -> Any:
        # Same for Gaussian-process kernels ({"kernel_type", "params"}): routing by content
        # covers every kernel class, and an unknown kernel raises instead of loading as a dict.
        if (
            isinstance(value, dict)
            and "kernel_type" in value
            and "params" in value
            and isinstance(value_type, str)
            and value_type != "dict"
        ):
            return self._deserialize_kernel(value)
        return super().convert_from_serializable(value, value_type, value_dtype)

    def _get_serializer_handlers(self):
        return [(Kernel, self._serialize_kernel)] + super()._get_serializer_handlers()

    def _serialize_kernel(self, kernel: Kernel) -> Dict[str, Any]:
        """
        Recursively serialize a sklearn.gaussian_process.kernels.Kernel object as its class
        name and constructor params. Params that are kernels - also inside lists, e.g.
        CompoundKernel's `kernels` - are serialized recursively; every other value goes through
        convert_to_serializable (e.g. a fitted anisotropic length_scale ndarray).
        """
        return {
            "kernel_type": type(kernel).__name__,
            "params": {
                k: self._serialize_kernel_value(v)
                for k, v in kernel.get_params(deep=False).items()
            },
        }

    def _serialize_kernel_value(self, value: Any) -> Any:
        if isinstance(value, Kernel):
            return self._serialize_kernel(value)
        if isinstance(value, (list, tuple)):
            return [self._serialize_kernel_value(v) for v in value]
        return self.convert_to_serializable(value)

    def _deserialize_kernel(self, data: Dict[str, Any]) -> Kernel:
        """
        Recursively deserialize a kernel dict back to a Kernel object. `kernel_type` comes from
        the file, so it must name a concrete Kernel class in sklearn.gaussian_process.kernels
        (looked up as an attribute of that already-imported module; nothing is imported), never
        any other callable there.
        """
        kernel_type = data.get("kernel_type")
        kernel_cls = class_by_name(_gp_kernels, kernel_type, Kernel)
        if kernel_cls is None:
            raise DeserializationError(f"Unknown kernel type '{kernel_type}'")
        return kernel_cls(
            **{
                k: self._deserialize_kernel_value(v)
                for k, v in data.get("params", {}).items()
            }
        )

    def _deserialize_kernel_value(self, value: Any) -> Any:
        if isinstance(value, dict) and "kernel_type" in value:
            return self._deserialize_kernel(value)
        if isinstance(value, list):
            return [self._deserialize_kernel_value(v) for v in value]
        return value
