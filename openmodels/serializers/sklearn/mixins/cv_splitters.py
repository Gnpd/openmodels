"""Cross-validation splitters (KFold, ShuffleSplit, ...), saved under one tag, "cv_splitter"."""

import inspect
from typing import Any, Dict, List, Optional

from sklearn import model_selection as _model_selection
from sklearn.model_selection._split import (
    BaseCrossValidator,
    BaseShuffleSplit,
    _RepeatedSplits,
)

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers._registry import class_by_name
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin

# Cross-validation splitters (KFold, ShuffleSplit, RepeatedKFold, ...) all derive from one of
# these; they aren't estimators, so they get their own tag, "cv_splitter".
_SPLITTER_BASES = (BaseCrossValidator, BaseShuffleSplit, _RepeatedSplits)


def _splitter_class(name: Any) -> Optional[type]:
    """The public, concrete splitter class `sklearn.model_selection.<name>`, else None."""
    return class_by_name(_model_selection, name, _SPLITTER_BASES)


def _splitter_init_params(cls: type) -> List[str]:
    """A splitter class's named constructor params (no self, *args or **kwargs)."""
    return [
        p.name
        for p in inspect.signature(cls).parameters.values()
        if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


class CVSplitterSerializerMixin(SklearnTypeMixin):
    """Every public scikit-learn splitter, by class name and constructor params."""

    def _node_type(self, item: Any) -> Any:
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        return "cv_splitter" if isinstance(item, _SPLITTER_BASES) else None

    def _get_serializer_handlers(self):
        return [
            (_SPLITTER_BASES, self._serialize_cv_splitter)
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("cv_splitter", self._deserialize_cv_splitter)
        ] + super()._get_deserializer_handlers()

    def _serialize_cv_splitter(self, value: Any) -> Dict[str, Any]:
        """
        Serialize a scikit-learn cross-validation splitter (`cv=KFold(5, shuffle=True)`) as
        its class name and constructor params, read as scikit-learn's own repr reads them
        (`_build_repr`): the attribute of the same name, else the repeated splitters'
        `cvargs`. Only scikit-learn's public splitters are saved; they're the only ones
        `_deserialize_cv_splitter` loads.
        """
        cls = type(value)
        if _splitter_class(cls.__name__) is not cls:
            raise SerializationError(
                f"Can't serialize the cross-validation splitter {cls.__module__}."
                f"{cls.__qualname__}: only scikit-learn's public splitters "
                "(sklearn.model_selection) are supported"
            )
        cvargs = getattr(value, "cvargs", None) or {}
        params = {}
        for name in _splitter_init_params(cls):
            if hasattr(value, name):
                params[name] = getattr(value, name)
            elif name in cvargs:
                params[name] = cvargs[name]
            else:
                raise SerializationError(
                    f"Can't serialize {cls.__name__}: its parameter '{name}' isn't stored "
                    "on the object"
                )
        return self._to_typed_payload(
            "cv_splitter", {"class": cls.__name__, "params": params}
        )

    def _deserialize_cv_splitter(self, value: Any) -> Any:
        """
        Inverse of `_serialize_cv_splitter`. The class name comes from the file, so it must
        name a public splitter class of `sklearn.model_selection` (looked up on that
        already-imported module; nothing is imported), never any other class. Params the
        running scikit-learn's constructor doesn't accept (a file from another version) are
        dropped, as for estimators.
        """
        parts = self._from_typed_payload("cv_splitter", value)
        name, params = parts.get("class"), parts.get("params", {})
        cls = _splitter_class(name)
        if cls is None:
            raise DeserializationError(
                f"Unknown cross-validation splitter {name!r} in the model file"
            )
        if not isinstance(params, dict):
            raise DeserializationError(f"Invalid params for {name} in the model file")
        accepted = _splitter_init_params(cls)
        try:
            return cls(**{k: v for k, v in params.items() if k in accepted})
        except (TypeError, ValueError) as e:
            # The constructor checks its params (e.g. n_splits="x" or 1).
            raise DeserializationError(
                f"Invalid params for {name} in the model file: {e}"
            ) from e
