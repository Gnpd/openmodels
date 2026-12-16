"""Scorers: `make_scorer(...)`/`get_scorer(name)` objects and TunedThresholdClassifierCV's curve scorer."""

from typing import Any, Dict, Optional

from sklearn.metrics import get_scorer, get_scorer_names, make_scorer
from sklearn.metrics._scorer import _CurveScorer, _Scorer

from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin

# What a scorer (make_scorer(...), get_scorer(name)) holds on scikit-learn 1.6.1-1.10.0. The
# first four are saved; 1.6/1.7's _deprecation_msg is only the text of a warning for deprecated
# scorer names, so it isn't. Anything else (e.g. _metadata_request from set_score_request) would
# be lost, so such a scorer is refused at save.
_SCORER_SAVED_STATE = {"_score_func", "_sign", "_kwargs", "_response_method"}
_SCORER_IGNORED_STATE = {"_deprecation_msg"}


class ScorerSerializerMixin(SklearnTypeMixin):
    """`_Scorer` and `_CurveScorer` (siblings: their order doesn't matter)."""

    def _get_serializer_handlers(self):
        return [
            (_CurveScorer, self._serialize_curve_scorer),
            (_Scorer, self._serialize_scorer),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        return [
            ("_CurveScorer", self._deserialize_curve_scorer),
            ("_Scorer", self._deserialize_scorer),
        ] + super()._get_deserializer_handlers()

    def _serialize_curve_scorer(self, scorer: _CurveScorer) -> Dict[str, Any]:
        # Find the scorer name in sklearn.metrics.get_scorer_names()
        score_func = None
        for name in get_scorer_names():
            try:
                registered = get_scorer(name)
                # Compare function and kwargs
                if (
                    hasattr(registered, "_score_func")
                    and registered._score_func == scorer._score_func
                    and getattr(registered, "_kwargs", {})
                    == getattr(scorer, "_kwargs", {})
                ):
                    score_func = name
                    break
            except Exception:
                continue

        return {
            "score_func": score_func,
            "sign": scorer._sign,
            "kwargs": self.convert_to_serializable(scorer._kwargs),
            "thresholds": self.convert_to_serializable(scorer._thresholds),
            "response_method": scorer._response_method,
        }

    def _deserialize_curve_scorer(self, data: Dict[str, Any]) -> Optional[_CurveScorer]:
        """
        A `_CurveScorer` is saved by the name of the registered scorer it matches, for older
        readers. `TunedThresholdClassifierCV` rebuilds its own from `scoring` on load anyway
        (`_load_hooks.rebuild_tuned_threshold_curve_scorer`), so one that matches no
        registered scorer (`scoring=make_scorer(...)`, saved with a null name) loads as None
        and is rebuilt there.
        """
        score_func_name = data.get("score_func") if isinstance(data, dict) else None
        if score_func_name is None:
            return None
        if score_func_name not in get_scorer_names():
            raise DeserializationError(
                f"Unknown scorer {score_func_name!r} in the model file"
            )
        return _CurveScorer.from_scorer(
            get_scorer(score_func_name),
            response_method=data.get("response_method", "predict"),
            thresholds=data.get("thresholds"),
        )

    def _serialize_scorer(self, scorer: _Scorer) -> Dict[str, Any]:
        """
        Serialize a scorer (`make_scorer(fbeta_score, beta=2)`, `get_scorer("roc_auc")`) as a
        typed dict of its metric function, sign, kwargs and response method, the arguments
        `make_scorer` rebuilds it from. The function must be one `_deserialize_function` can
        load, as for a `partial`. Only scikit-learn's own scorer class is saved: a subclass may
        score differently, and state a scorer gains beyond those four (a metadata request
        from `set_score_request`) would be lost.
        """
        if type(scorer) is not _Scorer:
            raise SerializationError(
                f"Can't serialize the scorer {type(scorer).__qualname__}: only scorers made "
                "by sklearn.metrics.make_scorer or get_scorer are supported"
            )
        extra = set(vars(scorer)) - _SCORER_SAVED_STATE - _SCORER_IGNORED_STATE
        if extra == {"_metadata_request"}:
            raise SerializationError(
                f"Can't serialize {scorer!r}: its metadata request (set_score_request) "
                "isn't saved; save the model without it and request the metadata again "
                "after loading"
            )
        if extra:
            raise SerializationError(
                f"Can't serialize {scorer!r}: it holds state that isn't saved "
                f"({', '.join(sorted(extra))})"
            )
        parts = {
            "score_func": scorer._score_func,
            "sign": scorer._sign,
            "kwargs": dict(scorer._kwargs),
            "response_method": scorer._response_method,
        }
        typed = self._to_typed_payload("scorer", parts)
        types = typed["types"]
        func_type = types["dict"]["score_func"] if isinstance(types, dict) else None
        if func_type not in self._function_tags():
            raise SerializationError(
                f"Can't serialize {scorer!r}: its metric must be a function, not "
                f"{type(scorer._score_func).__name__}"
            )
        return typed

    def _deserialize_scorer(self, value: Any) -> _Scorer:
        """
        Inverse of `_serialize_scorer`, through the public `make_scorer`. The function goes
        through the function allowlist, after checking its tag so the file can't make it some
        other callable; the kwargs are the file's, passed to the metric when scoring, as a
        `partial`'s are.
        """
        types = value.get("types") if isinstance(value, dict) else None
        part_types = types.get("dict") if isinstance(types, dict) else None
        func_type = (
            part_types.get("score_func") if isinstance(part_types, dict) else None
        )
        if func_type not in self._function_tags():
            raise DeserializationError(
                f"Invalid scorer in the model file (metric type {func_type!r})"
            )
        parts = self._from_typed_payload("scorer", value)
        score_func, sign, kwargs, response_method = (
            parts.get("score_func"),
            parts.get("sign"),
            parts.get("kwargs", {}),
            parts.get("response_method", "predict"),
        )
        if (
            not callable(score_func)
            or sign not in (1, -1)
            or isinstance(sign, bool)
            or not isinstance(kwargs, dict)
            or not all(isinstance(k, str) for k in kwargs)
        ):
            raise DeserializationError("Invalid scorer in the model file")
        try:
            return make_scorer(
                score_func,
                response_method=response_method,
                greater_is_better=sign == 1,
                **kwargs,
            )
        except (TypeError, ValueError) as e:  # InvalidParameterError is a ValueError
            raise DeserializationError(f"Invalid scorer in the model file: {e}") from e
