"""Custom estimator registration for SklearnSerializer.

The logic lives in the shared `openmodels.serializers._registry`; these are its functions bound
to scikit-learn's `BaseEstimator`, under the names this module has always had.
"""

from typing import Any, Dict, Iterator, List, Tuple, Type

from sklearn.base import BaseEstimator

from openmodels.serializers._registry import (
    CustomSources,
    is_valid_class,
    iter_custom_classes,
    load_custom_classes,
    normalize_sources,
)


def is_valid_estimator(name: str, cls: Any) -> bool:
    """Check whether (name, cls) represents a valid sklearn estimator."""
    return is_valid_class(name, cls, BaseEstimator)


def normalize_estimators(estimators: CustomSources) -> List[Any]:
    """See `openmodels.serializers._registry.normalize_sources`."""
    return normalize_sources(estimators)


def iter_custom_estimators(
    custom_estimators: CustomSources,
) -> Iterator[Tuple[str, Type]]:
    """Yield every valid (name, class) pair from user-provided estimators, in order and
    without merging pairs that share a name."""
    return iter_custom_classes(custom_estimators, BaseEstimator)


def load_custom_estimators(
    custom_estimators: CustomSources,
    all_estimators: Dict[str, Type],
) -> Dict[str, Type]:
    """Convert user-provided estimators into a dictionary of valid ones."""
    return load_custom_classes(custom_estimators, all_estimators, BaseEstimator)
