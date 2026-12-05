"""The save order of the type handlers, and the uniqueness of the load tags.

At save, `convert_to_serializable` walks `_get_serializer_handlers()` and the first
`isinstance` match wins. That list is assembled through the MRO (each class returns
`[its handlers] + super()...`), so the order is never written down in one place. These
tests state the rules it must follow:

- No shadowing: a handler is never preceded by one for the same type or a base class of
  it, which would make it unreachable. The few intended exceptions are listed, each with
  its reason, and the list must match exactly, so a new one, or a fixed one, fails here.
- `Callable` comes last: classes and NumPy functions are callable too.
- Load tags are unique: at load, the first matching tag wins, so a duplicate loses silently.
- The MRO of `SklearnSerializer` is pinned: its base-class list is the save order, so any
  change to it shows up as a diff of `test_sklearn_serializer_mro`.
"""

import typing
from collections.abc import Callable

import numpy as np
import pytest

from openmodels.serializers.base import SerializerMixin
from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.mixins.scipy import ScipySerializerMixin
from openmodels.serializers.sklearn.mixins._base import SklearnTypeMixin
from openmodels.serializers.sklearn.mixins.birch import BirchSerializerMixin
from openmodels.serializers.sklearn.mixins.cv_splitters import CVSplitterSerializerMixin
from openmodels.serializers.sklearn.mixins.estimator_collections import (
    EstimatorCollectionSerializerMixin,
)
from openmodels.serializers.sklearn.mixins.kernels import KernelSerializerMixin
from openmodels.serializers.sklearn.mixins.losses import LossSerializerMixin
from openmodels.serializers.sklearn.mixins.misc import SklearnMiscSerializerMixin
from openmodels.serializers.sklearn.mixins.mlp_optimizer import (
    MLPOptimizerSerializerMixin,
)
from openmodels.serializers.sklearn.mixins.scorers import ScorerSerializerMixin
from openmodels.serializers.sklearn.mixins.trees import TreeSerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

# Allowed (earlier type, later type) pairs, by type name.
# SklearnSerializer's estimators collection handler catches every ndarray first, and
# falls back to NumpySerializerMixin's _serialize_ndarray for plain and masked arrays: intended.
_NDARRAY = ("ndarray", "ndarray")
# Float64DType is a np.dtype subclass, so its entry never runs. Harmless (both call str);
# dead code, to drop when the NumPy handlers move. The "Float64DType" load tag stays.
_DTYPE = ("dtype", "Float64DType")

EXPECTED_SHADOWED = {
    SerializerMixin: set(),
    NumpySerializerMixin: {_DTYPE},
    ScipySerializerMixin: set(),
    SklearnTypeMixin: set(),
    TreeSerializerMixin: set(),
    EstimatorCollectionSerializerMixin: set(),
    BirchSerializerMixin: set(),
    LossSerializerMixin: set(),
    KernelSerializerMixin: set(),
    ScorerSerializerMixin: set(),
    SklearnMiscSerializerMixin: set(),
    CVSplitterSerializerMixin: set(),
    MLPOptimizerSerializerMixin: set(),
    SklearnSerializer: {_NDARRAY, _DTYPE},
}

SERIALIZERS = list(EXPECTED_SHADOWED)


def _types(entry):
    """The classes a (type, handler) entry matches. base.py registers `typing.Callable`,
    an alias that works with isinstance but isn't a class for issubclass; it's replaced by
    the `collections.abc.Callable` it stands for."""
    typ = entry[0]
    types = typ if isinstance(typ, tuple) else (typ,)
    return tuple(Callable if t is typing.Callable else t for t in types)


def shadowed_pairs(handlers):
    """Every (earlier, later) pair of type names where the later handler's type is the same
    as, or a subclass of, an earlier handler's type, so that the later one is unreachable.
    """
    pairs = set()
    for i, earlier in enumerate(handlers):
        for later in handlers[i + 1 :]:
            for e in _types(earlier):
                for t in _types(later):
                    if issubclass(t, e):
                        pairs.add((e.__name__, t.__name__))
    return pairs


@pytest.mark.parametrize("cls", SERIALIZERS, ids=lambda c: c.__name__)
def test_no_unexpected_shadowing(cls):
    handlers = cls()._get_serializer_handlers()
    assert shadowed_pairs(handlers) == EXPECTED_SHADOWED[cls]


@pytest.mark.parametrize("cls", SERIALIZERS, ids=lambda c: c.__name__)
def test_callable_handler_is_last(cls):
    handlers = cls()._get_serializer_handlers()
    assert _types(handlers[-1]) == (Callable,)
    assert all(Callable not in _types(h) for h in handlers[:-1])


@pytest.mark.parametrize("cls", SERIALIZERS, ids=lambda c: c.__name__)
def test_load_tags_are_unique(cls):
    tags = [tag for tag, _ in cls()._get_deserializer_handlers()]
    duplicates = sorted({t for t in tags if tags.count(t) > 1})
    assert duplicates == []


def test_shadowing_check_catches_a_misordered_list():
    """The check itself works: putting Callable before type (classes are callable), or
    ndarray before MaskedArray (a masked array is an ndarray), is reported."""
    assert ("Callable", "type") in shadowed_pairs([(Callable, str), (type, str)])
    assert ("ndarray", "MaskedArray") in shadowed_pairs(
        [(np.ndarray, str), (np.ma.MaskedArray, str)]
    )


def test_sklearn_serializer_mro():
    """The base-class list, and so the save order after the class's own handlers. Changing
    it is allowed, but must be deliberate: update this list in the same commit."""
    assert [c.__name__ for c in SklearnSerializer.__mro__] == [
        "SklearnSerializer",
        "ModelSerializer",
        "Protocol",
        "Generic",
        "TreeSerializerMixin",
        "EstimatorCollectionSerializerMixin",
        "BirchSerializerMixin",
        "LossSerializerMixin",
        "KernelSerializerMixin",
        "ScorerSerializerMixin",
        "SklearnMiscSerializerMixin",
        "CVSplitterSerializerMixin",
        "MLPOptimizerSerializerMixin",
        "SklearnTypeMixin",
        "NumpySerializerMixin",
        "ScipySerializerMixin",
        "SerializerMixin",
        "object",
    ]
