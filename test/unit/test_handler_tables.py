"""The handler tables are built once per serializer, and stay out of pickles and copies.

`convert_to_serializable` / `convert_from_serializable` used to rebuild the handler lists
for every value they converted. `SerializerMixin._handler_tables` now builds them on first
use and keeps them on the instance.
"""

import copy
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression

from openmodels.serializers.base import SerializerMixin
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


class _Counting(SklearnSerializer):
    def __init__(self):
        super().__init__()
        self.builds = {"save": 0, "load": 0}

    def _get_serializer_handlers(self):
        self.builds["save"] += 1
        return super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        self.builds["load"] += 1
        return super()._get_deserializer_handlers()


def _fitted():
    X = np.random.RandomState(0).rand(20, 3)
    return LogisticRegression().fit(X, (X[:, 0] > 0.5).astype(int))


def test_tables_are_built_once_per_serializer():
    s = _Counting()
    data = s.serialize(_fitted())
    s.deserialize(data)
    s.deserialize(s.serialize(_fitted()))
    assert s.builds == {"save": 1, "load": 1}


def test_overriding_the_handler_lists_still_works():
    class Upper(SerializerMixin):
        def _get_serializer_handlers(self):
            return [(str, str.upper)] + super()._get_serializer_handlers()

        def _get_deserializer_handlers(self):
            return [("shout", str.lower)] + super()._get_deserializer_handlers()

    s = Upper()
    assert s.convert_to_serializable({"a": "x"}) == {"a": "X"}
    assert s.convert_from_serializable("X", "shout") == "x"


def test_first_handler_listed_for_a_tag_wins():
    class Twice(SerializerMixin):
        def _get_deserializer_handlers(self):
            return [("int", lambda v: "first")] + super()._get_deserializer_handlers()

    assert Twice().convert_from_serializable(1, "int") == "first"


def test_serializer_pickles_and_copies_after_use():
    """The cached tables hold lambdas (unpicklable) bound to the instance: they're left out
    of the state, and a copy builds its own. Pickling after use also fails if the serializer
    becomes an Exception subclass again, since exceptions pickle their whole __dict__.
    """
    s = SklearnSerializer()
    data = s.serialize(_fitted())
    assert "_handler_tables_cache" in s.__dict__

    for clone in (pickle.loads(pickle.dumps(s)), copy.deepcopy(s), copy.copy(s)):
        assert "_handler_tables_cache" not in clone.__dict__
        restored = clone.deserialize(data)
        assert restored.coef_.shape == (1, 3)
        _, load = clone._handler_tables()
        assert load["LogisticRegression"].__self__ is clone


def test_serializer_is_not_an_exception():
    assert not issubclass(SklearnSerializer, BaseException)
