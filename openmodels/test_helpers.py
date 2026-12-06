"""
Test helper for running an existing scikit-learn test suite against round-tripped models:
`roundtrip_fit` replaces an estimator's fitted state with that of its saved and loaded copy
right after `fit`.
"""

import functools
from contextlib import contextmanager
from typing import Generator, Type

from sklearn.base import BaseEstimator

from openmodels import SerializationManager, SklearnSerializer

_ROUNDTRIPPABLE_METHODS = ("fit", "fit_transform", "fit_predict")


@contextmanager
def roundtrip_fit(
    *classes: Type[BaseEstimator], format_name: str = "json"
) -> Generator[None, None, None]:
    """
    Monkeypatch fit()/fit_transform()/fit_predict() on the given estimator classes so that,
    immediately after fitting, the estimator's fitted state is replaced with that of an
    openmodels serialize -> deserialize round-trip. Restores the original methods on exit.

    Only methods defined directly on the class are patched (not inherited ones), since e.g.
    TransformerMixin.fit_transform already calls self.fit(...) and would be covered by patching
    fit alone; only classes that override fit_transform/fit_predict directly need those patched.

    The fitted state is every instance attribute the fit call created or replaced: each is set
    to the loaded copy's value, or **deleted** if the loaded copy doesn't have it. So an
    attribute openmodels doesn't save is missing afterwards, exactly as on a really loaded
    model, and any later method that needs it fails. Two kinds of attribute are kept as they
    are:

    - constructor parameters: JSON has no tuple type, so e.g. a tuple-valued param would come
      back as a list, and copying it over would make the *test infrastructure* look like a
      fidelity bug in checks like check_dont_overwrite_parameters;
    - attributes the fit call left untouched (the same object before and after), such as the
      `set_output` configuration, metadata requests, or a parent estimator's callback context.
      An attribute fit mutates in place without rebinding counts as untouched, so this can't
      see it.

    Nested estimators held in parameters (e.g. a Pipeline's steps) are fitted in place and are
    only round-tripped if their own class is passed too.

    This lets sklearn's own estimator-specific test suites be reused unmodified against
    round-tripped models: any assertion they make about a fitted estimator becomes, implicitly,
    an openmodels fidelity check.
    """
    serializer = SklearnSerializer()
    manager = SerializationManager(serializer)
    originals: dict = {}

    def _roundtrip(instance, before_fit: dict) -> None:
        serialized = manager.serialize(instance, format_name=format_name)
        loaded = vars(manager.deserialize(serialized, format_name=format_name))
        params = instance.get_params(deep=False)
        for key, value in list(vars(instance).items()):
            if key in params or (key in before_fit and before_fit[key] is value):
                continue
            if key in loaded:
                setattr(instance, key, loaded[key])
            else:
                delattr(instance, key)
        for key, value in loaded.items():
            if key not in params and key not in vars(instance):
                setattr(instance, key, value)

    class _RoundtripDescriptor:
        """
        Wraps `orig` (a plain function, or a descriptor like sklearn's @available_if or a
        property) so attribute access still goes through __get__ first. This matters because
        many sklearn meta-estimators (Pipeline, FeatureAgglomeration, ...) use
        hasattr(estimator, "fit_transform")-style availability checks that rely on the
        descriptor's __get__ raising AttributeError when the method isn't actually available
        (e.g. a Pipeline whose last step has no transform()). Replacing the class attribute
        with a plain function would make it unconditionally "available", breaking that check
        for everyone who does hasattr() introspection - not just this test suite.
        """

        def __init__(self, orig):
            self._orig = orig

        def __get__(self, obj, objtype=None):
            if obj is None:
                return self
            # Raises AttributeError here (not inside the call below) if unavailable, exactly
            # like normal attribute access on the original descriptor would.
            bound_orig = self._orig.__get__(obj, objtype)

            @functools.wraps(bound_orig)
            def wrapper(*args, **kwargs):
                before_fit = dict(vars(obj))
                result = bound_orig(*args, **kwargs)
                _roundtrip(obj, before_fit)
                return result

            return wrapper

    for cls in classes:
        for method_name in _ROUNDTRIPPABLE_METHODS:
            if method_name in vars(cls):
                orig = vars(cls)[method_name]
                originals[(cls, method_name)] = orig
                setattr(cls, method_name, _RoundtripDescriptor(orig))

    try:
        yield
    finally:
        for (cls, method_name), orig in originals.items():
            setattr(cls, method_name, orig)
