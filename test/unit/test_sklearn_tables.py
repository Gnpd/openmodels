"""The estimator tables moved out of sklearn_serializer.py stay importable from it.

Released versions (up to 0.2.4) defined these names in
`openmodels.serializers.sklearn.sklearn_serializer`; they now live in `_estimators.py` (which
estimators the serializer knows) and `_attributes.py` (which attributes it saves). Code that
imports them from the old place gets the very same objects.
"""

import pytest

from openmodels.serializers.sklearn import _attributes, _estimators, sklearn_serializer
from openmodels.serializers.sklearn.mixins import losses

RE_EXPORTED = {
    "ALL_ESTIMATORS": _estimators,
    "NOT_SUPPORTED_ESTIMATORS": _estimators,
    "TESTED_VERSIONS": _estimators,
    "ATTRIBUTE_EXCEPTIONS": _attributes,
    "GENERIC_PRIVATE_ATTRIBUTES": _attributes,
    "LOSS_CLASS_REGISTRY": losses,
}


@pytest.mark.parametrize("name", sorted(RE_EXPORTED))
def test_released_names_are_re_exported(name):
    assert getattr(sklearn_serializer, name) is getattr(RE_EXPORTED[name], name)
