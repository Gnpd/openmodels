"""NumPy and SciPy mixins live in `openmodels.serializers.mixins`, one module each.

Up to 0.3 they were defined in `openmodels.serializers.base`, which still exposes them: lazily,
through a module `__getattr__`, because the mixin modules import `SerializerMixin` from `base`.
"""

import pytest

from openmodels.serializers import base
from openmodels.serializers.mixins import numpy as numpy_mixins
from openmodels.serializers.mixins import scipy as scipy_mixins


@pytest.mark.parametrize(
    "name, module",
    [("NumpySerializerMixin", numpy_mixins), ("ScipySerializerMixin", scipy_mixins)],
)
def test_base_still_exposes_the_moved_mixins(name, module):
    assert getattr(base, name) is getattr(module, name)
    namespace = {}
    exec(f"from openmodels.serializers.base import {name}", namespace)
    assert namespace[name] is getattr(module, name)


def test_base_raises_attribute_error_for_unknown_names():
    with pytest.raises(AttributeError, match="no attribute 'Nope'"):
        base.Nope


def test_each_mixin_subclasses_the_engine():
    for mixin in (numpy_mixins.NumpySerializerMixin, scipy_mixins.ScipySerializerMixin):
        assert mixin.__mro__[1] is base.SerializerMixin
