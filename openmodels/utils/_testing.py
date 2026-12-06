"""
Private helpers copied from scikit-learn's test utilities rather than imported: they're private
there and their shape has changed across the scikit-learn versions openmodels supports. Each one
names the file and commit it was copied from, so an upstream change can be compared directly.
Helpers scikit-learn defines in ``sklearn/utils/estimator_checks.py`` live in
``openmodels/utils/estimator_checks.py`` instead, matching that layout.
"""

import re
from functools import partial
from inspect import isfunction
from typing import Any, Optional

from sklearn import config_context


# Copied from sklearn/utils/_test_common/instance_generator.py (scikit-learn afe5bcd80).
def _get_check_estimator_ids(obj: Any) -> Optional[str]:
    """Create pytest ids for checks.

    When `obj` is an estimator, this returns the pprint version of the estimator (with
    `print_changed_only=True`). When `obj` is a function, the name of the function is returned
    with its keyword arguments.
    """
    if isfunction(obj):
        return obj.__name__
    if isinstance(obj, partial):
        if not obj.keywords:
            return obj.func.__name__
        kwstring = ",".join(["{}={}".format(k, v) for k, v in obj.keywords.items()])
        return "{}({})".format(obj.func.__name__, kwstring)
    if hasattr(obj, "get_params"):
        with config_context(print_changed_only=True):
            return re.sub(r"\s", "", str(obj))
    return None
