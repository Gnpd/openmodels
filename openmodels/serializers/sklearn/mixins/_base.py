"""The base of every scikit-learn family mixin."""

from typing import Any, Callable, Dict, Set, Tuple

import sklearn.utils.fixes

from openmodels.serializers.base import SerializerMixin


def _denied_sklearn_functions() -> Tuple[Any, ...]:
    """scikit-learn functions never loaded, in modules that are otherwise allowed:
    extracting an archive to a path. Missing ones (other scikit-learn versions) are
    skipped. (Imported at module level: `openmodels.inspect` checks functions without any
    import.)"""
    func = getattr(sklearn.utils.fixes, "tarfile_extractall", None)
    return (func,) if func is not None else ()


class SklearnTypeMixin(SerializerMixin):
    """
    What every scikit-learn family needs, whichever families a serializer combines:

    - scikit-learn's own functions are trusted (a scorer's metric, a partial's function),
      as NumPy's mixin trusts NumPy's: the layer that knows a package grants trust in it;
    - estimators nested in a family's values (a calibrated classifier's estimator) are
      rebuilt by `SklearnSerializer._deserialize_core`, declared here once.
    """

    # Provided by SklearnSerializer (an annotation only: no runtime effect).
    _deserialize_core: Callable[[Dict[str, Any]], Any]

    def _allowed_function_roots(self) -> Set[str]:
        return super()._allowed_function_roots() | {"sklearn"}

    def _denied_function_modules(self) -> Tuple[str, ...]:
        # sklearn.datasets writes files (dump_svmlight_file), reads them and downloads
        # (fetch_*); the test utilities run Python code in subprocesses
        # (assert_run_python_script_without_output) and write temporary files. Both are
        # imported whenever scikit-learn lists its estimators.
        return super()._denied_function_modules() + (
            "sklearn.datasets",
            "sklearn.externals._arff",  # ARFF file reader and writer
            "sklearn.utils._testing",
            "sklearn.utils.estimator_checks",
        )

    def _denied_functions(self) -> Tuple[Any, ...]:
        return super()._denied_functions() + _denied_sklearn_functions()
