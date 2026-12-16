"""Which scikit-learn estimators the serializer knows, and which versions it was tested with.

`ALL_ESTIMATORS` is the built-in registry `SklearnSerializer` resolves classes from (custom
estimators are added per instance, see `openmodels.serializers._registry`): every public
estimator scikit-learn's `all_estimators()` discovers, plus the private ones fitted estimators
hold as attributes.
"""

import warnings
from typing import List, Optional, Tuple, Type

import sklearn
from sklearn.base import BaseEstimator
from sklearn.calibration import _SigmoidCalibration
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.gaussian_process._gpc import _BinaryGaussianProcessClassifierLaplace
from sklearn.impute._iterative import IterativeImputer
from sklearn.multiclass import _ConstantPredictor
from sklearn.utils.discovery import all_estimators

ALL_ESTIMATORS = {
    name: cls for name, cls in all_estimators() if issubclass(cls, BaseEstimator)
}
# add extra private estimators to ALL_ESTIMATORS
ALL_ESTIMATORS["_BinMapper"] = _BinMapper
ALL_ESTIMATORS["_SigmoidCalibration"] = _SigmoidCalibration
ALL_ESTIMATORS["_BinaryGaussianProcessClassifierLaplace"] = (
    _BinaryGaussianProcessClassifierLaplace
)
ALL_ESTIMATORS["_ConstantPredictor"] = _ConstantPredictor
# Experimental before scikit-learn 1.10: all_estimators() lists it there only if
# sklearn.experimental.enable_iterative_imputer was imported before openmodels.
ALL_ESTIMATORS["IterativeImputer"] = IterativeImputer
try:  # CalibratedClassifierCV(method="temperature"), scikit-learn >= 1.8
    from sklearn.calibration import _TemperatureScaling

    ALL_ESTIMATORS["_TemperatureScaling"] = _TemperatureScaling
except ImportError:
    pass

TESTED_VERSIONS = ["1.6.1", "1.7.2", "1.8.0", "1.9.1", "1.10.0"]

NOT_SUPPORTED_ESTIMATORS: list[str] = [
    # Regressors: all regressors work!! Hurray!
    # Classifiers: all classifiers work!! Hurray!
    # Clusters: all clusters work!! Hurray!
    # Transformers: all transformers work!! Hurray!
    # Others: all others work!! Hurray!
]


def supported_estimators(
    type_filter: Optional[str] = None,
) -> List[Tuple[str, Type[BaseEstimator]]]:
    """scikit-learn's `all_estimators(type_filter)`, without `NOT_SUPPORTED_ESTIMATORS`."""
    return [
        (name, cls)
        for name, cls in all_estimators(type_filter=type_filter)
        if name not in NOT_SUPPORTED_ESTIMATORS
    ]


def check_sklearn_version(stored_version: Optional[str]) -> None:
    """
    Warn if a file was saved with another scikit-learn version than the installed one.

    The warning names the versions openmodels has been tested under (`TESTED_VERSIONS`).
    Patch-level differences count. Nothing happens if no version is stored (older files), or
    if it is "unknown" (a placeholder a non-openmodels writer may use).
    """
    if not stored_version or stored_version == "unknown":
        return  # No version info available

    current_version = sklearn.__version__
    if stored_version != current_version:
        warnings.warn(
            f"Version mismatch detected in sklearn deserialization:\n"
            f"- Model serialized with scikit-learn {stored_version}\n"
            f"- Current environment: scikit-learn {current_version}\n\n"
            f"OpenModels has been tested under {TESTED_VERSIONS}. ",
            UserWarning,
        )
