"""
Scikit-learn model serializer for the OpenModels library.

This module provides a serializer for scikit-learn models, allowing them to be
converted to and from dictionary representations.
"""

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NoReturn,
    Set,
    Tuple,
    Type,
    Optional,
    Union,
)
from collections import UserList
from importlib.metadata import version as _package_version, PackageNotFoundError
from datetime import datetime, timezone
import functools
import platform
import sys
import numpy as np
import scipy  # type: ignore
import inspect
from scipy.sparse import issparse  # type: ignore

from ._custom_estimator import iter_custom_estimators, load_custom_estimators

import sklearn
from sklearn.calibration import _CalibratedClassifier, _SigmoidCalibration
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.cluster._birch import _CFNode, _CFSubcluster
from sklearn.cluster._bisect_k_means import _BisectingTree
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.ensemble._gb import BaseGradientBoosting
from sklearn.linear_model._glm.glm import _GeneralizedLinearRegressor
from sklearn.semi_supervised._label_propagation import BaseLabelPropagation
from sklearn.svm._base import BaseLibSVM
from sklearn.gaussian_process import kernels as _gp_kernels
from sklearn.gaussian_process.kernels import Kernel
from sklearn.gaussian_process._gpc import _BinaryGaussianProcessClassifierLaplace
from sklearn._loss.loss import (
    AbsoluteError,
    ExponentialLoss,
    HalfBinomialLoss,
    HalfGammaLoss,
    HalfMultinomialLoss,
    HalfPoissonLoss,
    HalfSquaredError,
    HalfTweedieLoss,
    HalfTweedieLossIdentity,
    HuberLoss,
    PinballLoss,
    BaseLoss,
)
from sklearn.metrics._scorer import _CurveScorer, _MultimetricScorer, _Scorer
from sklearn.metrics import (
    DistanceMetric,
    check_scoring,
    get_scorer,
    get_scorer_names,
    make_scorer,
)
from sklearn.metrics import _dist_metrics
from sklearn.multiclass import _ConstantPredictor
from sklearn.tree._tree import Tree
from sklearn.base import BaseEstimator, check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.utils import Bunch
from sklearn.utils.discovery import all_estimators
from sklearn.neighbors import BallTree, KDTree, KernelDensity
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

# Private, but its tree-building code (NeighborsBase._fit) is identical across TESTED_VERSIONS;
# see _rebuild_neighbors_tree.
from sklearn.neighbors._base import NeighborsBase

# Private, but `_get_scorers` (how fit builds scorer_ from `scoring`) is identical across
# TESTED_VERSIONS; see _rebuild_derived_attributes.
from sklearn.model_selection._search import BaseSearchCV
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn import model_selection as _model_selection
from sklearn.model_selection._split import (
    BaseCrossValidator,
    BaseShuffleSplit,
    _RepeatedSplits,
)

from openmodels.exceptions import (
    DeserializationError,
    SerializationError,
    UnsupportedEstimatorError,
)
from openmodels.serializers.sklearn._state_validation import validate_fitted_state
from openmodels.serializers.sklearn._tree_validation import (
    validate_feature_widths,
    validate_tree,
    validate_tree_header,
    validate_tree_node_count,
    validate_tree_predictor,
)
from openmodels.protocols import ModelSerializer
from openmodels.serializers.base import (
    NumpySerializerMixin,
    ScipySerializerMixin,
    UnsupportedValueError,
    _key_to_text,
    _set_items,
)
import warnings

ConverterFunc = Callable[[Any], Any]

# Fitted attributes a neighbors estimator's search tree is rebuilt from on load.
_NEIGHBORS_TREE_INPUTS = (
    "_fit_X",
    "_fit_method",
    "effective_metric_",
    "effective_metric_params_",
)

LOSS_CLASS_REGISTRY = {
    "AbsoluteError": AbsoluteError,
    "ExponentialLoss": ExponentialLoss,
    "HalfBinomialLoss": HalfBinomialLoss,
    "HalfGammaLoss": HalfGammaLoss,
    "HalfMultinomialLoss": HalfMultinomialLoss,
    "HalfPoissonLoss": HalfPoissonLoss,
    "HalfSquaredError": HalfSquaredError,
    "HalfTweedieLoss": HalfTweedieLoss,
    "HalfTweedieLossIdentity": HalfTweedieLossIdentity,
    "HuberLoss": HuberLoss,
    "PinballLoss": PinballLoss,
}

# Loss constructor args that aren't fitted state: the array API namespace and device
# (scikit-learn >= 1.9). Never saved; older scikit-learn constructors reject them.
_LOSS_RUNTIME_ARGS = {"xp", "device"}

# Type tags a functools.partial's function may have: the function kinds the function allowlist
# loads (see SerializerMixin._deserialize_function and _deserialize_numpy_function).
_PARTIAL_FUNC_TYPES = {
    "function",
    "ufunc",
    "builtin_function_or_method",
    "method",
    "_ArrayFunctionDispatcher",
}

# What a scorer (make_scorer(...), get_scorer(name)) holds on scikit-learn 1.6.1-1.9.1. The
# first four are saved; 1.6/1.7's _deprecation_msg is only the text of a warning for deprecated
# scorer names, so it isn't. Anything else (e.g. _metadata_request from set_score_request) would
# be lost, so such a scorer is refused at save.
_SCORER_SAVED_STATE = {"_score_func", "_sign", "_kwargs", "_response_method"}
_SCORER_IGNORED_STATE = {"_deprecation_msg"}

# Cross-validation splitters (KFold, ShuffleSplit, RepeatedKFold, ...) all derive from one of
# these; they aren't estimators, so they get their own tag, "cv_splitter".
_SPLITTER_BASES = (BaseCrossValidator, BaseShuffleSplit, _RepeatedSplits)


def _large_training_state(estimator: Any) -> List[str]:
    """
    Training state saved only with `include_training_state=True`: weights-sized, and only
    needed to resume training. An MLP's optimizer (sgd and adam solvers; lbfgs has none):
    Adam's two moment arrays, or SGD's velocities, per weight and bias.
    """
    if isinstance(estimator, BaseMultilayerPerceptron) and hasattr(
        estimator, "_optimizer"
    ):
        return ["_optimizer"]
    return []


# An MLP optimizer's fields, by class: what `vars()` holds on scikit-learn 1.6.1-1.9.1. "number"
# is a finite real number, "count" an integer >= 0, "arrays" a list of float arrays (one per
# weight and bias, checked against the model in `_check_mlp_optimizer`). `init` are the
# constructor's arguments; the rest are set after construction.
_OPTIMIZER_FIELDS: Dict[type, Dict[str, str]] = {
    SGDOptimizer: {
        "learning_rate_init": "number",
        "learning_rate": "number",
        "lr_schedule": "schedule",
        "momentum": "number",
        "nesterov": "bool",
        "power_t": "number",
        "velocities": "arrays",
    },
    AdamOptimizer: {
        "learning_rate_init": "number",
        "learning_rate": "number",
        "beta_1": "number",
        "beta_2": "number",
        "epsilon": "number",
        "t": "count",
        "ms": "arrays",
        "vs": "arrays",
    },
}
_OPTIMIZER_INIT = {
    SGDOptimizer: [
        "learning_rate_init",
        "lr_schedule",
        "momentum",
        "nesterov",
        "power_t",
    ],
    AdamOptimizer: ["learning_rate_init", "beta_1", "beta_2", "epsilon"],
}
_LR_SCHEDULES = {"constant", "invscaling", "adaptive"}


def _valid_optimizer_field(value: Any, kind: str) -> bool:
    if kind == "number":
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and bool(np.isfinite(value))
        )
    if kind == "count":
        return (
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            and bool(value >= 0)
        )
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "schedule":
        return isinstance(value, str) and value in _LR_SCHEDULES
    return isinstance(value, list) and all(
        isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating) for a in value
    )


def _same_random_state(a: np.random.RandomState, b: np.random.RandomState) -> bool:
    """Whether two RandomStates would draw the same numbers from here on."""
    state_a, state_b = a.get_state(legacy=False), b.get_state(legacy=False)
    return (
        state_a["bit_generator"] == state_b["bit_generator"]
        and np.array_equal(state_a["state"]["key"], state_b["state"]["key"])
        and state_a["state"]["pos"] == state_b["state"]["pos"]
        and state_a["has_gauss"] == state_b["has_gauss"]
        and state_a["gauss"] == state_b["gauss"]
    )


def _distance_metric_name(cls: type) -> Optional[str]:
    """The metric name scikit-learn maps to a DistanceMetric class, e.g. "minkowski"."""
    for mapping_name in ("METRIC_MAPPING64", "METRIC_MAPPING32"):
        for name, metric_cls in getattr(_dist_metrics, mapping_name, {}).items():
            if metric_cls is cls:
                return name
    return None


def _splitter_class(name: str) -> Optional[type]:
    """The public, concrete splitter class `sklearn.model_selection.<name>`, else None."""
    if name.startswith("_"):
        return None
    cls = getattr(_model_selection, name, None)
    if (
        isinstance(cls, type)
        and issubclass(cls, _SPLITTER_BASES)
        and cls not in _SPLITTER_BASES
        and not inspect.isabstract(cls)
    ):
        return cls
    return None


def _splitter_init_params(cls: type) -> List[str]:
    """A splitter class's named constructor params (no self, *args or **kwargs)."""
    return [
        p.name
        for p in inspect.signature(cls).parameters.values()
        if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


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
try:  # CalibratedClassifierCV(method="temperature"), scikit-learn >= 1.8
    from sklearn.calibration import _TemperatureScaling

    ALL_ESTIMATORS["_TemperatureScaling"] = _TemperatureScaling
except ImportError:
    pass

TESTED_VERSIONS = ["1.6.1", "1.7.2", "1.8.0", "1.9.1"]

# Version of openmodels's own wire format (the shape of the serialized dict), independent of
# scikit-learn's version (domain_version) and of the writing tool's release version
# (producer_version, informational only). It's a number readers compare, never a string:
# - major (4 -> 5) when the structure or the meaning of existing fields changes;
# - minor (4 -> 4.1) when new type tags or keys appear that older readers would misread.
# Readers warn on a newer version either way. Minor stops at 9: as numbers, 4.10 == 4.1.
# v2: producer_version/producer_name/domain/openmodels_format_version/openmodels_version moved
# from flat top-level keys into a single nested "metadata" dict, present once at the true root
# (not duplicated on every nested/composite sub-estimator as in v1).
# v3: producer_name/producer_version follow ONNX and name the tool that wrote the file
# ("openmodels", or e.g. an R exporter), not the outermost model's package + scikit-learn's
# version; scikit-learn's version moved to the new domain_version field, and "producers" was
# renamed "packages" (always including the domain package). Readers fall back to
# producer_version as the scikit-learn version, and to "producers", for v1/v2 files only.
# openmodels_version was dropped: producer_version holds the same value.
# v4: every estimator node (root and nested) records "estimator_package" (the class's top-level
# package) next to "estimator_class", and classes are resolved by (package, class name), so
# same-named classes from different packages coexist. Files without it (v1-v3) resolve by bare
# name, custom estimators winning. Also in v4: a dict whose values need restoring (arrays,
# tuples, estimators, ...) is typed per key, as {"dict": {key: type}} ({"Bunch": ...} for a
# scikit-learn Bunch), with a matching {key: dtype} dtypes entry; a tuple inside it is typed
# {"tuple": [types]}, and a masked array (cv_results_'s param_* columns) "MaskedArray". Non-string
# keys (e.g. class_weight={0: 1.0}) are written as text, with their types in a "key_types"
# entry next to "dict"; v1-v3 files wrote such dicts as an `__openmodels_dict__` envelope,
# which is still read. Dicts of plain JSON values with string keys keep the "dict" tag. v3
# readers still load v4 files but don't know these types: values load as their saved JSON,
# and non-string keys as strings.
# v4.1 (openmodels 0.3.0): same layout as v4, plus new type tags and keys. Tags "partial"
# ({"partial": {func, args, keywords}, "types", "dtypes"}), "cv_splitter" ({"cv_splitter":
# {class, params}, "types", "dtypes"}), "_Scorer" ({"scorer": {score_func, sign, kwargs,
# response_method}, "types", "dtypes"}), "Generator" ({"bit_generator", "state"}),
# "SGDOptimizer"/"AdamOptimizer" ({"optimizer": {fields}, "types", "dtypes"}),
# "set"/"frozenset" (a sorted list, or {"set": [types]} when its elements need restoring); the "csr_matrix" tag gains "format", "container" and, for
# BSR, "blocksize", and holds any 2-D SciPy sparse matrix or array. v4 readers warn, load the
# new tags' values as their saved JSON, and sparse values as csr_matrix.
OPENMODELS_FORMAT_VERSION = 4.1

# Type tags whose saved values every format gives back unchanged: a dict whose values all have
# one of these (or are lists of them) needs no per-key types and keeps the "dict" tag.
_PLAIN_TYPES = frozenset({"str", "int", "float", "bool", "NoneType"})


def _is_plain_type(tag: Any) -> bool:
    if isinstance(tag, str):
        return tag in _PLAIN_TYPES
    if isinstance(tag, list):
        return all(_is_plain_type(t) for t in tag)
    return False


def _package_of(cls: type) -> str:
    """Top-level package of a class (e.g. "sklearn", "chemotools", "__main__"). The full
    module path isn't used: scikit-learn's real modules are private and renamed between
    releases."""
    return cls.__module__.split(".")[0]


def _openmodels_version() -> str:
    """Installed openmodels release version, read from package metadata so pyproject.toml
    stays the single source of truth. Falls back to "unknown" for editable/from-source
    installs without proper metadata."""
    try:
        return _package_version("openmodels")
    except PackageNotFoundError:
        return "unknown"


NOT_SUPPORTED_ESTIMATORS: list[str] = [
    # Regressors: all regressors work!! Hurray!
    # Classifiers: all classifiers work!! Hurray!
    # Clusters: all clusters work!! Hurray!
    # Transformers: all transformers work!! Hurray!
    # Others: all others work!! Hurray!
]


# Dictionary of attribute exceptions
ATTRIBUTE_EXCEPTIONS: Dict[str, List] = {
    # Regressors:
    "PLSRegression": ["_x_mean", "_x_std", "_y_mean", "_y_std", "_predict_1d"],
    "SVR": [
        "_sparse",
        "_n_support",
        "_dual_coef_",
        "_intercept_",
        "_probA",
        "_probB",
        "_gamma",
        "_effective_probability",
    ],
    "KNeighborsRegressor": ["_fit_method", "_fit_X", "_y"],
    "NuSVR": [
        "_sparse",
        "_gamma",
        "_n_support",
        "_probA",
        "_probB",
        "_dual_coef_",
        "_intercept_",
        "_effective_probability",
    ],
    "TweedieRegressor": ["_base_loss"],
    "GaussianProcessRegressor": ["kernel_", "_y_train_std", "_y_train_mean"],
    "GradientBoostingRegressor": ["_loss", "_rng"],
    "HistGradientBoostingRegressor": [
        "_loss",
        "_preprocessor",
        "_baseline_prediction",
        "_predictors",
        "_bin_mapper",
        # Running training state, for warm_start: the seed of the train/validation split and
        # the generator max_features draws from.
        "_random_seed",
        "_feature_subsample_rng",
    ],
    "RadiusNeighborsRegressor": ["_fit_method", "_fit_X", "_y"],
    "CCA": ["_x_mean", "_x_std", "_y_mean", "_y_std", "_predict_1d"],
    "GammaRegressor": ["_base_loss"],
    "PoissonRegressor": ["_base_loss"],
    "PLSCanonical": ["_x_mean", "_x_std", "_y_mean", "_y_std", "_predict_1d"],
    "IsotonicRegression": ["f_"],
    "TransformedTargetRegressor": ["_training_dim"],
    "StackingRegressor": ["_n_feature_outs"],
    # Clusters:
    "BisectingKMeans": ["_bisecting_tree", "_n_threads", "_X_mean"],
    "Birch": ["_subcluster_norms"],
    "HDBSCAN": ["_single_linkage_tree_"],
    "KMeans": ["_n_threads"],
    # Running training state, read by partial_fit (resuming training on a loaded model). Checked
    # on load where it reaches compiled code (_state_validation).
    "MiniBatchKMeans": [
        "_n_threads",
        "_counts",
        "_n_since_last_reassign",
        "_ewa_inertia",
        "_ewa_inertia_min",
        "_no_improvement",
        "_batch_size",
        "_init_size",
        "_n_init",
        "_tol",
    ],
    # Classifiers:
    "_BinaryGaussianProcessClassifierLaplace": ["kernel_"],
    "DummyClassifier": ["_strategy"],
    "HistGradientBoostingClassifier": [
        "_preprocessor",
        "_baseline_prediction",
        "_predictors",
        "_bin_mapper",
        # Running training state, for warm_start: the seed of the train/validation split and
        # the generator max_features draws from.
        "_random_seed",
        "_feature_subsample_rng",
    ],
    "GradientBoostingClassifier": ["_loss", "_rng"],
    # _no_improvement_count is training state (stopping and the adaptive learning rate), small,
    # so always saved; the large part is in _large_training_state.
    "MLPClassifier": ["_label_binarizer", "_no_improvement_count"],
    "MLPRegressor": ["_no_improvement_count"],
    "NuSVC": [
        "_sparse",
        "_n_support",
        "_probA",
        "_probB",
        "_gamma",
        "_dual_coef_",
        "_intercept_",
        "_effective_probability",
    ],
    "KNeighborsClassifier": ["_fit_method", "_fit_X", "_y", "_tree"],
    "RadiusNeighborsClassifier": ["_fit_method", "_fit_X", "_y", "_tree"],
    "RidgeClassifier": ["_label_binarizer"],
    "RidgeClassifierCV": ["_label_binarizer"],
    "StackingClassifier": ["_label_encoder", "_n_feature_outs"],
    "SVC": [
        "_sparse",
        "_n_support",
        "_dual_coef_",
        "_intercept_",
        "_probA",
        "_probB",
        "_gamma",
        "_effective_probability",
    ],
    "TunedThresholdClassifierCV": ["_curve_scorer"],
    # Transformers:
    "ColumnTransformer": ["_columns", "_remainder", "_transformer_to_input_indices"],
    "OneHotEncoder": [
        "_infrequent_enabled",
        "_infrequent_indices",
        "_default_to_infrequent_mappings",
        "_drop_idx_after_grouping",
        "_n_features_outs",
    ],
    "OrdinalEncoder": [
        "_missing_indices",
        "_infrequent_enabled",
        "_infrequent_indices",
        "_default_to_infrequent_mappings",
    ],
    "KBinsDiscretizer": ["_encoder"],
    "KernelPCA": ["_centerer"],
    "KNNImputer": ["_fit_X", "_mask_fit_X", "_valid_mask"],
    "KNeighborsTransformer": ["_fit_method", "_tree", "_fit_X"],
    "PowerTransformer": ["_scaler"],
    "RadiusNeighborsTransformer": ["_fit_method", "_tree", "_fit_X"],
    "SimpleImputer": ["_fit_dtype", "_fill_dtype"],
    "MiniBatchNMF": [
        "_n_components",
        "_transform_max_iter",
        "_beta_loss",
        "_gamma",
        # Running training state, read by partial_fit.
        "_components_numerator",
        "_components_denominator",
        "_ewa_cost",
        "_ewa_cost_min",
        "_no_improvement",
        "_rho",
        "_batch_size",
    ],
    "MiniBatchDictionaryLearning": [
        # Running training state, read by partial_fit.
        "_A",
        "_B",
        "_random_state",
        "_ewa_cost",
        "_ewa_cost_min",
        "_no_improvement",
        "_batch_size",
        "_fit_algorithm",
        "_n_components",
    ],
    "NMF": ["_n_components", "_beta_loss"],
    "MissingIndicator": ["_n_features", "_precomputed"],
    "MultiLabelBinarizer": ["_cached_dict"],
    "PolynomialFeatures": ["_max_degree", "_n_out_full", "_min_degree"],
    "PLSSVD": ["_x_mean", "_x_std", "_y_mean", "_y_std"],
    "TargetEncoder": ["_infrequent_enabled"],
    # Others:
    "IsolationForest": [
        "_max_features",
        "_max_samples",
        "_decision_path_lengths",
        "_average_path_length_per_tree",
    ],
    "OneClassSVM": [
        "_sparse",
        "_n_support",
        "_probA",
        "_probB",
        "_gamma",
        "_dual_coef_",
        "_intercept_",
        "_effective_probability",
    ],
    "NearestNeighbors": ["_fit_method", "_tree", "_fit_X"],
    "LocalOutlierFactor": [
        "_fit_method",
        "_tree",
        "_fit_X",
        "_distances_fit_X_",
        "_lrd",
    ],
    "TfidfVectorizer": ["_tfidf"],
}


def _attribute_exceptions(cls: type) -> List[str]:
    """
    The `ATTRIBUTE_EXCEPTIONS` list of the first scikit-learn class in `cls`'s MRO. The
    lists are keyed by bare class name, so another package's class with the same name
    (chemotools' `PLSRegression`, built on ikpls) doesn't get scikit-learn's list; a
    subclass of a scikit-learn class does, whatever its name.
    """
    for base in cls.__mro__:
        if _package_of(base) == "sklearn" and base.__name__ in ATTRIBUTE_EXCEPTIONS:
            return ATTRIBUTE_EXCEPTIONS[base.__name__]
    return []


# Private attributes saved for every estimator that has them as plain instance attributes (a
# property, as PCA's `_n_features_out` is, is computed and can't be set on load).
# `_n_features_out` is how ClassNamePrefixFeaturesOutMixin estimators (KMeans, Nystroem, random
# projections, ...) tell in get_feature_names_out that they're fitted.
GENERIC_PRIVATE_ATTRIBUTES: List[str] = ["_n_features_out"]

# Private state inference needs that isn't saved but rebuilt on load, by
# `SklearnSerializer._rebuild_neighbors_tree`. Not used by loading itself: it tells
# `openmodels.utils.estimator_checks.check_inference_state_is_public` which private state
# survives a round trip, besides `ATTRIBUTE_EXCEPTIONS` and `GENERIC_PRIVATE_ATTRIBUTES`. Keyed
# like `ATTRIBUTE_EXCEPTIONS` (see `_restored_on_load`); a test checks every entry is needed.
RESTORED_ON_LOAD: Dict[str, List[str]] = {
    "HistGradientBoostingClassifier": ["_loss"],
    "KNeighborsRegressor": ["_tree"],
    "LinearDiscriminantAnalysis": ["_max_components"],
    "RadiusNeighborsRegressor": ["_tree"],
}


def _restored_on_load(cls: type) -> List[str]:
    """The `RESTORED_ON_LOAD` list of the first scikit-learn class in `cls`'s MRO, as
    `_attribute_exceptions` does."""
    for base in cls.__mro__:
        if _package_of(base) == "sklearn" and base.__name__ in RESTORED_ON_LOAD:
            return RESTORED_ON_LOAD[base.__name__]
    return []


def _restore_tuple_param(estimator_cls: type, name: str, value: Any) -> Any:
    """
    Turn a param that came back as a list into the tuple its estimator requires. Every format
    stores tuples as lists (JSON has no tuple type, and the type map recording the tuple goes
    through JSON too), but scikit-learn's param validation rejects a list for params declared
    tuple-only - e.g. `MinMaxScaler.feature_range` or `CountVectorizer.ngram_range` - so the
    loaded model couldn't be fitted again. A param is converted only when its class's
    `_parameter_constraints` allow `tuple` but not `list` or "array-like"; classes without
    constraints (most third-party estimators) are left unchanged, and so are params declared
    "no_validation" (a string, not a list).
    """
    if not isinstance(value, list):
        return value
    constraints = getattr(estimator_cls, "_parameter_constraints", {}).get(name, [])
    if (
        isinstance(constraints, list)
        and tuple in constraints
        and list not in constraints
        and "array-like" not in constraints
    ):
        return tuple(value)
    return value


class SklearnSerializer(
    ModelSerializer,
    NumpySerializerMixin,
    ScipySerializerMixin,
    UnsupportedValueError,
):
    """
    Serializer for scikit-learn estimators.

    This class provides methods to convert scikit-learn estimators to and from
    dictionary representations, which can then be used with various format converters.

    The serializer supports a wide range of scikit-learn estimators and handles
    the conversion of numpy arrays and other non-JSON-serializable types.

    Parameters
    ----------
    custom_estimators : callable, list, tuple, or dict, optional
        Optional collection of third-party or custom estimator classes to support during
        serialization and deserialization. This can be:

        - A callable returning an iterable or dict of (name, class) pairs (e.g., a function like ``all_estimators``).
        - A list or tuple of (name, class) pairs.
        - A dict mapping estimator names to their classes.
        - A single (name, class) pair, or a list mixing any of the above (e.g.
          ``[("MyEstimator", MyEstimator), all_estimators]``).

        These estimators are merged into the serializer's internal registry for this instance only,
        allowing support for custom or external estimators without affecting the global registry.

        Classes are identified by (top-level package, class name), so a custom class sharing a
        built-in's name (e.g. chemotools' ``MinMaxScaler``) coexists with it. Only files
        without ``estimator_package`` (format v1-v3) resolve by bare name, where the custom
        class wins.

    trusted_function_modules : iterable of str, optional
        Modules (and their submodules) from which deserialization may import and return
        functions referenced by the file, e.g. the ``func`` of a ``FunctionTransformer``.
        By default only already-imported functions from numpy, scipy, scikit-learn and the
        packages of registered custom estimators are allowed; anything else raises
        ``DeserializationError``. Functions defined in ``__main__`` are never allowed.
        Trusting ``"builtins"`` (e.g. for ``func=abs``) makes every builtin loadable,
        including ``eval``, ``exec`` and ``open``.

    include_training_state : bool, default=False
        Also save training state too large to save by default, which a loaded model only
        needs to continue training with ``partial_fit`` or ``warm_start`` exactly as the
        original would. Today that's ``MLPClassifier``/``MLPRegressor``'s best-weights copies
        (kept with ``early_stopping=True``), one more copy of the weights. Without it, such a
        model still loads and predicts the same. Other estimators' training state is small
        and always saved. Applies to nested estimators too (e.g. an MLP in a ``Pipeline``).

    References
    ----------
    .. [1] scikit-learn developer guide:
       https://scikit-learn.org/stable/developers/develop.html

    .. [2] ``sklearn.utils.discovery.all_estimators``:
       https://scikit-learn.org/stable/modules/generated/sklearn.utils.discovery.all_estimators.html

    .. [3] ``skltemplate.utils.discovery.all_estimators`` (project template):
       https://contrib.scikit-learn.org/project-template/generated/skltemplate.utils.discovery.all_estimators.html

    Notes
    -----
    For third-party packages compatible with scikit-learn, it is recommended to implement
    an ``all_estimators()`` utility following the scikit-learn API and template above.
    This enables automatic discovery and integration of custom estimators for serialization.

    If you are maintaining a scikit-learn compatible package, let us know!
    We are happy to extend our testing to include your estimators, ensuring everything works
    smoothly and that we cover any unique types or patterns used in your library.

    To request official support for your package, please open an issue at:
    https://github.com/Gnpd/openmodels/issues

    """

    def __init__(
        self,
        custom_estimators: Optional[
            Union[
                Callable[..., Any],
                List[Any],
                Tuple[Any, ...],
                Dict[str, Type[BaseEstimator]],
            ]
        ] = None,
        trusted_function_modules: Iterable[str] = (),
        include_training_state: bool = False,
    ):
        if not isinstance(include_training_state, bool):
            raise TypeError(
                "include_training_state must be True or False, got "
                f"{include_training_state!r}"
            )
        self._include_training_state = include_training_state
        custom_pairs = (
            list(iter_custom_estimators(custom_estimators)) if custom_estimators else []
        )
        # Wrapped in a list: load_custom_estimators treats each list element as one source.
        extra = (
            load_custom_estimators([custom_pairs], ALL_ESTIMATORS)
            if custom_pairs
            else {}
        )
        # Bare-name index, custom classes winning: only for files without estimator_package
        # (format v1-v3). _all_estimators is kept as an alias for anything reading it.
        self._by_name: Dict[str, Type] = {**ALL_ESTIMATORS, **extra}
        self._all_estimators = self._by_name
        # (package, class name) index, built from the raw pairs (not `extra`, which merges
        # same-named classes from different packages and keys by the caller-supplied name).
        self._by_id: Dict[Tuple[str, str], Type] = {
            (_package_of(cls), cls.__name__): cls for cls in ALL_ESTIMATORS.values()
        }
        for _, cls in custom_pairs:
            key = (_package_of(cls), cls.__name__)
            if key in self._by_id and self._by_id[key] is not cls:
                warnings.warn(
                    f"Estimator '{key[0]}.{key[1]}' is registered by two different classes; "
                    f"preferring the later one.",
                    UserWarning,
                )
            self._by_id[key] = cls
        self._custom_packages: Set[str] = {
            _package_of(cls) for _, cls in custom_pairs
        } - {"__main__"}
        self._trusted_function_modules: Tuple[str, ...] = tuple(
            trusted_function_modules
        )
        # Bare names already warned about as ambiguous during the current deserialize() call.
        self._ambiguity_warned: Set[str] = set()
        # Scratch state for one deserialize() call: (node, "prev_leaf_"|"next_leaf_") pairs
        # a Birch _CFNode's leaf-chain pointer couldn't resolve within its own subtree (root_
        # and dummy_leaf_ are independently-deserialized top-level attributes; the pointer
        # crossing between them is fixed up once both are set, see _resolve_birch_leaf_links).
        self._birch_pending_leaf_links: List[Tuple[Any, str]] = []

    # --- Helpers ---
    def _allowed_function_roots(self) -> Set[str]:
        # Registered custom estimators' packages are already imported, so their functions
        # (e.g. a package's own score functions) resolve without importing anything.
        return super()._allowed_function_roots() | self._custom_packages

    def _is_trusted_function_module(self, module_name: str) -> bool:
        return any(
            module_name == trusted or module_name.startswith(trusted + ".")
            for trusted in self._trusted_function_modules
        )

    def _resolve_class(self, data: Dict[str, Any]) -> Type:
        """
        Resolve the class of a serialized estimator node by (package, class name), or by bare
        name for files without "estimator_package" (format v1-v3, custom estimators winning).
        Only registered classes are reachable: nothing named by the file is ever imported.
        """
        name = data["estimator_class"]
        package = data.get("estimator_package")
        if package is not None:
            cls = self._by_id.get((package, name))
            if cls is None and package == "sklearn":
                # A class from a newer (or older) scikit-learn than the one installed, e.g.
                # _TemperatureScaling (scikit-learn >= 1.8).
                raise UnsupportedEstimatorError(
                    f"sklearn.{name} isn't available in the installed scikit-learn "
                    f"{sklearn.__version__}. Load this model with the scikit-learn version it "
                    f"was saved with (metadata.packages in the file)."
                )
            if cls is None:
                raise UnsupportedEstimatorError(
                    f"{package}.{name} is not registered; install '{package}' and pass it "
                    f"via custom_estimators"
                )
            return cls

        cls = self._by_name.get(name)
        if cls is None:
            raise UnsupportedEstimatorError(f"Unknown estimator class '{name}'")
        if name not in self._ambiguity_warned and (
            sum(1 for _, other in self._by_id if other == name) > 1
        ):
            self._ambiguity_warned.add(name)
            warnings.warn(
                f"'{name}' resolved to {_package_of(cls)} (custom estimators win for files "
                f"without estimator_package); re-save the model to record its package",
                UserWarning,
            )
        return cls

    def _check_version(self, stored_version: Optional[str]) -> None:
        """
        Check compatibility between stored scikit-learn version and the current environment.

        Parameters
        ----------
        stored_version : str
            The scikit-learn version recorded during serialization.

        Notes
        -----
        - Issues a warning if the stored version string does not exactly match the current
          version (patch-level differences included).
        - Mentions the versions openmodels has been tested under (TESTED_VERSIONS).
        - Does nothing if no version is stored (for backward compatibility), or if it is
          "unknown" (a placeholder a non-openmodels writer may use).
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

    def _check_package_versions(self, packages: Optional[Dict[str, str]]) -> None:
        """
        Check the stored version of every non-scikit-learn package whose estimator classes
        the file needs (the "packages" metadata field) against the installed one.

        Parameters
        ----------
        packages : dict
            ``{package_name: version}`` recorded during serialization.

        Notes
        -----
        - Issues a warning per package whose stored version doesn't exactly match the
          installed one. scikit-learn itself is skipped - `_check_version` covers it.
        - Skips entries whose stored or installed version is "unknown" (nothing to compare).
        - Does nothing if no packages are stored (files predating this field).
        """
        if not packages:
            return

        for name, stored_version in packages.items():
            if name == "sklearn" or stored_version == "unknown":
                continue
            current_version = self._resolve_package_version(name)
            if current_version != "unknown" and stored_version != current_version:
                warnings.warn(
                    f"Version mismatch detected for package '{name}':\n"
                    f"- Model serialized with {name} {stored_version}\n"
                    f"- Current environment: {name} {current_version}",
                    UserWarning,
                )

    def _check_format_version(self, stored_version: Any) -> None:
        """
        Check compatibility between the stored openmodels wire-format version and the version
        this installed openmodels understands.

        Parameters
        ----------
        stored_version : int or float
            The openmodels wire-format version recorded during serialization (4, 4.1, ...).

        Notes
        -----
        - Issues a warning if the stored version is newer than what this installation
          understands (the file may use a structure introduced after this release).
        - Does nothing if no version is stored - true for every file written before this field
          existed, which all have the version-1 (flat, unversioned) shape.
        """
        if stored_version is None:
            return  # No format version info available - pre-versioning file.

        if isinstance(stored_version, bool) or not isinstance(
            stored_version, (int, float)
        ):
            warnings.warn(
                f"This file records an unrecognised openmodels wire-format version "
                f"{stored_version!r}; this installed openmodels writes version "
                f"{OPENMODELS_FORMAT_VERSION}. Deserialization may fail or produce incorrect "
                f"results.",
                UserWarning,
            )
            return

        if stored_version > OPENMODELS_FORMAT_VERSION:
            warnings.warn(
                f"This file was serialized with openmodels wire-format version "
                f"{stored_version}, newer than the format version this installed openmodels "
                f"understands ({OPENMODELS_FORMAT_VERSION}). Deserialization may fail or "
                f"produce incorrect results - consider upgrading openmodels.",
                UserWarning,
            )

    @staticmethod
    def all_estimators(
        type_filter: Optional[str] = None,
    ) -> List[Tuple[str, Type[BaseEstimator]]]:
        """
        Get all scikit-learn supported estimators.

        Parameters
        ----------
        type_filter : str, optional
            If provided, filter estimators by type (e.g., 'classifier', 'regressor').

        Returns
        -------
        list of tuple
            List of (name, class) pairs for supported estimators.
        """

        return [
            (name, cls)
            for name, cls in all_estimators(type_filter=type_filter)
            if name not in NOT_SUPPORTED_ESTIMATORS
        ]

    def _get_nested_types(self, item: Any, in_dict: bool = False) -> Any:
        """
        Recursively determine the type of elements within nested lists and dicts.

        Parameters
        ----------
        item : Any
            The item to inspect for nested types.
        in_dict : bool
            Whether `item` sits inside a typed dict, where a tuple is typed {"tuple": [...]}
            so it comes back as a tuple. Elsewhere a tuple is typed as a tuple of its
            elements' types, which formats save as a list, as before v4.

        Returns
        -------
        Any
            A nested list representing the types of elements in the input item.

        Examples
        ---------

        [1, [1, 2, [1, 2, 3]], 2] -> ['int',['int','int','ndarray'],'int']
        {"a": np.zeros(2), "b": (1, 2)} -> {"dict": {"a": "ndarray", "b": {"tuple": ["int", "int"]}}}
        {"a": 1, "b": [1.0, 2.0]} -> "dict"

        """
        # Before the ndarray checks: a masked array is an ndarray subclass.
        if isinstance(item, np.ma.MaskedArray):
            return "MaskedArray"

        # Before the dict check: dok_matrix is a dict subclass. Every SciPy sparse container
        # gets the one tag ScipySerializerMixin registers; _serialize_csr_matrix records its
        # actual format and container.
        if issparse(item):
            return "csr_matrix"

        if isinstance(item, dict):
            return self._get_dict_types(item)

        # Handle np.ndarray of estimators
        if (
            isinstance(item, np.ndarray)
            and item.dtype == np.dtype("O")
            and item.size > 0
            and isinstance(item.ravel()[0], BaseEstimator)
        ):
            return "estimators_collection"

        # Handle lists or tuple of estimators
        if (
            isinstance(item, (list, tuple))
            and item
            and isinstance(item[0], BaseEstimator)
        ):
            return "estimators_collection"

        if isinstance(item, (set, frozenset)):
            return self._get_set_types(item)

        # Handle tuples explicitly
        if isinstance(item, tuple):
            if in_dict:
                return {"tuple": [self._get_nested_types(s, True) for s in item]}
            return tuple(self._get_nested_types(subitem) for subitem in item)

        # Handle lists; a UserList is saved as its plain list (see convert_to_serializable).
        if isinstance(item, UserList):
            item = item.data
        if isinstance(item, list):
            return [self._get_nested_types(subitem, in_dict) for subitem in item]

        elif isinstance(item, BaseEstimator):
            # For estimators, return their class name instead of just 'BaseEstimator'
            return item.__class__.__name__
        elif isinstance(item, np.dtype):
            # Normalize to a single stable tag: concrete np.dtype instances are actually
            # instances of numpy-internal per-dtype subclasses (Float64DType, Int64DType,
            # BoolDType, ...), so type(item).__name__ is not a stable/registrable tag.
            return "dtype"
        elif isinstance(item, np.bool_):
            # NumPy 2 names the type "bool", the tag of Python's bool; NumPy 1 named it "bool_".
            return "bool_"
        elif isinstance(item, _SPLITTER_BASES):
            return "cv_splitter"
        else:
            # Return the type name if it's not a list or it's an empty list
            return type(item).__name__

    def _get_set_types(self, item: Union[set, frozenset]) -> Any:
        """Type of a set, saved as a list in `_set_items` order: "set"/"frozenset" when its
        elements are plain JSON values, else {"set": [element types]} so they're restored.
        """
        kind = "frozenset" if isinstance(item, frozenset) else "set"
        element_types = [self._get_nested_types(e, True) for e in _set_items(item)]
        if all(_is_plain_type(t) for t in element_types):
            return kind
        return {kind: element_types}

    def _get_dict_types(self, item: dict) -> Any:
        """
        Type of a dict: {"dict": {key: type}} when a value needs restoring on load, plus
        {"key_types": {key: type}} for its non-string keys, which are saved as text (see
        `_key_to_text`); "dict" when every key is a string and every value plain JSON. A Bunch
        is always typed {"Bunch": {...}}, so it comes back as a Bunch.
        """
        value_types = {
            _key_to_text(key): self._get_nested_types(value, in_dict=True)
            for key, value in item.items()
        }
        key_types = {
            _key_to_text(key): self._get_nested_types(key)
            for key in item
            if not isinstance(key, str)
        }
        if isinstance(item, Bunch):
            return {"Bunch": value_types}
        if key_types:
            return {"dict": value_types, "key_types": key_types}
        if all(_is_plain_type(t) for t in value_types.values()):
            return "dict"
        return {"dict": value_types}

    def _get_nested_dtypes(self, item: Any) -> Any:
        """dtypes for the values of a typed dict, mirroring it: an array's dtype, a dict of
        them for a nested dict, a list of them for a list. None when nothing inside needs one
        (a masked array or sparse matrix records its own; dok_matrix is a dict subclass).
        """
        if isinstance(item, np.ma.MaskedArray) or issparse(item):
            return None
        if isinstance(item, np.ndarray):
            return str(item.dtype)
        if isinstance(item, dict):
            dtypes = {
                _key_to_text(key): dtype
                for key, value in item.items()
                if (dtype := self._get_nested_dtypes(value)) is not None
            }
            return dtypes or None
        if isinstance(item, (list, tuple)):
            dtypes_list = [self._get_nested_dtypes(value) for value in item]
            return dtypes_list if any(d is not None for d in dtypes_list) else None
        return None

    def _serialize_values(
        self, model: BaseEstimator, values: dict, types_map: dict
    ) -> dict:
        """
        An estimator's params or attributes, serialized (see `_keep_empty_array_shapes`). A
        value without a handler is refused, naming where it sits, e.g. `Can't serialize
        MyRegressor.solver_ (mypackage._solvers.Solver): ...`. The innermost estimator names it, so
        an outer one (a Pipeline) doesn't wrap the message again.
        """
        serialized = {}
        for key, value in values.items():
            try:
                serialized[key] = self.convert_to_serializable(value)
            except UnsupportedValueError as e:
                raise SerializationError(
                    f"Can't serialize {type(model).__name__}.{key} ({e.type_name}): no "
                    "handler for this type"
                ) from e
        return self._keep_empty_array_shapes(values, serialized, {"dict": types_map})

    def _keep_empty_array_shapes(
        self, value: Any, serialized: Any, value_type: Any
    ) -> Any:
        """
        Swap in `_empty_ndarray_form` for each empty array whose nested lists would lose its
        shape. It follows the type map through lists, tuples and typed dicts, so the form
        appears only where loading decodes the value by its `ndarray` tag; what handlers
        write (trees, kernels, ...) keeps its lists, which they rebuild themselves.
        """
        if isinstance(value, np.ndarray) and value_type == "ndarray":
            return self._empty_ndarray_form(value) or serialized
        if isinstance(value_type, dict) and "tuple" in value_type:
            value_type = value_type["tuple"]
        if isinstance(value, (list, tuple)) and isinstance(value_type, (list, tuple)):
            return [
                self._keep_empty_array_shapes(v, s, t)
                for v, s, t in zip(value, serialized, value_type)
            ]
        if (
            isinstance(value, dict)
            and isinstance(value_type, dict)
            and "dict" in value_type
        ):
            # Keys are saved as text, in the same order (see `_get_dict_types`).
            return {
                key: self._keep_empty_array_shapes(v, s, value_type["dict"][key])
                for (key, s), v in zip(serialized.items(), value.values())
            }
        return serialized

    def _get_type_maps(self, values_dict: dict) -> tuple[dict, dict]:
        """
        Given a dict of raw values (e.g. model attributes or params),
        builds the corresponding types/dtypes maps.
        """
        types_map = {
            key: self._get_nested_types(value) for key, value in values_dict.items()
        }
        dtypes_map = {
            key: self._get_dtype(value)
            for key, value in values_dict.items()
            if isinstance(value, np.ndarray)
            or (isinstance(value, (list, tuple)) and value)  # non-empty list/tuple
        }

        # Ensure tuples are not included in dtypes_map
        for key, value in values_dict.items():
            if isinstance(value, tuple):
                dtypes_map.pop(key, None)  # Remove tuples from dtypes_map

        # A typed dict's dtypes mirror its values (see _get_nested_dtypes).
        for key, value in values_dict.items():
            if isinstance(types_map[key], dict):
                dict_dtypes = self._get_nested_dtypes(value)
                if dict_dtypes is not None:
                    dtypes_map[key] = dict_dtypes

        return types_map, dtypes_map

    def _extract_estimator_attributes(self, estimator: BaseEstimator) -> Dict[str, Any]:
        """
        Extract fitted sklearn attributes,
        """

        def is_valid_attribute(key: str) -> bool:
            return (
                not key.startswith("__")  # not private/internal
                and not key.startswith("_")  # not protected
                and key.endswith("_")  # sklearn convention
                and not key.endswith("__")  # not dunder
                and not isinstance(
                    getattr(type(estimator), key, None), property
                )  # not property
                and not callable(getattr(estimator, key))  # not method
            )

        # Collect attributes
        attribute_keys = [key for key in dir(estimator) if is_valid_attribute(key)]
        attribute_keys += _attribute_exceptions(type(estimator))
        attribute_keys += [
            key for key in GENERIC_PRIVATE_ATTRIBUTES if key in vars(estimator)
        ]
        if self._include_training_state:
            attribute_keys += _large_training_state(estimator)

        # Prevents attribute exceptions introduced in newer scikit-learn versions from breaking older versions of the serializer
        attributes = {
            key: getattr(estimator, key)
            for key in attribute_keys
            if hasattr(estimator, key)
        }

        # A neighbors estimator's search tree is rebuilt on load from its own state (see
        # _rebuild_neighbors_tree), so a stored tree is never used. A KDTree is still written
        # only so openmodels 0.2.2 can read the file; no older reader can load a BallTree, so
        # it's left out (smaller files).
        if isinstance(estimator, NeighborsBase) and isinstance(
            attributes.get("_tree"), BallTree
        ):
            del attributes["_tree"]

        # A search's scorer_ is rebuilt on load from its `scoring` param (see
        # _rebuild_derived_attributes). Scorer objects can't be written: a multi-metric
        # scorer_ (a dict of them) made saving fail.
        if isinstance(estimator, BaseSearchCV):
            attributes.pop("scorer_", None)

        # Gradient boosting's `_rng` (what warm_start draws from while growing more stages)
        # is NumPy's global RandomState when random_state=None; a stored copy would freeze
        # it, so it's left out and pointed back at the global one on load.
        if (
            isinstance(estimator, BaseGradientBoosting)
            and attributes.get("_rng") is np.random.mtrand._rand
        ):
            del attributes["_rng"]

        return attributes

    def convert_from_serializable(
        self, value: Any, value_type: Any = "none", value_dtype: Optional[str] = None
    ) -> Any:
        # Every estimator node goes through _deserialize_core (and so _resolve_class),
        # whatever its type tag: an unregistered class name has no tag handler and would
        # otherwise silently come back as a raw dict instead of raising.
        if (
            isinstance(value, dict)
            and "estimator_class" in value
            and isinstance(value_type, str)
            and value_type != "dict"
        ):
            return self._deserialize_core(value)
        # Same for Gaussian-process kernels ({"kernel_type", "params"}): routing by content
        # covers every kernel class, and an unknown kernel raises instead of loading as a dict.
        if (
            isinstance(value, dict)
            and "kernel_type" in value
            and "params" in value
            and isinstance(value_type, str)
            and value_type != "dict"
        ):
            return self._deserialize_kernel(value)
        # A Bunch (e.g. Voting*/Stacking*'s named_estimators_) is typed like a dict, under
        # its own name (see _get_dict_types).
        if (
            isinstance(value_type, dict)
            and len(value_type) == 1
            and isinstance(value_type.get("Bunch"), dict)
            and isinstance(value, dict)
        ):
            return Bunch(
                **self._deserialize_typed_dict(value, value_type["Bunch"], value_dtype)
            )
        return super().convert_from_serializable(value, value_type, value_dtype)

    # --- Handlers ---
    def _get_serializer_handlers(self):
        # important to run before super() to deal with possible np.ndarray of estimators
        return [
            (BaseEstimator, self._serialize_core),
            (BaseLoss, self._serialize_loss),
            ((KDTree, BallTree), self._serialize_search_tree),
            (Kernel, self._serialize_kernel),
            (Tree, self._serialize_tree),
            (TreePredictor, self._serialize_tree_predictor),
            # Before np.ndarray: a masked array is an ndarray subclass.
            (np.ma.MaskedArray, self._serialize_masked_array),
            (np.ndarray, self._serialize_estimators_collection),
            (_CalibratedClassifier, self._serialize_calibrated_classifier),
            (_BisectingTree, self._serialize_bisecting_tree),
            (_CurveScorer, self._serialize_curve_scorer),
            (_Scorer, self._serialize_scorer),
            (_CFNode, self._serialize_cfnode),
            # Callable, so these must come before the generic function handler in super().
            (make_column_selector, self._serialize_column_selector),
            (functools.partial, self._serialize_partial),
            (_SPLITTER_BASES, self._serialize_cv_splitter),
            (DistanceMetric, self._refuse_distance_metric),
            ((SGDOptimizer, AdamOptimizer), self._serialize_mlp_optimizer),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        # Register losses
        loss_handlers = [
            (loss_name, (lambda v, ln=loss_name: self._deserialize_loss(v, ln)))
            for loss_name in LOSS_CLASS_REGISTRY.keys()
        ]
        # Estimators
        estimator_handlers = [
            (est_name, self._deserialize_core) for est_name in self._by_name.keys()
        ]
        return (
            [
                ("estimators_collection", self._deserialize_estimators_collection),
                ("TreePredictor", self._deserialize_tree_predictor),
                ("_BisectingTree", self._deserialize_bisecting_tree),
                ("_CalibratedClassifier", self._deserialize_calibrated_classifier),
                ("_CurveScorer", self._deserialize_curve_scorer),
                ("_Scorer", self._deserialize_scorer),
                ("_CFNode", self._deserialize_cfnode),
                ("make_column_selector", self._deserialize_column_selector),
                ("partial", self._deserialize_partial),
                ("cv_splitter", self._deserialize_cv_splitter),
                (
                    "SGDOptimizer",
                    lambda v: self._deserialize_mlp_optimizer(v, SGDOptimizer),
                ),
                (
                    "AdamOptimizer",
                    lambda v: self._deserialize_mlp_optimizer(v, AdamOptimizer),
                ),
                ("MaskedArray", self._deserialize_masked_array),
            ]
            + loss_handlers
            + estimator_handlers
            + super()._get_deserializer_handlers()
        )

    # --- Sklearn specific serializers/deserializers ---
    def _serialize_bisecting_tree(self, tree: _BisectingTree) -> dict:
        # center/indices are serialized with an explicit dtype (rather than relying on the
        # generic convert_to_serializable, which loses dtype via a plain .tolist()) so that
        # e.g. a float32-fitted tree doesn't get silently widened to JSON's float64 on the
        # way back - predict()'s Cython inner loop requires the exact original buffer dtype.
        center = np.asarray(tree.center)
        indices = np.asarray(tree.indices)
        return {
            "center": self.convert_to_serializable(center),
            "center_dtype": str(center.dtype),
            "indices": self.convert_to_serializable(indices),
            "indices_dtype": str(indices.dtype),
            "score": self.convert_to_serializable(tree.score),
            "label": getattr(tree, "label", None),
            "left": self._serialize_bisecting_tree(tree.left) if tree.left else None,
            "right": self._serialize_bisecting_tree(tree.right) if tree.right else None,
        }

    def _deserialize_bisecting_tree(self, data: dict) -> _BisectingTree:
        if data is None:
            return None
        node = _BisectingTree(
            center=np.array(data["center"], dtype=data.get("center_dtype")),
            indices=np.array(data["indices"], dtype=data.get("indices_dtype")),
            score=data["score"],
        )
        if data.get("label") is not None:
            node.label = data["label"]
        node.left = self._deserialize_bisecting_tree(data["left"])
        node.right = self._deserialize_bisecting_tree(data["right"])
        return node

    def _serialize_masked_array(self, value: np.ma.MaskedArray) -> Dict[str, Any]:
        """
        A masked array (a search's cv_results_["param_*"] columns): data, mask, shape and
        dtype. Masked slots are written as the array's fill value, or None for object arrays,
        whose elements (strings, None, dicts, estimators, ...) are typed one by one.
        """
        mask = np.ma.getmaskarray(value).ravel()
        serialized: Dict[str, Any] = {
            "mask": mask.tolist(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        if value.dtype == np.dtype("O"):
            items = [
                None if masked else item
                for item, masked in zip(value.data.ravel().tolist(), mask)
            ]
            serialized["data"] = self.convert_to_serializable(items)
            serialized["types"] = [
                self._get_nested_types(item, in_dict=True) for item in items
            ]
        else:
            serialized["data"] = self.convert_to_serializable(value.filled().ravel())
        return serialized

    def _deserialize_masked_array(self, data: Dict[str, Any]) -> np.ma.MaskedArray:
        shape = tuple(data["shape"])
        mask = np.array(data["mask"], dtype=bool).reshape(shape)
        values: np.ndarray
        if "types" in data:
            items = [
                self.convert_from_serializable(item, item_type)
                for item, item_type in zip(data["data"], data["types"])
            ]
            # Filled one by one: np.array would turn list or tuple elements into dimensions.
            values = np.empty(len(items), dtype=object)
            for i, item in enumerate(items):
                values[i] = item
        else:
            values = np.array(data["data"], dtype=np.dtype(data["dtype"]))
        return np.ma.MaskedArray(values.reshape(shape), mask=mask)

    def _serialize_calibrated_classifier(
        self, obj: _CalibratedClassifier
    ) -> Dict[str, Any]:
        # Serialize estimator, calibrators (list), classes, and method
        return {
            "estimator": self.convert_to_serializable(obj.estimator),
            "calibrators": self.convert_to_serializable(obj.calibrators),
            "classes": self.convert_to_serializable(obj.classes),
            "method": obj.method,
        }

    def _deserialize_calibrated_classifier(
        self, data: Dict[str, Any]
    ) -> _CalibratedClassifier:
        estimator = self._deserialize_core(data["estimator"])
        calibrators = [self._deserialize_core(c) for c in data["calibrators"]]
        classes = np.array(data["classes"])
        method = data["method"]
        return _CalibratedClassifier(
            estimator, calibrators, classes=classes, method=method
        )

    def _serialize_cfnode(self, node: _CFNode) -> Dict[str, Any]:
        """
        Recursively serialize a Birch _CFNode and its full subtree of _CFSubcluster/_CFNode
        descendants (a _CFSubcluster's `child_` is where the tree actually recurses one level
        down). Captures the real fitted state - not just the node's scalar config - so
        predict()/partial_fit() keep working after a round-trip.

        Also captures the doubly-linked prev_leaf_/next_leaf_ chain Birch threads across leaf
        nodes only (used by Birch._get_leaves() for fast traversal). A leaf's neighbor can live
        outside this node's own subtree - e.g. root_'s leftmost leaf's prev_leaf_ is
        Birch.dummy_leaf_, a sibling top-level attribute serialized independently - such refs
        are tagged "external" and cross-linked after deserialization by
        _resolve_birch_leaf_links, since node_id namespaces are local to each top-level
        _serialize_cfnode call.
        """
        node_ids: Dict[int, int] = {}

        def get_id(n: _CFNode) -> int:
            key = id(n)
            if key not in node_ids:
                node_ids[key] = len(node_ids)
            return node_ids[key]

        # Assign every reachable node an id up front so leaf_ref can resolve a ref to a node
        # not yet visited by the (depth-first) serialize_node walk below.
        def collect(n: _CFNode) -> None:
            get_id(n)
            for sub in n.subclusters_:
                if sub.child_ is not None:
                    collect(sub.child_)

        collect(node)

        def leaf_ref(neighbor: Optional[_CFNode]) -> Union[int, str, None]:
            if neighbor is None:
                return None
            return node_ids.get(id(neighbor), "external")

        def serialize_subcluster(sub: _CFSubcluster) -> Dict[str, Any]:
            centroid = np.asarray(sub.centroid_)
            linear_sum = np.asarray(sub.linear_sum_)
            return {
                "n_samples_": sub.n_samples_,
                # squared_sum_/sq_norm_ are np.dot(...) results - numpy scalars (e.g.
                # np.float32), not plain Python floats - so they need convert_to_serializable's
                # np.generic handling (.item()) to be JSON-safe.
                "squared_sum_": self.convert_to_serializable(sub.squared_sum_),
                "sq_norm_": self.convert_to_serializable(sub.sq_norm_),
                "linear_sum_": self.convert_to_serializable(linear_sum),
                "linear_sum_dtype": str(linear_sum.dtype),
                "centroid_": self.convert_to_serializable(centroid),
                "centroid_dtype": str(centroid.dtype),
                "child": serialize_node(sub.child_) if sub.child_ is not None else None,
            }

        def serialize_node(n: _CFNode) -> Dict[str, Any]:
            return {
                "node_id": get_id(n),
                "threshold": n.threshold,
                "branching_factor": n.branching_factor,
                "is_leaf": n.is_leaf,
                "n_features": n.n_features,
                "dtype": str(n.init_centroids_.dtype),
                "subclusters": [serialize_subcluster(sub) for sub in n.subclusters_],
                "prev_leaf_ref": leaf_ref(n.prev_leaf_) if n.is_leaf else None,
                "next_leaf_ref": leaf_ref(n.next_leaf_) if n.is_leaf else None,
            }

        return serialize_node(node)

    def _deserialize_cfnode(self, data: dict) -> Optional[_CFNode]:
        """
        Deserialize a Birch _CFNode subtree (inverse of _serialize_cfnode). Rebuilds each node
        by replaying the real _CFNode.append_subcluster()/_CFSubcluster construction path
        rather than hand-assembling the init_centroids_/centroids_ view relationship, for
        structural parity with what Birch.fit() itself produces.

        Old (pre-fix) serialized files only ever captured a node's scalar config (no
        "subclusters"/"node_id"/leaf-ref keys) - those fields are read via .get() with the
        same defaults the old stub used, so old files keep deserializing to the same
        structure-less (broken-but-non-crashing) node as before, not retroactively fixed.
        """
        if data is None:
            return None

        nodes: Dict[int, _CFNode] = {}

        def deserialize_subcluster(sub_data: dict) -> _CFSubcluster:
            linear_sum = np.array(
                self.convert_from_serializable(sub_data["linear_sum_"]),
                dtype=sub_data.get("linear_sum_dtype"),
            )
            subcluster = _CFSubcluster(linear_sum=linear_sum)
            subcluster.n_samples_ = sub_data["n_samples_"]
            subcluster.squared_sum_ = sub_data["squared_sum_"]
            subcluster.sq_norm_ = sub_data["sq_norm_"]
            subcluster.centroid_ = np.array(
                self.convert_from_serializable(sub_data["centroid_"]),
                dtype=sub_data.get("centroid_dtype"),
            )
            if sub_data.get("child") is not None:
                subcluster.child_ = deserialize_node(sub_data["child"])
            return subcluster

        def deserialize_node(node_data: dict) -> _CFNode:
            node = _CFNode(
                threshold=node_data["threshold"],
                branching_factor=node_data["branching_factor"],
                is_leaf=node_data["is_leaf"],
                n_features=node_data["n_features"],
                dtype=np.dtype(node_data.get("dtype") or np.float64),
            )
            node_id = node_data.get("node_id")
            if node_id is not None:
                nodes[node_id] = node
            for sub_data in node_data.get("subclusters", []):
                node.append_subcluster(deserialize_subcluster(sub_data))
            return node

        root = deserialize_node(data)

        # Second pass: wire up leaf refs now that every node in this subtree has been built
        # (and thus has an id in `nodes`, regardless of forward/backward reference order).
        def link_leaves(node_data: dict) -> None:
            if node_data["is_leaf"]:
                node = nodes[node_data["node_id"]]
                for ref_key, attr in (
                    ("prev_leaf_ref", "prev_leaf_"),
                    ("next_leaf_ref", "next_leaf_"),
                ):
                    ref = node_data.get(ref_key)
                    if ref is None:
                        setattr(node, attr, None)
                    elif ref == "external":
                        self._birch_pending_leaf_links.append((node, attr))
                    else:
                        setattr(node, attr, nodes[ref])
            for sub_data in node_data.get("subclusters", []):
                if sub_data.get("child") is not None:
                    link_leaves(sub_data["child"])

        if "node_id" in data:
            link_leaves(data)

        return root

    def _resolve_birch_leaf_links(self) -> None:
        """
        Cross-link the two independently-deserialized Birch._CFNode graphs (root_ and
        dummy_leaf_): dummy_leaf_.next_leaf_ always points at the current globally-leftmost
        leaf inside root_'s tree, and that leaf's prev_leaf_ points back at dummy_leaf_. Since
        root_ and dummy_leaf_ are deserialized as independent top-level attributes (in
        whichever order they appear in the serialized data), _deserialize_cfnode can't resolve
        this pointer itself - it queues each side on self._birch_pending_leaf_links, and this
        is called once both attributes are guaranteed to be set.
        """
        pending = self._birch_pending_leaf_links
        self._birch_pending_leaf_links = []
        prev_pending = [node for node, attr in pending if attr == "prev_leaf_"]
        next_pending = [node for node, attr in pending if attr == "next_leaf_"]
        if len(prev_pending) == 1 and len(next_pending) == 1:
            prev_pending[0].prev_leaf_ = next_pending[0]
            next_pending[0].next_leaf_ = prev_pending[0]
        elif pending:
            warnings.warn(
                "Could not resolve Birch's dummy_leaf_/root_ leaf-chain link after "
                "deserialization (unexpected pending link shape); partial_fit()/predict() may "
                "not walk the full leaf chain.",
                UserWarning,
            )

    def _serialize_tree(self, tree: Tree) -> Dict[str, Any]:
        """
        Serializes a sklearn.tree._tree.Tree object to a dictionary.

        Parameters:
            tree (sklearn.tree._tree.Tree): The internal tree structure from a fitted tree-based model (e.g., model.tree_)

        Returns:
            dict: Serialized tree attributes
        """
        state = tree.__getstate__()

        return {
            "n_features": tree.n_features,
            "n_outputs": tree.n_outputs,
            "n_classes": tree.n_classes.tolist(),
            "state": {
                k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in state.items()
            },
            "nodes_dtype": [list(t) for t in state["nodes"].dtype.descr],  # for JSON
        }

    def _deserialize_tree(self, tree_data: Dict[str, Any]) -> Tree:
        """
        Deserializes a dictionary representation of a tree back to a sklearn.tree._tree.Tree object.

        The node arrays are validated (see `_tree_validation`): scikit-learn walks them without
        bounds checks, so a crafted file could otherwise crash or hang `predict`.
        """
        validate_tree_header(
            tree_data["n_features"], tree_data["n_outputs"], tree_data["n_classes"]
        )
        tree = Tree(
            tree_data["n_features"],
            np.array(tree_data["n_classes"], dtype=np.intp),
            tree_data["n_outputs"],
        )

        state = {}
        for key, value in tree_data["state"].items():
            if key == "nodes":
                # Restore dtype
                nodes_dtype_descr = [
                    tuple(field) for field in tree_data["nodes_dtype"] if field[0] != ""
                ]
                nodes_dtype = np.dtype(nodes_dtype_descr)
                if isinstance(value, list) and value and isinstance(value[0], list):
                    value = [tuple(row) for row in value]
                state["nodes"] = np.array(value, dtype=nodes_dtype)
            else:
                state[key] = np.array(value)

        if "nodes" not in state:
            raise DeserializationError("Tree state has no nodes.")
        validate_tree_node_count(state, state["nodes"])
        tree.__setstate__(state)
        validate_tree(tree)
        return tree

    def _serialize_tree_predictor(self, predictor: TreePredictor) -> Dict[str, Any]:
        """
        Serialize a sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor object.
        """
        return {
            "nodes": self.convert_to_serializable(predictor.nodes),
            "binned_left_cat_bitsets": self.convert_to_serializable(
                predictor.binned_left_cat_bitsets
            ),
            "raw_left_cat_bitsets": self.convert_to_serializable(
                predictor.raw_left_cat_bitsets
            ),
        }

    def _deserialize_tree_predictor(self, data: Dict[str, Any]) -> TreePredictor:
        node_dtype = np.dtype(
            [
                ("value", "<f8"),
                ("count", "<u4"),
                ("feature_idx", "<i8"),
                ("num_threshold", "<f8"),
                ("missing_go_to_left", "u1"),
                ("left", "<u4"),
                ("right", "<u4"),
                ("gain", "<f8"),
                ("depth", "<u4"),
                ("is_leaf", "u1"),
                ("bin_threshold", "u1"),
                ("is_categorical", "u1"),
                ("bitset_idx", "<u4"),
            ]
        )
        nodes_list = [tuple(row) for row in data["nodes"]]
        nodes = np.array(nodes_list, dtype=node_dtype)

        def ensure_2d_uint32(arr):
            arr = np.array(arr, dtype="uint32")
            if arr.ndim == 1:
                # If empty, shape should be (0, 8)
                if arr.size == 0:
                    arr = arr.reshape((0, 8))
                else:
                    arr = arr.reshape((-1, 8))
            return arr

        binned_left_cat_bitsets = ensure_2d_uint32(data["binned_left_cat_bitsets"])
        raw_left_cat_bitsets = ensure_2d_uint32(data["raw_left_cat_bitsets"])

        predictor = TreePredictor(
            nodes=nodes,
            binned_left_cat_bitsets=binned_left_cat_bitsets,
            raw_left_cat_bitsets=raw_left_cat_bitsets,
        )
        validate_tree_predictor(predictor)
        return predictor

    def _serialize_loss(self, value: BaseLoss) -> Dict[str, Any]:
        """
        Serialize a scikit-learn loss object as its constructor parameters.

        Some parameters (`PinballLoss`'s `quantile`, `HuberLoss`'s `delta`, `HalfTweedieLoss`'s
        `power`) are kept only on the loss's compiled `closs` object, not as Python attributes,
        so they're read from there when the attribute is missing. The array API runtime args
        aren't saved (see `_LOSS_RUNTIME_ARGS`).
        """
        closs = getattr(value, "closs", None)
        params = {}
        for k in inspect.signature(type(value).__init__).parameters:
            if k == "self" or k in _LOSS_RUNTIME_ARGS:
                continue
            v = getattr(value, k, None)
            if v is None and closs is not None:
                v = getattr(closs, k, None)
            params[k] = v
        return {"params": params}

    def _deserialize_loss(self, value: Dict[str, Any], loss_name: str) -> BaseLoss:
        """
        Rebuild a loss from its saved constructor parameters, keeping only those the running
        scikit-learn accepts (a file may come from another version). A parameter saved as
        null whose constructor default isn't None (`quantile` in files written before 0.3.0)
        falls back to the default; estimators that own a loss rebuild it from their own params
        afterwards anyway (`_rebuild_derived_attributes`).
        """
        loss_cls = LOSS_CLASS_REGISTRY[loss_name]
        accepted = inspect.signature(loss_cls.__init__).parameters
        params = {
            k: v
            for k, v in (value.get("params") or {}).items()
            if k in accepted
            and k not in _LOSS_RUNTIME_ARGS
            and not (v is None and accepted[k].default is not None)
        }
        return loss_cls(**params)

    def _serialize_search_tree(self, value: Union[KDTree, BallTree]) -> Dict[str, Any]:
        """
        Serialize a KDTree/BallTree as the inputs it's rebuilt from: its data and its sample
        weights (None when unweighted). The weights are stored only inside the tree - e.g.
        KernelDensity keeps them nowhere else. The metric and leaf_size live on the owning
        estimator, which rebuilds the tree with them on load (`_rebuild_neighbors_tree`,
        `_rebuild_kernel_density_tree`). dtype is captured explicitly (same reasoning as
        _serialize_bisecting_tree) so non-float64 data isn't silently widened by JSON.
        """
        data = np.array(value.data)
        sample_weight = value.sample_weight
        return {
            "data": self.convert_to_serializable(data),
            "data_dtype": str(data.dtype),
            "sample_weight": (
                None
                if sample_weight is None
                else self.convert_to_serializable(np.asarray(sample_weight))
            ),
        }

    def _deserialize_search_tree(
        self, tree_data: Dict[str, Any], tree_cls: Type[Union[KDTree, BallTree]]
    ) -> Union[KDTree, BallTree]:
        """
        Rebuild a KDTree/BallTree from its data and sample weights, with the default metric
        and leaf_size. Estimators that own a tree rebuild it again with their real metric
        (see `_serialize_search_tree`). Files written before 0.2.3 have no "sample_weight".
        """
        data = np.array(tree_data["data"], dtype=tree_data.get("data_dtype"))
        sample_weight = tree_data.get("sample_weight")
        return tree_cls(
            data,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight),
        )

    def _rebuild_kernel_density_tree(self, model: BaseEstimator) -> None:
        """
        Rebuild a KernelDensity's `tree_` exactly as `KernelDensity.fit` builds it: the loaded
        tree's class, data and sample weights, plus the estimator's `metric`, `leaf_size` and
        `metric_params` (which the loaded tree, built with defaults, lacks).
        """
        tree = getattr(model, "tree_", None)
        if not isinstance(model, KernelDensity) or not isinstance(
            tree, (KDTree, BallTree)
        ):
            return
        sample_weight = tree.sample_weight
        model.tree_ = type(tree)(
            np.asarray(tree.data),
            metric=model.metric,
            leaf_size=model.leaf_size,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight),
            **(model.metric_params or {}),
        )

    def _rebuild_neighbors_tree(self, model: BaseEstimator) -> None:
        """
        Rebuild a neighbors estimator's search tree (`_tree`) from its own fitted state,
        exactly as `NeighborsBase._fit` builds it: `KDTree`/`BallTree` over `_fit_X` with
        `leaf_size`, `effective_metric_` and `effective_metric_params_`. The tree is
        deterministic in those inputs, so the result is identical to the original.

        Rebuilding instead of restoring a stored tree means files never need to carry one:
        regressors never stored `_tree` at all, and the trees older files did store were
        rebuilt as `KDTree(data)`, dropping the metric and leaf_size (wrong neighbors for any
        non-euclidean metric). Models fitted with `brute` (e.g. on sparse data) have no tree,
        and files missing any of the inputs are left as they are.
        """
        if not isinstance(model, NeighborsBase) or not all(
            hasattr(model, attr) for attr in _NEIGHBORS_TREE_INPUTS
        ):
            return
        fit_method = model._fit_method
        if fit_method not in ("kd_tree", "ball_tree"):
            model._tree = None  # "brute", as NeighborsBase._fit sets it
            return
        tree_cls = KDTree if fit_method == "kd_tree" else BallTree
        model._tree = tree_cls(
            model._fit_X,
            model.leaf_size,
            metric=model.effective_metric_,
            **model.effective_metric_params_,
        )

    def _rebuild_derived_attributes(self, model: BaseEstimator) -> None:
        """
        Recompute private attributes that `fit` derives from fitted state openmodels does save,
        exactly as `fit` computes them, so files without them (every file written by 0.2.x)
        load complete:

        - The loss of gradient boosting (`GradientBoosting*`, `HistGradientBoosting*`: `_loss`)
          and of GLMs (`PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`: `_base_loss`),
          always, from the estimator's own params via `_get_loss`, as `fit` builds it. The
          saved loss is only for older readers: files written before 0.3.0 saved `PinballLoss`'s
          `quantile` as null and `HalfTweedieLoss`'s `power` as 0.0 (silently changing
          `TweedieRegressor.score`). `sample_weight` only changes the loss during training,
          never its link.
        - `GradientBoosting*._rng`, which `warm_start` draws from: NumPy's global RandomState
          when `random_state` is None (never stored), and the `random_state` object itself when
          that's a RandomState (see `_restore_gradient_boosting_rng`).
        - `HistGradientBoosting*._n_features`, needed by `staged_predict*`: the input width.
        - An MLP's `_best_coefs`/`_best_intercepts` (never saved): the very lists `coefs_` and
          `intercepts_` are. That's what scikit-learn leaves after an early-stopping fit, and
          training updates both in place, so a warm_start fit that doesn't improve restores
          the current weights. (After a fit without early stopping they're scikit-learn's
          initial weights, which it never reads unless early stopping is turned on later.)
        - `HistGradientBoosting*._scorer`, which `warm_start` scores early stopping with when
          `scoring` isn't "loss": built from `scoring` by `check_scoring`, as the first `fit` does.
        - `LabelPropagation`/`LabelSpreading` with `kernel="knn"`: `nn_fit`, set to None, which
          makes scikit-learn rebuild it from `X_` on first use, exactly as `fit` built it.
        - libsvm estimators with `kernel="precomputed"`: `support_vectors_` is an empty
          `(0, 0)` array, which a file stores as `[]` and loads back 1-D. libsvm needs it 2-D.
        - `LinearDiscriminantAnalysis._max_components`, needed by `transform`.
        - A search's (`GridSearchCV`, ...) `scorer_`, needed by `score`: built from its `scoring`
          param by `_get_scorers`, as `fit` does. It's never saved (see
          `_extract_estimator_attributes`).
        - `TunedThresholdClassifierCV._curve_scorer`, whose `pos_label` `predict` reads: always,
          from `scoring` by `_get_curve_scorer`, as `fit` builds it. The saved one only records
          a registered scorer's name, for older readers; it loses a `make_scorer`'s function
          and kwargs.
        """
        if isinstance(
            model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
        ) and hasattr(model, "n_trees_per_iteration_"):
            model._loss = model._get_loss(sample_weight=None)
            if not hasattr(model, "_n_features"):
                model._n_features = model.n_features_in_
            # Early stopping on a metric scores with `_scorer`, which fit only builds on the
            # first call and warm_start reuses: built here from `scoring`, as that call does.
            model._scorer = (
                check_scoring(model, model.scoring)
                if getattr(model, "do_early_stopping_", False)
                and not (isinstance(model.scoring, str) and model.scoring == "loss")
                else None
            )
        if isinstance(model, BaseMultilayerPerceptron) and hasattr(model, "coefs_"):
            if model.early_stopping or not hasattr(model, "_best_coefs"):
                model._best_coefs = model.coefs_
                model._best_intercepts = model.intercepts_
        if isinstance(model, BaseGradientBoosting) and hasattr(model, "estimators_"):
            model._loss = model._get_loss(sample_weight=None)
            self._restore_gradient_boosting_rng(model)
        if isinstance(model, _GeneralizedLinearRegressor) and hasattr(model, "coef_"):
            model._base_loss = model._get_loss()
        if (
            isinstance(model, BaseLabelPropagation)
            and model.kernel == "knn"
            and hasattr(model, "X_")
            and not hasattr(model, "nn_fit")
        ):
            model.nn_fit = None
        if (
            isinstance(model, BaseLibSVM)
            and model.kernel == "precomputed"
            and np.asarray(getattr(model, "support_vectors_", [[]])).size == 0
        ):
            model.support_vectors_ = np.empty((0, 0), dtype=np.float64)
        if (
            isinstance(model, LinearDiscriminantAnalysis)
            and hasattr(model, "classes_")
            and not hasattr(model, "_max_components")
        ):
            max_components = min(len(model.classes_) - 1, model.n_features_in_)
            model._max_components = (
                max_components if model.n_components is None else model.n_components
            )
        if (
            isinstance(model, BaseSearchCV)
            and hasattr(model, "multimetric_")
            and not hasattr(model, "scorer_")
        ):
            scorers, _ = model._get_scorers()
            model.scorer_ = (
                scorers._scorers if isinstance(scorers, _MultimetricScorer) else scorers
            )
        if isinstance(model, TunedThresholdClassifierCV) and hasattr(
            model, "estimator_"
        ):
            model._curve_scorer = model._get_curve_scorer()

    @staticmethod
    def _restore_gradient_boosting_rng(model: BaseEstimator) -> None:
        """
        Gradient boosting's `_rng` is `check_random_state(random_state)` from the first fit,
        so with random_state=None it's NumPy's global RandomState (never stored, see
        `_extract_estimator_attributes`; files before 0.3.0 never stored it either), and with
        a RandomState param it's that very object, which warm_start's validation split also
        draws from. A file holds the two as separate copies; they're the same object again
        when their states match, as they did at save.
        """
        rng, param = getattr(model, "_rng", None), model.random_state
        if rng is None and param is None:
            model._rng = np.random.mtrand._rand
        elif (
            isinstance(rng, np.random.RandomState)
            and isinstance(param, np.random.RandomState)
            and _same_random_state(rng, param)
        ):
            model._rng = param

    def _warn_unrecoverable_state(
        self, model: BaseEstimator, attributes: Dict[str, Any]
    ) -> None:
        """
        Warn about fitted state that older files never stored and that can't be derived on
        load. Checked per node on what the node holds, because the format version is only
        recorded on the root and these estimators are usually nested (e.g. in a Pipeline).
        Saving the loaded model again doesn't help: the state is gone, so it has to be refitted.
        """
        if (
            isinstance(model, (OneHotEncoder, OrdinalEncoder))
            and attributes.get("_infrequent_enabled")
            and "_infrequent_indices" not in attributes
        ):
            warnings.warn(
                f"This {type(model).__name__} uses infrequent categories (min_frequency or "
                "max_categories) and was saved before openmodels 0.3.0, which didn't store "
                "which categories are infrequent, so transform and inverse_transform will "
                "fail. Fit it again and save it with this version.",
                UserWarning,
            )
        tree = attributes.get("tree_")
        if (
            isinstance(model, KernelDensity)
            and isinstance(tree, dict)
            and "sample_weight" not in tree
        ):
            warnings.warn(
                "This KernelDensity was saved before openmodels 0.2.3, which didn't store "
                "sample weights. If it was fitted with sample_weight, its densities are now "
                "wrong: they're computed as if unweighted. Fit it again and save it with this "
                "version.",
                UserWarning,
            )
        if (
            isinstance(model, ColumnTransformer)
            and "transformers_" in attributes
            and "_transformer_to_input_indices" not in attributes
        ):
            warnings.warn(
                "This ColumnTransformer was saved before openmodels 0.2.3, which didn't store "
                "its column index map, so transform on DataFrames, get_feature_names_out and "
                'set_output(transform="pandas") will fail. Fit it again and save it with this '
                "version.",
                UserWarning,
            )

    def _serialize_estimators_collection(
        self, value: Union[np.ndarray, List[BaseEstimator]]
    ) -> List[Any]:
        # Accept both numpy arrays and lists of estimators
        if isinstance(value, np.ndarray):
            if (
                value.dtype == np.dtype("O")
                and value.size > 0
                and isinstance(value.ravel()[0], BaseEstimator)
            ):
                return [
                    [self.convert_to_serializable(est) for est in row] for row in value
                ]
            return self._serialize_ndarray(value)

        if (
            isinstance(value, (list, tuple))
            and value
            and isinstance(value[0], BaseEstimator)
        ):
            return [self.convert_to_serializable(est) for est in value]
        return value

    def _deserialize_estimators_collection(
        self, value: List[Any]
    ) -> Union[np.ndarray, List[BaseEstimator]]:
        # Handle list of lists (array) or flat list (meta-estimator)
        if isinstance(value, list) and value:
            if isinstance(value[0], list):
                # 2D array
                arr = []
                for row in value:
                    arr.append(
                        [
                            (
                                self._deserialize_core(est)
                                if isinstance(est, dict) and "estimator_class" in est
                                else est
                            )
                            for est in row
                        ]
                    )
                return np.array(arr, dtype=object)
            else:
                # Flat list
                return [
                    (
                        self._deserialize_core(est)
                        if isinstance(est, dict) and "estimator_class" in est
                        else est
                    )
                    for est in value
                ]
        return value

    def _serialize_kernel(self, kernel: Kernel) -> Dict[str, Any]:
        """
        Recursively serialize a sklearn.gaussian_process.kernels.Kernel object as its class
        name and constructor params. Params that are kernels - also inside lists, e.g.
        CompoundKernel's `kernels` - are serialized recursively; every other value goes through
        convert_to_serializable (e.g. a fitted anisotropic length_scale ndarray).
        """
        return {
            "kernel_type": type(kernel).__name__,
            "params": {
                k: self._serialize_kernel_value(v)
                for k, v in kernel.get_params(deep=False).items()
            },
        }

    def _serialize_kernel_value(self, value: Any) -> Any:
        if isinstance(value, Kernel):
            return self._serialize_kernel(value)
        if isinstance(value, (list, tuple)):
            return [self._serialize_kernel_value(v) for v in value]
        return self.convert_to_serializable(value)

    def _deserialize_kernel(self, data: Dict[str, Any]) -> Kernel:
        """
        Recursively deserialize a kernel dict back to a Kernel object. `kernel_type` comes from
        the file, so it must name a concrete Kernel class in sklearn.gaussian_process.kernels
        (looked up as an attribute of that already-imported module; nothing is imported), never
        any other callable there.
        """
        kernel_type = data.get("kernel_type")
        kernel_cls = (
            getattr(_gp_kernels, kernel_type, None)
            if isinstance(kernel_type, str) and not kernel_type.startswith("_")
            else None
        )
        if not (
            isinstance(kernel_cls, type)
            and issubclass(kernel_cls, Kernel)
            and not inspect.isabstract(kernel_cls)
        ):
            raise DeserializationError(f"Unknown kernel type '{kernel_type}'")
        return kernel_cls(
            **{
                k: self._deserialize_kernel_value(v)
                for k, v in data.get("params", {}).items()
            }
        )

    def _deserialize_kernel_value(self, value: Any) -> Any:
        if isinstance(value, dict) and "kernel_type" in value:
            return self._deserialize_kernel(value)
        if isinstance(value, list):
            return [self._deserialize_kernel_value(v) for v in value]
        return value

    def _to_typed_payload(self, key: str, parts: Dict[str, Any]) -> Dict[str, Any]:
        """
        `{key: parts, "types", "dtypes"}`: a dict of an object's parts saved as a typed dict,
        so each part is saved and restored like any other value (arrays, NumPy scalars,
        RandomState, tuples...). The shape of the `partial` and `cv_splitter` tags.
        """
        return {
            key: self.convert_to_serializable(parts),
            "types": self._get_nested_types(parts),
            "dtypes": self._get_nested_dtypes(parts),
        }

    def _from_typed_payload(self, key: str, value: Any) -> Dict[str, Any]:
        """Inverse of `_to_typed_payload`: the restored parts dict."""
        if not isinstance(value, dict) or not isinstance(value.get(key), dict):
            raise DeserializationError(f"Invalid {key} in the model file")
        try:
            parts = self.convert_from_serializable(
                value[key], value.get("types", "dict"), value.get("dtypes")
            )
        except DeserializationError:
            raise
        except (TypeError, ValueError, OverflowError) as e:
            # A value that doesn't fit its own type entry (e.g. null typed as float).
            raise DeserializationError(f"Invalid {key} in the model file: {e}") from e
        if not isinstance(parts, dict):
            raise DeserializationError(f"Invalid {key} in the model file")
        return parts

    def _serialize_partial(self, value: functools.partial) -> Dict[str, Any]:
        """
        Serialize a `functools.partial` (e.g. HistGradientBoosting's categorical
        `_preprocessor` holds `FunctionTransformer(partial(check_array, ...))`) as a typed dict
        of its function, positional args and keywords, so each part is saved and restored like
        any other value. The function must be one `_deserialize_function` can load: a partial
        is a way of calling a function, not of storing other callable objects.
        """
        parts = {
            "func": value.func,
            "args": list(value.args),
            "keywords": dict(value.keywords),
        }
        typed = self._to_typed_payload("partial", parts)
        types = typed["types"]
        func_type = types["dict"]["func"] if isinstance(types, dict) else None
        if func_type not in _PARTIAL_FUNC_TYPES:
            raise SerializationError(
                f"Can't serialize {value!r}: a partial's function must be a function, not "
                f"{type(value.func).__name__}"
            )
        return typed

    def _deserialize_partial(self, value: Any) -> functools.partial:
        """
        Inverse of `_serialize_partial`. The function goes through the same allowlist as any
        function reference (`_deserialize_function`); its tag is checked first, so the file
        can't make it some other callable. The args and keywords are the file's, as for a
        `FunctionTransformer`'s `kw_args`.
        """
        types = value.get("types") if isinstance(value, dict) else None
        func_type = (
            types.get("dict", {}).get("func") if isinstance(types, dict) else None
        )
        if func_type not in _PARTIAL_FUNC_TYPES or not isinstance(
            value.get("partial"), dict
        ):
            raise DeserializationError(
                f"Invalid functools.partial in the model file (function type {func_type!r})"
            )
        parts = self._from_typed_payload("partial", value)
        func, args, keywords = (
            parts.get("func"),
            parts.get("args", []),
            parts.get("keywords", {}),
        )
        if (
            not callable(func)
            or not isinstance(args, (list, tuple))
            or not isinstance(keywords, dict)
            or not all(isinstance(k, str) for k in keywords)
        ):
            raise DeserializationError("Invalid functools.partial in the model file")
        return functools.partial(func, *args, **keywords)

    def _refuse_distance_metric(self, value: DistanceMetric) -> NoReturn:
        """
        A `DistanceMetric` object (`metric=DistanceMetric.get_metric("minkowski", p=3)`) keeps
        its params only in compiled state, so it can't be saved without handing file arrays to
        unchecked Cython code on load. The same model is expressed by the metric's name plus
        `metric_params`, which saves; say so at save time, for every format (pickle would
        otherwise write a file that fails on load).
        """
        name = _distance_metric_name(type(value))
        if name == "pyfunc":
            hint = "pass the function itself as metric=..."
        else:
            hint = f"use metric={name or '<name>'!r} with its parameters in metric_params={{...}}"
        raise SerializationError(
            f"Can't serialize a DistanceMetric object ({type(value).__name__}): {hint} instead"
        )

    def _serialize_mlp_optimizer(self, value: Any) -> Dict[str, Any]:
        """
        An MLP's optimizer (`SGDOptimizer`/`AdamOptimizer`), saved only with
        `include_training_state=True`: its fields as a typed dict, so the moment and velocity
        arrays keep their dtype. Refused if it holds fields this version doesn't know (a
        scikit-learn version that changed the class), rather than saving it incompletely.
        """
        cls = type(value)
        fields = _OPTIMIZER_FIELDS.get(cls)
        if fields is None or set(vars(value)) != set(fields):
            raise SerializationError(
                f"Can't serialize the MLP optimizer {cls.__qualname__} with fields "
                f"{sorted(vars(value))}"
            )
        return self._to_typed_payload(
            "optimizer", {key: getattr(value, key) for key in fields}
        )

    def _deserialize_mlp_optimizer(self, value: Any, cls: type) -> Any:
        """
        Inverse of `_serialize_mlp_optimizer`: exactly the class's fields, each checked
        (`_OPTIMIZER_FIELDS`), then built through the constructor (with no params) and its
        running state set. Whether the arrays fit the model is checked once the model is
        complete (`_check_mlp_optimizer`).
        """
        name = cls.__name__
        parts = self._from_typed_payload("optimizer", value)
        fields = _OPTIMIZER_FIELDS[cls]
        if set(parts) != set(fields):
            raise DeserializationError(
                f"Invalid {name} in the model file: expected the fields {sorted(fields)}"
            )
        for key, kind in fields.items():
            if not _valid_optimizer_field(parts[key], kind):
                raise DeserializationError(
                    f"Invalid {name} in the model file: bad {key} {parts[key]!r}"[:200]
                )
        optimizer = cls([], **{key: parts[key] for key in _OPTIMIZER_INIT[cls]})
        for key in fields:
            if key not in _OPTIMIZER_INIT[cls]:
                setattr(optimizer, key, parts[key])
        return optimizer

    @staticmethod
    def _check_mlp_optimizer(model: BaseEstimator) -> None:
        """
        An MLP optimizer updates `coefs_ + intercepts_` pairwise with its arrays (`zip`), so
        a missing, extra or differently shaped array would make NumPy skip or broadcast an
        update and train a wrong model without an error. One array per parameter, in order,
        each its parameter's shape.
        """
        optimizer = getattr(model, "_optimizer", None)
        if not isinstance(model, BaseMultilayerPerceptron) or optimizer is None:
            return
        params = list(getattr(model, "coefs_", [])) + list(
            getattr(model, "intercepts_", [])
        )
        expected = [np.shape(p) for p in params]
        names = (
            ("ms", "vs") if isinstance(optimizer, AdamOptimizer) else ("velocities",)
        )
        for name in names:
            shapes = [np.shape(a) for a in getattr(optimizer, name)]
            if shapes != expected:
                raise DeserializationError(
                    f"{type(model).__name__}._optimizer.{name} has shapes {shapes}, "
                    f"expected the weights' and biases' {expected}; the file is corrupt or "
                    "was crafted."
                )

    def _serialize_cv_splitter(self, value: Any) -> Dict[str, Any]:
        """
        Serialize a scikit-learn cross-validation splitter (`cv=KFold(5, shuffle=True)`) as
        its class name and constructor params, read as scikit-learn's own repr reads them
        (`_build_repr`): the attribute of the same name, else the repeated splitters'
        `cvargs`. Only scikit-learn's public splitters are saved; they're the only ones
        `_deserialize_cv_splitter` loads.
        """
        cls = type(value)
        if _splitter_class(cls.__name__) is not cls:
            raise SerializationError(
                f"Can't serialize the cross-validation splitter {cls.__module__}."
                f"{cls.__qualname__}: only scikit-learn's public splitters "
                "(sklearn.model_selection) are supported"
            )
        cvargs = getattr(value, "cvargs", None) or {}
        params = {}
        for name in _splitter_init_params(cls):
            if hasattr(value, name):
                params[name] = getattr(value, name)
            elif name in cvargs:
                params[name] = cvargs[name]
            else:
                raise SerializationError(
                    f"Can't serialize {cls.__name__}: its parameter '{name}' isn't stored "
                    "on the object"
                )
        return self._to_typed_payload(
            "cv_splitter", {"class": cls.__name__, "params": params}
        )

    def _deserialize_cv_splitter(self, value: Any) -> Any:
        """
        Inverse of `_serialize_cv_splitter`. The class name comes from the file, so it must
        name a public splitter class of `sklearn.model_selection` (looked up on that
        already-imported module; nothing is imported), never any other class. Params the
        running scikit-learn's constructor doesn't accept (a file from another version) are
        dropped, as for estimators.
        """
        parts = self._from_typed_payload("cv_splitter", value)
        name, params = parts.get("class"), parts.get("params", {})
        cls = _splitter_class(name) if isinstance(name, str) else None
        if cls is None:
            raise DeserializationError(
                f"Unknown cross-validation splitter {name!r} in the model file"
            )
        if not isinstance(params, dict):
            raise DeserializationError(f"Invalid params for {name} in the model file")
        accepted = _splitter_init_params(cls)
        return cls(**{k: v for k, v in params.items() if k in accepted})

    def _serialize_column_selector(
        self, selector: make_column_selector
    ) -> Dict[str, Any]:
        """
        Serialize a ColumnTransformer `make_column_selector` as its three settings. A dtype
        spec is a string ("number"), a type (np.number, float) or a list of these; types are
        written as `_serialize_type` does.
        """

        def dtype_spec(spec: Any) -> Any:
            if isinstance(spec, (list, tuple)):
                return [dtype_spec(s) for s in spec]
            if isinstance(spec, type):
                return self._serialize_type(spec)
            return spec

        return {
            "pattern": selector.pattern,
            "dtype_include": dtype_spec(selector.dtype_include),
            "dtype_exclude": dtype_spec(selector.dtype_exclude),
        }

    def _deserialize_column_selector(
        self, data: Dict[str, Any]
    ) -> make_column_selector:
        """Rebuild a `make_column_selector` from its saved settings. Only this fixed class is
        constructed, and type names go through `_deserialize_type`."""

        def dtype_spec(spec: Any) -> Any:
            if isinstance(spec, list):
                return [dtype_spec(s) for s in spec]
            if isinstance(spec, dict) and "type_name" in spec:
                return self._deserialize_type(spec)
            return spec

        return make_column_selector(
            pattern=data.get("pattern"),
            dtype_include=dtype_spec(data.get("dtype_include")),
            dtype_exclude=dtype_spec(data.get("dtype_exclude")),
        )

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
        (`_rebuild_derived_attributes`), so one that matches no registered scorer
        (`scoring=make_scorer(...)`, saved with a null name) loads as None and is rebuilt there.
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
        if func_type not in _PARTIAL_FUNC_TYPES:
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
        func_type = (
            types.get("dict", {}).get("score_func") if isinstance(types, dict) else None
        )
        if func_type not in _PARTIAL_FUNC_TYPES:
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

    def _serialize_core(self, model: BaseEstimator) -> Dict[str, Any]:
        """
        Serialize a scikit-learn estimator to a dictionary, without the root-only
        "metadata" block (see `serialize`). This is the method used for every
        recursive/nested estimator (a `Pipeline` step, a `VotingClassifier`'s
        `estimators_`, ...) so that "metadata" is never duplicated below the true root.

        Parameters
        ----------
        model : BaseEstimator
            The scikit-learn estimator to serialize.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the model.
        """
        # Extract and build estimator params and its types/dtypes map
        params = model.get_params(deep=False)
        param_types, param_dtypes = self._get_type_maps(params)

        # Build serializable estimator including extra info
        serialized_estimator = {
            "estimator_class": model.__class__.__name__,
            "estimator_package": _package_of(type(model)),
            "params": self._serialize_values(model, params, param_types),
            "param_types": param_types,
            "param_dtypes": param_dtypes,
        }

        try:
            check_is_fitted(model)
        except NotFittedError:
            return serialized_estimator

        # Extract and build fitted attributes and its types/dtypes map
        attributes = self._extract_estimator_attributes(model)
        attribute_types, attribute_dtypes = self._get_type_maps(attributes)

        serializable_attributes = self._serialize_values(
            model, attributes, attribute_types
        )

        return {
            **serialized_estimator,
            "attributes": serializable_attributes,
            "attribute_types": attribute_types,
            "attribute_dtypes": attribute_dtypes,
        }

    @staticmethod
    def _resolve_package_version(name: str) -> str:
        """
        Best-effort version lookup for a top-level package name (e.g. "sklearn",
        "chemotools"). Prefers the already-imported module's own `__version__` attribute -
        the only option for a package like scikit-learn, whose import name ("sklearn")
        differs from its distribution name ("scikit-learn"), so it has no
        `importlib.metadata` entry under "sklearn" - falling back to package metadata for
        packages where the import name does match the distribution name. Returns "unknown"
        if neither resolves, mirroring `_openmodels_version`'s own fallback.
        """
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None)
        if version:
            return str(version)
        try:
            return _package_version(name)
        except PackageNotFoundError:
            return "unknown"

    def _collect_package_names(self, serialized: Any, names: Set[str]) -> None:
        """
        Recursively walk an already-serialized estimator dict (params/attributes, however
        deeply nested) and collect the top-level package name of every estimator class found
        in it, from each node's own "estimator_package" - this is what lets a composite
        estimator mixing packages (e.g. a scikit-learn `Pipeline` with a third-party step)
        report every package involved, not just the outermost one. Nodes without the field
        fall back to the bare-name class registry.
        """
        if isinstance(serialized, dict):
            estimator_class = serialized.get("estimator_class")
            if estimator_class is not None:
                package = serialized.get("estimator_package")
                if package is None:
                    cls = self._by_name.get(estimator_class)
                    package = _package_of(cls) if cls is not None else None
                if package is not None:
                    names.add(package)
            for value in serialized.values():
                self._collect_package_names(value, names)
        elif isinstance(serialized, (list, tuple)):
            for item in serialized:
                self._collect_package_names(item, names)

    def serialize(self, model: BaseEstimator) -> Dict[str, Any]:
        """
        Serialize a scikit-learn estimator to a dictionary.

        This method extracts relevant attributes from the model, converts them to
        JSON-serializable types, and returns a dictionary representation of the model,
        with a "metadata" block (producer/format bookkeeping) attached at the root.

        Parameters
        ----------
        model : BaseEstimator
            The scikit-learn estimator to serialize.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the model.

        Raises
        ------
        SerializationError
            If there's an error during serialization.

        Examples
        --------
        >>> from sklearn.linear_model import LogisticRegression
        >>> from sklearn.datasets import make_classification
        >>> X, y = make_classification(n_samples=100, n_features=20, n_classes=2)
        >>> model = LogisticRegression().fit(X, y)
        >>> serializer = SklearnSerializer()
        >>> serialized_dict = serializer.serialize(model)
        """
        serialized_estimator = self._serialize_core(model)

        # The domain package is always a dependency, even when no class in the tree is its own.
        package_names: Set[str] = {"sklearn"}
        self._collect_package_names(serialized_estimator, package_names)
        packages = {
            name: self._resolve_package_version(name) for name in sorted(package_names)
        }

        metadata = {
            # ONNX-style: the tool that wrote this file, not the model's own package.
            "producer_name": "openmodels",
            "producer_version": _openmodels_version(),
            "domain": "sklearn",
            "domain_version": sklearn.__version__,
            "packages": packages,
            "openmodels_format_version": OPENMODELS_FORMAT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dependency_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
        }
        return {**serialized_estimator, "metadata": metadata}

    def deserialize(self, data: Dict[str, Any]) -> BaseEstimator:
        """
        Deserialize a dictionary representation back into a scikit-learn estimator.

        This method reconstructs a scikit-learn estimator from its dictionary
        representation, converting attributes back to their original types.

        Parameters
        ----------
        data : Dict[str, Any]
            The dictionary representation of the model.

        Returns
        -------
        BaseEstimator
            The deserialized scikit-learn estimator.

        Raises
        ------
        UnsupportedEstimatorError
            If the estimator class is not supported.

        Examples
        --------
        >>> serializer = SklearnSerializer()
        >>> deserialized_model = serializer.deserialize(serialized_dict)
        >>> predictions = deserialized_model.predict(X_test)
        """
        # Version control check. `data` itself is the fallback for pre-v2 files, which have
        # no nested "metadata" key and carried these fields flat at the top level instead.
        metadata = data.get("metadata", data)
        format_version = metadata.get("openmodels_format_version")
        if "domain_version" in metadata:
            sklearn_version = metadata["domain_version"]
        elif format_version is None or (
            isinstance(format_version, (int, float)) and format_version <= 2
        ):
            # v1/v2 files have no domain_version; their producer_version always held the
            # scikit-learn version. From v3 on it's the writing tool's version, so it must
            # never be compared against scikit-learn.
            sklearn_version = metadata.get("producer_version")
        else:
            sklearn_version = None
        self._check_version(sklearn_version)
        # v2 files called this map "producers".
        self._check_package_versions(
            metadata.get("packages", metadata.get("producers"))
        )
        self._check_format_version(format_version)

        self._ambiguity_warned = set()
        return self._deserialize_core(data)

    def _deserialize_core(self, data: Dict[str, Any]) -> BaseEstimator:
        """
        Reconstruct a scikit-learn estimator from its dictionary representation, without
        reading the root-only "metadata" block (see `deserialize`). This is the method used
        for every recursive/nested estimator dict.
        """
        # Reset per-call scratch state used by _deserialize_cfnode/_resolve_birch_leaf_links.
        self._birch_pending_leaf_links = []

        estimator_class = data["estimator_class"]
        if estimator_class in NOT_SUPPORTED_ESTIMATORS:
            raise UnsupportedEstimatorError(
                f"Unsupported estimator class: {estimator_class}"
            )

        # Reconstruct params with correct types/dtypes
        params = data.get("params", {})
        param_types = data.get("param_types", {})
        param_dtypes = data.get("param_dtypes", {})

        # Ensure tuples are reconstructed correctly
        for key, value in params.items():
            if param_types.get(key) == "tuple" and isinstance(value, list):
                params[key] = tuple(value)

        # Get valid constructor arguments for the estimator
        estimator_cls = self._resolve_class(data)
        valid_args = list(inspect.signature(estimator_cls.__init__).parameters.keys())
        # Remove 'self' if present
        valid_args = [arg for arg in valid_args if arg != "self"]

        reconstructed_params = {}
        for param_name, param_value in params.items():
            # Only include params that are valid constructor arguments
            if param_name not in valid_args:
                continue
            param_type = param_types.get(param_name)
            param_dtype = param_dtypes.get(param_name) or None
            reconstructed_params[param_name] = _restore_tuple_param(
                estimator_cls,
                param_name,
                self.convert_from_serializable(param_value, param_type, param_dtype),
            )
        model = estimator_cls(**reconstructed_params)

        if "attributes" not in data:
            return model  # Unfitted model

        # A neighbors estimator's search tree is rebuilt after the loop from the estimator's
        # own state; a stored one (which lacks the metric and leaf_size) isn't loaded then.
        rebuilds_tree = isinstance(model, NeighborsBase) and all(
            key in data["attributes"] for key in _NEIGHBORS_TREE_INPUTS
        )
        for attribute, value in data["attributes"].items():
            attr_type = data["attribute_types"].get(attribute)
            attr_dtype = data.get("attribute_dtypes", {}).get(attribute) or None

            if attribute == "_tree" and rebuilds_tree:
                continue
            # Handle tree_ separately
            if attr_type == "Tree":
                model.tree_ = self._deserialize_tree(value)
                continue
            # Search trees (a neighbors estimator's `_tree`, KernelDensity's `tree_`), restored
            # under the attribute's own name; their owners rebuild them after the loop.
            if attr_type in ("KDTree", "BallTree"):
                tree_cls = KDTree if attr_type == "KDTree" else BallTree
                setattr(
                    model, attribute, self._deserialize_search_tree(value, tree_cls)
                )
                continue
            # Use convert_from_serializable for all attributes
            setattr(
                model,
                attribute,
                self.convert_from_serializable(value, attr_type, attr_dtype),
            )

        if estimator_class == "Birch" and self._birch_pending_leaf_links:
            self._resolve_birch_leaf_links()
        self._rebuild_neighbors_tree(model)
        self._rebuild_kernel_density_tree(model)
        # Before anything below reads the loaded state (e.g. n_features_in_).
        validate_feature_widths(model)
        self._rebuild_derived_attributes(model)
        # After the rebuild: the gradient boosting check runs the init step, which needs _loss.
        validate_fitted_state(model)
        self._check_mlp_optimizer(model)
        self._warn_unrecoverable_state(model, data["attributes"])

        return model
