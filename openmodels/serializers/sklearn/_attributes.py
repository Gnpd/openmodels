"""Which attributes of a fitted estimator are saved.

A fitted estimator's state is its public attributes ending in `_` (scikit-learn's convention),
plus the private ones listed here: `ATTRIBUTE_EXCEPTIONS` per class, `GENERIC_PRIVATE_ATTRIBUTES`
for every class, and the large training state saved only on request. `extract_attributes`
collects them, then leaves out what's rebuilt on load instead.
"""

from typing import Any, Dict, List

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble._gb import BaseGradientBoosting
from sklearn.model_selection._search import BaseSearchCV
from sklearn.neighbors import BallTree
from sklearn.neighbors._base import NeighborsBase
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron

from openmodels.serializers._registry import package_of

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
    # scikit-learn 1.10+: what its deprecated C_ and Cs_ properties read (absent before).
    "LogisticRegressionCV": ["_C_", "_Cs_"],
    # _no_improvement_count is training state (stopping and the adaptive learning rate), small,
    # so always saved; the large part is in large_training_state.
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
    # The features that were all missing in fit (transform drops them, or keeps their fill value),
    # and the limits imputed values are clipped to.
    "IterativeImputer": ["_is_empty_feature", "_min_value", "_max_value"],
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
    # Trees and forests (scikit-learn 1.10+, categorical splits; all None when no feature is
    # categorical). `_preprocessor` ordinal-encodes the categorical columns of X before the
    # trees see it, `_categorical_encoder` is its encoder, `_categorical_counts` the number of
    # categories per feature (-1 numerical). A forest's trees get X already encoded and keep
    # only the counts. Absent before 1.10, so not saved there.
    "BaseDecisionTree": [
        "_preprocessor",
        "_categorical_encoder",
        "_categorical_counts",
    ],
    "BaseForest": ["_preprocessor", "_categorical_encoder", "_categorical_counts"],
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


def attribute_exceptions(cls: type) -> List[str]:
    """
    The `ATTRIBUTE_EXCEPTIONS` list of the first scikit-learn class in `cls`'s MRO. The
    lists are keyed by bare class name, so another package's class with the same name
    (chemotools' `PLSRegression`) doesn't get scikit-learn's list; a subclass of a
    scikit-learn class does, whatever its name.
    """
    for base in cls.__mro__:
        if package_of(base) == "sklearn" and base.__name__ in ATTRIBUTE_EXCEPTIONS:
            return ATTRIBUTE_EXCEPTIONS[base.__name__]
    return []


# Private attributes saved for every estimator that has them as plain instance attributes (a
# property, as PCA's `_n_features_out` is, is computed and can't be set on load).
# `_n_features_out` is how ClassNamePrefixFeaturesOutMixin estimators (KMeans, Nystroem, random
# projections, ...) tell in get_feature_names_out that they're fitted.
GENERIC_PRIVATE_ATTRIBUTES: List[str] = ["_n_features_out"]

# Private state inference needs that isn't saved but rebuilt on load, by the `_load_hooks`
# rebuilds. Not used by loading itself: it tells
# `openmodels.utils.estimator_checks.check_inference_state_is_public` which private state
# survives a round trip, besides `ATTRIBUTE_EXCEPTIONS` and `GENERIC_PRIVATE_ATTRIBUTES`. Keyed
# like `ATTRIBUTE_EXCEPTIONS` (see `restored_on_load`); a test checks every entry is needed.
RESTORED_ON_LOAD: Dict[str, List[str]] = {
    "HistGradientBoostingClassifier": ["_loss"],
    "KNeighborsRegressor": ["_tree"],
    "LinearDiscriminantAnalysis": ["_max_components"],
    "RadiusNeighborsRegressor": ["_tree"],
    "SplineTransformer": ["_unique_knot_mask"],  # read from scikit-learn 1.10
}


def restored_on_load(cls: type) -> List[str]:
    """The `RESTORED_ON_LOAD` list of the first scikit-learn class in `cls`'s MRO, as
    `attribute_exceptions` does."""
    for base in cls.__mro__:
        if package_of(base) == "sklearn" and base.__name__ in RESTORED_ON_LOAD:
            return RESTORED_ON_LOAD[base.__name__]
    return []


def large_training_state(estimator: Any) -> List[str]:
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


def extract_attributes(
    estimator: BaseEstimator, include_training_state: bool = False
) -> Dict[str, Any]:
    """
    The fitted attributes of `estimator` to save, by name.

    With `include_training_state`, also the large training state (`large_training_state`).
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
    attribute_keys += attribute_exceptions(type(estimator))
    attribute_keys += [
        key for key in GENERIC_PRIVATE_ATTRIBUTES if key in vars(estimator)
    ]
    if include_training_state:
        attribute_keys += large_training_state(estimator)

    # Prevents attribute exceptions introduced in newer scikit-learn versions from breaking older versions of the serializer
    attributes = {
        key: getattr(estimator, key)
        for key in attribute_keys
        if hasattr(estimator, key)
    }

    # A neighbors estimator's search tree is rebuilt on load from its own state (see
    # _load_hooks.rebuild_neighbors_tree), so a stored tree is never used. A KDTree is still written
    # only so openmodels 0.2.2 can read the file; no older reader can load a BallTree, so
    # it's left out (smaller files).
    if isinstance(estimator, NeighborsBase) and isinstance(
        attributes.get("_tree"), BallTree
    ):
        del attributes["_tree"]

    # A search's scorer_ is rebuilt on load from its `scoring` param (see
    # _load_hooks.rebuild_search_scorer). Scorer objects can't be written: a multi-metric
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
