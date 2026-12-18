"""What happens to an estimator after its params and attributes are loaded, in order.

`SklearnSerializer._deserialize_core` builds the estimator, sets every saved attribute, then
runs `POST_LOAD_HOOKS` on it, one after the other. The order matters: each hook may read
state an earlier one rebuilt (the gradient boosting state check needs `_loss`, which a
rebuild sets; nothing may read `n_features_in_` before its width is validated).

Each hook is `hook(serializer, model, node)`: the serializer doing the load, the estimator,
and the estimator's dict from the file. Most check `isinstance(model, ...)` and return early.

Why a tuple and not mixin methods: these hooks are keyed on the estimator being loaded, not on
a value type, and they form one sequence. A cooperative `super()._after_load()` chain would
hide the order again, the thing the MRO test makes visible for handlers.

`running_param_name` and `migrate_params` are the exception: they run before the estimator is
built, since hooks only run on fitted ones and params matter to an unfitted one too.
"""

import inspect
import re
import warnings
from typing import TYPE_CHECKING, Any, Callable, Container, Dict, Optional, Tuple

import numpy as np
import sklearn
from scipy.special import expit  # type: ignore
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import SparseCoder
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.ensemble._gb import BaseGradientBoosting

from sklearn.impute import SimpleImputer

# Private module: importing from sklearn.impute needs the experimental flag before 1.10. The
# class's _validate_limit is identical across TESTED_VERSIONS; see
# rebuild_iterative_imputer_state.
from sklearn.impute._iterative import IterativeImputer, _ImputerTriplet
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import (
    LogisticRegression,
    LogisticRegressionCV,
    RidgeClassifier,
    RidgeClassifierCV,
)
from sklearn.linear_model._glm.glm import _GeneralizedLinearRegressor
from sklearn.metrics import check_scoring
from sklearn.metrics._scorer import _MultimetricScorer
from sklearn.model_selection import TunedThresholdClassifierCV

# Private, but `_get_scorers` (how fit builds scorer_ from `scoring`) is identical across
# TESTED_VERSIONS; see rebuild_search_scorer.
from sklearn.model_selection._search import BaseSearchCV
from sklearn.neighbors import BallTree, KDTree, KernelDensity

# Private, but its tree-building code (NeighborsBase._fit) is identical across TESTED_VERSIONS;
# see rebuild_neighbors_tree.
from sklearn.neighbors._base import NeighborsBase
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer
from sklearn.semi_supervised._label_propagation import BaseLabelPropagation
from sklearn.svm import SVC, NuSVC
from sklearn.svm._base import BaseLibSVM
from sklearn.tree._classes import BaseDecisionTree

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn._state_validation import validate_fitted_state
from openmodels.serializers.sklearn._tree_validation import validate_feature_widths

if TYPE_CHECKING:  # only for annotations: the serializer module imports this one
    from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer


def _version_is_from(version: Optional[str], major: int, minor: int) -> Optional[bool]:
    """Whether a scikit-learn version is `major.minor` or later; None if it isn't a version."""
    match = re.match(r"(\d+)\.(\d+)", version or "")
    return None if match is None else (int(match[1]), int(match[2])) >= (major, minor)


def _running_is_from(major: int, minor: int) -> bool:
    return bool(_version_is_from(sklearn.__version__, major, minor))


LoadHook = Callable[["SklearnSerializer", BaseEstimator, Dict[str, Any]], None]

# Fitted attributes a neighbors estimator's search tree is rebuilt from on load.
NEIGHBORS_TREE_INPUTS = (
    "_fit_X",
    "_fit_method",
    "effective_metric_",
    "effective_metric_params_",
)


# ==== Params, before the estimator is built ====


def running_param_name(
    valid_names: Container[str], stored: Dict[str, Any], name: str
) -> str:
    """
    What the running scikit-learn calls the param a file calls `name`, for a class that takes
    `valid_names`.

    `ClassifierChain`'s and `RegressorChain`'s `base_estimator` (up to 1.8) is `estimator` (from
    1.7). 1.7 and 1.8 have both, one of them unset: then only the one that's set fills the
    running name, and the unset one gets a name the running class doesn't take, so it's
    dropped rather than overwriting it.
    """
    other = {"base_estimator": "estimator", "estimator": "base_estimator"}.get(name)
    if other is None or (name in valid_names) == (other in valid_names):
        return name
    if name in valid_names:
        # A 1.7/1.8 file's unset `estimator` beside a set `base_estimator`, loaded on 1.9+.
        if _is_unset(stored[name]) and not _is_unset(stored.get(other)):
            return other
        return name
    if _is_unset(stored[name]):
        return name
    return other


def _is_unset(value: Any) -> bool:
    """A chain's estimator param left at its default (None, or 1.7/1.8's "deprecated")."""
    return value is None or (isinstance(value, str) and value == "deprecated")


def migrate_params(cls: type, stored: Dict[str, Any], params: Dict[str, Any]) -> None:
    """Change `params`, the constructor params read from a file (`stored`) another scikit-learn
    version may have written, to what they mean to the running one."""
    migrate_logistic_regression_params(cls, stored, params)
    defaults = {
        name: p.default for name, p in inspect.signature(cls).parameters.items()
    }
    for classes, name, placeholder, meaning in _PLACEHOLDER_DEFAULTS:
        if (
            issubclass(cls, classes)
            and name in defaults
            and isinstance(params.get(name), str)
            and params[name] == placeholder
            and defaults[name] != placeholder
        ):
            params[name] = meaning


def warn_dropped_params(
    cls: type, file_version: Optional[str], dropped: Dict[str, Any]
) -> None:
    """
    Warn that a file's params the running class doesn't take were dropped, when the file comes
    from a newer scikit-learn: loading on an older version is best effort, and a param it
    doesn't know (1.10's `alpha` on `LogisticRegression`) changes what `get_params` says and
    what fitting again does. Unset ones (None, or a placeholder default like "deprecated") are
    left out, and so are private classes (`_BinMapper`), whose params aren't the user's. Files
    from older versions drop params scikit-learn removed after deprecating
    them; those that changed a model's meaning are migrated or refused (`migrate_params`,
    `refuse_removed_multi_class`), so they don't warn.
    """
    match = re.match(r"(\d+)\.(\d+)", file_version or "")
    running = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
    if match is None or running is None or cls.__name__.startswith("_"):
        return
    if (int(match[1]), int(match[2])) <= (int(running[1]), int(running[2])):
        return
    names = sorted(
        name
        for name, value in dropped.items()
        if value is not None
        and not (isinstance(value, str) and value in _PLACEHOLDER_VALUES)
    )
    if names:
        listed = ", ".join(map(repr, names))
        what = (
            f"param {listed}: it was"
            if len(names) == 1
            else f"params {listed}: they were"
        )
        warnings.warn(
            f"This {cls.__name__} was saved with scikit-learn {file_version}, newer than the "
            f"running {sklearn.__version__}, which doesn't take its {what} dropped. It may "
            "predict as saved, but get_params() doesn't show it, and fitting it again can "
            "fail or give another model. Load it with scikit-learn "
            f"{match[1]}.{match[2]} or later to keep it.",
            UserWarning,
            stacklevel=2,
        )


# Values scikit-learn sets as a default only to announce a deprecation or a change.
_PLACEHOLDER_VALUES = frozenset({"deprecated", "warn"})


# Defaults that only announce a deprecation: (classes, param, default, what it meant). A version
# without the deprecation would take them literally ("deprecated" is a true `probability`).
_PLACEHOLDER_DEFAULTS: Tuple[Tuple[Tuple[type, ...], str, str, Any], ...] = (
    ((SVC, NuSVC), "probability", "deprecated", False),
    ((LogisticRegressionCV,), "scoring", "warn", None),
)


def migrate_logistic_regression_params(
    cls: type, stored: Dict[str, Any], params: Dict[str, Any]
) -> None:
    """
    `migrate_params` for `LogisticRegression` and `LogisticRegressionCV`. The kind of penalty was
    `penalty` (with `l1_ratio` only for "elasticnet") up to scikit-learn 1.7, either in 1.8 and
    1.9, and is `l1_ratio` alone from 1.10. Fitting again needs the right one, and so does
    `SelectFromModel`, whose default threshold depends on it.

    - `penalty` "l1" and "l2" (which ignored the L1 ratio) are an `l1_ratio` of 1 and 0,
      "elasticnet" the one saved, and None is `C=inf`.
    - Where no `penalty` was given, an `l1_ratio` of None, or `l1_ratios` of None or "warn" (all
      defaults once), meant L2. 1.10 refuses them, `LogisticRegressionCV` even to predict.
    - `use_legacy_attributes="warn"` (the default in 1.8 and 1.9) meant True.
    """
    if not issubclass(cls, LogisticRegression):
        return
    names = inspect.signature(cls).parameters
    is_cv = issubclass(cls, LogisticRegressionCV)
    ratio_name = "l1_ratios" if is_cv else "l1_ratio"
    if ratio_name not in names:  # a subclass with other params
        return
    penalty = stored.get("penalty", "deprecated")
    ratio = params.get(ratio_name)
    if "multi_class" in names:  # up to 1.7: `penalty` decides
        if penalty == "deprecated":
            params["penalty"] = _penalty_of(ratio)
        return
    if "penalty" in names and (is_cv or "multi_class" not in stored):
        return  # 1.8 and 1.9 take both: only 1.7's l1_ratio=None misleads SelectFromModel

    if penalty == "l1":
        new_ratio: Optional[float] = 1.0
    elif penalty in ("l2", None) or ratio is None or isinstance(ratio, str):
        new_ratio = 0.0
    else:
        new_ratio = None  # the saved one is right
    if new_ratio is not None and ratio_name in params:
        params[ratio_name] = (new_ratio,) if is_cv else new_ratio
    if penalty is None and "penalty" not in names and "C" in params:
        params["C"] = np.inf
    if params.get("use_legacy_attributes") == "warn":
        params["use_legacy_attributes"] = True


def _penalty_of(l1_ratio: Any) -> str:
    """The `penalty` an `l1_ratio` (or `l1_ratios`) of scikit-learn 1.8 or later stands for."""
    if l1_ratio is None or isinstance(l1_ratio, str) or np.all(np.equal(l1_ratio, 0)):
        return "l2"
    return "l1" if np.all(np.equal(l1_ratio, 1)) else "elasticnet"


# ==== Linked structures and search trees ====


def resolve_birch_leaf_links(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """Join Birch's root_ and dummy_leaf_ leaf chains, now that both are loaded (see
    `BirchSerializerMixin._resolve_birch_leaf_links`)."""
    if node["estimator_class"] == "Birch" and serializer._pending_birch_leaf_links():
        serializer._resolve_birch_leaf_links()


def rebuild_neighbors_tree(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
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
        hasattr(model, attr) for attr in NEIGHBORS_TREE_INPUTS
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


def rebuild_kernel_density_tree(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    Rebuild a KernelDensity's `tree_` exactly as `KernelDensity.fit` builds it: the loaded
    tree's class, data and sample weights, plus the estimator's `metric`, `leaf_size` and
    `metric_params` (which the loaded tree, built with defaults, lacks).
    """
    tree = getattr(model, "tree_", None)
    if not isinstance(model, KernelDensity) or not isinstance(tree, (KDTree, BallTree)):
        return
    sample_weight = tree.sample_weight
    model.tree_ = type(tree)(
        np.asarray(tree.data),
        metric=model.metric,
        leaf_size=model.leaf_size,
        sample_weight=None if sample_weight is None else np.asarray(sample_weight),
        **(model.metric_params or {}),
    )


def check_feature_widths(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """Before anything below reads the loaded state (e.g. n_features_in_)."""
    validate_feature_widths(model)


# ==== scikit-learn version migrations ====
# State a newer scikit-learn reads that files from older versions lack, given the value the
# older fit means.


def default_tree_categorical_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    A decision tree saved before scikit-learn 1.10 is numerical. 1.10 added categorical
    splits, and its trees' `predict` reads `is_categorical_`, which a numerical fit sets to
    `None`: so set that. (Forests and their trees' node layout are handled elsewhere: forests
    read it with a default, and `TreeSerializerMixin._deserialize_tree` converts the nodes.)
    """
    if (
        isinstance(model, BaseDecisionTree)
        and hasattr(model, "tree_")
        and not hasattr(model, "is_categorical_")
        and "categorical_features" in model.get_params(deep=False)
    ):
        model.is_categorical_ = None


def _uses_alphas(model: LogisticRegressionCV) -> bool:
    """Whether the running scikit-learn is 1.10 or later, where `alphas` replaced `Cs`."""
    return "alphas" in model.get_params(deep=False)


def running_attribute_name(model: BaseEstimator, name: str) -> Optional[str]:
    """
    What the running scikit-learn calls the attribute a file calls `name`, or None if it
    computes it instead. Used while the attributes are set, before the hooks.

    `LogisticRegressionCV`'s `C_` and `Cs_` became read-only properties over `_C_` and `_Cs_`
    in scikit-learn 1.10: setting them fails there, and before it the private ones are unknown.

    `RidgeClassifier`'s and `RidgeClassifierCV`'s `classes_` and `SparseCoder`'s `n_components_`
    and `n_features_in_` were read-only properties before 1.8 and are set by `fit` from it on.
    """
    if isinstance(model, LogisticRegressionCV) and name in ("C_", "Cs_", "_C_", "_Cs_"):
        public = name.lstrip("_")
        return f"_{public}" if _uses_alphas(model) else public
    if isinstance(
        model, (RidgeClassifier, RidgeClassifierCV, SparseCoder)
    ) and isinstance(getattr(type(model), name, None), property):
        return None
    return name


def _reciprocal(value: Any) -> Any:
    """`C` from `alpha` or back (0 and infinity swap), a float for a scalar as `fit` gives."""
    with np.errstate(divide="ignore"):
        result = 1 / np.asarray(value, dtype=np.float64)
    return result if result.ndim else float(result)


def migrate_logistic_regression_cv(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `LogisticRegressionCV`'s best and candidate penalties, as the running version names them:
    `alpha_`/`alphas_` (with `_C_`/`_Cs_`, see `running_attribute_name`) from scikit-learn 1.10,
    `C_`/`Cs_` before. `alpha = 1 / C`, so the ones the file lacks come from the others: a file
    from before 1.10 has no alphas, and one openmodels saved on 1.10 before 0.4.0 has no `_C_`.

    Also its chosen L1 ratios, which were None without an Elastic-Net penalty: scikit-learn 1.10
    gives the ratio, and from 1.8 `SelectFromModel` compares it with 1. (In 1.8 and 1.9 `fit`
    still leaves None, so only older files are changed there.)

    Its params are `migrate_logistic_regression_params`'s.
    """
    if not isinstance(model, LogisticRegressionCV):
        return
    stored = node.get("params", {})
    if _uses_alphas(model) or (
        "multi_class" in stored and "multi_class" not in model.get_params(deep=False)
    ):
        for name in ("l1_ratio_", "l1_ratios_"):
            value = np.asarray(getattr(model, name, 0.0))
            if value.dtype == object and all(v is None for v in value.ravel()):
                ratio = 1.0 if stored.get("penalty") == "l1" else 0.0
                setattr(model, name, np.full(value.shape, ratio))
    for alpha, c in (("alpha_", "C_"), ("alphas_", "Cs_")):
        c = running_attribute_name(model, c) or c
        if not hasattr(model, c) and hasattr(model, alpha):
            setattr(model, c, _reciprocal(getattr(model, alpha)))
        elif _uses_alphas(model) and hasattr(model, c) and not hasattr(model, alpha):
            setattr(model, alpha, _reciprocal(getattr(model, c)))


def default_ridge_classifier_classes(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `RidgeClassifier*.classes_`, which `predict` reads, in files from before scikit-learn 1.8:
    it was a property over the label binarizer's, so it wasn't saved. From 1.8 `fit` sets it
    to that very array.
    """
    if (
        isinstance(model, (RidgeClassifier, RidgeClassifierCV))
        and hasattr(model, "_label_binarizer")
        and not hasattr(model, "classes_")
    ):
        model.classes_ = model._label_binarizer.classes_


def default_simple_imputer_fill_dtype(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `SimpleImputer` (`IterativeImputer`'s `initial_imputer_` too) across scikit-learn 1.8:

    - `_fill_dtype`, which `transform` reads from 1.8 on. `fit` sets it to the dtype of its
      data, as `_fit_dtype`, which every version saves.
    - With `strategy="constant"`, `statistics_` has dtype object from 1.8 on. Before, it had
      the data's dtype, and `transform` refuses any other.
    """
    if not isinstance(model, SimpleImputer) or not hasattr(model, "_fit_dtype"):
        return
    if _running_is_from(1, 8):
        if not hasattr(model, "_fill_dtype"):
            model._fill_dtype = model._fit_dtype
    elif model.strategy == "constant" and hasattr(model, "statistics_"):
        model.statistics_ = model.statistics_.astype(model._fit_dtype, copy=False)


def default_svm_effective_probability(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """The libsvm estimators' `_effective_probability`, new in scikit-learn 1.9 and read when
    predicting with a model fitted on sparse data: `probability`, or False when not given.
    """
    if (
        isinstance(model, BaseLibSVM)
        and _running_is_from(1, 9)
        and not hasattr(model, "_effective_probability")
    ):
        model._effective_probability = (
            model.probability != "deprecated" and model.probability
        )


def default_sparse_coder_shape(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """`SparseCoder`'s `n_components_` and `n_features_in_`, set by `fit` from scikit-learn 1.8.
    They were properties over `dictionary` before, when it needed no `fit`."""
    if (
        isinstance(model, SparseCoder)
        and _running_is_from(1, 8)
        and _version_is_from(serializer._file_sklearn_version, 1, 8) is False
    ):
        model.n_components_, model.n_features_in_ = model.dictionary.shape


def refuse_removed_multi_class(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    scikit-learn 1.8 removed `LogisticRegression`'s (and `LogisticRegressionCV`'s) `multi_class`
    param: `predict_proba` is now always the sigmoid for 2 classes and the softmax for more.
    A model fitted the other way, one-vs-rest on more than 2 classes ("ovr", or liblinear by
    default) or "multinomial" on 2, would silently give other probabilities, so it's refused.
    """
    if (
        not isinstance(model, LogisticRegression)
        or not hasattr(model, "classes_")
        or "multi_class" in model.get_params(deep=False)
    ):
        return
    multi_class = node.get("params", {}).get("multi_class")
    if multi_class is None:  # saved with scikit-learn 1.8 or later
        return
    two_classes = len(model.classes_) <= 2
    one_vs_rest = multi_class in ("ovr", "warn") or (
        multi_class in ("auto", "deprecated")
        and (two_classes or model.solver == "liblinear")
    )
    if one_vs_rest == two_classes:
        return
    fitted = (
        "one-vs-rest on more than 2 classes"
        if one_vs_rest
        else "with multi_class='multinomial' on 2 classes"
    )
    raise DeserializationError(
        f"This {type(model).__name__} was fitted {fitted}, with a scikit-learn version older "
        f"than 1.8. scikit-learn {sklearn.__version__} removed multi_class and would compute "
        "other probabilities from it. Load it with scikit-learn < 1.8, or fit it again (for "
        "one-vs-rest, with OneVsRestClassifier(LogisticRegression()))."
    )


# Classifiers whose decision_function is exactly the logit of predict_proba (2 classes) or its
# multinomial logit (more). GradientBoostingClassifier only with its default loss.
_DECISION_IS_LOGIT = (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    LinearDiscriminantAnalysis,
    LogisticRegression,
    LogisticRegressionCV,
    QuadraticDiscriminantAnalysis,
)


def _decision_is_logit(estimator: Any) -> bool:
    """Whether `estimator`, or the one it delegates to, is one of `_DECISION_IS_LOGIT`."""
    while True:
        if isinstance(estimator, Pipeline):
            estimator = estimator.steps[-1][1]
        elif isinstance(estimator, BaseSearchCV):
            estimator = estimator.best_estimator_
        elif isinstance(estimator, FrozenEstimator):
            estimator = estimator.estimator
        else:
            break
    return type(estimator) in _DECISION_IS_LOGIT and (
        not isinstance(estimator, GradientBoostingClassifier)
        or estimator.loss == "log_loss"
    )


def _saturates_before_clipping(calibrator: Any) -> bool:
    """
    Whether a sigmoid or temperature calibrator gives 0 or 1 (within 1e-4) at the largest logit
    scikit-learn 1.10 feeds it. 1.10 clips probabilities to [eps, 1 - eps] before taking logits;
    a decision function isn't clipped. With a very overconfident base estimator the calibrator's
    slope is small, and the clipping itself changes the result.
    """
    largest = -np.log(np.finfo(np.float64).eps)
    if hasattr(calibrator, "beta_"):  # _TemperatureScaling
        slope, intercept = calibrator.beta_, 0.0
    else:  # _SigmoidCalibration
        slope, intercept = calibrator.a_, calibrator.b_
    ends = expit(np.array([-largest, largest]) * slope + intercept)
    return bool(np.all(np.minimum(ends, 1 - ends) <= 1e-4))


def _same_calibration_scale(calibrated: Any) -> bool:
    """
    Whether a fitted classifier and calibrator pair (`_CalibratedClassifier`) gives the same
    probabilities before and from scikit-learn 1.10, clipping aside (see
    `_saturates_before_clipping`). Before, calibrators read `decision_function`
    if the classifier has it, else `predict_proba`, as is. From 1.10 they read `predict_proba`
    first, turned into logits unless the method is isotonic.
    """
    estimator, method = calibrated.estimator, calibrated.method
    if not hasattr(estimator, "predict_proba"):
        return True  # both read decision_function
    has_decision = hasattr(estimator, "decision_function")
    if method == "isotonic":
        return not has_decision  # else another scale
    two_classes = len(calibrated.classes) <= 2
    if method == "sigmoid":
        # Per-class logits: a decision function is that only for 2 classes.
        return has_decision and two_classes and _decision_is_logit(estimator)
    # Temperature. Both take multinomial logits of probabilities; a 2-class decision function
    # is scaled differently.
    return not has_decision or (not two_classes and _decision_is_logit(estimator))


def _clipping_may_change(calibrated: Any) -> bool:
    """Whether 1.10's clipping can change a pair that `_same_calibration_scale` accepts."""
    return (
        hasattr(calibrated.estimator, "predict_proba")
        and calibrated.method != "isotonic"
        and not all(map(_saturates_before_clipping, calibrated.calibrators))
    )


def refuse_changed_calibration(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    scikit-learn 1.10 changed what `CalibratedClassifierCV`'s calibrators read (see
    `_same_calibration_scale`). A calibrator only works on the scale it was fitted on, so a
    model from the other side of 1.10 that would silently give other probabilities is refused.
    One that could only differ where its classifier is certain (a probability within 2e-16 of 0
    or 1) loads with a warning.
    """
    if not isinstance(model, CalibratedClassifierCV) or not hasattr(
        model, "calibrated_classifiers_"
    ):
        return
    file_version = serializer._file_sklearn_version
    from_1_10 = _version_is_from(file_version, 1, 10)
    if from_1_10 is None or from_1_10 == _version_is_from(sklearn.__version__, 1, 10):
        return
    if all(map(_same_calibration_scale, model.calibrated_classifiers_)):
        if any(map(_clipping_may_change, model.calibrated_classifiers_)):
            warnings.warn(
                f"This CalibratedClassifierCV was saved with scikit-learn {file_version}. "
                "scikit-learn 1.10 changed how extreme scores are calibrated: where its "
                "classifier is certain (probabilities of 0 or 1), the calibrated "
                f"probabilities can differ with scikit-learn {sklearn.__version__}. Fit it "
                "again to avoid this.",
                UserWarning,
            )
        return
    raise DeserializationError(
        f"This CalibratedClassifierCV was saved with scikit-learn {file_version} and would give "
        f"other probabilities with scikit-learn {sklearn.__version__}: 1.10 changed what its "
        "calibrators read from the classifier. Load it with scikit-learn "
        f"{'>=' if from_1_10 else '<'} 1.10, or fit it again."
    )


# ==== Derived attributes ====
# Private attributes `fit` derives from fitted state openmodels does save, recomputed exactly
# as `fit` computes them, so files without them (every file written by 0.2.x) load complete.


def rebuild_hist_gradient_boosting_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `HistGradientBoosting*`:

    - `_loss`, always, from the estimator's own params via `_get_loss`, as `fit` builds it.
      The saved loss is only for older readers: files written before 0.3.0 saved
      `PinballLoss`'s `quantile` as null. `sample_weight` only changes the loss during
      training, never its link.
    - `_n_features`, needed by `staged_predict*`: the input width.
    - `_scorer`, which `warm_start` scores early stopping with when `scoring` isn't "loss":
      built from `scoring` by `check_scoring`, as the first `fit` does (and warm_start reuses).
    """
    if not isinstance(
        model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    ) or not hasattr(model, "n_trees_per_iteration_"):
        return
    model._loss = model._get_loss(sample_weight=None)
    if not hasattr(model, "_n_features"):
        model._n_features = model.n_features_in_
    model._scorer = (
        check_scoring(model, model.scoring)
        if getattr(model, "do_early_stopping_", False)
        and not (isinstance(model.scoring, str) and model.scoring == "loss")
        else None
    )


def rebuild_mlp_best_weights(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    An MLP's `_best_coefs`/`_best_intercepts` (never saved): the very lists `coefs_` and
    `intercepts_` are. That's what scikit-learn leaves after an early-stopping fit, and
    training updates both in place, so a warm_start fit that doesn't improve restores the
    current weights. (After a fit without early stopping they're scikit-learn's initial
    weights, which it never reads unless early stopping is turned on later.)
    """
    if not isinstance(model, BaseMultilayerPerceptron) or not hasattr(model, "coefs_"):
        return
    if model.early_stopping or not hasattr(model, "_best_coefs"):
        model._best_coefs = model.coefs_
        model._best_intercepts = model.intercepts_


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


def rebuild_gradient_boosting_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `GradientBoosting*`:

    - `_loss`, always, from the estimator's own params via `_get_loss` (see
      `rebuild_hist_gradient_boosting_state`).
    - `_rng`, which `warm_start` draws from. It's `check_random_state(random_state)` from the
      first fit, so with random_state=None it's NumPy's global RandomState (never stored, see
      `_attributes.extract_attributes`; files before 0.3.0 never stored it either), and with a
      RandomState param it's that very object, which warm_start's validation split also draws
      from. A file holds the two as separate copies; they're the same object again when their
      states match, as they did at save.
    """
    if not isinstance(model, BaseGradientBoosting) or not hasattr(model, "estimators_"):
        return
    model._loss = model._get_loss(sample_weight=None)
    rng, param = getattr(model, "_rng", None), model.random_state
    if rng is None and param is None:
        model._rng = np.random.mtrand._rand
    elif (
        isinstance(rng, np.random.RandomState)
        and isinstance(param, np.random.RandomState)
        and _same_random_state(rng, param)
    ):
        model._rng = param


def rebuild_glm_loss(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    GLMs (`PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`): `_base_loss`, always,
    from the estimator's own params via `_get_loss`. Files written before 0.3.0 saved
    `HalfTweedieLoss`'s `power` as 0.0, silently changing `TweedieRegressor.score`.
    """
    if isinstance(model, _GeneralizedLinearRegressor) and hasattr(model, "coef_"):
        model._base_loss = model._get_loss()


def rebuild_label_propagation_knn(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `LabelPropagation`/`LabelSpreading` with `kernel="knn"`: `nn_fit`, set to None, which
    makes scikit-learn rebuild it from `X_` on first use, exactly as `fit` built it.
    """
    if (
        isinstance(model, BaseLabelPropagation)
        and model.kernel == "knn"
        and hasattr(model, "X_")
        and not hasattr(model, "nn_fit")
    ):
        model.nn_fit = None


def restore_precomputed_svm_shape(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    libsvm estimators with `kernel="precomputed"`: `support_vectors_` is an empty `(0, 0)`
    array, which a file stores as `[]` and loads back 1-D. libsvm needs it 2-D.
    """
    if (
        isinstance(model, BaseLibSVM)
        and model.kernel == "precomputed"
        and np.asarray(getattr(model, "support_vectors_", [[]])).size == 0
    ):
        model.support_vectors_ = np.empty((0, 0), dtype=np.float64)


def rebuild_lda_max_components(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """`LinearDiscriminantAnalysis._max_components`, needed by `transform`."""
    if (
        isinstance(model, LinearDiscriminantAnalysis)
        and hasattr(model, "classes_")
        and not hasattr(model, "_max_components")
    ):
        max_components = min(len(model.classes_) - 1, model.n_features_in_)
        model._max_components = (
            max_components if model.n_components is None else model.n_components
        )


def rebuild_search_scorer(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    A search's (`GridSearchCV`, ...) `scorer_`, needed by `score`: built from its `scoring`
    param by `_get_scorers`, as `fit` does. It's never saved (see
    `_attributes.extract_attributes`).
    """
    if (
        isinstance(model, BaseSearchCV)
        and hasattr(model, "multimetric_")
        and not hasattr(model, "scorer_")
    ):
        scorers, _ = model._get_scorers()
        model.scorer_ = (
            scorers._scorers if isinstance(scorers, _MultimetricScorer) else scorers
        )


def rebuild_tuned_threshold_curve_scorer(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `TunedThresholdClassifierCV._curve_scorer`, whose `pos_label` `predict` reads: always,
    from `scoring` by `_get_curve_scorer`, as `fit` builds it. The saved one only records a
    registered scorer's name, for older readers; it loses a `make_scorer`'s function and
    kwargs.
    """
    if isinstance(model, TunedThresholdClassifierCV) and hasattr(model, "estimator_"):
        model._curve_scorer = model._get_curve_scorer()


def rebuild_spline_knot_mask(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `SplineTransformer._unique_knot_mask`, which `transform` reads from scikit-learn 1.10:
    the features whose knots are all the same value (constant in fit), encoded as zeros. Each
    spline's `t` is the knot vector `fit` counts them in. Never saved, so files from older
    versions work too.
    """
    if isinstance(model, SplineTransformer) and hasattr(model, "bsplines_"):
        model._unique_knot_mask = np.array(
            [len(np.unique(spline.t)) == 1 for spline in model.bsplines_], dtype=bool
        )


def _iterative_imputer_empty_features(model: IterativeImputer) -> Optional[np.ndarray]:
    """
    Which features were all missing in fit, from the initial imputer's `statistics_`, or None
    if they don't tell:

    - dropped empty features (`keep_empty_features=False`) have a NaN statistic, except with
      the "constant" strategy before scikit-learn 1.8, where every feature has the fill value;
    - kept ones have statistic 0, which an observed feature can have too, and with "constant"
      every feature has the fill value.
    """
    imputer = model.initial_imputer_
    statistics = np.asarray(imputer.statistics_, dtype=np.float64)
    is_nan = np.isnan(statistics)
    constant = imputer.strategy == "constant"
    if not imputer.keep_empty_features and (not constant or is_nan.any()):
        return is_nan
    if imputer.keep_empty_features and not constant and np.all(statistics != 0):
        return np.zeros(len(statistics), dtype=bool)
    return None


def rebuild_iterative_imputer_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    `IterativeImputer`:

    - `imputation_sequence_`, always: `transform` reads its (feature, neighbors, estimator)
      entries by name, and a file holds them as plain lists.
    - `_is_empty_feature`, `_min_value` and `_max_value`, in files from before openmodels 0.4,
      which didn't store them: the first from `statistics_` when it tells (else see
      `warn_unrecoverable_state`), the limits from the params, by `_validate_limit`, as `fit`
      does.
    """
    if not isinstance(model, IterativeImputer) or not hasattr(
        model, "imputation_sequence_"
    ):
        return
    try:
        model.imputation_sequence_ = [
            _ImputerTriplet(*entry) for entry in model.imputation_sequence_
        ]
    except TypeError as e:
        raise DeserializationError(
            "IterativeImputer.imputation_sequence_ must be a list of "
            "(feature, neighbor features, estimator) entries"
        ) from e

    if not hasattr(model, "_is_empty_feature"):
        _rebuild_iterative_imputer_limits(model)
    if hasattr(model, "_is_empty_feature"):
        _align_initial_constant_fill(model)


def _rebuild_iterative_imputer_limits(model: IterativeImputer) -> None:
    is_empty = _iterative_imputer_empty_features(model)
    if is_empty is None:
        return
    model._is_empty_feature = is_empty
    if model.n_iter_ > 0:  # fit sets no limits when it has nothing to iterate on
        keep = model.initial_imputer_.keep_empty_features
        n_features = len(is_empty) if keep else int(np.sum(~is_empty))
        model._min_value = model._validate_limit(
            model.min_value, "min", n_features, is_empty, keep
        )
        model._max_value = model._validate_limit(
            model.max_value, "max", n_features, is_empty, keep
        )


def _align_initial_constant_fill(model: IterativeImputer) -> None:
    """
    With `initial_strategy="constant"`, which features the initial imputer drops changed in
    scikit-learn 1.8: before, it filled every feature, and `IterativeImputer` dropped the empty
    ones itself; from 1.8 it drops them, marked by a NaN statistic, and `IterativeImputer`
    expects that. The statistics are changed to the running version's way. (A `SimpleImputer`
    on its own keeps the way of the version that saved it, as its output width depends on it.)
    """
    imputer = model.initial_imputer_
    if imputer.strategy != "constant" or imputer.keep_empty_features:
        return
    empty = np.asarray(model._is_empty_feature, dtype=bool)
    statistics = imputer.statistics_
    if _running_is_from(1, 8):
        statistics = statistics.astype(object)
        statistics[empty] = np.nan
    else:
        fill = 0 if imputer.fill_value is None else imputer.fill_value
        statistics = statistics.copy()
        statistics[empty] = fill
        statistics = statistics.astype(imputer._fit_dtype)
    imputer.statistics_ = statistics


DERIVED_ATTRIBUTE_REBUILDS: Tuple[LoadHook, ...] = (
    rebuild_hist_gradient_boosting_state,
    rebuild_mlp_best_weights,
    rebuild_gradient_boosting_state,
    rebuild_glm_loss,
    rebuild_label_propagation_knn,
    restore_precomputed_svm_shape,
    rebuild_lda_max_components,
    rebuild_search_scorer,
    rebuild_tuned_threshold_curve_scorer,
    rebuild_spline_knot_mask,
    rebuild_iterative_imputer_state,
)


# ==== Checks on the finished model ====


def check_fitted_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """After the rebuilds: the gradient boosting check runs the init step, which needs
    `_loss`. See `_state_validation`."""
    validate_fitted_state(model)


def check_mlp_optimizer(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """An MLP's loaded optimizer state matches its weights (see `MLPOptimizerSerializerMixin`)."""
    serializer._check_mlp_optimizer(model)


def warn_unrecoverable_state(
    serializer: "SklearnSerializer", model: BaseEstimator, node: Dict[str, Any]
) -> None:
    """
    Warn about fitted state that older files never stored and that can't be derived on
    load. Checked per node on what the node holds, because the format version is only
    recorded on the root and these estimators are usually nested (e.g. in a Pipeline).
    Saving the loaded model again doesn't help: the state is gone, so it has to be refitted.
    """
    attributes = node["attributes"]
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
    if (
        isinstance(model, IterativeImputer)
        and "imputation_sequence_" in attributes
        and not hasattr(model, "_is_empty_feature")
    ):
        warnings.warn(
            "This IterativeImputer was saved before openmodels 0.4.0, which didn't store "
            "which features were all missing in fit, and its other state doesn't tell, so "
            "transform will fail. Fit it again and save it with this version.",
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


# ==== The order ====

POST_LOAD_HOOKS: Tuple[LoadHook, ...] = (
    resolve_birch_leaf_links,
    rebuild_neighbors_tree,
    rebuild_kernel_density_tree,
    check_feature_widths,  # before anything reads n_features_in_
    default_tree_categorical_state,
    migrate_logistic_regression_cv,
    default_ridge_classifier_classes,
    default_simple_imputer_fill_dtype,
    default_svm_effective_probability,
    default_sparse_coder_shape,
    refuse_removed_multi_class,
    refuse_changed_calibration,
    *DERIVED_ATTRIBUTE_REBUILDS,
    check_fitted_state,  # needs _loss from the rebuilds
    check_mlp_optimizer,
    warn_unrecoverable_state,
)
