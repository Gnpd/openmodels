"""
Estimators that failed to save or load outside their default settings (backlog 0.3.2). Each
case round-trips through every format and must give the same outputs as the original.
"""

import functools
import warnings
from typing import Any, Callable, Dict

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_regression
import pandas as pd
from sklearn.base import is_classifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.ensemble._forest import BaseForest
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
import sklearn.calibration
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC, SVR, NuSVC, NuSVR, OneClassSVM
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, UnsupportedEstimatorError
from openmodels.format_registry import FormatRegistry

FORMATS = [f for f in ("json", "msgpack", "yaml") if f in FormatRegistry._converters]

X_IRIS, y_IRIS = load_iris(return_X_y=True)
X_BIN, y_BIN = X_IRIS[y_IRIS < 2], y_IRIS[y_IRIS < 2]
X_REG, y_REG = make_regression(120, 4, noise=5.0, random_state=0)
X_POS, y_POS = np.abs(X_REG), np.abs(y_REG) + 1.0  # GLMs with a log link need y > 0

# Two categorical columns with frequent and infrequent categories: with min_frequency=4, "c"
# and "d" (column 0) and "z" (column 1) are infrequent.
X_ENC = np.array(
    [["a", "x"]] * 25
    + [["a", "y"]] * 5
    + [["b", "y"]] * 5
    + [["c", "y"]] * 2
    + [["c", "z"]]
    + [["d", "z"]] * 2,
    dtype=object,
)
# Adds a category never seen in fit ("e"), for handle_unknown="infrequent_if_exist".
X_ENC_UNKNOWN = np.vstack([X_ENC, [["e", "x"], ["d", "y"]]])

# Semi-supervised labels: every third sample unlabeled (-1).
y_SEMI = np.where(np.arange(len(y_IRIS)) % 3 == 0, -1, y_IRIS)

# Linear kernel between all iris samples, for kernel="precomputed".
K_IRIS = X_IRIS @ X_IRIS.T

# Iris with column 0 turned into small integer categories (1-8), for categorical_features.
X_CAT = X_IRIS.copy()
X_CAT[:, 0] = np.round(X_IRIS[:, 0] * 2) - 8
# The same as a DataFrame with a pandas category column, for categorical_features="from_dtype".
DF_CAT = pd.DataFrame(X_IRIS[:, 1:], columns=["b", "c", "d"])
DF_CAT.insert(
    0, "a", pd.Categorical(np.array(["s", "m", "l"])[X_CAT[:, 0].astype(int) % 3])
)
# A binary target that depends on the categorical column (both forms): trees with
# splitter="best" take categorical features only for binary classification, and with iris' own
# target the petal features win and there's no categorical split.
y_CAT = (X_CAT[:, 0] % 3 == 0).astype(int)
y_CAT_REG = X_IRIS[:, 3] + 2 * y_CAT


def _load(d: dict, format_name: str) -> Any:
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    return manager.deserialize(converter.serialize_to_format(d), format_name)


def _roundtrip(est: Any, format_name: str) -> Any:
    return _load(SklearnSerializer().serialize(est), format_name)


def _encoder_checks(X_pred: np.ndarray) -> tuple:
    """transform on X_pred, inverse_transform of the original's transform, feature names."""

    def inverse(name: str) -> Callable[[Any], Any]:
        return lambda model: model.inverse_transform(_fitted(name).transform(X_ENC))

    return (
        ("transform", lambda _name: lambda model: model.transform(X_pred)),
        ("inverse_transform", inverse),
        (
            "get_feature_names_out",
            lambda _name: lambda model: model.get_feature_names_out(),
        ),
    )


# name -> (fitted estimator factory, X, y, checks compared after loading). A check is a
# method name, called with X (and y for score), or (label, name -> (model -> output)).
CASES: Dict[str, tuple] = {
    "gbr_huber": (
        lambda: GradientBoostingRegressor(
            loss="huber", alpha=0.8, n_estimators=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    "gbc_exponential": (
        lambda: GradientBoostingClassifier(
            loss="exponential", n_estimators=5, random_state=0
        ),
        X_BIN,
        y_BIN,
        ("predict", "predict_proba", "decision_function"),
    ),
    "gbr_quantile": (
        lambda: GradientBoostingRegressor(
            loss="quantile", alpha=0.3, n_estimators=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    "hgbr_quantile": (
        lambda: HistGradientBoostingRegressor(
            loss="quantile", quantile=0.3, max_iter=5, random_state=0
        ),
        X_REG,
        y_REG,
        ("predict", "score"),
    ),
    # power only lives in the loss's compiled object; it was saved as 0.0, so score() (which
    # uses the loss's deviance) silently changed after loading.
    "tweedie_power_1_5": (
        lambda: TweedieRegressor(power=1.5),
        X_POS,
        y_POS,
        ("predict", "score"),
    ),
    "tweedie_power_1_5_identity": (
        lambda: TweedieRegressor(power=1.5, link="identity"),
        X_POS,
        y_POS,
        ("predict", "score"),
    ),
    "poisson": (lambda: PoissonRegressor(), X_POS, y_POS, ("predict", "score")),
    "gamma": (lambda: GammaRegressor(), X_POS, y_POS, ("predict", "score")),
    # --- Infrequent categories ---
    "onehot_min_frequency": (
        lambda: OneHotEncoder(min_frequency=4, sparse_output=False),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "onehot_max_categories": (
        lambda: OneHotEncoder(max_categories=2, sparse_output=False),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "onehot_min_frequency_drop_first": (
        lambda: OneHotEncoder(min_frequency=4, drop="first", sparse_output=False),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "onehot_min_frequency_unknown_to_infrequent": (
        lambda: OneHotEncoder(
            min_frequency=4, handle_unknown="infrequent_if_exist", sparse_output=False
        ),
        X_ENC,
        None,
        _encoder_checks(X_ENC_UNKNOWN),
    ),
    "onehot_min_frequency_nothing_infrequent": (
        # Infrequent handling on, but every category is frequent: the state is all None.
        lambda: OneHotEncoder(min_frequency=1, sparse_output=False),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "ordinal_min_frequency": (
        lambda: OrdinalEncoder(min_frequency=4),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "ordinal_max_categories": (
        lambda: OrdinalEncoder(max_categories=2),
        X_ENC,
        None,
        _encoder_checks(X_ENC),
    ),
    "ordinal_min_frequency_unknown_value": (
        lambda: OrdinalEncoder(
            min_frequency=4, handle_unknown="use_encoded_value", unknown_value=-1
        ),
        X_ENC,
        None,
        _encoder_checks(X_ENC_UNKNOWN),
    ),
    # --- Label propagation with the knn kernel (nn_fit wasn't saved) ---
    "label_propagation_knn": (
        lambda: LabelPropagation(kernel="knn", n_neighbors=5),
        X_IRIS,
        y_SEMI,
        ("predict", "predict_proba", "score"),
    ),
    "label_spreading_knn": (
        lambda: LabelSpreading(kernel="knn", n_neighbors=5),
        X_IRIS,
        y_SEMI,
        ("predict", "predict_proba", "score"),
    ),
    "label_spreading_rbf": (  # control: the rbf kernel never had nn_fit
        lambda: LabelSpreading(kernel="rbf"),
        X_IRIS,
        y_SEMI,
        ("predict", "predict_proba", "score"),
    ),
    # --- libsvm with a precomputed kernel: support_vectors_ is an empty (0, 0) array, which
    # came back 1-D. X is the train-by-train kernel matrix. ---
    "svc_precomputed": (
        lambda: SVC(kernel="precomputed"),
        K_IRIS,
        y_IRIS,
        ("predict", "decision_function"),
    ),
    "nusvc_precomputed": (
        lambda: NuSVC(kernel="precomputed"),
        K_IRIS,
        y_IRIS,
        ("predict", "decision_function"),
    ),
    "svr_precomputed": (
        lambda: SVR(kernel="precomputed"),
        K_IRIS,
        X_IRIS[:, 3],
        ("predict", "score"),
    ),
    "nusvr_precomputed": (
        lambda: NuSVR(kernel="precomputed"),
        K_IRIS,
        X_IRIS[:, 3],
        ("predict", "score"),
    ),
    "oneclass_svm_precomputed": (
        lambda: OneClassSVM(kernel="precomputed"),
        K_IRIS,
        None,
        ("predict", "decision_function"),
    ),
    # --- HistGradientBoosting with categorical features: its _preprocessor holds
    # FunctionTransformer(functools.partial(check_array, ...)), which couldn't be saved ---
    "hgbc_categorical_by_index": (
        lambda: HistGradientBoostingClassifier(
            max_iter=5, categorical_features=[0], random_state=0
        ),
        X_CAT,
        y_IRIS,
        ("predict", "predict_proba"),
    ),
    "hgbr_categorical_by_mask": (
        lambda: HistGradientBoostingRegressor(
            max_iter=5, categorical_features=[True, False, False, False], random_state=0
        ),
        X_CAT,
        X_IRIS[:, 3],
        ("predict", "score"),
    ),
    "hgbc_categorical_from_pandas_dtype": (
        lambda: HistGradientBoostingClassifier(
            max_iter=5, categorical_features="from_dtype", random_state=0
        ),
        DF_CAT,
        y_IRIS,
        ("predict", "predict_proba"),
    ),
}

# --- Trees and forests with categorical features (scikit-learn 1.10+): their _preprocessor,
# like HistGradientBoosting's, encodes X; forests' trees keep only the category counts ---
_CATEGORICAL_FORMS = {
    "by_index": ([0], X_CAT),
    "by_mask": ([True, False, False, False], X_CAT),
    "from_pandas_dtype": ("from_dtype", DF_CAT),
}
if "categorical_features" in DecisionTreeClassifier().get_params():
    for _cls in (
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        ExtraTreeClassifier,
        ExtraTreeRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
        ExtraTreesClassifier,
        ExtraTreesRegressor,
    ):
        _classifier = is_classifier(_cls())
        _kwargs = {"n_estimators": 3} if issubclass(_cls, BaseForest) else {}
        for _form, (_value, _X) in _CATEGORICAL_FORMS.items():
            CASES[f"{_cls.__name__}_categorical_{_form}"] = (
                functools.partial(
                    _cls,
                    categorical_features=_value,
                    max_depth=4,
                    random_state=0,
                    **_kwargs,
                ),
                _X,
                y_CAT if _classifier else y_CAT_REG,
                ("predict", "predict_proba") if _classifier else ("predict", "score"),
            )

# --- Penalties of the linear models in scikit-learn 1.10+: numeric options, so the options sweep
# (strings and booleans) doesn't try them. `solver_` is what "auto" chose for each. ---


def _attribute(name: str) -> tuple:
    return (name, lambda _case: lambda model: getattr(model, name))


_PENALTIES = {
    "l2": {"alpha": 0.1},
    "elasticnet": {"alpha": 0.1, "l1_ratio": 0.5},
    "l1": {"alpha": 0.1, "l1_ratio": 1.0},
    "no_penalty": {"alpha": 0.0},
}
if "alpha" in LogisticRegression().get_params():
    for _penalty, _params in _PENALTIES.items():
        for _name, _y in {"binary": y_BIN, "multiclass": y_IRIS}.items():
            CASES[f"logistic_{_name}_{_penalty}"] = (
                functools.partial(LogisticRegression, **_params),
                X_BIN if _name == "binary" else X_IRIS,
                _y,
                (
                    "predict",
                    "predict_proba",
                    *map(_attribute, ("alpha", "l1_ratio", "coef_", "solver_")),
                ),
            )
        # Scaled so that L1 drops some of each model's coefficients, not none or all of them.
        for _cls, _scale in (
            (PoissonRegressor, 100),
            (GammaRegressor, 1),
            (TweedieRegressor, 100),
        ):
            CASES[f"{_cls.__name__}_{_penalty}"] = (
                functools.partial(
                    _cls, **{**_params, "alpha": _scale * _params["alpha"]}
                ),
                X_POS,
                y_POS,
                (
                    "predict",
                    "score",
                    *map(_attribute, ("alpha", "l1_ratio", "coef_", "solver_")),
                ),
            )
    CASES["logistic_cv_alphas"] = (
        lambda: LogisticRegressionCV(
            alphas=[0.01, 0.1],
            l1_ratios=(0.5, 1.0),
            solver="saga",  # the default one doesn't converge here
            max_iter=5000,
            random_state=0,
            scoring="neg_log_loss",
            use_legacy_attributes=False,
        ),
        X_IRIS,
        y_IRIS,
        (
            "predict",
            "predict_proba",
            *map(
                _attribute,
                ("alphas", "alpha_", "alphas_", "l1_ratio_", "coef_", "scores_"),
            ),
        ),
    )

_FITTED: Dict[str, Any] = {}


def _fitted(name: str) -> Any:
    if name not in _FITTED:
        factory, X, y, _ = CASES[name]
        _FITTED[name] = factory().fit(X, y)
    return _FITTED[name]


def _assert_same_outputs(original: Any, loaded: Any, name: str) -> None:
    _, X, y, checks = CASES[name]
    for check in checks:
        if isinstance(check, str):
            label = check
            args = (X, y) if check == "score" else (X,)
            expected = getattr(original, check)(*args)
            actual = getattr(loaded, check)(*args)
        else:
            label, make = check
            call = make(name)
            expected, actual = call(original), call(loaded)
        expected, actual = np.asarray(expected), np.asarray(actual)
        if expected.dtype.kind in "fc":
            np.testing.assert_allclose(actual, expected, err_msg=f"{name}.{label}")
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}.{label}")


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", sorted(CASES))
def test_option_roundtrip(name: str, format_name: str):
    original = _fitted(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a correct file must load without warnings
        loaded = _roundtrip(original, format_name)
    _assert_same_outputs(original, loaded, name)


# --- Temperature scaling (scikit-learn >= 1.8) ------------------------------------------


def test_categorical_tree_cases_have_categorical_splits():
    """Otherwise the categorical tree cases above test nothing: every one has a categorical
    split (1: bitset, from splitter="best"; 2: hash, from the random splitter of ExtraTree*).
    """
    names = [n for n in CASES if "_categorical_" in n and not n.startswith("hgb")]
    for name in names:
        model = _fitted(name)
        trees = getattr(model, "estimators_", [model])
        kinds = {int(k) for tree in trees for k in tree.tree_.split_kind}
        assert kinds & {1, 2}, name


def test_l1_penalty_cases_have_zero_coefficients():
    """Otherwise the L1 cases above test the same solution as the L2 ones."""
    names = [n for n in CASES if n.endswith("_l1") or n == "logistic_cv_alphas"]
    for name in names:
        zero = _fitted(name).coef_ == 0
        assert zero.any() and not zero.all(), name


@pytest.mark.skipif(
    not hasattr(sklearn.calibration, "_TemperatureScaling"),
    reason='CalibratedClassifierCV(method="temperature") needs scikit-learn >= 1.8',
)
@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("ensemble", [True, False])
@pytest.mark.parametrize("binary", [True, False])
def test_temperature_scaling_roundtrip(binary: bool, ensemble: bool, format_name: str):
    X, y = (X_BIN, y_BIN) if binary else (X_IRIS, y_IRIS)
    original = CalibratedClassifierCV(
        LogisticRegression(max_iter=500), method="temperature", ensemble=ensemble
    ).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = _roundtrip(original, format_name)
    np.testing.assert_allclose(loaded.predict_proba(X), original.predict_proba(X))
    np.testing.assert_array_equal(loaded.predict(X), original.predict(X))


def test_sklearn_class_missing_from_installed_version_says_so():
    """E.g. a temperature-calibrated model saved with scikit-learn 1.8 and loaded on 1.7: the
    fix is another scikit-learn version, not custom_estimators."""
    d = SklearnSerializer().serialize(
        LogisticRegression(max_iter=500).fit(X_BIN, y_BIN)
    )
    d["estimator_class"] = "_ClassFromAnotherVersion"
    with pytest.raises(
        UnsupportedEstimatorError, match="isn't available in the installed scikit-learn"
    ) as excinfo:
        _load(d, "json")
    assert "custom_estimators" not in str(excinfo.value)


# --- Losses -----------------------------------------------------------------------------


def _loss_params(d: dict) -> dict:
    attrs = d["attributes"]
    key = "_loss" if "_loss" in attrs else "_base_loss"
    return attrs[key]["params"]


@pytest.mark.parametrize(
    "name, param, expected",
    [
        ("gbr_quantile", "quantile", 0.3),
        ("hgbr_quantile", "quantile", 0.3),
        ("gbr_huber", "quantile", 0.8),
        ("tweedie_power_1_5", "power", 1.5),
    ],
)
def test_loss_params_kept_only_in_the_compiled_loss_are_saved(name, param, expected):
    """quantile/power live on the loss's compiled `closs`, not as Python attributes."""
    assert _loss_params(SklearnSerializer().serialize(_fitted(name)))[param] == expected


def test_runtime_array_api_args_are_not_saved():
    """`xp`/`device` (scikit-learn >= 1.9 loss constructors) aren't fitted state, and older
    scikit-learn versions reject them."""
    params = _loss_params(SklearnSerializer().serialize(_fitted("gbr_quantile")))
    assert "xp" not in params and "device" not in params


@pytest.mark.parametrize("name", ["gbr_quantile", "hgbr_quantile", "tweedie_power_1_5"])
def test_files_with_lost_loss_params_are_repaired(name: str):
    """Files written before this fix: quantile saved as null, Tweedie power as 0.0. The loss is
    rebuilt from the estimator's own params on load, as fit builds it."""
    original = _fitted(name)
    d = SklearnSerializer().serialize(original)
    params = _loss_params(d)
    if "quantile" in params:
        params["quantile"] = None
    if "power" in params:
        params["power"] = 0.0
    params.update(xp=None, device=None)  # as written by scikit-learn 1.9
    loaded = _load(d, "json")
    _assert_same_outputs(original, loaded, name)


def test_gradient_boosting_init_failure_is_not_reported_as_tampering():
    """A model whose init step can't run (here, an init estimator missing its fitted state)
    can't be loaded, but that alone doesn't mean the file was crafted."""
    d = SklearnSerializer().serialize(_fitted("gbr_quantile"))
    d["attributes"]["init_"]["attributes"].pop("constant_")
    with pytest.raises(DeserializationError, match="its init step fails") as excinfo:
        _load(d, "json")
    assert "crafted" not in str(excinfo.value)


def test_unknown_loss_params_are_ignored():
    """A file from a newer scikit-learn may carry loss constructor params this one lacks."""
    original = _fitted("gbr_quantile")
    d = SklearnSerializer().serialize(original)
    _loss_params(d)["some_future_param"] = 1
    _assert_same_outputs(original, _load(d, "json"), "gbr_quantile")


# --- Infrequent categories --------------------------------------------------------------


@pytest.mark.parametrize("name", ["onehot_min_frequency", "ordinal_min_frequency"])
def test_files_without_infrequent_state_warn(name: str):
    """Files written before 0.3.0 lack the infrequent-category state, which can't be derived
    (it depends on the training counts): loading warns instead of transform failing later
    with a bare AttributeError."""
    d = SklearnSerializer().serialize(_fitted(name))
    for attr in ("_infrequent_indices", "_default_to_infrequent_mappings"):
        d["attributes"].pop(attr, None)
        d["attribute_types"].pop(attr, None)
        d.get("attribute_dtypes", {}).pop(attr, None)
    with pytest.warns(UserWarning, match="infrequent categor"):
        _load(d, "json")


def test_files_without_infrequent_handling_do_not_warn():
    """An encoder fitted without min_frequency/max_categories has no such state to miss."""
    est = OneHotEncoder().fit(X_ENC)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _roundtrip(est, "json")
