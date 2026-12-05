import pytest
import random
import numpy as np
from sklearn.utils.discovery import all_estimators
from sklearn.datasets import make_classification
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_selection import GenericUnivariateSelect, f_classif
from sklearn.preprocessing import MultiLabelBinarizer
from openmodels import SerializationManager
from openmodels.test_helpers import run_test_model, run_test_label_binarizer
from openmodels.serializers.sklearn.sklearn_serializer import (
    NOT_SUPPORTED_ESTIMATORS,
    SklearnSerializer,
)
from test.roundtrip.test_regression import REGRESSORS
from test.roundtrip.test_classification import CLASSIFIERS
from test._estimator_construction import CONSTRUCTOR_ARGS

# Get all transformer estimators, filtering out not supported ones and those that are also regressors/classifiers
TRANSFORMERS = [
    cls
    for name, cls in all_estimators(type_filter="transformer")
    if name not in NOT_SUPPORTED_ESTIMATORS
    and name not in [reg.__name__ for reg in REGRESSORS]
    and name not in [clf.__name__ for clf in CLASSIFIERS]
]


@pytest.fixture(scope="module")
def data():
    # Generate dense data
    x, y = make_classification(
        n_samples=50,
        n_features=5,
        n_classes=3,
        n_informative=3,
        n_redundant=0,
        random_state=0,
        shuffle=False,
    )
    # Generate sparse data
    feature_hasher = FeatureHasher(n_features=5)
    features = [
        {
            "a": random.randint(0, 2),
            "b": random.randint(3, 5),
            "c": random.randint(6, 8),
        }
        for _ in range(0, 100)
    ]
    x_sparse = feature_hasher.transform(iter(features))
    return x, y, x_sparse


def _transformer_data(name, x, y, x_sparse):
    """Inputs for `name`, plus the constructor args tied to them."""
    args = {}
    if name in [
        "AdditiveChi2Sampler",
        "MiniBatchNMF",
        "LatentDirichletAllocation",
        "NMF",
    ]:
        x = np.abs(x)
    if name in ["FeatureHasher"]:
        y = None
        x = None
        x_sparse = None
    if name in ["DictVectorizer"]:
        y = None
        x = [{"foo": 1, "bar": 2}, {"foo": 3, "baz": 1}]
        x_sparse = None
    if name in ["GaussianRandomProjection"]:
        # An explicit n_components: the default "auto" needs ~2,800 components for 25 samples,
        # so the data had to have 3,000 features and the saved projection matrix took ~40 s.
        rng = np.random.RandomState(42)
        x = rng.rand(25, 20)
        args["n_components"] = 5
        args["random_state"] = rng
    if name in ["KernelCenterer"]:
        from sklearn.metrics.pairwise import pairwise_kernels

        X = [[1.0, -2.0, 2.0], [-2.0, 1.0, 3.0], [4.0, 1.0, -2.0]]
        x = pairwise_kernels(X, metric="linear")
    if name == "ColumnTransformer":
        from sklearn.preprocessing import StandardScaler, OneHotEncoder

        # Example input: 2 numeric columns, 1 categorical column
        x = np.array(
            [[0.5, 1.0, "A"], [1.5, 2.0, "B"], [3.0, 3.5, "A"], [2.5, 2.0, "C"]],
            dtype=object,
        )
        y = None
        x_sparse = None
        args["transformers"] = [
            ("num", StandardScaler(), [0, 1]),
            ("cat", OneHotEncoder(), [2]),
        ]
    if name == "FeatureUnion":
        from sklearn.preprocessing import StandardScaler, MinMaxScaler

        # Example input: numeric data
        x = np.array([[0.5, 1.0], [1.5, 2.0], [3.0, 3.5], [2.5, 2.0]])
        y = None
        x_sparse = None
        args["transformer_list"] = [
            ("scaler1", StandardScaler()),
            ("scaler2", MinMaxScaler()),
        ]
    if name == "HashingVectorizer":
        y = None
        x = [
            "This is a test document.",
            "Another document for testing.",
            "Yet another one.",
        ]
        x_sparse = None
    if name == "PatchExtractor":
        # PatchExtractor expects an (n_images, height, width) image batch, not 2D tabular data
        y = None
        x_sparse = None
        rng = np.random.RandomState(0)
        x = rng.rand(5, 10, 10)
    if name == "SkewedChi2Sampler":
        # Ensure X satisfies the condition X >= -skewedness
        skewedness = 0.5  # Default value for skewedness
        args["skewedness"] = skewedness
        x = np.abs(x) + skewedness  # Make all values >= -skewedness
    return x, y, x_sparse, args


def _transformer_args(name, x):
    """Constructor args for `name` that don't change its inputs."""
    args = {}
    if name in ["CCA", "PLSCanonical", "PLSSVD"]:
        args["n_components"] = 1
    if name in [
        "SelectFromModel",
        "SequentialFeatureSelector",
        "RFE",
        "RFECV",
    ]:
        args.update(CONSTRUCTOR_ARGS[name])
    if name == "SparseCoder":
        # SparseCoder requires a dictionary (components) for initialization
        # Let's create a random dictionary with shape (n_components, n_features)
        n_components = 5
        n_features = x.shape[1] if x is not None else 5
        rng = np.random.RandomState(42)
        dictionary = rng.rand(n_components, n_features)
        args["dictionary"] = dictionary
    if name == "SparseRandomProjection":
        # Explicitly set n_components to avoid the ValueError
        args["n_components"] = min(x.shape[1], 3)  # Set to a small value
    return args


def _check_multilabelbinarizer():
    manager = SerializationManager(SklearnSerializer())

    # Integer labels
    y_int = [(1, 2), (3,)]
    mlb = MultiLabelBinarizer()
    transformed = mlb.fit_transform(y_int)
    classes = mlb.classes_.copy()

    mlb2 = manager.deserialize(manager.serialize(mlb))

    np.testing.assert_array_equal(classes, mlb2.classes_)
    np.testing.assert_array_equal(transformed, mlb2.transform(y_int))

    # String labels
    y_str = [{"sci-fi", "thriller"}, {"comedy"}]
    mlb = MultiLabelBinarizer()
    transformed = mlb.fit_transform(y_str)
    classes = list(mlb.classes_)

    mlb2 = manager.deserialize(manager.serialize(mlb))

    assert list(mlb2.classes_) == classes
    np.testing.assert_array_equal(transformed, mlb2.transform(y_str))


def _check_feature_hasher():
    # Example 1: Using dictionaries as input
    hasher_dict = FeatureHasher(n_features=10)
    D = [{"dog": 1, "cat": 2, "elephant": 4}, {"dog": 2, "run": 5}]
    transformed_dict = hasher_dict.transform(D).toarray()

    # Example 2: Using strings as input
    hasher_string = FeatureHasher(n_features=8, input_type="string")
    raw_X = [["dog", "cat", "snake"], ["snake", "dog"], ["cat", "bird"]]
    transformed_string = hasher_string.transform(raw_X).toarray()

    # Assertions for Example 1
    assert transformed_dict.shape == (2, 10), "Unexpected shape for dictionary input"
    assert not np.all(
        transformed_dict == 0
    ), "Transformation failed for dictionary input"

    # Assertions for Example 2
    assert transformed_string.shape == (3, 8), "Unexpected shape for string input"
    assert not np.all(transformed_string == 0), "Transformation failed for string input"


def _check_generic_univariate_select():
    transformer = GenericUnivariateSelect(
        score_func=f_classif, mode="percentile", param=50
    )

    serializer = SklearnSerializer()
    deserialized = serializer.deserialize(serializer.serialize(transformer))

    assert deserialized.score_func == f_classif
    assert deserialized.mode == "percentile"
    assert deserialized.param == 50


@pytest.mark.parametrize("Transformer", TRANSFORMERS)
def test_transformer(Transformer, data):
    name = Transformer.__name__
    x, y, x_sparse, args = _transformer_data(name, *data)
    args.update(_transformer_args(name, x))

    transformer = Transformer(**args)

    if name == "MultiLabelBinarizer":
        _check_multilabelbinarizer()
        return
    if name in ("LabelBinarizer", "LabelEncoder"):
        # Ensure y is a 1D array of discrete labels
        _, y_int = np.unique(y, return_inverse=True)
        y_int = y_int.astype(int)
        # Only y is used for fit/transform; x is ignored
        run_test_label_binarizer(transformer, y_int, f"{name.lower()}.json")
        return
    if name in ["FeatureHasher"]:
        _check_feature_hasher()
        return
    if name == "GenericUnivariateSelect":
        _check_generic_univariate_select()
        return

    run_test_model(transformer, x, y, x_sparse, None, f"{name.lower()}.json")
