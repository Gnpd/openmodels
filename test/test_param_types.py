"""
Param types scikit-learn accepts that openmodels couldn't save (backlog 0.3.3): sets, sparse
matrices in any format, and cross-validation splitters. Each must round-trip on every format,
keep its type, and leave the loaded model refittable (`clone(loaded).fit(...)`).
"""

import warnings
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import model_selection
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.ensemble import StackingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    LeaveOneGroupOut,
    LeaveOneOut,
    LeavePGroupsOut,
    LeavePOut,
    PredefinedSplit,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
)
from sklearn.metrics import DistanceMetric
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.preprocessing import FunctionTransformer

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, SerializationError
from openmodels.format_registry import FormatRegistry

FORMATS = [f for f in ("json", "msgpack", "yaml") if f in FormatRegistry._converters]

DOCS = [
    "apple banana cherry",
    "banana cherry date",
    "cherry date apple",
    "date egg",
] * 5


def _load(d: dict, format_name: str) -> Any:
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    return manager.deserialize(converter.serialize_to_format(d), format_name)


def _roundtrip(est: Any, format_name: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a correct file loads without warnings
        return _load(SklearnSerializer().serialize(est), format_name)


# ==== sets ====


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "make",
    [
        lambda: CountVectorizer(vocabulary={"apple", "banana", "cherry"}),
        lambda: TfidfVectorizer(vocabulary=frozenset({"apple", "date"})),
    ],
    ids=["CountVectorizer-set", "TfidfVectorizer-frozenset"],
)
def test_vocabulary_set_roundtrips(make, format_name):
    original = make().fit(DOCS)
    loaded = _roundtrip(original, format_name)
    assert type(loaded.vocabulary) is type(original.vocabulary)
    assert loaded.vocabulary == original.vocabulary
    np.testing.assert_array_equal(
        loaded.transform(DOCS).toarray(), original.transform(DOCS).toarray()
    )
    # scikit-learn numbers a frozenset vocabulary in iteration order, which two equal
    # frozensets needn't share, so the refit is compared term by term, not column by column.
    np.testing.assert_array_equal(_by_term(clone(loaded).fit(DOCS)), _by_term(original))


def _by_term(vectorizer: Any) -> np.ndarray:
    """transform(DOCS) with its columns in sorted-term order."""
    columns = [vectorizer.vocabulary_[t] for t in sorted(vectorizer.vocabulary_)]
    return vectorizer.transform(DOCS).toarray()[:, columns]


@pytest.mark.parametrize("format_name", FORMATS)
def test_sets_with_typed_elements_roundtrip(format_name):
    """Elements that need restoring (NumPy scalars, tuples), and sets nested in a dict."""
    kw_args = {
        "ints": {np.int64(3), np.int64(1), np.int64(2)},
        "pairs": frozenset({(1, "a"), (2, "b")}),
        "mixed": {1, "x", 2.5},
        "empty": set(),
    }
    original = FunctionTransformer(func=np.asarray, kw_args=kw_args)
    loaded = _roundtrip(original, format_name)
    assert loaded.kw_args == kw_args
    for key, value in kw_args.items():
        assert type(loaded.kw_args[key]) is type(value), key
    assert {type(v) for v in loaded.kw_args["ints"]} == {np.int64}
    assert all(isinstance(v, tuple) for v in loaded.kw_args["pairs"])


def test_sets_are_saved_sorted():
    """Deterministic files: the same set always gives the same file."""
    d = SklearnSerializer().serialize(CountVectorizer(vocabulary={"c", "a", "b"}))
    assert d["params"]["vocabulary"] == ["a", "b", "c"]


def test_yaml_set_written_by_earlier_versions_loads():
    """Before sets had their own handling, YAML stored them natively (tag "set")."""
    original = CountVectorizer(vocabulary={"apple", "banana"}).fit(DOCS)
    d = SklearnSerializer().serialize(original)
    d["params"]["vocabulary"] = {"apple", "banana"}
    d["param_types"]["vocabulary"] = "set"
    loaded = _load(d, "yaml")
    assert loaded.vocabulary == {"apple", "banana"}
    assert isinstance(loaded.vocabulary, set)


# ==== sparse matrices in any format ====

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
# A symmetric 0/1 kNN connectivity graph; even-sized, so BSR can use 2x2 blocks.
CONNECTIVITY = kneighbors_graph(X_IRIS, 5, include_self=False)
CONNECTIVITY = ((CONNECTIVITY + CONNECTIVITY.T) > 0).astype(np.float64)
SPARSE_FORMATS = ["csr", "csc", "coo", "lil", "bsr", "dia", "dok"]


def _sparse(fmt: str, container: str) -> Any:
    matrix = CONNECTIVITY.asformat(fmt)
    return getattr(sp, f"{fmt}_array")(matrix) if container == "array" else matrix


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("container", ["matrix", "array"])
@pytest.mark.parametrize("sparse_format", SPARSE_FORMATS)
def test_sparse_param_keeps_its_format_and_container(
    sparse_format, container, format_name
):
    connectivity = _sparse(sparse_format, container)
    original = AgglomerativeClustering(3, connectivity=connectivity).fit(X_IRIS)
    loaded = _roundtrip(original, format_name)
    assert type(loaded.connectivity) is type(connectivity)
    np.testing.assert_array_equal(loaded.connectivity.toarray(), connectivity.toarray())
    assert loaded.connectivity.dtype == connectivity.dtype
    np.testing.assert_array_equal(clone(loaded).fit(X_IRIS).labels_, original.labels_)


def test_bsr_keeps_its_blocksize():
    connectivity = CONNECTIVITY.tobsr(blocksize=(2, 2))
    original = AgglomerativeClustering(3, connectivity=connectivity).fit(X_IRIS)
    assert _roundtrip(original, "json").connectivity.blocksize == (2, 2)


def test_sparse_written_by_earlier_versions_loads_as_csr_matrix():
    """Files without the format/container keys always meant csr_matrix."""
    original = AgglomerativeClustering(3, connectivity=CONNECTIVITY.tocsr()).fit(X_IRIS)
    d = SklearnSerializer().serialize(original)
    for key in ("format", "container", "blocksize"):
        d["params"]["connectivity"].pop(key, None)
    loaded = _load(d, "json")
    assert type(loaded.connectivity) is sp.csr_matrix


def test_unknown_sparse_format_in_a_file_refused():
    original = AgglomerativeClustering(3, connectivity=CONNECTIVITY.tocsr()).fit(X_IRIS)
    d = SklearnSerializer().serialize(original)
    d["params"]["connectivity"]["format"] = "not_a_format"
    with pytest.raises(DeserializationError, match="sparse format"):
        _load(d, "json")


def test_one_dimensional_sparse_array_fails_at_save_with_a_clear_error():
    try:
        vector = sp.coo_array(np.array([1.0, 0.0, 2.0]))  # 1-D: scipy >= 1.13
    except (TypeError, ValueError):
        pytest.skip("this scipy has no 1-D sparse arrays")
    if vector.ndim != 1:
        pytest.skip("this scipy has no 1-D sparse arrays")
    with pytest.raises(SerializationError, match="1-D sparse array"):
        SklearnSerializer().serialize(FunctionTransformer(kw_args={"v": vector}))


# ==== cross-validation splitters ====

# 15 samples, 5 per class: small enough for LeavePOut, stratifiable into 3 folds.
X_SMALL, Y_SMALL = load_iris(return_X_y=True)
X_SMALL, Y_SMALL = X_SMALL[::10], Y_SMALL[::10]
GROUPS_SMALL = np.arange(15) % 5

SPLITTERS = {
    "KFold": lambda: KFold(3),
    "KFold-shuffled": lambda: KFold(3, shuffle=True, random_state=0),
    "KFold-RandomState": lambda: KFold(
        3, shuffle=True, random_state=np.random.RandomState(7)
    ),
    "StratifiedKFold": lambda: StratifiedKFold(3, shuffle=True, random_state=1),
    "GroupKFold": lambda: GroupKFold(5),
    "StratifiedGroupKFold": lambda: StratifiedGroupKFold(
        3, shuffle=True, random_state=2
    ),
    "TimeSeriesSplit": lambda: TimeSeriesSplit(3, max_train_size=8, test_size=2, gap=1),
    "LeaveOneOut": lambda: LeaveOneOut(),
    "LeavePOut": lambda: LeavePOut(2),
    "LeaveOneGroupOut": lambda: LeaveOneGroupOut(),
    "LeavePGroupsOut": lambda: LeavePGroupsOut(2),
    "PredefinedSplit": lambda: PredefinedSplit(np.array([0, 1, 2, -1, 0] * 3)),
    "ShuffleSplit": lambda: ShuffleSplit(4, test_size=0.25, random_state=3),
    "ShuffleSplit-RandomState": lambda: ShuffleSplit(
        4, train_size=7, random_state=np.random.RandomState(4)
    ),
    "StratifiedShuffleSplit": lambda: StratifiedShuffleSplit(
        3, test_size=6, random_state=5
    ),
    "GroupShuffleSplit": lambda: GroupShuffleSplit(3, test_size=2, random_state=6),
    "RepeatedKFold": lambda: RepeatedKFold(n_splits=3, n_repeats=2, random_state=7),
    "RepeatedStratifiedKFold-RandomState": lambda: RepeatedStratifiedKFold(
        n_splits=3, n_repeats=2, random_state=np.random.RandomState(8)
    ),
}


def _splits(cv: Any) -> list:
    return list(cv.split(X_SMALL, Y_SMALL, GROUPS_SMALL))


def _assert_same_splits(a: list, b: list) -> None:
    assert len(a) == len(b)
    for (train_a, test_a), (train_b, test_b) in zip(a, b):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("name", list(SPLITTERS))
def test_splitter_roundtrips_and_gives_the_same_splits(name, format_name):
    cv = SPLITTERS[name]()
    search = GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]}, cv=cv)
    loaded = _roundtrip(search, format_name)  # saved before cv has split anything
    assert type(loaded.cv) is type(cv)
    if "RandomState" not in name:  # a RandomState's repr includes its id
        assert repr(loaded.cv) == repr(cv)
    _assert_same_splits(_splits(loaded.cv), _splits(cv))


def test_every_public_splitter_is_covered():
    """A splitter added to scikit-learn should get a case in SPLITTERS."""
    public = {
        name
        for name in dir(model_selection)
        if _is_public_splitter(getattr(model_selection, name))
    }
    covered = {type(make()).__name__ for make in SPLITTERS.values()}
    assert public <= covered, public - covered


def _is_public_splitter(obj: Any) -> bool:
    from sklearn.model_selection._split import (
        BaseCrossValidator,
        BaseShuffleSplit,
        _RepeatedSplits,
    )

    bases = (BaseCrossValidator, BaseShuffleSplit, _RepeatedSplits)
    return isinstance(obj, type) and issubclass(obj, bases) and obj not in bases


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "make",
    [
        lambda: GridSearchCV(
            LogisticRegression(),
            {"C": [0.1, 1.0]},
            cv=KFold(3, shuffle=True, random_state=0),
        ),
        lambda: LogisticRegressionCV(
            cv=StratifiedKFold(3, shuffle=True, random_state=0)
        ),
        lambda: RidgeCV(cv=RepeatedKFold(n_splits=3, n_repeats=2, random_state=0)),
        lambda: RFECV(LogisticRegression(), cv=ShuffleSplit(3, random_state=0)),
        lambda: CalibratedClassifierCV(LogisticRegression(), cv=StratifiedKFold(3)),
        lambda: StackingClassifier(
            [("lr", LogisticRegression())], cv=KFold(3, shuffle=True, random_state=0)
        ),
    ],
    ids=[
        "GridSearchCV",
        "LogisticRegressionCV",
        "RidgeCV",
        "RFECV",
        "CalibratedClassifierCV",
        "StackingClassifier",
    ],
)
def test_fitted_cv_estimator_with_splitter_roundtrips_and_refits(make, format_name):
    X, y = load_iris(return_X_y=True)
    original = make().fit(X, y)
    loaded = _roundtrip(original, format_name)
    assert type(loaded.cv) is type(original.cv)
    np.testing.assert_array_equal(loaded.predict(X), original.predict(X))
    np.testing.assert_allclose(
        clone(loaded).fit(X, y).predict(X), make().fit(X, y).predict(X)
    )


def _splitter_file(cv: Any) -> dict:
    return SklearnSerializer().serialize(GridSearchCV(LogisticRegression(), {}, cv=cv))


@pytest.mark.parametrize(
    "name",
    [
        "Bunch",
        "GridSearchCV",
        "BaseCrossValidator",
        "BaseShuffleSplit",
        "_RepeatedSplits",
        "train_test_split",
        "check_cv",
        "",
        None,
        3,
    ],
)
def test_file_naming_a_non_splitter_is_refused(name):
    d = _splitter_file(KFold(3))
    d["params"]["cv"]["cv_splitter"]["class"] = name
    with pytest.raises(DeserializationError, match="splitter"):
        _load(d, "json")


def test_splitter_param_the_running_version_lacks_is_dropped():
    """A file from another scikit-learn version may have params this one doesn't accept."""
    d = _splitter_file(KFold(4))
    d["params"]["cv"]["cv_splitter"]["params"]["not_a_param"] = 1
    loaded = _load(d, "json")
    assert isinstance(loaded.cv, KFold) and loaded.cv.n_splits == 4


def test_custom_splitter_fails_at_save_with_a_clear_error():
    class MySplitter(KFold):
        pass

    with pytest.raises(SerializationError, match="scikit-learn's public splitters"):
        _splitter_file(MySplitter(3))


def test_splitter_file_layout():
    d = _splitter_file(ShuffleSplit(3, random_state=np.random.RandomState(0)))
    cv = d["params"]["cv"]
    assert d["param_types"]["cv"] == "cv_splitter"
    assert cv["cv_splitter"]["class"] == "ShuffleSplit"
    assert cv["types"]["dict"]["params"]["dict"]["random_state"] == "RandomState"


# ==== DistanceMetric objects: refused at save, with the equivalent that saves ====


@pytest.mark.parametrize("format_name", ["json", "pickle", "msgpack", "yaml"])
@pytest.mark.parametrize(
    "metric, name",
    [
        (lambda: DistanceMetric.get_metric("minkowski", p=3), "minkowski"),
        (lambda: DistanceMetric.get_metric("mahalanobis", VI=np.eye(4)), "mahalanobis"),
        (lambda: DistanceMetric.get_metric("pyfunc", func=_l1), "the function itself"),
    ],
    ids=["minkowski", "mahalanobis", "pyfunc"],
)
def test_distance_metric_object_fails_at_save_naming_the_equivalent(
    metric, name, format_name
):
    """Every format, pickle included: it used to write a file that failed on load."""
    if format_name not in FormatRegistry._converters:
        pytest.skip(f"{format_name} isn't installed")
    model = KNeighborsClassifier(metric=metric(), algorithm="brute").fit(X_IRIS, Y_IRIS)
    manager = SerializationManager(SklearnSerializer())
    with pytest.raises(SerializationError, match=f"DistanceMetric.*{name}"):
        manager.serialize(model, format_name)


def _l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum())


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize(
    "make",
    [
        lambda: KNeighborsClassifier(metric="minkowski", p=3),
        lambda: KNeighborsClassifier(
            metric="mahalanobis",
            metric_params={"VI": np.linalg.inv(np.cov(X_IRIS.T))},
            algorithm="brute",
        ),
    ],
    ids=["minkowski-p", "mahalanobis-metric_params"],
)
def test_metric_by_name_with_params_roundtrips(make, format_name):
    """The documented equivalent of a DistanceMetric object."""
    original = make().fit(X_IRIS, Y_IRIS)
    loaded = _roundtrip(original, format_name)
    np.testing.assert_array_equal(
        loaded.kneighbors(X_IRIS)[1], original.kneighbors(X_IRIS)[1]
    )
    np.testing.assert_array_equal(
        clone(loaded).fit(X_IRIS, Y_IRIS).predict(X_IRIS), original.predict(X_IRIS)
    )
