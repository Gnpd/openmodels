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
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import kneighbors_graph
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
    np.testing.assert_array_equal(
        clone(loaded).fit(DOCS).transform(DOCS).toarray(),
        original.transform(DOCS).toarray(),
    )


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

X_IRIS = load_iris().data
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
