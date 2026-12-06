"""
Crafted non-tree fitted state must be rejected at load (see
`openmodels/serializers/sklearn/_state_validation.py` and the sparse check in
`ScipySerializerMixin._deserialize_csr_matrix`).

Without these checks each case below loads fine, then crashes the process, hangs, or reads (or
writes) memory outside its arrays in scikit-learn's compiled code (libsvm, Cython loops built
with boundscheck=False, scipy's sparse kernels). The in-process tests never run the model;
`test_crafted_cases_do_not_crash_the_interpreter` does, in a child process.
"""

import re
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.cluster import Birch, BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.svm import SVC, SVR, NuSVC, OneClassSVM

from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError
from openmodels.format_registry import FormatRegistry
from test._crafted_subprocess import (
    SAFE_FORMATS,
    Crafted,
    assert_rejected_in_subprocess,
)

pytestmark = pytest.mark.filterwarnings("ignore")

X, y = load_iris(return_X_y=True)
X_SPARSE = csr_matrix(X)
K = X @ X.T  # train-by-train kernel matrix, for kernel="precomputed"
A = "attributes"


def _sparsified_logreg() -> LogisticRegression:
    est = LogisticRegression(max_iter=500).fit(X, y)
    est.sparsify()  # coef_ becomes a csr_matrix
    return est


# name -> (fit and return the model, X it predicts on, method called on X)
MODELS: Dict[str, tuple] = {
    "svc": (lambda: SVC().fit(X, y), X, "predict"),
    "svc_proba": (
        lambda: SVC(probability=True, random_state=0).fit(X, y),
        X,
        "predict_proba",
    ),
    "svc_sparse": (lambda: SVC().fit(X_SPARSE, y), X_SPARSE, "predict"),
    "svc_precomputed": (
        lambda: SVC(kernel="precomputed").fit(K, y),
        K,
        "predict",
    ),
    "nusvc": (lambda: NuSVC().fit(X, y), X, "predict"),
    "svr": (lambda: SVR().fit(X, X[:, 3]), X, "predict"),
    "ocsvm": (lambda: OneClassSVM().fit(X), X, "predict"),
    "logreg_sparse_coef": (_sparsified_logreg, X, "predict"),
    "kmeans": (lambda: KMeans(3, n_init=1, random_state=0).fit(X), X, "predict"),
    "minibatch_kmeans": (
        lambda: MiniBatchKMeans(3, n_init=1, random_state=0).fit(X),
        X,
        "predict",
    ),
    # partial_fit passes _counts to Cython as weight_sums, written at each sample's label.
    "minibatch_kmeans_partial_fit": (
        lambda: MiniBatchKMeans(3, n_init=1, random_state=0).fit(X),
        X,
        "partial_fit",
    ),
    "bisecting_kmeans": (
        lambda: BisectingKMeans(3, random_state=0).fit(X),
        X,
        "predict",
    ),
    "bisecting_kmeans_sparse": (
        # Its tree node centers are (1, n_features), not (n_features,).
        lambda: BisectingKMeans(3, random_state=0).fit(X_SPARSE),
        X_SPARSE,
        "predict",
    ),
    "knn_brute": (
        lambda: KNeighborsClassifier(algorithm="brute").fit(X, y),
        X,
        "predict",
    ),
    "knn_kd_tree": (
        lambda: KNeighborsClassifier(algorithm="kd_tree").fit(X, y),
        X,
        "predict",
    ),
    "radius_nn_brute": (
        lambda: RadiusNeighborsClassifier(radius=2.0, algorithm="brute").fit(X, y),
        X,
        "predict",
    ),
    "gb_zero_init": (
        lambda: GradientBoostingClassifier(
            n_estimators=3, init="zero", random_state=0
        ).fit(X, y),
        X,
        "predict",
    ),
    "gb": (
        lambda: GradientBoostingClassifier(n_estimators=3, random_state=0).fit(X, y),
        X,
        "predict",
    ),
    "gbr_zero_init": (
        lambda: GradientBoostingRegressor(
            n_estimators=3, init="zero", random_state=0
        ).fit(X, X[:, 3]),
        X,
        "predict",
    ),
    "birch": (lambda: Birch(n_clusters=None).fit(X), X, "partial_fit"),
}

_FITTED: Dict[str, Any] = {}


def _fitted(name: str) -> Any:
    if name not in _FITTED:
        _FITTED[name] = MODELS[name][0]()
    return _FITTED[name]


def _set(attr: str, fn: Callable[[Any], Any]) -> Callable[[dict], None]:
    def mutate(d: dict) -> None:
        d[A][attr] = fn(d[A][attr])

    return mutate


def _cols(rows: List[list], n: int) -> List[list]:
    return [row[:n] for row in rows]


def _widen(rows: List[list], extra: int) -> List[list]:
    return [row + [0.0] * extra for row in rows]


def _n_support_shift(amount: int) -> Callable[[dict], None]:
    def mutate(d: dict) -> None:
        n_support = d[A]["_n_support"]
        n_support[0] += amount
        n_support[1] -= amount

    return mutate


def _drop_sv_rows(d: dict) -> None:
    d[A]["support_vectors_"] = d[A]["support_vectors_"][:10]


def _sparse_dual_coef_drops_entries(d: dict) -> None:
    """Right shape, but only 5 stored coefficients in row 0 and none in row 1."""
    dual = d[A]["_dual_coef_"]
    dual["data"] = dual["data"][:5]
    dual["indices"] = dual["indices"][:5]
    dual["indptr"] = [0, 5, 5]


def _sparse_indices(value: int) -> Callable[[dict], None]:
    def mutate(d: dict) -> None:
        for attr in ("support_vectors_", "coef_"):
            if isinstance(d[A].get(attr), dict):
                d[A][attr]["indices"] = [value] * len(d[A][attr]["indices"])

    return mutate


def _bisecting_root_center_wide(d: dict) -> None:
    tree = d[A]["_bisecting_tree"]
    tree["center"] = tree["center"] + [0.0] * 100


def _birch_leaf_cycle(d: dict) -> None:
    def leaves(node: dict, out: List[dict]) -> List[dict]:
        if node.get("is_leaf"):
            out.append(node)
        for sub in node.get("subclusters", []):
            if sub.get("child") is not None:
                leaves(sub["child"], out)
        return out

    last = leaves(d[A]["root_"], [])[-1]
    last["next_leaf_ref"] = last["node_id"]


# (model, mutation, expected message fragment)
CASES: Dict[str, tuple] = {
    # --- libsvm ---
    "svc_n_support_negative": (
        "svc",
        _n_support_shift(10**6),
        "but there are",
    ),
    "svc_n_support_sum_mismatch": (
        "svc",
        lambda d: d[A]["_n_support"].__setitem__(0, d[A]["_n_support"][0] + 1),
        "but there are",
    ),
    "svc_n_support_extra_class": (
        "svc",
        lambda d: d[A]["_n_support"].append(0),
        "_dual_coef_ has shape",
    ),
    "svc_dual_coef_short": (
        "svc",
        _set("_dual_coef_", lambda rows: _cols(rows, 5)),
        "_dual_coef_ has shape (2, 5)",
    ),
    "svc_intercept_short": (
        "svc",
        _set("_intercept_", lambda v: v[:1]),
        "_intercept_ has shape (1,)",
    ),
    "svc_intercept_empty": (
        "svc",
        _set("_intercept_", lambda v: []),
        "_intercept_ has shape (0,)",
    ),
    "svc_probA_short": (
        "svc_proba",
        _set("_probA", lambda v: v[:1]),
        "_probA has shape (1,)",
    ),
    "svc_support_vectors_dropped": (
        "svc",
        _drop_sv_rows,
        "has 10 support vectors",
    ),
    "svc_precomputed_support_out_of_range": (
        # With a precomputed kernel, libsvm reads column support_[i] of X unchecked.
        "svc_precomputed",
        _set("support_", lambda v: [10**7] * len(v)),
        "support_ indexes training samples outside [0, 150)",
    ),
    "nusvc_dual_coef_short": (
        "nusvc",
        _set("_dual_coef_", lambda rows: _cols(rows, 5)),
        "_dual_coef_ has shape (2, 5)",
    ),
    "svr_n_support_three_entries": (
        "svr",
        lambda d: d[A]["_n_support"].append(0),
        "_n_support has 3 entries",
    ),
    "svr_dual_coef_short": (
        "svr",
        _set("_dual_coef_", lambda rows: _cols(rows, 5)),
        "_dual_coef_ has shape (1, 5)",
    ),
    "ocsvm_dual_coef_short": (
        "ocsvm",
        _set("_dual_coef_", lambda rows: _cols(rows, 5)),
        "_dual_coef_ has shape (1, 5)",
    ),
    "svc_sparse_dual_coef_missing_entries": (
        "svc_sparse",
        _sparse_dual_coef_drops_entries,
        "must store all",
    ),
    # --- scipy sparse attributes ---
    # SciPy's own message: "indices must be < n" ("column index values must be < n" in older
    # SciPy), so only the part both share is matched.
    "svc_sparse_support_vectors_index_out_of_range": (
        "svc_sparse",
        _sparse_indices(10**7),
        "must be <",
    ),
    "logreg_sparse_coef_index_out_of_range": (
        "logreg_sparse_coef",
        _sparse_indices(10**7),
        "must be <",
    ),
    "logreg_sparse_coef_index_negative": (
        "logreg_sparse_coef",
        _sparse_indices(-(10**7)),
        "must be >= 0",
    ),
    # --- KMeans family ---
    "kmeans_centers_narrow": (
        "kmeans",
        _set("cluster_centers_", lambda rows: _cols(rows, 2)),
        "cluster_centers_ has shape (3, 2)",
    ),
    "kmeans_centers_wide": (
        "kmeans",
        _set("cluster_centers_", lambda rows: _widen(rows, 100)),
        "cluster_centers_ has shape (3, 104)",
    ),
    "minibatch_kmeans_centers_wide": (
        "minibatch_kmeans",
        _set("cluster_centers_", lambda rows: _widen(rows, 100)),
        "cluster_centers_ has shape (3, 104)",
    ),
    "minibatch_kmeans_counts_short": (
        "minibatch_kmeans_partial_fit",
        _set("_counts", lambda v: v[:1]),
        "_counts has shape (1,), expected (3,)",
    ),
    "minibatch_kmeans_counts_2d": (
        "minibatch_kmeans_partial_fit",
        _set("_counts", lambda v: [v]),
        "_counts has shape (1, 3), expected (3,)",
    ),
    "bisecting_kmeans_tree_center_wide": (
        "bisecting_kmeans",
        _bisecting_root_center_wide,
        "tree node center has shape (104,)",
    ),
    # --- neighbors ---
    "knn_brute_fit_X_narrow": (
        "knn_brute",
        _set("_fit_X", lambda rows: _cols(rows, 2)),
        "_fit_X has shape (150, 2)",
    ),
    "knn_kd_tree_fit_X_wide": (
        "knn_kd_tree",
        _set("_fit_X", lambda rows: _widen(rows, 100)),
        "_fit_X has shape (150, 104)",
    ),
    "radius_nn_brute_fit_X_wide": (
        "radius_nn_brute",
        _set("_fit_X", lambda rows: _widen(rows, 100)),
        "_fit_X has shape (150, 104)",
    ),
    # --- gradient boosting: predict_stages writes past the init output ---
    "gb_zero_init_trees_per_iteration_short": (
        "gb_zero_init",
        _set("n_trees_per_iteration_", lambda v: 1),
        "3 trees per stage, but its init step outputs 1 columns",
    ),
    "gbr_zero_init_trees_per_iteration_wide": (
        "gbr_zero_init",
        _set("n_trees_per_iteration_", lambda v: 0),
        "1 trees per stage, but its init step outputs 0 columns",
    ),
    # --- Birch ---
    "birch_leaf_chain_cycle": (
        "birch",
        _birch_leaf_cycle,
        "leaf chain has a cycle",
    ),
}


def _load(d: dict, format_name: str) -> Any:
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    return manager.deserialize(converter.serialize_to_format(d), format_name)


@pytest.mark.parametrize("format_name", SAFE_FORMATS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_crafted_state_is_rejected_at_load(case: str, format_name: str):
    name, mutate, message = CASES[case]
    d = SklearnSerializer().serialize(_fitted(name))
    mutate(d)
    with pytest.raises(DeserializationError, match=re.escape(message)):
        _load(d, format_name)


def _outputs(model: Any, name: str) -> Any:
    _, X_pred, method = MODELS[name]
    if method == "partial_fit":  # Birch: compare predictions instead of refitting
        method = "predict"
    return getattr(model, method)(X_pred)


@pytest.mark.parametrize("format_name", SAFE_FORMATS)
@pytest.mark.parametrize("name", sorted(MODELS))
def test_unmodified_models_load_and_predict(name: str, format_name: str):
    """Control for the cases above: the same files, unmodified, load and predict the same."""
    original = _fitted(name)
    loaded = _load(SklearnSerializer().serialize(original), format_name)
    np.testing.assert_allclose(_outputs(loaded, name), _outputs(original, name))


def test_unmodified_birch_still_supports_partial_fit():
    """The leaf-chain check must accept the chain Birch.fit builds."""
    loaded = _load(SklearnSerializer().serialize(_fitted("birch")), "json")
    loaded.partial_fit(X)


def test_crafted_cases_do_not_crash_the_interpreter(tmp_path: Path):
    crafted = []
    for case in sorted(CASES):
        name, mutate, _ = CASES[case]
        d = SklearnSerializer().serialize(_fitted(name))
        mutate(d)
        crafted.append(Crafted(case, d, MODELS[name][2], MODELS[name][1]))
    assert_rejected_in_subprocess(tmp_path, crafted)
