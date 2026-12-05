"""
Structural checks on non-tree fitted state loaded from a file (tree state is checked in
`_tree_validation`).

scikit-learn's compiled prediction code trusts the shapes of fitted arrays: libsvm sizes its reads
from `_n_support`, Cython loops (KMeans, MiniBatchKMeans's `partial_fit`, pairwise distances,
gradient boosting's `predict_stages`) run with `boundscheck=False` over widths taken from one array while indexing
another. A crafted file with inconsistent shapes then makes `predict` crash the process or read
(or, for gradient boosting, write) memory outside the arrays. These checks reject such files at
load with `DeserializationError`.

Only inconsistencies that reach unchecked compiled code are checked here. Mismatches that
NumPy or scikit-learn already turn into a clean exception at `predict` (e.g. a short `classes_`)
are left to them. Sparse matrices are range-checked where they're built
(`ScipySerializerMixin._deserialize_csr_matrix`).
"""

from typing import Any

import numpy as np
import scipy.sparse as sp  # type: ignore
from sklearn.cluster import Birch, BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.ensemble._gb import BaseGradientBoosting
from sklearn.neighbors._base import NeighborsBase
from sklearn.svm._base import BaseLibSVM, BaseSVC

from openmodels.exceptions import DeserializationError
from openmodels.serializers.sklearn._tree_validation import _fail, _n_features_in


def _name(model: Any) -> str:
    return type(model).__name__


def _int_vector(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or not (arr.size == 0 or np.issubdtype(arr.dtype, np.integer)):
        _fail(
            f"{what} must be a 1-D integer array, got shape {arr.shape} ({arr.dtype})"
        )
    return arr


def _validate_libsvm(model: BaseLibSVM) -> None:
    """
    libsvm's `set_model` takes `nr_class = len(_n_support)` and reads, without checks,
    `nr_class - 1` rows of `l` coefficients from `_dual_coef_`, `nr_class * (nr_class - 1) / 2`
    entries from `_intercept_` (and `_probA`/`_probB`), and, for classifiers, splits the `l`
    support vectors by the counts in `_n_support`. `l` is the number of support vectors, or of
    `support_` entries with a precomputed kernel, where `support_` indexes columns of `X`.
    """
    required = (
        "_n_support",
        "support_",
        "support_vectors_",
        "_dual_coef_",
        "_intercept_",
    )
    if not all(hasattr(model, attr) for attr in required):
        return  # unfitted, or missing state that makes predict fail cleanly
    name = _name(model)
    n_support = _int_vector(model._n_support, f"{name}._n_support")
    support = _int_vector(model.support_, f"{name}.support_")
    nr_class = n_support.shape[0]
    is_classifier = isinstance(model, BaseSVC)
    if nr_class < 2 or (not is_classifier and nr_class != 2):
        _fail(f"{name}._n_support has {nr_class} entries")
    precomputed = getattr(model, "kernel", None) == "precomputed"

    sv = model.support_vectors_
    if precomputed:
        n_sv = support.shape[0]
        shape_fit = np.asarray(getattr(model, "shape_fit_", ()))
        if shape_fit.ndim != 1 or shape_fit.shape[0] < 1:
            _fail(f"{name}.shape_fit_ is missing or malformed")
        if ((support < 0) | (support >= shape_fit[0])).any():
            _fail(
                f"{name}.support_ indexes training samples outside [0, {int(shape_fit[0])})"
            )
    else:
        if sv.ndim != 2:
            _fail(f"{name}.support_vectors_ must be 2-D, got shape {sv.shape}")
        n_sv = sv.shape[0]
        if support.shape[0] != n_sv:
            _fail(
                f"{name} has {n_sv} support vectors but {support.shape[0]} support_ entries"
            )

    if is_classifier and ((n_support < 0).any() or int(n_support.sum()) != n_sv):
        _fail(
            f"{name}._n_support is {n_support.tolist()}, but there are {n_sv} support vectors"
        )

    dual = model._dual_coef_
    if dual.ndim != 2 or dual.shape != (nr_class - 1, n_sv):
        _fail(
            f"{name}._dual_coef_ has shape {dual.shape}, expected {(nr_class - 1, n_sv)}"
        )
    if sp.issparse(dual) and dual.nnz != dual.shape[0] * dual.shape[1]:
        # The sparse predict path passes `_dual_coef_.data` to libsvm as dense coefficients.
        _fail(
            f"{name}._dual_coef_ must store all {dual.shape[0] * dual.shape[1]} coefficients"
        )

    n_pairs = nr_class * (nr_class - 1) // 2
    intercept = np.asarray(model._intercept_)
    if intercept.ndim != 1 or intercept.shape[0] != n_pairs:
        _fail(f"{name}._intercept_ has shape {intercept.shape}, expected ({n_pairs},)")
    for attr in ("_probA", "_probB"):
        prob = getattr(model, attr, None)
        if prob is None:
            continue
        prob = np.asarray(prob)
        if prob.size and (prob.ndim != 1 or prob.shape[0] != n_pairs):
            _fail(f"{name}.{attr} has shape {prob.shape}, expected ({n_pairs},)")


def _validate_kmeans(model: Any) -> None:
    """The Cython label assignment loops over `X`'s columns and indexes the centers with them
    (and vice versa), so every center must be exactly `n_features_in_` wide. MiniBatchKMeans's
    `partial_fit` also passes `_counts` to Cython as `weight_sums` and adds each sample's weight
    at its label (a row of `cluster_centers_`), so it needs one entry per center; a shorter one
    is written past its end. Its dtype is checked by Cython itself."""
    width = _n_features_in(model)
    name = _name(model)
    centers = np.asarray(model.cluster_centers_)
    if centers.ndim != 2 or centers.shape[0] < 1 or centers.shape[1] != width:
        _fail(
            f"{name}.cluster_centers_ has shape {centers.shape}, expected (n, {width})"
        )
    if isinstance(model, BisectingKMeans):
        # predict walks the bisecting tree and labels against each node's own centers.
        stack = [getattr(model, "_bisecting_tree", None)]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            # (width,) when fitted on dense data, (1, width) on sparse; predict vstacks them.
            center = np.asarray(node.center)
            if center.shape not in ((width,), (1, width)):
                _fail(
                    f"{name} tree node center has shape {center.shape}, expected ({width},)"
                )
            stack.extend((getattr(node, "left", None), getattr(node, "right", None)))
    counts = getattr(model, "_counts", None)
    if isinstance(model, MiniBatchKMeans) and counts is not None:
        counts = np.asarray(counts)
        if counts.shape != (centers.shape[0],):
            _fail(
                f"{name}._counts has shape {counts.shape}, expected ({centers.shape[0]},)"
            )


def _validate_neighbors(model: NeighborsBase) -> None:
    """Brute-force search computes distances over `X`'s width while reading `_fit_X` rows."""
    fit_X = getattr(model, "_fit_X", None)
    if fit_X is None or not hasattr(model, "n_features_in_"):
        return
    width = _n_features_in(model)
    if fit_X.ndim != 2 or fit_X.shape[1] != width:
        _fail(f"{_name(model)}._fit_X has shape {fit_X.shape}, expected (n, {width})")


def _validate_gradient_boosting(model: BaseGradientBoosting) -> None:
    """
    `predict_stages` adds tree `k`'s output into column `k` of the init estimator's raw
    predictions, for `k < estimators_.shape[1]`, without bounds checks: the two widths must
    match. The init width depends on `init_` (and the loss), so it's measured by running the
    init step on one row of zeros, exactly as predict does.
    """
    estimators = getattr(model, "estimators_", None)
    if estimators is None:
        return
    name = _name(model)
    estimators = np.asarray(estimators, dtype=object)
    if estimators.ndim != 2 or estimators.shape[0] < 1 or estimators.shape[1] < 1:
        _fail(
            f"{name}.estimators_ has shape {estimators.shape}, expected (n_stages, K)"
        )
    width = _n_features_in(model)
    try:
        init_width = model._raw_predict_init(np.zeros((1, width))).shape[1]
    except DeserializationError:
        raise
    except Exception as e:
        # Not evidence of tampering: an unsupported configuration fails here too (e.g. a loss
        # openmodels couldn't restore). Either way the model couldn't predict.
        raise DeserializationError(
            f"{name} can't be loaded: its init step fails ({type(e).__name__}: {e}), so its "
            f"prediction widths can't be checked."
        ) from e
    if init_width != estimators.shape[1]:
        _fail(
            f"{name} has {estimators.shape[1]} trees per stage, but its init step outputs "
            f"{init_width} columns"
        )


def _validate_birch(model: Birch) -> None:
    """`partial_fit` (via `_get_leaves`) walks `next_leaf_` from `dummy_leaf_` until `None`;
    a cycle in the chain makes it loop forever."""
    node = getattr(getattr(model, "dummy_leaf_", None), "next_leaf_", None)
    seen = set()
    while node is not None:
        if id(node) in seen:
            _fail(f"{_name(model)} leaf chain has a cycle")
        if not getattr(node, "is_leaf", False):
            _fail(f"{_name(model)} leaf chain links to a non-leaf node")
        seen.add(id(node))
        node = getattr(node, "next_leaf_", None)


def validate_fitted_state(model: Any) -> None:
    """After an estimator's attributes are all set (and derived ones rebuilt)."""
    if isinstance(model, BaseLibSVM):
        _validate_libsvm(model)
    if isinstance(model, (KMeans, MiniBatchKMeans, BisectingKMeans)) and hasattr(
        model, "cluster_centers_"
    ):
        _validate_kmeans(model)
    if isinstance(model, NeighborsBase):
        _validate_neighbors(model)
    if isinstance(model, BaseGradientBoosting):
        _validate_gradient_boosting(model)
    if isinstance(model, Birch):
        _validate_birch(model)
