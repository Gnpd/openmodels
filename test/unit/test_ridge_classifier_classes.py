"""Attributes that were properties before scikit-learn 1.8: RidgeClassifier's `classes_`,
SparseCoder's widths. Files from either side of 1.8 load on the other.

The files are saved by the running version and changed to what the other side writes.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.decomposition import SparseCoder
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV

import openmodels
from openmodels.serializers.sklearn.sklearn_serializer import SklearnSerializer

X, y = load_iris(return_X_y=True)
TARGETS = {
    "int": y,
    "str": np.array(["a", "b", "c"])[y],
    "multilabel": np.c_[y == 0, y > 0].astype(int),
}


@pytest.mark.parametrize("from_1_8", [False, True])
@pytest.mark.parametrize("target", sorted(TARGETS))
@pytest.mark.parametrize("cls", [RidgeClassifier, RidgeClassifierCV])
def test_classes_across_1_8(cls, target, from_1_8):
    model = cls().fit(X, TARGETS[target])
    data = SklearnSerializer().serialize(model)
    blocks = ("attributes", "attribute_types", "attribute_dtypes")
    for block in blocks:
        data[block].pop("classes_", None)
        if from_1_8:
            binarizer = data["attributes"]["_label_binarizer"]
            if "classes_" in binarizer[block]:
                data[block]["classes_"] = binarizer[block]["classes_"]

    expected = model.classes_.tolist()
    assert openmodels.signature(data)["outputs"]["classes"] == expected
    loaded = SklearnSerializer().deserialize(data)
    np.testing.assert_array_equal(loaded.classes_, model.classes_)
    assert loaded.classes_.dtype == model.classes_.dtype
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_sparse_coder_from_1_8():
    model = SparseCoder(dictionary=np.eye(4)).fit(X)
    data = SklearnSerializer().serialize(model)
    for name in ("n_components_", "n_features_in_"):
        data.setdefault("attributes", {})[name] = 4
        data.setdefault("attribute_types", {})[name] = "int"
    loaded = SklearnSerializer().deserialize(data)
    assert (loaded.n_components_, loaded.n_features_in_) == (4, 4)
    np.testing.assert_array_equal(loaded.transform(X), model.transform(X))
