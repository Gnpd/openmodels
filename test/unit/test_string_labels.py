"""
Estimators fitted on string labels keep them in `classes_` (an object or `<U` array, or a list of
strings for MultiLabelBinarizer's sets): they must load as the same labels, so predictions and
transforms give the same strings. The inference parity test fits on integer labels only.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from openmodels import SerializationManager, SklearnSerializer
from openmodels.format_registry import FormatRegistry

FORMATS = sorted(FormatRegistry._converters)

X = np.random.RandomState(0).rand(30, 3)
LABELS = np.array(["cat", "dog", "fish"])[(X[:, 0] * 3).astype(int)]


def _roundtrip(model, format_name):
    manager = SerializationManager(SklearnSerializer())
    return manager.deserialize(manager.serialize(model, format_name), format_name)


@pytest.mark.parametrize("format_name", FORMATS)
def test_multilabel_binarizer_string_labels(format_name):
    y = [{"sci-fi", "thriller"}, {"comedy"}, {"comedy", "sci-fi"}]
    model = MultiLabelBinarizer().fit(y)
    loaded = _roundtrip(model, format_name)
    assert list(loaded.classes_) == list(model.classes_)
    np.testing.assert_array_equal(loaded.transform(y), model.transform(y))
    assert loaded.inverse_transform(model.transform(y)) == model.inverse_transform(
        model.transform(y)
    )


@pytest.mark.parametrize("format_name", FORMATS)
def test_label_encoder_string_labels(format_name):
    model = LabelEncoder().fit(LABELS)
    loaded = _roundtrip(model, format_name)
    assert loaded.classes_.dtype == model.classes_.dtype
    np.testing.assert_array_equal(loaded.transform(LABELS), model.transform(LABELS))
    np.testing.assert_array_equal(
        loaded.inverse_transform([0, 1, 2]), model.inverse_transform([0, 1, 2])
    )


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("dtype", [object, str], ids=["object", "unicode"])
def test_classifier_string_labels(format_name, dtype):
    y = LABELS.astype(dtype)
    model = LogisticRegression().fit(X, y)
    loaded = _roundtrip(model, format_name)
    assert loaded.classes_.dtype == model.classes_.dtype
    np.testing.assert_array_equal(loaded.classes_, model.classes_)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
