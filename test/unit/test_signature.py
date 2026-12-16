"""
The input contract: `openmodels.signature` derives it from a model document; ``metadata.inputs``
stores only what the author declares at save; `check_input` checks data against it.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

import openmodels
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import InputMismatchError, SerializationError

rng = np.random.RandomState(0)
X = rng.rand(40, 3)
y_reg = X.sum(axis=1)
y_cls = (X[:, 0] > 0.5).astype(int)
WAVENUMBERS = np.linspace(4000, 1000, 50).round(1)
SPECTRA = rng.rand(30, 50)
FRAME = pd.DataFrame(X, columns=["a", "b", "c"])


def _manager():
    return SerializationManager(SklearnSerializer())


def _doc(model, **kwargs):
    return json.loads(_manager().serialize(model, **kwargs))


# --- Derived from the document ------------------------------------------------------------


def test_array_fitted_regressor():
    assert openmodels.signature(LinearRegression().fit(X, y_reg)) == {
        "fitted": True,
        "inputs": {"n_features": 3},
        "outputs": {"task": "regression", "methods": ["predict"]},
    }


def test_dataframe_fitted_classifier_has_names_and_classes():
    sig = openmodels.signature(LogisticRegression().fit(FRAME, y_cls))
    assert sig["inputs"] == {"n_features": 3, "feature_names": ["a", "b", "c"]}
    assert sig["outputs"]["task"] == "classification"
    assert sig["outputs"]["classes"] == [0, 1]
    assert "predict_proba" in sig["outputs"]["methods"]


def test_string_classes():
    labels = np.where(y_cls == 1, "pass", "fail")
    sig = openmodels.signature(LogisticRegression().fit(X, labels))
    assert sig["outputs"]["classes"] == ["fail", "pass"]


def test_pipeline_inputs_from_first_step_outputs_from_last():
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(FRAME, y_cls)
    sig = openmodels.signature(pipe)
    assert sig["inputs"]["feature_names"] == ["a", "b", "c"]
    assert sig["outputs"]["task"] == "classification"
    assert sig["outputs"]["classes"] == [0, 1]


def test_pipeline_inverts_only_if_every_step_does():
    sig = openmodels.signature(
        make_pipeline(StandardScaler(), PLSRegression(2)).fit(X, y_reg)
    )
    assert "inverse_transform" in sig["outputs"]["methods"]
    sig = openmodels.signature(
        make_pipeline(FunctionTransformer(np.log1p), KMeans(2, n_init=1)).fit(X)
    )
    assert "inverse_transform" not in sig["outputs"].get("methods", [])


def test_methods_that_depend_on_params_are_conditional():
    sig = openmodels.signature(SVC().fit(X, y_cls))
    assert "predict_proba" not in sig["outputs"]["methods"]
    assert "predict_proba" in sig["outputs"]["conditional_methods"]


def test_search_reports_its_best_estimator():
    search = GridSearchCV(LogisticRegression(), {"C": [1, 2]}, cv=2).fit(FRAME, y_cls)
    sig = openmodels.signature(search)
    assert sig["inputs"]["feature_names"] == ["a", "b", "c"]
    assert sig["outputs"]["task"] == "classification"
    assert "predict_proba" in sig["outputs"]["methods"]


def test_other_tasks():
    kmeans = KMeans(2, n_init=1, random_state=0).fit(X)
    assert openmodels.signature(kmeans)["outputs"]["task"] == "clustering"
    scaler = StandardScaler().fit(X)
    assert openmodels.signature(scaler)["outputs"]["task"] == "transformation"


def test_model_file_document_and_path_agree(tmp_path):
    model = LogisticRegression().fit(FRAME, y_cls)
    text = _manager().serialize(model)
    path = tmp_path / "m.json"
    path.write_text(text)
    expected = openmodels.signature(model)
    assert openmodels.signature(text) == expected
    assert openmodels.signature(json.loads(text)) == expected
    assert openmodels.signature(path) == expected


def test_nothing_is_stored_without_declarations():
    assert "inputs" not in _doc(LogisticRegression().fit(FRAME, y_cls))["metadata"]


def test_a_file_from_before_the_contract_has_a_signature():
    """The signature comes from the tree, so files from openmodels 0.3 have one too."""
    doc = _doc(LinearRegression().fit(X, y_reg))
    del doc["metadata"]["fingerprint"]
    doc["metadata"]["openmodels_format_version"] = 4.1
    assert openmodels.signature(doc)["inputs"] == {"n_features": 3}


def test_not_a_model_document():
    assert openmodels.signature({"estimator_class": 1}) == {}


# --- Unfitted -----------------------------------------------------------------------------


def test_unfitted_model_has_only_outputs():
    sig = openmodels.signature(LogisticRegression())
    assert sig["fitted"] is False
    assert "inputs" not in sig
    assert sig["outputs"]["task"] == "classification"


def test_stateless_model_counts_as_fitted():
    assert openmodels.signature(FunctionTransformer(np.log1p))["fitted"] is True


def test_unfitted_pipeline():
    sig = openmodels.signature(make_pipeline(StandardScaler(), PLSRegression(2)))
    assert sig["fitted"] is False


def test_check_input_warns_on_an_unfitted_model():
    text = _manager().serialize(LinearRegression())
    with pytest.warns(UserWarning, match="isn't fitted"):
        assert openmodels.check_input(text, rng.rand(2, 7)) == []


def test_inspect_warns_on_an_unfitted_model():
    report = openmodels.inspect(_manager().serialize(LinearRegression()))
    assert report.ok
    assert any("isn't fitted" in w for w in report.warnings)
    fitted = openmodels.inspect(_manager().serialize(LinearRegression().fit(X, y_reg)))
    assert not any("isn't fitted" in w for w in fitted.warnings)


# --- Declared at save: metadata.inputs ----------------------------------------------------


def test_feature_names_for_an_array_fitted_model():
    pls = make_pipeline(StandardScaler(), PLSRegression(3)).fit(SPECTRA, SPECTRA[:, 0])
    doc = _doc(pls, feature_names=WAVENUMBERS)
    assert doc["metadata"]["inputs"]["feature_names"][:2] == ["4000.0", "3938.8"]
    sig = openmodels.signature(doc)
    assert sig["inputs"]["feature_names"][:2] == ["4000.0", "3938.8"]
    assert sig["inputs"]["n_features"] == 50


def test_names_the_model_already_has_are_not_stored_again():
    model = LinearRegression().fit(FRAME, y_reg)
    doc = _doc(model, feature_names=["a", "b", "c"], input_example=FRAME.head(2))
    assert doc["metadata"]["inputs"] == {"dtype": "float64"}


def test_input_example_records_dtypes():
    model = LinearRegression().fit(X, y_reg)
    assert _doc(model, input_example=X[:2])["metadata"]["inputs"] == {
        "dtype": "float64"
    }
    mixed = FRAME.assign(c=(FRAME.c > 0.5).astype("int64"))
    doc = _doc(LinearRegression().fit(mixed, y_reg), input_example=mixed.head(2))
    assert doc["metadata"]["inputs"] == {"dtypes": ["float64", "float64", "int64"]}


def test_unfitted_model_records_declared_names():
    doc = _doc(PLSRegression(2), feature_names=WAVENUMBERS)
    sig = openmodels.signature(doc)
    assert sig["fitted"] is False
    assert sig["inputs"]["n_features"] == 50


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"feature_names": ["a", "b"]}, "feature_names has 2 features"),
        ({"feature_names": "abc"}, "sequence of names"),
        ({"input_example": X[:2, :2]}, "input_example has 2 features"),
        ({"input_example": X[0]}, "must be 2-D"),
    ],
)
def test_contradicting_declarations_are_refused(kwargs, match):
    with pytest.raises(SerializationError, match=match):
        _manager().serialize(LinearRegression().fit(X, y_reg), **kwargs)


def test_names_contradicting_the_fitted_ones_are_refused():
    model = LinearRegression().fit(FRAME, y_reg)
    with pytest.raises(SerializationError, match="missing columns: 'a'"):
        _manager().serialize(model, feature_names=["x", "b", "c"])


def test_declarations_are_fingerprinted():
    model = LinearRegression().fit(X, y_reg)
    plain = _doc(model)
    assert openmodels.fingerprint(model) == plain["metadata"]["fingerprint"]["value"]
    named = _doc(model, feature_names=["p", "q", "r"])
    assert named["metadata"]["fingerprint"] != plain["metadata"]["fingerprint"]


def test_save_passes_declarations(tmp_path):
    path = tmp_path / "m.json"
    _manager().save(
        LinearRegression().fit(X, y_reg), path, feature_names=["p", "q", "r"]
    )
    inputs = json.loads(path.read_text())["metadata"]["inputs"]
    assert inputs == {"feature_names": ["p", "q", "r"]}


def test_loading_a_file_with_declarations():
    model = LinearRegression().fit(X, y_reg)
    loaded = _manager().deserialize(
        _manager().serialize(model, feature_names=["p", "q", "r"], input_example=X[:2])
    )
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_inspect_shows_the_signature():
    pls = PLSRegression(2).fit(SPECTRA, SPECTRA[:, 0])
    report = openmodels.inspect(_manager().serialize(pls, feature_names=WAVENUMBERS))
    assert report.signature["inputs"]["n_features"] == 50
    text = str(report)
    assert "Input: 50 features; 4000.0 ... 1000.0" in text
    assert "Output: regression; predict" in text
    svc = str(openmodels.inspect(_manager().serialize(SVC().fit(X, y_cls))))
    assert "depending on params: predict_proba" in svc


# --- check_input --------------------------------------------------------------------------


def test_matching_data_passes_for_every_kind_of_source(tmp_path):
    model = LogisticRegression().fit(FRAME, y_cls)
    text = _manager().serialize(model)
    path = tmp_path / "m.json"
    path.write_text(text)
    for source in (model, text, path, json.loads(text), openmodels.signature(model)):
        assert openmodels.check_input(source, FRAME) == []


def test_wrong_number_of_features():
    model = LinearRegression().fit(X, y_reg)
    with pytest.raises(
        InputMismatchError, match="X has 2 features, the model expects 3"
    ):
        openmodels.check_input(model, X[:, :2])


def test_one_sample_as_1d():
    problems = openmodels.check_input(
        LinearRegression().fit(X, y_reg), X[0], raise_on_mismatch=False
    )
    assert problems == [
        "X must be 2-D (n_samples, n_features), got shape (3,); for one sample use "
        "X.reshape(1, -1)"
    ]


def test_reordered_columns():
    model = LinearRegression().fit(FRAME, y_reg)
    problems = openmodels.check_input(
        model, FRAME[["b", "a", "c"]], raise_on_mismatch=False
    )
    assert problems == [
        "columns are in a different order from position 0: 'b', the model expects 'a'"
    ]


def test_missing_and_extra_columns():
    model = LinearRegression().fit(FRAME, y_reg)
    problems = openmodels.check_input(
        model, FRAME.rename(columns={"c": "z"}), raise_on_mismatch=False
    )
    assert "missing columns: 'c'" in problems
    assert "unexpected columns: 'z'" in problems


def _spectral_model_text():
    pls = PLSRegression(2).fit(SPECTRA, SPECTRA[:, 0])
    return _manager().serialize(pls, feature_names=WAVENUMBERS)


def _frame(columns):
    return pd.DataFrame(rng.rand(2, len(columns)), columns=columns)


def test_spectrum_on_a_shifted_grid():
    """Same number of points, other wavenumbers: scikit-learn predicts without a word."""
    with pytest.raises(InputMismatchError) as e:
        openmodels.check_input(_spectral_model_text(), _frame(WAVENUMBERS - 100))
    assert e.value.problems == [
        "the axis is shifted by -100: 3900 to 900 (50 points), the model expects 4000 to "
        "1000 (50 points)"
    ]


@pytest.mark.parametrize(
    "columns",
    [
        WAVENUMBERS,
        WAVENUMBERS.astype(str),
        [f"{w:.4f}" for w in WAVENUMBERS],
        WAVENUMBERS + 1e-10,
    ],
    ids=["floats", "str", "other format", "float noise"],
)
def test_the_same_axis_written_differently_passes(columns):
    assert openmodels.check_input(_spectral_model_text(), _frame(columns)) == []


def test_integer_axis_matches_float_names():
    axis = np.arange(900, 1700, 100)  # 8 points
    model = LinearRegression().fit(rng.rand(10, 8), rng.rand(10))
    text = _manager().serialize(model, feature_names=axis.astype(float))
    assert openmodels.check_input(text, _frame(axis)) == []
    assert openmodels.check_input(text, _frame([str(a) for a in axis])) == []


def test_reversed_axis():
    problems = openmodels.check_input(
        _spectral_model_text(), _frame(WAVENUMBERS[::-1]), raise_on_mismatch=False
    )
    assert problems == [
        "the axis is reversed: 1000 to 4000 (50 points), the model expects 4000 to 1000 "
        "(50 points)"
    ]


def test_axis_with_another_range_and_length():
    problems = openmodels.check_input(
        _spectral_model_text(),
        _frame(np.linspace(3900, 900, 64)),
        raise_on_mismatch=False,
    )
    assert problems == [
        "X has 64 features, the model expects 50",
        "the axis is 3900 to 900 (64 points), the model expects 4000 to 1000 (50 points)",
    ]


def test_axis_differing_at_one_point():
    columns = WAVENUMBERS.copy()
    columns[10] += 0.5
    problems = openmodels.check_input(
        _spectral_model_text(), _frame(columns), raise_on_mismatch=False
    )
    assert problems == [
        "the axis differs from position 10: 3388.3, the model expects 3387.8"
    ]


def test_text_names_against_an_axis_are_compared_as_text():
    problems = openmodels.check_input(
        _spectral_model_text(),
        _frame([f"c{i}" for i in range(50)]),
        raise_on_mismatch=False,
    )
    assert problems[0].startswith("missing columns: '4000.0'")


def test_an_array_is_checked_by_shape_only():
    assert openmodels.check_input(_spectral_model_text(), SPECTRA[:2]) == []


def test_declared_axis_matching_fitted_names_numerically_is_accepted():
    frame = _frame(["900", "1000", "1100"])
    model = LinearRegression().fit(frame, rng.rand(2))
    # Same axis as the fitted names, given as numbers: accepted, and not stored again.
    doc = _doc(model, feature_names=[900.0, 1000, 1100])
    assert "inputs" not in doc["metadata"]
    with pytest.raises(SerializationError, match=r"shifted by \+1"):
        _manager().serialize(model, feature_names=[901, 1001, 1101])


def test_text_where_numbers_are_expected():
    model = LinearRegression().fit(FRAME, y_reg)
    text = _manager().serialize(model, input_example=FRAME.head(2))
    problems = openmodels.check_input(
        text, FRAME.assign(b="x"), raise_on_mismatch=False
    )
    # pandas 3 calls a text column "str", older pandas "object".
    assert len(problems) == 1
    assert re.fullmatch(
        r"column 'b' is (object|str), the model expects float64", problems[0]
    )
    arr = openmodels.check_input(
        text, np.array([["x", "y", "z"]], dtype=object), raise_on_mismatch=False
    )
    assert arr == ["X is object, the model expects float64"]


def test_integer_data_for_a_float_model_is_fine():
    model = LinearRegression().fit(X, y_reg)
    text = _manager().serialize(model, input_example=X[:2])
    assert openmodels.check_input(text, np.ones((2, 3), dtype=int)) == []


def test_many_wrong_columns_are_summarised():
    frame = pd.DataFrame(rng.rand(3, 8), columns=list("abcdefgh"))
    model = LinearRegression().fit(frame, rng.rand(3))
    text = _manager().serialize(model, input_example=frame)
    problems = openmodels.check_input(text, frame.astype(str), raise_on_mismatch=False)
    assert len(problems) == 6
    assert problems[-1] == "... and 3 more columns of the wrong type"


def test_input_mismatch_error_is_a_value_error():
    assert issubclass(InputMismatchError, ValueError)
    error = InputMismatchError(["one", "two"])
    assert error.problems == ["one", "two"] and "one; two" in str(error)


def _without_n_features_in(data):
    """A document as scikit-learn < 1.8 writes a SparseCoder: no stored n_features_in_ (a
    property over the dictionary there)."""
    if isinstance(data, dict):
        if data.get("estimator_class") == "SparseCoder":
            data.get("attributes", {}).pop("n_features_in_", None)
            data.get("attributes", {}).pop("n_components_", None)
        for value in data.values():
            _without_n_features_in(value)
    elif isinstance(data, list):
        for value in data:
            _without_n_features_in(value)
    return data


@pytest.mark.parametrize("in_pipeline", [False, True], ids=["alone", "first_step"])
def test_a_sparse_coder_from_before_1_8_takes_its_dictionary_width(in_pipeline):
    from sklearn.decomposition import SparseCoder

    coder = SparseCoder(dictionary=rng.rand(2, 3))
    model = make_pipeline(coder, StandardScaler()) if in_pipeline else coder
    doc = _without_n_features_in(_doc(model.fit(X)))
    signature = openmodels.signature(doc)
    assert signature["fitted"] is True
    assert signature["inputs"]["n_features"] == 3
