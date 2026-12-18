"""
`openmodels.inspect()`: what a model file holds and whether it will load, without loading it
(backlog 1.1).

The hard rule: inspecting never imports a module the file names and never builds an object
from it. The report lists the estimator tree, every class and function the file references
and whether the serializer would accept it, metadata and version differences, the
fingerprint, and the size of each param and attribute.
"""

import builtins
import importlib
import importlib.metadata
import json
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import openmodels
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError, UnsupportedFormatError
from openmodels.integrity import fingerprint_problem
from openmodels.serializers._metadata import OPENMODELS_FORMAT_VERSION

X = np.random.RandomState(0).rand(30, 3)
Y = (X[:, 0] > 0.5).astype(int)


class Doubler(TransformerMixin, BaseEstimator):
    """A custom estimator from this test module (package "test")."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return 2 * X


# Another package's class with scikit-learn's name, like chemotools' PLSRegression.
ShadowScaler = type("StandardScaler", (StandardScaler,), {"__module__": __name__})


def _doc(model, serializer=None, **kwargs):
    manager = SerializationManager(serializer or SklearnSerializer())
    return json.loads(manager.serialize(model, "json", **kwargs))


PIPE = make_pipeline(
    FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=200)
).fit(X, Y)


# --- Nothing imported, nothing built ------------------------------------------------------

EVIL = "openmodels_inspect_evil_pkg"


def _evil_doc():
    """A file naming a package that doesn't exist, as a class and as functions."""
    doc = _doc(PIPE)
    steps = doc["params"]["steps"]
    steps[0][1]["params"]["func"] = {"module": f"{EVIL}.payload", "name": "run"}
    steps[1][1]["estimator_package"] = EVIL
    steps[1][1]["estimator_class"] = "Backdoor"
    steps[0][1]["params"]["inverse_func"] = {"numpy_function": "run", "module": EVIL}
    del doc["metadata"]["fingerprint"]
    return doc


@pytest.fixture
def import_calls(monkeypatch):
    calls = []
    real_import, real_import_module = builtins.__import__, importlib.import_module

    def spy_import(name, *args, **kwargs):
        calls.append(name)
        return real_import(name, *args, **kwargs)

    def spy_import_module(name, *args, **kwargs):
        calls.append(name)
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", spy_import)
    monkeypatch.setattr(importlib, "import_module", spy_import_module)
    return calls


def test_inspecting_a_document_imports_nothing(import_calls):
    doc = _evil_doc()
    serializer = SklearnSerializer(trusted_function_modules=[EVIL])
    # The plugin lookup's own first-use imports (Python 3.15 loads zipfile lazily for it),
    # done before the snapshot so they don't count as inspect's.
    importlib.metadata.entry_points(group="openmodels.estimators")
    before = set(sys.modules)
    import_calls.clear()  # building the doc and the serializer above may import
    report = openmodels.inspect(doc, serializer=serializer)
    # Looking up estimator plugins reads package metadata, and the standard library's
    # entry_points() imports inside functions (`importlib.metadata`; `zipfile` on Python
    # 3.15). Importing an already imported module is a lookup that runs no code, so only a
    # call naming anything else counts: e.g. an attempt at the package the file names, which
    # doesn't exist, so it wouldn't show up in sys.modules either.
    assert [name for name in import_calls if name not in before] == []
    assert set(sys.modules) == before
    assert not report.ok


@pytest.mark.parametrize("format_name", ["json", "yaml", "msgpack"])
def test_inspecting_serialized_data_never_imports_what_the_file_names(
    format_name, import_calls
):
    """Reading YAML or msgpack may import that library; nothing the file names."""
    from openmodels.format_registry import FormatRegistry

    data = FormatRegistry.get_converter(format_name).serialize_to_format(_evil_doc())
    serializer = SklearnSerializer(trusted_function_modules=[EVIL])
    import_calls.clear()
    openmodels.inspect(data, format_name=format_name, serializer=serializer)
    assert not [name for name in import_calls if EVIL in name]
    assert not [name for name in sys.modules if EVIL in name]


def test_trusted_module_not_imported_is_unchecked():
    doc = _evil_doc()
    report = openmodels.inspect(
        doc, serializer=SklearnSerializer(trusted_function_modules=[EVIL])
    )
    (func,) = [
        f for f in report.functions if f["name"] == "run" and "payload" in f["module"]
    ]
    assert func["status"] == "unchecked"
    assert any("trusted but not imported" in w for w in report.warnings)


def test_untrusted_function_module_is_refused():
    report = openmodels.inspect(_evil_doc())
    statuses = {f["module"]: f["status"] for f in report.functions}
    assert statuses[f"{EVIL}.payload"] == "refused"
    assert statuses[EVIL] == "refused"  # the numpy_function reference


@pytest.mark.parametrize("first", ["x", 0, 1.5, True, None])
def test_a_function_after_any_first_element_is_checked(first):
    """A list starting with a number isn't taken for an array's values unless all of it
    is: `[0, os.system]` used to report ok=True with no functions while load refused it.
    """
    model = FunctionTransformer(np.log1p, kw_args={"a": [first, np.expm1]}).fit(X)
    doc = _doc(model)
    del doc["metadata"]["fingerprint"]
    doc["params"]["kw_args"]["a"][1] = {"module": "os", "name": "system"}
    report = openmodels.inspect(doc)
    assert not report.ok
    assert [f["name"] for f in report.functions if f["status"] == "refused"] == [
        "system"
    ]
    with pytest.raises(DeserializationError, match="os.system"):
        SerializationManager(SklearnSerializer()).deserialize(json.dumps(doc))


@pytest.mark.parametrize(
    "value, is_array",
    [
        ([1.0, 2, True], True),
        ([[1, 2], [3]], True),
        ([[[1, 2]], [[3, 4]]], True),
        ((1, 2), True),
        ([0, {"module": "os", "name": "system"}], False),
        ([[1, 2], [{"estimator_class": "C"}]], False),
        ([[2], None], False),
        ([1, None], False),
        ([1, "a"], False),
        (["a", {}], False),
        ([], False),
        ([[], []], False),
        (1.5, False),
    ],
)
def test_is_data_array_checks_every_element(value, is_array):
    from openmodels._documents import is_data_array

    assert is_data_array(value) is is_array


def test_nothing_is_built(monkeypatch):
    doc = _doc(PIPE)

    def refuse(*args, **kwargs):
        raise AssertionError("inspect built an estimator")

    monkeypatch.setattr(StandardScaler, "__init__", refuse)
    monkeypatch.setattr(SklearnSerializer, "deserialize", refuse)
    monkeypatch.setattr(SklearnSerializer, "_deserialize_core", refuse)
    report = openmodels.inspect(doc)
    assert report.ok


# --- Classes ------------------------------------------------------------------------------


def test_unregistered_custom_estimator_is_reported():
    model = Doubler().fit(X)
    doc = _doc(model, SklearnSerializer(custom_estimators=[("Doubler", Doubler)]))
    report = openmodels.inspect(doc)
    assert not report.ok
    (row,) = report.unresolvable
    assert row["estimator_class"] == "Doubler"
    assert "test.Doubler is not registered" in row["problem"]
    registered = SklearnSerializer(custom_estimators=[("Doubler", Doubler)])
    assert openmodels.inspect(doc, serializer=registered).ok


def test_class_from_another_scikit_learn_is_reported():
    doc = _doc(LogisticRegression().fit(X, Y))
    doc["estimator_class"] = "_TemperatureScaling2"
    report = openmodels.inspect(doc)
    assert "isn't available in the installed scikit-learn" in report.problems[0]


def test_ambiguous_name_in_a_file_without_packages_is_a_warning():
    """Hub H0.2: chemotools 0.5.0's PLSRegression shadows scikit-learn's in format-3 files."""
    doc = _doc(StandardScaler().fit(X))
    # As a format-3 file: no estimator_package, no fingerprint.
    del doc["estimator_package"], doc["metadata"]["fingerprint"]
    doc["metadata"]["openmodels_format_version"] = 3
    shadowing = SklearnSerializer(custom_estimators=[("StandardScaler", ShadowScaler)])
    report = openmodels.inspect(doc, serializer=shadowing)
    assert report.tree["ambiguous"] is True
    assert report.tree["resolved_package"] == "test"
    assert any("doesn't record its package" in w for w in report.warnings)
    assert report.ok  # it loads; whether it's the right class is the warning's point
    assert openmodels.inspect(doc).tree["ambiguous"] is False


def test_classes_are_listed_once_with_counts():
    forest = RandomForestRegressor(n_estimators=5, max_depth=2, random_state=0)
    report = openmodels.inspect(_doc(forest.fit(X, X[:, 0])))
    counts = {r["estimator_class"]: r["count"] for r in report.classes}
    assert counts == {"RandomForestRegressor": 1, "DecisionTreeRegressor": 6}


# --- Tree ---------------------------------------------------------------------------------


def test_tree_has_pipeline_steps_by_name():
    report = openmodels.inspect(_doc(PIPE))
    assert report.tree["estimator_class"] == "Pipeline"
    steps = [
        (c["role"], c["name"], c["estimator_class"]) for c in report.tree["children"]
    ]
    assert steps == [
        ("steps", "functiontransformer", "FunctionTransformer"),
        ("steps", "standardscaler", "StandardScaler"),
        ("steps", "logisticregression", "LogisticRegression"),
    ]
    assert report.tree["children"][2]["path"] == "$.params.steps[2][1]"
    assert report.tree["children"][2]["fitted"] is True
    assert report.tree["children"][2]["params"]["max_iter"] == 200


def test_printed_tree_collapses_repeated_children():
    forest = RandomForestRegressor(n_estimators=20, max_depth=2, random_state=0)
    text = str(openmodels.inspect(_doc(forest.fit(X, X[:, 0]))))
    assert "estimators_: 20 x DecisionTreeRegressor (sklearn) fitted" in text
    assert text.count("DecisionTreeRegressor") <= 4
    text.encode("ascii")  # prints on any console


def test_element_counts():
    doc = {
        "estimator_class": "X",
        "params": {},
        "attributes": {
            "flat": [1.0, 2.0, 3.0],
            "rows": [[1, 2], [3, 4, 5]],
            "cube": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
            "record": {"a": [1, 2], "b": 3},
        },
    }
    report = openmodels.inspect(doc)
    counts = {s["name"]: s["elements"] for s in report.sizes}
    assert counts == {"flat": 3, "rows": 5, "cube": 8, "record": 3}


def test_element_counts_with_rows_of_different_kinds():
    """A list starting with a row can hold elements without a length after it: they are
    counted on their own instead of failing."""
    doc = {
        "estimator_class": "X",
        "params": {},
        "attributes": {
            "null_row": [[2], None],
            "number_row": [[1, 2], 3, [4]],
        },
    }
    report = openmodels.inspect(doc)
    counts = {s["name"]: s["elements"] for s in report.sizes}
    assert counts == {"null_row": 2, "number_row": 4}


def test_one_hot_encoder_with_infrequent_categories():
    """`_infrequent_indices` is ``[[...], None]`` when a column has no infrequent category."""
    from sklearn.preprocessing import OneHotEncoder

    data = np.array(
        [["a", "x"]] * 5 + [["b", "x"]] * 5 + [["c", "y"]] * 5 + [["d", "x"]]
    )
    encoder = OneHotEncoder(min_frequency=2).fit(data)
    assert encoder._infrequent_indices[1] is None
    report = openmodels.inspect(_doc(encoder))
    assert report.ok, report.problems
    (indices,) = [s for s in report.sizes if s["name"] == "_infrequent_indices"]
    assert indices["elements"] == 2


def test_estimator_after_a_null_is_still_found():
    """Lists starting with a number are skipped as data; one starting with null isn't."""
    inner = _doc(StandardScaler().fit(X))
    del inner["metadata"]
    doc = {"estimator_class": "X", "params": {"pair": [None, inner]}}
    report = openmodels.inspect(doc)
    assert [c["estimator_class"] for c in report.tree["children"]] == ["StandardScaler"]


def test_unfitted_model():
    report = openmodels.inspect(_doc(LogisticRegression(C=3.0)))
    assert report.tree["fitted"] is False and report.ok
    assert report.tree["params"]["C"] == 3.0


def test_not_a_model_document():
    report = openmodels.inspect({"hello": "world"})
    assert not report.ok and report.tree is None
    assert "Not an openmodels model document" in report.problems[0]


# --- Metadata, versions, fingerprint ------------------------------------------------------


def test_metadata_and_versions():
    doc = _doc(PIPE, metadata={"title": "demo"})
    report = openmodels.inspect(doc)
    assert report.metadata["title"] == "demo"
    assert report.format["version"] == OPENMODELS_FORMAT_VERSION
    assert report.format["newer"] is False
    (sklearn_row,) = [v for v in report.versions if v["package"] == "sklearn"]
    assert sklearn_row["matches"] is True and report.warnings == []


def test_version_differences_are_returned_not_warned(recwarn):
    doc = _doc(PIPE)
    doc["metadata"]["packages"]["sklearn"] = "0.0.1"
    doc["metadata"]["openmodels_format_version"] = 99
    del doc["metadata"]["fingerprint"]
    report = openmodels.inspect(doc)
    (row,) = [v for v in report.versions if v["package"] == "sklearn"]
    assert row["matches"] is False and row["recorded"] == "0.0.1"
    assert report.format["newer"] is True
    assert any("Saved with sklearn 0.0.1" in w for w in report.warnings)
    assert any("newer than this openmodels" in w for w in report.warnings)
    assert not [w for w in recwarn if "Version mismatch" in str(w.message)]


def test_fingerprint_is_checked():
    doc = _doc(PIPE)
    report = openmodels.inspect(doc)
    assert report.fingerprint["matches"] is True
    assert report.fingerprint["stored"] == doc["metadata"]["fingerprint"]["value"]
    doc["params"]["steps"][2][1]["attributes"]["coef_"][0][0] += 1
    report = openmodels.inspect(doc)
    assert report.fingerprint["matches"] is False
    assert any("stored fingerprint" in p for p in report.problems)


@pytest.mark.parametrize(
    "stored",
    ["abc", {"algorithm": "sha256"}, {"algorithm": "sha256", "value": 5}, ["x"]],
)
def test_malformed_fingerprint_is_a_problem(stored):
    """Loading refuses a malformed fingerprint, so inspect mustn't call the file fine."""
    doc = _doc(PIPE)
    doc["metadata"]["fingerprint"] = stored
    report = openmodels.inspect(doc)
    assert not report.ok
    assert any("Malformed metadata.fingerprint" in p for p in report.problems)
    assert report.fingerprint["matches"] is False
    assert report.fingerprint["stored"] is None
    assert "(malformed)" in str(report)
    assert "Malformed metadata.fingerprint" in fingerprint_problem(doc)


def test_fingerprint_key_before_4_2_is_user_metadata():
    doc = _doc(PIPE)
    doc["metadata"]["openmodels_format_version"] = 4.1
    doc["metadata"]["fingerprint"] = "abc"
    report = openmodels.inspect(doc)
    assert report.ok, report.problems
    assert report.fingerprint["matches"] is None


def test_unknown_fingerprint_algorithm_is_a_warning():
    doc = _doc(PIPE)
    doc["metadata"]["fingerprint"] = {"algorithm": "sha512", "value": "00ff"}
    report = openmodels.inspect(doc)
    assert report.ok, report.problems
    assert report.fingerprint["matches"] is None
    assert report.fingerprint["stored"] == "00ff"
    assert any("'sha512'" in w for w in report.warnings)
    assert "(not checked)" in str(report)


def test_file_without_a_fingerprint():
    doc = _doc(PIPE)
    del doc["metadata"]["fingerprint"]
    report = openmodels.inspect(doc)
    assert report.fingerprint["matches"] is None and report.ok
    assert report.fingerprint["computed"] == openmodels.fingerprint(PIPE)
    assert "(not stored)" in str(report)


# --- Sizes --------------------------------------------------------------------------------


def test_sizes_per_attribute():
    report = openmodels.inspect(_doc(PIPE))
    (coef,) = [s for s in report.sizes if s["name"] == "coef_"]
    assert coef["owner"] == "LogisticRegression" and coef["kind"] == "attribute"
    assert coef["dtype"] == "float64" and coef["type"] == "ndarray"
    assert coef["elements"] == 3
    assert 0 < coef["bytes"] < report.total_bytes
    (steps,) = [s for s in report.sizes if s["name"] == "steps"]
    assert steps["elements"] is None and steps["bytes"] is None  # holds estimators
    assert report.sizes == sorted(report.sizes, key=lambda s: -(s["bytes"] or 0))
    assert not [s for s in report.sizes if s["name"] == "func"]  # a name, not data


# --- Inputs and formats -------------------------------------------------------------------


@pytest.mark.parametrize("format_name", ["json", "yaml", "msgpack"])
def test_every_format_detected_or_given(format_name, tmp_path):
    manager = SerializationManager(SklearnSerializer())
    data = manager.serialize(PIPE, format_name)
    for report in (
        openmodels.inspect(data),
        openmodels.inspect(data, format_name=format_name),
    ):
        assert report.ok and report.format["name"] == format_name
    suffix = {"json": ".json", "yaml": ".yaml", "msgpack": ".msgpack"}[format_name]
    path = tmp_path / f"model{suffix}"
    manager.save(PIPE, path, format_name=format_name)
    assert openmodels.inspect(path).format["name"] == format_name
    assert openmodels.inspect(str(path)).format["name"] == format_name


def test_pickle_is_refused():
    data = SerializationManager(SklearnSerializer()).serialize(PIPE, "pickle")
    with pytest.raises(
        UnsupportedFormatError, match="can't be read without running it"
    ):
        openmodels.inspect(data)
    with pytest.raises(UnsupportedFormatError):
        openmodels.inspect(data, format_name="pickle")


def test_wrong_input_type():
    with pytest.raises(TypeError, match="Expected a model document"):
        openmodels.inspect(42)


def test_report_is_plain_data_and_prints():
    report = openmodels.inspect(_doc(PIPE))
    json.dumps(report.to_dict())
    text = str(report)
    assert text.startswith(f"openmodels model, format {OPENMODELS_FORMAT_VERSION}")
    assert "Functions: numpy.log1p (allowed)" in text
    assert "Problems: none found" in text
    assert repr(report) == "<InspectReport Pipeline ok=True>"
