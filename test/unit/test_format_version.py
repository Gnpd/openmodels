"""
The wire-format version (`metadata.openmodels_format_version`): a number readers compare. Files
are written at 4.2; a reader warns on any newer version, minor or major, and on one that isn't
a number, but never on its own or an older one. See docs/format.md, "Format versions".
"""

import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import openmodels
from openmodels import SerializationManager, SklearnSerializer
from openmodels.format_registry import FormatRegistry
from openmodels.serializers import _metadata
from openmodels.serializers.sklearn import sklearn_serializer

FORMATS = [
    f for f in ("json", "pickle", "msgpack", "yaml") if f in FormatRegistry._converters
]

X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
Y = np.array([0, 1, 1, 0])
MODEL = LogisticRegression().fit(X, Y)


def _file(version) -> dict:
    d = SklearnSerializer().serialize(MODEL)
    d["metadata"]["openmodels_format_version"] = version
    return d


def _format_warnings(d: dict, format_name: str = "json") -> list:
    manager = SerializationManager(SklearnSerializer())
    data = FormatRegistry.get_converter(format_name).serialize_to_format(d)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = manager.deserialize(data, format_name)
    np.testing.assert_array_equal(loaded.predict(X), MODEL.predict(X))
    return [str(w.message) for w in caught if "wire-format version" in str(w.message)]


def test_current_version_is_4_2():
    assert sklearn_serializer.OPENMODELS_FORMAT_VERSION == 4.2


@pytest.mark.parametrize("format_name", FORMATS)
def test_written_version_is_a_number_on_every_format(format_name):
    """Never the string "4.2": released readers compare it with `>`."""
    manager = SerializationManager(SklearnSerializer())
    converter = FormatRegistry.get_converter(format_name)
    d = converter.deserialize_from_format(manager.serialize(MODEL, format_name))
    version = d["metadata"]["openmodels_format_version"]
    assert type(version) is float and version == 4.2


@pytest.mark.parametrize("format_name", FORMATS)
@pytest.mark.parametrize("version", [4.2, 4.1, 4, 3, 2])
def test_current_or_older_version_loads_without_a_format_warning(version, format_name):
    assert _format_warnings(_file(version), format_name) == []


@pytest.mark.parametrize("version", [4.3, 4.9, 5, 5.1])
def test_newer_version_warns(version):
    (message,) = _format_warnings(_file(version))
    assert f"version {version}," in message and "newer" in message


@pytest.mark.parametrize("reader", [4, 4.1])
def test_older_reader_warns_on_a_4_2_file(monkeypatch, reader):
    """What openmodels 0.2.3/0.2.4 (format 4) and 0.3.0 (4.1) do with the files 0.4.0 writes."""
    d = SklearnSerializer().serialize(MODEL)
    # Patched where the check reads it; sklearn_serializer only re-exports the value.
    monkeypatch.setattr(_metadata, "OPENMODELS_FORMAT_VERSION", reader)
    (message,) = _format_warnings(d)
    assert "version 4.2," in message and f"understands ({reader})" in message


@pytest.mark.parametrize("version", ["4.2", "5", True, [4, 2], {"major": 4}])
def test_version_that_isnt_a_number_warns_instead_of_failing(version):
    (message,) = _format_warnings(_file(version))
    assert "unrecognised" in message and repr(version) in message


# --- Keys openmodels owns only since 4.2 ----------------------------------------------------
# Before 4.2, save(metadata=...) merged user keys into the same object, and nothing reserved
# these names: in a 4.1 file they're the user's own, never checked, verified or used.

USER_VALUES = {
    "fingerprint": "my-hash",
    "verification": "checked by QA",
    "inputs": {"feature_names": ["user", "names"]},
}


def _with_user_key(key, version) -> dict:
    d = _file(version)
    for owned in _metadata.KEYS_SINCE_4_2:
        d["metadata"].pop(owned, None)
    d["metadata"][key] = USER_VALUES[key]
    return d


def _load(d: dict):
    data = FormatRegistry.get_converter("json").serialize_to_format(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SerializationManager(SklearnSerializer()).deserialize(data, "json")


@pytest.mark.parametrize("key", sorted(USER_VALUES))
@pytest.mark.parametrize("version", [4.1, 4, 3])
def test_keys_before_4_2_are_user_metadata(key, version):
    loaded = _load(_with_user_key(key, version))
    np.testing.assert_array_equal(loaded.predict(X), MODEL.predict(X))


@pytest.mark.parametrize(
    "key, error",
    [
        ("fingerprint", "Malformed metadata.fingerprint"),
        ("verification", "metadata.verification is malformed"),
    ],
)
def test_the_same_keys_in_a_4_2_file_are_openmodels_own(key, error):
    with pytest.raises(Exception, match=error):
        _load(_with_user_key(key, 4.2))


def test_declared_inputs_count_only_from_4_2():
    names = USER_VALUES["inputs"]["feature_names"]
    assert (
        openmodels.signature(_with_user_key("inputs", 4.2))["inputs"]["feature_names"]
        == names
    )
    inputs = openmodels.signature(_with_user_key("inputs", 4.1))["inputs"]
    assert "feature_names" not in inputs and inputs["n_features"] == 2


# Shaped like openmodels' own, so only the version tells them apart.
WELL_FORMED = {
    "fingerprint": {"algorithm": "sha256", "value": "0" * 64},
    "verification": {"inputs": X[:2].tolist(), "outputs": {"predict": [[1], [1]]}},
}


@pytest.mark.parametrize("key", sorted(WELL_FORMED))
def test_inspect_reports_them_only_from_4_2(monkeypatch, key):
    monkeypatch.setitem(USER_VALUES, key, WELL_FORMED[key])
    report = openmodels.inspect(_with_user_key(key, 4.1)).to_dict()
    assert report["fingerprint"]["stored"] is None
    assert report["verification"] is None
    assert report["metadata"][key] == WELL_FORMED[key]  # still shown as metadata
    assert report["problems"] == []
    newer = openmodels.inspect(_with_user_key(key, 4.2)).to_dict()
    assert newer["fingerprint"]["stored"] is not None or newer["verification"]


def test_a_real_4_2_file_is_still_checked():
    manager = SerializationManager(SklearnSerializer())
    doc = json.loads(manager.serialize(MODEL, "json", verify=X))
    assert doc["metadata"]["openmodels_format_version"] == 4.2
    doc["metadata"]["verification"]["outputs"]["predict"][0] = [9]
    with pytest.raises(Exception, match="fingerprint"):
        manager.deserialize(json.dumps(doc), "json")
