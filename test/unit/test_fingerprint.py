"""
Canonical output and the content fingerprint (format 4.2, backlog 2.2).

`metadata.fingerprint` is the SHA-256 of the document's canonical JSON without its volatile
metadata (`created_at`, `dependency_versions`, `producer_version`, the fingerprint itself). It's
the same in every format, written on every save and checked on every load, before any object is
built. `canonical=True` makes the saved bytes themselves reproducible. See docs/format.md,
"Canonical form and fingerprint".
"""

import json
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import openmodels
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import (
    DeserializationError,
    FingerprintError,
    SerializationError,
    UnsupportedFormatError,
)
from openmodels.format_registry import FormatRegistry
from openmodels.integrity import (
    VOLATILE_METADATA_KEYS,
    canonical_json,
    compute_fingerprint,
    fingerprint_problem,
)

FORMATS = [
    f for f in ("json", "yaml", "msgpack", "pickle") if f in FormatRegistry._converters
]
CANONICAL_FORMATS = ["json", "yaml", "msgpack"]

X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
Y = np.array([0, 1, 1, 0])
MODEL = LogisticRegression().fit(X, Y)


def _manager():
    return SerializationManager(SklearnSerializer())


def _doc(format_name="json", **kwargs):
    data = _manager().serialize(MODEL, format_name, **kwargs)
    return FormatRegistry.get_converter(format_name).deserialize_from_format(data)


def _stored(doc):
    return doc["metadata"]["fingerprint"]["value"]


# --- Writing ------------------------------------------------------------------------------


@pytest.mark.parametrize("format_name", FORMATS)
def test_every_save_stores_a_sha256_fingerprint(format_name):
    block = _doc(format_name)["metadata"]["fingerprint"]
    assert block["algorithm"] == "sha256"
    assert len(block["value"]) == 64 and int(block["value"], 16) >= 0


def test_fingerprint_is_the_same_in_every_format():
    values = {f: _stored(_doc(f)) for f in FORMATS}
    assert len(set(values.values())) == 1, values
    assert openmodels.fingerprint(MODEL) == values["json"]


@pytest.mark.parametrize("format_name", FORMATS)
def test_stored_fingerprint_matches_the_loaded_document(format_name):
    """What a reader recomputes, after the format's round trip, is what the writer stored."""
    doc = _doc(format_name)
    assert compute_fingerprint(doc) == _stored(doc)


def test_changing_a_coefficient_changes_the_fingerprint():
    doc = _doc()
    edited = json.loads(json.dumps(doc))
    edited["attributes"]["coef_"][0][0] += 1e-12
    assert compute_fingerprint(edited) != compute_fingerprint(doc)


@pytest.mark.parametrize("key", sorted(VOLATILE_METADATA_KEYS))
def test_volatile_metadata_doesnt_change_the_fingerprint(key):
    doc = _doc()
    edited = json.loads(json.dumps(doc))
    edited["metadata"][key] = "something else"
    assert compute_fingerprint(edited) == compute_fingerprint(doc)


@pytest.mark.parametrize(
    "key", ["openmodels_format_version", "packages", "domain_version", "title"]
)
def test_other_metadata_changes_the_fingerprint(key):
    doc = _doc()
    edited = json.loads(json.dumps(doc))
    edited["metadata"][key] = "something else"
    assert compute_fingerprint(edited) != compute_fingerprint(doc)


def test_user_metadata_is_covered():
    plain = _stored(_doc())
    titled = _stored(_doc(metadata={"title": "pH sensor"}))
    assert plain != titled


def test_user_metadata_cant_set_the_fingerprint():
    """Reserved: refused at save (it used to be overwritten silently)."""
    with pytest.raises(
        SerializationError, match=r"metadata\['fingerprint'\] is reserved"
    ):
        _doc(metadata={"fingerprint": {"algorithm": "sha256", "value": "0" * 64}})


def test_volatile_keys_are_dropped_only_from_root_metadata():
    """A param that happens to be called `created_at` is model content."""
    a = {"params": {"created_at": 1}, "metadata": {"created_at": "t1"}}
    b = {"params": {"created_at": 2}, "metadata": {"created_at": "t2"}}
    assert compute_fingerprint(a) != compute_fingerprint(b)
    assert compute_fingerprint(a) == compute_fingerprint(
        {"params": {"created_at": 1}, "metadata": {"created_at": "t3"}}
    )


def test_computing_doesnt_change_the_document():
    doc = _doc()
    before = json.dumps(doc)
    compute_fingerprint(doc)
    assert json.dumps(doc) == before


# --- Loading ------------------------------------------------------------------------------


@pytest.mark.parametrize("format_name", FORMATS)
def test_unchanged_file_loads(format_name):
    data = _manager().serialize(MODEL, format_name)
    loaded = _manager().deserialize(data, format_name)
    np.testing.assert_array_equal(loaded.predict(X), MODEL.predict(X))


def test_edited_coefficient_is_refused():
    doc = _doc()
    doc["attributes"]["coef_"][0][0] *= -1
    with pytest.raises(FingerprintError, match="doesn't match its fingerprint"):
        _manager().deserialize(json.dumps(doc))


def test_fingerprint_error_is_a_deserialization_error():
    """Code that already catches DeserializationError keeps working."""
    doc = _doc()
    doc["metadata"]["title"] = "edited by hand"
    with pytest.raises(DeserializationError):
        _manager().deserialize(json.dumps(doc))


def test_edited_volatile_metadata_loads():
    doc = _doc()
    doc["metadata"]["created_at"] = "2000-01-01T00:00:00+00:00"
    doc["metadata"]["dependency_versions"] = {"python": "3.0"}
    _manager().deserialize(json.dumps(doc))


def test_file_without_a_fingerprint_loads():
    """Every file written before format 4.2, and files from other tools."""
    doc = _doc()
    del doc["metadata"]["fingerprint"]
    doc["attributes"]["coef_"][0][0] *= -1  # nothing to check it against
    _manager().deserialize(json.dumps(doc))


def test_unknown_algorithm_warns_and_loads():
    doc = _doc()
    doc["metadata"]["fingerprint"] = {"algorithm": "blake3", "value": "abc"}
    with pytest.warns(UserWarning, match="algorithm 'blake3'"):
        _manager().deserialize(json.dumps(doc))


@pytest.mark.parametrize(
    "block",
    [
        "abc",
        None,
        {"algorithm": "sha256"},
        {"value": "abc"},
        {"algorithm": 1, "value": "a"},
    ],
)
def test_malformed_fingerprint_is_refused(block):
    doc = _doc()
    doc["metadata"]["fingerprint"] = block
    with pytest.raises(DeserializationError, match="Malformed metadata.fingerprint"):
        _manager().deserialize(json.dumps(doc))


def _with_metadata(doc, **changes):
    doc["metadata"] = {**doc["metadata"], **changes}
    return doc


@pytest.mark.parametrize(
    "make, problem",
    [
        (lambda: _doc(), None),
        (lambda: {k: v for k, v in _doc().items() if k != "metadata"}, "no stored"),
        (lambda: {**_doc(), "metadata": ["not", "a", "dict"]}, "no stored"),
        (
            lambda: _with_metadata(
                _doc(), fingerprint={"algorithm": "blake3", "value": "abc"}
            ),
            "can't be checked",
        ),
        (lambda: _with_metadata(_doc(), fingerprint="abc"), "Malformed"),
        (lambda: _with_metadata(_doc(), title="edited by hand"), "differs"),
    ],
)
def test_fingerprint_problem_is_strict(make, problem):
    """The strict check (``fingerprint --check``): unlike loading, a file it can't verify
    (no fingerprint, an unknown algorithm) fails; it never raises."""
    result = fingerprint_problem(make())
    if problem is None:
        assert result is None
    else:
        assert problem in result


@pytest.mark.parametrize("format_name", CANONICAL_FORMATS)
def test_one_encoder_for_serialize_and_convert(format_name):
    """`_encode_document` is what serialize(canonical=True) ends with and what convert
    re-encodes with: a read-back document encodes to the same bytes, and isn't changed.
    """
    from openmodels.core import _encode_document

    data = _manager().serialize(MODEL, format_name, canonical=True)
    doc = _doc(format_name)  # not canonical: has created_at
    assert "created_at" in doc["metadata"]
    assert _encode_document(doc, format_name, canonical=True) == data
    assert "created_at" in doc["metadata"]


def test_check_runs_before_any_object_is_built(monkeypatch):
    doc = _doc()
    doc["attributes"]["coef_"][0][0] *= -1
    serializer = SklearnSerializer()

    def must_not_run(data):
        raise AssertionError("deserialize ran before the fingerprint check")

    monkeypatch.setattr(serializer, "deserialize", must_not_run)
    with pytest.raises(FingerprintError):
        SerializationManager(serializer).deserialize(json.dumps(doc))


# --- Canonical output ---------------------------------------------------------------------


def test_canonical_json_has_no_created_at_and_sorted_compact_keys():
    text = _manager().serialize(MODEL, "json", canonical=True)
    doc = json.loads(text)
    assert "created_at" not in doc["metadata"]
    assert "fingerprint" in doc["metadata"]
    assert text == canonical_json(doc)
    assert ": " not in text and ", " not in text


@pytest.mark.parametrize("format_name", CANONICAL_FORMATS)
def test_canonical_output_has_the_same_fingerprint(format_name):
    assert _stored(_doc(format_name, canonical=True)) == _stored(_doc("json"))


@pytest.mark.parametrize("format_name", CANONICAL_FORMATS)
def test_canonical_output_loads(format_name):
    data = _manager().serialize(MODEL, format_name, canonical=True)
    loaded = _manager().deserialize(data, format_name)
    np.testing.assert_array_equal(loaded.predict(X), MODEL.predict(X))


def test_canonical_output_isnt_available_for_pickle():
    with pytest.raises(SerializationError, match="Canonical output isn't available"):
        _manager().serialize(MODEL, "pickle", canonical=True)


def test_canonical_save_writes_identical_files(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _manager().save(MODEL, first, canonical=True)
    _manager().save(MODEL, second, canonical=True)
    assert first.read_bytes() == second.read_bytes()


_SUBPROCESS = textwrap.dedent("""
    import sys, warnings
    warnings.simplefilter("ignore")
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from openmodels import SerializationManager, SklearnSerializer
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    model = LogisticRegression().fit(X, np.array([0, 1, 1, 0]))
    data = SerializationManager(SklearnSerializer()).serialize(
        model, sys.argv[1], canonical=True
    )
    sys.stdout.buffer.write(data if isinstance(data, bytes) else data.encode("utf-8"))
    """)


@pytest.mark.parametrize("format_name", CANONICAL_FORMATS)
def test_canonical_output_is_identical_across_processes(format_name):
    """Separate processes, at different times, write the same bytes."""

    def run():
        return subprocess.run(
            [sys.executable, "-c", _SUBPROCESS, format_name],
            capture_output=True,
            check=True,
        ).stdout

    first = run()
    assert first and first == run()


# --- Canonical JSON rules -----------------------------------------------------------------


def test_canonical_json_sorts_keys_at_every_level():
    assert canonical_json({"b": 1, "a": {"d": 2, "c": [{"f": 3, "e": 4}]}}) == (
        '{"a":{"c":[{"e":4,"f":3}],"d":2},"b":1}'
    )


@pytest.mark.parametrize(
    "value, text",
    [
        (float("nan"), "NaN"),
        (float("inf"), "Infinity"),
        (float("-inf"), "-Infinity"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (1, "1"),
        (0.1, "0.1"),
        (1e-7, "1e-07"),
        (1e16, "1e+16"),
        (2**64 + 1, "18446744073709551617"),
        (True, "true"),
        (None, "null"),
        ("pH é ✓", '"pH é ✓"'),
        ("line\nbreak", '"line\\nbreak"'),
        ((1, 2), "[1,2]"),
    ],
)
def test_canonical_json_values(value, text):
    assert canonical_json(value) == text


def test_int_and_float_of_the_same_value_differ():
    assert compute_fingerprint({"a": 1}) != compute_fingerprint({"a": 1.0})


# --- openmodels.fingerprint() -------------------------------------------------------------


def test_fingerprint_of_a_document_text_bytes_and_path(tmp_path):
    manager = _manager()
    expected = openmodels.fingerprint(MODEL)
    text = manager.serialize(MODEL, "json")
    packed = manager.serialize(MODEL, "msgpack")
    path = tmp_path / "model.msgpack"
    path.write_bytes(packed)
    assert openmodels.fingerprint(json.loads(text)) == expected
    assert openmodels.fingerprint(text) == expected
    assert openmodels.fingerprint(packed, format_name="msgpack") == expected
    assert openmodels.fingerprint(Path(path), format_name="msgpack") == expected


def test_fingerprint_refuses_pickle(tmp_path):
    """Unpickling runs code, so pickle is refused however it's chosen; nothing is unpickled."""
    data = _manager().serialize(MODEL, "pickle")
    path = tmp_path / "model.pkl"
    path.write_bytes(data)
    for args in ((data,), (data, "pickle"), (path,), (str(path),)):
        with pytest.raises(
            UnsupportedFormatError, match="can't be read without running it"
        ):
            openmodels.fingerprint(*args)


def test_fingerprint_of_a_trusted_pickle_unpickled_first():
    data = _manager().serialize(MODEL, "pickle")
    assert openmodels.fingerprint(pickle.loads(data)) == openmodels.fingerprint(MODEL)


def test_fingerprint_of_a_model_with_a_given_serializer():
    serializer = SklearnSerializer(custom_estimators=[])
    assert openmodels.fingerprint(MODEL, serializer=serializer) == (
        openmodels.fingerprint(MODEL)
    )


def test_fingerprint_needs_a_document_dict():
    with pytest.raises(TypeError, match="is a dict"):
        openmodels.fingerprint("[1, 2]")
