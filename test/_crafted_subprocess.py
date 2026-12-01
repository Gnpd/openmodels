"""
Run crafted model files in a child process, so a validation regression that crashes or hangs
the interpreter fails a test instead of taking pytest down. Shared by the tests of
`_tree_validation` and `_state_validation`.

The child loads each file and, if a load succeeds (a regression), calls the model's method on
`X`: exactly what the validation exists to protect. It prints BEGIN before each case and the
outcome after, flushing each line, so if the process dies the last BEGIN names the case that
killed it.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

import numpy as np
import pytest
import scipy.sparse as sp

from openmodels.format_registry import FormatRegistry

# The formats documented as safe for untrusted files (pickle isn't, regardless of these checks).
SAFE_FORMATS = [
    f for f in ("json", "msgpack", "yaml") if f in FormatRegistry._converters
]

# Generous: the child loads a few hundred small files. A regression that makes a method loop
# forever hits this instead of hanging the test run.
SUBPROCESS_TIMEOUT = 120


class Crafted(NamedTuple):
    case: str
    data: dict  # the serialized model, already mutated
    method: str  # called on X if the load wrongly succeeds
    X: Any  # ndarray or scipy sparse matrix


_CHILD = """
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from openmodels import SerializationManager, SklearnSerializer
from openmodels.exceptions import DeserializationError

manifest = json.loads(Path(sys.argv[1]).read_text())
for entry in manifest:
    key = entry["key"]
    print("BEGIN", key, flush=True)
    raw = Path(entry["file"]).read_bytes()
    data = raw if entry["binary"] else raw.decode("utf-8")
    try:
        model = SerializationManager(SklearnSerializer()).deserialize(data, entry["format"])
    except DeserializationError:
        print("REJECTED", key, flush=True)
        continue
    if entry["x"].endswith(".npz"):
        from scipy.sparse import load_npz
        X = load_npz(entry["x"])
    else:
        X = np.load(entry["x"])
    getattr(model, entry["method"])(X)
    print("LOADED", key, flush=True)
"""


def _write(tmp_path: Path, crafted: List[Crafted]) -> List[dict]:
    manifest = []
    for i, item in enumerate(crafted):
        if sp.issparse(item.X):
            x_path = tmp_path / f"X_{i}.npz"
            sp.save_npz(x_path, item.X)
        else:
            x_path = tmp_path / f"X_{i}.npy"
            np.save(x_path, item.X)
        for format_name in SAFE_FORMATS:
            data = FormatRegistry.get_converter(format_name).serialize_to_format(
                item.data
            )
            binary = isinstance(data, bytes)
            path = tmp_path / f"{item.case}.{format_name}"
            path.write_bytes(data if binary else data.encode("utf-8"))
            manifest.append(
                {
                    "key": f"{item.case}[{format_name}]",
                    "file": str(path),
                    "binary": binary,
                    "format": format_name,
                    "method": item.method,
                    "x": str(x_path),
                }
            )
    return manifest


def assert_rejected_in_subprocess(tmp_path: Path, crafted: List[Crafted]) -> None:
    """Every crafted file, on every safe format, is rejected at load by a child process that
    neither crashes nor hangs."""
    manifest = _write(tmp_path, crafted)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    keys = [entry["key"] for entry in manifest]

    try:
        result = subprocess.run(
            [sys.executable, "-c", _CHILD, str(manifest_path)],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT,
            cwd=Path(__file__).resolve().parent.parent,
        )
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, returncode = "", None

    outcomes: Dict[str, str] = {}
    last_begun = None
    for line in stdout.splitlines():
        status, _, key = line.partition(" ")
        if status == "BEGIN":
            last_begun = key
        elif status in ("REJECTED", "LOADED"):
            outcomes[key] = status

    if returncode is None:
        pytest.fail(
            f"Child process hung (> {SUBPROCESS_TIMEOUT}s), last case started: {last_begun}"
        )
    assert returncode == 0, (
        f"Child process died with exit code {returncode} while running {last_begun}.\n"
        f"stderr:\n{stderr[-2000:]}"
    )
    not_rejected = [k for k in keys if outcomes.get(k) != "REJECTED"]
    assert (
        not not_rejected
    ), f"Crafted files loaded instead of being rejected: {not_rejected}"
