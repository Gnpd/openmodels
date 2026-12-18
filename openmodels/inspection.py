"""
`openmodels.inspect()`: what a model file holds and whether it will load, without loading it.

The report is a walk over the document's dicts and lists. It never imports a module the file
names and never builds an object from it: class names are looked up in the serializer's
registry, and function references in modules that are already imported. Everything this
module needs is imported at module level, so calling `inspect` imports nothing of its own
either (reading YAML or msgpack imports those libraries, once).
"""

import hashlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ._documents import is_data_array as _is_data_array
from ._documents import is_node as _is_node
from ._documents import read_document
from .contract import _from_document as _signature_from_document
from .exceptions import DeserializationError
from .integrity import (
    FINGERPRINT_ALGORITHM,
    _stored_fingerprint,
    canonical_json,
    content_bytes,
)
from .serializers import SklearnSerializer
from .serializers._metadata import (
    OPENMODELS_FORMAT_VERSION,
    openmodels_metadata,
    resolve_package_version,
)

#: Children of one node sharing a role and a class are shown as one line beyond this many
#: (a forest's 100 trees). `to_dict()` always lists every node.
_COLLAPSE_AFTER = 3


def _is_function_reference(value: Dict[str, Any]) -> bool:
    return set(value) == {"module", "name"} and all(
        isinstance(v, str) for v in value.values()
    )


def _is_numpy_function(value: Dict[str, Any]) -> bool:
    return "numpy_function" in value and set(value) <= {"numpy_function", "module"}


def _scalar_count(value: Any) -> int:
    """Numbers, strings, booleans and nulls in a value: an array's element count. A list
    whose first element isn't a list or dict counts by its length, so a large array costs
    one step per row, not per element. Rows (a 2-D array, a tree's node records: the first
    element a flat list) are counted in C; if a later element has no length, such as the
    null in `OneHotEncoder._infrequent_indices` ``[[2], None]``, the list is counted element
    by element instead. Rows aren't checked further: a later row nested deeper, or a record
    among them, counts by its length.
    """
    if isinstance(value, dict):
        return sum(_scalar_count(v) for v in value.values())
    if isinstance(value, list):
        if not value or not isinstance(value[0], (list, dict)):
            return len(value)
        first = value[0]
        if isinstance(first, list) and (
            not first or not isinstance(first[0], (list, dict))
        ):
            try:
                return sum(map(len, value))
            except TypeError:
                pass
        return sum(_scalar_count(v) for v in value)
    return 1


def _encoded_bytes(value: Any) -> int:
    return len(canonical_json(value).encode("utf-8", "surrogatepass"))


class InspectReport:
    """What `openmodels.inspect` found. Print it for a summary; `to_dict()` for all of it.

    Attributes
    ----------
    format : dict
        ``name`` (the format read, None for a dict), ``version`` (the file's
        ``openmodels_format_version``), ``supported`` (this openmodels' version) and ``newer``.
    metadata : dict
        The file's ``metadata`` block, as stored.
    verification : dict or None
        The file's verification rows, summarised: ``rows``, ``methods`` and ``rtol``; None
        if it has none. Not run: running them builds the model (`openmodels.verify`).
    signature : dict or None
        What the model takes and returns, as `openmodels.signature` derives it; None if the
        document isn't a model.
    fingerprint : dict
        ``stored`` and ``computed`` values and whether they ``match``: None without a stored
        one, or with one in an algorithm this openmodels can't compute (then a warning says
        so); False, with ``stored`` None, for a malformed one.
    versions : list of dict
        One per package the file records: ``package``, ``recorded``, ``installed``
        (``"unknown"`` if not found) and ``matches``.
    tree : dict
        The root estimator node; each node has ``path``, ``estimator_class``,
        ``estimator_package`` (as recorded), ``resolved_package``, ``problem``, ``ambiguous``,
        ``plugin`` (the installed estimator plugin that provides the class on load, not
        imported by `inspect`; None otherwise),
        ``role`` (the param or attribute holding it), ``name`` (a pipeline step's name),
        ``fitted``, ``params`` (scalar params only) and ``children``.
    classes : list of dict
        Every class referenced, once per (recorded package, class name): ``count`` plus the
        node fields above.
    functions : list of dict
        Every function referenced: ``path``, ``module``, ``name``, ``status`` (``"allowed"``,
        ``"refused"`` or ``"unchecked"``) and ``reason``.
    sizes : list of dict
        One per param or attribute holding data: ``path``, ``owner`` (the estimator class
        holding it), ``kind`` (``"param"`` or ``"attribute"``), ``name``, ``type``,
        ``dtype``, ``elements`` (None when it holds estimators) and ``bytes`` (its canonical
        JSON size), largest first. Both are None for one that holds estimators: those
        estimators' own entries measure it.
    total_bytes : int
        Canonical JSON size of the document without its volatile metadata (what the
        fingerprint hashes).
    problems : list of str
        Why loading would fail: unresolvable classes, refused functions, a fingerprint
        mismatch or a malformed fingerprint, or a document that isn't a model. Empty if none is known.
    warnings : list of str
        What loads but deserves a look: a class name more than one registered package
        provides in a file that doesn't record the package (format 3 or older), a format
        newer than this openmodels, package versions that differ from the installed ones,
        and functions that can't be checked without importing.
    """

    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data
        for key, value in data.items():
            setattr(self, key, value)

    @property
    def ok(self) -> bool:
        """Whether nothing found would stop the file from loading. Loading can still fail on
        what only building the objects checks (e.g. invalid tree nodes)."""
        return not self._data["problems"]

    @property
    def unresolvable(self) -> List[Dict[str, Any]]:
        """Classes and functions the serializer would refuse: the equivalent of skops'
        ``get_untrusted_types``."""
        return [c for c in self._data["classes"] if c["problem"]] + [
            f for f in self._data["functions"] if f["status"] == "refused"
        ]

    def to_dict(self) -> Dict[str, Any]:
        """The whole report as plain data (JSON-compatible)."""
        return self._data

    def __repr__(self) -> str:
        root = self._data["tree"]
        name = root["estimator_class"] if root else "?"
        return f"<InspectReport {name} ok={self.ok}>"

    def __str__(self) -> str:
        d = self._data
        lines: List[str] = []
        fmt = d["format"]
        fp = d["fingerprint"]
        head = f"openmodels model, format {fmt['version']}"
        if fmt["name"]:
            head += f" ({fmt['name']})"
        if fmt["newer"]:
            head += f", newer than this openmodels ({fmt['supported']})"
        if fp["computed"]:
            if fp["matches"] is None:
                state = "not checked" if fp["stored"] is not None else "not stored"
            elif fp["matches"]:
                state = "matches"
            else:
                state = "DOESN'T MATCH" if fp["stored"] is not None else "malformed"
            head += f"; fingerprint {fp['computed'][:12]} ({state})"
        lines.append(head)
        if d["tree"]:
            lines.extend(_tree_lines(d["tree"], "", True, True))
        lines.extend(_signature_lines(d["signature"]))
        if d["verification"]:
            v = d["verification"]
            lines.append(
                f"Verification: {v['rows']} rows; {', '.join(v['methods'])} "
                "(not run here: openmodels.verify)"
            )
        lines.extend(_package_lines(d))
        if d["functions"]:
            lines.append(
                "Functions: "
                + ", ".join(
                    f"{f['module']}.{f['name']} ({f['status']})" for f in d["functions"]
                )
            )
        # Largest data, grouped by (class, attribute): a forest's 100 `tree_` are one entry.
        grouped: Dict[Tuple[str, str], List[int]] = {}
        for s in d["sizes"]:
            if s["elements"] is not None:
                grouped.setdefault((s["owner"], s["name"]), []).append(s["bytes"])
        top = sorted(grouped.items(), key=lambda kv: -sum(kv[1]))[:5]
        if top:
            lines.append(
                f"Size: {_human_bytes(d['total_bytes'])}; largest: "
                + ", ".join(
                    (f"{len(b)} x " if len(b) > 1 else "")
                    + f"{owner}.{name} {_human_bytes(sum(b))}"
                    for (owner, name), b in top
                )
            )
        if d["warnings"]:
            lines.append("Warnings:")
            lines.extend(f"  - {w}" for w in d["warnings"])
        if d["problems"]:
            lines.append("Problems:")
            lines.extend(f"  - {p}" for p in d["problems"])
        else:
            lines.append("Problems: none found")
        return "\n".join(lines)


def _verification_summary(block: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(block, dict):
        return None
    inputs, outputs = block.get("inputs"), block.get("outputs")
    rows = None
    if isinstance(inputs, dict) and isinstance(inputs.get("values"), list):
        values = inputs["values"]
        # A DataFrame is stored by column.
        rows = len(values[0]) if "columns" in inputs and values else len(values)
    return {
        "rows": rows,
        "methods": sorted(outputs) if isinstance(outputs, dict) else [],
        "rtol": block.get("rtol"),
    }


def _signature_lines(signature: Any) -> List[str]:
    if not isinstance(signature, dict):
        return []
    lines = []
    inputs, outputs = signature.get("inputs"), signature.get("outputs")
    if isinstance(inputs, dict) and inputs:
        parts = []
        if "n_features" in inputs:
            parts.append(f"{inputs['n_features']} features")
        names = inputs.get("feature_names")
        if isinstance(names, list) and names:
            parts.append(
                f"{names[0]} ... {names[-1]}"
                if len(names) > 3
                else ", ".join(str(n) for n in names)
            )
        if isinstance(inputs.get("dtype"), str):
            parts.append(inputs["dtype"])
        elif isinstance(inputs.get("dtypes"), list):
            parts.append(f"{len(set(map(str, inputs['dtypes'])))} dtypes")
        lines.append("Input: " + "; ".join(parts))
    if isinstance(outputs, dict) and outputs:
        parts = []
        if "task" in outputs:
            parts.append(str(outputs["task"]))
        classes = outputs.get("classes")
        if isinstance(classes, list):
            shown = ", ".join(map(str, classes[:5])) + (
                ", ..." if len(classes) > 5 else ""
            )
            parts.append(f"classes {shown}")
        if isinstance(outputs.get("methods"), list):
            parts.append(", ".join(map(str, outputs["methods"])))
        if isinstance(outputs.get("conditional_methods"), list):
            parts.append(
                "depending on params: "
                + ", ".join(map(str, outputs["conditional_methods"]))
            )
        lines.append("Output: " + "; ".join(parts))
    return lines


def _human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def _package_lines(d: Dict[str, Any]) -> List[str]:
    """The "Packages:" line (recorded versions, and installed ones that differ) and the
    "Plugins:" line (installed estimator plugins the file will use)."""
    lines = []
    if d["versions"]:
        parts = []
        for v in d["versions"]:
            text = f"{v['package']} {v['recorded']}"
            if v["matches"] is False:
                text += f" (installed {v['installed']})"
            parts.append(text)
        lines.append("Packages: " + ", ".join(parts))
    plugins = sorted({c["plugin"] for c in d["classes"] if c.get("plugin")})
    if plugins:
        lines.append(
            "Plugins: " + ", ".join(plugins) + " (installed; imported on load)"
        )
    return lines


def _node_label(node: Dict[str, Any]) -> str:
    package = node["estimator_package"] or node["resolved_package"] or "?"
    text = f"{node['estimator_class']} ({package})"
    if node["fitted"]:
        text += " fitted"
    if node["ambiguous"]:
        text += f" [ambiguous: resolves to {node['resolved_package']}]"
    if node["problem"]:
        text += " [CAN'T LOAD]"
    return text


def _tree_lines(
    node: Dict[str, Any], prefix: str, is_last: bool, is_root: bool = False
) -> Iterator[str]:
    if is_root:
        yield _node_label(node)
        child_prefix = ""
    else:
        role = node["role"] + (f"[{node['name']}]" if node["name"] else "")
        yield f"{prefix}{'`-- ' if is_last else '|-- '}{role}: {_node_label(node)}"
        child_prefix = prefix + ("    " if is_last else "|   ")
    groups: List[Tuple[Any, List[Dict[str, Any]]]] = []
    for child in node["children"]:
        key = (child["role"], child["estimator_class"], child["name"] is None)
        if groups and groups[-1][0] == key and key[2]:
            groups[-1][1].append(child)
        else:
            groups.append((key, [child]))
    entries: List[Any] = []
    for key, members in groups:
        if len(members) > _COLLAPSE_AFTER:
            entries.append((key, members))
        else:
            entries.extend(members)
    for i, entry in enumerate(entries):
        last = i == len(entries) - 1
        if isinstance(entry, tuple):
            (role, _, _), members = entry
            yield (
                f"{child_prefix}{'`-- ' if last else '|-- '}{role}: "
                f"{len(members)} x {_node_label(members[0])}"
            )
        else:
            yield from _tree_lines(entry, child_prefix, last)


class _Walker:
    def __init__(self, serializer: Any, doc: Any) -> None:
        self.serializer = serializer
        self.class_status = getattr(serializer, "_class_status", None)
        self.function_status = getattr(serializer, "_function_reference_status", None)
        # Plugins that loading `doc` imports before building anything: their packages'
        # functions are checked as load checks them.
        plugin_packages = getattr(serializer, "_plugin_packages_on_load", None)
        self.pending_roots = (
            frozenset(plugin_packages(doc)) if plugin_packages else frozenset()
        )
        handlers = {}
        get_handlers = getattr(serializer, "_get_deserializer_handlers", None)
        if get_handlers is not None:
            handlers = dict(get_handlers())
        # Already sys.modules-only: see NumpySerializerMixin._deserialize_numpy_function.
        self.numpy_function = handlers.get("_ArrayFunctionDispatcher")
        self.functions: List[Dict[str, Any]] = []
        self.sizes: List[Dict[str, Any]] = []
        self.nodes: List[Dict[str, Any]] = []

    def node(
        self, data: Dict[str, Any], path: str, role: Optional[str], name: Optional[str]
    ) -> Dict[str, Any]:
        status = {
            "resolved_package": None,
            "problem": None,
            "ambiguous": False,
            "plugin": None,
        }
        if self.class_status is not None:
            status = self.class_status(data)
        raw_params = data.get("params")
        params: Dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        attributes = data.get("attributes")
        node: Dict[str, Any] = {
            "path": path,
            "estimator_class": data["estimator_class"],
            "estimator_package": data.get("estimator_package"),
            **status,
            "role": role,
            "name": name,
            "fitted": isinstance(attributes, dict),
            "params": {
                k: v
                for k, v in params.items()
                if v is None or isinstance(v, (str, int, float, bool))
            },
            "children": [],
        }
        self.nodes.append(node)
        for kind in ("params", "attributes"):
            values = data.get(kind)
            if not isinstance(values, dict):
                continue
            types = data.get(kind[:-1] + "_types")
            dtypes = data.get(kind[:-1] + "_dtypes")
            types = types if isinstance(types, dict) else {}
            dtypes = dtypes if isinstance(dtypes, dict) else {}
            for key, value in values.items():
                child_path = f"{path}.{kind}.{key}"
                slot, children = len(self.sizes), len(node["children"])
                self.walk(value, child_path, node, key)
                self.size(
                    data["estimator_class"],
                    kind,
                    key,
                    value,
                    types.get(key),
                    dtypes.get(key),
                    child_path,
                    # The walk found every estimator in the value: no second search.
                    holds_nodes=len(node["children"]) > children,
                    slot=slot,
                )
        return node

    def size(
        self,
        owner: str,
        kind: str,
        name: str,
        value: Any,
        type_tag: Any,
        dtype: Any,
        path: str,
        holds_nodes: bool,
        slot: int,
    ) -> None:
        """Record the size of one param or attribute at `slot` (its place before its
        estimators' own entries, which the walk added)."""
        if not isinstance(value, (list, dict)):
            return  # scalars: shown as params, too small to matter
        if isinstance(value, dict) and (
            _is_function_reference(value) or _is_numpy_function(value)
        ):
            return  # a name, listed under functions
        self.sizes.insert(
            slot,
            {
                "path": path,
                "owner": owner,
                "kind": kind[:-1],
                "name": name,
                "type": type_tag if isinstance(type_tag, str) else "composite",
                "dtype": dtype if isinstance(dtype, str) and dtype else None,
                # Data holding estimators is measured through their own entries.
                "elements": None if holds_nodes else _scalar_count(value),
                "bytes": None if holds_nodes else _encoded_bytes(value),
            },
        )

    def walk(self, value: Any, path: str, parent: Dict[str, Any], role: str) -> None:
        if isinstance(value, dict):
            if _is_node(value):
                parent["children"].append(self.node(value, path, role, None))
                return
            if _is_function_reference(value):
                self.function(value, path)
                return
            if _is_numpy_function(value):
                self.function(value, path, numpy=True)
                return
            for key, item in value.items():
                self.walk(item, f"{path}.{key}", parent, role)
        elif isinstance(value, list) and not _is_data_array(value):
            # [name, estimator, ...]: a pipeline step or ColumnTransformer entry.
            if len(value) >= 2 and isinstance(value[0], str) and _is_node(value[1]):
                parent["children"].append(
                    self.node(value[1], f"{path}[1]", role, value[0])
                )
                for i, item in enumerate(value[2:], start=2):
                    self.walk(item, f"{path}[{i}]", parent, role)
                return
            for i, item in enumerate(value):
                self.walk(item, f"{path}[{i}]", parent, role)

    def function(self, ref: Dict[str, Any], path: str, numpy: bool = False) -> None:
        module = ref.get("module", "numpy")
        name = ref["numpy_function"] if numpy else ref["name"]
        status: str = "unchecked"
        reason: Optional[str] = "the serializer can't check functions"
        if numpy and self.numpy_function is not None:
            try:
                self.numpy_function(ref)
                status, reason = "allowed", None
            except Exception as e:
                status, reason = "refused", str(e)
        elif not numpy and self.function_status is not None:
            status, reason = self.function_status(ref, self.pending_roots)
        self.functions.append(
            {
                "path": path,
                "module": module,
                "name": name,
                "status": status,
                "reason": reason,
            }
        )


def _versions(metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    packages = metadata.get("packages", metadata.get("producers"))
    recorded = dict(packages) if isinstance(packages, dict) else {}
    if "sklearn" not in recorded and isinstance(metadata.get("domain_version"), str):
        recorded["sklearn"] = metadata["domain_version"]
    rows = []
    for package, version in sorted(recorded.items()):
        if not isinstance(package, str):
            continue
        installed = resolve_package_version(package)
        known = "unknown" not in (version, installed)
        rows.append(
            {
                "package": package,
                "recorded": version,
                "installed": installed,
                "matches": (version == installed) if known else None,
            }
        )
    return rows


def _fingerprint(
    doc: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
    """The report's fingerprint entry, plus a problem and a warning about the stored one.

    The stored fingerprint is read as loading reads it (`_stored_fingerprint`), so a malformed
    one is a problem here exactly when it stops the file from loading, and one in an
    algorithm this openmodels can't compute is a warning, as on load.
    """
    content = content_bytes(doc)
    computed = hashlib.sha256(content).hexdigest()
    entry: Dict[str, Any] = {
        "bytes": len(content),
        "algorithm": FINGERPRINT_ALGORITHM,
        "stored": None,
        "computed": computed,
        "matches": None,
    }
    try:
        stored = _stored_fingerprint(doc)
    except DeserializationError as e:
        entry["matches"] = False
        return entry, str(e), None
    if stored is None:
        return entry, None, None
    entry["stored"] = stored["value"]
    if stored["algorithm"] != FINGERPRINT_ALGORITHM:
        return (
            entry,
            None,
            f"The fingerprint uses algorithm {stored['algorithm']!r}, which this "
            f"openmodels doesn't know ({FINGERPRINT_ALGORITHM!r} only); its content isn't "
            "checked on load",
        )
    entry["matches"] = stored["value"] == computed
    problem = None
    if entry["matches"] is False:
        problem = (
            "The content doesn't match its stored fingerprint: the file was changed after "
            "it was saved, or damaged"
        )
    return entry, problem, None


def _class_rows(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (recorded package, class name), with how many nodes use it."""
    rows: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    for node in nodes:
        key = (node["estimator_package"], node["estimator_class"])
        if key not in rows:
            rows[key] = {
                k: node[k]
                for k in (
                    "estimator_class",
                    "estimator_package",
                    "resolved_package",
                    "problem",
                    "ambiguous",
                    "plugin",
                )
            }
            rows[key]["count"] = 0
        rows[key]["count"] += 1
    return list(rows.values())


def _warnings(
    class_rows: List[Dict[str, Any]],
    newer: bool,
    version: Any,
    versions: List[Dict[str, Any]],
    functions: List[Dict[str, Any]],
    signature: Any = None,
) -> List[str]:
    notes: List[str] = []
    if isinstance(signature, dict) and signature.get("fitted") is False:
        notes.append("The model isn't fitted: it can't predict until it's fitted")
    for row in class_rows:
        if row["ambiguous"]:
            notes.append(
                f"'{row['estimator_class']}' doesn't record its package, and more than one "
                f"registered package has a class with that name; it resolves to "
                f"{row['resolved_package']}. If that's the wrong one, loading fails or "
                f"builds the wrong class: load it where only the right package is "
                f"registered, and save it again to record the package"
            )
    if newer:
        notes.append(
            f"Format {version} is newer than this openmodels understands "
            f"({OPENMODELS_FORMAT_VERSION}); consider upgrading openmodels"
        )
    for v in versions:
        if v["matches"] is False:
            notes.append(
                f"Saved with {v['package']} {v['recorded']}, installed {v['installed']}"
            )
    for f in functions:
        if f["status"] == "unchecked":
            notes.append(f"{f['module']}.{f['name']}: {f['reason']}")
    return notes


def inspect(
    obj: Any, format_name: Optional[str] = None, serializer: Any = None
) -> InspectReport:
    """Report what a model file holds and whether it will load, without loading it.

    Nothing the file names is imported and no object is built from it: the report is a walk
    over the document. Class names are checked against `serializer`'s registry, and function
    references against its function policy, looking only in modules already imported.

    Parameters
    ----------
    obj : dict, str, bytes or os.PathLike
        A document (``dict``); a path (any ``os.PathLike``, or a one-line ``str`` naming an
        existing file); or serialized data (``str``/``bytes``).
    format_name : str, optional
        ``"json"``, ``"yaml"`` or ``"msgpack"``. Default: from the file's suffix, else
        detected from the data. Pickle is refused (`UnsupportedFormatError`): reading it runs
        code.
    serializer : ModelSerializer, optional
        The serializer you'd load with, so the report checks against your registry. Default
        ``SklearnSerializer()``; pass one with your ``custom_estimators`` and
        ``trusted_function_modules``.

    Returns
    -------
    InspectReport
        Print it for a summary, or use ``to_dict()``; ``ok`` and ``problems`` say whether
        loading would fail on what can be checked without building objects.

    Examples
    --------
    >>> report = openmodels.inspect("model.json")
    >>> print(report)
    >>> report.ok, report.problems
    >>> openmodels.inspect(doc, serializer=SklearnSerializer(custom_estimators=[...]))
    """
    doc, read_as = read_document(obj, format_name, allow_pickle=False)
    if serializer is None:
        serializer = SklearnSerializer()
    raw_metadata = doc.get("metadata")
    # Format 1 files have no metadata block; any format version is on the root.
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    version = metadata.get(
        "openmodels_format_version", doc.get("openmodels_format_version")
    )
    newer = (
        isinstance(version, (int, float))
        and not isinstance(version, bool)
        and float(version) > OPENMODELS_FORMAT_VERSION
    )
    problems: List[str] = []

    walker = _Walker(serializer, doc)
    tree = None
    if _is_node(doc):
        tree = walker.node(doc, "$", None, None)
    else:
        problems.append(
            "Not an openmodels model document: the root has no estimator_class and params"
        )
    class_rows = _class_rows(walker.nodes)
    problems.extend(row["problem"] for row in class_rows if row["problem"])
    problems.extend(f["reason"] for f in walker.functions if f["status"] == "refused")
    ours = openmodels_metadata(doc)  # before 4.2, these keys are user metadata
    fingerprint, fingerprint_problem, fingerprint_warning = _fingerprint(doc)
    if fingerprint_problem:
        problems.append(fingerprint_problem)
    versions = _versions(metadata)
    signature = _signature_from_document(doc, serializer) if tree else None

    return InspectReport(
        {
            "format": {
                "name": read_as,
                "version": version,
                "supported": OPENMODELS_FORMAT_VERSION,
                "newer": newer,
            },
            "metadata": metadata,
            "signature": signature,
            "verification": _verification_summary(ours.get("verification")),
            "fingerprint": fingerprint,
            "versions": versions,
            "tree": tree,
            "classes": class_rows,
            "functions": walker.functions,
            "sizes": sorted(walker.sizes, key=lambda s: -(s["bytes"] or 0)),
            "total_bytes": fingerprint.pop("bytes"),
            "problems": problems,
            "warnings": _warnings(
                class_rows,
                newer,
                version,
                versions,
                walker.functions,
                signature,
            )
            + ([fingerprint_warning] if fingerprint_warning else []),
        }
    )


__all__ = ["InspectReport", "inspect"]
