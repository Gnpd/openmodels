# Inspecting a Model File

`openmodels.inspect()` tells you what a model file holds, and whether it will load, before you
load it. It doesn't import any module the file names and doesn't build any object from it: the
report comes from reading the document's data. Use it on files from someone else, in CI, or
before an upload.

```python
import openmodels

report = openmodels.inspect("model.json")
print(report)
```

```text
openmodels model, format 4.2 (json); fingerprint ffe712ac5448 (matches)
Pipeline (sklearn) fitted
|-- steps[functiontransformer]: FunctionTransformer (sklearn) fitted
|-- steps[standardscaler]: StandardScaler (sklearn) fitted
`-- steps[randomforestregressor]: RandomForestRegressor (sklearn) fitted
    |-- estimator_: DecisionTreeRegressor (sklearn)
    `-- estimators_: 10 x DecisionTreeRegressor (sklearn) fitted
Input: 3 features
Output: regression; predict
Packages: sklearn 1.9.1
Functions: numpy.log1p (allowed)
Size: 26.5 KB; largest: 10 x DecisionTreeRegressor.tree_ 14.0 KB, StandardScaler.var_ 83 B, ...
Problems: none found
```

## Input

- A path: a `pathlib.Path` (or any `os.PathLike`), or a one-line string naming an existing file.
- Serialized data: a `str` or `bytes`, as `serialize()` returns it.
- A document: the `dict` a serializer builds or a converter reads back.

The format comes from `format_name`, else the file's suffix (`.json`, `.yaml`/`.yml`,
`.msgpack`/`.mpk`), else the data's first bytes. **Pickle is refused**
(`UnsupportedFormatError`): reading pickle data runs whatever it names, so it can't be inspected
safely. Load a pickle you trust and save it in another format first.

## Checking against your setup

The report checks classes and functions against the serializer you would load with. By default
that's `SklearnSerializer()`, which also uses installed [estimator plugins](plugins.md) without
importing them; pass your own to include your custom estimators and trusted function modules,
or `discover_plugins=False` to check without plugins:

```python
from chemotools.utils.discovery import all_estimators as chemotools_estimators
from openmodels import SklearnSerializer

report = openmodels.inspect(
    "model.json",
    serializer=SklearnSerializer(custom_estimators=chemotools_estimators),
)
if not report.ok:
    print(report.problems)
```

## What the report holds

| Attribute | Content |
|---|---|
| `ok`, `problems` | Whether anything found would stop the file from loading, and why: a class the serializer doesn't know (`"mypkg.MyModel is not registered; ..."`), a function it refuses, a fingerprint mismatch or a malformed fingerprint (which loading refuses too). |
| `warnings` | What loads but deserves a look: a class name more than one registered package provides in a file that doesn't record the package (format 3 and older), a newer format, package versions that differ from the installed ones, a function that can't be checked without importing its module (a trusted module, or a plugin's package, not imported yet: `status` `"unchecked"`). |
| `unresolvable` | The refused classes and functions (like skops' `get_untrusted_types`). |
| `tree` | The estimator tree. Every node has its `path` in the document, class, recorded and resolved package, `role` (the param or attribute holding it), `name` (a pipeline step's name), whether it's `fitted`, and its scalar `params`. |
| `classes` | Every class referenced, once, with a count, the package it resolves to, and the installed plugin that provides it on load (`plugin`; printed as a `Plugins:` line). |
| `functions` | Every function referenced, with `status` `"allowed"`, `"refused"` or `"unchecked"` and the reason. |
| `signature` | What the model takes and returns, as `openmodels.signature` derives it (see "Declared inputs and the signature" in the format documentation); printed as `Input:` and `Output:` lines. |
| `metadata`, `versions`, `format` | The metadata block; each recorded package version next to the installed one; the format version and whether it's newer than this openmodels. |
| `fingerprint` | The stored and computed fingerprints, and whether they match (`None` when none is stored, or when it uses an algorithm this openmodels can't compute: then a warning says its content isn't checked). |
| `sizes`, `total_bytes` | Each param and attribute holding data, with its type, dtype, element count and canonical JSON size, largest first; the document's size. |

`report.to_dict()` returns all of it as plain data, ready for `json.dumps`.

`ok` covers what can be checked without building objects or importing anything. Loading also
validates what only the built objects show (tree node indices, array shapes), and imports the
plugins the file needs, so a file can pass `inspect` and still be refused on load (for example, by
a plugin that fails to import).
