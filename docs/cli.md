# Command line

Installing openmodels adds an `openmodels` command (also `python -m openmodels`). It works on
model files without writing Python: look inside a file before trusting it, check its
fingerprint, rerun its verification rows, and convert between formats.

```text
openmodels inspect FILE [--json] [--estimators MODULE:ATTR] [--no-plugins]
openmodels signature FILE [--estimators MODULE:ATTR] [--no-plugins]
openmodels fingerprint FILE [--check]
openmodels verify FILE [--json] [--require] [--estimators MODULE:ATTR] [--no-plugins]
openmodels convert INPUT OUTPUT [--from FMT] [--to FMT] [--canonical] [--trust-input]
                   [--estimators MODULE:ATTR] [--no-plugins]
openmodels plugins [--load] [--json]
```

Every command has `--help`. The format of a file comes from its suffix (`.json`, `.yaml`/`.yml`,
`.msgpack`/`.mpk`), or is detected; `--format` sets it.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | A check failed: `inspect` found a problem, a fingerprint differs, a verification output differs, or the file is invalid |
| 2 | Usage error: bad arguments, a missing file, a missing optional package, or an input that needs `--trust-input` |

So the commands work as CI checks, for example in a repository that stores models:

```bash
for f in models/*.json; do
  openmodels inspect "$f" && openmodels fingerprint --check "$f" && openmodels verify --require "$f" || exit 1
done
```

## Third-party estimators

Packages that declare an [estimator plugin](plugins.md) are used automatically when a file names
their classes. For other packages (or your own classes), register them as with
`custom_estimators` in Python: `--estimators MODULE:ATTR` names a list of `(name, class)` pairs,
a dict of them, or a function returning either, and can be repeated. Anything else (a single
class, an item that isn't an estimator class) is a usage error (exit 2):

```bash
openmodels verify model.json --estimators chemotools.utils.discovery:all_estimators
```

Without either, `inspect` reports the classes as not registered, exits 1 and prints a hint.
`--no-plugins` turns plugin discovery off.

## Commands

**`inspect`** prints what [`openmodels.inspect`](inspect.md) reports: the estimator tree, the
signature, verification rows, packages, sizes and problems. Nothing the file names is imported
and nothing is built. `--json` prints the report as JSON. Pickle files are refused.

**`signature`** prints the model's [signature](format.md) as JSON: inputs (feature count,
names, dtypes) and outputs (task, classes, methods).

**`fingerprint`** prints the content fingerprint, which is the same in every format. `--check`
exits 1 when the file's stored fingerprint is missing, malformed, in an algorithm this openmodels
can't compute, or different (the file was edited): it passes only content it could verify.

**`verify`** loads the model and reruns its [verification rows](verification.md). It exits 1
when an output differs. A file without rows passes with a note, unless `--require` is given.

**`plugins`** lists installed estimator plugins from package metadata, without importing them.
`--load` imports each one and lists its classes, exiting 1 if one fails to load.

**`convert`** writes a model in another format.

- Between openmodels formats (`.json`, `.yaml`, `.msgpack`), the document is re-encoded without
  loading the model, so it keeps its fingerprint and verification rows. An edited file (whose
  fingerprint doesn't match) is refused. `--canonical` writes stable bytes for git diffs.
- From **pickle** or **joblib**: reading these runs code from the file, so `--trust-input` is
  required. Use it only for files you trust, such as ones you saved yourself. The model is then
  serialized with openmodels; an openmodels document saved as pickle is re-encoded like the
  formats above, its fingerprint checked first. `--canonical` isn't available for pickle output.
- From **skops** (`.skops`, needs `pip install skops`): types skops doesn't trust need
  `--trust-input`.

```bash
openmodels convert model.joblib model.json --trust-input --estimators chemotools.utils.discovery:all_estimators
```

## Commands from other packages

Packages add commands through the `openmodels.cli` entry-point group. Each entry point is a
callable that receives the argparse subparsers object, adds its parsers, and sets `func` (taking
the parsed arguments and returning an exit code):

```toml
[project.entry-points."openmodels.cli"]
mytool = "mytool.cli:register"
```

```python
def register(subparsers):
    p = subparsers.add_parser("hello", help="say hello")
    p.set_defaults(func=lambda args: print("hello") or 0)
```

A plugin that fails to load or register is skipped with a warning; the other commands keep
working. The optional `openmodels-hub` package adds model-store and Hub commands (`store`,
`search`, `pull`, `push`, `login`, `logout`, `deploy`, `models`) this way, so openmodels itself does no network
access. Without it, those commands say to install `openmodels[hub]`.
