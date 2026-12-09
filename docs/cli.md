# Command line

Installing openmodels adds an `openmodels` command (also `python -m openmodels`). It works on
model files without writing Python: look inside a file before trusting it, check its
fingerprint, rerun its verification rows, run it on data, and convert between formats.

```text
openmodels inspect FILE [--json] [--estimators MODULE:ATTR] [--no-plugins]
openmodels signature FILE [--estimators MODULE:ATTR] [--no-plugins]
openmodels fingerprint FILE [--check]
openmodels verify FILE [--json] [--require] [--estimators MODULE:ATTR] [--no-plugins]
openmodels predict FILE DATA [-o OUT] [--method METHOD] [--id-column COL] [--no-header]
                   [--no-check] [--no-verify] [--estimators MODULE:ATTR] [--no-plugins]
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
| 1 | A check failed: `inspect` found a problem, a fingerprint differs, a verification output differs, the data doesn't fit the model (`predict`), or the file is invalid |
| 2 | Usage error: bad arguments or options that can't go together, a missing file, a file format it can't tell from the suffix, a method the model doesn't have, a missing optional package, an output that would overwrite an input, or an input that needs `--trust-input`. `predict` reports these before it reads the model |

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
openmodels inspect model.json --estimators chemotools.utils.discovery:all_estimators
openmodels signature model.json --estimators chemotools.utils.discovery:all_estimators
openmodels verify model.json --estimators chemotools.utils.discovery:all_estimators
openmodels predict model.json spectra.csv --estimators chemotools.utils.discovery:all_estimators
openmodels convert model.json model.yaml --estimators chemotools.utils.discovery:all_estimators
```

For your own classes, `ATTR` can take any of the three forms:

```python
# mypkg/estimators.py
from mypkg.preprocessing import Detrend, Snv

PAIRS = [("Detrend", Detrend), ("Snv", Snv)]  # --estimators mypkg.estimators:PAIRS
BY_NAME = {"Detrend": Detrend, "Snv": Snv}    # --estimators mypkg.estimators:BY_NAME

def all_estimators():                         # --estimators mypkg.estimators:all_estimators
    return PAIRS
```

Repeat the option to register classes from several packages:

```bash
openmodels verify model.json --estimators chemotools.utils.discovery:all_estimators \
                             --estimators mypkg.estimators:PAIRS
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

**`predict`** runs the model on a data file and writes the results, so a model can be used
from the shell or another language:

```bash
openmodels predict soil_oc.json spectra.csv                         # CSV on stdout
openmodels predict soil_oc.json spectra.csv -o predictions.csv
openmodels predict clf.json samples.csv --method predict_proba --id-column sample_id
openmodels predict pca.json X.npy -o scores.npy                     # transform, for a transformer
cat spectra.csv | openmodels predict soil_oc.json -                 # CSV on stdin
```

- **Loading.** As `verify`: the fingerprint is checked and the file's verification rows are
  rerun, so a model that no longer reproduces its outputs never predicts (exit 1).
  `--no-verify` skips the rows (the fingerprint is still checked), for a file that differs
  slightly on this machine for a known reason.
- **Data.** `.csv`, `.tsv`, `.npy` or `.parquet`, or `-` for CSV on stdin. CSV and TSV have a
  header row unless `--no-header` is given, and are read as UTF-8 (a byte-order mark, as Excel's
  "CSV UTF-8" writes, is dropped). With pandas installed, CSV keeps column names and types;
  without it, CSV must be numeric (empty cells and `NA` read as NaN). An empty field after a
  trailing delimiter is dropped; a row with more values than the header is an error. Parquet
  needs pandas and pyarrow. Floats are read exactly. `--id-column COL` keeps a column out of the
  features and copies it to the output, to join the results back: its values are kept as
  written (`001` stays `001`, `NA` stays `NA`, long numbers keep every digit); Parquet keeps
  their stored type.
- **Check.** Before predicting, the data is checked against the model's [signature](format.md)
  as `openmodels.check_input` does: the number of features, missing or extra columns, a shifted
  or reversed spectral axis, text where numbers are expected. A problem exits 1, listing all of
  them. Columns that are only in another order than the model's are put in its order, with a
  note, and so are names that are the model's spectral axis written differently (`4000` for
  `4000.0`), which are renamed to the model's. `--no-check` skips the check (scikit-learn's own
  errors still apply).
- **Methods.** `predict`, else `transform`, by default; `--method` chooses any of `predict`,
  `predict_proba`, `predict_log_proba`, `decision_function`, `transform`, `inverse_transform`
  and `score_samples` that the model has, and can be repeated (the columns are side by side).
  A method it doesn't have is a usage error that lists those it has. `inverse_transform` takes
  data in the transformed space (a PCA's scores, say), so it runs on its own and its data isn't
  checked against the model's input.
- **Output.** CSV on stdout, or `-o` with `.csv`, `.tsv`, `.json`, `.npy` or `.parquet`. Text is
  UTF-8 with `
` line ends, on stdout too, on every system. Floats are written in their shortest
  form that reads back exactly. JSON is `{"columns": [...], "rows": [[...], ...]}`, with NaN,
  infinities and missing values as `null` and dates as ISO text. `.npy` holds one method's array,
  so it can't take several methods or `--id-column`. A file is written whole or not at all: it's
  written next to the target and renamed into place, so a failure leaves any previous file as
  it was. `-o` can't be the model or the data file. A reader that stops early
  (`| head`) isn't an error. Columns are named:

  | Method | Columns |
  |---|---|
  | `predict` | `prediction`; `prediction_0`, `prediction_1`, ... for several targets |
  | `predict_proba`, `predict_log_proba` | `proba_<class>`, `log_proba_<class>`; `proba_<output>_<class>` for several outputs; `proba_0`, `proba_1`, ... when one array covers several outputs (`ClassifierChain`) |
  | `decision_function` | `decision` for two classes, else `decision_<class>`; `decision_<a>_vs_<b>` for one-vs-one (`SVC(decision_function_shape="ovo")`), in scikit-learn's order, positive for `<a>` |
  | `transform` | the model's `get_feature_names_out()` (`pca0`, `pca1`, ...), else `transform_0`, ... |
  | `inverse_transform` | the names of the features it was fitted on, else `inverse_transform_0`, ... |
  | `score_samples` | `score` |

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
