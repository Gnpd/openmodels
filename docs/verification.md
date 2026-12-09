# Self-verifying files

A model file can carry its own test: a few input rows and the outputs the model gave for them when
it was saved. Loading reruns them, so a file that loads but no longer predicts the same is caught
before it's used.

```python
from openmodels import SerializationManager, SklearnSerializer

manager = SerializationManager(SklearnSerializer())
manager.save(model, "soil_oc.json", verify=X_val[:5])   # embeds 5 rows and the outputs

model = manager.load("soil_oc.json")                     # reruns them; raises if they differ
```

## Why: what the fingerprint doesn't catch

The [fingerprint](format.md) proves the *file* hasn't changed. It can't prove the *model* still
computes the same thing, because that also depends on where it's loaded:

- **Upgrades.** The model was saved with scikit-learn 1.6 and is loaded with 1.9, where an
  attribute changed meaning. It loads without an error and predicts something else.
- **Other environments.** It was fitted on a laptop and runs on a server, in a container or on an
  Android device, with other numpy, BLAS or third-party package builds.
- **A bug in rebuilding an estimator.** A loaded copy that silently differs from the original.

Verification answers "does this model, here, reproduce what it did when it was saved?".

## Saving

```python
manager.save(
    model, "model.json",
    verify=X_val[:5],                       # required: the rows (array or DataFrame)
    verify_methods=["predict", "transform"],  # optional: default, every method it has
    verify_rtol=1e-7,                       # optional: tolerance for float outputs
    verify_atol=None,                       # optional: absolute tolerance
)
```

- **Rows:** at most 20. A few rows catch drift as well as many; 3 to 5 is plenty.
- **Methods:** by default, each of `predict`, `predict_proba`, `decision_function`,
  `transform`, `score_samples` and `inverse_transform` (run on the output of `transform`)
  that the model has and that runs on the rows. A method whose output has more than a million
  values isn't verified by default. Sparse outputs are stored as their nonzeros.
- **Checks at save:** the rows must fit the model's [input contract](format.md) (feature count,
  column names), and at least one method must run on them, so an unfitted model can't be saved
  with `verify=`.
- **Storage:** `metadata.verification` holds the rows, the outputs and the tolerance. It's covered
  by the fingerprint, so the test can't be edited without the file failing to load.

Rows are data. **Nothing is embedded unless you pass `verify=`**, and for a model you share,
use synthetic, anonymized or public rows: anyone with the file can read them.

### File size

The rows are stored with full precision, so the cost grows with the number of columns and rows
(approximately):

| Model | File | 3 rows | 10 rows | 20 rows |
|---|---|---|---|---|
| PLS pipeline, 1000-point spectra | 696 KB | +58 KB | +195 KB | +390 KB |
| RandomForest, 20 features | 469 KB | +1 KB | +4 KB | +8 KB |

## Loading

`load` and `deserialize` take `verify`:

| `verify` | File has rows | File has none |
|---|---|---|
| `None` (default) | rerun; `VerificationError` if an output differs | load |
| `True` | rerun; `VerificationError` if an output differs | load, and warn "nothing to verify" |
| `"warn"` | rerun; warn if an output differs | load |
| `False` | load without rerunning | load |

Rows that can't be rerun (a malformed `metadata.verification`, or DataFrame rows without pandas
installed) are a `VerificationError` too, or a warning with `"warn"`. Any other `verify` value,
`0` and `1` included, raises `ValueError`.

```text
VerificationError: The loaded model doesn't reproduce the outputs stored in the file: predict
differs on 5 of 5 rows (largest difference 0.822). It loaded, but computes differently here
(another library version, platform or a damaged file). Pass verify=False to load it anyway
```

`VerificationError` is a `DeserializationError`, and its `report` says which methods failed.
The fingerprint is checked first: a file edited after saving fails with `FingerprintError`
before any model is built.

## Tolerance

Float outputs match when they're within `verify_rtol` (default `1e-7`) of the stored value,
relative to it, with an absolute floor of `verify_rtol` times the output's largest magnitude
(values near zero after cancellation can differ by more than their own relative tolerance). This
is far above the rounding differences between machines and builds (around `1e-15`), and far
below a change that matters. Labels, integers and strings must match exactly; an `int32` result
on one platform and `int64` on another counts as equal.

Pass a looser `verify_rtol` for a model whose results legitimately vary more between
environments, such as an iterative solver run in float32.

## Checking a file without keeping the model

```python
report = openmodels.verify("model.json")
print(report)
```

```text
Verified 5 rows (rtol 1e-07):
  predict: ok (max difference 0)
  transform: ok (max difference 0)
  inverse_transform: ok (max difference 0)
```

`openmodels.verify` loads the model, reruns the rows and returns a `VerificationReport`
(`ok`, `methods` with each one's largest difference and failed rows, `to_dict()`), without
raising on a mismatch; rows it can't rerun still raise `VerificationError`. It reads JSON, YAML
and msgpack; pickle is refused. A file without rows gives `verified=False` and a warning.

`openmodels.inspect` shows whether a file has rows ("Verification: 5 rows; predict, transform"),
but doesn't run them: running them builds the model.

## Models that can't carry rows

- Models without any of the methods above: clusterers that only `fit_predict` (DBSCAN,
  AgglomerativeClustering), embeddings (TSNE, MDS), covariance estimators, `NearestNeighbors`.
- Inputs that aren't arrays of numbers or strings: dicts (`DictVectorizer`, `FeatureHasher`) and
  lists of label sets (`MultiLabelBinarizer`).

For these, `verify=` is refused at save with the reason.
