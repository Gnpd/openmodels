# Serialized Model Format

`serialize()` turns a scikit-learn model into a plain `dict`, the same for every encoding
(`"json"`, `"pickle"`, `"msgpack"`, `"yaml"`). Format version: **4.2**. For what each encoding
requires you to trust, see [Security](https://github.com/openmodels-dev/openmodels/blob/main/SECURITY.md).

## Example

A fitted `LogisticRegression`, as JSON:

```json
{
  "estimator_class": "LogisticRegression",
  "estimator_package": "sklearn",
  "params": {
    "C": 1.0, "class_weight": null, "dual": false, "fit_intercept": true,
    "intercept_scaling": 1, "l1_ratio": 0.0, "max_iter": 100, "n_jobs": null,
    "penalty": "deprecated", "random_state": null, "solver": "lbfgs",
    "tol": 0.0001, "verbose": 0, "warm_start": false
  },
  "param_types": {
    "C": "float", "class_weight": "NoneType", "dual": "bool", "fit_intercept": "bool",
    "intercept_scaling": "int", "l1_ratio": "float", "max_iter": "int", "n_jobs": "NoneType",
    "penalty": "str", "random_state": "NoneType", "solver": "str", "tol": "float",
    "verbose": "int", "warm_start": "bool"
  },
  "param_dtypes": {},
  "attributes": {
    "classes_": [0, 1],
    "coef_": [[1.9208796306558977, 1.6969321460065898, -0.47739463445708574, 0.2715726107798272]],
    "intercept_": [-1.791565553734519],
    "n_features_in_": 4,
    "n_iter_": [8]
  },
  "attribute_types": {
    "classes_": "ndarray", "coef_": "ndarray", "intercept_": "ndarray",
    "n_features_in_": "int", "n_iter_": "ndarray"
  },
  "attribute_dtypes": {
    "classes_": "int64", "coef_": "float64", "intercept_": "float64", "n_iter_": "int32"
  },
  "metadata": {
    "producer_name": "openmodels",
    "producer_version": "0.4.0",
    "domain": "sklearn",
    "domain_version": "1.9.1",
    "packages": {"sklearn": "1.9.1"},
    "openmodels_format_version": 4.2,
    "created_at": "2026-10-08T06:19:40.587109+00:00",
    "dependency_versions": {"python": "3.11.9", "numpy": "2.4.6", "scipy": "1.17.1"},
    "fingerprint": {"algorithm": "sha256", "value": "9a0c...e41b"}
  }
}
```

## Estimator node

Every model, and every estimator nested inside one, is a node with these fields.

| Field | Type | Meaning |
|---|---|---|
| `estimator_class` | `str` | Class name, e.g. `"LogisticRegression"`. |
| `estimator_package` | `str` | Top-level package of the class: `"sklearn"`, `"chemotools"`, `"__main__"`, ... The class is looked up by package and name among scikit-learn's, the registered custom estimators and installed [estimator plugins](plugins.md); nothing the file names is imported, except the plugin declared for that package. |
| `params` | `dict` | Constructor parameters (`get_params(deep=False)`). |
| `param_types` | `dict` | Type tag of each param. |
| `param_dtypes` | `dict` | dtype of each param that holds arrays. |
| `attributes` | `dict` | Fitted state: public attributes ending in `_`, plus the private ones some estimators need (`ATTRIBUTE_EXCEPTIONS`, `_n_features_out`). Absent if not fitted. |
| `attribute_types` | `dict` | Type tag of each attribute. |
| `attribute_dtypes` | `dict` | dtype of each attribute that holds arrays. |
| `metadata` | `dict` | Root node only. |

Not stored, rebuilt on load: neighbors search trees, search estimators' `scorer_`,
`HistGradientBoosting*._loss`/`_n_features`/`_scorer`, LDA's `_max_components` and an MLP's
`_best_coefs`/`_best_intercepts` (the current weights). Stored for older
readers but rebuilt on load: gradient boosting and GLM losses, and
`TunedThresholdClassifierCV._curve_scorer` (from `scoring`).

## Type tags

A tag says how to rebuild a value; usually it's the value's type name. Tags mirror the value's
structure: a list of tags for a list, a typed entry for a dict.

| Tag | Stored as | Loads as |
|---|---|---|
| `str`, `int`, `float`, `bool`, `NoneType` | the JSON value | the same value |
| `ndarray` | nested lists; dtype text (`"float32"`, `"<U5"`, structured fields...) in the dtypes map. An empty array whose lists can't keep its shape (`(0, 5)` would be `[]`) is `{"shape": [0, 5], "dtype": "float64"}` instead; `(0,)` and `(2, 0)` stay lists | `np.ndarray` |
| `int8`...`uint64`, `float16`...`float64`, `bool_` | the number or boolean | that NumPy scalar |
| `[tags]` | a list | a list; tuple-only params (e.g. `feature_range`) as tuples |
| `{"tuple": [tags]}` | a list | a tuple (inside typed dicts) |
| `set`, `frozenset` | a sorted list (by `repr` if the elements can't be compared) of plain JSON values | `set`, `frozenset` |
| `{"set": [tags]}`, `{"frozenset": [tags]}` | the same list, its elements typed in order | `set`, `frozenset` of restored elements (e.g. NumPy scalars, tuples) |
| `"dict"` | an object with string keys and plain JSON values | `dict` |
| `{"dict": {key: tag}}` | an object; dtypes map mirrors it | `dict`, each value by its tag |
| `{"dict": ..., "key_types": {key: tag}}` | non-string keys as text | `dict` with typed keys |
| `{"Bunch": {key: tag}}` | an object | `Bunch` |
| a class name, e.g. `"StandardScaler"` | an estimator node | the estimator |
| `estimators_collection` | a list of nodes; a list of lists of nodes (2-D); since 4.1, for an object array of any other shape, `{"shape": [...], "estimators": [nodes in order]}` | a list, or an object array, of estimators |
| `MaskedArray` | `{"data", "mask", "shape", "dtype"}`, plus `"types"` for object arrays | `np.ma.MaskedArray` |
| `slice` | `{"start", "stop", "step"}` | `slice` |
| `type` | `{"type_name": "float32"}` | a builtin or NumPy scalar type |
| `dtype` | the dtype's text | `np.dtype` |
| `function`, `ufunc`, `builtin_function_or_method`, `method`, `_lru_cache_wrapper`, `cython_function_or_method`, `_Function` (SciPy's uarray functions, e.g. `scipy.fft.fft`), `MultiUFunc` | `{"module", "name"}` | the function, if allowed (see below). The last four were written but not read before openmodels 0.4.0, which loaded their `{"module", "name"}` dict as is |
| `partial` | `{"partial": {"func", "args", "keywords"}, "types", "dtypes"}`: a typed dict | `functools.partial`; its `func` must be one of the function tags above or `_ArrayFunctionDispatcher`, and is loaded under the same rules; `args` is always `[]` (a partial with positional arguments is refused at save and at load) |
| `cv_splitter` | `{"cv_splitter": {"class", "params"}, "types", "dtypes"}`: a typed dict, like `partial` | a cross-validation splitter (`KFold`, `ShuffleSplit`, `RepeatedKFold`, ...); `class` must be a public splitter class of `sklearn.model_selection`, and params its constructor doesn't accept are dropped |
| `_Scorer` | `{"scorer": {"score_func", "sign", "kwargs", "response_method"}, "types", "dtypes"}`: a typed dict, like `partial` | a scorer from `make_scorer(...)` or `get_scorer(name)`, rebuilt by `make_scorer`; `score_func` must be one of the function tags above or `_ArrayFunctionDispatcher`, and is loaded under the same rules; `sign` is 1 or -1 |
| `SGDOptimizer`, `AdamOptimizer` | `{"optimizer": {field: value}, "types", "dtypes"}`: a typed dict of the optimizer's fields (learning rates, momentum or betas, step count, and its velocity or moment arrays) | an MLP's `_optimizer`, written only with `include_training_state=True`; every field is checked, and its arrays must match the MLP's weights and biases in number and shape |
| `_ArrayFunctionDispatcher` | `{"numpy_function", "module"}` | the NumPy function |
| `rv_continuous_frozen`, `rv_discrete_frozen` | `{"dist_name", "args", "kwargs"}` | frozen `scipy.stats` distribution |
| `csr_matrix` | `{"data", "indptr", "indices", "shape", "dtype"}` as CSR, plus `"format"` (`"csr"`, `"csc"`, `"coo"`, `"lil"`, `"bsr"`, `"dia"`, `"dok"`), `"container"` (`"matrix"` or `"array"`) and, for BSR, `"blocksize"` | any 2-D SciPy sparse matrix or array, as the same class; `csr_matrix` when `"format"`/`"container"` are absent (files before 4.1) |
| `RandomState` | `get_state()` as a list: `["MT19937", key, pos, has_gauss, cached_gaussian]` | `np.random.RandomState`; every field is checked (624 32-bit keys, `pos` 0-624) |

A value with no tag (or `"none"`) loads as its plain JSON value. Since openmodels 0.4.0, a tag
the reader has no loader for (a newer version's, or a crafted one), or `NoneType` with a value
other than `null`, fails with `DeserializationError`; earlier versions returned the raw value.
| `Generator` | `{"bit_generator", "state"}`: NumPy's state dict without its `bit_generator` key; integers too wide for 64 bits (PCG64's `state` and `inc`) as decimal text | `np.random.Generator`; `bit_generator` must be `MT19937`, `PCG64`, `PCG64DXSM`, `Philox` or `SFC64`, and every field is checked |
| `make_column_selector` | `{"pattern", "dtype_include", "dtype_exclude"}` | `make_column_selector` |
| a kernel name, e.g. `"RBF"` | `{"kernel_type", "params"}` | Gaussian-process kernel |
| a loss name, e.g. `"HalfSquaredError"` | `{"params"}` | the loss |
| `Tree` | `{"n_features", "n_outputs", "n_classes", "state", "nodes_dtype"}`, plus `"n_categories"` in files saved with scikit-learn 1.10 or later: one integer per feature, -1 for a numerical one, else its number of categories. `"nodes_dtype"` lists the node fields as `[name, format]`, or `[name, format, shape]` for an array field, e.g. `["left_cat_bitset", "<u4", [8]]` (1.10 or later), whose value in each node is a list | a tree's `tree_`; it loads on versions before and after 1.10, except a tree with categorical splits, which needs 1.10 or later |
| `KDTree`, `BallTree` | `{"data", "data_dtype", "sample_weight"}` | the search tree |
| `TreePredictor`, `_BisectingTree`, `_CFNode`, `_CalibratedClassifier`, `_CurveScorer`, `BSpline`, `interp1d` | the object's fields | the internal object |

Typed dict, and a dict with non-string keys:

```json
"params":       {"kw_args": {"x": [1.0, 2.0], "pair": [1, 2]}, "class_weight": {"0": 1.0, "1": 3.0}},
"param_types":  {"kw_args": {"dict": {"x": "ndarray", "pair": {"tuple": ["int", "int"]}}},
                 "class_weight": {"dict": {"0": "float", "1": "float"}, "key_types": {"0": "int", "1": "int"}}},
"param_dtypes": {"kw_args": {"x": "float32"}}
```

## dtypes

| Value | dtypes entry |
|---|---|
| array | its dtype text, e.g. `"float32"` |
| list of arrays | `""`, or one dtype per element when needed to keep it (e.g. float32 `coefs_`) |
| typed dict | a dict of the same shape with its arrays' dtypes |

## Functions

| Rule | |
|---|---|
| Saved | module and name; a bound method only if its module exposes it by name (`np.random.rand`); a callable whose type has no function tag (see Type tags) is refused (`SerializationError`) |
| Loaded from | already-imported modules of `numpy`, `scipy`, `sklearn`, registered estimators' packages (custom, or from a plugin the file uses), or `trusted_function_modules` |
| Refused | private names, `__main__`, anything that isn't a function, builtin, ufunc, bound method, `lru_cache` wrapper, Cython function or SciPy uarray / multi-ufunc function, and functions that read or write files, download or run code (NumPy's `save`, `load`, ..., `scipy.io`, `sklearn.datasets`; see `SECURITY.md`), even from a trusted module (`DeserializationError`; `SerializationError` at save) |

## Metadata

| Field | Type | Meaning |
|---|---|---|
| `producer_name` | `str` | Tool that wrote the file (`"openmodels"`). |
| `producer_version` | `str` | That tool's version. |
| `domain` | `str` | Framework the file targets: `"sklearn"`. |
| `domain_version` | `str` | scikit-learn version of the file; a different installed version warns. |
| `packages` | `dict` | `{package: version}` of every package with classes in the file; differences warn. |
| `openmodels_format_version` | number | `4.2`; a newer version than supported warns. |
| `created_at` | `str` | ISO 8601 UTC time of `serialize()`. |
| `dependency_versions` | `dict` | Writer's runtime (`python`, `numpy`, `scipy`). Not checked. |
| `fingerprint` | `dict` | Since 4.2: `{"algorithm": "sha256", "value": hex}`, the content's fingerprint (see below). Checked on load. |
| `inputs` | `dict` | Since 4.2, optional: input feature names and dtypes declared at save (see below). Not checked on load. |
| `verification` | `dict` | Since 4.2, optional: rows and the outputs the model gave for them, `{"inputs", "outputs", "rtol", "atol"?}`, rerun on load. See [Self-verifying files](verification.md). |
| `title`, `description`, `license` | `str` | Optional, user-supplied. See "What user metadata may hold" below. |
| `author` | `dict` | Optional: `{"name", "email"}`. |
| `metrics` | `dict` | Optional: e.g. `{"accuracy": 0.94}`. |

Optional fields are passed as `serialize(..., metadata={...})` or `save(..., metadata={...})`.

`fingerprint`, `inputs` and `verification` are openmodels' own only in files of format 4.2 or
newer. Before 4.2, user metadata could use these names, so in an older file they're user
metadata: shown as such, but not checked, verified or used as declared inputs.

### Declared inputs and the signature

A model's contract, what it takes and returns, is mostly in the file already: `n_features_in_`,
`feature_names_in_` and `classes_` are fitted attributes, and the classes give the task and
methods. `openmodels.signature(path_or_model)` derives it from the document, without loading
it, so it works on every openmodels file, those saved before it existed included:

```python
>>> openmodels.signature("model.json")
{"fitted": True,
 "inputs":  {"n_features": 1000, "feature_names": ["4000.0", "3997.0", "..."], "dtype": "float64"},
 "outputs": {"task": "classification", "classes": ["fail", "pass"],
             "methods": ["predict", "decision_function"],
             "conditional_methods": ["predict_proba", "predict_log_proba"]}}
```

| Key | Content | From |
|---|---|---|
| `fitted` | Whether the model is fitted. An unfitted model's `methods` are what it will have once fitted. | the root has `attributes` |
| `inputs.n_features` | Number of input columns. | `n_features_in_` of the first estimator recording it (a pipeline's first step) |
| `inputs.feature_names` | Column names, in order, as strings. | `feature_names_in_` (fitted on a DataFrame with string columns), or declared |
| `inputs.dtype`, `inputs.dtypes` | The dtype of every column, or one per column when they differ. | declared |
| `outputs.task` | `"classification"`, `"regression"`, `"clustering"`, `"outlier_detection"`, `"density_estimation"` or `"transformation"`. | the class's scikit-learn mixins (a pipeline's last step; a search's best estimator; what a wrapper such as `RFE` wraps) |
| `outputs.classes` | Class labels, in the order of `predict_proba`'s columns. | `classes_` |
| `outputs.methods` | Which of `predict`, `predict_proba`, `predict_log_proba`, `decision_function`, `transform`, `inverse_transform`, `score_samples` the model always has. | its class |
| `outputs.conditional_methods` | Those it has depending on its params or steps, e.g. `SVC.predict_proba` with `probability=True`. | its class |

Only what the file can't tell is stored, in `metadata.inputs`, and only when declared at save:

```python
manager.save(model, "model.json", feature_names=wavenumbers, input_example=X[:2])
```

- `feature_names`: for a model fitted on an array, which doesn't keep column names, e.g. a
  spectral model's wavelengths or wavenumbers. Stored as strings. Not stored again for a model
  that has `feature_names_in_`.
- `input_example`: a few rows; stores their `dtype` (or `dtypes`, for a DataFrame with mixed
  types). The rows aren't stored.

Both are checked against the fitted model: a different number of features, or names other than
the ones it was fitted with, is a `SerializationError`. `metadata.inputs` is part of the content,
so it's covered by the fingerprint.

`openmodels.check_input(path_or_model, X)` checks data against the signature before predicting.
It raises `InputMismatchError` listing every mismatch: the wrong number of features, a 1-D
sample, missing, extra or reordered columns (with a DataFrame), and text where numbers are
expected (with declared dtypes). For an unfitted model it checks only that X is 2-D, and warns.

When every name on both sides is a number (wavelengths, wavenumbers), names are compared as an
axis: `4000`, `"4000"` and `"4000.0"` are the same point, and differences within float noise
(1e-9 of the largest value) are ignored. A real difference is described in the axis's terms,
which scikit-learn doesn't notice at all when the number of points is the same:

```text
the axis is shifted by -100: 3900 to 900 (1000 points), the model expects 4000 to 1000 (1000 points)
the axis is reversed: 1000 to 4000 (1000 points), the model expects 4000 to 1000 (1000 points)
the axis differs from position 500: 2498.998498, the model expects 2498.498498
```

The same comparison checks `feature_names` against a model fitted on a DataFrame at save.

## Encodings

| Encoding | Notes |
|---|---|
| JSON | Tuples become lists. Non-finite floats are written as `NaN`/`Infinity`, which strict JSON parsers reject. |
| Pickle | The dict as is, tuples included. |
| msgpack, YAML | Tuples become lists. |

## Canonical form and fingerprint

Since 4.2, every saved file stores `metadata.fingerprint`: a SHA-256 over the file's content that
doesn't depend on the encoding, on when the file was written, or on the writer's versions. The
same model saved as JSON, YAML, msgpack or pickle, today or next year, has the same fingerprint;
changing any coefficient, param or covered metadata changes it.

**What's covered.** The whole document except four root `metadata` fields: `created_at`,
`dependency_versions`, `producer_version` and `fingerprint` itself. User metadata (`title`,
`description`, ...) is covered, so editing it by hand changes the fingerprint too.

**What user metadata may hold.** Since the fingerprint is computed over canonical JSON, user
metadata holds only what JSON holds, in every format: strings, numbers, booleans, null, lists,
and objects whose keys are strings, at every level. Writers refuse anything else, even in YAML
or msgpack, which could store more: a date (store it as an ISO string), or an integer, boolean
or null key (JSON would turn it into a string, so the formats would store different
documents). The keys `inputs`, `verification` and `fingerprint` are written by openmodels
only; user metadata can't set them.

**How it's computed.**

1. Take the document as a dict (what `serialize()` builds, or what any encoding reads back) and
   remove the four fields above from the root `metadata`.
2. Encode it as **canonical JSON**:
   - object keys sorted by Unicode code point, at every level;
   - no whitespace between tokens (`,` and `:` only);
   - strings escaped as JSON requires (`"`, `\`, control characters as `\n`, `\t`, ... or
     `\u00XX` in lowercase hex), every other character written as itself;
   - integers in decimal, exactly, whatever their size;
   - floats in their shortest form that reads back as the same double, as Python's `repr`
     writes them: positional with at least one digit after the point (`1.0`, `0.001`) when the
     decimal exponent is from -4 to 15, otherwise `d.ddde+XX` / `d.ddde-XX` with at least two
     exponent digits (`1e-07`, `1e+16`); `-0.0` keeps its sign; non-finite values are written
     `NaN`, `Infinity` and `-Infinity`, as openmodels' JSON files already write them;
   - `true`, `false`, `null`; arrays and tuples as `[...]`.
3. Hash the UTF-8 bytes with SHA-256; `value` is the lowercase hex digest.

This isn't RFC 8785 (JCS): JCS writes `1.0` as `1`, can't write integers above 2^53 exactly,
and has no non-finite numbers, all of which model files need.

**On load**, a file with `metadata.fingerprint` is checked before anything is built from it. A
mismatch raises `FingerprintError` (a `DeserializationError`): the file was changed after it was
saved, or damaged. A file without the field (every file before 4.2, and other tools' files)
loads as before. A file naming an algorithm other than `sha256` loads with a warning, unchecked.
The fingerprint detects accidental or careless changes; it isn't a signature, since whoever edits
a file can also recompute or remove it.

**Canonical output.** `serialize(..., canonical=True)` and `save(..., canonical=True)` write the
same bytes for the same model, in any process: `created_at` is left out and keys are sorted. JSON
is then exactly the canonical JSON above (with the fingerprint included); YAML and msgpack sort
their keys. Pickle has no canonical output. `openmodels.fingerprint(...)` computes the value for
a model, a document, serialized data or a file; it refuses pickle data and files, since reading
them runs code (unpickle a trusted one yourself and pass the document).

## Format versions

openmodels reads every earlier version. The version is a number: the major part changes
when the layout or the meaning of fields changes, the minor part when new type tags or keys
appear. A reader warns on any version newer than its own.

| Version | Written by openmodels | Differences |
|---|---|---|
| 4.2 | 0.4.0 | Current. |
| 4.1 | 0.3.0, 0.3.1 | As 4.2, without `metadata.fingerprint`, `metadata.inputs` and `metadata.verification`. |
| 4 | 0.2.3, 0.2.4 | As 4.1, without the `partial`, `cv_splitter`, `_Scorer`, `Generator`, `SGDOptimizer`/`AdamOptimizer` and `set`/`frozenset` tags and the sparse `format`/`container`/`blocksize` keys: sparse values are always CSR matrices. Empty arrays such as `(0, 5)` are written as `[]` and load as `(0,)`; 0.2.x readers don't know the 4.1 `{"shape", "dtype"}` form, so they still mis-read these arrays. |
| 3 | 0.2.2 | As 4, plus: no `estimator_package` (classes resolved by name); dict values untyped (`"dict"` only), non-string keys in an `__openmodels_dict__` envelope; no per-element dtypes for lists of arrays; `np.bool_` tagged `bool`. |
| 2 | 0.2.0, 0.2.1 | As 3, plus: `producer_version` is the scikit-learn version; `producers` instead of `packages`; no `domain_version`. |
| 1 | 0.1.0 and its alphas | As 2, plus: no `metadata`, its fields are top-level keys of every node. No `openmodels_format_version` (alphas) means version 1. |

Some files from versions 1-3 load with less than the original model, because the state was never
stored. Saving such a model again doesn't restore it; fit it again.

| Model | Result of loading a version 1-3 file |
|---|---|
| `KernelDensity` fitted with `sample_weight` | Warns. Densities are computed as if unweighted. |
| `ColumnTransformer` | Warns. `transform` on arrays works; `transform` on DataFrames, `get_feature_names_out` and `set_output(transform="pandas")` fail. |
| A NumPy function from a submodule (e.g. `np.linalg.norm`) as a param | Raises `DeserializationError`: the file holds the name without its module. |

Files from versions 1-4 don't hold the state some estimators need to continue training
(`partial_fit`, or `warm_start=True` and `fit` again). They load and predict the same as before;
only resuming is affected, with no warning at load:

| Model | Resuming from a version 1-4 file |
|---|---|
| `MiniBatchKMeans`, `MiniBatchNMF`, `MiniBatchDictionaryLearning` (`partial_fit`) | Raises `AttributeError`. |
| `GradientBoosting*` (`warm_start`) | Raises `AttributeError`, except with `random_state=None`: then it resumes, drawing from NumPy's global generator, as the original does. |
| `HistGradientBoosting*` (`warm_start`) | Raises `AttributeError`. |
| `MLPClassifier`, `MLPRegressor` with `warm_start` and `early_stopping=True` | Raises `AttributeError`. Without early stopping, `warm_start` resumes the same as the original. |
| `MLPClassifier`, `MLPRegressor` (`partial_fit`) | Works, but starts a fresh optimizer, so it continues differently from the original. The same happens for version 4.1 files saved without `include_training_state=True`. |

openmodels 0.3.0 and earlier read version 4.2 files with a warning about the newer version, and
ignore `metadata.fingerprint`, `metadata.inputs` and `metadata.verification`: nothing else
changed, so they load them as they load 4.1 files, without checking or verifying them.

openmodels 0.2.3 and 0.2.4 read version 4.1 files with a warning, but load the new tags' values as
their saved JSON (a set as a list, a splitter as a dict) and every sparse value as a
`csr_matrix`. A model holding a `partial` (categorical `HistGradientBoosting*`) or a scorer object
as `scoring` doesn't load; they couldn't save one either.

openmodels 0.2.2 reads version 4 files with a warning, but loads typed dict values as plain JSON
and non-string keys as strings, and can't read per-element dtype lists.
