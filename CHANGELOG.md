# Changelog

All notable changes to the OpenModels project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.2] - 2026-12-18

### Changed

- The README's Command line section shows the `store`, `search` and `pull` commands the
  `hub` extra adds

### Fixed

- A `ClassifierChain` or `RegressorChain` saved on scikit-learn 1.7 or 1.8 with
  `base_estimator=` lost its estimator when loaded on 1.9 or later: the file's unset
  `estimator` (None) replaced it, with no warning, so `get_params()` showed `estimator=None`
  and `clone()` or refitting failed. The unset one is now dropped
- `openmodels.inspect()` and `openmodels inspect` reported a file with a malformed
  `metadata.fingerprint` (not `{"algorithm": str, "value": str}`) as fine, though loading,
  `verify` and `predict` refuse it. It's now a problem, so the command exits 1. A fingerprint
  in an algorithm this openmodels can't compute, which loading only warns about, is now a
  warning too instead of showing as "not stored"

### Security

- **`openmodels.fingerprint()` no longer unpickles its input.** In 0.4.0 it read pickle data
  (bytes starting with `0x80`, a `.pkl`/`.pickle` file, or `format_name="pickle"`) with
  `pickle.loads`, so fingerprinting an untrusted file could run code from it. It now refuses
  pickle with `UnsupportedFormatError`, as `inspect`, `verify`, `signature` and the command line
  already did. For a pickle you trust, pass the unpickled document:
  `fingerprint(pickle.loads(data))`

## [0.4.1] - 2026-12-17

### Added

- **`hub` extra**: `pip install "openmodels[hub]"` installs the
  [openmodels-hub](https://github.com/openmodels-dev/openmodels-hub) client
  (`openmodels-hub>=0.1,<1`), which adds the `store`, `search` and `pull` commands for model
  stores on GitHub. The library itself still needs no network and doesn't depend on it

### Changed

- A Hub command typed without the client installed (`openmodels pull ...`) now suggests
  `pip install "openmodels[hub]"` (was `pip install openmodels-hub`)

## [0.4.0] - 2026-12-16

### Added

- **scikit-learn 1.10 support**: tested on 1.6.1, 1.7.2, 1.8.0, 1.9.1 and 1.10.0. openmodels
  now requires `scikit-learn>=1.6.0,<1.11` (was `<1.10` in 0.3.1): each new minor version is
  allowed once it's tested. Trees with categorical splits (`categorical_features` on
  decision trees, extra trees, random and extra-trees forests) save and load in every format,
  with their encoder state; their categorical state is validated on load like the rest of a
  tree. Files from before 1.10 load on 1.10, and numerical-only trees from 1.10 load on older
  versions; a tree with categorical splits needs 1.10 or later. See `docs/format.md` for the
  `Tree` fields and "Loading across scikit-learn versions" (`docs/supported_models.md`) for
  what loads where
- **`openmodels predict MODEL DATA`**: runs a model on a data file from the shell. Loads it as
  `verify` does (fingerprint checked, verification rows rerun; `--no-verify` skips the rows),
  checks the data against its signature first (`--no-check` skips it; columns only in another
  order are reordered, and an axis written differently, `4000` for `4000.0`, is renamed), and
  writes the results with named columns (`prediction`, `proba_<class>`,
  `decision_<a>_vs_<b>` for one-vs-one, ...). Reads `.csv`, `.tsv`, `.npy`, `.parquet` or CSV on
  stdin, writes CSV on stdout or `.csv`, `.tsv`, `.json`, `.npy`, `.parquet`; `--method`
  (repeatable; `inverse_transform` runs alone, on data in the transformed space),
  `--id-column` (values kept as written), `--no-header`. Text is UTF-8 with `\n` line ends, on
  stdout too; files are written whole or not at all, and never over the model or the data.
  Option errors are reported before the model is read. pandas is optional (needed for text
  columns and Parquet). See `docs/cli.md`
- **`openmodels` command line** (also `python -m openmodels`): `inspect`, `signature`,
  `fingerprint [--check]`, `verify [--require]` and `convert`. `convert` re-encodes between
  openmodels formats without loading the model (the fingerprint is kept), and imports pickle and
  joblib files with `--trust-input`, and skops files (`pip install skops`). `--estimators
  MODULE:ATTR` registers third-party estimators (a list of pairs, a dict, or a function returning
  one). `fingerprint --check` passes only a fingerprint it could verify. Exit codes: 0 success, 1
  a check failed, 2 usage error. See `docs/cli.md`
- **Estimator plugins** (`openmodels.estimators` entry points): a package registers its
  estimators once, and files using them load without `custom_estimators` (or `--estimators`)
  when it's installed. Loaded lazily, only when a file names a class of the plugin's package
  (`estimator_package`), at most once per process; a plugin only registers its own package's
  classes; `custom_estimators` win; a broken plugin is a warning naming it. Files from format
  1-3 don't use plugins. `SklearnSerializer(discover_plugins=False)` and `--no-plugins` turn it
  off. `inspect` reports classes a plugin will provide without importing it, and errors for
  unregistered classes now say whether the package is installed or declares a plugin.
  `openmodels plugins [--load]` lists them. See `docs/plugins.md`
- **`openmodels.cli` entry-point group**: other packages add commands to `openmodels`. A plugin
  that fails is skipped with a warning
- **Content fingerprint.** Every saved file stores `metadata.fingerprint = {"algorithm":
  "sha256", "value": ...}`: the SHA-256 of the document's canonical JSON, leaving out
  `created_at`, `dependency_versions`, `producer_version` and the fingerprint itself. The same model
  has the same fingerprint in JSON, YAML, msgpack and pickle, and at any time; changing a
  coefficient, a param or covered metadata (user metadata included) changes it. Loading checks it
  before building anything and raises `FingerprintError` (a `DeserializationError`) on a
  mismatch; files without one load as before. `openmodels.fingerprint(...)` computes it for a
  model, a document, serialized data or a file. See "Canonical form and fingerprint" in
  `docs/format.md`
- `serialize(..., canonical=True)` / `save(..., canonical=True)`: the same model always gives the
  same bytes (no `created_at`, sorted keys; JSON without whitespace), for `json`, `yaml` and
  `msgpack`. Format converters opt in with a `serialize_to_canonical_format` static method
- `openmodels.integrity`: `canonical_json`, `compute_fingerprint`, `check_fingerprint`,
  `fingerprint_problem`, `content_bytes`
- **`openmodels.inspect(path_or_data)`**: what a model file holds and whether it will load,
  without loading it. Nothing the file names is imported and no object is built. The report has
  the estimator tree (pipeline steps by name, a forest's trees collapsed when printed), every
  class and function referenced and whether the serializer would accept it (`ok`, `problems`,
  `unresolvable`), warnings (an ambiguous class name in a file that doesn't record packages,
  version differences, a newer format), metadata, the fingerprint check, and the size of each
  param and attribute. Reads JSON, YAML and msgpack, given or detected; refuses pickle. Pass the
  serializer you'd load with to check against your `custom_estimators`. See "Inspecting a Model
  File" (`docs/inspect.md`)
- `openmodels.fingerprint` also takes a path given as a one-line `str`, and detects the format
- **`openmodels.signature(path_or_model)`**: what a model takes (`n_features`,
  `feature_names`, dtypes) and returns (`task`, `classes`, `methods`, `conditional_methods`),
  and whether it's `fitted`, derived from the document without loading it: works on files
  saved by any openmodels version. Inputs from the first step recording them, outputs from the
  last (a search's best estimator, what a wrapper wraps)
- **`metadata.inputs`**: `serialize`/`save` take `feature_names=` (a spectral model's wavelength
  axis, which an array-fitted model doesn't keep) and `input_example=` (stores the dtypes, not
  the rows), both checked against the model. Only what the model doesn't record is stored
- **`openmodels.check_input(path_or_model, X)`** raises `InputMismatchError` (a `ValueError`)
  listing every mismatch: feature count, 1-D input, missing/extra/reordered columns, text where
  numbers are expected. Numeric names (a spectral axis) are compared as numbers, so `4000` and
  `"4000.0"` match, and a mismatch is described as a shifted, reversed or different axis. Warns
  for an unfitted model. `inspect` shows the signature
- **Self-verifying files**: `save`/`serialize(..., verify=rows)` stores up to 20 rows and the
  model's outputs on them (`predict`, `predict_proba`, `decision_function`, `transform`,
  `score_samples`, `inverse_transform`; or `verify_methods=`) in `metadata.verification`, and
  loading reruns them: `VerificationError` (a `DeserializationError`) if an output differs
  beyond `verify_rtol` (default 1e-7; labels exactly), or if the rows can't be rerun.
  `verify="warn"` warns instead, `verify=False` skips; any other value is a `ValueError`.
  `openmodels.verify(path)` returns a `VerificationReport` without raising; `inspect` shows
  whether a file has rows. Opt-in only: the rows are stored in the file. See
  "Self-verifying files" (`docs/verification.md`)
- **Type hints for users**: the package ships a `py.typed` marker (PEP 561), so mypy, Pyright
  and IDEs check code that calls openmodels against its annotations instead of treating it as
  untyped (`import-untyped`)

### Changed

- **Wire format v4.2:** v4.1 plus the `fingerprint` metadata key and the optional `inputs`
  and `verification` keys. openmodels 0.3.0 and earlier load 4.2 files with their "newer format"
  warning and ignore them. These keys are openmodels' own only in 4.2 files: in older files,
  where `save(metadata=...)` could already use these names, they stay user metadata (not
  checked, verified or used as declared inputs)
- **`load`/`deserialize` rerun a file's verification rows by default** when it has them (only
  files saved with `verify=` do), raising `VerificationError` on a difference. `verify=False`
  skips it
- Loading a file saved with a newer scikit-learn than the running one warns when it drops a
  param the running version doesn't take (e.g. scikit-learn 1.10's `LogisticRegression(alpha=...)`
  on 1.9): the model may predict as saved, but `get_params()` doesn't show the param and
  fitting again can fail or differ. Loading on an older scikit-learn is best effort; unset params
  (None, `"deprecated"`, `"warn"`) and private helper classes don't warn
- A file edited by hand after it was saved (its metadata included) no longer loads: remove
  `metadata.fingerprint`, or load the original and save it again with the change. Computing the
  fingerprint costs about one more JSON encoding of the document on save and on load
- User `metadata` must be JSON-compatible in every format, as the fingerprint covers it: a value
  JSON can't hold (a `date`, for example), which YAML and msgpack used to store, now raises
  `SerializationError` naming the key. Store dates as ISO strings. Dict keys must be strings at
  every level: an integer key used to save to msgpack as a file that couldn't be loaded
- User `metadata` can't set `inputs`, `verification` or `fingerprint`, which openmodels writes
  and reads itself: they raise `SerializationError` naming the argument to use (`input_example`
  / `feature_names`, `verify`). A non-dict `metadata` raises it too
- Two kinds of model that another scikit-learn version silently gives other probabilities now
  raise `DeserializationError` on load, saying which version to use:
  - a `CalibratedClassifierCV` from the other side of scikit-learn 1.10, which changed what its
    calibrators read, unless its classifier and method give the same result either way
    (classifiers without `predict_proba`, and others). Where only extreme scores can differ, it
    loads with a warning;
  - a `LogisticRegression` or `LogisticRegressionCV` from before scikit-learn 1.8, which removed
    `multi_class`, fitted one-vs-rest on more than 2 classes (`multi_class="ovr"`, or
    `solver="liblinear"`), or with `multi_class="multinomial"` on 2.

### Fixed

- Functions of other callable types load as functions: SciPy's uarray functions
  (`scipy.fft.fft`, `dct`, ...), `scipy.special`'s multi-ufuncs and Cython functions, and
  `functools.lru_cache` wrappers (`scipy.fft.next_fast_len`). They saved without an error, but
  the loaded model held their `{"module", "name"}` dict, so e.g.
  `FunctionTransformer(func=scipy.fft.fft)` raised `TypeError` on its first `transform`. Files
  saved earlier load correctly now, under the same function allowlist and denylist. A callable
  of any other type that couldn't be loaded back as a function is refused at save
- A value whose type tag openmodels has no loader for (a crafted file, or one from a newer
  version) fails to load with `DeserializationError`; it used to load as its raw data, which the
  model then used in its place
- `IterativeImputer` works after loading, on every supported scikit-learn version: `transform`
  failed with `AttributeError`. Its empty-feature mask and value limits are now saved, and its
  imputation sequence is restored. In files saved by older openmodels versions the mask and
  limits are rebuilt; with `keep_empty_features=True` or `initial_strategy="constant"` they
  sometimes can't be, and loading warns to fit again. Below scikit-learn 1.10, where it's
  experimental, its files load whether or not `enable_iterative_imputer` was imported first.
- `SplineTransformer` works after loading on scikit-learn 1.10, files saved with older versions
  included: the `_unique_knot_mask` its `transform` reads is rebuilt from the knots.
- `LogisticRegressionCV` files load across scikit-learn 1.10, which made `C_` and `Cs_` read-only
  properties: a file saved before it failed to load there (`property 'C_' ... has no setter`).
  `alpha_` and `alphas_` are derived from them, and back for a 1.10 file loaded on an older
  version. `C_` and `Cs_` also survive saving and loading on 1.10, and the `l1_ratios=None`
  default of scikit-learn 1.7 and earlier, with which 1.10 can't predict, is converted.
- `LogisticRegression` and `LogisticRegressionCV` files from before scikit-learn 1.10 fit again on
  1.10 as they did: 1.10 removed `penalty`, so a model with `penalty="l1"` silently became an L2
  one, one with `penalty=None` gained a penalty, and scikit-learn 1.7's `l1_ratio=None` default
  was refused. Unfitted ones (e.g. inside a `GridSearchCV`) are converted too.
- `RidgeClassifier` and `RidgeClassifierCV` files load and predict across scikit-learn 1.8, which
  made `classes_` a plain attribute: older files failed on `predict` from 1.8 on, and newer ones
  failed to load before it, as `SparseCoder` files did. `openmodels.signature` also reports the
  classes of files saved before 1.8.
- `openmodels.signature` reports the input width (`n_features`) of a `SparseCoder` file saved
  before scikit-learn 1.8, alone or as a pipeline's first step: it's read from the `dictionary`
  param, since `n_features_in_` was a property then and isn't stored.
- More files load and predict on a scikit-learn version other than the one that saved them:
  - `SimpleImputer` and `IterativeImputer` from before 1.8 failed on `transform` from 1.8 on, and
    ones with a constant fill value from 1.8 on failed before it. An `IterativeImputer` with
    `initial_strategy="constant"` and an empty feature also failed across 1.8;
  - `SVC`, `NuSVC`, `SVR`, `NuSVR` and `OneClassSVM` fitted on sparse data failed to predict across
    1.9;
  - `ClassifierChain` and `RegressorChain` failed to load between 1.6 and 1.9 or later, which
    renamed `base_estimator` to `estimator`;
  - `SelectFromModel` over a `LogisticRegression` or `LogisticRegressionCV` from before 1.8 failed
    from 1.8 on. One from 1.8 or later with an L1 penalty could select other features before it;
  - `SparseCoder` from before 1.8 failed on `get_feature_names_out` from 1.8 on;
  - `LogisticRegressionCV.score` failed before 1.9 for a file from 1.9 or later.
- A `SplineTransformer` fitted on data with a constant feature can be loaded. It failed with
  `Invalid BSpline in the model file: Need at least two internal knots`.

## [0.3.1] - 2026-12-10

### Added

- `openmodels.utils.estimator_checks.make_check_data(estimator)`: the data the checks fit an
  estimator on (30 samples, 3 features, adjusted to its tags), to fit a model the estimator takes
  as a param on data of the same shape.

### Changed

- The estimator checks keep fitted the estimators an estimator holds as params, at any depth,
  instead of unfitting them as scikit-learn's `clone` does. An estimator that takes an already
  fitted model (an outlier detector wrapping a fitted PCA, `SelectFromModel(..., prefit=True)`)
  can now be checked: `fit` used to fail with `NotFittedError`. The fitted model is copied, never
  changed; everything else is cloned as before.
- When `check_estimators_openmodels` fails, the attributes it lists as not saved include those of
  the estimators the estimator holds, by their path (e.g. `model._scale`), not only its own.

### Fixed

- `docs/estimator_checks.md` said the check data has 2 features; it has 3.
- openmodels now requires scikit-learn below 1.10 (`>=1.6.0,<1.10`), which it doesn't support
  yet. With scikit-learn 1.10, tree models (decision trees, forests, gradient boosting, AdaBoost,
  bagging, `IsolationForest`, `RandomTreesEmbedding`) can't be saved or loaded, as their trees
  gained categorical splits, and `IterativeImputer` and `SplineTransformer` load without new
  private state they need (`_is_empty_feature`, `_unique_knot_mask`).

## [0.3.0] - 2026-12-06

### Added

- `openmodels.utils.estimator_checks`, for package authors: checks that an estimator works with
  openmodels, laid out like scikit-learn's `sklearn.utils.estimator_checks`. `check_estimator`
  and `parametrize_with_checks` run them all; `check_estimators_openmodels` saves and loads the
  fitted estimator in every installed format and compares every inference method;
  `check_inference_state_is_public` checks that inference needs only params and public fitted
  attributes ending in `_` (the convention openmodels relies on, and the usual reason the round
  trip fails); `check_inference_methods_known` makes sure a package's own inference methods are
  compared too. See "Making Your Estimators OpenModels-Friendly" (`docs/estimator_checks.md`)
- `SklearnSerializer(include_training_state=True)` also saves training state that's too large to
  save by default and only needed to continue training a loaded model (`partial_fit`,
  `warm_start`) exactly as the original would: an `MLPClassifier`/`MLPRegressor`'s optimizer
  (Adam's moment arrays or SGD's velocities, one or two more copies of the weights). With it,
  `partial_fit` on a loaded MLP continues exactly like the original; without it, it starts a fresh
  optimizer. Off by default, so files only for prediction stay the same size. Other estimators'
  training state is small and always saved
- Options sweep (`task test:sweep`, or `pytest -m sweep`): every estimator's string options and
  flipped booleans, one at a time, through save and load on every format, with the same output
  comparison as the inference parity test. It also resumes training (`partial_fit`, `warm_start`)
  on each option of the estimators whose training state is now saved, and compares the result
  with the original. Slow, so it's deselected by default and runs in the scikit-learn
  compatibility workflow

### Changed

- **Wire format v4.1:** same layout as v4, plus the new `partial`, `cv_splitter`, `_Scorer`,
  `Generator`, `SGDOptimizer`/`AdamOptimizer` and `set`/`frozenset` type tags and the sparse
  `format`/`container`/`blocksize` keys. `openmodels_format_version` is now `4.1` (a number: the
  minor part marks new tags or keys, the major part layout changes). openmodels 0.2.3 and 0.2.4
  load v4.1 files with a warning, but read the new values as plain JSON and sparse values as
  `csr_matrix`, and can't load a categorical `HistGradientBoosting*` or a model with a scorer
  object as `scoring` (they couldn't save either). A file whose format version isn't a number now
  warns instead of failing with a `TypeError`. See `docs/format.md`
- A param or attribute value openmodels has no handler for (e.g. an object from another package
  in a third-party estimator) is now refused at save, in every format, with a
  `SerializationError` naming the estimator, the attribute and the type:
  `Can't serialize MyRegressor.solver_ (mypackage._solvers.Solver): no handler for this type`. JSON,
  MessagePack and YAML failed with a raw `TypeError`; **pickle saved the object silently**, and
  the loaded model could break later. If you relied on that and the value is a NumPy, SciPy or
  scikit-learn type, open an issue so support can be added; otherwise fix the estimator so its
  fitted state follows the contract in "Custom & Third-Party Estimators"
  (`docs/supported_models.md`), which is new
- The oldest supported versions are now tested: Python 3.11 with scikit-learn 1.6.1, NumPy
  1.23.2 and SciPy 1.9.3 (scikit-learn compatibility workflow)

### Removed

- Python 3.10 support: openmodels now requires Python 3.11 or later (`requires-python =
  ">=3.11"`). Python 3.14 and 3.15 are now tested in CI and listed as supported
- `openmodels.serializers.base.DEFAULT_FUNCTION_ROOTS`. The packages a model file may take
  functions from are no longer one shared constant: each serializer builds its own set
  (`SklearnSerializer` allows numpy, scipy, scikit-learn and the packages of its registered
  `custom_estimators`, as before). To allow more, pass
  `SklearnSerializer(trusted_function_modules=[...])`. Loading behaves the same
- Test helpers in `openmodels/test_helpers.py` other than `roundtrip_fit`: `run_test_model`,
  `run_test_predictions`, `run_test_transformed_data`, `run_test_label_binarizer`, `fit_model`,
  `ensure_correct_sparse_format`, `assert_sparse_matrix_equal`, `create_test_data` and the
  `PredictorModel`/`TransformerModel`/`FittableModel` protocols. They served openmodels' own
  per-family smoke tests, which compared only `predict`/`transform` through JSON; the inference
  parity test, which compares every inference method in every format (now also on sparse and
  multiclass fits), replaces them

### Fixed

- With NumPy older than 1.25 (which scikit-learn 1.6–1.9 still allow), a model holding any
  Python function (a scorer, a `FunctionTransformer`'s `func`, a `score_func`, ...) saved without
  error but couldn't be loaded: `Invalid function in the model file: missing ['name']`. NumPy's
  array functions (`np.mean`) were plain Python functions then, so every function was saved as
  one. Functions are now saved by module and name there too. Also with old NumPy,
  `np.random.rand` and the other functions of `np.random` can now be saved, and a method of
  another `RandomState` is refused at save with the same error as any other bound method
- An empty array with a 0 dimension before its last one (`(0, 5)`, `(2, 0, 3)`) loaded with the
  wrong shape (`(0,)`, `(2, 0)`), in every format.
  It's now saved with its shape and dtype; `(0,)` and `(2, 0)` are saved as before. openmodels
  0.2.x reads these arrays wrong, as it always did
- A class from another package with the same name as a scikit-learn class (e.g. a
  `PLSRegression` of its own) got that class's list of private attributes to save. The lists now apply to
  scikit-learn classes and their subclasses only, and a subclass with another name (`MySVR(SVR)`)
  now gets its parent's list, so it predicts after loading
- Params holding a `set` or `frozenset` (e.g. `CountVectorizer(vocabulary={...})`) couldn't be
  saved to JSON or MessagePack, and a `frozenset` not even to YAML. They're saved as sorted
  lists and load back as the same type
- Sparse params and attributes in COO, LIL, BSR, DIA or DOK format couldn't be saved, and CSC
  matrices and every `*_array` came back as a `csr_matrix`. Every SciPy sparse matrix and array
  now loads back as its own class (and a BSR with its block size)
- A cross-validation splitter as `cv` (`GridSearchCV(..., cv=KFold(5, shuffle=True))`,
  `LogisticRegressionCV`, `RFECV`, stacking, ...) was saved as its repr text, so the loaded model
  couldn't be refitted. Every public `sklearn.model_selection` splitter now loads back as itself
  and gives the same splits; a file naming any other class is refused
- A `DistanceMetric` object as `metric` failed to save with an obscure encoder error, and with
  pickle it saved a file that couldn't be loaded. It now fails at save on every format, naming
  the equivalent that saves: the metric's name plus `metric_params`
- Loading a `KernelDensity` or `ColumnTransformer` saved before 0.2.3 now warns about the state
  those files never stored. A `KernelDensity` fitted with `sample_weight` loaded with no warning
  and silently returned unweighted densities; a `ColumnTransformer` failed later with a raw
  `AttributeError`. Saving such a model again doesn't restore the state: fit it again
- `TweedieRegressor` with `power` other than 0 returned a different `score()` after loading:
  `power` was saved as 0.0. Files saved earlier are corrected on load
- `GradientBoostingRegressor(loss="huber")` and `GradientBoostingClassifier(loss="exponential")`
  couldn't be loaded; since 0.2.4 the error wrongly called the file corrupt or crafted
- `GradientBoostingRegressor(loss="quantile")` and `HistGradientBoostingRegressor(loss="quantile")`
  couldn't be loaded: the quantile was saved as null. Files saved earlier now load too
- Gradient boosting and GLM losses are rebuilt from the estimator's params on load, as `fit`
  builds them, and their scikit-learn 1.9 array API arguments are no longer saved, so files
  saved with scikit-learn 1.9 load on older versions
- Continuing to train a loaded model (`partial_fit`, or `warm_start=True` and `fit` again) now
  gives the same model as continuing on the original, for every estimator that supports it (for
  MLP `partial_fit`, save with `include_training_state=True`). These couldn't, because training
  state they need wasn't saved; it is now:
  - `GradientBoostingClassifier`, `GradientBoostingRegressor` (`warm_start`): their random
    generator, also with `subsample` and `n_iter_no_change`. With `random_state=None` they draw
    from NumPy's global generator, as the original does
  - `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` (`warm_start`): the seed of
    the train/validation split and the generator `max_features` draws from; the early-stopping
    scorer is rebuilt from `scoring`
  - `MiniBatchKMeans`, `MiniBatchNMF`, `MiniBatchDictionaryLearning` (`partial_fit`, which raised
    `AttributeError`): their running counts and sums. A file whose `MiniBatchKMeans` cluster counts
    don't match its centers is refused at load (it would make `partial_fit` write past the end of
    an array)
  - `MLPClassifier`, `MLPRegressor` with `warm_start` and `early_stopping=True` (which raised
    `AttributeError`): their stopping counter; their best weights are linked to the current weights
    on load, as they are after an early-stopping fit

  Files saved earlier don't hold this state: they load and predict the same, but resuming them
  raises `AttributeError` (except gradient boosting with `random_state=None`), so fit them again.
  See "Resuming Training" in `docs/supported_models.md`
- `OneHotEncoder` and `OrdinalEncoder` with `min_frequency` or `max_categories` couldn't
  `transform` after loading: which categories are infrequent wasn't saved. Files saved earlier
  can't be repaired (that depends on the training data) and now warn on load: fit them again
- `LabelPropagation` and `LabelSpreading` with `kernel="knn"` couldn't predict after loading.
  Files saved earlier work too
- `CalibratedClassifierCV(method="temperature")` (scikit-learn >= 1.8) couldn't be loaded
- `SVC`, `NuSVC`, `SVR`, `NuSVR` and `OneClassSVM` with `kernel="precomputed"` couldn't predict
  after loading. Files saved earlier work too
- `HistGradientBoostingClassifier`/`Regressor` with categorical features couldn't be saved.
  Functions wrapped in `functools.partial` with keyword arguments (e.g. a
  `FunctionTransformer`'s `func`) can now be saved; the function is loaded under the same
  allowlist as any other. A partial with positional arguments is refused at save (pass them as
  keywords) and in a file (see Security)
- A scorer object as `scoring` (`GridSearchCV(..., scoring=make_scorer(fbeta_score, beta=2))`,
  `get_scorer("roc_auc")`, a dict of them, `LogisticRegressionCV`, `RidgeCV`,
  `TunedThresholdClassifierCV`, ...) couldn't be saved. It's saved as its metric function (loaded
  under the function allowlist), sign, kwargs and response method, and rebuilt with
  `make_scorer`. Scorer subclasses and scorers with a metadata request are refused at save.
  `TunedThresholdClassifierCV`'s internal curve scorer is now rebuilt from `scoring` on load
- Loading a model that uses a scikit-learn class the installed scikit-learn doesn't have (e.g.
  temperature calibration on scikit-learn < 1.8) now says so, instead of suggesting
  `custom_estimators`
- A malformed value in a model file (a missing field, or the wrong kind of value for its type,
  e.g. a sparse matrix without `indices` or a slice that isn't a dict) failed with a raw
  `KeyError`, `AttributeError` or `TypeError`, or, for a slice, loaded as `slice(None)`. It now
  raises a `DeserializationError` naming the type and what's wrong, e.g.
  `Invalid sparse matrix in the model file: missing ['indices', 'indptr', 'shape']`. A saved type
  without its name no longer loads as `float`. The same goes for malformed masked arrays (a
  search's `cv_results_` columns), partials, scorers and cross-validation splitters (e.g.
  `KFold(n_splits=1)` in a file)
- A structured dtype value (e.g. `np.dtype([("a", "f4")])` as a param) couldn't be loaded
- Empty arrays inside a `Bunch` (e.g. `(0, 5)`) still loaded with the wrong shape; they now keep
  it, as in a dict
- A dict keyed by `np.longlong`, `np.ulonglong` or `np.longdouble` values saved on Linux, where
  NumPy names their types that way, couldn't be loaded
- An object array of estimators that isn't 2-D (e.g. a 1-D array in a custom estimator's
  fitted state) couldn't be saved. It's saved with its shape and loads back as the same array;
  2-D arrays (gradient boosting's `estimators_`) are saved as before

### Security

- A crafted JSON, MessagePack or YAML file could set a `RandomState` (a `random_state=` param, or
  state such as `random_state_`) to a position outside its buffer, which NumPy doesn't check:
  drawing from it, e.g. refitting the loaded model with `clone(loaded).fit(...)`, read memory
  outside the buffer or crashed the process. Every field of a saved `RandomState` is now checked
  on load, and so is every field of the new `Generator` type
- A crafted JSON, MessagePack or YAML file could make using the loaded model write a file at a
  path of the file's choosing: a file chooses some arguments of the functions a model calls (a
  `FunctionTransformer`'s `kw_args`), and allowed packages have functions that write files, e.g.
  `FunctionTransformer(func=sklearn.datasets.dump_svmlight_file, kw_args={"f": path})` wrote
  `path` on `transform` (also in 0.2.x). 0.3.0's `functools.partial` support would have added
  `np.save`, and `np.load(..., allow_pickle=True)` on a planted file, through positional
  arguments. Functions that read or write files, download, load libraries or run code are now
  never loaded from a model file, nor saved: NumPy's file functions (`save`, `load`, `savetxt`,
  `loadtxt`, `genfromtxt`, `fromfile`, ...), `numpy.ctypeslib`, `numpy.f2py`, `numpy.testing`,
  `scipy.io`, `scipy.datasets`, `scipy.sparse.save_npz`/`load_npz`, `sklearn.datasets` and
  scikit-learn's test utilities. A partial's positional arguments are never loaded either. See
  "Functions referenced by a model" in `SECURITY.md`

## [0.2.4] - 2026-12-01

### Security

- A crafted JSON, MessagePack or YAML file could load without error and then crash the Python
  process, hang it, or make scikit-learn read or write memory outside its arrays at `predict`
  (or `partial_fit`). scikit-learn's compiled code trusts the shapes and indices of fitted state,
  and openmodels restored that state without checking it. Loading now checks it and raises
  `DeserializationError` for:
  - tree nodes (`DecisionTree*`, `ExtraTree*`, forests, `GradientBoosting*`, `Bagging*`,
    `IsolationForest`, `HistGradientBoosting*`): child indices must come after their node and be
    below the node count (which also rules out cycles), leaves must use the expected sentinels,
    split features must be columns of the input the estimator validates, categorical bitset
    indices must be in range, and node values must match the node count
  - libsvm models (`SVC`, `NuSVC`, `SVR`, `NuSVR`, `OneClassSVM`): `_n_support`, `support_`,
    `support_vectors_`, `_dual_coef_`, `_intercept_`, `_probA` and `_probB` must have consistent
    shapes, and a precomputed kernel's `support_` must index training samples
  - `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`: centers must be `n_features_in_` wide
  - neighbors estimators: `_fit_X` must be `n_features_in_` wide
  - `GradientBoosting*`: the number of trees per stage must match the init step's output width
  - `Birch`: the leaf chain must not contain a cycle
  - every SciPy sparse matrix (e.g. a `sparsify()`d `coef_`): column indices must be in range

  Files saved by openmodels from fitted models load as before. Pickle files remain unsafe to load
  from untrusted sources

### Fixed

- `BisectingKMeans` couldn't be saved with `format_name="yaml"`

## [0.2.3] - 2026-10-07

### Security

- **Breaking:** functions referenced by a model file (e.g. a `SelectKBest` `score_func` or a
  `FunctionTransformer` `func`) are no longer imported from whatever module the file names. A
  function is only returned if it's a plain function, builtin or NumPy ufunc from an
  already-imported module of numpy, scipy, scikit-learn or a registered custom estimator's
  package, and if the module it's defined in (its `__module__`) is one of those too, so a
  re-export such as `sklearn.datasets._base.makedirs` (`os.makedirs`) is refused; private
  names and `__main__` are refused. Anything else raises
  `DeserializationError`. Files referencing your own functions need the new
  `SklearnSerializer(trusted_function_modules=[...])`, which also allows importing those modules
- A Gaussian-process kernel's `kernel_type` read from a file must now name a `Kernel` class;
  before, any callable in `sklearn.gaussian_process.kernels` could be called with the file's
  parameters
- A SciPy distribution read from a file must now name a `scipy.stats` distribution generator;
  before, a crafted file could make loading call any public `scipy.stats` function (e.g.
  `describe`) with arguments of its choosing

### Changed

- **Wire format v4:** every estimator node records `estimator_package` (the class's top-level
  package) next to `estimator_class`, and classes are resolved by `(package, class name)`.
  Files without it (v1-v3) resolve by bare name as before, now warning when the name is
  ambiguous. Dicts whose values need restoring are typed per key, and non-string keys (e.g.
  `class_weight={0: 1.0}`) are saved as text with their types next to the value types, instead
  of a keys/values envelope (see the fix below). openmodels 0.2.2 still loads v4 files but
  doesn't know these types: dict values load as plain JSON, as they always did, and non-string
  keys as strings, so such a `class_weight` model predicts but can't be refitted there.
  `openmodels_format_version` is now `4`. See `docs/format.md`
- `roundtrip_fit()` test helper (`openmodels/test_helpers.py`): after `fit`, every attribute the
  fit created or replaced now takes the loaded copy's value, and is **deleted** if the loaded copy
  lacks it. Before, only attributes openmodels saved were copied back, so state it failed to
  save stayed on the instance and tests couldn't notice. Constructor parameters and attributes
  the fit left untouched (e.g. the `set_output` configuration) are kept as before

### Fixed

- A registered custom estimator sharing a scikit-learn class's name (e.g. chemotools'
  `MinMaxScaler`) silently replaced it on load, giving a model with different output. Both now
  coexist, also inside one `Pipeline`, and so do two custom classes with the same name
- `metadata.packages` listed a custom estimator's package for models that only used the
  scikit-learn class with the same name
- An unknown estimator class raised a bare `KeyError`; it now raises
  `UnsupportedEstimatorError`. A nested unknown estimator (e.g. a `Pipeline` step) used to load
  silently as a raw dict; it now raises too
- Composite models (`Pipeline`, `FeatureUnion`, `ColumnTransformer`) saved with
  `format_name="pickle"` loaded with raw-dict steps and couldn't predict; `VotingClassifier`/
  `StackingClassifier` predicted, but their `estimators` param held raw dicts, breaking
  `clone()`. The same happened when deserializing a `serialize()` result directly. Pickle files
  written by earlier versions now load correctly
- `KNeighborsRegressor`/`RadiusNeighborsRegressor` couldn't predict after load when fitted with
  a tree (the default for dense data), and every neighbors estimator using a non-euclidean
  metric with `kd_tree`/`ball_tree` returned different neighbors after load. The search tree
  is now rebuilt on load from the estimator's own state, exactly as scikit-learn builds it;
  files written by earlier versions benefit too
- `run_test_model` test helper (`openmodels/test_helpers.py`): when sparse data was given, it
  refitted the same instance on it and round-tripped only that sparse fit, so the dense fit
  (e.g. neighbors search trees) was never tested - which hid the neighbors bug above. Dense and
  sparse fits are now round-tripped separately, each on its own clone, and the caller's model
  is no longer fitted
- NumPy types passed as parameters were loaded as Python `float`, silently changing the model:
  `CountVectorizer`'s default `dtype=np.int64` produced float64 counts after load, and e.g.
  `OneHotEncoder(dtype=np.float32)` produced float64 output. They now load as the original
  NumPy type, including from files written by earlier versions. An unknown type name still
  loads as `float`, but now with a `UserWarning`
- Functions passed as parameters: NumPy ufuncs (e.g. `FunctionTransformer(func=np.log1p)`,
  `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`) loaded as raw dicts and
  failed at `transform`; SciPy ufuncs such as `scipy.special.expit`/`logit` couldn't be saved at
  all; and NumPy array functions other than mean/median/max/min/sum (e.g. `np.std`, `np.clip`,
  `np.linalg.norm`) were saved but could never be loaded. All of these now load as the original
  function, including files written by earlier versions (except submodule functions such as
  `np.linalg.norm`, whose module older files didn't record). Builtins like `abs` now raise a
  clear `DeserializationError` (they're outside the function allowlist; opt in with
  `trusted_function_modules`), and a callable that can't be located now fails at save with
  `SerializationError` instead of `AttributeError`
- SciPy distributions (e.g. in `RandomizedSearchCV(param_distributions=...)`) always loaded as
  raw dicts, and discrete ones (`randint`, `poisson`) couldn't be saved at all. Both now
  round-trip, inside `param_distributions` as a dict or a list of dicts, including continuous
  ones in files written by earlier versions
- Neighbors estimators fitted with a `BallTree` (`algorithm="ball_tree"`, or `auto` with metrics
  such as `haversine`) couldn't be saved (`TypeError`). They now save and load, including inside
  `Isomap`/`LocallyLinearEmbedding`; the tree is rebuilt on load rather than stored
- `RadiusNeighborsTransformer` didn't save its training data, so brute-force models couldn't
  `transform` after load and non-euclidean `kd_tree` ones gave wrong results
- `KernelDensity` couldn't be used after loading in any configuration: its search tree was
  restored under the wrong attribute name, without its metric or sample weights, and a
  `ball_tree` one couldn't be saved. It now round-trips exactly. Weighted models saved by earlier
  versions load with uniform weights, since their weights were never saved
- Gaussian-process kernels other than `RBF`, `WhiteKernel`, `Sum`, `Product`, `ConstantKernel`
  and `DotProduct` (e.g. `Matern`, `RationalQuadratic`, `Exponentiation`, `PairwiseKernel`)
  loaded as raw dicts when used at top level, breaking `GaussianProcessRegressor`/`Classifier`
  and `KernelRidge`; kernels with array hyperparameters (a fitted anisotropic `RBF`) or lists of
  kernels (`CompoundKernel`) couldn't be saved. All now round-trip; an unknown or abstract
  kernel type raises `DeserializationError`
- A `ColumnTransformer` couldn't `transform` pandas DataFrames after loading, so a fitted
  `Pipeline` starting with one couldn't `predict`; `get_feature_names_out` and
  `set_output(transform="pandas")` failed for any input. Its private column index map is now
  saved; files written by earlier versions need to be re-saved
- Any `slice` value (e.g. `ColumnTransformer` columns given as `slice(0, 2)`) crashed on load;
  slices inside dicts (such as `output_indices_`) now come back as slices too
- `make_column_selector` column selections can now be saved, including NumPy dtype classes
  such as `np.number`
- `SerializationManager.serialize/deserialize/save/load` now raise
  `SerializationError`/`DeserializationError` (with the original exception as the cause) for
  malformed input or unserializable models, as documented, instead of `KeyError`,
  `AttributeError` or `TypeError`. Library errors such as `UnsupportedEstimatorError` are
  unchanged
- `custom_estimators=[("Name", cls), ...]` (a list of pairs, as documented) registered nothing;
  it now works, alongside the existing forms
- Methods other than `predict`/`transform` failed on loaded models because private state wasn't
  saved:
  - `HistGradientBoostingClassifier.predict_proba` (so a soft `VotingClassifier` containing one
    couldn't `predict`), and `staged_predict*` for both HistGradientBoosting estimators;
  - `LinearDiscriminantAnalysis.transform`;
  - `get_feature_names_out` for 24 estimators, including `KMeans`, `Birch`, `Nystroem`,
    `RBFSampler`, the random projections, `PLS*`/`CCA`, `Isomap` and `Stacking*`, so a
    `Pipeline` using one of them couldn't `predict` with `set_output(transform="pandas")`;
  - `HDBSCAN.dbscan_clustering`.

  The HistGradientBoosting and LDA state is rebuilt on load, so files written by earlier
  versions work too. For `get_feature_names_out` and `HDBSCAN`, re-save older files
- A loaded `KNNImputer` couldn't impute: `transform` failed on any data with missing values.
  Re-save older files
- A loaded `OneClassSVM` fitted on sparse data couldn't `predict`. Re-save older files
- `transform` on a loaded `NMF` re-created private state it needed, changing the model as a side
  effect; that state is now saved
- `score` on a loaded `GridSearchCV`/`RandomizedSearchCV` raised `AttributeError`, and a search
  with several metrics (`scoring` as a list or dict) couldn't be saved at all. `scorer_` is now
  rebuilt on load from `scoring`, as `fit` builds it, so files written by earlier versions work
  too. A `scoring` given as a scorer object (`make_scorer(...)`) still can't be saved
- Tuple-valued params came back as lists, which scikit-learn rejects for tuple-only params, so
  some loaded models couldn't be fitted again (e.g. in cross-validation, or when retraining a
  loaded pipeline): `MinMaxScaler`, `RobustScaler`, `CountVectorizer`, `TfidfVectorizer` and
  `HashingVectorizer` with default settings, `PatchExtractor` with a `patch_size`, and
  `SpectralBiclustering` with a tuple `n_clusters`. Params that scikit-learn declares
  tuple-only are now restored as tuples, for files written by earlier versions too
- Values inside string-keyed dicts loaded as plain JSON: arrays and tuples came back as lists,
  NumPy scalars as Python ones, and estimators as raw dicts. This affected e.g.
  `FunctionTransformer(kw_args=...)`, a search's `cv_results_` (whose arrays came back as lists
  and its masked `param_*` columns as lists with `None`), and `Voting*`/`Stacking*`'s
  `named_estimators_`, which was a dict of raw dicts instead of a `Bunch` of estimators. These
  values are now typed per key and restored exactly, including in dicts with non-string keys;
  re-save older files. Tuple dict keys, which saved but failed on load, now raise
  `SerializationError` at save; so does a dict holding keys with the same text (`1` and `"1"`)
- NumPy scalar values (e.g. `Ridge(alpha=np.float32(0.5))`, or an `np.int64` class label)
  loaded as Python `float`/`int`; only `np.float64` kept its type. Every NumPy integer and float
  scalar type now loads as itself, for files written by earlier versions too. `np.bool_` values
  are now tagged `"bool_"` (NumPy 2 names the type `"bool"`, like Python's), so they load as
  `np.bool_`; earlier readers load them as Python `bool`, as before
- Lists of arrays lost their dtypes: a `float32` `MLPRegressor`/`MLPClassifier` loaded with
  `float64` `coefs_`/`intercepts_` and predicted `float64`. Such lists now record one dtype per
  array, but only when the values alone would rebuild an array with another dtype, since
  openmodels 0.2.2 can't read that list: it still reads every file it read correctly before.
  Re-save older files
- Bound methods passed as parameters (e.g. `FunctionTransformer(func=np.random.rand)`) loaded
  as raw dicts, so the model failed only when called. Methods a module exposes by name, such as
  `np.random.rand`, now load as themselves (the function allowlist applies). Methods of an
  object (a fitted estimator's `fit_transform`, your own instance's or class's methods, a
  `RandomState` you created) lose that object when saved by name, so `serialize()` now raises
  `SerializationError` for them; files written by earlier versions holding one raise
  `DeserializationError` on load
- With scikit-learn 1.6, a fitted `ColumnTransformer` whose columns are selected by name (e.g.
  fitted on a pandas DataFrame) or by boolean mask couldn't be saved: `SerializationError:
  Object of type _RemainderColsList is not JSON serializable`. Any `collections.UserList` is now
  saved, and loads, as its plain list

### Added

- `docs/supported_models.md`: "Resuming Training" section. Continuing to train a loaded model
  (`partial_fit`, `warm_start`) works for most estimators; the MiniBatch estimators, MLP
  `partial_fit` and gradient boosting `warm_start` can't resume yet (planned for 0.3)

## [0.2.2] - 2026-09-22

### Changed

- **Wire format v3:** `metadata.producer_name`/`producer_version` now follow ONNX and name the
  tool that wrote the file - `"openmodels"` and its version for files written by
  `serialize()`, or another writer's own name/version (e.g. an R exporter). In v1/v2 they held
  the outermost model's package and, always, the scikit-learn version, which paired mismatched
  values for a third-party root model and left non-Python writers nothing honest to write.
  scikit-learn's version moved to a new `domain_version` field, which the deserialize-time
  version check now reads (falling back to `producer_version` only for v1/v2 files).
  `openmodels_format_version` is now `3`. See `docs/format.md`
- `metadata.producers` renamed `metadata.packages`, and it now always includes `sklearn`, even
  when the tree has no scikit-learn estimator class. v2 files' `producers` are still read
- The scikit-learn version check now skips an `"unknown"` version instead of warning
- `metadata.openmodels_version` removed from v3 files: `producer_version` (with
  `producer_name: "openmodels"`) records the same release. It was never read on deserialize

### Added

- Deserialize now also warns (never fails) when a non-scikit-learn package listed in
  `metadata.packages` is installed at a different version than the one recorded
- `metadata.dependency_versions` now also records the Python interpreter version (`"python"`,
  from `platform.python_version()`) - informational only, not checked on deserialize
- `docs/format.md`: "Files written by other tools" section describing how a non-openmodels
  writer should fill `metadata`

## [0.2.1] - 2026-09-14

### Fixed

- `TESTED_VERSIONS` in `sklearn_serializer.py` was missing scikit-learn 1.9.1, which had
  already been added to the README compatibility matrix and CI workflow in 0.2.0. This caused
  `SklearnSerializer` to emit a spurious "untested version" warning under scikit-learn 1.9.1
  despite it being fully tested and supported.

## [0.2.0] - 2026-09-14

### Changed

- README/docs compatibility matrix now lists scikit-learn 1.9.1 (up from 1.9.0); full test suite
  verified passing against it
- **Breaking (wire format):** `producer_version`, `producer_name`, `domain`,
  `openmodels_format_version`, and `openmodels_version` moved from flat top-level keys into a
  single `metadata` dict, present exactly once at the root of the serialized dict instead of
  being duplicated on every nested/composite sub-estimator (a `Pipeline` step, a
  `VotingClassifier`'s `estimators`, ...). `openmodels_format_version` is now `2`; files written
  with the old flat shape (version `1`) still deserialize correctly. See `docs/format.md`

### Added

- `SerializationManager.serialize()`/`.save()` now accept an optional `metadata` dict, merged
  into the serialized model's root-level `metadata` object - e.g. `title`, `description`,
  `author: {name, email}`, `license`, or free-form `metrics` - without overriding the autofilled
  producer/format fields
- New autofilled `metadata` fields: `created_at` (ISO 8601 UTC timestamp), `dependency_versions`
  (`numpy`/`scipy` versions at serialize time), and `producers` (`{package: version}` for every
  package contributing an estimator class anywhere in the tree, not just the outermost one - e.g.
  both `sklearn` and a registered third-party package for a mixed `Pipeline`)
- Two new format converters, sharing the exact same serialized dict every other format
  already used: `MsgpackConverter` (`format_name="msgpack"`) - a binary format with the same
  safe, no-code-execution data model as JSON, for large models where JSON's text encoding is
  too slow or too large - and `YAMLConverter` (`format_name="yaml"`) - for hand-editing or
  diffing a model's `metadata` cleanly, using only `yaml.safe_load`/`safe_dump`. Both require
  an optional extra (`pip install openmodels[msgpack]` / `openmodels[yaml]`) and raise a clear
  `ImportError` naming that extra if it isn't installed, rather than failing to import
  `openmodels` itself
- `FormatConverter` protocol gained a required `is_binary` class attribute, so
  `SerializationManager.load()` picks the right file open mode (text/binary) by asking the
  registered converter instead of hardcoding `format_name == "pickle"` - a latent bug that
  would have made any *other* binary format (like the new MessagePack one) unreadable via
  `load()`

## [0.1.0] - 2026-09-04

First beta. Per [Semantic Versioning](https://semver.org/spec/v2.0.0.html), any `0.y.z`
release is inherently pre-stable ("anything may change at any time"), so this is a plain
release rather than a `-beta.N` prerelease tag — `1.0.0` will mark our first public API
stability commitment.

### Changed

- **Breaking:** `SerializationManager.save()` no longer accepts an omitted `file_path`. It
  previously wrote to a default `model.{ext}` filename in the current working directory when
  none was given — unpredictable, since CWD depends on wherever the interpreter happened to be
  launched from. `file_path` is now required, matching `load()`, which already required it
- Migrated `pyproject.toml` from the deprecated `[tool.poetry]` metadata table to PEP 621's
  `[project]` table; added `keywords`, `classifiers`, and `[project.urls]` (Homepage,
  Repository, Documentation, Changelog, Issues); fixed `authors`, which was a single malformed
  string with all three names/emails comma-joined into one array entry instead of three
  separate entries
- `.github/workflows/docs.yml` now also deploys on every push to `main`, in addition to the
  existing manual `workflow_dispatch` trigger, so published docs stay in sync with `main`

### Added

- `SECURITY.md`: vulnerability reporting process, and a "Deserialization Safety" section
  distinguishing the JSON format (plain data, safe on untrusted input) from the Pickle format
  (`pickle.loads()` can execute arbitrary code — trusted sources only). The same warning was
  added to `PickleConverter`'s docstrings and the README
- Full scikit-learn estimator support: `PatchExtractor` and `LocalOutlierFactor` are now
  supported, closing the last two entries in `NOT_SUPPORTED_ESTIMATORS`. Neither was a real
  serialization gap - both were artifacts of this repo's own test-harness construction/data
  choices, not of `SklearnSerializer`:
  - `LocalOutlierFactor.predict()` only exists when constructed with `novelty=True` (a
    scikit-learn API restriction, not an openmodels one - the default `novelty=False` mode is
    `fit_predict()`-only, with no `predict()` to round-trip). Its private fit-time attributes
    (`_fit_method`, `_tree`, `_fit_X`, `_distances_fit_X_`, `_lrd`) are now captured via
    `ATTRIBUTE_EXCEPTIONS`, the same pattern already used for `KNeighborsClassifier`/
    `NearestNeighbors`.
  - `PatchExtractor` is stateless (`.fit()` sets no attributes) and expects an
    `(n_images, height, width[, n_channels])` image-batch array rather than standard 2D tabular
    data; it already round-tripped correctly once given properly-shaped input.
- `openmodels_format_version`/`openmodels_version` fields on the serialized dict (see
  [issue #40](https://github.com/Gnpd/openmodels/issues/40)): the former records the wire
  format's own shape version (independent of `producer_version`, which only ever recorded
  scikit-learn's version), so future format changes have a field to check against instead of
  relying solely on ad hoc `.get(key, default)` fallbacks; the latter records the openmodels
  release that wrote the file, for tracing whether a file predates a particular bug fix. Both
  are purely additive - old files without them deserialize exactly as before, and a file with a
  `openmodels_format_version` newer than what's installed warns instead of failing outright.
  Also added `docs/format.md`, documenting the full serialized-model schema

### Fixed

- `ClassifierChain`/`RegressorChain` construction crashed test collection entirely on
  scikit-learn 1.6.1: their wrapped-estimator constructor parameter was still named
  `base_estimator` there (renamed to `estimator` in scikit-learn 1.7.0). Now detected
  dynamically from the installed class's actual signature instead of a hardcoded name
- `SpectralEmbedding`'s `check_pipeline_consistency` conformance check flaked intermittently in
  CI: the check's default `n_neighbors` left its synthetic two-cluster dataset disconnected,
  giving the graph Laplacian's zero eigenvalue multiplicity 2 — a genuinely degenerate
  eigenspace, not just an ill-conditioned one — which ARPACK could resolve into either of two
  valid-but-different bases depending on floating-point rounding. Fixed with a per-check
  constructor override rather than changing the estimator's default construction globally
  (which broke other checks fit on much smaller synthetic data)
- mypy CI failures (untyped scipy import, protocol attribute access)

### Removed

- Stray `model.json`/`model.pkl`/`result.txt` committed at the repo root — leftover output
  from a manual `save()` call with no path (see the `save()` fix above for the root cause).
  Root-anchored `.gitignore` entries added so this can't recur

## [0.1.0-alpha.22] - 2026-08-04

### Removed

- TestPyPI publishing: dropped the `publish-test` job from `.github/workflows/ci.yml` (built a package on every `workflow_dispatch` run and published it to `test.pypi.org` if that version wasn't already there) and the now-unused `testpypi-badge.json`/README badge that displayed the last-published TestPyPI version

### Added

- `roundtrip_fit()` test helper (`openmodels/test_helpers.py`): monkeypatches `fit()`/`fit_transform()`/`fit_predict()` on given estimator classes so their fitted state is replaced with the result of an openmodels serialize→deserialize round-trip, letting any existing test suite double as a round-trip fidelity check
- `test/test_estimator_conformance.py`: runs scikit-learn's own generic `parametrize_with_checks()` battery against round-tripped instances of every estimator openmodels supports, with a strict, per-(estimator, check) xfail list distinguishing known openmodels gaps from pre-existing sklearn/check fragility
- `test/upstream/`: reuses scikit-learn's own `cross_decomposition` test suite (`test_pls.py`) unmodified against `PLSRegression`/`PLSCanonical`/`CCA`/`PLSSVD` via a `conftest.py` that registers sklearn's test fixtures as a pytest plugin
- `test/_estimator_construction.py`: shared registry of minimal constructor arguments for meta-estimators that can't be built with bare defaults (e.g. `estimator=` for `ClassifierChain`, `RFE`, `StackingRegressor`), replacing duplicated per-file special-casing across the smoke test modules
- scikit-learn 1.9.0 added to the README/docs compatibility matrix
- `test/test_serializer_base.py`, `test/test_birch_cftree.py`, `test/test_sparse_containers.py`, `test/upstream/cluster/`: regression coverage for the round-trip fixes below
- 29 stale entries removed from `test/test_estimator_conformance.py`'s `KNOWN_ROUNDTRIP_XFAILS` now that the underlying gaps are fixed

### Fixed

- `PLSRegression`, `CCA`, `PLSCanonical`, and `PLSSVD` were missing `_x_std`/`_y_mean`/`_y_std` from `ATTRIBUTE_EXCEPTIONS`, so `predict()` on a round-tripped model silently used unfitted/default scaling statistics instead of the values learned during `fit()`
- `test_others.py` estimator discovery now filters through `ALL_ESTIMATORS` so experimental-only estimators that become discoverable as a side effect of importing `sklearn.utils.estimator_checks` (e.g. `HalvingGridSearchCV`) aren't constructed without openmodels actually knowing how to serialize them
- README: corrected the scikit-learn compatibility workflow description (it runs on-demand via `workflow_dispatch`, not on every push to `main` and weekly, since push/schedule triggers were removed) and fixed a stale placeholder clone URL
- Numpy `dtype` object attributes (e.g. `SimpleImputer._fit_dtype`) failed to round-trip for any dtype other than `float64`: the type tag used to look up a deserializer was numpy's internal per-dtype subclass name (`Int64DType`, `BoolDType`, ...), which had no matching handler, so the value silently came back as a raw string instead of an `np.dtype`, and `transform()` later crashed with `'str' object has no attribute 'kind'`
- Dict-valued attributes with non-string keys (e.g. `OrdinalEncoder._missing_indices: dict[int, int]`) lost their key types on deserialize, since JSON forces string keys and there was no handler to coerce them back; `transform()` then crashed indexing with a `str` instead of an `int`. Fixed generically in `SerializerMixin` for any `int`/`float`/`bool`/`str`-keyed dict, not just this one estimator
- `BisectingKMeans`'s internal `_BisectingTree` centroids (and `KDTree` data) were silently widened from `float32` to `float64` on round-trip, since the top-level attribute-dtype tracking doesn't reach values nested inside these bespoke serializers; `predict()` then crashed with a Cython buffer dtype mismatch
- `Birch`'s fitted `root_`/`dummy_leaf_` CF-tree was reduced to an empty, structure-less stub on deserialize (only 4 scalar config values were captured, no subclusters/centroids/leaf links); `partial_fit()` on a round-tripped model then crashed trying to concatenate zero leaf centroid arrays. Now serialized and deserialized recursively, including the cross-cutting doubly-linked list of leaf nodes
- The sparse (de)serializer only recognized `scipy.sparse.csr_matrix`; `csc_matrix` and the newer array-API `csr_array`/`csc_array` containers raised `TypeError: ... is not JSON serializable` instead of round-tripping. Affected any estimator that stores its sparse training/fitted data verbatim (e.g. `KNeighborsClassifier`, `NearestNeighbors`, `DBSCAN`, `KernelRidge`)

## [0.1.0-alpha.21] - 2026-03-14

### Added

- Automated CI workflow (`.github/workflows/sklearn-compat.yml`) to test against scikit-learn 1.6.1, 1.7.2, and 1.8.0 on every push to `main`, weekly, and on demand
- README compatibility matrix listing tested scikit-learn versions with a call for users to report incompatibilities

### Fixed

- `AttributeError` when serializing `SimpleImputer` on scikit-learn < 1.8.0: `_fill_dtype` (introduced in 1.8.0) is now skipped gracefully via a `hasattr` guard, preserving compatibility across all supported versions

## [0.1.0-alpha.20] - 2025-10-01

### Added

- High-level `save()` and `load()` methods on `SerializationManager` for convenient file I/O
- README example for custom estimator support

### Changed

- Minor internal refactoring: removed redundant code and enforced UTF-8 encoding for text mode I/O

## [0.1.0-alpha.19] - 2025-06-01

### Added

- Support for custom and third-party estimators via `custom_estimators` parameter on `SklearnSerializer`
- README example showing integration with [chemotools](https://github.com/paucablop/chemotools) pipelines

## [0.1.0-alpha.16] - 2025-01-01

### Added

- [Taskfile](https://taskfile.dev/) for standardised developer workflows (`test`, `lint`, `format`, `type-check`, `build`, etc.)
- Python 3.13 added to CI matrix
- Code coverage reporting via codecov

### Changed

- Moved `SklearnSerializer` to its own subfolder (`openmodels/serializers/sklearn/`) for better organisation
- Stopped tracking `poetry.lock` in version control

## [0.1.0-alpha.14] - 2024-11-01

### Added

- Extended scikit-learn estimator support:
  - `TargetEncoder`, `SplineTransformer` (scipy BSpline), `IsolationForest`
  - `NeighborhoodComponentsAnalysis`, `LatentDirichletAllocation`
  - `ColumnTransformer`, `FeatureUnion`
  - `OutputCodeClassifier`, `OneVsOneClassifier`
  - `HDBSCAN`, `FeatureAgglomeration`, `BisectingKMeans`
  - `GenericUnivariateSelect`, `SelectFdr`, `SelectFpr`, `SelectFwe`, `SelectKBest`, `SelectPercentile`
  - `HashingVectorizer`, `FeatureHasher`, `SparseRandomProjection`, `SkewedChi2Sampler`
  - `LocalOutlierFactor` (predict-only)
- Python function serialisation support (used by feature selection estimators)

## [0.1.0-alpha.13] - 2024-10-15

### Fixed

- Dtype-robust sparse matrix comparison in tests
- `RandomTreesEmbedding` re-enabled after `OneHotEncoder` fix

## [0.1.0-alpha.12] - 2024-10-01

### Added

- Extended scikit-learn estimator support:
  - `Birch`, `TunedThresholdClassifierCV`
  - `GradientBoostingClassifier`, `GradientBoostingRegressor`
  - `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`
  - `GaussianProcessClassifier`, `GaussianProcessRegressor` (with kernel serialisation)
  - `CalibratedClassifierCV`, `LinearDiscriminantAnalysis`

## [0.1.0-alpha.11] - 2024-09-15

### Changed

- Refactored serialization layer to a mixin-based architecture (`NumpySerializerMixin`, `ScipySerializerMixin`) for extensibility and modularity
- Improved recursive deserialization for nested estimators and special types

## [0.1.0-alpha.10] - 2024-09-01

### Added

- scikit-learn version tracking: the serialized payload now records the sklearn version used, and a `UserWarning` is raised on version mismatch at deserialization time
- Dynamic TestPyPI badge in README

### Fixed

- CI badge auto-update loop

## [0.1.0-alpha.5] - 2024-08-20

### Added

- Type and dtype tracking for model parameters during serialization
- Support for nested estimators (e.g. pipelines, meta-estimators)
- `KDTree` serialization support
- `IsotonicRegression`, `TweedieRegressor`, `PoissonRegressor`, `GammaRegressor` support
- NumPy array dtype preservation (fixes `BaggingRegressor` and similar)

### Fixed

- Serialization of numpy arrays of estimators
- Pipeline serialization

## [0.1.0-alpha.4] - 2024-08-15

### Changed

- Dynamic estimator loading using `sklearn.utils.discovery.all_estimators`
- Improved attribute handling in `SklearnSerializer`

## [0.1.0-alpha.1] - 2024-08-06

### Added

- Initial release of OpenModels library
- Core functionality for serializing and deserializing machine learning models
- Support for scikit-learn models:
  - Classification: LogisticRegression, RandomForestClassifier, SVC, BernoulliNB, GaussianNB, MultinomialNB, ComplementNB, Perceptron
  - Regression: LinearRegression, Lasso, Ridge, RandomForestRegressor, SVR
  - Clustering: KMeans
  - Dimensionality Reduction: PCA
  - Other: PLSRegression
- JSON serialization format
- Pickle serialization format
- Extensible architecture for adding new model types and serialization formats
- Basic test suite for supported models
- Documentation including README, LICENSE, and CONTRIBUTING guidelines

### Security

- Implemented safe alternatives to pickle serialization

