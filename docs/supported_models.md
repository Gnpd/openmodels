# Supported Models

OpenModels supports **every** scikit-learn estimator, out of the box. The library has been
tested against scikit-learn versions **1.6.1**, **1.7.2**, **1.8.0**, **1.9.1**, and **1.10.0**.

## Loading across scikit-learn versions

A file records the scikit-learn version it was saved with, and loading it on another version
warns. What to expect:

- **On a newer version** (a file from 1.6 loaded on 1.10): supported. openmodels follows
  scikit-learn's renames and removals (`LogisticRegressionCV.C_` to `alpha_`, the 1.10 tree
  node layout, ...), and its tests load files saved with 1.6, 1.9 and 1.10 on every tested
  version and compare their outputs with those recorded at save time.
- **On an older version** (a file from 1.10 loaded on 1.9): best effort, as in scikit-learn
  itself. What the older version can represent loads; a param it doesn't take (1.10's
  `LogisticRegression(alpha=...)`) is dropped with a warning: the model may predict as saved,
  but `get_params()` doesn't show the param and fitting it again can fail or differ.
- **Refused**, with a `DeserializationError` naming the reason, where the model would silently
  give other results:
  - a tree with categorical splits (`categorical_features`, scikit-learn 1.10) below 1.10;
  - a `LogisticRegression` or `LogisticRegressionCV` from 1.7 or earlier whose probabilities
    1.8 changed (one-vs-rest on 3+ classes, multinomial on 2), on 1.8 or later;
  - a `CalibratedClassifierCV` whose probabilities 1.10's calibration change would alter, across
    1.10 in either direction.

Load such files with the version they were saved with, or fit the model again.

## scikit-learn

All scikit-learn estimators are supported, including:

### Regressors

All scikit-learn regressors are supported, including:

- `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`
- `SVR`, `NuSVR`
- `KNeighborsRegressor`, `RadiusNeighborsRegressor`
- `GaussianProcessRegressor`
- `GradientBoostingRegressor`, `HistGradientBoostingRegressor`
- `PLSRegression`, `CCA`, `PLSCanonical`
- `IsotonicRegression`, `TransformedTargetRegressor`
- `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`
- And many more...

### Classifiers

All scikit-learn classifiers are supported, including:

- `LogisticRegression`, `RidgeClassifier`, `RidgeClassifierCV`
- `SVC`, `NuSVC`
- `KNeighborsClassifier`, `RadiusNeighborsClassifier`
- `GradientBoostingClassifier`, `HistGradientBoostingClassifier`
- `MLPClassifier`
- `StackingClassifier`
- `TunedThresholdClassifierCV`
- `DummyClassifier`
- And many more...

### Clustering

All scikit-learn clustering estimators are supported, including:

- `KMeans`, `MiniBatchKMeans`
- `BisectingKMeans`
- `Birch`
- And many more...

### Transformers

All scikit-learn transformers are supported, including:

- `PCA`, `KernelPCA`
- `OneHotEncoder`, `OrdinalEncoder`, `LabelBinarizer`
- `ColumnTransformer`
- `SimpleImputer`, `KNNImputer`
- `PowerTransformer`, `PolynomialFeatures`
- `TfidfVectorizer`
- `TargetEncoder`, `KBinsDiscretizer`
- `PatchExtractor` (expects an `(n_images, height, width[, n_channels])` image-batch array, not
  standard 2D tabular data)
- And many more...

### Other Estimators

All other scikit-learn estimators are supported, including:

- `IsolationForest`
- `OneClassSVM`
- `NearestNeighbors`
- `LocalOutlierFactor` (requires `novelty=True` for `predict()` - a scikit-learn API
  restriction, not an openmodels one; the default `novelty=False` mode is `fit_predict()`-only
  and has no `predict()` to round-trip)
- And many more...

Every scikit-learn estimator discoverable via `SklearnSerializer.all_estimators()` is supported -
see {doc}`format` for the details of what gets serialized.

## Resuming Training

A loaded model gives the same results as the original for `predict`, `transform`, `score` and
the other methods that use the fitted model, and it can continue training.

Continuing to train a loaded model - `partial_fit`, or `warm_start=True` and `fit` again -
works for every estimator that supports it, and gives the same model as continuing on the
original.

One exception by default: `MLPClassifier` and `MLPRegressor` with `partial_fit`. Their optimizer
state (Adam's two moment arrays, or SGD's velocities) is one or two more copies of the weights,
so it's only saved when you ask for it:

```python
serializer = SklearnSerializer(include_training_state=True)
SerializationManager(serializer).save(mlp, "mlp.json")
```

Without it, `partial_fit` on a loaded MLP still works, but starts a fresh optimizer, so it
continues differently from the original, with no warning. `warm_start` isn't affected: it starts
a fresh optimizer on every fit anyway.

Files saved before openmodels 0.3.0 don't hold the training state of `MiniBatchKMeans`,
`MiniBatchNMF`, `MiniBatchDictionaryLearning`, `GradientBoosting*`, `HistGradientBoosting*`
and MLPs with early stopping: they still load and predict the same, but resuming raises
`AttributeError`, so fit the model again. See "Format versions" in
[the format reference](format.md) for the exact cases.

## Parameter values

Parameters are saved by value, so a loaded model can be refitted (`clone(loaded).fit(...)`).
A few kinds of objects can't be saved; saving one raises `SerializationError`:

| Parameter value | Use instead |
|---|---|
| A `DistanceMetric` object, e.g. `metric=DistanceMetric.get_metric("minkowski", p=3)` | The metric's name with its parameters: `metric="minkowski", p=3`, or `metric="mahalanobis", metric_params={"VI": ...}`. Same model, and it saves |
| A scorer class of your own, or a scorer with a metadata request (`set_score_request`) | A scorer from `make_scorer(...)` or `get_scorer(name)`, which saves; request the metadata again after loading |
| A cross-validation splitter class of your own | A `sklearn.model_selection` splitter, or `cv=` a list of `(train, test)` index arrays |
| A function from a module that isn't trusted | See "Functions" in [the format reference](format.md) |
| A function that reads or writes files, downloads or runs code (`np.save`, `np.load`, `scipy.io.savemat`, `sklearn.datasets.dump_svmlight_file`, ...) | A function that doesn't: these are never loaded from a model file, so they aren't saved (see [SECURITY.md](https://github.com/openmodels-dev/openmodels/blob/main/SECURITY.md)) |
| A `functools.partial` with positional arguments, e.g. `partial(np.round, 2)` | Keyword arguments: `partial(np.round, decimals=2)` |

## Custom & Third-Party Estimators

OpenModels supports custom estimators that follow scikit-learn's API via the
`custom_estimators` parameter in `SklearnSerializer`.

OpenModels has dedicated code only for scikit-learn's own estimators. A custom or third-party
estimator is saved and loaded with no code of its own, as long as it follows the contract below.

### What a third-party estimator needs

OpenModels saves an estimator's `get_params(deep=False)` and its fitted attributes. To load it, it
calls the class with those params and sets the attributes back. An estimator registered with
`custom_estimators` saves and loads when:

- **Its params come from `get_params()` and are supported types.** Its constructor accepts each
  of them by name, as scikit-learn requires. A tuple param loads as a list unless the class's
  `_parameter_constraints` require a tuple.
- **Its fitted state lives in public attributes whose names end in `_`** (`coef_`, `n_features_in_`),
  set in `fit`. Each must hold a supported type: numbers, strings, NumPy arrays, SciPy sparse
  matrices, lists, tuples and dicts of those, NumPy random states, and nested estimators of
  registered classes. The full list is the type tags in [the format reference](format.md).
  Properties and methods aren't saved.
- **It needs no private state to predict.** Attributes starting with `_` (`_rng`,
  `_is_fitted`) aren't saved, so a loaded estimator that reads one fails or behaves differently.
  Anything derived from the saved state, such as a solver object or a cache, is rebuilt when
  needed (lazily, or in a property), not stored.

A value with no handler (an object from another package, a solver, a client) is refused at save,
in every format, pickle included. The error names the estimator, the attribute and the type:

```text
SerializationError: Can't serialize MyRegressor.solver_ (mypackage._solvers.Solver): no handler for this type
```

If the type is a general NumPy, SciPy or scikit-learn type that OpenModels doesn't support yet
(say, a SciPy object a custom estimator keeps as fitted state), please
[open an issue](https://github.com/openmodels-dev/openmodels/issues): support for it can be added to
OpenModels, and every estimator gets it. OpenModels doesn't add handlers for a third-party
package's own types or private state, though. If an estimator you maintain needs those, the fix
belongs in the estimator: the changes are scikit-learn conventions, and they also help
inspection and other serializers.

To test your estimators against this contract, add OpenModels' checks to your test suite, as you
would scikit-learn's: see [Making Your Estimators OpenModels-Friendly](estimator_checks.md).

### chemotools

[chemotools](https://github.com/paucablop/chemotools) (>= 0.2.2) is a scikit-learn compatible
library for chemometrics preprocessing. It works through its built-in `all_estimators` discovery
function (the example uses the parameter names of chemotools 0.3 and later):

```python
from openmodels import SerializationManager, SklearnSerializer
from chemotools.utils.discovery import all_estimators
from chemotools.derivative import SavitzkyGolay
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

# Build and fit a pipeline with chemotools + sklearn
pipeline = make_pipeline(
    SavitzkyGolay(window_length=3, polyorder=1, deriv=1),
    PLSRegression(n_components=2),
)
pipeline.fit(X_train, y_train)

# Serialize with custom estimators
serializer = SklearnSerializer(custom_estimators=all_estimators)
manager = SerializationManager(serializer)

serialized = manager.serialize(pipeline)
restored = manager.deserialize(serialized)
```

### Other Third-Party Packages

You can pass any compatible `all_estimators` function, list, or dictionary to
`SklearnSerializer(custom_estimators=...)` to extend support for your own estimators:

```python
manager = SerializationManager(
    SklearnSerializer(custom_estimators=my_custom_estimators)
)
```

If you maintain a scikit-learn compatible package and something doesn't round-trip, check it
against "What a third-party estimator needs" above, or
[open an issue](https://github.com/openmodels-dev/openmodels/issues) and we'll help find what to change.

## Serialization Formats

OpenModels ships with four built-in format converters. All four store the same model
dict ({doc}`format`); only the encoding differs.

| Format | `format_name` | Converter | Human-readable | Safe for untrusted files | Install |
|---|---|---|---|---|---|
| JSON (default) | `"json"` | `JSONConverter` | Yes | Yes | included |
| MessagePack | `"msgpack"` | `MsgpackConverter` | No (binary) | Yes | `pip install openmodels[msgpack]` |
| YAML | `"yaml"` | `YAMLConverter` | Yes | Yes (`yaml.safe_load` only) | `pip install openmodels[yaml]` |
| Pickle | `"pickle"` | `PickleConverter` | No (binary) | **No**: only load files you trust | included |

See [SECURITY.md](https://github.com/openmodels-dev/openmodels/blob/main/SECURITY.md) for what
"safe" covers. Custom formats can be added by implementing the `FormatConverter` protocol
and registering with `FormatRegistry`; see {ref}`adding-a-format`.
