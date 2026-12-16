# Making Your Estimators OpenModels-Friendly

OpenModels saves and loads a custom or third-party estimator with no code of its own, as long as
the estimator follows a few scikit-learn conventions (see
"What a third-party estimator needs" in [Supported Models](supported_models.md)).
This page is for package authors who want to make sure their estimators do. It covers the
checks you can add to your test suite and the usual fixes when they fail.

## The contract in short

OpenModels saves an estimator's params (`get_params(deep=False)`) and its public fitted
attributes ending in `_`. Loading calls the class with the params and sets the attributes back.
So:

- everything `predict`, `transform` and the other inference methods need is a param or a public
  fitted attribute ending in `_`, set in `fit`;
- each of those holds a supported type: numbers, strings, NumPy arrays, SciPy sparse matrices,
  lists, tuples and dicts of those, NumPy random states, and nested estimators.

Private attributes (`_rng`, `_is_fitted`) and objects of other types (a solver, a client, another
library's model object) don't survive a save and load.

## Adding the checks to your tests

`openmodels.utils.estimator_checks` follows the layout of scikit-learn's
`sklearn.utils.estimator_checks`. If your tests already use scikit-learn's
`parametrize_with_checks`, the OpenModels version takes the same arguments and the test body is
the same:

```python
from openmodels.utils import estimator_checks as om

from mypackage import MyRegressor, MyTransformer


@om.parametrize_with_checks([MyRegressor(), MyTransformer(window=5)])
def test_openmodels(estimator, check):
    check(estimator)
```

Import the module rather than its functions, so they don't clash with scikit-learn's.

Outside pytest, `check_estimator` runs every check and raises the first failure:

```python
om.check_estimator(MyRegressor())
```

With `on_fail=None` it runs them all instead and returns one result dict per check, as
scikit-learn's does.

Each check can also be called on its own, with scikit-learn's check signature:

```python
from openmodels.utils.estimator_checks import check_estimators_openmodels

def test_openmodels(estimator):
    check_estimators_openmodels(type(estimator).__name__, estimator)
```

### What the checks do

The checks run in this order, so the first failure is the cause and not a symptom:

| Check | What it tests |
|---|---|
| `check_inference_methods_known` | Every public method is either an inference method the checks call or declared as not inference. Otherwise a method of your own would never be compared. |
| `check_inference_state_is_public` | Inference needs only the params and the public fitted attributes ending in `_`. It rebuilds the fitted estimator from just those and compares every inference method. It involves no OpenModels code: it tests the convention. |
| `check_estimators_openmodels` | The fitted estimator survives an OpenModels save and load, in each installed format, with the same result from every inference method. |

Like scikit-learn's checks, they make their own data, the data of scikit-learn's
`check_estimators_pickle`, adjusted to the estimator's tags (positive-only input, pairwise input,
NaNs when allowed). Then they clone the estimator, set `random_state`, and fit it. An estimator
whose tags say it doesn't take 2D arrays, or that sets scikit-learn's `_skip_test` tag, is
skipped with a warning.

### Estimators that take a fitted estimator

Unlike scikit-learn's `clone`, the checks' clone keeps fitted the estimators an estimator holds as
params, at any depth (inside a `Pipeline`, a list, a dict). So an estimator that takes an already
fitted model, such as an outlier detector wrapping a fitted PCA or `SelectFromModel(...,
prefit=True)`, can be checked as your users build it. Fit that model on `make_check_data`, the
data the checks fit on (30 samples, 3 features, adjusted to the estimator's tags), so the shapes
match:

```python
from openmodels.utils import estimator_checks as om

X, y = om.make_check_data(HotellingT2(model=PCA(2)))
om.check_estimator(HotellingT2(model=PCA(2).fit(X)))
```

The fitted model is copied, never changed. scikit-learn's own `check_estimator` still can't test
such an estimator: its checks refit it on data of other shapes.

The classes to register with `custom_estimators` are found automatically: the estimator's class
and those of any estimators it holds. Pass `custom_estimators` to use your package's own
discovery function instead.

### Options

- **`extra_calls`**: inference methods the checks don't call by default, or that take other
  arguments, as `{method: call(estimator, X, y)}`. An entry for a method the checks already call
  replaces how it's called:

  ```python
  extra_calls = {
      "predict_all_components": lambda e, X, y: e.predict_all_components(X),
      "predict": lambda e, X, y: e.predict(X, y),
      "transform": lambda e, X, y: e.transform(X, reference=X[:1]),  # metadata routing
  }
  ```

- **`not_inference`**: public methods that aren't inference (they train, configure, or don't
  read the fitted state), e.g. `["fit_predict_residuals"]`. `fit`, `get_params`, `set_output`
  and the other scikit-learn ones are known already.
- **`expected_failed_checks`**: `{check_name: reason}` for checks you know fail, as in
  scikit-learn. A check name covers every format.
- **`formats`**: the formats to test. By default, every registered format whose dependencies are
  installed.

In `parametrize_with_checks`, `expected_failed_checks`, `extra_calls` and `not_inference` can be
functions of the estimator, so one decorator covers estimators that need different options:

```python
@om.parametrize_with_checks(
    ESTIMATORS,
    extra_calls=lambda est: EXTRA_CALLS.get(type(est).__name__),
    expected_failed_checks=lambda est: EXPECTED_FAILURES.get(type(est).__name__, {}),
)
def test_openmodels(estimator, check):
    check(estimator)
```

## Reading a failure

Each failure names its cause. The three common ones:

**A private attribute that inference reads.** `check_inference_state_is_public` names the
method and the attributes that weren't copied:

```text
MyTransformer needs state beyond its params and public fitted attributes ending in '_':
  transform: AttributeError: 'MyTransformer' object has no attribute '_rng'
attributes not copied: _rng
```

`check_estimators_openmodels` then fails the same way, listing the attributes that weren't
saved.

**A value of a type OpenModels doesn't handle.** Saving is refused, and the error names the
attribute and the type:

```text
MyRegressor can't be saved with openmodels (json): SerializationError: Can't serialize MyRegressor.solver_ (mypackage._solvers.Solver): no handler for this type
```

**A method that needs other arguments.** If every inference method raised the same error on
both copies, nothing was compared, and the check fails instead of passing. Pass the methods in
`extra_calls` with the arguments they need.

## Common fixes

- **Compute derived values where they're used**, from public state, instead of caching them in a
  private attribute in `fit`. If computing them is expensive, store them as a public attribute
  ending in `_`.
- **Rename fitted state to a public name ending in `_`**: `_half_window` → `half_window_`.
- **Don't store helper or solver objects.** Store the arrays they're built from as public
  attributes, and build the object when it's needed (lazily, or in a property).
- **Don't keep a fitted flag.** Replace `self._is_fitted` with scikit-learn's
  `check_is_fitted(self)`, which looks at the public attributes ending in `_`.
- **Random state:** keep `random_state` as a param and create the generator in the method that
  uses it (`check_random_state(self.random_state)`), or store it as a public attribute such as
  `random_state_`. NumPy random states are saved.

These are scikit-learn's own conventions
([Estimated attributes](https://scikit-learn.org/stable/developers/develop.html#estimated-attributes)),
so the changes also help inspection and other serializers.

If the refused type is a general NumPy, SciPy or scikit-learn type, the gap is in OpenModels:
please [open an issue](https://github.com/openmodels-dev/openmodels/issues).

## Limitations

- `check_inference_state_is_public` copies params whole, so it doesn't see private state inside
  a fitted estimator held as a param (a prefitted model, a fitted `Pipeline` step).
  `check_estimators_openmodels` does: its failure names the missing attribute by its path, e.g.
  `model._scale`.
- The checks use scikit-learn's small check data (30 samples, 3 features). They test what's
  saved, not your estimator's numerical behaviour on real data.
