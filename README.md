# <img src="docs/_static/logoOpenmodels_library.svg" alt="" width="96" align="top" />&nbsp;&nbsp;&nbsp;OpenModels

[![PyPI version](https://img.shields.io/pypi/v/openmodels)](https://pypi.org/project/openmodels)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Versions](https://img.shields.io/pypi/pyversions/openmodels.svg?cacheBust=1)](https://pypi.org/project/openmodels/)

OpenModels is a flexible and extensible library for serializing and deserializing machine learning models. It's designed to support any serialization format through a plugin-based architecture, providing a safe and transparent solution for exporting and sharing predictive models.

## Key Features

- **Format Agnostic**: Supports any serialization format through a plugin-based system.
- **Extensible**: Easily add support for new model types and serialization formats.
- **Safe**: Provides alternatives to potentially unsafe serialization methods like Pickle (see [Security](#security)).
- **Transparent**: Supports human-readable formats for easy inspection of serialized models.

## Installation

```bash
pip install openmodels
```

JSON and Pickle work out of the box. The MessagePack and YAML formats need their (optional)
underlying library:

```bash
pip install openmodels[msgpack]  # format_name="msgpack"
pip install openmodels[yaml]     # format_name="yaml"
```

The `store`, `search` and `pull` commands, which get models from model stores on GitHub, come with
the [openmodels-hub](https://github.com/openmodels-dev/openmodels-hub) client:

```bash
pip install "openmodels[hub]"
```

## Quick Start

```python
from openmodels import SerializationManager, SklearnSerializer
from sklearn.decomposition import PCA
from sklearn.datasets import make_classification

# Create and train a scikit-learn model
X, _ = make_classification(n_samples=1000, n_features=4, n_informative=2, n_redundant=0, random_state=0, shuffle=False)
model = PCA(n_components=2, random_state=0)
model.fit(X)

# Create a SerializationManager
manager = SerializationManager(SklearnSerializer())

# Serialize the model (default format is JSON)
serialized_model = manager.serialize(model)

# Deserialize the model
deserialized_model = manager.deserialize(serialized_model)

# Use the deserialized model
transformed_data = deserialized_model.transform(X[:5])
print(transformed_data)
```

## Saving and Loading Models
OpenModels provides high-level `save` and `load` methods for convenient file I/O:

```python
# Serialize and save a model to a file in JSON format
manager.save(model, "model.json", format_name="json")

# Load and deserialize a model from a file
loaded_model = manager.load("model.json", format_name="json")
```

Every saved file records a content fingerprint (`metadata.fingerprint`), the same in every format
and independent of when the file was written, and loading refuses a file whose content no longer
matches it. `save(..., canonical=True)` writes identical bytes for the same model, so files can be
compared and diffed in git:

```python
import openmodels

manager.save(model, "model.json", canonical=True)
openmodels.fingerprint(model)  # the value stored in metadata.fingerprint
```

See "Canonical form and fingerprint" in the [format documentation](https://openmodels-dev.github.io/openmodels/format.html).

To see what a file holds and whether it will load, without loading it (nothing it names is
imported, nothing is built), inspect it:

```python
report = openmodels.inspect("model.json")
print(report)  # estimator tree, packages, functions, sizes, problems
report.ok      # False if a class or function would be refused
```

See [Inspecting a Model File](https://openmodels-dev.github.io/openmodels/inspect.html).

`openmodels.signature("model.json")` tells what a model takes and returns (number and names of
features, task, classes, methods), read from the file without loading it. Check new data against
it before predicting:

```python
# A model fitted on an array doesn't keep column names: declare a spectral model's axis.
manager.save(model, "model.json", feature_names=wavenumbers)
openmodels.check_input("model.json", X_new)  # InputMismatchError if X_new doesn't fit
```

A file can also carry its own test, so a model that loads but no longer predicts the same (after
an upgrade, on another machine) is caught on load:

```python
manager.save(model, "model.json", verify=X_val[:5])  # stores 5 rows and the outputs
manager.load("model.json")  # reruns them; VerificationError if the outputs differ
```

The rows are stored in the file: use synthetic or anonymized rows for a model you share. See
[Self-verifying files](https://openmodels-dev.github.io/openmodels/verification.html).

## Extensibility

OpenModels is designed to be easily extended with new serialization formats and model types.

### Adding a New Format

To add a new serialization format, create a class that implements the `FormatConverter` protocol and register it with the `FormatRegistry`. `is_binary` tells `SerializationManager.load()` whether to open a saved file in binary or text mode:

```python
from openmodels.protocols import FormatConverter
from openmodels.format_registry import FormatRegistry
from typing import Dict, Any

class TOMLConverter(FormatConverter):
    is_binary = False

    @staticmethod
    def serialize_to_format(data: Dict[str, Any]) -> str:
        import toml
        return toml.dumps(data)

    @staticmethod
    def deserialize_from_format(formatted_data: str) -> Dict[str, Any]:
        import toml
        return toml.loads(formatted_data)

FormatRegistry.register("toml", TOMLConverter)
```

JSON, Pickle, MessagePack, and YAML already ship built-in this way - see `openmodels/converters/` for their real implementations, including how the optional `msgpack`/`PyYAML` dependencies are imported lazily so they're only required if you actually use those formats.

### Adding a New Model Serializer

To add support for a new type of model, create a class that implements the `ModelSerializer` protocol:

```python
from openmodels.protocols import ModelSerializer
from typing import Any, Dict

class TensorFlowSerializer(ModelSerializer):
    def serialize(self, model: Any) -> Dict[str, Any]:
        # Implementation for serializing TensorFlow models
        ...

    def deserialize(self, data: Dict[str, Any]) -> Any:
        # Implementation for deserializing TensorFlow models
        ...
```

## Supported Models (scikit-learn)

OpenModels supports every scikit-learn estimator, including:

- Classification: LogisticRegression, SVC, etc.
- Regression: LinearRegression, SVR, etc.
- Clustering: KMeans
- Dimensionality Reduction: PCA

See the [Supported Models](https://openmodels-dev.github.io/openmodels/supported_models.html) docs page
for the full breakdown by category, and the
[serialized format reference](https://openmodels-dev.github.io/openmodels/format.html) for what actually
gets written to disk.

A loaded model can also continue training (`partial_fit`, `warm_start`) and ends up exactly like
the original would. For MLP `partial_fit`, save with
`SklearnSerializer(include_training_state=True)` to keep its optimizer state - see
[Resuming Training](https://openmodels-dev.github.io/openmodels/supported_models.html#resuming-training).

You can also retrieve the list programmatically using the `SklearnSerializer.all_estimators()` method:

```python
from openmodels.serializers import SklearnSerializer

# Get all supported estimators (classifiers, regressors, etc.)
all_supported = SklearnSerializer.all_estimators()
print([name for name, cls in all_supported])

# To get only classifiers:
classifiers = SklearnSerializer.all_estimators(type_filter="classifier")
print([name for name, cls in classifiers])

# To get only regressors:
regressors = SklearnSerializer.all_estimators(type_filter="regressor")
print([name for name, cls in regressors])
```

## Using Custom Estimators and Pipelines (Third-Party Support)

OpenModels can serialize and deserialize models and pipelines that include third-party estimators, such as those from [chemotools](https://github.com/paucablop/chemotools).

```python
from openmodels import SerializationManager, SklearnSerializer
from chemotools.utils.discovery import all_estimators  # chemotools >= 0.3
from chemotools.derivative import SavitzkyGolay
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

# Example data
from chemotools.datasets import load_fermentation_train
X_train, y_train = load_fermentation_train()

# Define a pipeline with chemotools preprocessing and sklearn estimator
pipeline = make_pipeline(
    SavitzkyGolay(window_length=3, polyorder=1, deriv=1),
    PLSRegression(n_components=2)
)

# Fit the pipeline
pipeline.fit(X_train, y_train)

# Serialize and deserialize the pipeline using OpenModels
serializer = SklearnSerializer(custom_estimators=all_estimators)
manager = SerializationManager(serializer)

serialized = manager.serialize(pipeline)
restored = manager.deserialize(serialized)

# Use the restored pipeline
y_train_pred = restored.predict(X_train)
print(y_train_pred)
```

You can pass any compatible `all_estimators` function, list, or dictionary to `SklearnSerializer(custom_estimators=...)` to extend support for custom or third-party estimators.

Packages can also register their estimators once for all their users, with an `openmodels.estimators` entry point; then their models load with no `custom_estimators` as soon as the package is installed, and the plugin is only imported when a file uses its classes. See [Estimator plugins](https://openmodels-dev.github.io/openmodels/plugins.html).

A registered estimator saves and loads with no extra code when its fitted state is in public attributes ending in `_`, of supported types, and it needs no private state to predict. Anything else is refused at save with the attribute named. See [Custom & Third-Party Estimators](https://openmodels-dev.github.io/openmodels/supported_models.html#custom-third-party-estimators) for the full contract.

## scikit-learn Version Compatibility

OpenModels is tested against the following scikit-learn versions via the on-demand [`scikit-learn compatibility`](https://github.com/openmodels-dev/openmodels/actions/workflows/sklearn-compat.yml) CI workflow:

| scikit-learn | Status |
|---|---|
| 1.6.1 | ✅ Tested |
| 1.7.2 | ✅ Tested |
| 1.8.0 | ✅ Tested |
| 1.9.1 | ✅ Tested |
| 1.10.0 | ✅ Tested |

Each version is tested with the newest NumPy and SciPy it allows. The oldest supported
combination is also tested: Python 3.11, scikit-learn 1.6.1, NumPy 1.23.2 and SciPy 1.9.3.

Files load on the scikit-learn version they were saved with and on any newer one: files saved
with 1.6, 1.9 and 1.10 are loaded on every tested version. Loading on an older version than the
file's is best effort, as scikit-learn itself doesn't support it. See
[Loading across scikit-learn versions](https://openmodels-dev.github.io/openmodels/supported_models.html#loading-across-scikit-learn-versions).

Avoid SciPy 1.9.2: its `scipy.linalg.eigh` can corrupt memory and crash Python, which affects
scikit-learn's `KernelPCA` itself, with or without OpenModels. 1.9.3 fixes it.

If you encounter any incompatibility or a use case where the library does not work correctly with your version of scikit-learn, please [open an issue](https://github.com/openmodels-dev/openmodels/issues/new) — we would greatly appreciate your feedback!

## Contributing

We welcome contributions to OpenModels! Whether you want to add support for new models, implement new serialization formats, or improve the existing codebase, your help is appreciated.

Please refer to our [Contributing Guidelines](https://github.com/openmodels-dev/openmodels/blob/main/CONTRIBUTING.md) for more information on how to get started.

## Running Tests

The package utilizes [Taskfile](https://taskfile.dev/) as a task runner to automate and standardize development flows.

To run the tests:

1. Clone the repository:

   ```bash
   git clone https://github.com/openmodels-dev/openmodels.git
   cd openmodels
   ```

2. Install the package and its development dependencies:

   ```bash
   task install:dev
   ```

3. Run the tests:

   ```bash
   task test
   ```

## Command line

Installing openmodels adds an `openmodels` command:

```bash
openmodels inspect model.json            # what the file holds, without loading it
openmodels fingerprint --check model.json
openmodels verify model.json             # rerun the stored verification rows
openmodels predict model.json data.csv -o predictions.csv   # run it on a data file
openmodels convert model.json model.yaml
openmodels convert model.joblib model.json --trust-input   # import a joblib/pickle you trust
```

Third-party estimators are registered with `--estimators MODULE:ATTR` (e.g.
`chemotools.utils.discovery:all_estimators`). Exit codes: 0 ok, 1 a check failed, 2 usage error.
See the [command line docs](https://openmodels-dev.github.io/openmodels/cli.html).

With the `hub` extra (`pip install "openmodels[hub]"`), the
[openmodels-hub](https://github.com/openmodels-dev/openmodels-hub) client adds commands for
model stores on GitHub, with no account needed:

```bash
openmodels store add gh:acme/spectra-models --name acme
openmodels search soil
openmodels pull gh:acme/spectra-models/soil-oc@1.2.0   # fingerprint checked before use
```

See the [openmodels-hub docs](https://openmodels-dev.github.io/openmodels-hub/).

## Security

Loading a JSON, MessagePack or YAML file doesn't execute code from it, and the model's fitted
state is checked before scikit-learn uses it. Still, a model from an untrusted source can
predict whatever its author chose, so treat its outputs as untrusted. Pickle files can execute
arbitrary code: only load them from sources you trust. See
[SECURITY.md](https://github.com/openmodels-dev/openmodels/blob/main/SECURITY.md) for details and how
to report a vulnerability.

## License

This project is licensed under the MIT License. See the [LICENSE](https://github.com/openmodels-dev/openmodels/blob/main/LICENSE) file for details.

## Changelog

For a detailed changelog, please see the [CHANGELOG.md](https://github.com/openmodels-dev/openmodels/blob/main/CHANGELOG.md) file.

## Support

If you encounter any issues or have questions, please [file an issue](https://github.com/openmodels-dev/openmodels/issues/new) on our GitHub repository.

We're always looking to improve OpenModels. If you have any suggestions or feature requests, please let us know!

## Acknowledgements

During the revision and design of OpenModels, we came across the discontinued project [**sklearn-json**](https://github.com/mlrequest/sklearn-json).  
Although no longer maintained, it provided valuable ideas — particularly around testing approaches — that inspired parts of our implementation.  
We would like to acknowledge and thank its authors for their earlier contributions to open model serialization efforts in the scikit-learn ecosystem.
