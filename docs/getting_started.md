# Getting Started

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
X, _ = make_classification(
    n_samples=1000, n_features=4, n_informative=2,
    n_redundant=0, random_state=0, shuffle=False,
)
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

(adding-a-format)=
## Adding a New Format

To add a serialization format, implement the `FormatConverter` protocol and register it with
`FormatRegistry`. `is_binary` tells `SerializationManager.load()` whether to open a saved
file in binary or text mode:

```python
from typing import Any, Dict

from openmodels.format_registry import FormatRegistry
from openmodels.protocols import FormatConverter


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

The built-in converters in `openmodels/converters/` are registered the same way.
