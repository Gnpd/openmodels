"""
OpenModels: A flexible library for serializing and deserializing machine learning models.

This package provides tools for converting machine learning models to various
formats and back. It supports different model types and serialization formats
through a plugin-based system.

Main components:
- SerializationManager: Coordinates the serialization and deserialization process.
- SklearnSerializer: Handles serialization for scikit-learn models.
- JSONConverter, PickleConverter, MsgpackConverter, YAMLConverter: Convert between dict and
  specific formats.
- FormatRegistry: Manages available format converters.

Example usage:
    from openmodels import SerializationManager, SklearnSerializer
    from sklearn.linear_model import LogisticRegression

    # Create and train a scikit-learn model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Create a SerializationManager
    manager = SerializationManager(SklearnSerializer())

    # Serialize the model to JSON
    serialized_model = manager.serialize(model, format_name="json")

    # Deserialize the model from JSON
    deserialized_model = manager.deserialize(serialized_model, format_name="json")

    # Use the deserialized model
    predictions = deserialized_model.predict(X_test)

For more advanced usage and custom serializers or converters, refer to the documentation.
"""

from .core import SerializationManager
from .serializers import SklearnSerializer
from .converters import JSONConverter, PickleConverter, MsgpackConverter, YAMLConverter
from .format_registry import FormatRegistry
from .integrity import fingerprint
from .inspection import InspectReport, inspect
from .contract import check_input, signature
from .verification import VerificationReport, verify

# Register the built-in format converters. MsgpackConverter/YAMLConverter only import their
# underlying library lazily, inside each method - so registering them here doesn't require
# 'msgpack'/'PyYAML' to be installed; only actually using format_name="msgpack"/"yaml" does.
FormatRegistry.register("json", JSONConverter)
FormatRegistry.register("pickle", PickleConverter)
FormatRegistry.register("msgpack", MsgpackConverter)
FormatRegistry.register("yaml", YAMLConverter)

__all__ = [
    "FormatRegistry",
    "SerializationManager",
    "SklearnSerializer",
    "InspectReport",
    "check_input",
    "fingerprint",
    "inspect",
    "signature",
    "verify",
    "VerificationReport",
]
