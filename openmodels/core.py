"""
Core API module for the OpenModels library.

This module contains the SerializationManager class, which is the main interface
for serializing and deserializing machine learning models using various formats.
"""

from typing import Any, Dict, Optional, Sequence, Union
from pathlib import Path
from .protocols import ModelSerializer
from .format_registry import FormatRegistry
from .exceptions import OpenModelsError, SerializationError, DeserializationError
from .integrity import check_fingerprint, fingerprint_block
from .contract import declared_inputs


class SerializationManager:
    """
    Manage the serialization and deserialization of machine learning models.

    This class coordinates the process of converting models to various formats
    and back, using specified model serializers and format converters.

    Attributes
    ----------
    model_serializer : ModelSerializer
        The serializer used to convert models to and from dictionary representations.
    """

    def __init__(self, model_serializer: ModelSerializer):
        """
        Initialize the SerializationManager with a model serializer.

        Parameters
        ----------
        model_serializer : ModelSerializer
            The serializer to use for converting models to and from dictionary representations.
        """
        self.model_serializer = model_serializer

    def serialize(
        self,
        model: Any,
        format_name: str = "json",
        metadata: Optional[Dict[str, Any]] = None,
        canonical: bool = False,
        input_example: Any = None,
        feature_names: Optional[Sequence[Any]] = None,
    ) -> Any:
        """
        Serialize a model to the specified format.

        Parameters
        ----------
        model : Any
            The machine learning model to serialize.
        format_name : str, optional
            The target format (default is "json").
        metadata : dict, optional
            Optional user-supplied metadata (e.g. ``title``, ``description``, ``author``)
            merged into the serialized dict's root-level ``metadata`` object. Autofilled
            fields from the model serializer (e.g. ``producer_version``) always take
            precedence over a colliding key here.
        canonical : bool, optional
            Write canonical output: the same model always gives the same text or bytes, in any
            process and at any time, so files can be compared, cached and diffed in git.
            Leaves out ``metadata.created_at`` and sorts keys; JSON is also written without
            whitespace. Available for ``"json"``, ``"yaml"`` and ``"msgpack"`` (default
            False).
        input_example : array-like or DataFrame, optional
            A few rows like the ones the model takes. Records the input dtypes in
            ``metadata.inputs`` (and a DataFrame's column names, if the model doesn't have
            them); the rows aren't stored.
        feature_names : sequence, optional
            Names of the input features of a model fitted on an array, which doesn't record
            them, e.g. a spectral model's wavelengths or wavenumbers. Stored as strings in
            ``metadata.inputs.feature_names``, so `openmodels.signature` reports them and
            `openmodels.check_input` can tell data on another grid.

        ``metadata.inputs`` holds only what was declared and the model doesn't record; the
        rest of the contract is derived from the document (`openmodels.signature`). It
        replaces an ``inputs`` passed in `metadata`. The document always gets
        ``metadata.fingerprint``, the SHA-256 of its content without
        volatile fields (see `openmodels.fingerprint`), which loading checks.

        Returns
        -------
        Any
            The serialized model in the specified format.

        Raises
        ------
        SerializationError
            If the model serializer doesn't return a dictionary or if there's an error during
            serialization (e.g. the model isn't an estimator or holds a value the format can't
            encode), if `canonical` is requested for a format without canonical output, or if
            `input_example` or `feature_names` don't match the model's features.
            The original exception, if any, is kept as ``__cause__``.
        UnsupportedFormatError
            If the specified format is not supported.

        Examples
        --------
        >>> manager = SerializationManager(SklearnSerializer())
        >>> model = LogisticRegression()
        >>> serialized_model = manager.serialize(model, format_name="json")
        >>> serialized_model = manager.serialize(
        ...     model, format_name="json", metadata={"title": "My model"}
        ... )
        """
        converter = FormatRegistry.get_converter(format_name)
        to_canonical = getattr(converter, "serialize_to_canonical_format", None)
        if canonical and to_canonical is None:
            raise SerializationError(
                f"Canonical output isn't available for format {format_name!r}; use "
                '"json", "yaml" or "msgpack".'
            )
        # First: a mismatched input_example or feature_names fails before the model is walked.
        inputs = declared_inputs(model, input_example, feature_names)
        try:
            serialized_dict = self.model_serializer.serialize(model)
        except OpenModelsError:
            raise
        except Exception as e:
            raise SerializationError(f"Error during serialization: {e}") from e
        if not isinstance(serialized_dict, dict):
            raise SerializationError(
                f"Model serializer must return a dict, got {type(serialized_dict)}"
            )
        if metadata:
            serialized_dict["metadata"] = {
                **metadata,
                **serialized_dict.get("metadata", {}),
            }
        try:
            metadata_block = serialized_dict.setdefault("metadata", {})
            if inputs is not None:
                metadata_block["inputs"] = inputs
            if canonical:
                metadata_block.pop("created_at", None)
            # Computed over everything above, user metadata included; the fingerprint itself
            # and the other volatile fields are left out of it.
            metadata_block["fingerprint"] = fingerprint_block(serialized_dict)
            if canonical and to_canonical is not None:
                return to_canonical(serialized_dict)
            return converter.serialize_to_format(serialized_dict)
        except OpenModelsError:
            raise
        except Exception as e:
            raise SerializationError(f"Error during serialization: {e}") from e

    def deserialize(self, serialized_model: Any, format_name: str = "json") -> Any:
        """
        Deserialize a model from the specified format.

        Parameters
        ----------
        serialized_model : Any
            The serialized model data.
        format_name : str, optional
            The format of the serialized data (default is "json").

        Returns
        -------
        Any
            The deserialized machine learning model.

        Raises
        ------
        DeserializationError
            If the format converter doesn't return a dictionary or if there's an error during
            deserialization (e.g. malformed data). The original exception, if any, is kept as
            ``__cause__``.
        FingerprintError
            If the data stores ``metadata.fingerprint`` and its content doesn't match it (the
            file was changed after it was saved). Checked before any object is built.
        UnsupportedEstimatorError
            If the data names an estimator class that is unknown or not supported.
        UnsupportedFormatError
            If the specified format_name is not supported.

        Examples
        --------
        >>> manager = SerializationManager(SklearnSerializer())
        >>> deserialized_model = manager.deserialize(serialized_model, format_name="json")
        >>> predictions = deserialized_model.predict(X_test)
        """
        converter = FormatRegistry.get_converter(format_name)
        try:
            deserialized_dict = converter.deserialize_from_format(serialized_model)
        except OpenModelsError:
            raise
        except Exception as e:
            raise DeserializationError(f"Error during deserialization: {e}") from e
        if not isinstance(deserialized_dict, dict):
            raise DeserializationError(
                f"Format converter must return a dict, got {type(deserialized_dict)}"
            )
        try:
            check_fingerprint(deserialized_dict)
            return self.model_serializer.deserialize(deserialized_dict)
        except OpenModelsError:
            raise
        except Exception as e:
            raise DeserializationError(f"Error during deserialization: {e}") from e

    def save(
        self,
        model: Any,
        file_path: Union[str, Path],
        format_name: str = "json",
        metadata: Optional[Dict[str, Any]] = None,
        canonical: bool = False,
        input_example: Any = None,
        feature_names: Optional[Sequence[Any]] = None,
    ) -> None:
        """
        Save a model to a file in the specified format.

        Parameters
        ----------
        model : Any
            The machine learning model to serialize and save.
        file_path : Union[str, Path]
            The path to the file where the model will be saved.
        format_name : str, optional
            The target format (default is "json").
        metadata : dict, optional
            Optional user-supplied metadata (e.g. ``title``, ``description``, ``author``)
            merged into the serialized dict's root-level ``metadata`` object. See
            `serialize`.
        canonical : bool, optional
            Write canonical output (no ``created_at``, sorted keys), so saving the same model
            again gives an identical file. See `serialize` (default False).
        input_example, feature_names : optional
            Recorded in ``metadata.inputs``. See `serialize`.

        Raises
        ------
        SerializationError
            If there's an error during serialization or file I/O.
        UnsupportedFormatError
            If the specified format is not supported.

        Examples
        --------
        >>> manager = SerializationManager(SklearnSerializer())
        >>> model = LogisticRegression()
        >>> manager.save(model, "model.json", format_name="json")
        """
        serialized_data = self.serialize(
            model,
            format_name,
            metadata=metadata,
            canonical=canonical,
            input_example=input_example,
            feature_names=feature_names,
        )
        file_path = Path(file_path)

        try:
            # Determine write mode based on type of serialized_data
            if isinstance(serialized_data, bytes):
                with open(file_path, "wb") as f:
                    f.write(serialized_data)
            else:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(serialized_data)

        except Exception as e:
            raise SerializationError(f"Failed to save model: {e}")

    def load(self, file_path: Union[str, Path], format_name: str = "json") -> Any:
        """
        Load and deserialize a model from a file.

        Parameters
        ----------
        file_path : Union[str, Path]
            The path to the file containing the serialized model.
        format_name : str, optional
            The format of the serialized data (default is "json").

        Returns
        -------
        Any
            The deserialized machine learning model.

        Raises
        ------
        DeserializationError
            If deserialization or file I/O fails.
        UnsupportedEstimatorError
            If the file names an estimator class that is unknown or not supported.
        UnsupportedFormatError
            If the specified format is not supported.

        Examples
        --------
        >>> manager = SerializationManager(SklearnSerializer())
        >>> loaded_model = manager.load("model.json", format_name="json")
        """
        file_path = Path(file_path)
        converter = FormatRegistry.get_converter(format_name)
        try:
            serialized_data: Union[str, bytes]
            if converter.is_binary:
                with open(file_path, "rb") as f:
                    serialized_data = f.read()
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    serialized_data = f.read()
        except Exception as e:
            raise DeserializationError(f"Failed to load model: {e}")

        return self.deserialize(serialized_data, format_name)
