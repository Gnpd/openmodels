"""
Core API module for the OpenModels library.

This module contains the SerializationManager class, which is the main interface
for serializing and deserializing machine learning models using various formats.
"""

import copy
import warnings
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union
from pathlib import Path
from .protocols import ModelSerializer
from .format_registry import FormatRegistry
from .exceptions import (
    DeserializationError,
    InputMismatchError,
    OpenModelsError,
    SerializationError,
    VerificationError,
)
from .integrity import canonical_json, check_fingerprint, fingerprint_block
from .verification import build_block, run_block
from .contract import _from_document as _contract_of
from .contract import check_input, declared_inputs

# metadata keys openmodels writes and reads itself: what to pass instead of setting them.
RESERVED_METADATA_KEYS = {
    "inputs": "pass input_example= or feature_names=",
    "verification": "pass verify=",
    "fingerprint": "it's computed on save",
}


def _non_string_key(value: Any, path: str) -> Optional[Tuple[str, Any]]:
    """The first dict key in `value` that isn't a string, with the path of its dict.
    JSON turns such a key into a string, YAML keeps it, msgpack keeps it but refuses it on
    load: the stored document would differ by format."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return path, key
            found = _non_string_key(item, f"{path}[{key!r}]")
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            found = _non_string_key(item, f"{path}[{i}]")
            if found is not None:
                return found
    return None


def _check_user_metadata(metadata: Any) -> None:
    """User metadata must be a dict without the reserved keys (load, `signature` and
    `inspect` act on them, unchecked if set by hand), and JSON-compatible in every format
    (string keys at every level, JSON values): the fingerprint is computed over the
    document's canonical JSON, so YAML or msgpack can't hold more than JSON. None (no user
    metadata) passes."""
    if metadata is None:
        return
    if not isinstance(metadata, dict):
        raise SerializationError(
            f"metadata must be a dict, got {type(metadata).__name__}"
        )
    for key, hint in RESERVED_METADATA_KEYS.items():
        if key in metadata:
            raise SerializationError(
                f"metadata[{key!r}] is reserved: openmodels writes it ({hint})"
            )
    bad_key = _non_string_key(metadata, "metadata")
    if bad_key is not None:
        path, key = bad_key
        raise SerializationError(
            f"{path}: key {key!r} ({type(key).__name__}) isn't a string; metadata keys "
            "must be strings at every level, as JSON object keys are"
        )
    for key, value in metadata.items():
        try:
            canonical_json({key: value})
        except (TypeError, ValueError) as e:
            raise SerializationError(
                f"metadata[{key!r}] can't be stored: {e}. Metadata must be "
                "JSON-compatible (strings, numbers, booleans, None, lists and dicts) in "
                "every format; store a date as an ISO string, for example"
            ) from e


def _canonical_encoder(converter: Any, format_name: str) -> Callable[[Any], Any]:
    to_canonical = getattr(converter, "serialize_to_canonical_format", None)
    if to_canonical is None:
        raise SerializationError(
            f"Canonical output isn't available for format {format_name!r}; use "
            '"json", "yaml" or "msgpack".'
        )
    return to_canonical


def _encode_document(
    doc: Dict[str, Any], format_name: str = "json", canonical: bool = False
) -> Any:
    """Encode a model document (as `SerializationManager.serialize` builds it, or as a file
    reads back) in `format_name`: the one place the canonical rules live, shared by
    ``serialize(canonical=True)`` and ``openmodels convert --canonical``. Canonical output
    leaves out ``metadata.created_at`` (`doc` isn't changed) and uses the converter's
    canonical form. Raises `SerializationError` for canonical output in a format without one.
    """
    converter = FormatRegistry.get_converter(format_name)
    if not canonical:
        return converter.serialize_to_format(doc)
    to_canonical = _canonical_encoder(converter, format_name)
    metadata = doc.get("metadata")
    if isinstance(metadata, dict) and "created_at" in metadata:
        metadata = {k: v for k, v in metadata.items() if k != "created_at"}
        doc = {**doc, "metadata": metadata}
    return to_canonical(doc)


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
        verify: Any = None,
        verify_methods: Optional[Sequence[str]] = None,
        verify_rtol: Optional[float] = None,
        verify_atol: Optional[float] = None,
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
            precedence over a colliding key here. Values must be JSON-compatible (strings,
            numbers, booleans, None, lists and dicts) in every format, as the fingerprint
            covers them: store a date as an ISO string, for example. ``inputs``,
            ``verification`` and ``fingerprint`` are reserved (see below).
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
        verify : array-like or DataFrame, optional
            Up to 20 rows to make the file self-verifying: the model's outputs on them are
            stored in ``metadata.verification`` with the rows, and loading reruns them (see
            `deserialize`). **The rows are stored in the file**: for a model you share, use
            synthetic or anonymized rows. Nothing is stored without this argument.
        verify_methods : sequence of str, optional
            Methods to verify. Default: those of `openmodels.verification.VERIFY_METHODS` the
            model has and that run on the rows.
        verify_rtol, verify_atol : float, optional
            Tolerances for float outputs. Default ``rtol=1e-7``, with an absolute floor of
            `verify_rtol` times each output's largest magnitude. Labels and integers must
            match exactly.

        ``metadata.inputs`` holds only what was declared and the model doesn't record; the
        rest of the contract is derived from the document (`openmodels.signature`).
        ``inputs``, ``verification`` and ``fingerprint`` are reserved: `metadata` can't set
        them (`SerializationError`). The document always gets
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
            encode), if `canonical` is requested for a format without canonical output, if
            `input_example` or `feature_names` don't match the model's features, or if the
            `verify` rows can't be stored, don't fit the model, or no method runs on them.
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
        if canonical:
            _canonical_encoder(converter, format_name)
        # First: bad metadata, or a mismatched input_example or feature_names, fails before
        # the model is walked.
        _check_user_metadata(metadata)
        inputs = declared_inputs(model, input_example, feature_names)
        if verify is None and verify_methods is not None:
            raise SerializationError("verify_methods needs verify=rows")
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
            if verify is not None:
                metadata_block["verification"] = self._verification_block(
                    serialized_dict,
                    model,
                    verify,
                    verify_methods,
                    verify_rtol,
                    verify_atol,
                )
            # Computed over everything above, user metadata included; the fingerprint itself
            # and the other volatile fields are left out of it.
            metadata_block["fingerprint"] = fingerprint_block(serialized_dict)
            return _encode_document(serialized_dict, format_name, canonical)
        except OpenModelsError:
            raise
        except Exception as e:
            raise SerializationError(f"Error during serialization: {e}") from e

    def deserialize(
        self, serialized_model: Any, format_name: str = "json", verify: Any = None
    ) -> Any:
        """
        Deserialize a model from the specified format.

        Parameters
        ----------
        serialized_model : Any
            The serialized model data.
        format_name : str, optional
            The format of the serialized data (default is "json").
        verify : None, bool or "warn", optional
            Whether to rerun the file's verification rows (``metadata.verification``, see
            `serialize`) on the loaded model. None (default): when the file has them, raising
            `VerificationError` if an output differs. True: the same, and warns when the file
            has none. ``"warn"``: warn instead of raising, also when the rows can't be
            rerun. False: skip.

        Returns
        -------
        Any
            The deserialized machine learning model.

        Raises
        ------
        VerificationError
            If the loaded model doesn't reproduce the outputs stored in the file (see
            `verify`). The model loaded, but computes differently in this environment.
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
        return self._load_document(deserialized_dict, verify)

    def _load_document(self, doc: Dict[str, Any], verify: Any = None) -> Any:
        """Build the model from a document read back by a converter, checking its fingerprint
        first and its verification rows after."""
        # By identity: 0 == False and 1 == True, but the branches below test `is`.
        if not (
            verify is None or verify is True or verify is False or verify == "warn"
        ):
            raise ValueError(
                f'verify must be None, True, False or "warn", got {verify!r}'
            )
        metadata = doc.get("metadata")
        block = metadata.get("verification") if isinstance(metadata, dict) else None
        # Small (<= 20 rows); copied in case building the model changes the document.
        block = copy.deepcopy(block)
        try:
            check_fingerprint(doc)
            model = self.model_serializer.deserialize(doc)
        except OpenModelsError:
            raise
        except Exception as e:
            raise DeserializationError(f"Error during deserialization: {e}") from e
        if verify is False:
            return model
        if block is None:
            if verify is True:
                warnings.warn(
                    "Nothing to verify: the file has no verification rows",
                    UserWarning,
                    stacklevel=3,
                )
            return model
        try:
            report = run_block(model, block)
        except VerificationError as e:
            if verify != "warn":
                raise
            warnings.warn(
                f"Can't verify the loaded model: {e}", UserWarning, stacklevel=3
            )
            return model
        if not report.ok:
            message = (
                "The loaded model doesn't reproduce the outputs stored in the file: "
                + "; ".join(report.failures())
                + ". It loaded, but computes differently here (another library version, "
                "platform or a damaged file). Pass verify=False to load it anyway"
            )
            if verify == "warn":
                warnings.warn(message, UserWarning, stacklevel=3)
            else:
                raise VerificationError(message, report)
        return model

    def _verification_block(
        self,
        doc: Dict[str, Any],
        model: Any,
        rows: Any,
        methods: Optional[Sequence[str]],
        rtol: Optional[float],
        atol: Optional[float],
    ) -> Dict[str, Any]:
        """The rows must fit the model's input contract (checked for 2-D data), then the
        model's outputs on them are recorded."""
        if hasattr(rows, "columns") or getattr(rows, "ndim", None) is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter(
                        "ignore"
                    )  # an unfitted model is refused below
                    check_input(_contract_of(doc, self.model_serializer), rows)
            except InputMismatchError as e:
                raise SerializationError(
                    "verify rows don't fit the model: " + "; ".join(e.problems)
                ) from e
        return build_block(model, rows, methods, rtol, atol)

    def save(
        self,
        model: Any,
        file_path: Union[str, Path],
        format_name: str = "json",
        metadata: Optional[Dict[str, Any]] = None,
        canonical: bool = False,
        input_example: Any = None,
        feature_names: Optional[Sequence[Any]] = None,
        verify: Any = None,
        verify_methods: Optional[Sequence[str]] = None,
        verify_rtol: Optional[float] = None,
        verify_atol: Optional[float] = None,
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
        verify, verify_methods, verify_rtol, verify_atol : optional
            Make the file self-verifying: up to 20 rows, **stored in the file**, and the
            model's outputs on them. See `serialize`.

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
            verify=verify,
            verify_methods=verify_methods,
            verify_rtol=verify_rtol,
            verify_atol=verify_atol,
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

    def load(
        self, file_path: Union[str, Path], format_name: str = "json", verify: Any = None
    ) -> Any:
        """
        Load and deserialize a model from a file.

        Parameters
        ----------
        file_path : Union[str, Path]
            The path to the file containing the serialized model.
        format_name : str, optional
            The format of the serialized data (default is "json").
        verify : None, bool or "warn", optional
            Rerun the file's verification rows; by default when it has them. See
            `deserialize`.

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

        return self.deserialize(serialized_data, format_name, verify=verify)
