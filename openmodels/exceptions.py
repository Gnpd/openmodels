"""
Custom exceptions for the OpenModels library.

This module defines custom exception classes used throughout the OpenModels
library to provide more specific error handling and improve debuggability.
"""


class OpenModelsError(Exception):
    """Base exception class for all OpenModels library errors."""


class SerializationError(OpenModelsError):
    """Exception raised when there's an error during model serialization."""


class DeserializationError(OpenModelsError):
    """Exception raised when there's an error during model deserialization."""


class FingerprintError(DeserializationError):
    """Exception raised when a file's content doesn't match the fingerprint it stores.

    The file was changed after it was saved, or damaged. Subclasses `DeserializationError`,
    so code that already catches that keeps working.
    """


class InputMismatchError(OpenModelsError, ValueError):
    """Exception raised by `openmodels.check_input` when data doesn't fit a model's input
    contract. ``problems`` lists every mismatch found."""

    def __init__(self, problems: "list[str]") -> None:
        self.problems = list(problems)
        super().__init__(
            "The data doesn't match the model's input: " + "; ".join(self.problems)
        )


class UnsupportedFormatError(OpenModelsError):
    """Exception raised when an unsupported serialization format is requested."""


class UnsupportedEstimatorError(OpenModelsError):
    """Exception raised when an unsupported estimator is encountered."""
