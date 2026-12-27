class SwiftBloodError(Exception):
    """Base error. Messages are intentionally generic."""


class InvalidModelError(SwiftBloodError):
    """The model file is missing, invalid, or failed validation."""


class BackendUnavailableError(SwiftBloodError):
    """The requested backend is not available in this build/environment."""


class GenerationError(SwiftBloodError):
    """Generation failed."""
