"""SwiftBlood Python bindings: launch .sfw models with ease.

    from swiftblood import Engine, Model

    model = Model("model.sfw")
    print(model.generate("Who are you?"))
    print(model.chat([{"role": "user", "content": "Hi"}]))
    for chunk in model.stream("Tell a story"):
        print(chunk, end="")
    print(model.stats())  # TPS / prefill / TTFT of last run
"""

from .errors import (
    BackendUnavailableError,
    GenerationError,
    InvalidModelError,
    SwiftBloodError,
)
from .model import Engine, Model
from .types import GenerationResult, ModelInfo, Stats

__version__ = "0.2.0"
__all__ = [
    "Engine",
    "Model",
    "GenerationResult",
    "ModelInfo",
    "Stats",
    "SwiftBloodError",
    "InvalidModelError",
    "BackendUnavailableError",
    "GenerationError",
    "__version__",
]
