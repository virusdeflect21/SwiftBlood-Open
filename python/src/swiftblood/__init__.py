"""SwiftBlood Python bindings: launch .sfw models with ease.

    from swiftblood import Engine, Model

    model = Model("model.sfw")
    print(model.generate("Who are you?"))
    print(model.chat([{"role": "user", "content": "Hi"}]))
    for chunk in model.stream("Tell a story"):
        print(chunk, end="")
    print(model.stats())  # TPS / prefill / TTFT of last run
"""

from ._verify import verify_launch_package
from .errors import (
    ActionBlockedError,
    BackendUnavailableError,
    GenerationError,
    InvalidModelError,
    SignatureError,
    SwiftBloodError,
)
from .model import Engine, Model
from .training import FinetuneConfig, Trainer, TrainResult, finetune, iter_dataset
from .types import GenerationResult, ModelInfo, Stats

__version__ = "0.4.0"
__all__ = [
    "Engine",
    "Model",
    "GenerationResult",
    "ModelInfo",
    "Stats",
    "verify_launch_package",
    "FinetuneConfig",
    "Trainer",
    "TrainResult",
    "finetune",
    "iter_dataset",
    "SwiftBloodError",
    "InvalidModelError",
    "SignatureError",
    "ActionBlockedError",
    "BackendUnavailableError",
    "GenerationError",
    "__version__",
]
