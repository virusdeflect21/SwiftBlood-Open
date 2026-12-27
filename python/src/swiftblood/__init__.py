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
from .gpu import DeviceInfo, cuda_devices, gpu_info, resolve_device, vram_report
from .model import Engine, Model
from .security import AuditEvent, RateLimiter
from .quantize import compress_container, inspect_weights, quantize_file, quantize_sfw, size_options
from .demokeys import (
    DEFAULT_DEMO_DENY,
    DEFAULT_DEMO_PERMISSIONS,
    check_demo_permission,
)
from .training import (
    count_dataset_examples,
    detect_dataset_format,
    finetune_context,
    METHODS,
    FinetuneConfig,
    Trainer,
    TrainResult,
    finetune,
    iter_dataset,
    iter_preference_dataset,
    method_info,
    preference_loss,
)
from .types import GenerationResult, ModelInfo, Stats

__version__ = "0.7.0"
__all__ = [
    "Engine",
    "Model",
    "DeviceInfo",
    "cuda_devices",
    "gpu_info",
    "resolve_device",
    "vram_report",
    "AuditEvent",
    "RateLimiter",
    "GenerationResult",
    "ModelInfo",
    "Stats",
    "verify_launch_package",
    "check_demo_permission",
    "DEFAULT_DEMO_PERMISSIONS",
    "DEFAULT_DEMO_DENY",
    "count_dataset_examples",
    "detect_dataset_format",
    "finetune_context",
    "FinetuneConfig",
    "Trainer",
    "TrainResult",
    "finetune",
    "iter_dataset",
    "METHODS",
    "method_info",
    "preference_loss",
    "iter_preference_dataset",
    "quantize_file",
    "quantize_sfw",
    "inspect_weights",
    "size_options",
    "compress_container",
    "SwiftBloodError",
    "InvalidModelError",
    "SignatureError",
    "ActionBlockedError",
    "BackendUnavailableError",
    "GenerationError",
    "__version__",
]
