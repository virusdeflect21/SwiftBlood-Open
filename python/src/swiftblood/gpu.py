"""GPU detection, device selection, and VRAM reporting.

Public launching support only. This module never fabricates speed:
it reports what torch/CUDA actually expose, and explicit CUDA requests
fail closed instead of silently falling back to CPU.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .errors import BackendUnavailableError


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    total_vram_bytes: int | None = None
    free_vram_bytes: int | None = None
    capability: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def cuda_devices(torch_module=None) -> list[DeviceInfo]:
    """List CUDA devices visible to torch ([] when unavailable)."""
    torch = torch_module if torch_module is not None else _torch()
    if torch is None or not torch.cuda.is_available():
        return []
    devices: list[DeviceInfo] = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free = total = None
        try:
            free, total = torch.cuda.mem_get_info(index)
        except Exception:
            total = getattr(props, "total_memory", None)
        capability = None
        major = getattr(props, "major", None)
        minor = getattr(props, "minor", None)
        if major is not None and minor is not None:
            capability = f"{major}.{minor}"
        devices.append(DeviceInfo(
            index=index,
            name=str(getattr(props, "name", f"cuda:{index}")),
            total_vram_bytes=int(total) if total else None,
            free_vram_bytes=int(free) if free else None,
            capability=capability,
        ))
    return devices


def gpu_info(torch_module=None) -> dict:
    """Machine-readable GPU report; safe without torch/CUDA."""
    torch = torch_module if torch_module is not None else _torch()
    if torch is None:
        return {"torch_installed": False, "cuda_available": False,
                "device_count": 0, "devices": [],
                "note": "install swiftblood[hf] with a CUDA torch build"}
    available = bool(torch.cuda.is_available())
    devices = cuda_devices(torch)
    return {
        "torch_installed": True,
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": available,
        "device_count": len(devices),
        "devices": [d.as_dict() for d in devices],
    }


def resolve_device(requested: str | None = None, *,
                   cuda_available: bool | None = None,
                   device_count: int | None = None,
                   allow_cpu_fallback: bool = False,
                   torch_module=None) -> str:
    """Resolve ``auto``/``cuda``/``cuda:N``/``cpu`` to a concrete device.

    ``auto``/None picks CUDA when present, otherwise CPU (reported by
    callers, never hidden). An explicit CUDA request fails closed when
    CUDA is unavailable unless ``allow_cpu_fallback=True`` was passed
    explicitly. CPU is always explicit when requested.
    """
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    if req not in ("auto", "cuda") and not (
            req.startswith("cuda:") and req[5:].isdigit()):
        raise BackendUnavailableError(
            f"unknown device {requested!r}; use auto, cpu, cuda, or cuda:N")
    if cuda_available is None or device_count is None:
        torch = torch_module if torch_module is not None else _torch()
        if torch is None:
            cuda_available = False if cuda_available is None else cuda_available
            device_count = 0 if device_count is None else device_count
        else:
            if cuda_available is None:
                cuda_available = bool(torch.cuda.is_available())
            if device_count is None:
                device_count = int(torch.cuda.device_count()) if cuda_available else 0
    if req == "auto":
        return "cuda:0" if cuda_available and device_count else "cpu"
    index = int(req[5:]) if req.startswith("cuda:") else 0
    if not cuda_available or index >= device_count:
        if allow_cpu_fallback:
            return "cpu"
        raise BackendUnavailableError(
            f"CUDA device {req} requested but unavailable "
            f"(cuda_available={bool(cuda_available)}, "
            f"device_count={device_count}); pass device='cpu' or "
            "allow_cpu_fallback=True explicitly")
    return f"cuda:{index}"


def vram_report(device: str, torch_module=None) -> dict:
    """Allocated/reserved/peak VRAM for a CUDA device ({} on CPU)."""
    if not device.startswith("cuda"):
        return {"device": device, "vram_peak_bytes": None}
    torch = torch_module if torch_module is not None else _torch()
    if torch is None or not torch.cuda.is_available():
        return {"device": device, "vram_peak_bytes": None}
    index = int(device[5:]) if device.startswith("cuda:") else 0
    free, total = torch.cuda.mem_get_info(index)
    return {
        "device": device,
        "vram_total_bytes": int(total),
        "vram_free_bytes": int(free),
        "vram_allocated_bytes": int(torch.cuda.memory_allocated(index)),
        "vram_reserved_bytes": int(torch.cuda.memory_reserved(index)),
        "vram_peak_bytes": int(torch.cuda.max_memory_allocated(index)),
    }


def reset_vram_peak(device: str, torch_module=None) -> None:
    if not device.startswith("cuda"):
        return
    torch = torch_module if torch_module is not None else _torch()
    if torch is not None and torch.cuda.is_available():
        index = int(device[5:]) if device.startswith("cuda:") else 0
        torch.cuda.reset_peak_memory_stats(index)


def apply_int8_weight_only(model) -> str:
    """Apply torchao int8 weight-only quantization, or fail closed."""
    try:
        from torchao.quantization import int8_weight_only, quantize_
    except ImportError:
        raise BackendUnavailableError(
            "int8=True needs torchao: pip install torchao") from None
    quantize_(model, int8_weight_only())
    return "torchao-int8-weight-only"


def static_cache_kwargs(enabled: bool) -> dict:
    """HF generate kwargs for static cache (warm up same shape first)."""
    return {"cache_implementation": "static"} if enabled else {}
