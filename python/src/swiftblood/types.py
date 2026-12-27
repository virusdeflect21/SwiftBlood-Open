from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int
    status: str = "OK"
    # Signer key_id when the .sfw carries a verified launch signature,
    # else None (unsigned package; see Model(require_signature=True)).
    key_id: str | None = None
    signed: bool = False
    # Encrypted owner blob (training metadata) presence only; the public
    # launching package never decrypts it.
    owner_blob_present: bool = False
    owner_blob_purpose: str | None = None


@dataclass
class Stats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    ttft_seconds: float = 0.0
    device: str | None = None
    vram_peak_bytes: int | None = None

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / self.prefill_seconds if self.prefill_seconds > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return self.completion_tokens / self.decode_seconds if self.decode_seconds > 0 else 0.0

    # Familiar aliases
    @property
    def tps(self) -> float:
        return self.decode_tps

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prefill_tps": round(self.prefill_tps, 2),
            "decode_tps": round(self.decode_tps, 2),
            "ttft_seconds": round(self.ttft_seconds, 4),
            "device": self.device,
            "vram_peak_bytes": self.vram_peak_bytes,
        }


@dataclass
class GenerationResult:
    text: str
    stats: Stats = field(default_factory=Stats)
    finish_reason: str = "stop"

    def __str__(self) -> str:
        return self.text
