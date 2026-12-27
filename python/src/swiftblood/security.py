"""Anti-abliteration / key controls for the public launcher.

Goal: detect and block weight modification (including refusal-direction
removal / abliteration) *inside the official pipeline* via signed
manifest hashes, permissions, and key-gated finetune/modify/extract/
export actions, plus audit and rate/abuse hooks.

Honest limit: readable client-side weights can be modified outside the
official pipeline by whoever holds the file. This is integrity and
ownership control, not DRM. Hosted enforcement (weights never leave
the server, signed job requests, server-side revocation/rate limits)
is the strong control.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .errors import ActionBlockedError

# Actions that can change, copy out, or derive from weights. All need
# an owner-key proof in the official pipeline.
GATED_ACTIONS = {
    "finetune", "train", "export", "modify", "merge", "distill",
    "extract", "abliterate", "quantize-export",
}
LAUNCH_ACTIONS = {"launch", "infer", "inspect"}


@dataclass(frozen=True)
class AuditEvent:
    action: str
    allowed: bool
    key_id: str | None = None
    detail: str = ""
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return asdict(self)


class RateLimiter:
    """Simple token-bucket abuse hook (per process; hosted = server)."""

    def __init__(self, per_minute: float | None = None):
        self.per_minute = per_minute
        self._tokens = float(per_minute) if per_minute else 0.0
        self._last = time.monotonic()

    def check(self, action: str = "infer") -> None:
        if not self.per_minute:
            return
        now = time.monotonic()
        self._tokens = min(
            float(self.per_minute),
            self._tokens + (now - self._last) * self.per_minute / 60.0)
        self._last = now
        if self._tokens < 1.0:
            raise ActionBlockedError(
                f"{action} rate limit exceeded "
                f"({self.per_minute}/min); hosted limits are authoritative")
        self._tokens -= 1.0


def check_permission(manifest: dict, action: str) -> None:
    """Signed-manifest permission gate, fail-closed when explicit.

    Launch requires permissions.launch=true (enforced at signature
    verification). Gated actions require the matching permission to
    not be explicitly false, and still need an owner-key proof.
    """
    keygate = manifest.get("keygate") or {}
    signed = keygate.get("manifest") or {}
    perms = signed.get("permissions")
    if action in LAUNCH_ACTIONS:
        if isinstance(perms, dict) and perms.get("launch") is not True \
                and keygate:
            raise ActionBlockedError(
                "launch not permitted by signed manifest")
        return
    if action in GATED_ACTIONS:
        if isinstance(perms, dict) and perms.get(action) is False:
            raise ActionBlockedError(
                f"{action} not permitted by signed manifest permissions")
        return
    raise ActionBlockedError(f"unknown action {action!r} (fail-closed)")


def fingerprint(manifest: dict, size_bytes: int) -> dict:
    """Stable model fingerprint for watermark/lineage checks.

    Derived from signed payload hash + signer key_id when present.
    A modified/abliterated copy changes payload hash, so its
    fingerprint will not match the signed original; re-signing under
    another key changes key_id. Pin expected values to detect swaps.
    """
    payload = str(manifest.get("payload_sha256") or "")
    keygate = manifest.get("keygate") or {}
    signed = keygate.get("manifest") or {}
    key_id = signed.get("key_id")
    material = f"{payload}:{key_id or 'unsigned'}:{size_bytes}".encode()
    return {
        "fingerprint_sha256": hashlib.sha256(material).hexdigest(),
        "payload_sha256": payload or None,
        "key_id": key_id,
        "signed": bool(keygate),
        "size_bytes": size_bytes,
        "watermark_present": bool(
            signed.get("watermark") or manifest.get("watermark")),
    }


def emit_audit(hook: Callable[[dict], None] | None,
               log: list[dict], event: AuditEvent) -> None:
    record = event.as_dict()
    log.append(record)
    if hook is not None:
        hook(record)
