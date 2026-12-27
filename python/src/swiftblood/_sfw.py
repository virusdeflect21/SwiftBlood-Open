"""Internal .sfw validation/extraction. Not part of the public API."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

from . import _verify
from .errors import InvalidModelError, SignatureError

_MAGIC = b"SFWRAW01"
_HDR = struct.Struct("<8sIIQQQQ32s32s16s")
_CH = 1 << 20
_MAX_MANIFEST = 64 << 20
_ALLOWED = {
    "adapter_model.safetensors", "adapter_config.json",
    "model.q8.safetensors", "model.q4.safetensors", "model.q5.safetensors",
    "model.q6.safetensors", "model.q16.safetensors",
    "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "vocab.json", "merges.txt", "tokenizer.model",
}
SYSTEM_PROMPT = "You are Swift Mini."
TOKENIZER_FILES = {
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "vocab.json", "merges.txt", "tokenizer.model",
}
_STREAM_CH = 8 << 20


def _hash_range(f, start: int, length: int):
    if start < 0 or length < 0:
        raise InvalidModelError("invalid model file")
    h = hashlib.sha256()
    f.seek(start)
    left = length
    while left:
        chunk = f.read(min(_CH, left))
        if not chunk:
            raise InvalidModelError("invalid model file")
        h.update(chunk)
        left -= len(chunk)
    return h


def load_manifest(
    path: str | Path,
    *,
    expected_key_id: str | None = None,
    revocations=None,
    require_signature: bool = False,
) -> tuple[dict[str, Any], int]:
    """Validate a .sfw file fail-closed. Returns (manifest, size_bytes).

    If the manifest embeds a signed launch package (``"keygate"``), its
    Ed25519 signature is verified and its bound SHA-256 must equal the
    payload hash; any failure rejects the file. Unsigned files load as
    before unless ``require_signature`` or ``expected_key_id`` is given.
    Launching never needs a private key.
    """
    p = Path(path)
    try:
        size = p.stat().st_size
        if not p.is_file() or size < 128:
            raise InvalidModelError("invalid model file")
        with open(p, "rb") as f:
            magic, ver, flags, nfiles, ntens, moff, mlen, msha, psha, res = _HDR.unpack(f.read(128))
            if magic != _MAGIC or ver != 1 or flags != 0 or res != b"\0" * 16:
                raise InvalidModelError("invalid model file")
            if mlen > _MAX_MANIFEST or moff < 128 or moff + mlen != size:
                raise InvalidModelError("invalid model file")
            if _hash_range(f, moff, mlen).digest() != msha:
                raise InvalidModelError("invalid model file")
            f.seek(moff)

            def _no_dup(pairs):
                d: dict[str, Any] = {}
                for k, v in pairs:
                    if k in d:
                        raise InvalidModelError("invalid model file")
                    d[k] = v
                return d

            manifest = json.loads(
                f.read(mlen),
                object_pairs_hook=_no_dup,
                parse_constant=lambda x: (_ for _ in ()).throw(InvalidModelError("invalid model file")),
            )
            if not isinstance(manifest, dict):
                raise InvalidModelError("invalid model file")
            if manifest.get("payload_sha256") != psha.hex():
                raise InvalidModelError("invalid model file")
            if manifest.get("source_payload_bytes") != moff - 128:
                raise InvalidModelError("invalid model file")
            files, tensors = manifest.get("files"), manifest.get("tensors")
            if not isinstance(files, list) or not isinstance(tensors, list):
                raise InvalidModelError("invalid model file")
            if nfiles != len(files) or ntens != len(tensors) or nfiles > 64 or ntens > 100000:
                raise InvalidModelError("invalid model file")

            def _is_sha(v: object) -> bool:
                return (
                    isinstance(v, str) and len(v) == 64
                    and all(c in "0123456789abcdef" for c in v)
                )

            seen: set[str] = set()
            for fe in files:
                name = fe.get("name") if isinstance(fe, dict) else None
                if name not in _ALLOWED or name in seen:
                    raise InvalidModelError("invalid model file")
                seen.add(name)
                off, sz = fe.get("archive_offset"), fe.get("size")
                if type(off) is not int or type(sz) is not int or off < 128 or sz < 0 or off + sz > moff:
                    raise InvalidModelError("invalid model file")
                if not _is_sha(fe.get("sha256")):
                    raise InvalidModelError("invalid model file")
            for t in tensors:
                if not isinstance(t, dict):
                    raise InvalidModelError("invalid model file")
                off, nb = t.get("archive_offset"), t.get("nbytes")
                if type(off) is not int or type(nb) is not int or off < 128 or nb < 0 or off + nb > moff:
                    raise InvalidModelError("invalid model file")
                if not _is_sha(t.get("sha256")):
                    raise InvalidModelError("invalid model file")
            # Single sequential pass over the payload. The payload hash
            # (in the header, and repeated in the hash-authenticated
            # manifest) covers every embedded file and tensor byte, so
            # re-hashing each file/tensor range separately is redundant.
            if _hash_range(f, 128, moff - 128).digest() != psha:
                raise InvalidModelError("invalid model file")
    except InvalidModelError:
        raise
    except Exception:
        raise InvalidModelError("invalid model file") from None
    kind = (manifest.get("swift_mini") or {}).get("kind")
    if kind not in ("full_model_q8", "full_model_q4", "full_model_q5",
                    "full_model_q6", "full_model_q16", "lora_adapter"):
        raise InvalidModelError("invalid model file")
    # Encrypted owner blob: presence/structure only, never decrypted here.
    _verify.owner_blob_metadata(manifest.get("owner_blob"))
    keygate = manifest.get("keygate")
    if keygate is None:
        if require_signature or expected_key_id is not None:
            raise SignatureError("model file is not signed")
    else:
        # Verify-only: signature + bound SHA-256 == payload hash.
        # Quantized packages preserve key identity via attestation:
        # original signature binds source payload, attestation links
        # source -> quantized payload under the same key_id.
        att = manifest.get("quantization")
        if att and not att.get("signed") and \
                keygate["manifest"].get("weights_sha256") != \
                manifest["payload_sha256"]:
            if att.get("quantized_payload_sha256") != \
                    manifest["payload_sha256"]:
                raise SignatureError("quantization attestation mismatch")
            if att.get("source_payload_sha256") != \
                    keygate["manifest"].get("weights_sha256"):
                raise SignatureError("quantization attestation mismatch")
            if att.get("key_id") != keygate["manifest"].get("key_id"):
                raise SignatureError("quantization key_id mismatch")
            _verify.verify_signed_package(
                keygate,
                expected_weights_sha256=att["source_payload_sha256"],
                expected_key_id=expected_key_id,
                revocations=revocations,
            )
        else:
            _verify.verify_signed_package(
                keygate,
                expected_weights_sha256=manifest["payload_sha256"],
                expected_key_id=expected_key_id,
                revocations=revocations,
            )
    return manifest, size


def tokenizer_entries(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Tokenizer file entries, without reading or parsing them (lazy)."""
    return [fe for fe in manifest.get("files", []) if fe.get("name") in TOKENIZER_FILES]


def stream_tensors(
    path: str | Path, manifest: dict[str, Any], *, chunk_size: int = _STREAM_CH
) -> tuple[int, int]:
    """Stream tensor bytes sequentially in bounded chunks.

    Returns (bytes_streamed, tensor_count). Tokenizer/config ranges are
    not read. Caller must have validated the manifest first.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    tensors = sorted(manifest.get("tensors", []), key=lambda t: t["archive_offset"])
    total = 0
    with open(path, "rb") as f:
        for t in tensors:
            f.seek(t["archive_offset"])
            left = t["nbytes"]
            while left:
                chunk = f.read(min(chunk_size, left))
                if not chunk:
                    raise InvalidModelError("invalid model file")
                total += len(chunk)
                left -= len(chunk)
    return total, len(tensors)


def extract(
    path: str | Path,
    manifest: dict[str, Any],
    dest: str | Path,
    *,
    only: set[str] | None = None,
    exclude: set[str] | None = None,
) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as f:
        for fe in manifest["files"]:
            if only is not None and fe["name"] not in only:
                continue
            if exclude is not None and fe["name"] in exclude:
                continue
            fd = os.open(dest / fe["name"], os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            with os.fdopen(fd, "wb") as out:
                f.seek(fe["archive_offset"])
                left = fe["size"]
                while left:
                    chunk = f.read(min(_CH, left))
                    if not chunk:
                        raise InvalidModelError("invalid model file")
                    out.write(chunk)
                    left -= len(chunk)
    return dest
