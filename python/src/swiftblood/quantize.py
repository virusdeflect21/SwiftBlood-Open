"""Non-gated quantization: convert/inspect/export launch weights.

No key needed to quantize. Default is Q8 (deliverable floor); Q4/Q5/Q6
are available by explicit user choice with an intelligence-loss
warning, and Q8+ (fp16/bf16/fp32 passthrough-convert) is supported.

Quantizing a signed package changes its bytes, so the old signature no
longer applies: output is unsigned (``signed: False`` in the sidecar
report) and re-signing a deliverable manifest is closed-side only.
Finetuning remains key-gated; quantization does not unlock it.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

SUPPORTED_BITS = (4, 5, 6, 8, 16)
_DTYPES = {"F64": ("d", 8), "F32": ("f", 4), "F16": ("e", 2),
           "I64": ("q", 8), "I32": ("i", 4), "I16": ("h", 2),
           "I8": ("b", 1), "U8": ("B", 1), "BOOL": ("?", 1)}


def _read_safetensors(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("invalid safetensors file")
    (hlen,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + hlen])
    return header, data[8 + hlen:]


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]],
                       metadata: dict[str, str] | None = None) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + len(raw)]}
        payload += raw
        offset += len(raw)
    hbytes = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))


def _decode_floats(dtype: str, raw: bytes) -> list[float]:
    if dtype == "BF16":
        out = []
        for (u,) in struct.iter_unpack("<H", raw):
            out.append(struct.unpack("<f", struct.pack("<I", u << 16))[0])
        return out
    fmt, size = _DTYPES[dtype]
    return [float(v[0]) for v in struct.iter_unpack("<" + fmt, raw)]


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def inspect_weights(path: str | Path) -> dict:
    """Inspect a .safetensors file: tensors, dtypes, sizes, Q-estimates."""
    p = Path(path)
    header, payload = _read_safetensors(p)
    tensors = []
    total_params = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        shape = info["shape"]
        n = _numel(shape) if shape else 1
        total_params += n
        tensors.append({"name": name, "dtype": info["dtype"],
                        "shape": shape, "params": n,
                        "bytes": info["data_offsets"][1]
                        - info["data_offsets"][0]})
    return {"path": str(p), "size_bytes": p.stat().st_size,
            "tensors": tensors, "total_params": total_params,
            "estimated_bytes": {f"q{b}": (total_params * b + 7) // 8
                                for b in (4, 5, 6, 8)},
            "metadata": header.get("__metadata__", {})}


def _pack_codes(codes: list[int], bits: int) -> bytes:
    if bits == 8:
        return struct.pack(f"<{len(codes)}b", *codes)
    out = bytearray()
    acc = acc_bits = 0
    mask = (1 << bits) - 1
    for c in codes:
        acc |= (c & mask) << acc_bits
        acc_bits += bits
        while acc_bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
    if acc_bits:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack_codes(raw: bytes, bits: int, count: int) -> list[int]:
    """Inverse of packed sub-byte codes (signed, two's complement)."""
    if bits == 8:
        return list(struct.unpack(f"<{count}b", raw[:count]))
    out, acc, acc_bits, idx = [], 0, 0, 0
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    while len(out) < count:
        while acc_bits < bits:
            acc |= raw[idx] << acc_bits
            idx += 1
            acc_bits += 8
        v = acc & mask
        acc >>= bits
        acc_bits -= bits
        out.append(v - (1 << bits) if v & sign else v)
    return out


def quantize_tensor(values: list[float], shape: list[int],
                    bits: int) -> tuple[bytes, list[float]]:
    """Per-row symmetric quantization. Returns (packed codes, scales)."""
    if bits not in SUPPORTED_BITS or bits == 16:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}")
    rows = shape[0] if len(shape) >= 2 else 1
    cols = len(values) // rows if rows else len(values)
    qmax = (1 << (bits - 1)) - 1
    codes: list[int] = []
    scales: list[float] = []
    for r in range(rows):
        row = values[r * cols:(r + 1) * cols]
        peak = max((abs(v) for v in row), default=0.0)
        scale = peak / qmax if peak else 1.0
        scales.append(scale)
        for v in row:
            codes.append(max(-qmax - 1, min(qmax, round(v / scale))))
    return _pack_codes(codes, bits), scales


def dequantize_tensor(raw: bytes, scales: list[float], shape: list[int],
                      bits: int) -> list[float]:
    rows = shape[0] if len(shape) >= 2 else 1
    count = _numel(shape) if shape else 1
    cols = count // rows
    codes = unpack_codes(raw, bits, count)
    return [codes[r * cols + i] * scales[r]
            for r in range(rows) for i in range(cols)]


def quantize_file(input_path: str | Path, output_path: str | Path,
                  bits: int = 8) -> dict:
    """Quantize a .safetensors file. Non-gated; default Q8 deliverable.

    Q4/Q5/Q6: allowed by user choice, report carries an
    intelligence-loss warning. Bits=16: Q8+ fp16 export.
    Output tensors: ``name.__q<bits>`` packed codes (U8; I8 for Q8)
    plus ``name.__q<bits>scale`` per-row F32 scales. A sidecar
    ``<output>.quantize.json`` report is written; signed inputs become
    unsigned outputs (re-signing is closed-side only).
    """
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS} "
                         "(Q4/Q5/Q6/Q8/Q8+)")
    src, dst = Path(input_path), Path(output_path)
    header, payload = _read_safetensors(src)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = payload[start:end]
        shape = info["shape"]
        if bits == 16:
            values = _decode_floats(info["dtype"], raw) \
                if info["dtype"] in _DTYPES or info["dtype"] == "BF16" \
                else None
            if values is None:
                out[name] = (info["dtype"], shape, raw)
            else:
                out[name] = ("F16", shape,
                             struct.pack(f"<{len(values)}e", *values))
            continue
        if info["dtype"] not in ("F64", "F32", "F16", "BF16"):
            out[name] = (info["dtype"], shape, raw)  # non-float: copy
            continue
        values = _decode_floats(info["dtype"], raw)
        packed, scales = quantize_tensor(values, shape, bits)
        out[f"{name}.__q{bits}"] = ("I8" if bits == 8 else "U8",
                                    [len(packed)], packed)
        out[f"{name}.__q{bits}scale"] = (
            "F32", [len(scales)],
            struct.pack(f"<{len(scales)}f", *scales))
        out[f"{name}.__shape"] = ("I64", [len(shape)],
                                  struct.pack(f"<{len(shape)}q", *shape))
    warning = None
    if bits < 8:
        warning = (f"Q{bits} is below the Q8 deliverable floor: expect "
                   "intelligence loss vs Q8/Q8+. User-choice export only.")
    _write_safetensors(dst, out, metadata={
        "swiftblood_quantize_bits": str(bits),
        "swiftblood_signed": "false",
    })
    report = {
        "input": str(src), "output": str(dst), "bits": bits,
        "input_bytes": src.stat().st_size,
        "output_bytes": dst.stat().st_size,
        "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "signed": False,
        "signature_note": "quantized output is unsigned; re-signing a "
                          "deliverable manifest is closed-side only",
        "warning": warning,
        "gated": False,
    }
    Path(str(dst) + ".quantize.json").write_text(json.dumps(report, indent=2))
    return report


def quantize_sfw(input_path: str | Path, output_path: str | Path,
                 bits: int = 8, *, key: str | None = None,
                 key_file: str | Path | None = None) -> dict:
    """Quantize a signed .sfw, preserving key identity. Non-gated.

    Same key_id / public key / encrypted owner blob / permissions are
    carried over; manifest + header payload hash are updated for the
    quantized payload and a quantization attestation links source ->
    quantized payload hashes. Without the owner key the original
    signature cannot cover the new manifest, so identity is preserved
    via attestation (launch verification checks original signature +
    attestation + key_id) and finetune remains gated by the same key.
    With the owner key supplied, the updated manifest is re-signed
    under the same key_id. Key is never logged/echoed/stored.
    """
    from . import _sfw, _verify

    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}")
    src, dst = Path(input_path), Path(output_path)
    manifest, _ = _sfw.load_manifest(src)
    keygate = manifest.get("keygate")
    # extract embedded files to temp, quantize the weights file
    import tempfile
    with tempfile.TemporaryDirectory(prefix="swiftblood-quant-") as td:
        td = Path(td)
        _sfw.extract(src, manifest, td)
        weights_name = next(
            (f["name"] for f in manifest["files"]
             if f["name"].endswith(".safetensors")), None)
        if weights_name is None:
            raise ValueError("no safetensors weights in .sfw")
        qpath = td / f"model.q{bits}.safetensors"
        if bits == 16:
            qpath = td / "model.q16.safetensors"
        report = quantize_file(td / weights_name, qpath, bits=bits)
        # rebuild payload: quantized weights + other files unchanged
        blobs = []
        for fe in manifest["files"]:
            if fe["name"] == weights_name:
                blobs.append((qpath.name, qpath.read_bytes()))
            else:
                blobs.append((fe["name"], (td / fe["name"]).read_bytes()))
        # tensors index from quantized safetensors
        qheader, qpayload = _read_safetensors(qpath)
        payload = b""
        files = []
        offsets = {}
        for name, data in blobs:
            offsets[name] = 128 + len(payload)
            files.append({"name": name, "archive_offset": offsets[name],
                          "size": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
            payload += data
        tensors = []
        qoff = offsets[qpath.name]
        # safetensors payload starts after its header inside the blob
        (hlen,) = struct.unpack("<Q", qpath.read_bytes()[:8])
        for tname, info in qheader.items():
            if tname == "__metadata__":
                continue
            s, e = info["data_offsets"]
            tensors.append({
                "name": tname,
                "archive_offset": qoff + 8 + hlen + s,
                "nbytes": e - s,
                "sha256": hashlib.sha256(qpayload[s:e]).hexdigest(),
            })
        payload_sha = hashlib.sha256(payload).hexdigest()
        new_manifest = dict(manifest)
        new_manifest["files"] = files
        new_manifest["tensors"] = tensors
        new_manifest["payload_sha256"] = payload_sha
        new_manifest["source_payload_bytes"] = len(payload)
        kind = (manifest.get("swift_mini") or {}).get("kind", "full_model_q8")
        if kind.startswith("full_model"):
            new_manifest["swift_mini"] = {
                **(manifest.get("swift_mini") or {}),
                "kind": f"full_model_q{bits}"}
        signed = False
        if keygate:
            # preserve identity exactly: same manifest key fields/blob/perms
            new_keygate = json.loads(json.dumps(keygate))
            if key or key_file:
                from .training import _ed25519_sign, _read_key
                seed = _read_key(key, key_file, prompt=False)
                try:
                    m2 = dict(new_keygate["manifest"])
                    m2["weights_sha256"] = payload_sha
                    sig = _ed25519_sign(seed, _verify._canon(m2))
                finally:
                    for i in range(len(seed)):
                        seed[i] = 0
                # verify re-sign matches preserved public key
                if not _verify.ed25519_verify(
                        bytes.fromhex(m2["public_key_hex"]),
                        _verify._canon(m2), sig):
                    raise ValueError(
                        "supplied key does not match model key_id; "
                        "quantized output not written")
                new_keygate = {"manifest": m2, "signature_hex": sig.hex(),
                               "alg": "Ed25519", "hash": "SHA-256"}
                signed = True
            new_manifest["keygate"] = new_keygate
            new_manifest["quantization"] = {
                "bits": bits,
                "source_payload_sha256": manifest["payload_sha256"],
                "quantized_payload_sha256": payload_sha,
                "key_id": keygate["manifest"]["key_id"],
                "identity_preserved": True,
                "signed": signed,
                "warning": report["warning"],
            }
        mbytes = json.dumps(new_manifest).encode()
        hdr = struct.Struct("<8sIIQQQQ32s32s16s").pack(
            b"SFWRAW01", 1, 0, len(files), len(tensors),
            128 + len(payload), len(mbytes),
            hashlib.sha256(mbytes).digest(),
            hashlib.sha256(payload).digest(), b"\0" * 16)
        dst.write_bytes(hdr + payload + mbytes)
    result = {**report, "input": str(src), "output": str(dst),
              "signed": signed,
              "key_id": (keygate["manifest"]["key_id"] if keygate else None),
              "identity_preserved": bool(keygate),
              "owner_blob_preserved": bool(manifest.get("owner_blob")),
              "finetune_gated": bool(keygate)}
    Path(str(dst) + ".quantize.json").write_text(json.dumps(result, indent=2))
    return result


def size_options(path: str | Path) -> dict:
    """Size/intelligence tradeoff report. Default: Q8 lossless.

    Estimates per quant level plus lossless container savings
    (zstd if available, else lzma), dedup/tied-tensor savings, and
    tokenizer compression, without modifying the file.
    """
    import gzip
    import lzma
    p = Path(path)
    # Large files: estimate container ratio from an 8 MiB sample
    # instead of compressing gigabytes for a report.
    raw = p.read_bytes() if p.stat().st_size <= (64 << 20) else \
        p.open("rb").read(8 << 20)
    sampled = p.stat().st_size > (64 << 20)
    report: dict[str, Any] = {"path": str(p),
                              "size_bytes": p.stat().st_size,
                              "sampled_estimate": sampled,
                              "default": "q8-lossless-container",
                              "options": {}}
    # lossless container
    try:
        import zstandard
        comp = zstandard.ZstdCompressor(level=19).compress(raw)
        report["options"]["zstd_lossless"] = {
            "bytes": len(comp), "intelligence_loss": "none (lossless)"}
    except ImportError:
        comp = lzma.compress(raw, preset=6)
        report["options"]["lzma_lossless"] = {
            "bytes": len(comp), "intelligence_loss": "none (lossless)",
            "note": "zstandard not installed; lzma fallback"}
    report["options"]["gzip_lossless"] = {
        "bytes": len(gzip.compress(raw, compresslevel=9)),
        "intelligence_loss": "none (lossless)"}
    if sampled:
        ratio = p.stat().st_size / len(raw)
        for opt in report["options"].values():
            if "bytes" in opt:
                opt["estimated_bytes"] = int(opt.pop("bytes") * ratio)
    if p.suffix == ".safetensors":
        info = inspect_weights(p)
        params = info["total_params"]
        # dedup/tied: identical tensor bytes stored once
        header, payload = _read_safetensors(p)
        seen: dict[str, int] = {}
        dedup_save = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            digest = hashlib.sha256(payload[s:e]).hexdigest()
            if digest in seen:
                dedup_save += e - s
            seen[digest] = e - s
        report["dedup_tied_savings_bytes"] = dedup_save
        for bits in (4, 5, 6, 8, 16):
            est = (params * bits + 7) // 8
            report["options"][f"q{bits}"] = {
                "estimated_bytes": est,
                "intelligence_loss": (
                    "none beyond Q8 floor" if bits >= 8 else
                    f"Q{bits} below Q8 floor: expect intelligence loss"),
                "default": bits == 8,
            }
    if p.suffix == ".sfw":
        from . import _sfw
        manifest, size = _sfw.load_manifest(p)
        report["key_id"] = ((manifest.get("keygate") or {})
                            .get("manifest", {}).get("key_id"))
        report["identity_preserved_on_quantize"] = bool(
            manifest.get("keygate"))
        tok_bytes = sum(f["size"] for f in manifest["files"]
                        if f["name"] in _sfw.TOKENIZER_FILES)
        report["tokenizer_bytes"] = tok_bytes
        report["tokenizer_compression_note"] = (
            "tokenizer files compress losslessly in container; "
            "see zstd/lzma option bytes")
        # dedup across embedded files/tensors by sha
        shas = [f["sha256"] for f in manifest["files"]]
        report["duplicate_embedded_files"] = len(shas) - len(set(shas))
    return report


def compress_container(input_path: str | Path, output_path: str | Path,
                       codec: str = "zstd") -> dict:
    """Lossless container compression (zstd, lzma fallback). Same key:
    bytes inside are unchanged after decompression, so signed manifest,
    key_id, owner blob and permissions are preserved exactly."""
    src, dst = Path(input_path), Path(output_path)
    raw = src.read_bytes()
    used = codec
    if codec == "zstd":
        try:
            import zstandard
            comp = zstandard.ZstdCompressor(level=19).compress(raw)
        except ImportError:
            import lzma
            comp = lzma.compress(raw, preset=6)
            used = "lzma (zstandard unavailable)"
    elif codec == "lzma":
        import lzma
        comp = lzma.compress(raw, preset=6)
    elif codec == "gzip":
        import gzip
        comp = gzip.compress(raw, compresslevel=9)
    else:
        raise ValueError("codec must be zstd, lzma, or gzip")
    dst.write_bytes(comp)
    return {"input": str(src), "output": str(dst), "codec": used,
            "input_bytes": len(raw), "output_bytes": len(comp),
            "intelligence_loss": "none (lossless)",
            "key_preserved": True}
