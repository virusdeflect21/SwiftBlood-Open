"""Verify-only launch signature / SHA-256 checking.

Launching a signed model package needs no key: this module only
*verifies* an Ed25519 signature over a package manifest and the
SHA-256 it binds. It contains no signing, key generation, private-key,
or finetuning code -- those stay out of the public launching package.
Only the closed-source side generates keys and signs packages; this
open package allows finetuning via keys through the verify/challenge
interface (verify_action_proof) and nothing more.

A signed package is::

    {"manifest": {"format": "swiftblood-keygate/1",
                  "model": <name>,
                  "weights_sha256": <hex>,
                  "public_key_hex": <hex>,
                  "key_id": <first 16 hex of SHA-256(public key)>,
                  "permissions": {"launch": true, ...},
                  ...},
     "signature_hex": <Ed25519 signature over canonical manifest JSON>,
     "alg": "Ed25519", "hash": "SHA-256"}

Inside a ``.sfw`` file the signed package may be embedded as the
manifest's ``"keygate"`` entry; there ``weights_sha256`` binds the
``.sfw`` payload hash. As a sidecar JSON file it binds the SHA-256 of
the weights file it accompanies.

Honest limit: a valid signature proves the manifest was signed by
whoever holds the matching private key and that the bound bytes are
unchanged. It does not prove *whose* key that is -- pin
``expected_key_id`` (or check the returned ``key_id`` against a
registry) to authenticate the signer. Anyone can sign their own
package with their own key; the ``key_id`` will differ.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .errors import ActionBlockedError, SignatureError

_FORMAT = "swiftblood-keygate/1"
_CH = 1 << 20

# --- Ed25519 verification only (RFC 8032 reference equations) ---
# No secret material is handled here, so the non-constant-time pure
# Python arithmetic below is acceptable for manifest verification.
_q = 2**255 - 19
_l = 2**252 + 27742317777372353535851937790883648493
_d = (-121665 * pow(121666, _q - 2, _q)) % _q
_I = pow(2, (_q - 1) // 4, _q)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_d * y * y + 1, _q - 2, _q)
    x = pow(xx, (_q + 3) // 8, _q)
    if (x * x - xx) % _q != 0:
        x = (x * _I) % _q
    if x % 2 != 0:
        x = _q - x
    return x


_By = (4 * pow(5, _q - 2, _q)) % _q
_B = [_xrecover(_By) % _q, _By % _q]


def _edwards(P, Q):
    x1, y1 = P
    x2, y2 = Q
    denom = pow(1 + _d * x1 * x2 * y1 * y2, _q - 2, _q)
    x3 = (x1 * y2 + x2 * y1) * denom % _q
    denom2 = pow(1 - _d * x1 * x2 * y1 * y2, _q - 2, _q)
    y3 = (y1 * y2 + x1 * x2) * denom2 % _q
    return [x3, y3]


def _scalarmult(P, e: int):
    if e == 0:
        return [0, 1]
    Q = _scalarmult(P, e // 2)
    Q = _edwards(Q, Q)
    if e & 1:
        Q = _edwards(Q, P)
    return Q


def _bit(h: bytes, i: int) -> int:
    return (h[i // 8] >> (i % 8)) & 1


def _decodepoint(s: bytes):
    y = sum(2**i * _bit(s, i) for i in range(255))
    if y >= _q:
        raise ValueError("point out of range")
    x = _xrecover(y)
    if x & 1 != _bit(s, 255):
        x = _q - x
    if (-x * x + y * y - 1 - _d * x * x * y * y) % _q != 0:
        raise ValueError("point not on curve")
    return [x, y]


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """True iff ``signature`` is a valid Ed25519 signature of ``message``."""
    try:
        if len(public_key) != 32 or len(signature) != 64:
            return False
        R = _decodepoint(signature[:32])
        A = _decodepoint(public_key)
        S = int.from_bytes(signature[32:64], "little")
        if S >= _l:
            return False
        h = int.from_bytes(
            hashlib.sha512(signature[:32] + public_key + message).digest(),
            "little",
        ) % _l
        return _scalarmult(_B, S) == _edwards(R, _scalarmult(A, h))
    except Exception:
        return False


# --- package verification (fail-closed) ---

def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _is_hex(v: object, nchars: int) -> bool:
    return (
        isinstance(v, str)
        and len(v) == nchars
        and all(c in "0123456789abcdef" for c in v)
    )


def key_id_of(public_key: bytes) -> str:
    return hashlib.sha256(public_key).hexdigest()[:16]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CH), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_signed_package(
    package: dict[str, Any],
    *,
    weights_path: str | Path | None = None,
    expected_weights_sha256: str | None = None,
    expected_key_id: str | None = None,
    revocations: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Verify a signed launch package; raise SignatureError on any failure.

    Checks, fail-closed: structure, format, key_id derivation, Ed25519
    signature over the canonical manifest, launch permission, optional
    signer pinning (``expected_key_id``), optional revocation list, and
    the bound SHA-256 against ``weights_path`` (streamed) and/or
    ``expected_weights_sha256`` when given.
    """
    try:
        if not isinstance(package, dict):
            raise SignatureError("invalid signed package")
        if package.get("alg", "Ed25519") != "Ed25519":
            raise SignatureError("invalid signed package")
        if package.get("hash", "SHA-256") != "SHA-256":
            raise SignatureError("invalid signed package")
        m = package["manifest"]
        if not isinstance(m, dict) or m.get("format") != _FORMAT:
            raise SignatureError("invalid signed package")
        if not _is_hex(m.get("public_key_hex"), 64):
            raise SignatureError("invalid signed package")
        if not _is_hex(package.get("signature_hex"), 128):
            raise SignatureError("invalid signed package")
        if not _is_hex(m.get("weights_sha256"), 64):
            raise SignatureError("invalid signed package")
        if not isinstance(m.get("model"), str) or not m["model"]:
            raise SignatureError("invalid signed package")
        perms = m.get("permissions")
        if not isinstance(perms, dict) or perms.get("launch") is not True:
            raise SignatureError("launch not permitted by signed manifest")
        pub = bytes.fromhex(m["public_key_hex"])
        if key_id_of(pub) != m.get("key_id"):
            raise SignatureError("key_id mismatch")
        if expected_key_id is not None and m["key_id"] != expected_key_id:
            raise SignatureError("signer key_id does not match expected key_id")
        if revocations is not None and m["key_id"] in set(revocations):
            raise SignatureError("signer key revoked")
        sig = bytes.fromhex(package["signature_hex"])
        if not ed25519_verify(pub, _canon(m), sig):
            raise SignatureError("manifest signature invalid")
        if expected_weights_sha256 is not None and (
            m["weights_sha256"] != expected_weights_sha256
        ):
            raise SignatureError("weights SHA-256 mismatch")
        if weights_path is not None and (
            sha256_file(weights_path) != m["weights_sha256"]
        ):
            raise SignatureError("weights SHA-256 mismatch")
    except SignatureError:
        raise
    except Exception:
        raise SignatureError("invalid signed package") from None
    return {
        "allowed": True,
        "action": "launch",
        "model": m["model"],
        "key_id": m["key_id"],
        "weights_sha256": m["weights_sha256"],
        "proof": "ed25519-signature+sha256",
    }


def verify_launch_package(
    package: dict[str, Any] | str | Path,
    weights_path: str | Path | None = None,
    *,
    expected_key_id: str | None = None,
    revocations: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Verify a signed launch package (dict or sidecar JSON path).

    Launching needs no key. Pin ``expected_key_id`` to authenticate
    *whose* signature it is. Raises SignatureError fail-closed.
    """
    if isinstance(package, (str, Path)):
        try:
            package = json.loads(Path(package).read_text())
        except Exception:
            raise SignatureError("invalid signed package") from None
    return verify_signed_package(
        package,
        weights_path=weights_path,
        expected_key_id=expected_key_id,
        revocations=revocations,
    )


# --- action gating (verify-only proof interface) ---
#
# Launch-class actions need no key. Finetune-class actions are blocked
# unless the caller presents a proof: an Ed25519 signature, made
# *outside* this package by the owner's private key (owner tool or
# hosted service), over the canonical challenge
# {"action", "key_id", "weights_sha256", "nonce_hex"}. This package
# only verifies that proof against the manifest public key; it never
# sees, stores, or uses a private key, and contains no training code.
# Hosted services must additionally enforce single-use, expiring
# nonces server-side; Model.authorize_action consumes each nonce once
# per process as a local replay guard.

ACTIONS_LAUNCH = {"launch", "infer", "inspect"}
ACTIONS_GATED = {"finetune", "train", "export", "modify", "merge", "distill",
                 "extract", "abliterate"}


def action_challenge(action: str, key_id: str, weights_sha256: str,
                     nonce_hex: str, *, demo_key_id: str | None = None,
                     context: dict[str, Any] | None = None,
                     ) -> dict[str, Any]:
    """Canonical challenge a key must sign for a gated action.

    Owner proofs keep the original shape. Demo-key proofs additionally
    bind ``demo_key_id`` and the finetune ``context`` (method, dataset
    size, steps, ...) into the signed challenge, so permissions cannot
    be checked against one context and spent on another.
    """
    if action not in ACTIONS_GATED:
        raise ActionBlockedError(f"action {action!r} is not a gated action")
    if not _is_hex(nonce_hex, 64):
        raise ActionBlockedError("challenge nonce must be 32 bytes hex")
    challenge = {"action": action, "key_id": key_id,
                 "weights_sha256": weights_sha256,
                 "nonce_hex": nonce_hex}
    if demo_key_id is not None:
        if not _is_hex(demo_key_id, 16):
            raise ActionBlockedError("demo_key_id malformed")
        challenge["demo_key_id"] = demo_key_id
        challenge["context"] = dict(context or {})
    return challenge


def verify_action_proof(
    package: dict[str, Any],
    action: str,
    proof: dict[str, Any] | None = None,
    *,
    expected_weights_sha256: str | None = None,
    expected_key_id: str | None = None,
    revocations: Iterable[str] | None = None,
    challenge_weights_sha256: str | None = None,
    context: dict[str, Any] | None = None,
    demo_uses_used: int = 0,
    now: float | None = None,
) -> dict[str, Any]:
    """Allow launch-class actions; block finetune-class without key proof.

    Owner proof: {"action", "key_id", "nonce_hex", "challenge_sig_hex"}
    signed by the owner key -- full rights. Demo proof additionally
    carries "demo_key_id" + "context" and is signed by that demo key;
    the owner-signed grant in the manifest must allow this action in
    this context (see demokeys.check_demo_permission), fail-closed.
    """
    info = verify_signed_package(
        package,
        expected_weights_sha256=expected_weights_sha256,
        expected_key_id=expected_key_id,
        revocations=revocations,
    )
    if action in ACTIONS_LAUNCH:
        return {**info, "action": action, "proof": "none-required",
                "role": "launch"}
    if action not in ACTIONS_GATED:
        raise ActionBlockedError(f"unknown action {action!r} (fail-closed)")
    if not isinstance(proof, dict):
        raise ActionBlockedError(
            f"{action} is blocked: owner or demo key proof required")
    if proof.get("action") != action or proof.get("key_id") != info["key_id"]:
        raise ActionBlockedError(f"{action} is blocked: proof mismatch")
    if not _is_hex(proof.get("nonce_hex"), 64) or not _is_hex(
        proof.get("challenge_sig_hex"), 128
    ):
        raise ActionBlockedError(f"{action} is blocked: malformed proof")
    manifest = package["manifest"]
    demo_key_id = proof.get("demo_key_id")
    if demo_key_id is None:
        challenge = action_challenge(
            action, info["key_id"],
            challenge_weights_sha256 or info["weights_sha256"],
            proof["nonce_hex"])
        pub = bytes.fromhex(manifest["public_key_hex"])
        sig = bytes.fromhex(proof["challenge_sig_hex"])
        if not ed25519_verify(pub, _canon(challenge), sig):
            raise ActionBlockedError(
                f"{action} is blocked: key proof does not verify")
        return {**info, "action": action, "proof": "ed25519-challenge",
                "role": "owner", "nonce_hex": proof["nonce_hex"]}
    # Demo key path: grant must exist in the owner-signed manifest,
    # allow this action/context, and the proof must verify against
    # the demo public key over the context-bound challenge.
    from . import demokeys
    grant = demokeys.find_grant(manifest, demo_key_id)
    if grant is None:
        raise ActionBlockedError(
            f"{action} is blocked: demo key not granted for this model")
    proof_context = proof.get("context")
    if not isinstance(proof_context, dict):
        raise ActionBlockedError(f"{action} is blocked: malformed proof")
    if context is not None and dict(context) != proof_context:
        raise ActionBlockedError(
            f"{action} is blocked: context does not match signed proof")
    summary = demokeys.check_demo_permission(
        grant, action, proof_context, now=now,
        uses_used=demo_uses_used, revocations=revocations)
    challenge = action_challenge(
        action, info["key_id"],
        challenge_weights_sha256 or info["weights_sha256"],
        proof["nonce_hex"], demo_key_id=demo_key_id,
        context=proof_context)
    pub = bytes.fromhex(grant["public_key_hex"])
    sig = bytes.fromhex(proof["challenge_sig_hex"])
    if not ed25519_verify(pub, _canon(challenge), sig):
        raise ActionBlockedError(
            f"{action} is blocked: demo key proof does not verify")
    return {**info, "action": action, "proof": "ed25519-demo-challenge",
            "role": "demo", "demo_key_id": demo_key_id,
            "demo_label": grant["label"], "permissions": summary,
            "nonce_hex": proof["nonce_hex"]}


def owner_blob_metadata(blob: Any) -> dict[str, Any]:
    """Presence metadata for an encrypted owner blob; never decrypts.

    Validates structure fail-closed and returns only
    {present, purpose, ciphertext_bytes} -- no ciphertext, salt, nonce,
    or MAC is exposed through the launching API.
    """
    if blob is None:
        return {"present": False, "purpose": None, "ciphertext_bytes": 0}
    try:
        if not isinstance(blob, dict):
            raise SignatureError("invalid owner blob metadata")
        if blob.get("format") != "swiftblood-owner-blob/1":
            raise SignatureError("invalid owner blob metadata")
        purpose = blob.get("purpose")
        if not isinstance(purpose, str) or not purpose or len(purpose) > 64:
            raise SignatureError("invalid owner blob metadata")
        if not _is_hex(blob.get("salt_hex"), 32):
            raise SignatureError("invalid owner blob metadata")
        if not _is_hex(blob.get("nonce_hex"), 24):
            raise SignatureError("invalid owner blob metadata")
        if not _is_hex(blob.get("hmac_sha256_hex"), 64):
            raise SignatureError("invalid owner blob metadata")
        ct = blob.get("ciphertext_hex")
        if not isinstance(ct, str) or len(ct) % 2 or len(ct) > 2 * (64 << 20):
            raise SignatureError("invalid owner blob metadata")
        if ct and not all(c in "0123456789abcdef" for c in ct):
            raise SignatureError("invalid owner blob metadata")
    except SignatureError:
        raise
    except Exception:
        raise SignatureError("invalid owner blob metadata") from None
    return {"present": True, "purpose": purpose,
            "ciphertext_bytes": len(ct) // 2}
