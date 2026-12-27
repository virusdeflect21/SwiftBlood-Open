"""Demo keys: scoped, owner-signed permission grants in the manifest.

A demo key is a *separate* Ed25519 keypair from the owner key. Only
the closed-source side generates demo keys. The owner signs a grant
into the model manifest (``extra.demo_keys``); because the grant sits
inside the owner-signed manifest, tampering with its permission list
breaks the manifest signature and verification fails closed.

Grant shape (all fields validated fail-closed)::

    {"format": "swiftblood-demo-key/1",
     "label": "public-demo",
     "public_key_hex": <64 hex>, "key_id": <SHA-256(pub)[:16]>,
     "owner_key_id": <owner key_id this grant belongs to>,
     "model": <model name scope>,
     "permissions": {
        "actions": ["finetune"],            # gated actions allowed
        "methods": ["lora", "adapter"],     # finetune methods allowed
        "export": ["adapter"],              # export kinds allowed
        "max_dataset_examples": 2000,
        "max_steps": 500, "max_epochs": 3,
        "max_seq_len": 2048, "max_lora_r": 32},
     "deny": ["abliterate", "extract", "full", "merge", "distill"],
     "expires_unix": 1798761600,            # or null
     "max_uses": 20,                        # or null
     "created_unix": 1767225600}

Rules: deny always wins; anything not explicitly allowed is blocked;
unknown actions/methods/fields are blocked; expiry and revocation
fail closed. ``max_uses`` is enforced per process by the engine and
is only authoritative when hosted (a client can restart the process;
hosted enforcement counts server-side). The owner key is unaffected
and keeps full rights.

This module is verify-only: no key generation, no signing of grants.
"""
from __future__ import annotations

import time
from typing import Any

from .errors import ActionBlockedError

DEMO_FORMAT = "swiftblood-demo-key/1"

# Actions a demo grant may ever allow. Abliterate/extract/merge/
# distill/modify/export-of-weights are owner-only, never demo-able.
DEMO_ACTIONS = {"finetune", "train"}
OWNER_ONLY_ACTIONS = {"abliterate", "extract", "merge", "distill",
                      "modify", "export"}
# Methods a demo grant may allow (adapter-class only by default;
# full-weight methods are owner-only even if a grant lists them).
DEMO_METHODS = {"lora", "adapter", "prefix_tuning", "prompt_tuning",
                "ia3", "dora", "vera", "moe_expert", "neftune"}
OWNER_ONLY_METHODS = {"full", "sft", "continued_pretrain",
                      "instruction", "curriculum", "dpo", "orpo", "kto",
                      "ipo", "ppo", "grpo", "rlhf", "rlaif",
                      "distillation"}
DEMO_EXPORTS = {"adapter", "none"}
_LIMIT_FIELDS = {"max_dataset_examples", "max_steps", "max_epochs",
                 "max_seq_len", "max_lora_r"}
_PERM_FIELDS = {"actions", "methods", "export"} | _LIMIT_FIELDS
_GRANT_FIELDS = {"format", "label", "public_key_hex", "key_id",
                 "owner_key_id", "model", "permissions", "deny",
                 "expires_unix", "max_uses", "created_unix"}

DEFAULT_DEMO_PERMISSIONS = {
    "actions": ["finetune"],
    "methods": ["lora", "adapter"],
    "export": ["adapter"],
    "max_dataset_examples": 2000,
    "max_steps": 500,
    "max_epochs": 3,
    "max_seq_len": 2048,
    "max_lora_r": 32,
}
DEFAULT_DEMO_DENY = ["abliterate", "extract", "merge", "distill",
                     "modify", "export", "full"]


def _is_hex(v: object, n: int) -> bool:
    return (isinstance(v, str) and len(v) == n
            and all(c in "0123456789abcdef" for c in v))


def validate_grant(grant: Any, *, owner_key_id: str,
                   model: str) -> dict:
    """Validate one demo grant fail-closed; return it unchanged."""
    def bad(msg):
        raise ActionBlockedError(f"demo key grant invalid: {msg}")
    if not isinstance(grant, dict):
        bad("not an object")
    if set(grant) - _GRANT_FIELDS:
        bad(f"unknown fields {sorted(set(grant) - _GRANT_FIELDS)}")
    if grant.get("format") != DEMO_FORMAT:
        bad("unknown format")
    if not _is_hex(grant.get("public_key_hex"), 64):
        bad("public_key_hex malformed")
    import hashlib
    pub = bytes.fromhex(grant["public_key_hex"])
    if hashlib.sha256(pub).hexdigest()[:16] != grant.get("key_id"):
        bad("key_id does not match SHA-256 of public key")
    if grant.get("key_id") == owner_key_id:
        bad("demo key_id must differ from owner key_id")
    if grant.get("owner_key_id") != owner_key_id:
        bad("grant owner_key_id does not match manifest signer")
    if grant.get("model") != model:
        bad("grant model scope does not match manifest model")
    if not isinstance(grant.get("label"), str) or not grant["label"]:
        bad("label required")
    perms = grant.get("permissions")
    if not isinstance(perms, dict) or set(perms) - _PERM_FIELDS:
        bad("permissions malformed or unknown fields")
    for field, allowed in (("actions", DEMO_ACTIONS),
                           ("methods", DEMO_METHODS),
                           ("export", DEMO_EXPORTS)):
        vals = perms.get(field)
        if not isinstance(vals, list) or not vals:
            bad(f"permissions.{field} must be a non-empty list")
        for v in vals:
            if v not in allowed:
                bad(f"permissions.{field} entry {v!r} is owner-only "
                    "or unknown (fail-closed)")
    for field in _LIMIT_FIELDS:
        if field in perms:
            v = perms[field]
            if not isinstance(v, (int, float)) or isinstance(v, bool) \
                    or v <= 0:
                bad(f"permissions.{field} must be a positive number")
    deny = grant.get("deny", [])
    if not isinstance(deny, list) or not all(
            isinstance(d, str) for d in deny):
        bad("deny must be a list of strings")
    for field in ("expires_unix", "max_uses", "created_unix"):
        v = grant.get(field)
        if v is not None and (not isinstance(v, (int, float))
                              or isinstance(v, bool) or v < 0):
            bad(f"{field} malformed")
    return grant


def demo_grants(manifest: dict) -> list[dict]:
    """Validated demo grants from a *verified* signed manifest.

    Caller must verify the manifest signature first; grants are only
    trustworthy because they sit inside the owner-signed manifest.
    Malformed grants raise (fail-closed) rather than being skipped.
    """
    extra = manifest.get("extra") or {}
    grants = extra.get("demo_keys") or []
    if not isinstance(grants, list):
        raise ActionBlockedError("demo key grants malformed")
    seen = set()
    out = []
    for g in grants:
        validate_grant(g, owner_key_id=manifest["key_id"],
                       model=manifest["model"])
        if g["key_id"] in seen:
            raise ActionBlockedError("duplicate demo key_id in manifest")
        seen.add(g["key_id"])
        out.append(g)
    return out


def find_grant(manifest: dict, demo_key_id: str) -> dict | None:
    for g in demo_grants(manifest):
        if g["key_id"] == demo_key_id:
            return g
    return None


def check_demo_permission(grant: dict, action: str,
                          context: dict | None = None, *,
                          now: float | None = None,
                          uses_used: int = 0,
                          revocations=None) -> dict:
    """Enforce a demo grant for one action + finetune context.

    Context keys (all optional, but a limit in the grant requires the
    matching context value -- missing context fails closed):
    method, dataset_examples, steps, epochs, seq_len, lora_r,
    export_kind. Returns the effective permission summary.
    """
    ctx = dict(context or {})
    perms = grant["permissions"]
    deny = set(grant.get("deny") or [])

    def blocked(msg):
        raise ActionBlockedError(f"demo key blocked: {msg}")

    if revocations and grant["key_id"] in set(revocations):
        blocked("demo key revoked")
    expires = grant.get("expires_unix")
    if expires is not None and (now if now is not None
                                else time.time()) >= expires:
        blocked("demo key expired")
    max_uses = grant.get("max_uses")
    if max_uses is not None and uses_used >= max_uses:
        blocked(f"demo key use limit reached ({max_uses})")
    if action in OWNER_ONLY_ACTIONS or action in deny:
        blocked(f"{action} is owner-only, demo keys cannot do it")
    if action not in perms["actions"]:
        blocked(f"{action} not in demo permission list "
                f"{perms['actions']}")
    method = ctx.get("method")
    if method is not None:
        method = str(method).lower().replace("-", "_")
        if method in OWNER_ONLY_METHODS or method in deny:
            blocked(f"method {method} is owner-only")
        if method not in perms["methods"]:
            blocked(f"method {method} not in demo permission list "
                    f"{perms['methods']}")
    elif action in ("finetune", "train"):
        blocked("finetune context must state the method")
    export_kind = ctx.get("export_kind", "adapter")
    if export_kind not in perms["export"]:
        blocked(f"export {export_kind!r} not in demo permission list "
                f"{perms['export']} (adapter-only)")
    limits = (("max_dataset_examples", "dataset_examples"),
              ("max_steps", "steps"), ("max_epochs", "epochs"),
              ("max_seq_len", "seq_len"), ("max_lora_r", "lora_r"))
    for limit_field, ctx_field in limits:
        if limit_field in perms:
            if ctx_field not in ctx or ctx[ctx_field] is None:
                blocked(f"context must state {ctx_field} "
                        f"(demo limit {perms[limit_field]})")
            if ctx[ctx_field] > perms[limit_field]:
                blocked(f"{ctx_field}={ctx[ctx_field]} exceeds demo "
                        f"limit {perms[limit_field]}")
    return {"key_id": grant["key_id"], "label": grant["label"],
            "role": "demo", "action": action,
            "permissions": perms, "deny": sorted(deny),
            "expires_unix": expires, "max_uses": max_uses,
            "uses_used": uses_used}
