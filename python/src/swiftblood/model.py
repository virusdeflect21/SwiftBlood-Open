from __future__ import annotations

import secrets
from pathlib import Path
from typing import Iterator, Sequence

from . import _blood, _sfw, _verify, demokeys, gpu, security
from .backends import Backend, HFBackend, Message, MockBackend, NativeBackend
from .errors import (
    ActionBlockedError,
    BackendUnavailableError,
    InvalidModelError,
)
from .types import GenerationResult, ModelInfo, Stats


class Model:
    """A .sfw model.

    >>> model = Model("model.sfw")            # doctest: +SKIP
    >>> print(model.generate("Who are you?")) # doctest: +SKIP
    >>> print(model.chat([{"role": "user", "content": "Hi"}]))  # doctest: +SKIP
    >>> for chunk in model.stream("Tell a story"):  # doctest: +SKIP
    ...     print(chunk, end="")

    Options:
        backend: "auto" (default; fast native launching, fail-closed
            until the native runtime ships in a build -- it never falls
            back silently), "native"/"fast-native", "hf"/"hf-legacy"
            (explicit legacy runtime), or "mock" (tests).
        device: "auto" (CUDA if present, else CPU reported), "cuda",
            "cuda:N", or "cpu". Explicit CUDA fails closed when
            unavailable unless allow_cpu_fallback=True.
        static_cache: HF static KV cache (warm up same shape first).
        int8: torchao int8 weight-only on CUDA (hf backend).
        presented_window: max tokens presented to the model per request.
            Larger histories/corpora are served from memory tiers and only
            the presented window is prefilled.
        validate: validate the file on construction (fail-closed).
        expected_key_id: pin the launch-signature signer key_id.
        revocations: signer key_ids to reject.
        require_signature: reject unsigned model files.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        backend: str = "auto",
        device: str | None = None,
        presented_window: int | None = None,
        static_cache: bool = False,
        int8: bool = False,
        allow_cpu_fallback: bool = False,
        audit_hook=None,
        rate_limit_per_minute: float | None = None,
        validate: bool = True,
        expected_key_id: str | None = None,
        revocations=None,
        require_signature: bool = False,
    ):
        self.path = Path(path)
        # Default + clamping are Blood policy decisions.
        engine_blood = _blood.load_modules()["engine"]
        if presented_window is None:
            presented_window = engine_blood.consts["DEFAULT_PRESENTED_WINDOW"]
        if presented_window < engine_blood.consts["MIN_PRESENTED_WINDOW"]:
            raise ValueError("presented_window too small")
        self.presented_window = engine_blood.call("clamp_presented_window", presented_window)
        self._manifest: dict | None = None
        self._size = 0
        self._expected_key_id = expected_key_id
        self._revocations = revocations
        self._require_signature = require_signature
        self._used_nonces: set[str] = set()
        self._demo_uses: dict[str, int] = {}
        self._audit_hook = audit_hook
        self.audit_log: list[dict] = []
        self._rate_limiter = security.RateLimiter(rate_limit_per_minute)
        if validate:
            self._manifest, self._size = self._load_manifest()
        else:
            try:
                self._size = self.path.stat().st_size
            except OSError:
                raise InvalidModelError("invalid model file") from None
        self._backend_name = backend
        self._device = device
        self.static_cache = static_cache
        self.int8 = int8
        self.allow_cpu_fallback = allow_cpu_fallback
        self._backend: Backend | None = None
        self.last_stats: Stats | None = None

    def _load_manifest(self):
        return _sfw.load_manifest(
            self.path,
            expected_key_id=self._expected_key_id,
            revocations=self._revocations,
            require_signature=self._require_signature,
        )

    def _ensure_manifest(self) -> dict:
        if self._manifest is None:
            self._manifest, self._size = self._load_manifest()
        return self._manifest

    # -- info ---------------------------------------------------------
    @property
    def signed(self) -> bool:
        return bool(self._ensure_manifest().get("keygate"))

    @property
    def key_id(self) -> str | None:
        """Verified signer key_id, or None for an unsigned model."""
        keygate = self._ensure_manifest().get("keygate")
        return keygate["manifest"]["key_id"] if keygate else None

    @property
    def owner_blob(self) -> dict:
        """Encrypted owner blob presence metadata (never decrypted)."""
        return _verify.owner_blob_metadata(
            self._ensure_manifest().get("owner_blob"))

    def fingerprint(self) -> dict:
        """Signed-hash fingerprint; modified/abliterated copies differ."""
        return security.fingerprint(self._ensure_manifest(), self._size)

    def demo_keys(self) -> list[dict]:
        """Public demo-key grants in the signed manifest (no secrets).

        Each grant: label, key_id, permission list, deny list, expiry,
        max uses. Demo private keys are generated closed-side only and
        handed to whoever may finetune within those permissions.
        """
        manifest = self._ensure_manifest()
        keygate = manifest.get("keygate")
        if not keygate:
            return []
        _verify.verify_signed_package(
            keygate, expected_key_id=self._expected_key_id,
            revocations=self._revocations)
        return demokeys.demo_grants(keygate["manifest"])

    def _audit(self, action, allowed, detail=""):
        security.emit_audit(
            self._audit_hook, self.audit_log,
            security.AuditEvent(action=action, allowed=allowed,
                                key_id=self.key_id, detail=detail))

    def inspect(self) -> ModelInfo:
        """Minimal info: name, size, status, signer/owner-blob presence."""
        self._ensure_manifest()
        blob = self.owner_blob
        return ModelInfo(
            name=self.path.name, size_bytes=self._size, status="OK",
            key_id=self.key_id, signed=self.signed,
            owner_blob_present=blob["present"],
            owner_blob_purpose=blob["purpose"],
        )

    # -- finetune controls (verify-only; no private key, no training) --
    def make_action_challenge(self, action: str, *,
                              demo_key_id: str | None = None,
                              context: dict | None = None) -> dict:
        """Challenge for an owner key to sign *outside* this package.

        Keys are generated only by the closed-source side; this open
        package allows finetuning via keys by verifying the resulting
        proof, and never generates or handles private keys.

        Finetune-class actions (finetune/train/export/modify/merge/
        distill) are blocked by authorize_action() unless presented a
        proof signed by the owner private key over this challenge.
        """
        manifest = self._ensure_manifest()
        if not manifest.get("keygate"):
            raise ActionBlockedError(
                f"{action} is blocked: model is unsigned, no owner key")
        return _verify.action_challenge(
            action, self.key_id, manifest["payload_sha256"],
            secrets.token_hex(32), demo_key_id=demo_key_id,
            context=context)

    def authorize_action(self, action: str, proof: dict | None = None,
                         *, context: dict | None = None) -> dict:
        """Allow launch-class actions; block finetune-class w/o key proof.

        ``proof`` = {"action", "key_id", "nonce_hex",
        "challenge_sig_hex"} signed externally by the owner key.
        Each nonce is consumed once per process (replay guard).
        """
        manifest = self._ensure_manifest()
        try:
            security.check_permission(manifest, action)
        except Exception:
            self._audit(action, False, "permission-denied")
            raise
        if action in _verify.ACTIONS_LAUNCH:
            self._audit(action, True, "launch-class")
            return {"allowed": True, "action": action,
                    "key_id": self.key_id, "proof": "none-required"}
        self._rate_limiter.check(action)
        if action not in _verify.ACTIONS_GATED:
            raise ActionBlockedError(f"unknown action {action!r} (fail-closed)")
        if not manifest.get("keygate"):
            raise ActionBlockedError(
                f"{action} is blocked: owner key proof required")
        att = manifest.get("quantization") or {}
        expected = (att.get("source_payload_sha256")
                    if att and not att.get("signed")
                    else manifest["payload_sha256"])
        demo_id = proof.get("demo_key_id") if isinstance(proof, dict) else None
        result = _verify.verify_action_proof(
            manifest["keygate"], action, proof,
            expected_weights_sha256=expected,
            expected_key_id=self._expected_key_id,
            revocations=self._revocations,
            challenge_weights_sha256=manifest["payload_sha256"],
            context=context,
            demo_uses_used=self._demo_uses.get(demo_id, 0),
        )
        nonce = result["nonce_hex"]
        if nonce in self._used_nonces:
            self._audit(action, False, "proof-replayed")
            raise ActionBlockedError(f"{action} is blocked: proof replayed")
        self._used_nonces.add(nonce)
        if result.get("role") == "demo":
            did = result["demo_key_id"]
            self._demo_uses[did] = self._demo_uses.get(did, 0) + 1
            result["demo_uses_used"] = self._demo_uses[did]
        self._audit(action, True,
                    f"{result.get('role', 'owner')}-key-proof")
        return result

    @property
    def name(self) -> str:
        return self.path.name

    # -- backend ------------------------------------------------------
    @property
    def resolved_backend(self) -> str:
        """Backend "auto" resolves to, without loading anything."""
        name = self._backend_name
        if name in ("auto", "native", "fast-native"):
            return "native"
        if name in ("hf", "hf-legacy"):
            return "hf"
        if name == "mock":
            return "mock"
        raise BackendUnavailableError(f"unknown backend: {name}")

    def _get_backend(self) -> Backend:
        if self._backend is None:
            name = self.resolved_backend
            if self._manifest is None and name in ("native", "hf"):
                self._manifest, self._size = self._load_manifest()
            if name == "hf":
                self._backend = HFBackend(
                    self.path, self._manifest,
                    device=self._device, presented_window=self.presented_window,
                    static_cache=self.static_cache, int8=self.int8,
                    allow_cpu_fallback=self.allow_cpu_fallback,
                )
            elif name == "mock":
                self._backend = MockBackend()
            else:  # native: fast streamed load, fail-closed generation
                self._backend = NativeBackend(
                    self.path, self._manifest, device=self._device,
                    static_cache=self.static_cache, int8=self.int8,
                    allow_cpu_fallback=self.allow_cpu_fallback)
            self._backend.load()
        return self._backend

    @property
    def resolved_device(self) -> str:
        """Concrete device after auto/CUDA/CPU resolution."""
        return gpu.resolve_device(
            self._device, allow_cpu_fallback=self.allow_cpu_fallback)

    def gpu_info(self) -> dict:
        """CUDA devices/VRAM visible to torch (safe without GPU)."""
        info = gpu.gpu_info()
        info["requested_device"] = self._device or "auto"
        try:
            info["resolved_device"] = self.resolved_device
        except Exception as e:
            info["resolved_device"] = None
            info["device_error"] = str(e)
        info["static_cache"] = self.static_cache
        info["int8"] = self.int8
        if info.get("resolved_device"):
            info["vram"] = gpu.vram_report(info["resolved_device"])
        return info

    def load(self) -> "Model":
        self._get_backend()
        return self

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def __enter__(self) -> "Model":
        return self.load()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- inference ----------------------------------------------------
    @staticmethod
    def _check(prompt: str, max_tokens: int) -> None:
        engine_blood = _blood.load_modules()["engine"]
        if not isinstance(prompt, str) or not engine_blood.call("prompt_allowed", len(prompt)):
            raise ValueError("prompt too large")
        if engine_blood.call("clamp_max_tokens", max_tokens) != max_tokens:
            raise ValueError("max_tokens out of range")

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        system: str | None = None,
    ) -> GenerationResult:
        self._check(prompt, max_tokens)
        messages: list[Message] = [
            {"role": "system", "content": system or _sfw.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        result = self._get_backend().generate(
            messages, max_tokens=max_tokens, temperature=temperature
        )
        self.last_stats = result.stats
        return result

    def chat(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        msgs = [dict(m) for m in messages]
        if not msgs or any(m.get("role") not in ("system", "user", "assistant") for m in msgs):
            raise ValueError("messages must have role system/user/assistant")
        if msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": _sfw.SYSTEM_PROMPT})
        total = sum(len(str(m.get("content", ""))) for m in msgs)
        self._check("x" * min(total, 10), max_tokens)
        if total > 1_000_000:
            raise ValueError("prompt too large")
        result = self._get_backend().generate(
            msgs, max_tokens=max_tokens, temperature=temperature
        )
        self.last_stats = result.stats
        return result

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        system: str | None = None,
    ) -> Iterator[str]:
        self._check(prompt, max_tokens)
        messages: list[Message] = [
            {"role": "system", "content": system or _sfw.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        yield from self._get_backend().stream(
            messages, max_tokens=max_tokens, temperature=temperature
        )

    def finetune(self, dataset, config=None, *, eval_dataset=None,
                 key=None, key_file=None, prompt_key=True, **config_kwargs):
        """Finetune this .sfw via owner key (hidden prompt or key file).

        Wrong/no key blocks before training. See FinetuneConfig for
        PyTorch-style controls (optimizer/scheduler/lr/epochs/batch/
        grad-accum/clip/LoRA-or-full/checkpoint/resume/eval/export).
        """
        from .training import finetune as _finetune
        return _finetune(self, dataset, config, eval_dataset=eval_dataset,
                         key=key, key_file=key_file, prompt_key=prompt_key,
                         **config_kwargs)

    def stats(self) -> dict:
        """Stats from the last generation (TPS/prefill/TTFT), if any."""
        return self.last_stats.as_dict() if self.last_stats else {}


class Engine:
    """Engine configuration/factory, llama.cpp-style.

    >>> engine = Engine(backend="auto", presented_window=8192)  # doctest: +SKIP
    >>> model = engine.load("model.sfw")                        # doctest: +SKIP
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        device: str | None = None,
        presented_window: int | None = None,
        static_cache: bool = False,
        int8: bool = False,
        allow_cpu_fallback: bool = False,
        expected_key_id: str | None = None,
        revocations=None,
        require_signature: bool = False,
    ):
        self.backend = backend
        self.device = device
        self.presented_window = presented_window
        self.static_cache = static_cache
        self.int8 = int8
        self.allow_cpu_fallback = allow_cpu_fallback
        self.expected_key_id = expected_key_id
        self.revocations = revocations
        self.require_signature = require_signature

    def load(self, path: str | Path) -> Model:
        return Model(
            path,
            backend=self.backend,
            device=self.device,
            presented_window=self.presented_window,
            static_cache=self.static_cache, int8=self.int8,
            allow_cpu_fallback=self.allow_cpu_fallback,
            expected_key_id=self.expected_key_id,
            revocations=self.revocations,
            require_signature=self.require_signature,
        )

    def gpu_info(self) -> dict:
        return gpu.gpu_info()

    def policy(self) -> dict:
        """Effective policy, computed by the Blood core modules."""
        return _blood.policy()

    # Alias familiar from other bindings
    def from_file(self, path: str | Path) -> Model:
        return self.load(path)
