from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

from . import _blood, _sfw
from .backends import Backend, HFBackend, Message, MockBackend, NativeBackend
from .errors import BackendUnavailableError, InvalidModelError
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
        device: e.g. "cuda" or "cpu" (backend default when None).
        presented_window: max tokens presented to the model per request.
            Larger histories/corpora are served from memory tiers and only
            the presented window is prefilled.
        validate: validate the file on construction (fail-closed).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        backend: str = "auto",
        device: str | None = None,
        presented_window: int | None = None,
        validate: bool = True,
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
        if validate:
            self._manifest, self._size = _sfw.load_manifest(self.path)
        else:
            try:
                self._size = self.path.stat().st_size
            except OSError:
                raise InvalidModelError("invalid model file") from None
        self._backend_name = backend
        self._device = device
        self._backend: Backend | None = None
        self.last_stats: Stats | None = None

    # -- info ---------------------------------------------------------
    def inspect(self) -> ModelInfo:
        """Minimal info only: name, size, status."""
        if self._manifest is None:
            self._manifest, self._size = _sfw.load_manifest(self.path)
        return ModelInfo(name=self.path.name, size_bytes=self._size, status="OK")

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
                self._manifest, self._size = _sfw.load_manifest(self.path)
            if name == "hf":
                self._backend = HFBackend(
                    self.path, self._manifest,
                    device=self._device, presented_window=self.presented_window,
                )
            elif name == "mock":
                self._backend = MockBackend()
            else:  # native: fast streamed load, fail-closed generation
                self._backend = NativeBackend(self.path, self._manifest)
            self._backend.load()
        return self._backend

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
    ):
        self.backend = backend
        self.device = device
        self.presented_window = presented_window

    def load(self, path: str | Path) -> Model:
        return Model(
            path,
            backend=self.backend,
            device=self.device,
            presented_window=self.presented_window,
        )

    def policy(self) -> dict:
        """Effective policy, computed by the Blood core modules."""
        return _blood.policy()

    # Alias familiar from other bindings
    def from_file(self, path: str | Path) -> Model:
        return self.load(path)
