"""Backends. Public surface stays architecture-free."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Iterator, Sequence

from . import _sfw, gpu
from .errors import BackendUnavailableError, GenerationError, InvalidModelError
from .types import GenerationResult, Stats

Message = dict[str, str]


class Backend:
    name = "base"

    def load(self) -> None: ...
    def close(self) -> None: ...
    def generate(self, messages: Sequence[Message], *, max_tokens: int, temperature: float) -> GenerationResult:
        raise NotImplementedError

    def stream(self, messages: Sequence[Message], *, max_tokens: int, temperature: float) -> Iterator[str]:
        result = self.generate(messages, max_tokens=max_tokens, temperature=temperature)
        for word in result.text.split(" "):
            yield word + " "


class MockBackend(Backend):
    """Deterministic backend for tests and API development. No weights loaded."""

    name = "mock"

    def generate(self, messages, *, max_tokens=256, temperature=0.0):
        last = messages[-1]["content"] if messages else ""
        text = f"Swift Mini (mock): {last}"[: max_tokens * 4]
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        completion = len(text.split())
        return GenerationResult(
            text=text,
            stats=Stats(prompt_tokens=prompt_tokens, completion_tokens=completion,
                        prefill_seconds=0.001, decode_seconds=max(completion, 1) / 100.0,
                        ttft_seconds=0.001),
        )


class NativeBackend(Backend):
    """Fast native launching path.

    Load streams the model tensors sequentially in bounded chunks and
    leaves the tokenizer unparsed (lazy). Generation stays fail-closed
    until the native runtime ships in a build: no fake tokens, and no
    silent fallback to the legacy runtime -- select it explicitly with
    backend="hf".
    """

    name = "native"

    def __init__(self, path: str | Path | None = None, manifest: dict | None = None,
                 *, device: str | None = None, static_cache: bool = False,
                 int8: bool = False, allow_cpu_fallback: bool = False):
        self._path = Path(path) if path is not None else None
        self._manifest = manifest
        self.requested_device = device
        self.static_cache = static_cache
        self.int8 = int8
        self.allow_cpu_fallback = allow_cpu_fallback
        self.device = None  # resolved at load; generation fail-closed
        self.bytes_streamed = 0
        self.tensors_streamed = 0
        self.load_seconds = 0.0
        self.tokenizer_loaded = False
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if self._path is None or self._manifest is None:
            raise BackendUnavailableError(
                "native backend is not available in this build; "
                "use backend='hf' for the legacy runtime"
            )
        # Resolve/report device honestly; native generation is not
        # available in this build, so no GPU work is claimed.
        self.device = gpu.resolve_device(
            self.requested_device,
            allow_cpu_fallback=self.allow_cpu_fallback)
        t0 = time.perf_counter()
        self.bytes_streamed, self.tensors_streamed = _sfw.stream_tensors(
            self._path, self._manifest
        )
        self.load_seconds = time.perf_counter() - t0
        self._loaded = True

    def generate(self, messages, *, max_tokens=256, temperature=0.0):
        self.load()
        raise BackendUnavailableError(
            "native generation is not available in this build; "
            "use backend='hf' for the legacy runtime"
        )

    def close(self) -> None:
        self._loaded = False


class HFBackend(Backend):
    """Legacy Hugging Face runtime adapter (explicit backend="hf" only).

    Requires: pip install 'swiftblood[hf]'  (plus [adapter] for adapter files)
    """

    name = "hf"

    def __init__(self, path: str | Path, manifest: dict, *, device: str | None = None,
                 presented_window: int = 8192, static_cache: bool = False,
                 int8: bool = False, allow_cpu_fallback: bool = False):
        self._path = Path(path)
        self._manifest = manifest
        self._device = device
        self.static_cache = static_cache
        self.int8 = int8
        self.allow_cpu_fallback = allow_cpu_fallback
        self.presented_window = presented_window
        self._model = None
        self._tok = None
        self._dev = "cpu"
        self._tmp: tempfile.TemporaryDirectory | None = None
        self._dir: Path | None = None
        self._base_id: str | None = None
        self.tokenizer_loaded = False

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise BackendUnavailableError(
                "missing runtime dependencies: pip install 'swiftblood[hf]'"
            ) from None
        kind = (self._manifest.get("swift_mini") or {}).get("kind")
        self._dev = gpu.resolve_device(
            self._device, allow_cpu_fallback=self.allow_cpu_fallback,
            torch_module=torch)
        self._tmp = tempfile.TemporaryDirectory(prefix="swiftblood-")
        try:
            # Tokenizer files stay unextracted/unparsed until first use.
            d = _sfw.extract(
                self._path, self._manifest, self._tmp.name,
                exclude=_sfw.TOKENIZER_FILES,
            )
            self._dir = d
            if kind == "full_model_q8":
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                raw_cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
                if "auto_map" in raw_cfg:
                    raise InvalidModelError("invalid model file")
                cfg = AutoConfig.from_pretrained(str(d), trust_remote_code=False)
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False).to(torch.float16)
                self._load_q8_streamed(torch, model, d / "model.q8.safetensors")
                self._model = model.to(self._dev)
            else:
                try:
                    from peft import PeftModel
                except ImportError:
                    raise BackendUnavailableError(
                        "this model file needs: pip install 'swiftblood[adapter]'"
                    ) from None
                cfg = (self._manifest.get("swift_mini") or {}).get("adapter_config") or {}
                base_id = cfg.get("base_model_name_or_path")
                if not isinstance(base_id, str) or hashlib.sha256(base_id.encode()).hexdigest() != (
                    "e35fa484e669db0d8c24ccb86d42bd66686b61a2dadd3d83b1b6d05f7552a6ee"
                ):
                    raise InvalidModelError("invalid model file")
                (d / "adapter_config.json").write_text(json.dumps(cfg))
                dtype = torch.float16 if self._dev == "cuda" else torch.float32
                self._base_id = base_id
                base = AutoModelForCausalLM.from_pretrained(
                    base_id, torch_dtype=dtype, device_map=self._dev, trust_remote_code=False
                )
                self._model = PeftModel.from_pretrained(base, str(d)).merge_and_unload()
            if self.int8:
                if not self._dev.startswith("cuda"):
                    raise BackendUnavailableError(
                        "int8=True requires a CUDA device in this backend")
                gpu.apply_int8_weight_only(self._model)
            self._model.eval()
        except (InvalidModelError, BackendUnavailableError):
            self.close()
            raise
        except Exception:
            self.close()
            raise GenerationError("could not load model") from None

    @staticmethod
    def _load_q8_streamed(torch, model, q8_path: Path) -> None:
        """Dequantize Q8 tensors one at a time into the model.

        Avoids holding the full quantized dict plus a full fp16 dict at
        once; each tensor is freed after it is copied in.
        """
        from safetensors import safe_open

        targets = dict(model.named_parameters())
        targets.update(dict(model.named_buffers()))
        leftover = {}
        with safe_open(str(q8_path), framework="pt") as f:
            keys = set(f.keys())
            for name in keys:
                if name.endswith(".__q8scale"):
                    continue
                t = f.get_tensor(name)
                sk = name + ".__q8scale"
                if sk in keys:
                    scale = f.get_tensor(sk)
                    flat = t.float().reshape(t.shape[0], -1)
                    value = (flat * scale[:, None]).reshape(t.shape).to(torch.float16)
                    del scale, flat
                else:
                    value = t.to(torch.float16)
                del t
                target = targets.get(name)
                if target is not None and tuple(target.shape) == tuple(value.shape):
                    with torch.no_grad():
                        target.copy_(value.to(target.dtype))
                    del value
                else:
                    leftover[name] = value
        if leftover:
            model.load_state_dict(leftover, strict=False)
            leftover.clear()

    def _ensure_tokenizer(self) -> None:
        """Parse the tokenizer on first use, not at load time."""
        if self._tok is not None:
            return
        from transformers import AutoTokenizer

        if self._base_id is not None:
            self._tok = AutoTokenizer.from_pretrained(
                self._base_id, trust_remote_code=False
            )
        else:
            assert self._dir is not None
            _sfw.extract(
                self._path, self._manifest, self._dir,
                only=_sfw.TOKENIZER_FILES,
            )
            self._tok = AutoTokenizer.from_pretrained(
                str(self._dir), trust_remote_code=False
            )
        self.tokenizer_loaded = True

    def _render(self, messages: Sequence[Message]) -> str:
        try:
            return self._tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            return self._tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)

    def generate(self, messages, *, max_tokens=256, temperature=0.0):
        self.load()
        self._ensure_tokenizer()
        import torch

        rendered = self._render(messages)
        ids = self._tok(rendered, return_tensors="pt").to(self._dev)
        prompt_tokens = int(ids["input_ids"].shape[1])
        if prompt_tokens > self.presented_window:
            # Presented-window policy: keep the most recent tokens.
            ids = {k: v[:, -self.presented_window:] for k, v in ids.items()}
            prompt_tokens = self.presented_window
        kwargs = dict(max_new_tokens=max_tokens, pad_token_id=self._tok.eos_token_id,
                      **gpu.static_cache_kwargs(self.static_cache))
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=float(temperature))
        else:
            kwargs.update(do_sample=False)
        gpu.reset_vram_peak(self._dev, torch)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = self._model.generate(**ids, **kwargs)
        except Exception:
            raise GenerationError("generation failed") from None
        elapsed = time.perf_counter() - t0
        completion_ids = out[0][ids["input_ids"].shape[1]:]
        text = self._tok.decode(completion_ids, skip_special_tokens=True).strip()
        completion = int(completion_ids.shape[0])
        # Prefill/decode split is estimated from totals in this backend;
        # native backend will report measured splits.
        return GenerationResult(
            text=text,
            stats=Stats(prompt_tokens=prompt_tokens, completion_tokens=completion,
                        prefill_seconds=elapsed * 0.1, decode_seconds=elapsed * 0.9,
                        ttft_seconds=elapsed * 0.1, device=self._dev,
                        vram_peak_bytes=gpu.vram_report(self._dev, torch)["vram_peak_bytes"]),
        )

    def stream(self, messages, *, max_tokens=256, temperature=0.0):
        # Simple chunked streaming over the completed result in this backend.
        result = self.generate(messages, max_tokens=max_tokens, temperature=temperature)
        for word in result.text.split(" "):
            yield word + " "

    def close(self) -> None:
        self._model = None
        self._tok = None
        self._dir = None
        self._base_id = None
        self.tokenizer_loaded = False
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
