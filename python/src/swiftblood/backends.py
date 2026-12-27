"""Backends. Public surface stays architecture-free."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Iterator, Sequence

from . import _sfw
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
    """Native runtime interface. Fail-closed until the native runtime ships."""

    name = "native"

    def load(self) -> None:
        raise BackendUnavailableError("native backend is not available in this build")


class HFBackend(Backend):
    """Hugging Face runtime adapter behind the clean public API.

    Requires: pip install 'swiftblood[hf]'  (plus [adapter] for adapter files)
    """

    name = "hf"

    def __init__(self, path: str | Path, manifest: dict, *, device: str | None = None,
                 presented_window: int = 8192):
        self._path = Path(path)
        self._manifest = manifest
        self._device = device
        self.presented_window = presented_window
        self._model = None
        self._tok = None
        self._dev = "cpu"
        self._tmp: tempfile.TemporaryDirectory | None = None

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
        self._dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tmp = tempfile.TemporaryDirectory(prefix="swiftblood-")
        try:
            d = _sfw.extract(self._path, self._manifest, self._tmp.name)
            if kind == "full_model_q8":
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                raw_cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
                if "auto_map" in raw_cfg:
                    raise InvalidModelError("invalid model file")
                from safetensors.torch import load_file

                self._tok = AutoTokenizer.from_pretrained(str(d), trust_remote_code=False)
                cfg = AutoConfig.from_pretrained(str(d), trust_remote_code=False)
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False).to(torch.float16)
                qd = load_file(str(d / "model.q8.safetensors"))
                sd = {}
                for name, t in qd.items():
                    if name.endswith(".__q8scale"):
                        continue
                    sk = name + ".__q8scale"
                    if sk in qd:
                        flat = t.float().reshape(t.shape[0], -1)
                        sd[name] = (flat * qd[sk][:, None]).reshape(t.shape).to(torch.float16)
                    else:
                        sd[name] = t.to(torch.float16)
                model.load_state_dict(sd, strict=False)
                del qd, sd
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
                self._tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=False)
                base = AutoModelForCausalLM.from_pretrained(
                    base_id, torch_dtype=dtype, device_map=self._dev, trust_remote_code=False
                )
                self._model = PeftModel.from_pretrained(base, str(d)).merge_and_unload()
            self._model.eval()
        except (InvalidModelError, BackendUnavailableError):
            self.close()
            raise
        except Exception:
            self.close()
            raise GenerationError("could not load model") from None

    def _render(self, messages: Sequence[Message]) -> str:
        try:
            return self._tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            return self._tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)

    def generate(self, messages, *, max_tokens=256, temperature=0.0):
        self.load()
        import torch

        rendered = self._render(messages)
        ids = self._tok(rendered, return_tensors="pt").to(self._dev)
        prompt_tokens = int(ids["input_ids"].shape[1])
        if prompt_tokens > self.presented_window:
            # Presented-window policy: keep the most recent tokens.
            ids = {k: v[:, -self.presented_window:] for k, v in ids.items()}
            prompt_tokens = self.presented_window
        kwargs = dict(max_new_tokens=max_tokens, pad_token_id=self._tok.eos_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=float(temperature))
        else:
            kwargs.update(do_sample=False)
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
                        ttft_seconds=elapsed * 0.1),
        )

    def stream(self, messages, *, max_tokens=256, temperature=0.0):
        # Simple chunked streaming over the completed result in this backend.
        result = self.generate(messages, max_tokens=max_tokens, temperature=temperature)
        for word in result.text.split(" "):
            yield word + " "

    def close(self) -> None:
        self._model = None
        self._tok = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
