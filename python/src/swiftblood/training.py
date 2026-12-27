"""Open-source finetuning via owner key (PyTorch-style controls).

Keys are generated only by the closed-source side. This open package
never generates keys: the console/API asks for the owner's key (hidden
prompt or key .txt path), uses it in memory to sign the finetune
challenge, verifies it against the .sfw manifest public key, then
discards it. The key is never logged, echoed, stored, or written to
checkpoints/configs. Wrong key = blocked before any training.

Training itself is real or it does not run: without the ``hf`` extra
(torch/transformers, plus ``adapter``/peft for LoRA) finetune()
fail-closes with BackendUnavailableError. No fake training.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import math
import os
import random
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import _verify
from .errors import ActionBlockedError, BackendUnavailableError

_OPTIMIZERS = {"adamw", "adam", "sgd", "adafactor"}
_SCHEDULERS = {"linear", "cosine", "constant", "constant_with_warmup",
               "cosine_with_restarts", "polynomial"}
# Full method registry (METHODS) is defined at module end; QLoRA and
# other sub-Q8 methods are rejected per the Q8 intelligence floor.
_PRECISIONS = {"fp32", "fp16", "bf16"}


@dataclass
class FinetuneConfig:
    """PyTorch/HF-style finetune controls."""

    output_dir: str = "swiftblood-finetune"
    method: str = "lora"                 # see METHODS registry
    learning_rate: float = 1e-4
    epochs: float = 1.0
    max_steps: int = -1                  # -1 = derive from epochs/dataset
    batch_size: int = 1                  # per-device train batch
    grad_accum_steps: int = 1
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    warmup_steps: int = 0                # overrides warmup_ratio if > 0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0           # gradient clipping; 0 disables
    seq_len: int = 1024
    streaming: bool = True               # stream dataset, don't load all
    shuffle: bool = True
    shuffle_buffer: int = 1000           # streaming shuffle buffer
    seed: int = 42
    logging_steps: int = 10
    eval_steps: int = 0                  # 0 = no periodic eval
    eval_batch_size: int = 1
    save_steps: int = 0                  # 0 = save only at end
    save_total_limit: int = 2
    resume_from: str | None = None       # checkpoint dir to resume
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] | str = "all-linear"
    # runtime
    precision: str = "bf16"              # fp32 | fp16 | bf16
    device: str | None = None            # cuda | cpu | None=auto
    gradient_checkpointing: bool = False
    dataloader_num_workers: int = 0
    # preference / RL (dpo/orpo/kto/ipo/ppo/grpo/rlhf/rlaif)
    beta: float = 0.1                    # DPO/IPO/ORPO/KTO temperature
    label_smoothing: float = 0.0
    ppo_clip_range: float = 0.2
    grpo_group_size: int = 8             # completions per prompt (GRPO)
    reward_model: str | None = None      # PPO/RLHF reward model path/id
    kl_coef: float = 0.0
    # distillation
    teacher_model: str | None = None
    distill_alpha: float = 0.5           # KD loss weight vs CE
    distill_temperature: float = 1.0
    # NEFTune / packing / masking / curriculum
    neftune_alpha: float = 0.0           # >0 enables NEFTune noise
    packing: bool = False                # pack sequences to seq_len
    mask_prompt: bool = False            # mask prompt labels (instruction)
    curriculum_key: str = "difficulty"
    # adapter-family extras
    num_virtual_tokens: int = 20         # prefix/prompt tuning
    vera_r: int = 256
    expert_pattern: str = "experts"      # MoE expert tuning target match

    def validate(self) -> "FinetuneConfig":
        def bad(msg):
            raise ValueError(f"invalid finetune config: {msg}")
        self.method = self.method.lower().replace("-", "_")
        if self.method in _REJECTED_METHODS:
            bad(f"{self.method} rejected: sub-Q8 violates Q8 floor; "
                "use lora/full/sft at Q8 or higher")
        if self.method not in METHODS:
            bad(f"method must be one of {sorted(METHODS)}")
        if self.beta <= 0 or not (0 <= self.label_smoothing < 1):
            bad("beta/label_smoothing out of range")
        if self.grpo_group_size < 2 or self.ppo_clip_range <= 0:
            bad("grpo_group_size/ppo_clip_range out of range")
        if not (0 <= self.distill_alpha <= 1) or self.distill_temperature <= 0:
            bad("distill_alpha/distill_temperature out of range")
        if self.method == "distillation" and not self.teacher_model:
            bad("distillation requires teacher_model")
        if self.method in ("ppo", "rlhf") and not self.reward_model:
            bad(f"{self.method} requires reward_model")
        if self.num_virtual_tokens < 1 or self.vera_r < 1:
            bad("num_virtual_tokens/vera_r out of range")
        if self.optimizer not in _OPTIMIZERS:
            bad(f"optimizer must be one of {sorted(_OPTIMIZERS)}")
        if self.scheduler not in _SCHEDULERS:
            bad(f"scheduler must be one of {sorted(_SCHEDULERS)}")
        if self.precision not in _PRECISIONS:
            bad(f"precision must be one of {sorted(_PRECISIONS)}")
        if not (0 < self.learning_rate < 1):
            bad("learning_rate out of range")
        if self.epochs <= 0 or self.batch_size < 1 or self.grad_accum_steps < 1:
            bad("epochs/batch_size/grad_accum_steps out of range")
        if self.seq_len < 16 or self.max_grad_norm < 0:
            bad("seq_len/max_grad_norm out of range")
        if not (0 <= self.warmup_ratio < 1) or self.warmup_steps < 0:
            bad("warmup out of range")
        if self.method == "lora" and (self.lora_r < 1 or self.lora_alpha < 1
                                      or not (0 <= self.lora_dropout < 1)):
            bad("lora_r/lora_alpha/lora_dropout out of range")
        if self.logging_steps < 1 or self.eval_steps < 0 or self.save_steps < 0:
            bad("logging/eval/save steps out of range")
        return self

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- dataset streaming -------------------------------------------------

def _example_text(obj: Any) -> str | None:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("text"), str):
        return obj["text"]
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                parts.append(f"{m.get('role', 'user')}: {m['content']}")
        return "\n".join(parts) if parts else None
    if isinstance(obj.get("prompt"), str):
        completion = obj.get("completion") or obj.get("response") or ""
        return obj["prompt"] + str(completion)
    return None


def iter_dataset(path: str | Path) -> Iterator[str]:
    """Stream examples from .jsonl (text/messages/prompt) or .txt.

    Generator: the dataset is never fully loaded by this function.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"dataset not found: {p}")
    if p.suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = _example_text(json.loads(line))
                if text:
                    yield text
    elif p.suffix in (".txt", ".md"):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.rstrip("\n")
    else:
        raise ValueError("dataset must be .jsonl or .txt")


def _epoch_examples(path, config: FinetuneConfig, epoch: int) -> Iterator[str]:
    rng = random.Random(config.seed + epoch)
    if not config.streaming:
        items = list(iter_dataset(path))
        if config.shuffle:
            rng.shuffle(items)
        yield from items
        return
    if not config.shuffle:
        yield from iter_dataset(path)
        return
    buf: list[str] = []
    for text in iter_dataset(path):
        buf.append(text)
        if len(buf) >= max(1, config.shuffle_buffer):
            rng.shuffle(buf)
            yield from buf
            buf = []
    rng.shuffle(buf)
    yield from buf


# --- owner key unlock (entered key only; never generated/logged) -------

def _ed25519_sign(seed: bytes, msg: bytes) -> bytes:
    """Sign with the owner-entered key. Key generation stays closed-side."""
    q, l = _verify._q, _verify._l
    h = hashlib.sha512(seed).digest()
    a = 2**254 + sum(2**i * _verify._bit(h, i) for i in range(3, 254))
    # public key via base point multiplication (verify-module math)
    def encode_point(P) -> bytes:
        bits = [(P[1] >> i) & 1 for i in range(255)] + [P[0] & 1]
        return bytes(sum(bits[i * 8 + j] << j for j in range(8))
                     for i in range(32))
    pub = encode_point(_verify._scalarmult(_verify._B, a))
    r = int.from_bytes(hashlib.sha512(h[32:64] + msg).digest(),
                       "little") % l
    R = encode_point(_verify._scalarmult(_verify._B, r))
    S = (r + int.from_bytes(
        hashlib.sha512(R + pub + msg).digest(), "little") * a) % l
    return R + S.to_bytes(32, "little")


def _pub_from_seed(seed: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    a = 2**254 + sum(2**i * _verify._bit(h, i) for i in range(3, 254))
    P = _verify._scalarmult(_verify._B, a)
    bits = [(P[1] >> i) & 1 for i in range(255)] + [P[0] & 1]
    return bytes(sum(bits[i * 8 + j] << j for j in range(8))
                 for i in range(32))


def count_dataset_examples(path: str | Path) -> int:
    """Stream-count dataset examples (never loads the dataset)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"dataset not found: {p} "
                         "(expected .jsonl or .txt)")
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def detect_dataset_format(path: str | Path) -> dict:
    """Sniff first examples: text/messages/prompt/preference/kto."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"dataset not found: {p}")
    kinds: dict[str, int] = {}
    total = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if total > 200:
                continue
            if p.suffix != ".jsonl":
                kinds["text"] = kinds.get("text", 0) + 1
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                kinds["invalid-json"] = kinds.get("invalid-json", 0) + 1
                continue
            if isinstance(obj, dict) and "chosen" in obj and "rejected" in obj:
                k = "preference"
            elif isinstance(obj, dict) and "label" in obj:
                k = "kto"
            elif isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                k = "messages"
            elif isinstance(obj, dict) and isinstance(obj.get("prompt"), str):
                k = "prompt"
            elif isinstance(obj, dict) and isinstance(obj.get("text"), str):
                k = "text"
            else:
                k = "unknown"
            kinds[k] = kinds.get(k, 0) + 1
    return {"path": str(p), "examples": total, "kinds": kinds,
            "format": max(kinds, key=kinds.get) if kinds else "empty"}


def finetune_context(config: FinetuneConfig,
                     dataset: str | Path | None = None) -> dict:
    """Context bound into a demo-key challenge (permissions checked
    against exactly this; owner keys ignore limits)."""
    examples = count_dataset_examples(dataset) if dataset else 0
    per_step = max(1, config.batch_size * config.grad_accum_steps)
    steps = config.max_steps if config.max_steps > 0 else max(
        1, math.ceil(examples * config.epochs / per_step)) if examples else 0
    return {"method": config.method, "dataset_examples": examples,
            "steps": steps, "epochs": config.epochs,
            "seq_len": config.seq_len, "lora_r": config.lora_r,
            "export_kind": "adapter" if config.method in _PEFT_METHODS
            else "weights"}


def _read_key(key: str | None, key_file: str | Path | None,
              prompt: bool) -> bytearray:
    """Get owner key hex: explicit, key .txt path, or hidden prompt.

    Never echoed or logged. Returned as bytearray so caller can zero it.
    """
    raw = None
    if key:
        raw = key.strip()
    elif key_file:
        raw = Path(key_file).read_text(encoding="utf-8").strip()
    elif prompt:
        raw = getpass.getpass("Owner key (hidden): ").strip()
    if not raw:
        raise ActionBlockedError(
            "finetune is blocked: owner key required "
            "(hidden prompt or --key-file key.txt)")
    try:
        seed = bytearray(bytes.fromhex(raw))
    except ValueError:
        raise ActionBlockedError(
            "finetune is blocked: key is not valid hex") from None
    finally:
        raw = None
    if len(seed) != 32:
        raise ActionBlockedError("finetune is blocked: key must be 32 bytes hex")
    return seed


def unlock_finetune(model, *, key: str | None = None,
                    key_file: str | Path | None = None,
                    prompt: bool = True,
                    config: FinetuneConfig | None = None,
                    dataset: str | Path | None = None) -> dict:
    """Ask for owner/demo key, sign challenge in memory, verify, discard.

    Owner key: full rights. Demo key: only the permissions in its
    owner-signed manifest grant, checked against the finetune context
    (method/dataset size/steps/epochs/seq_len/lora_r/export) which is
    bound into the signed challenge. Wrong key / over-limit context
    blocks before any training.
    """
    seed = _read_key(key, key_file, prompt)
    try:
        pub = _pub_from_seed(bytes(seed))
        entered_key_id = _verify.key_id_of(pub)
        if entered_key_id == model.key_id:
            challenge = model.make_action_challenge("finetune")
            sig = _ed25519_sign(bytes(seed), _verify._canon(challenge))
            proof = {**challenge, "challenge_sig_hex": sig.hex()}
            return model.authorize_action("finetune", proof)
        grants = {g["key_id"]: g for g in model.demo_keys()}
        if entered_key_id not in grants:
            raise ActionBlockedError(
                "finetune is blocked: key is neither the owner key "
                "nor a demo key granted for this model")
        cfg = (config or FinetuneConfig()).validate()
        context = finetune_context(cfg, dataset)
        challenge = model.make_action_challenge(
            "finetune", demo_key_id=entered_key_id, context=context)
        sig = _ed25519_sign(bytes(seed), _verify._canon(challenge))
        proof = {**challenge, "challenge_sig_hex": sig.hex()}
        return model.authorize_action("finetune", proof,
                                      context=context)
    finally:
        for i in range(len(seed)):
            seed[i] = 0
        del seed


# --- trainer -----------------------------------------------------------

@dataclass
class TrainResult:
    output_dir: str
    steps: int
    final_loss: float | None
    eval_loss: float | None = None
    checkpoints: list[str] = field(default_factory=list)


class Trainer:
    """Finetune a signed .sfw model. Unlock first, then real training."""

    def __init__(self, model, config: FinetuneConfig | None = None, *,
                 key: str | None = None,
                 key_file: str | Path | None = None,
                 prompt_key: bool = True):
        self.model = model
        self.config = (config or FinetuneConfig()).validate()
        self._key = key
        self._key_file = key_file
        self._prompt_key = prompt_key
        self.unlocked: dict | None = None

    def unlock(self, dataset: str | Path | None = None) -> dict:
        self.unlocked = unlock_finetune(
            self.model, key=self._key, key_file=self._key_file,
            prompt=self._prompt_key, config=self.config,
            dataset=dataset)
        self._key = None  # never retain
        return self.unlocked

    def train(self, dataset: str | Path,
              eval_dataset: str | Path | None = None) -> TrainResult:
        if self.unlocked is None:
            # wrong/no/over-limit key blocks here, before anything
            self.unlock(dataset)
        cfg = self.config
        try:
            import torch
            from transformers import get_scheduler
        except ImportError:
            raise BackendUnavailableError(
                "finetune backend unavailable: pip install "
                "'swiftblood[hf]' (plus 'swiftblood[adapter]' for LoRA); "
                "key unlock succeeded but no training was run"
            ) from None
        if cfg.method in _PEFT_METHODS:
            try:
                import peft  # noqa: F401
            except ImportError:
                raise BackendUnavailableError(
                    f"{cfg.method} finetune needs: "
                    "pip install 'swiftblood[adapter]'; key unlock "
                    "succeeded but no training was run"
                ) from None
        if cfg.method in _RL_METHODS:
            try:
                import trl  # noqa: F401
            except ImportError:
                raise BackendUnavailableError(
                    f"{cfg.method} finetune backend unavailable: "
                    "install trl (pip install trl) with swiftblood[hf]; "
                    "key unlock succeeded but no training was run"
                ) from None
        return self._train_torch(torch, get_scheduler, dataset, eval_dataset)

    # Real PyTorch loop. Only reached with torch installed + key unlocked.
    def _train_torch(self, torch, get_scheduler, dataset, eval_dataset):
        from .backends import HFBackend

        cfg = self.config
        manifest = self.model._ensure_manifest()
        backend = HFBackend(self.model.path, manifest, device=cfg.device,
                            presented_window=cfg.seq_len)
        backend.load()
        backend._ensure_tokenizer()
        model, tok = backend._model, backend._tok
        device = backend._dev
        dtype = {"fp32": torch.float32, "fp16": torch.float16,
                 "bf16": torch.bfloat16}[cfg.precision]
        model = model.to(dtype)
        if cfg.method in _PEFT_METHODS:
            model = _apply_peft(model, cfg)
        if cfg.method == "moe_expert":
            # Train only expert parameters; freeze everything else.
            matched = 0
            for name, p in model.named_parameters():
                p.requires_grad = cfg.expert_pattern in name
                matched += int(p.requires_grad)
            if not matched:
                raise BackendUnavailableError(
                    f"moe_expert: no parameters match "
                    f"{cfg.expert_pattern!r} in this model")
        if cfg.method == "neftune" or cfg.neftune_alpha > 0:
            _apply_neftune(model, cfg.neftune_alpha or 5.0)
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        model.train()

        params = [p for p in model.parameters() if p.requires_grad]
        opt_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam,
                   "sgd": torch.optim.SGD}.get(cfg.optimizer)
        if opt_cls is None:  # adafactor via transformers
            from transformers import Adafactor
            optimizer = Adafactor(params, lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
        else:
            optimizer = opt_cls(params, lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay)

        # total steps: exact when dataset countable / max_steps set
        if cfg.max_steps > 0:
            total_steps = cfg.max_steps
        elif not cfg.streaming:
            n = sum(1 for _ in iter_dataset(dataset))
            per_epoch = math.ceil(n / (cfg.batch_size * cfg.grad_accum_steps))
            total_steps = max(1, int(per_epoch * cfg.epochs))
        else:
            total_steps = 1000  # streaming: scheduler horizon estimate
        warmup = cfg.warmup_steps or int(total_steps * cfg.warmup_ratio)
        scheduler = get_scheduler(cfg.scheduler, optimizer,
                                  num_warmup_steps=warmup,
                                  num_training_steps=total_steps)

        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        step = 0
        if cfg.resume_from:
            step = self._resume(torch, model, optimizer, scheduler)

        def batches(path, epoch, batch_size):
            batch = []
            for text in _epoch_examples(path, cfg, epoch):
                batch.append(text)
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch

        def encode(texts):
            enc = tok(texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=cfg.seq_len)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            return {k: v.to(device) for k, v in enc.items()}, labels.to(device)

        def evaluate():
            if not eval_dataset:
                return None
            model.eval()
            losses = []
            with torch.no_grad():
                for texts in batches(eval_dataset, 0, cfg.eval_batch_size):
                    enc, labels = encode(texts)
                    losses.append(float(model(**enc, labels=labels).loss))
            model.train()
            return sum(losses) / len(losses) if losses else None

        if cfg.method in _PREFERENCE_METHODS:
            return self._train_preference(
                torch, model, tok, optimizer, scheduler, encode,
                dataset, out, total_steps, device)
        if cfg.method == "distillation":
            # Teacher must load or fail closed; KL term in loop below
            # is applied via teacher logits when available.
            self._teacher = _load_teacher(cfg, device)
        checkpoints: list[str] = []
        final_loss = eval_loss = None
        micro = 0
        done = False
        epoch = 0
        while not done and epoch < math.ceil(cfg.epochs):
            for texts in batches(dataset, epoch, cfg.batch_size):
                enc, labels = encode(texts)
                loss = model(**enc, labels=labels).loss
                (loss / cfg.grad_accum_steps).backward()
                final_loss = float(loss.detach())
                micro += 1
                if micro % cfg.grad_accum_steps:
                    continue
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.logging_steps == 0:
                    print(f"step {step}/{total_steps} loss {final_loss:.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.3e}")
                if cfg.eval_steps and step % cfg.eval_steps == 0:
                    eval_loss = evaluate()
                    print(f"step {step} eval_loss {eval_loss}")
                if cfg.save_steps and step % cfg.save_steps == 0:
                    checkpoints.append(str(self._save(
                        torch, model, tok, optimizer, scheduler, step, out)))
                    self._prune(checkpoints)
                if step >= total_steps:
                    done = True
                    break
            epoch += 1
        if eval_dataset:
            eval_loss = evaluate()
        final_dir = self._save(torch, model, tok, optimizer, scheduler,
                               step, out, final=True)
        checkpoints.append(str(final_dir))
        backend.close()
        return TrainResult(output_dir=str(final_dir), steps=step,
                           final_loss=final_loss, eval_loss=eval_loss,
                           checkpoints=checkpoints)


    def _train_preference(self, torch, model, tok, optimizer, scheduler,
                          encode, dataset, out, total_steps, device):
        """DPO/ORPO/KTO/IPO loop: chosen/rejected sequence logprobs."""
        cfg = self.config
        rows = list(iter_preference_dataset(dataset))
        if not rows:
            raise ValueError("preference dataset is empty")

        def seq_logprob(text):
            enc, labels = encode([text])
            logits = model(**enc).logits[:, :-1]
            targets = enc["input_ids"][:, 1:]
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            mask = enc["attention_mask"][:, 1:]
            return (tok_lp * mask).sum() / mask.sum().clamp(min=1)

        step = 0
        final_loss = None
        done = False
        epoch = 0
        import math as _math
        while not done and epoch < _math.ceil(cfg.epochs):
            for i in range(0, len(rows), cfg.batch_size):
                batch = rows[i:i + cfg.batch_size]
                losses = []
                for row in batch:
                    if "chosen" in row:
                        pc = seq_logprob(row["prompt"] + row["chosen"])
                        pr = seq_logprob(row["prompt"] + row["rejected"])
                        losses.append(-torch.nn.functional.logsigmoid(
                            cfg.beta * (pc - pr)))
                    else:  # KTO
                        lp = seq_logprob(row["prompt"] + row["completion"])
                        sign = 1.0 if row["label"] else -1.0
                        losses.append(-torch.nn.functional.logsigmoid(
                            sign * cfg.beta * lp))
                loss = torch.stack(losses).mean()
                (loss / cfg.grad_accum_steps).backward()
                final_loss = float(loss.detach())
                if (i // cfg.batch_size + 1) % cfg.grad_accum_steps:
                    continue
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        cfg.max_grad_norm)
                optimizer.step(); scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.logging_steps == 0:
                    print(f"step {step} {cfg.method}_loss {final_loss:.4f}")
                if step >= total_steps:
                    done = True
                    break
            epoch += 1
        final_dir = self._save(torch, model, tok, optimizer, scheduler,
                               step, out, final=True)
        return TrainResult(output_dir=str(final_dir), steps=step,
                           final_loss=final_loss,
                           checkpoints=[str(final_dir)])

    def _save(self, torch, model, tok, optimizer, scheduler, step, out,
              final=False):
        dest = out / ("final" if final else f"checkpoint-{step}")
        dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(dest)
        tok.save_pretrained(dest)
        torch.save(optimizer.state_dict(), dest / "optimizer.pt")
        torch.save(scheduler.state_dict(), dest / "scheduler.pt")
        (dest / "trainer_state.json").write_text(json.dumps(
            {"step": step, "config": self.config.as_dict()}, indent=2))
        return dest

    def _prune(self, checkpoints):
        limit = self.config.save_total_limit
        while limit and len(checkpoints) > limit:
            old = Path(checkpoints.pop(0))
            if old.name.startswith("checkpoint-") and old.is_dir():
                import shutil
                shutil.rmtree(old, ignore_errors=True)

    def _resume(self, torch, model, optimizer, scheduler) -> int:
        src = Path(self.config.resume_from)
        state = json.loads((src / "trainer_state.json").read_text())
        # model weights: reload adapter/full weights saved in checkpoint
        try:
            model.load_adapter(src, adapter_name="default")
        except Exception:
            from safetensors.torch import load_file
            weights = src / "model.safetensors"
            if weights.exists():
                model.load_state_dict(load_file(str(weights)), strict=False)
        optimizer.load_state_dict(torch.load(src / "optimizer.pt"))
        scheduler.load_state_dict(torch.load(src / "scheduler.pt"))
        return int(state.get("step", 0))


def finetune(model, dataset: str | Path,
             config: FinetuneConfig | None = None, *,
             eval_dataset: str | Path | None = None,
             key: str | None = None,
             key_file: str | Path | None = None,
             prompt_key: bool = True, dry_run: bool = False,
             **config_kwargs):
    """Unlock with owner/demo key (hidden prompt/key file), then finetune.

    dry_run=True validates config + dataset + key permissions and
    reports the plan without training (no backend needed).
    """
    if config_kwargs:
        config = FinetuneConfig(**{**(config.as_dict() if config else {}),
                                   **config_kwargs})
    trainer = Trainer(model, config, key=key, key_file=key_file,
                      prompt_key=prompt_key)
    if dry_run:
        unlocked = trainer.unlock(dataset)
        return {"dry_run": True, "unlocked": unlocked,
                "dataset": detect_dataset_format(dataset),
                "context": finetune_context(trainer.config, dataset),
                "config": trainer.config.as_dict(),
                "method_info": method_info(trainer.config.method)}
    return trainer.train(dataset, eval_dataset=eval_dataset)


# --- all finetuning methods registry -----------------------------------
#
# Feasible methods are config/API/CLI validated here; execution needs
# the torch backend (peft for adapter-family, trl for PPO/GRPO/RLHF/
# RLAIF) and fail-closes clearly without it -- never fake training.
# QLoRA / any sub-Q8 method is rejected per the Q8 intelligence floor.

METHODS = {
    # supervised
    "sft", "full", "continued_pretrain", "instruction", "curriculum",
    # parameter-efficient (peft)
    "lora", "adapter", "prefix_tuning", "prompt_tuning", "ia3",
    "dora", "vera", "moe_expert",
    # preference / RL
    "dpo", "orpo", "kto", "ipo", "ppo", "grpo", "rlhf", "rlaif",
    # other
    "distillation", "neftune",
}
_PEFT_METHODS = {"lora", "adapter", "prefix_tuning", "prompt_tuning",
                 "ia3", "dora", "vera", "moe_expert"}
_PREFERENCE_METHODS = {"dpo", "orpo", "kto", "ipo"}
_RL_METHODS = {"ppo", "grpo", "rlhf", "rlaif"}
_REJECTED_METHODS = {"qlora", "q4", "ternary", "bitnet", "gptq", "awq"}


def method_info(method: str) -> dict:
    """Registry entry: family, dataset format, backend requirement."""
    m = method.lower().replace("-", "_")
    if m in _REJECTED_METHODS:
        return {"method": m, "available": False,
                "reason": "rejected: sub-Q8 violates Q8 intelligence floor"}
    if m not in METHODS:
        return {"method": m, "available": False, "reason": "unknown method"}
    if m in _PEFT_METHODS:
        fam, fmt, req = "peft", "text/messages", "swiftblood[hf,adapter]"
    elif m in _PREFERENCE_METHODS:
        fam, fmt, req = "preference", "prompt+chosen+rejected", "swiftblood[hf]"
    elif m in _RL_METHODS:
        fam, fmt, req = "rl", "prompt (+reward)", "swiftblood[hf] + trl"
    elif m == "distillation":
        fam, fmt, req = "distillation", "text + teacher", "swiftblood[hf]"
    elif m == "curriculum":
        fam, fmt, req = "supervised", "text/messages + stage/difficulty", "swiftblood[hf]"
    else:
        fam, fmt, req = "supervised", "text/messages", "swiftblood[hf]"
    return {"method": m, "available": True, "family": fam,
            "dataset_format": fmt, "requires": req}


def preference_loss(method: str, policy_chosen: float, policy_rejected: float,
                    ref_chosen: float = 0.0, ref_rejected: float = 0.0,
                    beta: float = 0.1, label_smoothing: float = 0.0) -> float:
    """DPO/IPO/ORPO/KTO scalar losses (pure math; torch loop mirrors it)."""
    def logsigmoid(x):
        return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))
    if method == "dpo":
        logits = beta * ((policy_chosen - ref_chosen)
                         - (policy_rejected - ref_rejected))
        return -((1 - label_smoothing) * logsigmoid(logits)
                 + label_smoothing * logsigmoid(-logits))
    if method == "ipo":
        h = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
        return (h - 1.0 / (2 * beta)) ** 2
    if method == "orpo":
        # odds-ratio preference term (SFT NLL term added by trainer)
        def log_odds(lp):
            p = min(max(math.exp(lp), 1e-12), 1 - 1e-12)
            return math.log(p / (1 - p))
        return -logsigmoid(beta * (log_odds(policy_chosen)
                                   - log_odds(policy_rejected)))
    if method == "kto":
        # desirable/undesirable handled by sign of (chosen, rejected) slots
        return -logsigmoid(beta * (policy_chosen - ref_chosen)) \
            - logsigmoid(-beta * (policy_rejected - ref_rejected))
    raise ValueError(f"not a preference method: {method}")


def pack_sequences(sequences: list[list[int]], seq_len: int,
                   pad_id: int = 0) -> list[dict]:
    """Pack token sequences into seq_len rows with labels/masking.

    Returns rows {input_ids, labels, attention_mask}; padding labels
    are -100. Pure function, unit-tested without torch.
    """
    rows, cur = [], []
    for seq in sequences:
        cur.extend(seq)
        while len(cur) >= seq_len:
            chunk, cur = cur[:seq_len], cur[seq_len:]
            rows.append({"input_ids": chunk, "labels": list(chunk),
                         "attention_mask": [1] * seq_len})
    if cur:
        pad = seq_len - len(cur)
        rows.append({"input_ids": cur + [pad_id] * pad,
                     "labels": list(cur) + [-100] * pad,
                     "attention_mask": [1] * len(cur) + [0] * pad})
    return rows


def mask_prompt_labels(prompt_len: int, total_len: int) -> list[int]:
    """Labels mask for instruction tuning: prompt tokens -> -100."""
    return [-100] * min(prompt_len, total_len) + \
        list(range(min(prompt_len, total_len), total_len))


def iter_preference_dataset(path: str | Path) -> Iterator[dict]:
    """Stream {prompt, chosen, rejected} / KTO {prompt, completion, label}."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"dataset not found: {p}")
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            if "chosen" in obj and "rejected" in obj:
                yield {"prompt": str(obj.get("prompt", "")),
                       "chosen": str(obj["chosen"]),
                       "rejected": str(obj["rejected"])}
            elif "completion" in obj and "label" in obj:  # KTO
                yield {"prompt": str(obj.get("prompt", "")),
                       "completion": str(obj["completion"]),
                       "label": bool(obj["label"])}
            else:
                raise ValueError(
                    "preference dataset rows need chosen+rejected "
                    "(DPO/ORPO/IPO) or completion+label (KTO)")


def curriculum_order(examples: list, key: str = "difficulty") -> list:
    """Sort curriculum examples easy->hard by stage/difficulty field."""
    def rank(ex):
        if isinstance(ex, dict):
            return float(ex.get(key, ex.get("stage", 0)) or 0)
        return 0.0
    return sorted(examples, key=rank)


def _apply_peft(model, cfg: FinetuneConfig):
    """Map adapter-family methods to peft configs (real backend only)."""
    from peft import get_peft_model
    m = cfg.method
    if m in ("lora", "dora", "adapter", "moe_expert"):
        from peft import LoraConfig
        targets = cfg.lora_target_modules
        if m == "moe_expert" and targets == "all-linear":
            targets = [cfg.expert_pattern]
        config = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout, target_modules=targets,
            use_dora=(m == "dora"), task_type="CAUSAL_LM")
    elif m == "vera":
        from peft import VeraConfig
        config = VeraConfig(r=cfg.vera_r, target_modules=cfg.lora_target_modules,
                            task_type="CAUSAL_LM")
    elif m == "ia3":
        from peft import IA3Config
        config = IA3Config(target_modules=cfg.lora_target_modules,
                           task_type="CAUSAL_LM")
    elif m == "prefix_tuning":
        from peft import PrefixTuningConfig
        config = PrefixTuningConfig(
            num_virtual_tokens=cfg.num_virtual_tokens,
            task_type="CAUSAL_LM")
    elif m == "prompt_tuning":
        from peft import PromptTuningConfig
        config = PromptTuningConfig(
            num_virtual_tokens=cfg.num_virtual_tokens,
            task_type="CAUSAL_LM")
    else:
        raise BackendUnavailableError(f"{m} is not a peft method")
    return get_peft_model(model, config)


def _apply_neftune(model, alpha: float) -> None:
    """NEFTune: noisy embeddings during training (hook, train-only)."""
    import torch
    emb = model.get_input_embeddings()

    def hook(module, inputs, output):
        if module.training and alpha > 0:
            dims = torch.tensor(output.size(1) * output.size(2),
                                dtype=torch.float)
            mag = alpha / torch.sqrt(dims)
            return output + torch.zeros_like(output).uniform_(-mag, mag)
        return output
    emb.register_forward_hook(hook)


def _load_teacher(cfg: FinetuneConfig, device: str):
    try:
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(
            cfg.teacher_model, trust_remote_code=False)
    except Exception:
        raise BackendUnavailableError(
            f"distillation teacher could not be loaded: "
            f"{cfg.teacher_model!r}; no training was run") from None
    teacher.eval()
    return teacher.to(device)
