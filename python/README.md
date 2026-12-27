# swiftblood (Python)

Launch `.sfw` models from Python, llama.cpp-style.

## Install

From this repo (until published to PyPI):

```bash
pip install "git+https://github.com/virusdeflect21/SwiftBlood-Open.git#subdirectory=python"
# runtime dependencies for generation:
pip install "swiftblood[hf] @ git+https://github.com/virusdeflect21/SwiftBlood-Open.git#subdirectory=python"
```

Or from a local checkout / wheel:

```bash
pip install ./python
pip install "swiftblood[hf]"
```

Inspect/validation and fast native launching work with the standard
library only. Generation in this build uses the explicit legacy runtime:
install the `hf` extra (some model files also need the `adapter` extra)
and pass `backend="hf"`.

## Use

```python
from swiftblood import Engine, Model

model = Model("model.sfw")                   # fast native launching
print(model.inspect())                       # name / size / status only
model.load()                                 # streamed load, lazy tokenizer

model = Model("model.sfw", backend="hf")     # explicit legacy runtime
print(model.generate("Who are you?"))        # -> GenerationResult (str-able)
print(model.chat([{"role": "user", "content": "Hi"}]))

for chunk in model.stream("Tell a story"):
    print(chunk, end="")

print(model.stats())  # {'prompt_tokens': ..., 'decode_tps': ..., 'prefill_tps': ..., 'ttft_seconds': ...}
model.close()
```

```python
engine = Engine(backend="hf", presented_window=8192)
model = engine.load("model.sfw")
with model:
    print(model.generate("17 * 24 = ?", max_tokens=64, temperature=0.0))
```

CLI:

```bash
swiftblood model.sfw --inspect
swiftblood model.sfw --backend hf "Who are you?"
swiftblood model.sfw --backend hf            # interactive
```

## Options

- `backend`: `"auto"` (default) selects the fast native launching path
  and fails closed for generation until the native runtime ships in a
  build -- it never falls back silently. `"native"` / `"fast-native"` is
  the same path explicitly; `"hf"` / `"hf-legacy"` selects the legacy
  runtime explicitly; `"mock"` is deterministic, for tests.
- `device`: `"cuda"` / `"cpu"` (auto when omitted).
- `presented_window`: max tokens presented per request (default 8192).
  Larger histories are served from memory tiers; only the presented
  window is prefilled.

## Launch signatures and finetune controls

A model package may carry a signed launch manifest (public key,
`key_id`, Ed25519 signature, bound SHA-256). Launching verifies it --
no key needed:

```python
model = Model("model.sfw", require_signature=True,
              expected_key_id="56475aa75463474c")  # pin the signer
print(model.inspect())       # signed / key_id / owner_blob_present
print(model.authorize_action("launch"))    # allowed, no key
model.authorize_action("finetune")         # blocked: key proof required
```

Finetune-class actions (`finetune`/`train`/`export`/`modify`/`merge`/
`distill`) are blocked unless presented a proof signed *outside* this
package by the owner private key over `model.make_action_challenge(...)`.
Only the closed-source side generates keys and signs packages. This
open package allows finetuning *via keys* through the verify/challenge
interface above, and is verify-only: it contains no private-key
handling, no signing/key generation, and no training code. An encrypted owner blob
(training metadata) may be present in the package; only its presence
metadata is exposed, never decrypted here.

Honest limit: a signature proves the manifest was signed by the holder
of the matching private key and the bound bytes are unchanged. Pin
`expected_key_id` to authenticate *whose* key it is. Readable weights
can still be copied and used with other tooling -- key gating controls
the official pipeline/hosted service, it is not DRM.

CLI: `swiftblood model.sfw --inspect --require-signature
--expected-key-id <id>`, `swiftblood model.sfw --check-action finetune`
(blocked without `--proof proof.json`).

### Finetuning via key (console)

```bash
swiftblood finetune model.sfw --dataset data.jsonl \
  --method lora --lr 1e-4 --epochs 2 --batch-size 4 \
  --grad-accum-steps 2 --optimizer adamw --scheduler cosine \
  --max-grad-norm 1.0 --seq-len 1024 \
  --eval-dataset eval.jsonl --eval-steps 50 \
  --save-steps 100 --output-dir out
# Owner key (hidden): ********   <- hidden prompt, never echoed/logged
# or: --key-file key.txt
```

Correct key unlocks finetuning that `.sfw`; wrong key blocks before
any training. Python API mirrors it with full PyTorch-style controls
(`FinetuneConfig`: dataset streaming, optimizer/scheduler/lr/epochs/
batch/grad-accum/clip, LoRA or full, checkpoint/resume/eval/export):

```python
from swiftblood import Model, FinetuneConfig
model = Model("model.sfw", require_signature=True)
result = model.finetune("data.jsonl", FinetuneConfig(
    method="lora", learning_rate=1e-4, epochs=2, batch_size=4,
    grad_accum_steps=2, optimizer="adamw", scheduler="cosine",
    max_grad_norm=1.0, streaming=True, save_steps=100,
    eval_steps=50, resume_from=None, output_dir="out"),
    eval_dataset="eval.jsonl")  # asks owner key, hidden prompt
```

Training is real or it does not run: install `swiftblood[hf]` (plus
`swiftblood[adapter]` for LoRA) or finetune fail-closes with a clear
backend-unavailable error after key unlock -- never fake training.

### Finetune methods

All feasible methods via `--method` / `FinetuneConfig(method=...)`:
`sft`, `full`, `continued-pretrain`, `instruction`, `curriculum`,
`lora`, `adapter`, `prefix-tuning`, `prompt-tuning`, `ia3`, `dora`,
`vera`, `moe-expert`, `dpo`, `orpo`, `kto`, `ipo`, `ppo`, `grpo`,
`rlhf`, `rlaif`, `distillation`, `neftune` (plus `packing`,
`mask_prompt`, `neftune_alpha` options). Preference datasets are
`{"prompt", "chosen", "rejected"}` (KTO: `completion`+`label`).
QLoRA/sub-Q8 training methods are rejected per the Q8 floor.
Adapter-family needs `swiftblood[adapter]`, PPO/GRPO/RLHF/RLAIF need
`trl`; missing backends fail closed, never fake training.

### Quantization (non-gated) and size reduction

```bash
swiftblood quantize model.sfw model-q8.sfw --bits 8     # default Q8
swiftblood quantize model.sfw model-q4.sfw --bits 4     # warning: loss
swiftblood quantize model.sfw --size-options            # tradeoff report
swiftblood quantize model.sfw model.sfw.zst --compress zstd
```

Q4/Q5/Q6/Q8/Q8+ conversion, inspect, and export need no key.
Default Q8 lossless-container is the deliverable path; sub-Q8 is
user-choice with intelligence-loss warning. Quantized weights carry
the same key_id/public key/encrypted owner blob/permissions, manifest
payload hash updated with a quantization attestation, and finetune
stays gated by the same key (supply `--key-file` to re-sign under the
same key_id). Lossless zstd/lzma container, dedup/tied tensors, and
tokenizer compression options are reported by `--size-options`.

## Safety

Model files are validated fail-closed before loading: one sequential
payload-hash pass (allowlisted embedded names, confined extraction).
Loading streams tensors in bounded chunks and parses the tokenizer
lazily, on first use. Model files cannot execute code: remote code is
never trusted.

## Limits

This build's generation backend is the explicit legacy Python runtime
adapter behind the clean API; the fast native launching path loads the
model and fails closed for generation until the native runtime ships. Source is readable and model weights are in
the `.sfw` file itself — treat distribution accordingly.

## License

All rights reserved unless a separate license is provided with a release.

## Blood core

Core policy logic is written in Blood (`src/swiftblood/blood/*.blood`:
engine, memory, prefill, decode, exactness, streamsplice, pulsecommit).
Python is the thin host: it parses/checks/evaluates Blood modules,
validates `.sfw` files, and adapts the runtime backend. Defaults and
policy decisions (presented window, chunking, budgets, tiers) come
from Blood; inspect them with `Engine().policy()`.

Honest proportion (v0.2.0, unchanged in v0.5.0): Blood modules are ~270 lines vs ~990 lines
of Python host — policy logic is in Blood, but the host (interpreter,
file validation, runtime adapter) is still larger by line count. The
native Blood runtime will shrink the Python side further.
