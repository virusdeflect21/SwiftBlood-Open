# SwiftBlood Open (Python)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE)

Launch `.sfw` models from Python or the console — llama.cpp-style API,
GPU support, key-gated finetuning, and non-gated quantization.

> **License:** `LicenseRef-MITNC-1.0` — MIT + No Claude. MIT-style
> permissive terms for everyone except the Excluded Party defined in
> [LICENSE](LICENSE) (Anthropic, PBC and affiliates/agents/systems).
> **Source-available, not OSI Open Source** (OSI bans discrimination
> against persons/groups). License text from
> [the-shop/mitnc](https://github.com/the-shop/mitnc), `versions/MITNC-1.0`;
> upstream notices preserved in `LICENSE`, plus a custom
> anti-abliteration/owner-key clause (Section 4), a no-edit /
> no-reverse-engineering / no-key-extraction clause (Section 5), and
> a SwiftBlood-models-only-through-the-SwiftBlood-engine clause
> (Section 6): no abliteration, uncensoring, refusal removal, weight
> modification, finetune, export, engine editing, decompilation,
> key extraction, or running/converting SwiftBlood models with any
> other engine/runtime/converter without owner authorization
> (official same-key quantization excepted). Source-available, not
> legal advice. Third-party dependencies and
> model weights keep their own licenses — never strip their notices.

## Install

```bash
# Inspect / validate / fast-load only (standard library):
pip install "git+https://github.com/virusdeflect21/SwiftBlood-Open.git#subdirectory=python"

# Generation (legacy HF runtime) + GPU:
pip install "swiftblood[gpu] @ git+https://github.com/virusdeflect21/SwiftBlood-Open.git#subdirectory=python"

# LoRA/adapter finetuning:
pip install "swiftblood[all] @ git+https://github.com/virusdeflect21/SwiftBlood-Open.git#subdirectory=python"
```

For CUDA, install a CUDA build of PyTorch for your driver first
(see pytorch.org), then the `gpu` extra above.

## Quickstart

```python
from swiftblood import Engine, Model, gpu_info

print(gpu_info())                       # CUDA devices + VRAM, or why not

model = Model("model.sfw")              # fast native launching path
print(model.inspect())                  # name/size/signature/key info
model.load()                            # streamed load, lazy tokenizer

# Generation in this build: explicit legacy runtime, GPU selected:
model = Model("model.sfw", backend="hf", device="cuda",
              static_cache=True, int8=True)
print(model.gpu_info())                 # resolved device + VRAM report
print(model.generate("Who are you?"))
print(model.chat([{"role": "user", "content": "Hi"}]))
for chunk in model.stream("Tell a story"):
    print(chunk, end="")
print(model.stats())  # TPS/prefill/TTFT/device/VRAM peak of last run
model.close()
```

```bash
swiftblood --gpu-info
swiftblood model.sfw --inspect
swiftblood model.sfw --backend hf --device cuda --static-cache "Who are you?"
swiftblood model.sfw --backend hf --device cuda:0 --int8   # interactive
```

## GPU support

- `device="auto"` (default): CUDA if present, otherwise CPU — the
  resolved device is always reported (`model.resolved_device`,
  `model.gpu_info()`, `model.stats()["device"]`), never hidden.
- `device="cuda"` / `"cuda:N"`: explicit GPU. **Fails closed** when
  CUDA is unavailable or the index does not exist; pass
  `allow_cpu_fallback=True` (CLI `--allow-cpu-fallback`) only if you
  really want CPU fallback.
- `device="cpu"`: explicit CPU.
- `static_cache=True`: Hugging Face static KV cache. Warm up with the
  same shape first; compile/capture time is not decode speed.
- `int8=True`: torchao int8 weight-only quantization on CUDA
  (`swiftblood[gpu]` extra). Fails closed without torchao/CUDA.
- VRAM: `gpu_info()` lists each device's total/free VRAM;
  `stats()` reports peak allocated VRAM for the last generation.
- Native backend interface: accepts the same device/static-cache/int8
  options, resolves/reports the device, streams the model, and
  **fails closed for generation** until the native runtime ships in a
  build. It never falls back silently and never emits fake tokens —
  select `backend="hf"` explicitly for generation today.

## Benchmarks (measured, labelled — no fake TPS)

Swift Mini (1.7B class, Q8 `.sfw`) on a Tesla T4, HF harness unless
stated. These are measurements of specific builds/prompts, not
guarantees for your hardware or model:

| Metric | Measured |
|---|---|
| Decode, batch 1, int8 + static cache | **57.5 tok/s** |
| Decode, batch 1, suffix-copy speculative, end-to-end | **65.0 tok/s** (copy/RAG spans only) |
| Decode, batch 1, fp16 harness baseline | 23.7–27.5 tok/s |
| Decode, batch 16 aggregate (server throughput, not per-user) | 183.1 tok/s useful |
| Prefill, 8k tokens | **5,436–5,540 tok/s** (TTFT ≈1.48 s loaded) |
| Warm launch (validate + streamed load, local) | **1.05–1.94 s**, RSS 27–84 MB |
| Cold HF launch | 65–69 s (download/import/tokenizer bound) |
| Model file | 1,750,061,100 B Q8; 1,526,340,639 B lossless zstd |

Analytic targets (native Q8 kernels, grouped verify, drafters) are
**not** claimed as TPS until measured end-to-end on the target GPU.

## `.sfw` file format

A `.sfw` package is a validated container: manifest (model metadata,
payload SHA-256, optional launch signature/key info), embedded config/
tokenizer files, and weight tensors (e.g. per-row Q8 codes + scales).
Loading validates fail-closed in one sequential payload-hash pass with
allowlisted embedded names and confined extraction, streams tensors in
bounded chunks, and parses the tokenizer lazily on first use. Model
files cannot execute code; remote code is never trusted.

## Finetuning via owner/demo key (gated)

Only the **closed-source** side generates keys and signs packages.
This open package launches without a key and allows finetuning
**via keys**: the console asks for the owner key (hidden prompt or
`--key-file key.txt`), correct key unlocks that `.sfw`, wrong/no key
blocks before training. The key is never echoed, logged, or stored.

```bash
swiftblood finetune model.sfw --dataset data.jsonl \
  --method lora --lr 1e-4 --epochs 2 --batch-size 4 \
  --grad-accum-steps 2 --optimizer adamw --scheduler cosine \
  --max-grad-norm 1.0 --seq-len 1024 --device cuda \
  --eval-dataset eval.jsonl --eval-steps 50 \
  --save-steps 100 --output-dir out
# Owner key (hidden): ********
```

```python
from swiftblood import Model, FinetuneConfig
model = Model("model.sfw", require_signature=True,
              expected_key_id="<pin signer key_id>")
print(model.authorize_action("launch"))     # allowed, no key
model.authorize_action("finetune")          # blocked without proof
result = model.finetune("data.jsonl", FinetuneConfig(
    method="lora", learning_rate=1e-4, epochs=2, batch_size=4,
    device="cuda", streaming=True, output_dir="out"))
```

Methods: `sft`, `full`, `continued-pretrain`, `instruction`,
`curriculum`, `lora`, `adapter`, `prefix-tuning`, `prompt-tuning`,
`ia3`, `dora`, `vera`, `moe-expert`, `dpo`, `orpo`, `kto`, `ipo`,
`ppo`, `grpo`, `rlhf`, `rlaif`, `distillation`, `neftune`, with
dataset streaming, packing/masking, checkpoint/resume, and eval.
QLoRA/sub-Q8 training is rejected per the Q8 intelligence floor.
Missing backends (torch/peft/trl) fail closed — never fake training.
Validate config + dataset + key permissions without training:
`swiftblood finetune model.sfw --dataset data.jsonl --dry-run`.

### Demo keys (scoped permissions)

A demo key is a separate Ed25519 key (SHA-256 `key_id`) generated
only by the closed-source side. Its grant — permission list, deny
list, expiry, max uses, model scope — is signed by the owner into
the model manifest, so tampering with permissions breaks the
manifest signature. Default demo permissions: finetune with
LoRA/adapter only, adapter export only, dataset ≤2000 examples,
≤500 steps, ≤3 epochs, seq_len ≤2048, LoRA r ≤32. Demo keys can
never abliterate, extract, merge, distill, modify, export weights,
or full-finetune. The finetune context (method/dataset size/steps/
epochs/seq_len/r/export) is bound into the signed challenge and
checked fail-closed before training. Owner key keeps full rights.

```bash
swiftblood model.sfw --demo-keys   # list grants + permission lists
swiftblood finetune model.sfw --dataset data.jsonl --method lora \
  --key-file demo-key.txt --dry-run
```

```python
print(model.demo_keys())  # public grants, no secrets
result = model.finetune("data.jsonl", FinetuneConfig(method="lora"),
                        key_file="demo-key.txt", dry_run=True)
```

Honest limit: `max_uses` is counted per process client-side and is
only authoritative when hosted (server-side counting/revocation).
Quantizing carries demo grants with the same owner `key_id`.

## Quantization and compression (non-gated)

```bash
swiftblood quantize model.sfw model-q8.sfw --bits 8     # default Q8
swiftblood quantize model.sfw model-q4.sfw --bits 4     # warning: loss
swiftblood quantize model.sfw --size-options            # tradeoff report
swiftblood quantize model.sfw model.sfw.zst --compress zstd
```

Q4/Q5/Q6/Q8/Q16 conversion, inspect, and lossless zstd/lzma/gzip
container compression need no key. Default Q8 is the deliverable
path; sub-Q8 is user choice with an intelligence-loss warning.
Quantized weights carry the same `key_id`/public key/encrypted owner
blob/permissions, the payload hash is updated with a quantization
attestation, and finetuning stays gated by the same key.

## Anti-abliteration and key controls

Weight modification — including refusal-direction removal
(abliteration) — is detected/blocked **inside the official pipeline**:

- Signed manifest binds payload SHA-256, permissions, public key, and
  `key_id`; tampering, wrong pin (`expected_key_id`), or revoked
  signer fails closed at launch.
- `finetune`/`train`/`export`/`modify`/`merge`/`distill`/`extract`/
  `abliterate` require an owner-key proof over a fresh challenge;
  nonces are single-use per process (hosted: server-side single-use,
  expiring). Check with
  `swiftblood model.sfw --check-action abliterate`.
- `model.fingerprint()` derives a stable fingerprint from the signed
  payload hash + `key_id`; a modified copy's fingerprint differs, and
  re-signing under another key changes `key_id`. Pin expected values.
- Encrypted owner blob: presence metadata only, never decrypted here.
- Audit/rate hooks: `Model(audit_hook=fn, rate_limit_per_minute=N)`;
  events land in `model.audit_log`. Hosted rate/abuse limits and
  revocation are authoritative server-side.

Honest limit: readable client-side weights can be abliterated or
copied **outside** the official pipeline by whoever holds the file.
This is integrity/ownership control, not DRM. Hosted enforcement —
weights never leave the server, signed job requests, watermark/
fingerprint lineage checks — is the strong control.

## No editing / reverse engineering; models only in SwiftBlood

License Sections 5-6 (custom additions stacked on MITNC-1.0,
source-available) provide that, without owner authorization:

- the engine and its key-gating/signature/permission controls may
  not be edited, patched, forked for redistribution, reverse
  engineered, decompiled, or disassembled, and no owner/demo key,
  encrypted owner blob, signature, or permission control may be
  extracted, brute-forced, stripped, or circumvented;
- SwiftBlood model packages (`.sfw` + signed manifest, and adapters
  or derivatives distributed under this license) may be used **only
  through the SwiftBlood engine / official pipeline** — no other
  engine, runtime, loader, framework, or converter, and no
  conversion to GGUF/safetensors/ONNX/raw tensors for outside use.
  The sole conversion exception is official SwiftBlood quantization
  preserving the same `key_id`/public key/permissions/key gating.

Base-license caveat: these clauses cover the SwiftBlood engine,
`.sfw` packaging, manifests, and SwiftBlood modifications. They do
not remove rights a base model's own license grants in the base
weights themselves if independently obtained under that license;
third-party dependencies keep their own licenses.

Honest enforcement limit: this package is readable Python and `.sfw`
files are readable by whoever holds them, so these are license and
official-pipeline/hosted controls, not technical DRM — a determined
holder can break the terms outside the official pipeline, at the
cost of license termination. Hosted enforcement is the strong
control.

## Security limits (honest)

- A launch signature (Ed25519 + SHA-256) proves the manifest was
  signed by the holder of the matching private key and bound bytes
  are unchanged. Pin `expected_key_id` to authenticate *whose* key.
- Key gating controls the official pipeline/hosted service. It is
  **not DRM**: readable client-side weights can be copied and used
  with other tooling, and a fork can strip gates. Hosted enforcement
  (weights server-side, signed job requests) is the strong control.
- The encrypted owner blob is presence-metadata only here; this
  package never decrypts it and contains no key generation.
- Pure-Python Ed25519 verify is slow/non-constant-time; swap a vetted
  crypto library for production hosted deployment.

## Blood core

Core policy logic is written in Blood (`src/swiftblood/blood/*.blood`:
engine, memory, prefill, decode, exactness, streamsplice, pulsecommit).
Python is the thin host: Blood interpreter/checker, `.sfw` validation,
GPU/device handling, and runtime adapters. Inspect policy with
`Engine().policy()`.

## License

MIT + No Claude License (`MITNC-1.0`), SPDX
`LicenseRef-MITNC-1.0` — see [LICENSE](LICENSE). Source-available,
not OSI Open Source. Commercial use is free for everyone who is not
an Excluded Party as defined in the license, subject to the custom
Sections 4-6 stacked on the MITNC base: anti-abliteration/owner-key
authorization, no engine editing/reverse-engineering/key extraction,
and SwiftBlood models usable only through the SwiftBlood engine
(official same-key quantization excepted; base-model license rights
in independently obtained base weights are not removed).
