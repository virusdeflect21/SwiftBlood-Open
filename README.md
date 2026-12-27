# SwiftBlood-Open

**Contextmaxxing engine: lossless exact porting + searchable huge context.**

SwiftBlood launches signed `.sfw` models with exact donor math (Tier E),
searchable presented-window context (15M-token design, ~100MB RAM query
index measured), key-gated finetuning, demo keys, anti-abliteration,
non-gated quantization (same key carried), GPU support, and chat apps
(Android APK + terminal CLI, chat-only).

- Python engine: [`python/`](python/README.md) — install, launch,
  finetune-via-key, quantize/compress, GPU.
- Chat apps: [`chat/`](chat/README.md) — Android + CLI, chat-only.
- Engine test: [`engine-test/`](engine-test/README.md).

Direction is contextmaxxing only: exact porting, searchable context,
TPS/residency. No replacement-architecture model support is shipped in
this open engine.

License: MITNC (MIT + No Claude, `LicenseRef-MITNC-1.0`,
source-available, not OSI open source) plus anti-abliteration /
no-reverse-engineering / models-only-through-SwiftBlood clauses.
See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
