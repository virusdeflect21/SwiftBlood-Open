# SwiftBlood Chat — Android APK + Terminal CLI (chat-only)

Chat-only builds: **model load · chat · streaming · settings · performance**.
Supports `.sfw` models and **OG Channel `SW1CHF01`** checkpoints
(literal-byte generation, state checkpoint, 15M search windows).
No finetune / key / quantize UI in these builds.

## Artifacts (dist/)
- `swiftblood-chat.apk` — Android app (Java + WebView UI). Load a `.sfw`
  via file picker; streamed SHA-256 validation with progress (bounded
  RAM), signed/key_id display, device/RAM/Vulkan performance panel,
  settings (backend/device/window/max-tokens/temperature/streaming/
  static-cache), chat UI with streaming plumbing.
- `swiftblood-chat.exe` — Windows terminal CLI (native launcher,
  embedded Blood-policy zipapp; needs Python 3.10+ on PATH).
- `swiftblood-chat-linux` — Linux ELF, same CLI.
- `swiftblood-chat` — portable zipapp (`./swiftblood-chat model.sfw`).

## CLI usage
```bash
swiftblood-chat                      # terminal UI menu
swiftblood-chat model.sfw            # chat (streaming)
swiftblood-chat model.sfw --inspect  # validate + performance report
swiftblood-chat model.sfw --backend hf --device cuda --static-cache --int8
swiftblood-chat --gpu-info
swiftblood-chat model.f32 --prompt "hello" --max-tokens 72   # OG Channel
swiftblood-chat model.f32 --corpus corpus.txt --state state.bin --prompt "?" 
# in chat: /settings /set max_tokens=512 /perf /clear /quit
```

## Blood policy core
Bundled `swiftblood/blood/*.blood` modules drive policy (presented
window clamp 128..32768 default 8192, max tokens, backend selection,
warmup/graph, chat limits in `chat.blood`). Host code only executes
Blood decisions.

## Honest limits / full potential
- Generation is **fail-closed** on the native backend until the native
  SwiftBlood runtime ships in a build — no fake tokens/TPS. On PC,
  `--backend hf` (install `swiftblood[hf]`, CUDA torch for GPU) runs
  the explicit legacy runtime with static-cache/int8 options — the
  measured T4 path (57.5 tok/s int8+static, 65 suffix-copy).
- Android validates/loads .sfw at full streamed speed with bounded RAM;
  .sfw generation waits for the native runtime build. **OG Channel
  SW1CHF01 generates on-device now** (host float runtime, Java; CLI
  Python/numpy), state checkpoint persisted, corpus search windows
  presented sequentially. Real OG weights are not bundled (synthetic
  checkpoint tests; pinned golden gate pending) and the host runtime
  is not yet golden-bit-exact vs the Blood CPU route -- labelled.
- APK is debug-signed for sideloading; Play release needs a release
  keystore.

## Build
`build.sh` rebuilds CLI zipapp + Linux/Windows launchers + APK
(requires JDK, mingw-w64, Android SDK build-tools/platform-34).
