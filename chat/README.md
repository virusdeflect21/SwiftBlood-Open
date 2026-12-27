# SwiftBlood Chat — Android APK + Terminal CLI (chat-only)

Chat-only builds: **model load · chat · streaming · settings · performance**.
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
- Android validates/loads models at full streamed speed with bounded
  RAM and reports device capability; on-device generation waits for
  the native runtime (Vulkan/CPU) build.
- APK is debug-signed for sideloading; Play release needs a release
  keystore.

## Build
`build.sh` rebuilds CLI zipapp + Linux/Windows launchers + APK
(requires JDK, mingw-w64, Android SDK build-tools/platform-34).
