# SwiftBlood Chat v0.9.0-chat — Android APK + Terminal CLI

Chat-only: model load · chat · streaming · settings · performance.
No finetune/key/quantize UI.

New: OG Channel (SW1CHF01) inference in both apps — literal-byte
generation on-device/PC, state checkpoint 21,448B, 15M search windows
(attach corpus), measured B/s. .sfw generation remains fail-closed on
native/Android; PC --backend hf = legacy runtime. No fake tokens/TPS.
Real OG weights not bundled; load your checkpoint. Host float runtime,
not yet golden-bit-exact vs Blood CPU route.

Assets:
- swiftblood-chat.apk (Android, debug-signed sideload)
- swiftblood-chat.exe (Windows x64, needs Python 3.10+)
- swiftblood-chat-linux (Linux x64 ELF)
- swiftblood-chat (portable zipapp)
