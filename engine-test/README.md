# Swift Engine (test)

Launch `.sfw` models with ease.

## Install

```bash
pip install torch transformers accelerate safetensors
# some model files also need: pip install peft
```

## Use

```bash
./swift-engine model.sfw "Who are you?"
./swift-engine model.sfw            # interactive chat
./swift-engine model.sfw --inspect  # validate, show name/size only
./swift-engine model.sfw --dry-run "hi"
```

Model files are validated before loading. Invalid or tampered files are
rejected. Model files cannot execute code: remote code is never trusted,
embedded file names are allowlisted, and extraction is confined to a
temporary directory.

## Limits

This test build runs on a Python runtime. Source is readable, and a
model file's weights are present in the file itself — anyone holding a
`.sfw` can inspect its bytes. Treat distribution accordingly. A compiled
native runtime is the path for stronger protection; see `PACKAGING.md`.

## License

Test build. All rights reserved unless a separate license is provided
with a release.
