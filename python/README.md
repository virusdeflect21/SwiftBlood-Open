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

Inspect/validation works with the standard library only; generation needs
the `hf` extra (some model files also need the `adapter` extra).

## Use

```python
from swiftblood import Engine, Model

model = Model("model.sfw")
print(model.inspect())                       # name / size / status only
print(model.generate("Who are you?"))        # -> GenerationResult (str-able)
print(model.chat([{"role": "user", "content": "Hi"}]))

for chunk in model.stream("Tell a story"):
    print(chunk, end="")

print(model.stats())  # {'prompt_tokens': ..., 'decode_tps': ..., 'prefill_tps': ..., 'ttft_seconds': ...}
model.close()
```

```python
engine = Engine(backend="auto", presented_window=8192)
model = engine.load("model.sfw")
with model:
    print(model.generate("17 * 24 = ?", max_tokens=64, temperature=0.0))
```

CLI:

```bash
swiftblood model.sfw "Who are you?"
swiftblood model.sfw --inspect
swiftblood model.sfw            # interactive
```

## Options

- `backend`: `"auto"` (default), `"hf"`, `"native"` (not in this build,
  fails closed), `"mock"` (deterministic, for tests).
- `device`: `"cuda"` / `"cpu"` (auto when omitted).
- `presented_window`: max tokens presented per request (default 8192).
  Larger histories are served from memory tiers; only the presented
  window is prefilled.

## Safety

Model files are validated fail-closed before loading (hashes, allowlisted
embedded names, confined extraction). Model files cannot execute code:
remote code is never trusted.

## Limits

This build's generation backend is a Python runtime adapter behind the
clean API; the native backend interface is present but fail-closed until
the native runtime ships. Source is readable and model weights are in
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

Honest proportion (v0.2.0): Blood modules are ~270 lines vs ~990 lines
of Python host — policy logic is in Blood, but the host (interpreter,
file validation, runtime adapter) is still larger by line count. The
native Blood runtime will shrink the Python side further.
