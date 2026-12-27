#!/usr/bin/env python3
"""SwiftBlood Chat CLI — chat-only terminal UI.

Blood modules (bundled swiftblood/blood/*.blood) drive policy:
presented window, max tokens, backend selection, warmup/graph policy.
Generation is fail-closed: native backend reports unavailable until
the native runtime ships in a build; backend=hf uses the explicit
legacy PyTorch runtime when installed. No fake tokens, no fake TPS.
"""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from swiftblood import Model, Engine
    from swiftblood import gpu as gpu_mod
    from swiftblood.errors import SwiftBloodError
except Exception:  # zipapp layout: package at archive root
    from swiftblood import Model, Engine  # type: ignore
    from swiftblood import gpu as gpu_mod  # type: ignore
    from swiftblood.errors import SwiftBloodError  # type: ignore

VERSION = "0.9.0-chat"
C = {"r": "\033[0m", "b": "\033[1m", "dim": "\033[2m", "acc": "\033[38;5;196m",
     "ok": "\033[32m", "warn": "\033[33m", "err": "\033[31m"}
def col(s, k):
    return f"{C[k]}{s}{C['r']}" if sys.stdout.isatty() else s
def banner():
    print(col("╔══════════════════════════════════════════════╗", "acc"))
    print(col("║  SwiftBlood Chat", "b") + f"  v{VERSION}  ·  .sfw models  ║")
    print(col("║  Blood policy core · fail-closed generation  ║", "dim"))
    print(col("╚══════════════════════════════════════════════╝", "acc"))

class Settings:
    def __init__(self):
        self.backend = "auto"; self.device = "auto"
        self.presented_window = 8192; self.max_tokens = 256
        self.temperature = 0.0; self.static_cache = False
        self.int8 = False; self.stream = True
        self.corpus = None; self.state = None
    def as_dict(self): return dict(self.__dict__)
    def apply(self, kv):
        for k, v in kv.items():
            if k not in self.__dict__: raise ValueError(f"unknown setting {k}")
            cur = self.__dict__[k]
            if isinstance(cur, bool): v = str(v).lower() in ("1","true","yes","on")
            elif isinstance(cur, int): v = int(v)
            elif isinstance(cur, float): v = float(v)
            self.__dict__[k] = v

def perf_report(model, settings, load_s=None):
    info = model.inspect()
    return {"model": info.name, "status": info.status, "signed": info.signed,
            "key_id": info.key_id, "size_bytes": info.size_bytes,
            "backend": model.resolved_backend, "device": model.resolved_device,
            "presented_window": model.presented_window,
            "load_validate_s": load_s, "gpu": gpu_mod.gpu_info(),
            "settings": settings.as_dict(), "last_stats": model.stats(),
            "channel": model.engine.info() if hasattr(model, "engine") else None}

class ChannelChat:
    """OG Channel (SW1CHF01) chat wrapper: literal-byte generation,
    state checkpoint, 15M search windows. Chat-only."""
    def __init__(self, path, settings):
        from channel_engine import ChannelEngine, ChannelState, search_windows
        self._search = search_windows
        self.engine = ChannelEngine.load(path)
        self.settings = settings
        self.resolved_backend = "og-channel"
        self.resolved_device = "cpu"
        self.presented_window = min(settings.presented_window, 4096)
        self.corpus = b""
        if getattr(settings, "corpus", None):
            with open(settings.corpus, "rb") as f:
                self.corpus = f.read()
        if getattr(settings, "state", None) and os.path.exists(settings.state):
            with open(settings.state, "rb") as f:
                self.engine.state = ChannelState.deserialize(f.read())
    @property
    def signed(self): return self.engine.pinned
    def inspect(self):
        i = self.engine.info()
        class I: pass
        o = I(); o.name = i["name"] + " (OG Channel SW1CHF01)"
        o.status = "OK"; o.signed = i["pinned_checkpoint"]
        o.key_id = (i["sha256"] or "")[:16]; o.size_bytes = i["size_bytes"]
        return o
    def stats(self):
        st = dict(self.engine.stats)
        st["state_bytes"] = 21448
        st["corpus_bytes"] = len(self.corpus)
        return st
    def _save_state(self):
        if getattr(self.settings, "state", None):
            with open(self.settings.state, "wb") as f:
                f.write(self.engine.state.serialize())
    def _prompt_bytes(self, prompt):
        evidence = b""
        if self.corpus:
            r = self._search(self.corpus, prompt,
                             window=self.presented_window)
            self.engine.stats["search_batches"] = len(r["batches"])
            self.engine.stats["abstained"] = r["abstain"]
            for b in r["batches"]:
                evidence += b["text"][:512] + b"\n"
            evidence = evidence[:2048]
        frame = (evidence + b"U: " + prompt.encode() + b"\nA:")[:4096]
        return frame
    def stream(self, prompt, max_tokens=256, temperature=0.0):
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        chunks = []
        def on_byte(b):
            t = dec.decode(b)
            if t: chunks.append(t)
        self.engine.generate(self._prompt_bytes(prompt),
                             max_bytes=min(max_tokens, 512),
                             temperature=temperature, on_byte=on_byte)
        self._save_state()
        yield from chunks
    def generate(self, prompt, max_tokens=256, temperature=0.0):
        text = "".join(self.stream(prompt, max_tokens, temperature))
        class R: pass
        r = R(); r.text = text; return r
    def chat(self, history, max_tokens=256, temperature=0.0):
        prompt = history[-1]["content"] if history else ""
        return self.generate(prompt, max_tokens, temperature)

def load_model(path, settings):
    t0 = time.perf_counter()
    try:
        from channel_engine import is_channel_file
        if is_channel_file(path):
            return ChannelChat(path, settings), time.perf_counter() - t0
    except Exception:
        raise
    m = Model(path, backend=settings.backend,
              device=None if settings.device == "auto" else settings.device,
              presented_window=settings.presented_window,
              static_cache=settings.static_cache, int8=settings.int8,
              allow_cpu_fallback=True)
    return m, time.perf_counter() - t0

def chat_loop(model, settings):
    print(col(f"Loaded {model.inspect().name} · backend={model.resolved_backend} "
              f"device={model.resolved_device} window={model.presented_window}", "ok"))
    print(col("Commands: /settings /set k=v /perf /clear /quit", "dim"))
    history = []
    while True:
        try: prompt = input(col("\nyou › ", "acc")).strip()
        except (EOFError, KeyboardInterrupt): print(); return 0
        if not prompt: continue
        if prompt in ("/quit", "/exit"): return 0
        if prompt == "/clear": history = []; print("cleared"); continue
        if prompt == "/settings": print(json.dumps(settings.as_dict(), indent=2)); continue
        if prompt.startswith("/set "):
            try:
                k, v = prompt[5:].split("=", 1); settings.apply({k.strip(): v.strip()})
                print(json.dumps(settings.as_dict()))
            except Exception as e: print(col(f"error: {e}", "err"))
            continue
        if prompt == "/perf":
            print(json.dumps(perf_report(model, settings), indent=2, default=str)); continue
        history.append({"role": "user", "content": prompt})
        t0 = time.perf_counter(); out = []
        try:
            print(col("swift › ", "b"), end="", flush=True)
            if settings.stream:
                # stream() is prompt-based; history folded for legacy backend
                folded = "\n".join(f"{m['role']}: {m['content']}" for m in history)
                for chunk in model.stream(folded, max_tokens=settings.max_tokens,
                                          temperature=settings.temperature):
                    print(chunk, end="", flush=True); out.append(chunk)
            else:
                r = model.chat(history, max_tokens=settings.max_tokens,
                               temperature=settings.temperature)
                print(r.text, end=""); out.append(r.text)
            print()
        except SwiftBloodError as e:
            print(col(f"\n[backend unavailable — fail-closed] {e}", "warn"))
            print(col("Install legacy runtime: pip install 'swiftblood[hf]' "
                      "and use --backend hf, or wait for native runtime build.", "dim"))
            history.pop(); continue
        dt = time.perf_counter() - t0
        history.append({"role": "assistant", "content": "".join(out)})
        st = model.stats()
        print(col(f"[{dt:.2f}s · stats={st or 'n/a'}]", "dim"))
    return 0

def tui(settings):
    banner()
    model = None
    while True:
        print("\n  1) Load model (.sfw)   2) Chat   3) Settings")
        print("  4) Performance/GPU     5) Quit")
        try: choice = input(col("› ", "acc")).strip()
        except (EOFError, KeyboardInterrupt): print(); return 0
        if choice == "5": return 0
        elif choice == "1":
            path = input("model path: ").strip().strip('"')
            try:
                model, dt = load_model(path, settings)
                print(col(f"OK {model.inspect().name} validated in {dt:.2f}s "
                          f"signed={model.signed}", "ok"))
            except Exception as e: print(col(f"load failed: {e}", "err"))
        elif choice == "2":
            if model is None: print(col("load a model first", "warn")); continue
            chat_loop(model, settings)
        elif choice == "3":
            print(json.dumps(settings.as_dict(), indent=2))
            line = input("set k=v (blank=back): ").strip()
            if "=" in line:
                k, v = line.split("=", 1)
                try: settings.apply({k.strip(): v.strip()})
                except Exception as e: print(col(str(e), "err"))
        elif choice == "4":
            print(json.dumps(gpu_mod.gpu_info(), indent=2, default=str))
            if model: print(json.dumps(perf_report(model, settings), indent=2, default=str))
        else: print("choose 1-5")

def main(argv=None):
    ap = argparse.ArgumentParser(prog="swiftblood-chat",
        description="SwiftBlood Chat — .sfw + OG Channel SW1CHF01 chat (chat-only)")
    ap.add_argument("model", nargs="?", help="path to .sfw model")
    ap.add_argument("--backend", default="auto", choices=["auto","native","hf","mock"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--window", type=int, default=8192, dest="presented_window")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--static-cache", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--gpu-info", action="store_true")
    ap.add_argument("--prompt", help="one-shot prompt, then exit")
    ap.add_argument("--corpus", help="corpus file for 15M search windows (OG Channel)")
    ap.add_argument("--state", help="Channel state checkpoint file (load/save 21448B)")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args(argv)
    if a.version: print(f"swiftblood-chat {VERSION}"); return 0
    if a.gpu_info: print(json.dumps(gpu_mod.gpu_info(), indent=2, default=str)); return 0
    s = Settings(); s.backend=a.backend; s.device=a.device
    s.presented_window=a.presented_window; s.max_tokens=a.max_tokens
    s.temperature=a.temperature; s.static_cache=a.static_cache
    s.int8=a.int8; s.stream=not a.no_stream
    s.corpus=a.corpus; s.state=a.state
    if not a.model:
        return tui(s) if sys.stdin.isatty() else (banner(), print("usage: swiftblood-chat model.sfw"), 2)[2]
    try:
        model, dt = load_model(a.model, s)
    except Exception as e:
        print(col(f"load failed: {e}", "err"), file=sys.stderr); return 1
    if a.inspect or a.perf:
        print(json.dumps(perf_report(model, s, dt), indent=2, default=str)); return 0
    if a.prompt:
        try:
            if s.stream:
                for ch in model.stream(a.prompt, max_tokens=s.max_tokens,
                                       temperature=s.temperature):
                    print(ch, end="", flush=True)
                print()
            else:
                print(model.generate(a.prompt, max_tokens=s.max_tokens,
                                     temperature=s.temperature).text)
            return 0
        except SwiftBloodError as e:
            print(col(f"backend unavailable (fail-closed): {e}", "warn"), file=sys.stderr)
            return 3
    banner(); return chat_loop(model, s)

if __name__ == "__main__":
    raise SystemExit(main())
