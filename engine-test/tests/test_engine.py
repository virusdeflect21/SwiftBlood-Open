#!/usr/bin/env python3
"""Dry-run/inspect/security tests. No model weights needed except optional real files."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "swift-engine"
fails = []

def run(*args):
    return subprocess.run([sys.executable, str(ENGINE), *args], capture_output=True, text=True, timeout=300)

def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f" {extra}" if extra and not cond else ""))
    if not cond:
        fails.append(name)

# Missing / garbage files fail closed with generic error, no internals leaked.
r = run("/nonexistent/model.sfw", "--inspect")
check("missing file rejected", r.returncode == 2 and "invalid model file" in r.stderr)
with tempfile.TemporaryDirectory() as td:
    bad = Path(td) / "bad.sfw"; bad.write_bytes(b"not a model" * 100)
    r = run(str(bad), "--inspect")
    check("garbage rejected", r.returncode == 2)
    check("no internals in error", all(s not in (r.stdout + r.stderr) for s in ("tensor", "SFWRAW", "magic", "sha256")))

# Real files if present: inspect shows name/size/status ONLY.
for cand in [Path.home() / "workspace/your_files/swift-mini-adapter.sfw",
             Path.home() / "workspace/your_files/swift-mini.sfw"]:
    if not cand.exists():
        print(f"SKIP real file {cand.name} (absent)"); continue
    r = run(str(cand), "--inspect")
    ok = r.returncode == 0
    info = json.loads(r.stdout) if ok else {}
    check(f"inspect {cand.name}", ok and set(info) == {"name", "size_bytes", "status"} and info["status"] == "OK", r.stderr)
    r = run(str(cand), "--dry-run", "hi")
    check(f"dry-run {cand.name}", r.returncode == 0 and json.loads(r.stdout)["status"] == "OK")
    # Corrupt a payload byte copy (adapter only, small) -> rejected.
    if cand.stat().st_size < 200_000_000:
        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / "c.sfw"; data = bytearray(cand.read_bytes()); data[500] ^= 0xFF; c.write_bytes(data)
            r = run(str(c), "--inspect")
            check("corrupted payload rejected", r.returncode == 2)

# Source exposure audit: no internal names in user-facing strings.
src = ENGINE.read_text()
for leak in ("LFM", "LiquidAI", "layer", "hidden_size", "num_heads"):
    check(f"source free of '{leak}'", leak not in src)

print(f"\n{len(fails)} failures" if fails else "\nALL PASS")
sys.exit(1 if fails else 0)
