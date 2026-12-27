import os, subprocess, sys, zipfile
ROOT = os.path.join(os.path.dirname(__file__), "..")
DIST = os.path.join(ROOT, "dist")
MODEL = os.path.expanduser("~/workspace/your_files/swift-mini-adapter.sfw")

def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, timeout=120, **kw)

def test_cli_zipapp_version_and_mock_chat():
    r = run([os.path.join(DIST, "swiftblood-chat"), "--version"])
    assert r.returncode == 0 and "swiftblood-chat" in r.stdout
    if os.path.exists(MODEL):
        r = run([os.path.join(DIST, "swiftblood-chat"), MODEL,
                 "--backend", "mock", "--prompt", "hi"])
        assert r.returncode == 0 and "mock" in r.stdout

def test_cli_fail_closed_native():
    if not os.path.exists(MODEL): return
    r = run([os.path.join(DIST, "swiftblood-chat"), MODEL,
             "--backend", "auto", "--prompt", "hi"])
    assert r.returncode == 3 and "fail-closed" in r.stderr

def test_no_finetune_key_quantize_ui():
    src = open(os.path.join(ROOT, "cli", "app.py")).read().lower()
    html = open(os.path.join(ROOT, "android", "assets", "index.html")).read().lower()
    for banned in ("finetune", "quantize", "key-file", "owner key"):
        assert banned not in src and banned not in html

def test_linux_exe():
    exe = os.path.join(DIST, "swiftblood-chat-linux")
    if not os.path.exists(exe): return
    r = run([exe, "--version"]); assert r.returncode == 0

def test_apk_structure():
    apk = os.path.join(DIST, "swiftblood-chat.apk")
    if not os.path.exists(apk): return
    names = zipfile.ZipFile(apk).namelist()
    assert "classes.dex" in names and "AndroidManifest.xml" in names
    assert "assets/index.html" in names


def test_og_channel_synthetic_cli():
    import json, tempfile
    sys.path.insert(0, os.path.join(ROOT, "cli"))
    from channel_engine import (ChannelEngine, ChannelState,
                                search_windows, STATE_BYTES)
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "synth.f32")
        ChannelEngine.synthetic().save(ck)
        assert os.path.getsize(ck) == 3999196
        r = run([os.path.join(DIST, "swiftblood-chat"), ck, "--inspect"])
        info = json.loads(r.stdout)
        assert info["backend"] == "og-channel"
        assert info["channel"]["magic"] == "SW1CHF01"
        assert info["channel"]["pinned_checkpoint"] is False
        corpus = os.path.join(td, "corpus.txt")
        open(corpus, "wb").write(b"alpha " * 900 + b"needle xyzzy " +
                                 b"gamma " * 900)
        state = os.path.join(td, "state.bin")
        r = run([os.path.join(DIST, "swiftblood-chat"), ck,
                 "--prompt", "xyzzy needle", "--max-tokens", "8",
                 "--corpus", corpus, "--state", state])
        assert r.returncode == 0, r.stderr
        assert os.path.getsize(state) == STATE_BYTES
        # determinism + checkpoint continuation equality
        a = ChannelEngine.synthetic(); a.consume(b"hello world")
        snap = a.state.serialize()
        assert len(snap) == STATE_BYTES
        o1 = a.generate(b"", max_bytes=8)
        b = ChannelEngine.synthetic()
        b.state = ChannelState.deserialize(snap)
        assert b.generate(b"", max_bytes=8) == o1
        # search windows + abstain
        hit = search_windows(open(corpus, "rb").read(), "xyzzy needle")
        assert hit["batches"] and not hit["abstain"]
        miss = search_windows(b"nothing here", "xyzzy needle")
        assert miss["abstain"] and not miss["batches"]
        # bad checkpoint refused
        bad = os.path.join(td, "bad.f32"); open(bad, "wb").write(b"SW1CHF01x")
        r = run([os.path.join(DIST, "swiftblood-chat"), bad, "--inspect"])
        assert r.returncode == 1

if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL PASS")
