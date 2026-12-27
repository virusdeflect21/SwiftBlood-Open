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

if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL PASS")
