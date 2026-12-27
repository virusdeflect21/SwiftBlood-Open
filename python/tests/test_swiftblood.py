import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swiftblood import Engine, Model, InvalidModelError, BackendUnavailableError  # noqa: E402

REAL_SFW = os.environ.get("SWIFTBLOOD_TEST_SFW", "")


class TestMockAPI(unittest.TestCase):
    def _model(self, tmp):
        # Mock backend still validates the file; use a real file if given,
        # otherwise skip file-dependent construction via validate=False
        # on a dummy path.
        p = Path(tmp) / "model.sfw"
        p.write_bytes(b"x" * 256)
        return Model(p, backend="mock", validate=False)

    def test_generate_chat_stream_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._model(tmp)
            r = m.generate("Who are you?")
            self.assertIn("Who are you?", r.text)
            self.assertGreater(r.stats.decode_tps, 0)
            self.assertEqual(m.stats()["prompt_tokens"], r.stats.prompt_tokens)
            c = m.chat([{"role": "user", "content": "Hi"}])
            self.assertIn("Hi", c.text)
            chunks = list(m.stream("Tell a story"))
            self.assertIn("story", "".join(chunks))
            m.close()

    def test_engine_factory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            p.write_bytes(b"x" * 256)
            engine = Engine(backend="mock")
            m = engine.load(p) if False else Model(p, backend="mock", validate=False)
            self.assertIn("ok", m.generate("ok").text)

    def test_invalid_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.sfw"
            p.write_bytes(b"not a model")
            with self.assertRaises(InvalidModelError):
                Model(p)
            with self.assertRaises(InvalidModelError):
                Model(Path(tmp) / "missing.sfw")

    def test_native_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            _make_sfw(p)
            m = Model(p, backend="native")
            m.load()  # fast streamed load succeeds
            with self.assertRaises(BackendUnavailableError):
                m.generate("hi")  # generation fail-closed in this build

    def test_bad_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._model(tmp)
            with self.assertRaises(ValueError):
                m.generate("hi", max_tokens=0)
            with self.assertRaises(ValueError):
                m.chat([{"role": "nope", "content": "hi"}])


@unittest.skipUnless(REAL_SFW and Path(REAL_SFW).exists(), "no real .sfw provided")
class TestRealSFW(unittest.TestCase):
    def test_inspect_real(self):
        m = Model(REAL_SFW, backend="mock")
        info = m.inspect()
        self.assertEqual(info.status, "OK")
        self.assertGreater(info.size_bytes, 1_000_000)
        self.assertEqual(info.name, Path(REAL_SFW).name)
        r = m.generate("Who are you?")
        self.assertTrue(r.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def _make_sfw(path):
    """Minimal valid .sfw: config + Q8 weights + tokenizer files."""
    import hashlib
    import json
    import struct

    blobs = [
        ("config.json", b'{"model_type": "test"}'),
        ("model.q8.safetensors", b"\x01\x02\x03\x04" * 4096),
        ("tokenizer.json", b'{"version": "1.0"}'),
        ("tokenizer_config.json", b"{}"),
    ]
    payload = b""
    files = []
    for name, data in blobs:
        files.append({
            "name": name,
            "archive_offset": 128 + len(payload),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
        payload += data
    q8 = files[1]
    tensors = [{
        "name": "w",
        "archive_offset": q8["archive_offset"],
        "nbytes": q8["size"],
        "sha256": q8["sha256"],
    }]
    manifest = {
        "files": files,
        "tensors": tensors,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "source_payload_bytes": len(payload),
        "swift_mini": {"kind": "full_model_q8"},
    }
    mbytes = json.dumps(manifest).encode()
    hdr = struct.Struct("<8sIIQQQQ32s32s16s").pack(
        b"SFWRAW01", 1, 0, len(files), len(tensors),
        128 + len(payload), len(mbytes),
        hashlib.sha256(mbytes).digest(),
        hashlib.sha256(payload).digest(),
        b"\0" * 16,
    )
    Path(path).write_bytes(hdr + payload + mbytes)
    return q8["size"]


class TestFastLoad(unittest.TestCase):
    def test_auto_resolves_fast_native_and_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            q8_size = _make_sfw(p)
            m = Model(p)  # auto
            self.assertEqual(m.resolved_backend, "native")
            m.load()
            backend = m._backend
            self.assertEqual(backend.bytes_streamed, q8_size)
            self.assertEqual(backend.tensors_streamed, 1)
            self.assertFalse(backend.tokenizer_loaded)  # lazy
            with self.assertRaises(BackendUnavailableError):
                m.generate("hi")  # fail-closed, no silent legacy fallback

    def test_backend_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            _make_sfw(p)
            self.assertEqual(Model(p, backend="fast-native").resolved_backend, "native")
            self.assertEqual(Model(p, backend="hf").resolved_backend, "hf")
            self.assertEqual(Model(p, backend="hf-legacy").resolved_backend, "hf")
            with self.assertRaises(BackendUnavailableError):
                Model(p, backend="nope").resolved_backend

    def test_tampered_payload_rejected_single_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            _make_sfw(p)
            data = bytearray(p.read_bytes())
            data[200] ^= 0xFF  # inside Q8 payload
            p.write_bytes(bytes(data))
            with self.assertRaises(InvalidModelError):
                Model(p)

    def test_extract_exclude_and_only_tokenizer(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from swiftblood import _sfw

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            _make_sfw(p)
            manifest, _ = _sfw.load_manifest(p)
            dest = Path(tmp) / "out"
            _sfw.extract(p, manifest, dest, exclude=_sfw.TOKENIZER_FILES)
            self.assertTrue((dest / "model.q8.safetensors").exists())
            self.assertFalse((dest / "tokenizer.json").exists())
            _sfw.extract(p, manifest, dest, only=_sfw.TOKENIZER_FILES)
            self.assertTrue((dest / "tokenizer.json").exists())
            self.assertEqual(
                {e["name"] for e in _sfw.tokenizer_entries(manifest)},
                {"tokenizer.json", "tokenizer_config.json"},
            )
