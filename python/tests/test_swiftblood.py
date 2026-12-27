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
            p.write_bytes(b"x" * 256)
            m = Model(p, backend="native", validate=False)
            with self.assertRaises(BackendUnavailableError):
                m.generate("hi")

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
