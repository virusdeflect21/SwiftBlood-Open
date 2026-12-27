import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swiftblood import Engine, Model  # noqa: E402
from swiftblood._blood import BloodError, load_modules, parse_blood, policy  # noqa: E402


class TestBloodCore(unittest.TestCase):
    def test_modules_parse_and_check(self):
        mods = load_modules()
        self.assertEqual(
            sorted(mods),
            ["decode", "engine", "exactness", "memory", "prefill", "pulsecommit", "streamsplice"],
        )
        for mod in mods.values():
            self.assertTrue(mod.consts)
            self.assertTrue(mod.fns)

    def test_policy_decisions_from_blood(self):
        m = load_modules()
        self.assertEqual(m["prefill"].call("chunk_size", 1024), 512)
        self.assertEqual(m["prefill"].call("chunk_size", 8192), 1024)
        self.assertEqual(m["prefill"].call("chunk_size", 32768), 2048)
        self.assertEqual(m["prefill"].call("tokens_to_prefill", 8192, 832, False), 7360)
        self.assertEqual(m["prefill"].call("tokens_to_prefill", 8192, 832, True), 8192)
        self.assertEqual(m["memory"].call("presented_tokens", 15_000_000, 8192), 8192)
        self.assertEqual(m["memory"].call("tier_for_age_tokens", 100), 1)
        self.assertTrue(m["exactness"].call("fits_vram", 1_759_141_376, 61_767_680, 32_621_056))
        self.assertFalse(m["exactness"].call("promotion_allowed", 1, 4, False))
        self.assertTrue(m["streamsplice"].call("splice_worth_it", 24, 6))
        self.assertEqual(m["pulsecommit"].call("gamma_for_alpha", 850), 6)
        self.assertEqual(m["pulsecommit"].call("commit_len", 4, 2), 2)
        self.assertEqual(m["engine"].call("backend_code", 1, False), -1)

    def test_checker_rejects_unknown(self):
        with self.assertRaises(BloodError):
            parse_blood("module x; fn f(a: int) -> int { return nope(a); }")
        with self.assertRaises(BloodError):
            parse_blood("module x; const A: int = ;")

    def test_model_defaults_driven_by_blood(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.sfw"
            p.write_bytes(b"x" * 256)
            m = Model(p, backend="mock", validate=False)
            self.assertEqual(m.presented_window, policy()["presented_window"])
            self.assertEqual(Engine(backend="mock").policy()["virtual_context_tokens"], 15_000_000)
            with self.assertRaises(ValueError):
                Model(p, backend="mock", validate=False, presented_window=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
