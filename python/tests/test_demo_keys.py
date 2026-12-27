"""Demo keys: scoped owner-signed grants, fail-closed enforcement."""
import copy
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swiftblood import (  # noqa: E402
    ActionBlockedError, FinetuneConfig, Model, check_demo_permission)
from swiftblood import _verify  # noqa: E402
from swiftblood.training import _ed25519_sign, _pub_from_seed  # noqa: E402
from test_swiftblood import _make_sfw  # noqa: E402

_OWNER = bytes(range(32))
_DEMO = bytes(range(64, 96))
_PAYLOAD_SHA = ("bcea883f0719e8f3754cadd6666674d69e5a7fd6f87c844df4d73"
                "a71e26ea01e")


def _grant(**over):
    pub = _pub_from_seed(_DEMO)
    owner_pub = _pub_from_seed(_OWNER)
    g = {
        "format": "swiftblood-demo-key/1", "label": "public-demo",
        "public_key_hex": pub.hex(),
        "key_id": hashlib.sha256(pub).hexdigest()[:16],
        "owner_key_id": hashlib.sha256(owner_pub).hexdigest()[:16],
        "model": "test-model",
        "permissions": {"actions": ["finetune"],
                        "methods": ["lora", "adapter"],
                        "export": ["adapter"],
                        "max_dataset_examples": 10, "max_steps": 5,
                        "max_epochs": 2, "max_seq_len": 1024,
                        "max_lora_r": 16},
        "deny": ["abliterate", "extract", "merge", "distill",
                 "modify", "export", "full"],
        "expires_unix": int(time.time()) + 3600, "max_uses": 2,
        "created_unix": int(time.time()),
    }
    g.update(over)
    return g


def _keygate(grants):
    pub = _pub_from_seed(_OWNER)
    manifest = {
        "format": "swiftblood-keygate/1", "model": "test-model",
        "weights_sha256": _PAYLOAD_SHA, "public_key_hex": pub.hex(),
        "key_id": hashlib.sha256(pub).hexdigest()[:16],
        "permissions": {"launch": True, "infer": True,
                        "inspect": True, "finetune": "key-required",
                        "train": "key-required",
                        "export": "key-required",
                        "modify": "key-required"},
        "created_unix": 0, "extra": {"demo_keys": grants},
    }
    sig = _ed25519_sign(_OWNER, _verify._canon(manifest))
    return {"manifest": manifest, "signature_hex": sig.hex(),
            "alg": "Ed25519", "hash": "SHA-256"}


class TestDemoKeys(unittest.TestCase):
    def _model(self, tmp, grants=None, rows=3, **kw):
        p = Path(tmp) / "model.sfw"
        _make_sfw(p, keygate=_keygate(grants if grants is not None
                                      else [_grant()]))
        data = Path(tmp) / "data.jsonl"
        data.write_text("".join(
            json.dumps({"text": f"ex{i}"}) + "\n" for i in range(rows)))
        return Model(p, require_signature=True, **kw), data

    def test_grants_listed_and_demo_lora_dry_run_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, data = self._model(tmp)
            grants = m.demo_keys()
            self.assertEqual(len(grants), 1)
            self.assertEqual(grants[0]["label"], "public-demo")
            self.assertNotEqual(grants[0]["key_id"], m.key_id)
            res = m.finetune(data, FinetuneConfig(method="lora",
                                                  max_steps=3),
                             key=_DEMO.hex(), prompt_key=False,
                             dry_run=True)
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["unlocked"]["role"], "demo")
            self.assertEqual(res["context"]["dataset_examples"], 3)

    def test_demo_blocked_full_abliterate_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, data = self._model(tmp)
            with self.assertRaises(ActionBlockedError):
                m.finetune(data, FinetuneConfig(method="full"),
                           key=_DEMO.hex(), prompt_key=False,
                           dry_run=True)
            for action in ("abliterate", "extract", "export", "merge",
                           "distill", "modify"):
                with self.assertRaises(ActionBlockedError):
                    check_demo_permission(_grant(), action,
                                          {"method": "lora"})

    def test_demo_limits_dataset_steps_epochs_seq_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, data = self._model(tmp, rows=11)  # limit 10
            with self.assertRaises(ActionBlockedError):
                m.finetune(data, FinetuneConfig(method="lora"),
                           key=_DEMO.hex(), prompt_key=False,
                           dry_run=True)
            m2, data2 = self._model(tmp, rows=3)
            for cfg in (FinetuneConfig(method="lora", max_steps=99),
                        FinetuneConfig(method="lora", epochs=9),
                        FinetuneConfig(method="lora", seq_len=8192),
                        FinetuneConfig(method="lora", lora_r=64),
                        FinetuneConfig(method="dpo")):
                with self.assertRaises(ActionBlockedError):
                    m2.finetune(data2, cfg, key=_DEMO.hex(),
                                prompt_key=False, dry_run=True)

    def test_demo_expired_revoked_max_uses(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, data = self._model(
                tmp, grants=[_grant(expires_unix=int(time.time()) - 1)])
            with self.assertRaises(ActionBlockedError):
                m.finetune(data, FinetuneConfig(method="lora"),
                           key=_DEMO.hex(), prompt_key=False,
                           dry_run=True)
            grant = _grant()
            m2, data2 = self._model(tmp, revocations=[grant["key_id"]])
            with self.assertRaises(ActionBlockedError):
                m2.finetune(data2, FinetuneConfig(method="lora"),
                            key=_DEMO.hex(), prompt_key=False,
                            dry_run=True)
            m3, data3 = self._model(tmp)  # max_uses=2
            for _ in range(2):
                m3.finetune(data3, FinetuneConfig(method="lora",
                                                  max_steps=1),
                            key=_DEMO.hex(), prompt_key=False,
                            dry_run=True)
            with self.assertRaises(ActionBlockedError):
                m3.finetune(data3, FinetuneConfig(method="lora",
                                                  max_steps=1),
                            key=_DEMO.hex(), prompt_key=False,
                            dry_run=True)

    def test_tampered_grant_breaks_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            kg = _keygate([_grant()])
            kg["manifest"]["extra"]["demo_keys"][0][
                "permissions"]["max_steps"] = 999999
            p = Path(tmp) / "model.sfw"
            _make_sfw(p, keygate=kg)
            with self.assertRaises(Exception):
                Model(p, require_signature=True)

    def test_owner_key_still_full_and_wrong_key_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, data = self._model(tmp, rows=50)
            res = m.finetune(data, FinetuneConfig(method="full",
                                                  epochs=9),
                             key=_OWNER.hex(), prompt_key=False,
                             dry_run=True)
            self.assertEqual(res["unlocked"]["role"], "owner")
            with self.assertRaises(ActionBlockedError):
                m.finetune(data, FinetuneConfig(method="lora"),
                           key=bytes(range(32, 64)).hex(),
                           prompt_key=False, dry_run=True)

    def test_grant_scope_mismatch_and_owner_only_method_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = _grant(model="other-model")
            m, data = self._model(tmp, grants=[bad])
            with self.assertRaises(ActionBlockedError):
                m.demo_keys()
            bad2 = _grant()
            bad2["permissions"] = copy.deepcopy(bad2["permissions"])
            bad2["permissions"]["methods"] = ["full"]
            m2, _ = self._model(tmp, grants=[bad2])
            with self.assertRaises(ActionBlockedError):
                m2.demo_keys()


if __name__ == "__main__":
    unittest.main()
