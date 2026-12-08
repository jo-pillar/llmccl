from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.manifest import ManifestStore


class ManifestIntegrityTest(unittest.TestCase):
    def test_invalid_experiment_is_blocked_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            store = ManifestStore(path)
            store.create({"schema_version": 1, "cases": {}})
            store.update(
                lambda payload: payload.update(
                    {
                        "integrity": {
                            "valid": False,
                            "reason": "prompt feedback leaked across ablation boundary",
                        }
                    }
                )
            )

            with self.assertRaisesRegex(ValueError, "must not be used"):
                store.load()

            payload = store.load(allow_invalid=True)
            self.assertFalse(payload["integrity"]["valid"])
            self.assertEqual(
                "prompt feedback leaked across ablation boundary",
                payload["integrity"]["reason"],
            )
            self.assertEqual(payload, json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
