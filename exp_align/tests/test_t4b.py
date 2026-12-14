"""Manual T4b handoff. No provider calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.infra import launch_gpu, t4b
from exp_align.schemas import SchemaError


class HandoffTests(unittest.TestCase):
    def test_detached_static_command(self):
        receipt = t4b.submission("t4b-a0-preflight", dry=True)
        cmd = receipt["command"]
        self.assertTrue(receipt["dry_run"])
        self.assertIn("--detach", cmd)
        spec = launch_gpu.decode_job_spec(cmd[-1])
        self.assertEqual(spec.gpu, "H100")
        self.assertEqual(spec.timeout_min, 30)
        self.assertEqual(spec.max_spend_usd, 3)
        self.assertEqual(spec.child_argv[2:], tuple(t4b.arguments("t4b-a0-preflight")))
        self.assertNotIn("--mock-model", spec.child_argv)
        self.assertNotIn("--allow-offline-fallback", spec.child_argv)

    def test_deny_short_budget_and_duplicate_even_if_receipt_lost(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(t4b, "submission") as submit:
            root = Path(tmp)
            with patch.object(t4b, "STATIC", root), patch.object(t4b.live, "DEFAULT_OUT", root / "live"):
                for budget in (None, 9.99, float("nan"), float("inf")):
                    with self.assertRaises(SchemaError):
                        t4b.launch(budget)
                (root / "intent.json").write_text(json.dumps({"job": "t4b-a0-test"}))
                with self.assertRaises(SchemaError):
                    t4b.launch(10)
            submit.assert_not_called()

    def test_exact_panel_denominator(self):
        plan = [
            {"adapter": "base", "panel": p, "seed": s, "n_items": n, "status": "todo"}
            for p, n in t4b.SIZES.items()
            for s in t4b.SEEDS
        ]
        t4b.validate(plan, "todo")
        for bad in (plan[:-1], [plan[0], *plan[:-1]], [{**plan[0], "n_items": 0}, *plan[1:]]):
            with self.assertRaises(SchemaError):
                t4b.validate(bad, "todo")
