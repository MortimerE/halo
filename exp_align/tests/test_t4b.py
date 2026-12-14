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

    def test_static_matches_the_container_default_dependencies(self):
        result = t4b.submission("t4b-a0-preflight", dry=True)
        self.assertNotEqual(result["env"]["EXP_ALIGN_MODAL_SECRETS"], "none")

    def test_recovery_requires_confirmed_stop_and_empty_volume(self):
        app = {"app_id": "ap-first", "state": "stopped", "tasks": "0", "stopped_at": "now", "description": "exp-align"}
        t4b.check_remote("ap-first", [app], [])
        for apps, paths in (
            ([], []),
            ([{**app, "state": "ephemeral (detached)", "stopped_at": None}], []),
            ([{**app, "tasks": "1"}], []),
            ([app, {**app, "app_id": "ap-other", "state": "running", "stopped_at": None}], []),
            ([app], ["runs/t4b-a0-123"]),
            ([app], ["/t4b-a0-123"]),
        ):
            with self.assertRaises(SchemaError):
                t4b.check_remote("ap-first", apps, paths)

    def test_one_recovery_preserves_parent_and_never_submits_live(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(t4b, "STATIC", Path(tmp)),
            patch.object(t4b.live, "launch") as launch,
            patch.object(t4b.live, "plan", return_value={"test": 1}),
            patch.object(t4b.live, "load_receipt", return_value={"plan": {"test": 1}}),
            patch.object(t4b, "confirm_stopped") as stopped,
            patch.object(t4b, "static_plan", return_value=[]),
            patch.object(t4b, "submission") as submit,
            patch.object(t4b, "emit_final_json"),
        ):
            root = Path(tmp)
            plan = {"static": [], "live": {"test": 1}}
            parent = {"job_id": "original", "provider_job_id": "ap-first"}
            files = {"intent": {"job": "original", "plan": plan}, "launch": parent, "preflight": plan}
            for name, value in files.items():
                (root / f"{name}.json").write_text(json.dumps(value))
            submit.side_effect = lambda job, dry: {
                "job_id": job,
                "provider_job_id": "ap-second",
                "watch_cmd": "",
                "hb_sync_cmd": "",
            }
            for budget in (None, 3.99, float("nan")):
                with self.assertRaises(SchemaError):
                    t4b.recover_static(budget)
            submit.assert_not_called()
            stopped.side_effect = SchemaError("still active")
            with self.assertRaises(SchemaError):
                t4b.recover_static(4)
            self.assertFalse((root / "recovery").exists())
            stopped.side_effect = None
            t4b.recover_static(4)
            for name, value in files.items():
                self.assertEqual((root / f"{name}.json").read_text(), json.dumps(value))
            intent, receipt = t4b.active_attempt()
            self.assertEqual(intent["plan"], plan)
            self.assertNotEqual(intent["job"], "original")
            self.assertEqual(receipt["job_id"], intent["job"])
            self.assertEqual(sum(not c.kwargs["dry"] for c in submit.call_args_list), 1)
            with self.assertRaises(SchemaError):
                t4b.recover_static(4)
            (root / "recovery/launch.json").unlink()
            with self.assertRaises(SchemaError):
                t4b.recover_static(4)
            launch.assert_not_called()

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

    def test_verify_requires_matching_receipts(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(t4b, "STATIC", Path(tmp)),
            patch.object(t4b, "verify_static") as check,
            patch.object(t4b.live, "load_receipt", return_value={"plan": {"version": 1}}),
            patch.object(t4b.live, "replay") as replay,
        ):
            job = "t4b-a0-test"
            for name, data in {
                "intent": {"job": job, "plan": {"live": {"version": 1}}},
                "preflight": {"live": {"version": 1}},
                "launch": {"job_id": job, "provider_job_id": "test"},
                "final_status": {"job_id": job, "rc": 0, "reason": "completed"},
            }.items():
                (Path(tmp) / f"{name}.json").write_text(json.dumps(data))
            t4b.verify()
            check.assert_called_once()
            replay.assert_called_once()
            (Path(tmp) / "launch.json").write_text(json.dumps({"job_id": "other"}))
            with self.assertRaises(SchemaError):
                t4b.verify()
            (Path(tmp) / "launch.json").write_text(json.dumps({"job_id": job, "provider_job_id": "test"}))
            with (
                patch.object(t4b.live, "load_receipt", return_value={"plan": {"version": 2}}),
                self.assertRaises(SchemaError),
            ):
                t4b.verify()
            replay.assert_called_once()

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
