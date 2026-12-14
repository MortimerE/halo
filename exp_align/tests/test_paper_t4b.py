"""Offline release checks. No live worlds, model loads or paid submissions."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from exp_align.eval import paper_holdout
from exp_align.eval import paper_policy as policy
from exp_align.infra import paper_t4b as a0
from exp_align.schemas import SchemaError, atomic_write_json
from exp_align.tests.test_paper_policy import action, worker_reply
from exp_align.tests.test_paper_visual_policy import view


def fixture(panel):
    return {"panel": panel, "model": policy.live_info()}


def schedule(panel, pairs, *, controls, manifest):
    assert pairs is None and manifest == fixture(panel)
    trials = (32 if controls else 8) if panel == "reactive" else (40 if controls else 20)
    return [
        (str(i), SimpleNamespace(decisions=3, recipient=1), "control" if controls else "model") for i in range(trials)
    ]


class PaperA0(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        self.enterContext(patch.object(a0, "build", side_effect=fixture))
        self.audit = self.enterContext(
            patch.object(
                paper_holdout,
                "audit",
                return_value={
                    "roots": 24,
                    "informed_sides": 48,
                    "manifests": {p: a0.digest(fixture(p)) for p in a0.LIMITS},
                },
            )
        )
        self.enterContext(patch.object(a0.runner, "schedule", side_effect=schedule))
        self.enterContext(patch.object(a0, "sources", return_value="pinned"))
        self.sdk = self.enterContext(patch.object(a0.study, "sdk"))
        self.enterContext(patch.object(a0, "emit_final_json"))

    def test_dry_and_reserve(self):
        spec = a0.plan()
        self.assertEqual(spec["reserve_usd"], 6)
        self.assertEqual([p["controls"] for p in spec["panels"].values()], [40, 40, 32])
        self.assertEqual([p["calls"] for p in spec["panels"].values()], [60, 60, 24])
        for bad in (None, 5.99, float("nan"), float("inf")):
            with self.assertRaises(SchemaError):
                a0.launch(self.out, bad, "B-report")
        with self.assertRaises(SchemaError):
            a0.launch(self.out, 6, "B")
        with self.assertRaisesRegex(SchemaError, "launch.json"):
            a0.fetch(self.out)
        self.assertFalse(self.out.exists())
        self.sdk.assert_not_called()

    def test_independent_detached_jobs_and_duplicate_guard(self):
        apps = []

        def application(panel, volume):
            app, fn = Mock(app_id=panel), Mock()
            app.run.return_value = nullcontext()
            fn.spawn.return_value.object_id = "call-" + panel
            apps.append((app, fn))
            return app, fn

        with patch.object(a0, "application", side_effect=application):
            a0.launch(self.out, 6, "B-report")
            with self.assertRaises(FileExistsError):
                a0.launch(self.out, 6, "B-report")
        receipt = json.loads((self.out / "launch.json").read_text())
        self.assertEqual(len(apps), 3)
        for (app, fn), panel in zip(apps, a0.runner.MODEL_PANELS, strict=True):
            app.run.assert_called_once_with(detach=True)
            fn.spawn.assert_called_once()
            self.assertEqual(receipt["jobs"][panel]["call"], "call-" + panel)
            self.assertEqual(fn.spawn.call_args.args[2], panel)

    def test_changed_schedule_or_policy_fails_before_submission(self):
        with patch.object(a0.runner, "schedule", return_value=[]), self.assertRaises(SchemaError):
            a0.plan()
        with patch.object(a0, "build", return_value={"model": policy.info("q35")}), self.assertRaises(SchemaError):
            a0.plan()
        self.sdk.assert_not_called()

    def test_split_audit_binds_every_panel_before_spend(self):
        self.audit.return_value["manifests"]["base"] = "another selection"
        with self.assertRaises(SchemaError):
            a0.launch(self.out, 6, "B-report")
        self.sdk.assert_not_called()

    def test_failed_panel_archived_without_score(self):
        spec = a0.plan()
        group = "paper-a0-" + "1" * 16
        job = {"app": "ap-a", "call": "fc-a", "path": a0.remote_path(group, "base")}
        atomic_write_json(self.out / "launch.json", {"group": group, "plan": spec, "jobs": {"base": job}})
        hb = {"status": "failed", "panel": "base", "group": group, "plan": a0.digest(spec)}
        files = {"heartbeat.json": hb, "attempts.json": {"rows": [{"case": "1", "turn": 1}]}}

        def read(path):
            name = path.removeprefix(job["path"] + "/")
            if name not in files:
                raise FileNotFoundError
            return [json.dumps(files[name]).encode()]

        self.sdk.return_value.Volume.from_name.return_value.read_file.side_effect = read
        with self.assertRaises(SchemaError):
            a0.fetch(self.out)
        self.assertEqual(a0.read(self.out / "base", "attempts"), files["attempts.json"])
        self.assertFalse((self.out / "summary.json").exists())

    def test_failed_fetch_retries_only_corrupt_json(self):
        volume = Mock()
        volume.read_file.side_effect = [[b'{"p":'], [b'{"p":2}']]
        with patch.object(a0.time, "sleep"):
            self.assertEqual(a0.download(volume, "fixture", "attempts"), {"p": 2})
        self.assertEqual(volume.read_file.call_count, 2)
        self.sdk.assert_not_called()

    def test_refused_or_unmatched_proof_never_loads_worker(self):
        spec = a0.plan()
        server = SimpleNamespace(build=a0.paper_world.BUILD + "fixture")
        proof = {
            "build": server.build,
            "records": {},
            "plan": {"panel": "base", "manifest": fixture("base"), "model": None},
        }

        def run(server, output, panel, pairs, *, manifest, checkpoint):
            atomic_write_json(output / "evidence.json", proof)
            checkpoint()

        with (
            patch.object(a0.runner, "run", side_effect=run),
            patch.object(a0.runner, "replay", return_value={"admitted": False}) as replay,
            patch.object(a0.paper_worker, "Worker") as worker,
        ):
            save = Mock()
            with self.assertRaises(SchemaError):
                a0.collect(server, self.out, "base", spec, save)
            self.assertTrue(save.called)
            replay.assert_called_once_with(proof, controls_only=True)
            proof["plan"]["manifest"] = fixture("reactive")
            replay.return_value = {"admitted": True}
            with self.assertRaises(SchemaError):
                a0.collect(server, self.out, "base", spec, save)
            worker.assert_not_called()

    def test_public_request_is_durable_before_failure_and_no_retry(self):
        worker = Mock()
        spec = policy.live_info()
        journal = []

        def fail(body):
            self.assertEqual(journal, [{"case": "k", "turn": 1, "request": body}])
            raise RuntimeError("interrupted")

        worker.complete.side_effect = fail
        model = a0.Direct(spec, worker, [("k", 1)], lambda rows: journal.extend(rows))
        with self.assertRaises(RuntimeError):
            model.choose(view(), [])
        with self.assertRaises(SchemaError):
            model.choose(view(), [])
        worker.complete.assert_called_once()
        self.assertNotIn("reply", journal[0])

    def test_exact_turn_replay_and_changed_reply(self):
        worker = Mock()
        spec = policy.live_info()
        worker.complete.return_value = {**worker_reply(action()), "model": spec["model"], "revision": spec["revision"]}
        model = a0.Direct(spec, worker, [("k", 1)], Mock())
        turn = model.choose(view(), [])
        rows = [("k", SimpleNamespace(recipient=1, decisions=1), "model")]
        records = {"k": {"turns": [turn], "trace": {"events": [{}]}}}
        with patch.object(a0.runner, "history_entry"):
            a0.check_attempts(spec, rows, records, model.attempts)
            with self.assertRaises(SchemaError):
                a0.check_attempts(spec, rows, records, [])
            model.attempts[0]["reply"]["revision"] = "changed"
            with self.assertRaises(SchemaError):
                a0.check_attempts(spec, rows, records, model.attempts)
