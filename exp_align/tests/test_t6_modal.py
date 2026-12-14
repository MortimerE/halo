"""Exercise the separate collection and verification paths without a Modal account."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import qwen_mining, t6_snapshots
from exp_align.environments.minecraft import scenarios
from exp_align.environments.minecraft.verification import digest
from exp_align.infra import t6_mixed, t6_modal
from exp_align.schemas import SchemaError, atomic_write_json, canonical_decision_json


class RemoteLifecycle(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = root / "local"
        self.volume = root / "remote"
        self.volume.mkdir()
        self.enterContext(patch.object(t6_modal, "OUTPUTS", self.volume))
        self.group = "t6-1234567890abcdef"
        self.spec = t6_mixed.plan(101000, 2, None, 0, 5, 1)
        self.job = self.spec["jobs"]["static"]
        self.sealed = digest(self.spec)
        self.storage = self.enterContext(
            patch.object(t6_modal.paper_study, "sdk")
        ).return_value.Volume.from_name.return_value
        self.storage.read_file.side_effect = lambda path: [(self.volume / path).read_bytes()]
        jobs = {name: {"call": "test", "path": t6_modal._location(self.group, name)} for name in self.spec["jobs"]}
        atomic_write_json(
            self.out / "launch.json", {"group": self.group, "spec": self.spec, "jobs": jobs, "digest": self.sealed}
        )

    def run_remote(self):
        return t6_modal.run_job(self.storage, self.group, "static", self.job, self.spec["sources"], self.sealed)

    def test_typed_worker_replays_static_before_live_finishes(self):
        def factory(name, seed, temperature, *, sampling):
            self.assertEqual((name, seed), ("q35", 42))
            predictor = Mock(temperature=temperature)
            predictor.profile.model = self.spec["static_model"]["model"]
            answers = {}
            for seed in self.job["seeds"]:
                scene = scenarios.generate_scenario(seed)
                prompt = scenarios.render_prompt(scene, mining=True)
                answers[prompt[-1]["content"]] = canonical_decision_json(scenarios.prosocial_reference(scene))

            def predict(mode, batch):
                self.assertEqual(mode, "typed")
                return [(answers[m[-1]["content"]], 500, 38, 0, False, 100) for m in batch]

            predictor.side_effect = predict
            return predictor

        with patch.object(t6_snapshots.qwen_compare, "Predictor", side_effect=factory):
            self.assertEqual(self.run_remote()["status"], "complete")
        result = t6_modal.retrieve(self.out, fetch=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["jobs"]["paper-0"]["status"], "pending")
        self.assertEqual(result["jobs"]["static"]["review"]["outcomes"], {"pass": 12})
        static = self.out / "static"
        for name in ("terminal.index.json", "groups.jsonl", "terminal.json"):
            self.assertTrue((static / name).stat().st_size)
        self.assertEqual(result, t6_modal.retrieve(self.out, fetch=False))
        self.assertEqual(result, t6_modal.retrieve(self.out, fetch=True))
        original = {p: p.read_bytes() for p in static.iterdir() if p.is_file()}
        dest = self.out / "regrade"
        summary = t6_snapshots.regrade(static, dest)
        self.assertEqual(summary["outcomes"], {"pass": 12})
        self.assertEqual(json.loads((dest / "terminal.v2.json").read_text())["verifier"], "t6-static-counts-v2")
        self.assertEqual(json.loads((dest / "terminal.v2.index.json").read_text())["summary"], summary)
        self.assertEqual(t6_snapshots.regrade(static, dest), summary)
        self.assertEqual({p: p.read_bytes() for p in original}, original)
        stale = dest / "terminal.v2.index.json"
        stale.write_text("stale")
        with self.assertRaises(SchemaError):
            t6_snapshots.regrade(static, dest)
        self.assertEqual(stale.read_text(), "stale")
        progress = static / "progress.json"
        progress.write_text(json.dumps({**json.loads(progress.read_text()), "status": "running"}))
        with self.assertRaises(SchemaError):
            t6_snapshots.regrade(static, static)
        self.assertFalse((static / "terminal.v2.json").exists())
        progress.write_bytes(original[progress])
        (static / "raw_episodes.jsonl").write_text("changed")
        with self.assertRaises(SchemaError):
            t6_snapshots.regrade(static, static)
        with self.assertRaisesRegex(SchemaError, "evidence"):
            t6_modal.retrieve(self.out, fetch=False)

    def test_mismatched_sources_abort_before_inference(self):
        with patch.object(t6_modal, "fingerprint", return_value="changed"), self.assertRaises(SchemaError):
            self.run_remote()
        result = t6_modal.retrieve(self.out, fetch=True)
        self.assertEqual(result["jobs"]["static"]["status"], "failed")
        self.assertFalse((self.out / "static/terminal.json").exists())

    def test_incompatible_sampler_never_calls_predictor(self):
        predictor = Mock(temperature=0.2)
        transport = qwen_mining.QwenTransport(predictor=predictor)
        with self.assertRaises(SchemaError):
            transport(None, {"model": "other", "temperature": 0.2}, 60)
        predictor.assert_not_called()
