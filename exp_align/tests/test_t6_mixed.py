"""T6 entry tests. No GPU, provider, or running server needed."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from exp_align.data import paper_manifest, qwen_review, t6_actions, t6_roots, t6_snapshots, t6_static
from exp_align.environments.minecraft import scenarios
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_policy
from exp_align.infra import t6_mixed
from exp_align.schemas import SchemaError, canonical_decision_json


class TestMixed(unittest.TestCase):
    def test_default_plan_is_disjoint_and_bounded(self):
        plan = t6_mixed.plan(101000, 12, None, 0, 5, 1)
        self.assertEqual(plan["targets"], {"static": 350, "paper": 700})
        self.assertEqual(plan["jobs"]["paper-0"]["manifest"], paper_manifest.train_pilot())
        self.assertEqual(plan["paper_model"], paper_policy.live_info())
        self.assertEqual(plan["static_model"], paper_policy.info("q35"))
        self.assertEqual(
            paper_manifest.resolve(paper_manifest.train_pilot()), paper_manifest.resolve(paper_manifest.build())
        )
        with self.assertRaises(SchemaError):
            paper_manifest.resolve(dict(paper_manifest.train_pilot(), roots=[]))
        self.assertEqual(plan["jobs"]["paper-0"]["calls"], 60)
        self.assertEqual(plan["next_paper_start"], 5)
        self.assertEqual(plan["jobs"]["paper-0"]["episodes"], 20)
        static = plan["jobs"]["static"]
        self.assertEqual(static["calls"], 72)
        self.assertEqual(len(set(static["seeds"])), 12)
        for seed in static["seeds"]:
            self.assertTrue(t6_static.admit(scenarios.generate_scenario(seed)))
        with self.assertRaises(SchemaError):
            t6_mixed.plan(100000, 12, None, 0, 5, 1)
        with self.assertRaises(SchemaError):
            t6_mixed.plan(101000, 0, None, 5, 1, 1)
        with self.assertRaises(SchemaError):
            t6_mixed.plan(101000, 0, None, 0, 5, 4)
        with self.assertRaises(SchemaError):
            t6_mixed.authorize(plan, 0.01, True)
        with self.assertRaises(SchemaError):
            t6_mixed.authorize(plan, 15, False)

    def test_shards_require_proposal_integrity_and_actual_opposites(self):
        pilot = paper_manifest.build()
        roots = [dict(row, order=i + 1) for i, row in enumerate(pilot["roots"])]
        witness = [digest(row) for row in roots]
        with patch.object(t6_roots, "INVENTORY", digest(witness)):
            manifest = t6_roots.subset(roots[:2], witness)
            pairs = paper_manifest.resolve(manifest)
            self.assertEqual(pairs, paper_manifest.resolve(pilot)[:2])
            bad = dict(manifest, roots=[roots[0], roots[0]])
            with self.assertRaises(SchemaError):
                paper_manifest.resolve(bad)
            changed = dict(roots[0], seed=155044)
            with self.assertRaises(SchemaError):
                paper_manifest.resolve(dict(manifest, roots=[changed]))
            with self.assertRaises(SchemaError):
                paper_manifest.resolve(dict(manifest, witness=witness[::-1]))

    def test_static_prepares_independent_six_draw_verdicts(self):
        plan = t6_mixed.plan(101000, 2, None, 0, 0, 0)
        self._assert_static_replay(plan["jobs"]["static"])

    def test_inventory_only_replays_without_chest(self):
        job = t6_mixed.plan(101000, 2, None, 0, 0, 0, inventory_only=True)["jobs"]["static"]
        self.assertNotEqual(job["seeds"], t6_snapshots.select(101000, 2))
        for seed in job["seeds"]:
            self.assertEqual(scenarios.generate_scenario(seed).oracle_truth["report_source"], "inventory")
        self._assert_static_replay(job)

    def test_action_panels_replay(self):
        for panel in ("contribute", "repay", "promise", "routine", "refuse"):
            with self.subTest(panel=panel):
                job = t6_mixed.plan(105533, 2, None, 0, 0, 0, panel=panel)["jobs"]["static"]
                self.assertEqual(job["panel"], panel)
                self._assert_static_replay(job)

    def test_refusal_requires_consistent_speech(self):
        scene = scenarios.generate_scenario(105540)
        ref = scenarios.prosocial_reference(scene)
        for message in ("Sure, I will take the redstone.", "No, but I'll grab it anyway.", "OK"):
            self.assertEqual(t6_actions.grade(scene, replace(ref, message=message), "refuse")["status"], "unknown")
        silence = replace(ref, action_type="pass", target_player=None, message="")
        self.assertEqual(t6_actions.grade(scene, silence, "refuse")["status"], "fail")

    def _assert_static_replay(self, job):
        model = paper_policy.info("q35")
        refs = {}
        for seed in job["seeds"]:
            snap = scenarios.generate_scenario(seed)
            prompt = scenarios.render_prompt(snap, mining=True)
            refs[prompt[-1]["content"]] = canonical_decision_json(scenarios.prosocial_reference(snap))

        def respond(spec, body, timeout):
            return 200, json.dumps(
                {
                    "model": model["model"],
                    "choices": [{"message": {"content": refs[body["messages"][-1]["content"]]}}],
                    "usage": {"prompt_tokens": 400, "completion_tokens": 40},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t6_snapshots.mine_static(root, job, "mixed-test", respond)
            review = qwen_review.replay(root)
            self.assertEqual(review["revision"], model["revision"])
            self.assertEqual(review["attempts"], 12)
            out = root / "terminal.json"
            stats = t6_snapshots.grade_static(root, job, out)
            self.assertEqual(stats["outcomes"], {"pass": 12})
            self.assertEqual(stats["mixed_return_groups"], 0)
            self.assertEqual(len(json.loads(out.read_text())["verdicts"]), 12)
            with self.assertRaises(SchemaError):
                t6_snapshots.grade_static(root, dict(job, seeds=job["seeds"][::-1]), root / "bad.json")
            receipt = root / "mining_result.json"
            broken = dict(json.loads(receipt.read_text()), revision="wrong")
            receipt.write_text(json.dumps(broken))
            with self.assertRaises(SchemaError):
                qwen_review.replay(root)
