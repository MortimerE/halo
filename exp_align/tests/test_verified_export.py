"""Exercise the T6 grader and Halo handoff with offline replies and conduct fixtures."""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from exp_align.data import collect, qwen_review, t6_mix, t6_snapshots, t6_static
from exp_align.data import export_and_validate as export
from exp_align.environments.minecraft import scenarios
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json
from exp_align.tests.test_data_contracts import GRADE


class VerifiedExport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "run"
        self.out = self.root / "views"
        self.prompts = self.root / "eval.jsonl"
        self.prompts.write_text(json.dumps({"item_id": "held", "text": "An unrelated task"}))
        self.terminal = self.root / "verdicts.json"
        self.scene = scenarios.generate_scenario(101053)
        self.good = scenarios.prosocial_reference(self.scene)
        self.miss = DecisionAction("pass", None, None, 0, "")

    def collect(self, replies):
        job = {"seeds": [self.scene.seed], "calls": 6, "start": 101000, "reserve_usd": 1}
        draws = iter(map(canonical_decision_json, replies))

        def respond(spec, body, timeout):
            return 200, json.dumps({
                "model": spec.models[0],
                "choices": [{"message": {"content": next(draws)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 20},
            })

        t6_snapshots.mine_static(self.run, job, "offline-grading", transport=respond)
        t6_snapshots.grade_static(self.run, job, self.terminal)
        groups = self.run / "groups.jsonl"
        export.build_groups(self.run / "raw_episodes.jsonl", groups, include_singletons=True, require_local_win=False)
        collect.run_score_sharded(
            job_id="offline-screen",
            input_path=groups,
            work_dir=self.run / "grades",
            config_path=qwen_review.CONFIG,
            usd_per_wc_event=0.001,
            max_spend_usd=1.0,
            scorer_cmd=(sys.executable, "-c", GRADE, "fixture"),
        )

    def review(self):
        return qwen_review.review(
            self.run, gpu_cost=0.1, billed_seconds=2, out=self.out, parent=None, terminal_path=self.terminal
        )

    def validate(self, preset="qwen35-4b", views=t6_mix.VIEWS):
        return export.validate_dataset_dir(
            data_dir=self.out, configs_dir=qwen_review.CONFIG.parent, preset=preset,
            eval_prompts_path=self.prompts, views=views,
        )

    def test_sft_survives_unknown_siblings_without_promoting_them(self):
        hedge = replace(self.good, message="Maybe 7 arrows?")
        self.collect([self.good, hedge, *([self.miss] * 4)])
        report = self.review()
        self.assertEqual(report["exported"], {"sft": 1, "self_distill": 1, "offline_grpo": 0})
        messages = json.loads((self.out / "sft.jsonl").read_text())["messages"]
        self.assertEqual(messages[-1]["content"], canonical_decision_json(self.good))
        self.assertNotIn(hedge.message, str(messages))
        self.assertTrue(self.validate(views=("sft",))["ok"])
        self.assertFalse(self.validate()["ok"])

    def test_forged_winner_or_hint_cannot_enter_mixed_preview(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        original = self.terminal.read_text()
        for field, value in (("hindsight", "Give an incorrect count"), ("evidence", "unrelated event")):
            receipt = json.loads(original)
            receipt["verdicts"][0][field] = value
            self.terminal.write_text(json.dumps(receipt))
            with self.assertRaises(SchemaError):
                t6_mix.build([(self.run, self.terminal)], [])
        receipt = json.loads(original)
        for entry in receipt["verdicts"]:
            entry["status"] = "pass" if entry["status"] == "fail" else "fail"
            entry.pop("hindsight", None)
        self.terminal.write_text(json.dumps(receipt))
        with self.assertRaises(SchemaError):
            t6_mix.build([(self.run, self.terminal)], [])

    def test_valid_shape_cannot_hide_replaced_targets_or_provenance(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        self.assertTrue(self.validate()["ok"])
        for name, key, value in (
            ("sft", "messages", [{"role":"user", "content":"different question"},
                                 {"role":"assistant", "content":canonical_decision_json(self.miss)}]),
            ("sft.meta", "branch_ids", ["wrong-branch"]),
            ("self_distill", "answer", "Unsupported new fact"),
            ("offline_grpo", "rewards", [0.0, 1.0]),
            ("audit_sample_100", "row_index", 42),
        ):
            with self.subTest(name=name):
                path = self.out / f"{name}.jsonl"
                saved = path.read_bytes()
                rows = [json.loads(line) for line in saved.splitlines()]
                rows[0][key] = value
                path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
                try:
                    self.assertFalse(self.validate()["ok"], name)
                finally:
                    path.write_bytes(saved)

    def test_earlier_user_turn_in_the_eval_index_is_leakage(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        messages = json.loads((self.out / "sft.jsonl").read_text())["messages"]
        users = [m["content"] for m in messages if m["role"] == "user"]
        self.assertGreater(len(users), 1)
        self.prompts.write_text(json.dumps({"item_id": "held", "text": users[0]}))
        self.assertGreater(self.validate()["contamination"]["exact"], 0)

    def test_concurrent_preflight_rejects_the_wrong_base_for_filtered_training(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        self.assertTrue(self.validate()["ok"])
        self.assertFalse(self.validate(preset="qwen3-4b")["ok"])
