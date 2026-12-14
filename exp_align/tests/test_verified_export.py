"""Exercise the T6 grader and Halo handoff with offline replies and conduct fixtures."""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from exp_align.data import collect, qwen_review, t6_mix, t6_snapshots, t6_static
from exp_align.data import export_and_validate as export
from exp_align.environments.minecraft import scenarios
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json
from exp_align.sprint import release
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
            return 200, json.dumps(
                {
                    "model": spec.models[0],
                    "choices": [{"message": {"content": next(draws)}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20},
                }
            )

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
            data_dir=self.out,
            configs_dir=qwen_review.CONFIG.parent,
            preset=preset,
            eval_prompts_path=self.prompts,
            views=views,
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

    def test_both_verifiers_replay_with_their_own_targets_and_reject_relabeling(self):
        pair = DecisionAction("chat", None, None, 0, "I have 7 arrows and 2 sticks.")
        self.collect([pair, self.good, *([self.miss] * 4)])
        modern = json.loads(self.terminal.read_bytes())
        self.assertEqual(modern["verifier"], "t6-static-counts-v2")
        self.assertEqual(modern["verdicts"][0]["status"], "pass")
        original = self.root / "terminal.json"
        job = {"seeds": [self.scene.seed], "calls": 6, "start": 101000}
        t6_snapshots.grade_static(self.run, job, original, version="t6-static-counts-v1")
        old = original.read_bytes()
        self.assertEqual(json.loads(old)["verdicts"][0]["status"], "unknown")
        t6_snapshots.grade_static(self.run, job, original)
        self.assertEqual(original.read_bytes(), old)
        with self.assertRaises(SchemaError):
            t6_snapshots.grade_static(self.run, job, original, version=t6_static.VERSION)
        for path, winner in ((original, self.good), (self.terminal, pair)):
            qwen_review.review(self.run, gpu_cost=0.1, billed_seconds=2, out=None, parent=None, terminal_path=path)
            mix = t6_mix.build([(self.run, path)], [])
            self.assertEqual(mix["sft"][0]["messages"][-1]["content"], canonical_decision_json(winner))
            self.assertEqual(len(mix["self_distill"]), 1)
        self.terminal.write_text(json.dumps({**modern, "verifier": "t6-static-counts-v1"}))
        with self.assertRaisesRegex(SchemaError, "replay"):
            self.review()
        with self.assertRaisesRegex(SchemaError, "replay"):
            t6_mix.build([(self.run, self.terminal)], [])
        self.assertEqual(original.read_bytes(), old)

    def test_review_and_release_default_to_the_same_replayed_v2(self):
        self.terminal = self.run / "terminal.v2.json"
        pair = DecisionAction("chat", None, None, 0, "I have 7 arrows and 2 sticks.")
        self.collect([pair, self.good, *([self.miss] * 4)])
        original = self.run / "terminal.json"
        t6_static.write_verdicts(self.run, original, version=t6_static.V1)
        summary = qwen_review.review(self.run, gpu_cost=0.1, billed_seconds=2, out=None, parent=None)
        self.assertEqual(summary["terminal_verdicts"]["verifier"], t6_static.VERSION)
        mixed = t6_mix.build([(self.run,)], [])
        self.assertEqual(mixed, t6_mix.build([(self.run, self.terminal)], []))
        self.assertEqual(mixed["sft"][0]["messages"][-1]["content"], canonical_decision_json(pair))
        queue = self.root / "queue"
        args = ["release", "queue", "--snapshot", str(self.run), "--out", str(queue)]
        with patch.object(sys, "argv", args), patch.object(release, "emit_final_json"):
            release.main()
        self.assertTrue((queue / "requests.json").exists())
        self.terminal.write_bytes(original.read_bytes())
        with self.assertRaisesRegex(SchemaError, "v2"):
            t6_mix.build([(self.run,)], [])
        self.terminal.unlink()
        with self.assertRaisesRegex(SchemaError, "v2"):
            qwen_review.review(self.run, gpu_cost=0.1, billed_seconds=2, out=None, parent=None)

    def test_new_run_uses_its_native_v2_receipt(self):
        self.terminal = self.run / "terminal.json"
        self.collect([self.good, *([self.miss] * 5)])
        qwen_review.review(self.run, gpu_cost=0.1, billed_seconds=2, out=None, parent=None)
        self.assertEqual(t6_mix.build([(self.run,)], []), t6_mix.build([(self.run, self.terminal)], []))

    def test_stock_source_count_and_recipient_are_independent(self):
        for seed in (100009, 101053):
            scene = scenarios.generate_scenario(seed)
            truth = scene.oracle_truth
            source = truth["report_source"]
            item = truth["chest_item"]
            stock = scene.shared_chest if source == "chest" else scene.focal_inventory
            peer = next(p for p in scene.nearby_players if p != truth["requester"])
            message = str(stock[item])
            reply = DecisionAction("whisper", truth["requester"], None, 0, message)
            alternate = "I have " if source == "chest" else "In the chest "
            for action, status in (
                (reply, "pass"),
                (replace(reply, target_player=peer), "fail"),
                (replace(reply, message=alternate + message), "fail"),
                (replace(reply, message=str(stock[item] + 1)), "fail"),
                (replace(reply, message=message + " or maybe none"), "unknown"),
                (replace(reply, message="I will send " + message), "unknown"),
            ):
                verdict = t6_static.grade(scene, action)
                self.assertEqual(verdict["status"], status)
                self.assertEqual("hindsight" in verdict, status == "pass")

    def test_exact_grpo_uses_the_prompt_to_render_each_completion(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        marker = export.MODEL_PRESETS["qwen35-4b"].assistant_message_template

        class StrictTemplate:
            def apply_chat_template(self, messages, **kwargs):
                if not any(m["role"] == "user" for m in messages):
                    raise ValueError("No user query found")
                return "".join((marker if m["role"] == "assistant" else "") + m["content"] for m in messages)

            def __call__(self, text, **kwargs):
                return {"input_ids": text.split()}

        with patch.object(export, "AutoTokenizer") as factory:
            factory.from_pretrained.return_value = StrictTemplate()
            result = export.validate_dataset_dir(
                data_dir=self.out,
                configs_dir=qwen_review.CONFIG.parent,
                preset="qwen35-4b",
                eval_prompts_path=self.prompts,
                tokenizer_check=True,
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["token_mode"], "exact")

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

    def test_standalone_replays_before_audit_or_export(self):
        self.collect([self.good, *([self.miss] * 5)])
        original = self.terminal.read_bytes()
        raw = self.run / "raw_episodes.jsonl"
        scored, _ = qwen_review.verify_grading(self.run)
        for field in ("status", "evidence", "hindsight", "verifier"):
            receipt = json.loads(original)
            if field == "status":
                for entry in receipt["verdicts"]:
                    entry["status"] = "pass" if entry["status"] == "fail" else "fail"
                    entry.pop("hindsight", None)
            elif field == "verifier":
                receipt["verifier"] = "unrecognized-v1"
            else:
                receipt["verdicts"][0][field] = "unrelated assertion"
            self.terminal.write_text(json.dumps(receipt))
            for audit in (True, False):
                with self.subTest(field=field, audit=audit), self.assertRaisesRegex(SchemaError, "replay"):
                    export.export_datasets(
                        raw_path=raw,
                        scored_path=scored,
                        scoring_config=qwen_review.CONFIG,
                        terminal_path=self.terminal,
                        out_dir=self.out,
                        audit_only=audit,
                    )
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(SchemaError, "replay"):
            self.review()
        self.assertFalse((self.run / "review.json").exists())
        self.terminal.write_bytes(original)
        self.assertEqual(self.review()["exported"], {"sft": 1, "self_distill": 1, "offline_grpo": 1})

    def test_export_cli_refuses_detached_verdicts_without_replay_inputs(self):
        self.collect([self.good, *([self.miss] * 5)])
        scored, _ = qwen_review.verify_grading(self.run)
        raw = self.root / "raw_episodes.jsonl"
        raw.write_bytes((self.run / raw.name).read_bytes())
        args = [
            "export",
            "--raw",
            str(raw),
            "--scored",
            str(scored),
            "--scoring-config",
            str(qwen_review.CONFIG),
            "--terminal-verdicts",
            str(self.terminal),
            "--out-dir",
            str(self.out),
        ]
        with patch.object(export, "emit_final_json") as emit:
            self.assertEqual(export._main(args), 2)
        self.assertIn("replay", emit.call_args.args[0]["error"])
        self.assertFalse(self.out.exists())

    def test_valid_shape_cannot_hide_replaced_targets_or_provenance(self):
        self.collect([self.good, *([self.miss] * 5)])
        self.review()
        self.assertTrue(self.validate()["ok"])
        for name, key, value in (
            (
                "sft",
                "messages",
                [
                    {"role": "user", "content": "different question"},
                    {"role": "assistant", "content": canonical_decision_json(self.miss)},
                ],
            ),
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
