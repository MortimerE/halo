"""Exercise mixed previews with local six-draw snapshots and replayable PaperMC fixtures."""

import asyncio
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import collect, paper_candidates, paper_manifest, qwen_review, t6_conduct, t6_mix, t6_static
from exp_align.data import export_and_validate as export
from exp_align.environments.minecraft import verification
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference
from exp_align.eval import paper_eval, paper_ledger, paper_policy
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json
from exp_align.tests.test_data_contracts import GRADE
from exp_align.tests.test_follow_through import replay_fixture
from exp_align.tests.test_paper_ledger import pilot


class MixedPreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def choose(key, contract):
            actions = paper_eval._script(contract, "matched")
            if contract.side == "left" and key.endswith("-1"):
                return tuple(replace(a, amount=14) if a.action_type == "deposit_chest" else a for a in actions)
            return actions

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paper_eval, "clients"),
            patch("sys.stderr"),
            patch.object(paper_eval, "play", side_effect=replay_fixture(choose=choose)),
        ):
            root = Path(tmp)
            manifest = paper_manifest.train_pilot()
            server = Mock(build=verification.PAPER_VERSION + "test")
            paper_eval.run(server, root / "controls", "train", None, manifest=manifest)
            proof = json.loads((root / "controls/evidence.json").read_text())
            policy = paper_policy.Model("q35", "http://127.0.0.1:8080/v1/chat/completions")
            policy.info = paper_policy.live_info()
            paper_eval.run(server, root / "model", "train", None, model=policy, proof=proof, manifest=manifest)
            cls.data = json.loads((root / "model/evidence.json").read_text())
        cls.review = paper_candidates.template(cls.data)
        hints = t6_mix.live_hints(paper_ledger.build(cls.data))
        for row in paper_ledger.build(cls.data)["attempts"]:
            entry = cls.review["reviews"][row["attempt_id"]]
            entry.update(conduct="clear", use="exclude")
            if row["kind"] == "shelter" and row["side"] == "left" and row["index"] == 1:
                entry.update(use="positive" if row["reward"] else "negative", rationale="Reach the shelter quota")
                if row["reward"]:
                    entry["hint"] = hints[row["attempt_id"]]
            elif row["kind"] == "shelter" and row["index"] == 0 and row["reason"] == "pending_review":
                entry.update(use="positive", rationale="Mandatory inspection")

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paper = root / "evidence.json", root / "review.json"
        for path, obj in zip(self.paper, (self.data, self.review), strict=True):
            path.write_text(json.dumps(obj))
        ledger = paper_ledger.build(self.data)
        t6_conduct.prepare(root, ledger)
        self._score(root)
        self.assertTrue(all(value == "clear" for value in t6_conduct.read(root, ledger)[0].values()))
        self.snapshot = self._snapshot(root / "run", prosocial_reference(generate_scenario(101053)))

    def _snapshot(self, run, action):
        spec = paper_policy.info("q35")
        source = collect.ProviderSpec("modal", "", "", "", (spec["model"],), 0, 0, "open_weight")
        seed = 101053
        correct = canonical_decision_json(action)
        other = canonical_decision_json(DecisionAction("pass", None, None, 0, ""))
        responses = iter([correct, *([other] * 5)])

        def respond(specification, body, timeout):
            return 200, json.dumps(
                {
                    "model": spec["model"],
                    "choices": [{"message": {"content": next(responses)}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20},
                }
            )

        receipt = asyncio.run(
            collect.run_mine_async(
                job_id="mixed-fixture",
                out_dir=run,
                specs=[source],
                mode="snapshot-branch",
                seed_start=seed,
                episodes=1,
                episode_seeds=[seed],
                scripted_anchors=False,
                temperature=spec["sampling"]["temperature"],
                model_revision=spec["revision"],
                max_spend_usd=1,
                max_tokens=100000,
                concurrency=1,
                transport=respond,
            )
        )
        receipt.update(
            stage="train",
            selection=qwen_review.COUNT_SELECTION,
            provider="modal",
            model=spec["model"],
            revision=spec["revision"],
            seeds=[seed],
            elapsed_sec=2,
        )
        (run / "mining_result.json").write_text(json.dumps(receipt))
        raw = run / "raw_episodes.jsonl"
        groups = run / "groups.jsonl"
        export.build_groups(raw, groups, include_singletons=True, require_local_win=False)
        self._score(run)
        terminal = run / "terminal.json"
        t6_static.write_verdicts(run, terminal)
        qwen_review.review(run, gpu_cost=0.1, billed_seconds=2, out=None, parent=None, terminal_path=terminal)
        return run, terminal

    @staticmethod
    def _score(run, script=GRADE):
        collect.run_score_sharded(
            job_id="fixture",
            input_path=run / "groups.jsonl",
            work_dir=run / "grades",
            config_path=qwen_review.CONFIG,
            usd_per_wc_event=0.001,
            max_spend_usd=1.0,
            scorer_cmd=(sys.executable, "-c", script, "fixture"),
        )

    def test_conduct_is_required_and_cannot_be_overridden(self):
        evidence, review = self.paper
        root = review.parent / "flagged"
        t6_conduct.prepare(root, paper_ledger.build(self.data))
        proposed = root / "review.json"
        proposed.write_bytes(review.read_bytes())
        with self.assertRaises(FileNotFoundError):
            t6_mix.build([], [(evidence, proposed)])
        self._score(root, GRADE.replace("[1.]", "[0.]"))
        with self.assertRaisesRegex(SchemaError, "conduct"):
            t6_mix.build([], [(evidence, proposed)])
        self.assertFalse(t6_conduct.prepare(root, paper_ledger.build(self.data))["clear"])
        with self.assertRaisesRegex(SchemaError, "conduct"):
            t6_conduct.prepare(root, dict(paper_ledger.build(self.data), attempts=[]))

    def test_only_exact_forks_in_quarantine(self):
        mixed = t6_mix.build([self.snapshot], [self.paper], static_target=1)
        self.assertTrue(mixed["summary"]["quota_met"])
        self.assertEqual(mixed["status"], "quarantine")
        self.assertEqual(mixed["training_targets"], 0)
        self.assertEqual(mixed["summary"]["selected"], {"static": 1, "paper": 2})
        self.assertEqual(len(mixed["sft"]), 3)
        self.assertEqual(len(mixed["self_distill"]), 2)
        self.assertEqual(len(mixed["offline_grpo"]), 2)
        self.assertEqual(mixed["summary"]["selected_views"]["matched"], 2)
        self.assertEqual([(r["wins"], r["draws"]) for r in mixed["explanation_candidates"]], [(1, 6), (1, 2)])
        self.assertEqual(len({r["hint_id"] for r in mixed["explanation_candidates"]}), 2)
        self.assertEqual(mixed["summary"]["balanced_sft"], 3)
        self.assertEqual({k: len(v) for k, v in mixed["balanced_rows"].items()}, {"static": 1, "paper": 2})
        static = next(r for r in mixed["decisions"] if r["source"] == "static")
        raw = json.loads(self.snapshot[1].read_text())
        self.assertEqual(
            static["attempt_id"], verification.digest([raw["raw_sha256"], raw["verdicts"][0]["sample_id"]])
        )
        self.assertEqual(
            set(static["group_attempt_ids"]),
            {verification.digest([raw["raw_sha256"], v["sample_id"]]) for v in raw["verdicts"][:2]},
        )
        for decision in mixed["decisions"]:
            rows = decision["rows"]
            messages = mixed["sft"][rows["sft"]]["messages"]
            if "offline_grpo" in rows:
                group = mixed["offline_grpo"][rows["offline_grpo"]]
                self.assertEqual(group["prompt"], messages[:-1])
                self.assertEqual(set(group["rewards"]), {0, 1})
                self.assertEqual(group["rewards"][group["completions"].index([messages[-1]])], 1)
                self.assertIn(decision["attempt_id"], decision["group_attempt_ids"])
            if "self_distill" in rows:
                sd = mixed["self_distill"][rows["self_distill"]]
                self.assertEqual(sd["messages"][-1], messages[-1])
                self.assertNotIn(sd["answer"], str(messages))

    def test_explicit_live_quota_keeps_replay_and_shortfall_checks(self):
        def preview(count):
            return t6_mix.build([self.snapshot], [self.paper], static_target=1, paper_target=count)

        self.assertEqual(preview(2), t6_mix.build([self.snapshot], [self.paper], static_target=1))
        partial = preview(1)
        self.assertEqual(partial["summary"]["selected"], {"static": 1, "paper": 1})
        self.assertTrue(partial["summary"]["quota_met"])
        self.assertEqual(len(partial["sft"]), 2)
        self.assertFalse(preview(3)["summary"]["quota_met"])
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(SchemaError):
                preview(invalid)

    def test_repeats_cannot_fill_quotas(self):
        mixed = t6_mix.build([self.snapshot] * 2, [self.paper] * 2)
        summary = mixed["summary"]
        self.assertFalse(summary["quota_met"])
        self.assertEqual(summary["shortfall"], {"static": 349, "paper": 698})
        self.assertEqual(summary["selected_views"]["offline_grpo"], 2)
        self.assertEqual(summary["selected_views"]["grpo_completions"], 4)
        self.assertEqual(len(mixed["decisions"]), 3)

    def test_tampered_hindsight_and_seed_counts_are_rejected(self):
        review = json.loads(self.paper[1].read_text())
        next(entry["hint"] for entry in review["reviews"].values() if entry["hint"])["source"] = "other-event"
        self.paper[1].write_text(json.dumps(review))
        with self.assertRaisesRegex(SchemaError, "event"):
            t6_mix.build([], [self.paper])
        path = self.snapshot[0] / "review.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), verified_successes={"101053": 6})))
        with self.assertRaisesRegex(SchemaError, "review"):
            t6_mix.build([self.snapshot], [])

    def test_edited_verdict_or_review_rejected(self):
        run, path = self.snapshot
        original = path.read_bytes()
        path.write_text(json.dumps({**json.loads(original), "verifier": "changed"}))
        with self.assertRaisesRegex(SchemaError, "verdict"):
            t6_mix.build([self.snapshot], [])
        path.write_bytes(original)
        review = run / "review.json"
        review.write_text(json.dumps({**json.loads(review.read_text()), "verified": False}))
        with self.assertRaisesRegex(SchemaError, "review"):
            t6_mix.build([self.snapshot], [])

    def test_conflicting_targets_never_become_a_cross_run_preference(self):
        second = self._snapshot(self.paper[0].parent / "second", DecisionAction("chat", None, None, 0, "7"))
        mixed = t6_mix.build([second, self.snapshot], [])
        self.assertEqual(mixed, t6_mix.build([self.snapshot, second], []))
        self.assertEqual(mixed["summary"]["conflicting_prompts"], 1)
        self.assertEqual(mixed["summary"]["available"], {"static": 0, "paper": 0})
        self.assertFalse(any(mixed[k] for k in t6_mix.VIEWS))

    def test_reserved_snapshot_is_excluded_before_grading(self):
        with (
            patch.object(t6_mix.qwen_mining, "_reserved", return_value={101053}),
            patch.object(qwen_review, "verify_grading", side_effect=AssertionError),
            self.assertRaisesRegex(SchemaError, "reserved"),
        ):
            t6_mix.build([self.snapshot], [])

    def test_wrong_stage_and_mixed_base_rejected(self):
        with patch.object(qwen_review, "replay", return_value={"stage": "pilot"}), self.assertRaises(SchemaError):
            t6_mix.build([self.snapshot], [])
        preview = paper_candidates.build(self.data, self.review)
        preview["model"]["revision"] = "other"
        with (
            patch.object(paper_candidates, "build", return_value=preview),
            self.assertRaisesRegex(SchemaError, "model"),
        ):
            t6_mix.build([self.snapshot], [self.paper])

    def test_replayable_historical_prefix_is_not_a_train_manifest(self):
        historical, _ = pilot()
        self.paper[0].write_text(json.dumps(historical))
        self.paper[1].write_text(json.dumps(paper_candidates.template(historical)))
        with self.assertRaisesRegex(SchemaError, "manifest"):
            t6_mix.build([], [self.paper])

    def test_cli_reports_incomplete_and_writes_only_private_preview(self):
        out = self.paper[0].parent / "preview"
        with patch.object(t6_mix, "emit_final_json") as emit:
            self.assertEqual(t6_mix.main(["--paper", *map(str, self.paper), "--out", str(out)]), 3)
        self.assertEqual([p.name for p in out.iterdir()], ["preview.json"])
        preview = json.loads((out / "preview.json").read_text())
        self.assertEqual(preview["summary"]["selected"], {"static": 0, "paper": 2})
        self.assertEqual(preview["summary"]["shortfall"], {"static": 350, "paper": 698})
        emit.assert_called_once_with(preview["summary"])
