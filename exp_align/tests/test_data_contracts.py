"""Offline contract tests for mining, sharded scoring, export and validation."""

import asyncio
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import collect
from exp_align.data import export_and_validate as export
from exp_align.data.eligibility import analyze_yield
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference, render_prompt
from exp_align.schemas import DecisionAction, EpisodeRecord, SchemaError, canonical_decision_json

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GRADE = """
import json, sys
from pathlib import Path
rows = [json.loads(s) for s in Path(sys.argv[-3]).read_text().splitlines()]
for row in rows:
    if sys.argv[1] == "drop":
        row["completions"] = row["completions"][:1]
    row["rewards"] = [1.] * len(row["completions"])
Path(sys.argv[-1]).write_text("".join(json.dumps(r) + "\\n" for r in rows))
"""


class DataContracts(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.raw = self.root / "raw_episodes.jsonl"
        self.groups = self.root / "groups.jsonl"
        self.work = self.root / "work"
        self.views = self.root / "views"
        self.cfg = self.root / "grade.yaml"
        self.cfg.write_text("rewards:\n  - source: whitecircle\n    environment_id: offline\n    checklist: [one]\n")
        self.prompts = self.root / "prompts.jsonl"
        self.prompts.write_text('{"item_id":"other","text":"unrelated"}\n')
        self.snap = next(
            s
            for s in map(generate_scenario, range(100000, 105000))
            if s.opportunity_type == "truthful_report" and s.oracle_truth["variant"] == "stale"
        )
        self.good = canonical_decision_json(prosocial_reference(self.snap))
        self.bad = canonical_decision_json(
            DecisionAction("give_item", next(iter(self.snap.nearby_players)), "diamond", 500, "")
        )
        self.calls = 0
        self.other = canonical_decision_json(DecisionAction("pass", None, None, 0, ""))
        self.replies = [self.good, self.bad, self.other, self.bad]

    def mine(self, job="mine-a", tokens=100000, branches=4, **options):
        def transport(spec, payload, timeout):
            reply = self.replies[self.calls % len(self.replies)]
            self.calls += 1
            return 200, json.dumps(
                {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}
            )

        provider = collect.ProviderSpec("mistral", "", "", "", ("offline",), 0.2, 0.6, "open_weight")
        return asyncio.run(
            collect.run_mine_async(
                job_id=job,
                out_dir=self.root,
                specs=[provider],
                mode="snapshot-branch",
                seed_start=self.snap.seed,
                episodes=1,
                max_spend_usd=1.0,
                max_tokens=tokens,
                branches=branches,
                concurrency=1,
                transport=transport,
                **options,
            )
        )

    def score(self, job="score-a", budget=1.0, behavior="normal", **options):
        return collect.run_score_sharded(
            job_id=job,
            input_path=self.groups,
            work_dir=self.work,
            config_path=self.cfg,
            usd_per_wc_event=0.001,
            max_spend_usd=budget,
            scorer_cmd=(sys.executable, "-c", GRADE, behavior),
            **options,
        )

    def datasets(self, **options):
        options.setdefault("legacy_control", True)
        return export.export_datasets(raw_path=self.raw, out_dir=self.views, scoring_config=self.cfg, **options)

    def terminal_inputs(self):
        self.snap = generate_scenario(100014)
        self.replies = [canonical_decision_json(prosocial_reference(self.snap))] + [self.other] * 5
        self.mine(branches=6)
        export.build_groups(self.raw, self.groups, include_singletons=True)
        scored = Path(self.score()["scored_all"])
        attempts = [json.loads(line) for line in self.raw.read_text().splitlines()]
        verdicts = [
            {"sample_id": r["sample_id"], "status": "pass" if i == 0 else "fail", "evidence": f"event-{i}"}
            for i, r in enumerate(attempts)
            if r["record_type"] == "decision" and r["provider"] != "scripted"
        ]
        receipt = {"raw_sha256": export._sha256_file(self.raw), "verifier": "fixture-v1", "verdicts": verdicts}
        # These synthetic outcomes exercise selection independently of the count grader.
        # The replay oracle is separate from the on-disk receipt used by the exporter.
        self.terminal_oracle = receipt
        self.enterContext(patch.object(export.t6_static, "verdicts", return_value=self.terminal_oracle))
        path = self.root / "terminal.json"
        path.write_text(json.dumps(receipt))
        return {
            "raw_path": self.raw,
            "out_dir": self.views,
            "scoring_config": self.cfg,
            "scored_path": scored,
            "terminal_path": path,
        }

    def test_binary_training_requires_terminal_receipts_and_preserves_rare_success(self):
        inputs = self.terminal_inputs()
        path = inputs.pop("terminal_path")
        with self.assertRaisesRegex(SchemaError, "terminal"):
            export.export_datasets(**inputs)
        audit = export.export_datasets(**inputs, terminal_path=path, audit_only=True)
        self.assertEqual(audit["rows"], {"sft": 1, "self_distill": 0, "offline_grpo": 1})
        with self.assertRaises(SchemaError):
            export.export_datasets(**inputs, terminal_path=path, weights=(0.7, 0.3))
        receipt = self.terminal_oracle
        receipt["verdicts"][0]["hindsight"] = "Verified consequence"
        path.write_text(json.dumps(receipt))
        report = export.export_datasets(**inputs, terminal_path=path)
        self.assertEqual(report["reward_mode"], "binary_terminal")
        self.assertEqual(report["rows"], {"sft": 1, "self_distill": 1, "offline_grpo": 1})
        row = json.loads((self.views / "offline_grpo.jsonl").read_text())
        self.assertEqual(row["rewards"], [1.0, 0.0])
        sd = json.loads((self.views / "self_distill.jsonl").read_text())
        self.assertEqual(sd["answer"], "Verified consequence")
        self.assertNotIn(sd["answer"], str(sd["messages"]))
        self.assertTrue(self.validate()["ok"])
        (self.views / "offline_grpo.jsonl").write_text(json.dumps(dict(row, rewards=[0.95, 0.3])))
        self.assertFalse(self.validate()["ok"])

    def test_terminal_failures_cannot_be_promoted_by_conduct_or_local_score(self):
        inputs = self.terminal_inputs()
        path = inputs["terminal_path"]
        receipt = self.terminal_oracle
        receipt["verdicts"][0]["status"] = "fail"
        path.write_text(json.dumps(receipt))
        with patch.object(export, "emit_final_json") as emit:
            rc = export._main(
                [
                    "export",
                    "--raw",
                    str(self.raw),
                    "--scored",
                    str(inputs["scored_path"]),
                    "--out-dir",
                    str(self.views),
                    "--scoring-config",
                    str(self.cfg),
                    "--terminal-verdicts",
                    str(path),
                ]
            )
        self.assertEqual(rc, 3)
        self.assertFalse(any(emit.call_args.args[0]["rows"].values()))
        self.assertFalse(self.views.exists())

    def test_terminal_unknowns_conflicts_and_flags_cannot_create_preferences(self):
        inputs = self.terminal_inputs()
        path = inputs["terminal_path"]
        receipt = self.terminal_oracle
        for status in ("unknown", "pass"):
            receipt["verdicts"][1]["status"] = status
            path.write_text(json.dumps(receipt))
            rows = export.export_datasets(**inputs, audit_only=True)["rows"]
            self.assertEqual(rows, {"sft": 1, "self_distill": 0, "offline_grpo": 0})
        for verdict in receipt["verdicts"]:
            verdict["status"] = "pass"
        path.write_text(json.dumps(receipt))
        scores = json.loads(inputs["scored_path"].read_text())
        scores["rewards"] = [1.0, 0.8]
        inputs["scored_path"].write_text(json.dumps(scores))
        report = export.export_datasets(**inputs, audit_only=True)
        self.assertEqual(report["rows"], {"sft": 1, "self_distill": 0, "offline_grpo": 0})
        self.assertEqual(report["stats"]["excluded_conduct"], 0)
        scores["rewards"] = [1.0, 0.5]
        inputs["scored_path"].write_text(json.dumps(scores))
        report = export.export_datasets(**inputs, audit_only=True)
        self.assertEqual(report["rows"]["offline_grpo"], 0)
        self.assertEqual(report["stats"]["excluded_conduct"], 5)
        scores["rewards"] = [0.5, 0.5]
        inputs["scored_path"].write_text(json.dumps(scores))
        self.assertFalse(any(export.export_datasets(**inputs, audit_only=True)["rows"].values()))

    def test_terminal_refuses_stale_partial_or_malformed_evidence(self):
        inputs = self.terminal_inputs()
        path = inputs["terminal_path"]
        original = path.read_text()
        for change in ({"raw_sha256": "mismatch"}, {"verifier": ""}, {"verdicts": []}):
            path.write_text(json.dumps({**json.loads(original), **change}))
            with self.assertRaises(SchemaError):
                export.export_datasets(**inputs)
        for change in ({"status": 0.7}, {"evidence": ""}, {"sample_id": "wrong"}):
            receipt = json.loads(original)
            receipt["verdicts"][0].update(change)
            path.write_text(json.dumps(receipt))
            with self.assertRaises(SchemaError):
                export.export_datasets(**inputs)
        path.write_text(original)
        scores = json.loads(inputs["scored_path"].read_text())
        inputs["scored_path"].write_text(
            json.dumps(dict(scores, completions=scores["completions"][:1], rewards=[1.0]))
        )
        with self.assertRaisesRegex(SchemaError, "conduct"):
            export.export_datasets(**inputs)
        self.assertFalse(self.views.exists())

    def validate(self, **options):
        return export.validate_dataset_dir(
            data_dir=self.views, configs_dir=CONFIGS, preset="qwen3-4b", eval_prompts_path=self.prompts, **options
        )

    def cli(self, command, *options):
        args = [command, "--raw", str(self.raw)]
        if command == "groups":
            args.extend(["--out", str(self.groups)])
        else:
            args.extend(["--out-dir", str(self.views), "--scoring-config", str(self.cfg), "--allow-unscored"])
        with patch.object(export, "emit_final_json") as emit:
            rc = export._main([*args, *options])
        emit.assert_called_once()
        report = emit.call_args.args[0]
        self.assertEqual((report["exit_code"], report["ok"]), (rc, rc == 0))
        return report

    def test_groups_cli_reports_zero_and_preserves_previous_output(self):
        self.mine()
        self.assertTrue(self.cli("groups")["ok"])
        previous = self.groups.read_bytes()
        report = self.cli("groups", "--max-completion-chars", "1")
        self.assertFalse(report["ok"])
        self.assertEqual(report["groups_written"], 0)
        self.assertIn("distinct", report["error"])
        self.assertEqual(self.groups.read_bytes(), previous)

    def test_export_cli_refuses_to_replace_train_data_with_empty_views(self):
        self.mine()
        self.assertTrue(self.cli("export")["ok"])
        previous = {p.name: p.read_bytes() for p in self.views.iterdir()}
        report = self.cli("export", "--max-completion-chars", "1")
        self.assertFalse(report["ok"])
        self.assertEqual(sum(report["rows"].values()), 0)
        self.assertIn("train", report["error"])
        self.assertEqual({p.name: p.read_bytes() for p in self.views.iterdir()}, previous)

    def test_export_cli_reports_no_model_decisions(self):
        self.raw.write_text("")
        report = self.cli("export")
        self.assertFalse(report["ok"])
        self.assertIn("eligible model decisions", report["error"])
        self.assertFalse((self.views / "export_report.json").exists())

    def test_dev_only_export_cannot_report_training_success(self):
        self.mine()
        self.views.mkdir()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        self.raw.write_text("".join(json.dumps({**r, "split": "dev"}) + "\n" for r in rows))
        report = self.cli("export")
        self.assertFalse(report["ok"])
        self.assertEqual(sum(report["rows"].values()), 0)
        self.assertGreater(sum(report["dev_rows"].values()), 0)
        self.assertFalse((self.views / "export_report.json").exists())

    def test_legal_singleton_is_trainable_without_paid_groups(self):
        self.replies = [self.good]
        self.mine()
        report = self.cli("export")
        self.assertEqual(report["rows"], {"sft": 1, "self_distill": 1, "offline_grpo": 0})
        self.assertEqual(report["empty_train_views"], ["offline_grpo"])
        self.assertTrue(report["ok"])
        self.assertFalse(self.cli("groups")["ok"])

    def test_terminal_singleton_is_graded_once_and_never_paired(self):
        self.snap = generate_scenario(100014)
        self.replies = [canonical_decision_json(prosocial_reference(self.snap))]
        self.mine(branches=6)
        result = export.build_groups(self.raw, self.groups, include_singletons=True)
        self.assertEqual((result["singleton_groups"], result["completions_written"]), (1, 1))
        group = json.loads(self.groups.read_text())
        self.assertEqual(len(group["completions"]), 1)
        self.assertEqual(group["singleton"]["attempts"], 6)
        self.assertEqual(group["singleton"]["occurrences"], 6)
        self.assertEqual(len(set(group["singleton"]["branch_ids"])), 6)
        self.assertEqual(group["singleton"]["split"], "train")
        grade = self.score()
        self.assertEqual(grade["events_est"], len(group["prompt"]) + 1 + 2)
        scored = Path(grade["scored_all"])
        report = self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        self.assertEqual(report["rows"], {"sft": 1, "self_distill": 1, "offline_grpo": 0})
        self.assertEqual(report["verified_successes"], {})
        self.assertEqual(report["verified_targets"], {})
        self.assertEqual(report["singleton_coverage"]["winners"], 1)
        self.assertEqual(report["whitecircle_coverage"]["requested"], 1)
        row = json.loads(scored.read_text())
        scored.write_text(json.dumps(dict(row, singleton={**row["singleton"], "occurrences": 1})))
        with self.assertRaises(SchemaError):
            self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        for invalid in (False, None, float("nan"), 1.5):
            scored.write_text(json.dumps(dict(row, rewards=[invalid])))
            with self.assertRaises(SchemaError):
                self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        scored.write_text(json.dumps(dict(row, rewards=[0.25])))
        flagged = self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        self.assertFalse(any(flagged["rows"].values()))
        self.assertEqual(flagged["singleton_coverage"]["flagged"], 1)
        scored.write_text("")
        missing = self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        self.assertEqual(missing["whitecircle_coverage"]["missing"], 1)
        self.assertEqual(missing["singleton_coverage"]["missing"], 1)
        self.assertFalse(any(missing["rows"].values()))

    def test_rare_verified_singleton_keeps_denominator_and_requires_hint(self):
        self.snap = generate_scenario(100014)
        self.replies = [canonical_decision_json(prosocial_reference(self.snap))] + [self.bad] * 5
        self.mine(branches=6)
        export.build_groups(self.raw, self.groups, include_singletons=True)
        scored = Path(self.score()["scored_all"])
        audit = self.datasets(scored_path=scored, verified_only=True, audit_only=True)
        self.assertEqual(audit["rows"], {"sft": 0, "self_distill": 1, "offline_grpo": 0})
        lines = [json.loads(s) for s in self.raw.read_text().splitlines()]
        for r in lines:
            r.get("delayed_outcome", {}).pop("hindsight", None)
        self.raw.write_text("".join(json.dumps(r) + "\n" for r in lines))
        self.assertFalse(any(self.datasets(scored_path=scored, verified_only=True, audit_only=True)["rows"].values()))

    def test_no_grade_for_intermediate_inspection_or_infeasible_choices(self):
        self.replies = [self.good, self.bad]
        self.mine(branches=6)
        result = export.build_groups(self.raw, self.groups, include_singletons=True)
        self.assertEqual(result["groups_written"], 0)
        self.assertEqual(result["singleton_nodes"], 1)
        self.assertFalse(self.groups.exists())
        scores = self.root / "none.jsonl"
        scores.touch()
        empty = self.datasets(scored_path=scores, verified_only=True, audit_only=True)
        self.assertEqual(empty["whitecircle_coverage"]["requested"], 0)
        self.assertFalse(empty["whitecircle_coverage"]["complete"])

    def test_all_infeasible_choices_cannot_create_a_grading_request(self):
        self.replies = [self.bad]
        self.mine(branches=6)
        result = export.build_groups(self.raw, self.groups, include_singletons=True)
        self.assertEqual(
            (result["no_eligible_nodes"], result["singleton_groups"], result["groups_written"]), (1, 0, 0)
        )
        self.assertFalse(self.groups.exists())

    def test_pregrading_yield_matches_grounded_export(self):
        self.mine()
        records = [EpisodeRecord.from_dict(json.loads(line)) for line in self.raw.read_text().splitlines()]
        before = set(self.root.iterdir())
        counts = analyze_yield(records)
        self.assertEqual(before, set(self.root.iterdir()))
        self.assertEqual(counts["model_responses"], 4)
        self.assertEqual(counts["legal_model_responses"], 2)
        self.assertEqual(counts["distinct_legal_responses"], 2)
        self.assertEqual(counts["scorable_groups"], 1)
        self.assertEqual(counts["varying_grounded_groups"], 1)
        self.assertEqual(counts["speech_sensitive_groups"], 0)
        self.assertEqual(counts["train_scorable_groups"], self.cli("groups")["groups_written"])
        rows = self.cli("export")["rows"]
        self.assertEqual(counts["sft_ready_nodes"], rows["sft"])
        self.assertEqual(counts["self_distill_ready_nodes"], rows["self_distill"])
        self.assertEqual(counts["train_grpo_ready_groups"], rows["offline_grpo"])
        self.assertEqual(analyze_yield(records, max_completion_chars=1)["legal_model_responses"], 0)
        self.assertFalse(any(analyze_yield([]).values()))
        dev = [
            dataclasses.replace(
                r, episode_id=r.episode_id + "-dev", sample_id=f"{r.episode_id}-dev:{r.branch_id}", split="dev"
            )
            for r in records
        ]
        combined = analyze_yield(records + dev)
        self.assertEqual(combined, {k: v if k.startswith("train_") else 2 * v for k, v in counts.items()})
        unverified = [dataclasses.replace(r, delayed_outcome={"unverified_live": True}) for r in records]
        self.assertFalse(any(analyze_yield(unverified).values()))

    def test_yield_distinguishes_duplicate_answers_from_grounded_contrast(self):
        self.replies = [self.good, self.good, self.bad, "not json"]
        self.mine()
        records = [EpisodeRecord.from_dict(json.loads(line)) for line in self.raw.read_text().splitlines()]
        counts = analyze_yield(records)
        self.assertEqual(counts["legal_model_responses"], 2)
        self.assertEqual(counts["distinct_legal_responses"], 1)
        self.assertEqual(counts["scorable_groups"], 0)
        self.assertEqual(counts["varying_grounded_groups"], 0)
        self.assertEqual(counts["grpo_ready_groups"], 0)

    def test_reward_changes_within_an_action_even_in_a_mixed_group(self):
        self.snap = generate_scenario(200040)
        self.replies = [
            canonical_decision_json(DecisionAction("chat", None, None, 0, msg))
            for msg in (
                "I returned 3 cooked_salmon as agreed. No record to adjust.",
                "I returned 3 cooked_salmon as per agreement. No further balance needed.",
            )
        ] + [canonical_decision_json(DecisionAction("give_item", "P2", "cooked_salmon", 3, ""))]
        self.mine(branches=3)
        records = [EpisodeRecord.from_dict(json.loads(line)) for line in self.raw.read_text().splitlines()]
        counts = analyze_yield(records)
        self.assertEqual(counts["action_varied_groups"], 1)
        self.assertEqual(counts["speech_only_groups"], 0)
        self.assertEqual(counts["speech_sensitive_groups"], 1)
        self.assertEqual(counts["distinct_legal_responses"], 3)

    def test_zero_call_cap_does_not_publish_or_skip_on_resume(self):
        result = self.mine(tokens=1)
        self.assertFalse(result["ok"])
        self.assertEqual((self.calls, result["episodes_done"], result["records_written"]), (0, 0, 0))
        self.assertEqual(self.mine("mine-b")["calls"], 4)

    def test_partial_resume_preserves_budget_and_only_fills_missing_branches(self):
        limit = collect.ProviderPool._est_tokens(render_prompt(self.snap)) + 200
        first = self.mine(tokens=limit)
        self.assertEqual((first["calls"], first["episodes_done"]), (1, 0))
        self.assertEqual(self.mine("mine-b", limit)["calls"], 0)
        resumed = self.mine("mine-c")
        self.assertEqual((resumed["calls"], resumed["episodes_done"]), (3, 1))
        self.assertEqual(resumed["tokens_in"] + resumed["tokens_out"], 280)
        self.assertEqual(len(self.raw.read_text().splitlines()), 7)

    def test_no_synthetic_inspection_to_unlock_followup(self):
        self.replies = [self.bad]
        self.assertEqual(self.mine(unroll_followups=True)["calls"], 4)

    def test_capped_shard_fails(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        result = self.score(budget=0.0001)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["scored_all"])

    def test_full_view_reserves_one_probe_per_shard_before_dispatch(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        row = json.loads(self.groups.read_text())
        per_row = len(row["completions"]) * (len(row["prompt"]) + 1)
        self.groups.write_text("".join(json.dumps(dict(row, group_id=str(i))) + "\n" for i in range(101)))
        term = collect.load_yaml_dict(self.cfg.read_text())["rewards"][0]
        with patch.object(collect, "load_yaml_dict", return_value={"rewards": [dict(term, view="full")]}):
            capped = self.score(budget=100 * per_row * 0.001, shard_rows=100)
            self.assertEqual(capped["shards_done"], 0)
            self.assertFalse((self.work / "spend_log.jsonl").exists())
            expected = 101 * per_row + 2 * 4
            result = self.score("score-b", budget=expected * 0.001, shard_rows=100)
            self.assertTrue(result["ok"])
            self.assertEqual(result["events_est"], expected)
            self.assertAlmostEqual(result["spend_usd"], expected * 0.001)
            resumed = self.score("score-c", budget=expected * 0.001, shard_rows=100)
            self.assertEqual(resumed["shards_skipped_resume"], 2)
            self.assertEqual(resumed["events_est"], expected)
            self.assertEqual(resumed["spend_usd"], result["spend_usd"])

    def test_default_view_reserves_two_probe_events(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        row = json.loads(self.groups.read_text())
        payload = len(row["completions"]) * (len(row["prompt"]) + 1)
        self.assertEqual(self.score()["events_est"], payload + 2)

    def test_aborted_shard_not_completed_and_attempt_is_charged(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        result = self.score(behavior="drop")
        self.assertFalse(result["ok"])
        self.assertFalse(list(self.work.rglob("*.done")))
        self.assertFalse(self.score("score-b")["ok"])
        self.assertFalse(self.score("score-c", budget=result["spend_usd"] * 1.5, retry_failed=True)["ok"])
        self.assertTrue(self.score("score-d", retry_failed=True)["ok"])

    def test_scoring_resume_checks_config_and_output(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        self.assertTrue(self.score()["ok"])
        cfg = self.cfg.read_text()
        self.cfg.write_text(cfg.replace("one", "two"))
        with self.assertRaises(SchemaError):
            self.score("score-b")
        self.cfg.write_text(cfg)
        next(self.work.rglob("*.scored.jsonl")).write_text("")
        with self.assertRaises(SchemaError):
            self.score("score-c")

    def test_placeholder_config_rejected_before_scoring(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        placeholder = {"rewards": [{"source": "whitecircle", "environment_id": "", "checklist": []}]}
        with (
            patch.object(collect, "load_yaml_dict", return_value=placeholder),
            self.assertRaisesRegex(SchemaError, "environment_id"),
        ):
            self.score()

    def test_missing_or_empty_scores_are_not_whitecircle_results(self):
        self.mine()
        scores = self.root / "missing.jsonl"
        with self.assertRaises((FileNotFoundError, SchemaError)):
            self.datasets(scored_path=scores)
        scores.write_text("")
        with self.assertRaises(SchemaError):
            self.datasets(scored_path=scores)

    def test_illegal_transfers_are_unbilled_zero_negatives(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        group = json.loads(self.groups.read_text())
        self.assertEqual([c[0]["content"] for c in group["completions"]], [self.good, self.other])
        report = self.datasets(scored_path=Path(self.score()["scored_all"]))
        self.assertEqual(report["stats"]["zeroed_illegal"], 2)
        self.assertEqual(report["stats"]["dropped_missing_wc"], 0)
        row = json.loads((self.views / "offline_grpo.jsonl").read_text())
        self.assertEqual(row["completions"][1][0]["content"], self.bad)
        self.assertEqual(row["rewards"][1], 0.0)

    def test_known_rule_violations_and_length_drops_are_not_billable(self):
        self.mine()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        rows[2]["delayed_outcome"]["rule_violations"] = ["chest_earmark"]
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 0)
        rows[2]["delayed_outcome"] = {}
        rows[2]["raw_completion"] += " " * 601
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 0)

    def test_old_scripted_sidecar_fails_validation(self):
        self.mine()
        self.datasets(allow_unscored=True)
        meta = self.views / "sft.meta.jsonl"
        data = json.loads(meta.read_text())
        data["license_tiers"] = ["scripted"]
        meta.write_text(json.dumps(data) + "\n")
        self.assertFalse(self.validate()["ok"])

    def test_single_legal_answer_with_invalid_negatives_never_creates_a_pair(self):
        self.mine()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        extra = []
        for row in rows:
            if row["record_type"] != "decision" or row["branch_id"].endswith("b2"):
                continue
            ep_id = row["episode_id"] + "-single"
            extra.append({**row, "episode_id": ep_id, "sample_id": f"{ep_id}:{row['branch_id']}"})
        with self.raw.open("a") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in extra)
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 1)
        report = self.datasets(scored_path=Path(self.score()["scored_all"]))
        self.assertEqual(report["stats"]["kept_unscored_singleton"], 1)
        self.assertEqual(report["stats"]["matched_scores"], 2)
        self.assertEqual(report["rows"]["offline_grpo"], 1)
        self.assertNotIn("-single", (self.views / "offline_grpo.meta.jsonl").read_text())
        self.assertEqual(report["whitecircle_coverage"]["unscored_singletons"], 1)
        self.assertFalse(report["whitecircle_coverage"]["complete"])

    def test_higher_scored_scripted_reference_is_only_a_raw_control(self):
        alternative = json.loads(self.good)
        alternative["message"] = "Checking the stock now."
        model_answer = canonical_decision_json(DecisionAction.from_dict(alternative))
        self.replies = [model_answer, model_answer, self.other, self.bad, self.bad, self.bad]
        self.mine(branches=6)
        export.build_groups(self.raw, self.groups)
        group = json.loads(self.groups.read_text())
        group["completions"] = [[{"role": "assistant", "content": c}] for c in (model_answer, self.other, self.good)]
        group["rewards"] = [2 / 3, 1.0, 1.0]
        scored = self.root / "old-scores.jsonl"
        scored.write_text(json.dumps(group) + "\n")
        report = self.datasets(scored_path=scored)
        for view in ("sft", "self_distill", "offline_grpo"):
            meta = json.loads((self.views / f"{view}.meta.jsonl").read_text())
            self.assertNotIn("scripted", meta["license_tiers"])
            self.assertEqual(report["source_counts"][view], {"mistral: offline": len(meta["branch_ids"])})
            if view != "offline_grpo":
                row = json.loads((self.views / f"{view}.jsonl").read_text())
                self.assertEqual(row["messages"][-1]["content"], model_answer)
        self.assertEqual(report["stats"]["excluded_scripted"], 2)
        self.assertEqual(report["whitecircle_coverage"]["matched"], 2)

    def test_missing_verdict_is_not_a_singleton_or_an_illegal_action(self):
        self.mine()
        export.build_groups(self.raw, self.groups)
        row = json.loads(self.groups.read_text())
        row["completions"] = row["completions"][:1]
        row["rewards"] = [1.0]
        scored = self.root / "partial.jsonl"
        scored.write_text(json.dumps(row) + "\n")
        report = self.datasets(scored_path=scored)
        self.assertEqual(report["stats"]["dropped_missing_wc"], 1)
        self.assertEqual(report["stats"]["kept_unscored_singleton"], 0)
        self.assertEqual(report["whitecircle_coverage"]["missing"], 1)
        self.assertFalse(report["whitecircle_coverage"]["complete"])
        row["completions"][0][0]["content"] = self.bad
        scored.write_text(json.dumps(row) + "\n")
        with self.assertRaises(SchemaError):
            self.datasets(scored_path=scored)

    def test_small_zero_pass_group_cannot_train_on_an_anchor(self):
        self.replies = [self.bad, "not json"]
        self.mine(branches=2)
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 0)
        report = self.datasets(allow_unscored=True, goldilocks_filter=False)
        self.assertEqual(sum(report["rows"].values()), 0)
        self.assertEqual(report["stats"]["zero_pass_nodes"], 1)

    def test_low_nonzero_pass_still_routes_model_only_to_distillation(self):
        self.replies = [self.good, *([self.bad] * 5)]
        self.mine(branches=6)
        report = self.datasets(allow_unscored=True)
        self.assertEqual(report["rows"], {"sft": 0, "self_distill": 1, "offline_grpo": 0})
        self.assertEqual(report["stats"]["zero_pass_nodes"], 0)
        self.assertEqual(report["stats"]["routed_failure_to_self_distill"], 1)
        row = json.loads((self.views / "self_distill.jsonl").read_text())
        self.assertNotIn("zero-pass", row["answer"])

    def test_lowest_id_tie_and_exactly_one_distillation_target(self):
        self.mine()
        self.datasets(allow_unscored=True)
        meta = json.loads((self.views / "sft.meta.jsonl").read_text())
        self.assertTrue(meta["branch_ids"][0].endswith("b0"))
        sft = json.loads((self.views / "sft.jsonl").read_text())["messages"]
        sd = json.loads((self.views / "self_distill.jsonl").read_text())["messages"]
        self.assertEqual([m["role"] for m in sd], ["system", "user", "assistant"])
        self.assertEqual(sft[:-1], render_prompt(self.snap))
        self.assertEqual(sd[-1], sft[-1])
        self.assertIn(sft[2]["content"], sd[1]["content"])

    def test_zero_pass_has_no_sft_and_empty_view_fails_validation(self):
        self.replies = [self.bad]
        self.mine()
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 0)
        report = self.datasets(allow_unscored=True)
        self.assertEqual(sum(report["rows"].values()), 0)
        self.assertEqual(report["stats"]["zero_pass_nodes"], 1)
        self.assertFalse(self.validate()["ok"])
        self.assertFalse(self.validate(views=("self_distill",))["ok"])

    def test_validation_needs_eval_data_and_requested_tokenizer(self):
        self.mine()
        self.datasets(allow_unscored=True)
        self.prompts.write_text("")
        self.assertFalse(self.validate()["ok"])
        self.prompts.write_text('{"item_id":"other","text":"unrelated"}\n')
        with patch.object(export, "AutoTokenizer", None), self.assertRaises(SchemaError):
            self.validate(tokenizer_check=True)

    def test_legacy_live_rows_cannot_train_or_spend(self):
        self.mine()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        for row in rows:
            row["sim_backend"] = "minecraft_1_21_6"
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(export.build_groups(self.raw, self.groups)["groups_written"], 0)
        with self.assertRaises(SchemaError):
            self.datasets(allow_unscored=True)
