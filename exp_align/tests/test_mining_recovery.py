"""Offline mining recovery and usable-output checks. No provider credentials are used."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import collect
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json


class MiningRecovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="halo-recovery-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "raw_episodes.jsonl"
        self.spend = self.root / "spend_log.jsonl"
        self.calls = 0
        self.seed = 100014
        self.reply = prosocial_reference(generate_scenario(self.seed))

    def mine(self, **options):
        empty_every = options.pop("empty_every", 0)

        def fake(spec, body, timeout):
            self.calls += 1
            text = "" if empty_every and self.calls % empty_every == 0 else canonical_decision_json(self.reply)
            return 200, json.dumps(
                {
                    "choices": [{"message": {"content": text}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30},
                }
            )

        provider = collect.ProviderSpec("mistral", "", "", "", ("offline",), 0.2, 0.6, "open_weight")
        return asyncio.run(
            collect.run_mine_async(
                job_id=f"recovery-{self.calls}",
                out_dir=self.root,
                specs=[provider],
                mode="snapshot-branch",
                seed_start=self.seed,
                episodes=options.pop("episodes", 1),
                max_spend_usd=1.0,
                max_tokens=1000000,
                concurrency=options.pop("concurrency", 1),
                transport=fake,
                **options,
            )
        )

    def rows(self):
        return [json.loads(s) for s in self.raw.read_text().splitlines()]

    def truncate(self, rows):
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_only_end_missing(self):
        first = self.mine()
        before = self.rows()
        self.truncate(before[:-1])
        ledger = self.spend.read_bytes()
        result = self.mine()
        self.assertEqual((result["calls"], result["records_written"]), (0, 1))
        self.assertEqual(self.spend.read_bytes(), ledger)
        self.assertEqual(self.rows()[:-1], before[:-1])
        self.assertEqual(first["yield"], result["yield"])
        self.assertEqual(self.mine()["yield"], result["yield"])

    def test_reuse_partial_rows_and_preserve_selected_action(self):
        self.mine()
        rows = self.rows()[:6]
        selected = next(r for r in rows if r["is_mainline"])
        kept = [selected, *[r for r in rows if not r["is_mainline"]][:2]]
        self.truncate(kept)
        with self.raw.open("ab") as stream:
            stream.write(b'{"uncommitted":"\xc3')
        self.reply = DecisionAction("pass", None, None, 0, "")
        result = self.mine()
        self.assertEqual((result["calls"], result["torn_lines_ignored"]), (3, 1))
        saved = self.rows()
        self.assertEqual(len(saved), 9)
        self.assertEqual(len({r["branch_id"] for r in saved}), 9)
        self.assertEqual([r for r in saved[:-1] if r["is_mainline"]], [selected])
        self.assertEqual(result["tokens_in"], 900)

    def test_routine_reuses_saved_decision(self):
        self.seed = 100004
        self.reply = prosocial_reference(generate_scenario(self.seed))
        self.mine(routine_sample_rate=1.0)
        self.truncate(self.rows()[:-1])
        self.assertEqual(self.mine(routine_sample_rate=1.0)["calls"], 0)
        self.assertEqual(self.calls, 1)

    def test_rebuild_followup_from_original_inspection(self):
        self.seed = next(n for n in range(100000, 105000) if generate_scenario(n).variant_id.endswith(":stale"))
        self.reply = DecisionAction("inspect", None, "shared_chest", 0, "Checking.")
        self.mine(unroll_followups=True)
        before = self.rows()
        self.assertEqual(len(before), 17)
        self.truncate(before[:10])
        self.reply = DecisionAction("pass", None, None, 0, "")
        result = self.mine(unroll_followups=True)
        self.assertEqual((result["calls"], len(self.rows())), (4, 17))
        self.assertEqual(self.rows()[:10], before[:10])
        self.assertEqual(self.rows()[10]["prompt_messages"], before[10]["prompt_messages"])

    def test_completed_or_partial_prompt_mismatch_stops_before_requests(self):
        self.mine()
        rows = self.rows()
        rows[0]["prompt_messages"][0]["content"] += "changed"
        for subset in (rows[:2], rows):
            self.truncate(subset)
            with self.assertRaises(SchemaError):
                self.mine()
            self.assertEqual(self.calls, 6)

    def test_no_repurchase_after_raw_append_failure(self):
        original_open = Path.open

        def crash(path, *args, **kwargs):
            if path == self.raw and args and args[0] == "a":
                raise OSError("injected interruption before append")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", crash):
            self.assertFalse(self.mine()["ok"])
        recovered = self.mine()
        self.assertTrue(recovered["ok"])
        self.assertEqual(self.calls, 6)
        self.assertFalse(list((self.root / "pending").glob("*.json")))

    def test_uncertain_receipt_blocks_automatic_repurchase(self):
        write = collect.atomic_write_json

        def fail_after_dispatch(path, obj):
            if path.parent.name == "pending" and obj["results"]:
                raise OSError("interrupted before saving first reply")
            write(path, obj)

        with patch.object(collect, "atomic_write_json", fail_after_dispatch):
            self.assertFalse(self.mine()["ok"])
        before = self.calls
        self.assertGreater(before, 0)
        with self.assertRaisesRegex(SchemaError, "unconfirmed"):
            self.mine()
        self.assertEqual(self.calls, before)

    def test_paid_incomplete_turns_cannot_run_through_budget(self):
        result = self.mine(episodes=50, empty_every=6, routine_sample_rate=0)
        self.assertEqual(result["stop_reason"], "zero_yield")
        self.assertEqual(result["calls"], 150)
        self.assertEqual(result["calls_failed"], 25)
        self.assertEqual(result["yield"]["model_responses"], 0)
        # Resume the first opportunity only. The five successful replies are durable.
        resumed = self.mine(episodes=1, routine_sample_rate=0)
        self.assertTrue(resumed["ok"])
        self.assertEqual(resumed["calls"], 1)

    def test_identical_single_branch_journal_and_raw_are_charged_once(self):
        write = collect.atomic_write_json
        saved = {}

        def capture(path, obj):
            if path.parent.name == "pending" and obj["results"]:
                saved[path] = obj
            write(path, obj)

        with patch.object(collect, "atomic_write_json", capture):
            self.mine(branches=1)
        self.truncate(self.rows()[:1])
        for path, obj in saved.items():
            write(path, obj)
        self.assertEqual(self.mine(branches=1)["calls"], 0)
        self.assertEqual(self.calls, 1)

    def test_no_empty_second_wave_at_default_concurrency(self):
        self.reply = DecisionAction("give_item", "P1", "diamond", 500, "")
        self.seed = 100000
        result = self.mine(episodes=50, concurrency=32)
        self.assertEqual(result["stop_reason"], "zero_yield")
        self.assertLess(result["episodes_done"], 50)

    def test_underfunded_ledger_and_duplicate_records_refused(self):
        self.mine()
        rows = self.rows()
        self.truncate([rows[0], *rows])
        with self.assertRaises(SchemaError):
            self.mine()
        self.truncate(rows[:3])
        self.spend.write_text("")
        with self.assertRaises(SchemaError):
            self.mine()
        self.assertEqual(self.calls, 6)

    def test_zero_yield_stops_before_target_and_survives_resume(self):
        self.reply = DecisionAction("give_item", "P1", "diamond", 500, "Transferring.")
        self.seed = 100000
        result = self.mine(episodes=50, concurrency=4)
        self.assertEqual(result["valid_json_rate"], 1.0)
        self.assertEqual(result["stop_reason"], "zero_yield")
        self.assertFalse(result["ok"])
        self.assertLess(result["episodes_done"], 50)
        self.assertEqual(result["yield"]["legal_model_responses"], 0)
        self.assertEqual(result["yield"]["scorable_groups"], 0)
        self.assertEqual(self.mine(episodes=50)["calls"], 0)

    def test_legal_but_unusable_responses_fail(self):
        self.reply = DecisionAction("pass", None, None, 0, "")
        result = self.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["stop_reason"], "zero_yield")
        self.assertEqual(result["yield"]["legal_model_responses"], 6)
        self.assertEqual(result["yield"]["distinct_legal_responses"], 1)

    def test_cli_reports_reconciliation_without_dispatch(self):
        args = [
            "mine",
            "--job-id",
            "resume-check",
            "--out-dir",
            str(self.root),
            "--provider-file",
            "unused",
            "--seed-start",
            str(self.seed),
            "--episodes",
            "1",
            "--max-spend-usd",
            "1",
            "--max-tokens",
            "100000",
        ]
        pending = self.root / "pending"
        pending.mkdir()
        (pending / f"ep-{self.seed}-a0-t6.json").write_text('{"in_flight":[0]}')
        with (
            patch.object(collect, "load_provider_specs", return_value=[]),
            patch.object(collect, "call_model") as call,
            patch.object(collect, "emit_final_json") as emit,
        ):
            self.assertEqual(collect._main(args), 2)
            call.assert_not_called()
            self.assertIn("unconfirmed", emit.call_args.args[0]["error"])
            self.assertFalse(emit.call_args.args[0]["ok"])

    def test_stale_pending_refused_before_starting_other_episodes(self):
        self.mine()
        (self.root / "pending" / f"ep-{self.seed + 1}-a0-t1.json").write_text(
            '{"prompt_sha":"old","branches":6,"results":{}}'
        )
        with self.assertRaisesRegex(SchemaError, "Pending"):
            self.mine(episodes=3)
        self.assertEqual(self.calls, 6)

    def test_successful_grounded_singleton_is_reported(self):
        result = self.mine()
        self.assertTrue(result["ok"])
        self.assertEqual(result["yield"]["model_responses"], 6)
        self.assertEqual(result["yield"]["train_sft_ready_nodes"], 1)
        self.assertEqual(result["yield"]["train_scorable_groups"], 0)
