"""Exercise sharded T6 with the real collector and offline replay."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import qwen_mining as mining
from exp_align.data import qwen_review
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference, render_prompt
from exp_align.infra import t6_shards
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json
from exp_align.tests.test_return_sampling import graded


class Shards(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="halo-t6-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        review = self.root / "review.json"
        review.write_text(json.dumps(graded(mining.PILOT)))
        self.args = [
            "launch",
            "--root",
            str(self.root),
            "--job-id",
            "t6-test",
            "--review",
            str(review),
            "--reviewed-pilot",
            "--episodes",
            "5",
            "--seed-start",
            "100000",
            "--shards",
            "2",
            "--max-spend-usd",
            "2",
            "--remaining-usd",
            "3",
            "--timeout-min",
            "10",
            "--usd-per-hour",
            "6",
        ]

    def test_limits_and_preview(self):
        with patch.object(t6_shards.launch_gpu, "_main") as launch, patch.object(t6_shards, "emit_final_json"):
            t6_shards.main(self.args)
            launch.assert_not_called()
            self.assertFalse((self.root / "manifest.json").exists())
            for flag, value in [("--shards", "6"), ("--remaining-usd", "1"), ("--timeout-min", "11")]:
                with self.assertRaises(SchemaError):
                    t6_shards.main([*self.args, flag, value])

    def test_overlapping_selection(self):
        previous = [101001, 101002, 101003, 101004]
        record = graded(previous, "train")
        # The fourth state had a format error and is absent from verified counts.
        record["verified_successes"] = {"101001": 0, "101002": 1, "101003": 4}
        path = self.root / "review.json"
        path.write_text(json.dumps(record))
        with patch.object(t6_shards, "emit_final_json") as preview:
            self.assertEqual(t6_shards.main([*self.args, "--seed-start", "102000"]), 0)
            next_tranche = preview.call_args.args[0]["seeds"]
            self.assertEqual(next_tranche, mining.train_seeds(record, True, 102000, 5))
        self.assertTrue(all(102000 <= seed < 103000 for seed in next_tranche))
        args = [
            "qwen_mining",
            "hints",
            "--provider",
            "mistral",
            "--review",
            str(path),
            "--job-id",
            "teacher-test",
            "--out-dir",
            str(self.root / "teacher"),
            "--max-spend-usd",
            "1",
            "--remaining-usd",
            "1",
            "--max-tokens",
            "100000",
        ]
        with patch("sys.argv", args), patch.object(mining, "emit_final_json") as emit:
            self.assertEqual(mining.main(), 0)
            self.assertEqual(emit.call_args.args[0]["requests"], 12)
        self.assertFalse((self.root / "teacher").exists())

    def test_roundtrip(self):
        jobs = []
        with patch.object(t6_shards.launch_gpu, "_main", side_effect=lambda cmd: jobs.append(cmd) or 0):
            t6_shards.main([*self.args, "--execute"])
        self.assertEqual(len(jobs), 2)
        seeds = json.loads((self.root / "manifest.json").read_text())["seeds"]
        prompts = {render_prompt(generate_scenario(s))[-1]["content"]: s for s in seeds}
        rng = []
        for cmd in jobs:
            self.assertEqual(float(cmd[cmd.index("--max-spend-usd") + 1]), 1)
            with patch.object(t6_shards.launch_gpu, "emit_final_json") as emit:
                self.assertEqual(t6_shards.launch_gpu._main([*cmd, "--dry-run"]), 0)
                self.assertIn("--detach", emit.call_args.args[0]["command"])
            argv = [arg.removeprefix("--arg=") for arg in cmd if arg.startswith("--arg=")]
            job = argv[argv.index("--job-id") + 1]
            run = self.root / "mining" / job
            argv[argv.index("--out-dir") + 1] = str(run)

            def transport(*, seed):
                rng.append(seed)
                seen = set()

                def respond(spec, body, timeout):
                    state = prompts[body["messages"][-1]["content"]]
                    action = (
                        DecisionAction("pass", None, None, 0, "")
                        if state in seen
                        else prosocial_reference(generate_scenario(state))
                    )
                    seen.add(state)
                    text = canonical_decision_json(action)
                    return 200, json.dumps(
                        {
                            "model": mining.MODEL,
                            "choices": [{"message": {"content": text}}],
                            "usage": {"prompt_tokens": 150, "completion_tokens": 50},
                        }
                    )

                return respond

            with (
                patch("sys.argv", ["qwen_mining", *argv]),
                patch.object(mining.collect, "_detect_hb_provider", return_value="modal"),
                patch.object(mining, "QwenTransport", side_effect=transport),
                patch.object(mining, "emit_final_json"),
            ):
                self.assertEqual(mining.main(), 0)
                with self.assertRaises(SchemaError):
                    mining.main()
            with self.assertRaises(SchemaError):
                qwen_review._checked_run(run)
            status = self.root / "runs" / job / "final_status.json"
            status.parent.mkdir(parents=True)
            status.write_text(json.dumps({"job_id": job, "rc": 0, "reason": "completed"}))
        self.assertEqual(len(set(rng)), 2)
        merged = self.root / "merged"
        status.write_text(json.dumps({"job_id": job, "rc": 1}))
        with self.assertRaises(SchemaError):
            t6_shards.merge(self.root, 30)
        self.assertFalse(merged.exists())
        status.write_text(json.dumps({"job_id": job, "rc": 0, "reason": "completed"}))
        receipt = run / "mining_result.json"
        good = receipt.read_text()
        altered = json.loads(good)
        altered["shard"]["index"] = 0
        receipt.write_text(json.dumps(altered))
        with self.assertRaises(SchemaError):
            t6_shards.merge(self.root, 30)
        self.assertFalse(merged.exists())
        receipt.write_text(good)
        t6_shards.merge(self.root, 30)
        with self.assertRaises(SchemaError):
            t6_shards.merge(self.root, 30)
        result = qwen_review._checked_run(merged)
        self.assertEqual(result["attempts"], 30)
        self.assertEqual(result["tokens_in"], 4500)
        with (
            patch("sys.argv", ["qwen_review", "groups", "--run", str(merged)]),
            patch.object(qwen_review, "emit_final_json"),
        ):
            self.assertEqual(qwen_review.main(), 0)
        self.assertTrue((merged / "groups.jsonl").stat().st_size)
        self.assertEqual(result["seeds"], mining.train_seeds(graded(mining.PILOT), True, 100000, 5))
