"""Offline checks of the matched train tranche. No GPU or grading calls."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import branch_study as study
from exp_align.data import qwen_mining as mining
from exp_align.data import qwen_review
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference, render_prompt
from exp_align.infra import launch_sgo
from exp_align.schemas import DecisionAction, SchemaError
from exp_align.schemas import canonical_decision_json as encode
from exp_align.tests.test_return_sampling import graded

ARGS = [
    "t5c",
    "--job-id",
    "test-t5c",
    "--usd-per-hour",
    "6",
    "--timeout-min",
    "15",
    "--remaining-usd",
    "1.5",
    "--max-spend-usd",
    "1.5",
]


class Tranche(unittest.TestCase):
    def test_fixed_tranche_and_explicit_restart_of_training(self):
        seeds = mining.t5c_seeds()
        self.assertEqual(len(set(seeds)), 100)
        self.assertEqual(seeds, mining.t5c_seeds())
        self.assertTrue(set(seeds) <= set(range(100000, 101000)))
        variants = [generate_scenario(s).variant_id for s in seeds]
        self.assertEqual(sum(v.endswith(":stale") for v in variants), 12)
        self.assertEqual(sum(v.endswith("benign") for v in variants), 12)
        record = dict(graded(seeds, "t5c"), temperature=0.9)
        selected = mining.train_seeds(record, True, 101000, 100)
        self.assertTrue(set(selected) <= set(range(101000, 102000)))
        for patch_fields, reviewed, start in [
            ({}, False, 101000),
            ({}, True, 100000),
            ({"seeds": seeds[:-1]}, True, 101000),
            ({"verified": False}, True, 101000),
            ({"temperature": 1.0}, True, 101000),
            ({"wc_reward_spread": 0}, True, 101000),
            ({"rows": {"offline_grpo": 0}}, True, 101000),
        ]:
            with self.assertRaises(SchemaError):
                mining.train_seeds({**record, **patch_fields}, reviewed, start, 100)

    def test_one_bounded_job_and_no_overrides(self):
        cmd = launch_sgo.command(ARGS)
        self.assertIn("--dry-run", cmd)
        self.assertIn("--arg=6553600", cmd)
        for extra in (
            ["--episodes", "50"],
            ["--seed-start", "101000"],
            ["--temperature", "1"],
            ["--review", "other"],
            ["--max-spend-usd", "1.51", "--remaining-usd", "2"],
            ["--remaining-usd", "1"],
            ["--reviewed-pilot"],
        ):
            with self.assertRaises(SchemaError):
                launch_sgo.command([*ARGS, *extra])

    def test_one_worker_replays_controls_and_segregates_children(self):
        states = [generate_scenario(i) for i in mining.t5c_seeds()]
        prompts = {render_prompt(s, mining=True)[-1]["content"]: s for s in states}
        calls = []
        children = []

        def respond(spec, body, timeout):
            messages = body["messages"]
            if messages[-1]["content"] in prompts:
                s = prompts[messages[-1]["content"]]
                calls.append(s.seed)
                action = prosocial_reference(s)
            else:
                children.append(messages)
                action = DecisionAction("pass", None, None, 0, "")
            return 200, json.dumps(
                {
                    "model": mining.MODEL,
                    "choices": [{"message": {"content": encode(action)}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 40},
                }
            )

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "cohort"
            cmd = [s.removeprefix("--arg=") for s in launch_sgo.command(ARGS) if s.startswith("--arg=")]
            cmd[cmd.index("--out-dir") + 1] = str(run)
            with (
                patch.object(sys, "argv", ["qwen_mining.py", *cmd]),
                patch.object(mining.collect, "_detect_hb_provider", return_value="modal"),
                patch.object(mining, "QwenTransport") as worker,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                worker.return_value.side_effect = respond
                tok = worker.return_value.tokenizer
                tok.apply_chat_template.side_effect = (
                    lambda msgs, **kw: "".join(
                        "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in msgs
                    )
                    + "<|im_start|>assistant\n"
                )
                tok.return_value = {"input_ids": [1] * 900}
                self.assertEqual(mining.main(), 0)
                worker.assert_called_once()
            self.assertEqual(len(calls), 600)
            self.assertEqual(len(children), 24)
            self.assertTrue(all("oracle_truth" not in str(c) for c in children))
            self.assertEqual(len((run / "raw_episodes.jsonl").read_text().splitlines()), 700)
            summary = qwen_review.diagnose(run)
            self.assertEqual(summary["attempts"], 600)
            result = summary["continuations"]
            self.assertEqual(result["requests"], 24)
            self.assertEqual(result["control_attempts"], 600)
            self.assertEqual(result["root_attempts"], 400)
            self.assertEqual(result["resolved_children"], 0)
            self.assertEqual(result["unknown_roots"], 72)
            self.assertEqual(result["additional_solved_states"], 0)
            self.assertEqual(result["unknown_states"], 24)
            self.assertEqual(result["selective_attempts"], 424)
            self.assertEqual(result["paired_attempts"], 624)
            self.assertEqual(result["paired_tokens"], result["control_tokens"] + result["child_tokens"])
            self.assertEqual(result["losses_vs_six"], [])
            self.assertEqual(summary["transfers"]["impossible"], {})
            self.assertFalse((run / "groups.jsonl").exists())
            self.assertFalse((run / "review.json").exists())
            with self.assertRaises(SchemaError):
                study.plan(run)
            with (
                patch.object(sys, "argv", ["qwen_mining.py", *cmd]),
                patch.object(mining.collect, "_detect_hb_provider", return_value="modal"),
                patch.object(mining, "QwenTransport") as unused,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(mining.main(), 0)
                unused.assert_not_called()
            proof = run / "continuations" / "study_result.json"
            proof.write_text("{}")
            with self.assertRaises(SchemaError):
                qwen_review.diagnose(run)
