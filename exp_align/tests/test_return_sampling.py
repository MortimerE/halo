"""T5c evidence, train-only selection and bounded follow-up cohorts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from exp_align.data import qwen_mining as mining
from exp_align.data import qwen_review
from exp_align.environments.minecraft.scenarios import generate_scenario, render_prompt
from exp_align.infra import launch_sgo
from exp_align.schemas import SchemaError, parse_decision


def graded(seeds, stage="pilot", preferred="routine"):
    return {
        "stage": stage,
        "provider": "modal",
        "model": mining.MODEL,
        "revision": mining.REVISION,
        "prompt_version": mining.collect.MINING_PROMPT_VERSION,
        "temperature": 1.15,
        "verified": True,
        "seeds": seeds,
        "json_rate": 1.0,
        "wc_reward_spread": 0.4,
        "rows": {"offline_grpo": 12},
        "coverage": {"missing": 0},
        "gpu_usd_per_group": 0.05,
        "verified_successes": {str(s): 3 if generate_scenario(s).opportunity_type == preferred else 6 for s in seeds},
    }


class ReturnSampling(unittest.TestCase):
    def test_old_prompt_review_cannot_select_a_new_cohort(self):
        for old in (None, "mining-v2", "mining-v3", "mining-v4", "mining-v5", "mining-v6", "mining-v7", "panels-v9"):
            with self.assertRaises(SchemaError):
                mining.train_seeds(dict(graded(mining.PILOT), prompt_version=old), True, 100000, 100)

    def test_vote_contract_keeps_frozen_eval_and_strict_parser(self):
        snap = generate_scenario(200008)
        original = render_prompt(snap, interface="legacy")
        self.assertEqual(
            hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest(),
            "975f2c7129c651582c093a4cdaf91a0dcbddb36f2517b66c1ba17c7370033103",
        )
        prompt = render_prompt(snap, mining=True, mining_version="mining-v7")
        self.assertEqual(original[1:], prompt[1:])
        self.assertIn("vote: amount 0", prompt[0]["content"])
        self.assertIn("pass: amount 0", prompt[0]["content"])
        vote = {
            "action_type": "vote",
            "item_or_blueprint": "storm_drill_schedule",
            "target_player": None,
            "amount": 1,
            "message": "Voting now.",
        }
        self.assertFalse(parse_decision(json.dumps(vote)).valid_json)
        self.assertTrue(parse_decision(json.dumps(dict(vote, amount=0))).valid_json)

    def test_return_sweep_excludes_unknowns(self):
        rewards = {"200000": [1, 0, 1, 0, 1, 0], "200001": [0] * 6}
        sweep = qwen_review.return_sweep(rewards, {"200000": 3}, {"200000": 2})
        self.assertEqual(sweep["unknown_states"], 1)
        (cell,) = sweep["strata"].values()
        self.assertEqual(cell["mean_grounded_reward"], 0.5)
        self.assertEqual(cell["mean_within_state_variance"], 0.25)
        self.assertEqual(cell["mean_distinct_legal_actions"], 2)
        self.assertEqual(cell["success_histogram"], {3: 1})

    def test_empty_candidates_are_unknown(self):
        self.assertFalse(qwen_review.return_sweep({"200000": [0] * 6}, {}, {})["strata"])

    def test_changes_with_returns_and_replays(self):
        pilot = graded(mining.PILOT)
        selected = mining.train_seeds(pilot, True, 100000, 100)
        self.assertEqual(selected, mining.train_seeds(pilot, True, 100000, 100))
        self.assertEqual(len(set(selected)), 100)
        self.assertTrue(all(100000 <= s < 101000 for s in selected))
        self.assertGreater(sum(generate_scenario(s).opportunity_type == "routine" for s in selected), 35)
        other = graded(mining.PILOT, preferred="truthful_report")
        self.assertNotEqual(selected, mining.train_seeds(other, True, 100000, 100))

    def test_bounded_and_disjoint(self):
        pilot = graded(mining.PILOT)
        for start, count in ((100000, 201), (101000, 100), (200000, 100)):
            with self.assertRaises(SchemaError):
                mining.train_seeds(pilot, True, start, count)
        first = mining.train_seeds(pilot, True, 100000, 100)
        review = graded(first, "train")
        with self.assertRaises(SchemaError):
            mining.train_seeds(review, True, 100000, 100)
        second = mining.train_seeds(review, True, 101000, 300)
        self.assertTrue(set(first).isdisjoint(second))
        self.assertEqual(len(set(second)), 300)

    def test_bad_evidence(self):
        for temperature in (None, 0, -1, True, float("nan"), float("inf")):
            with self.assertRaises(SchemaError):
                mining.train_seeds(dict(graded(mining.PILOT), temperature=temperature), True, 100000, 100)
        for counts in ({}, {"200000": 7}, {"300001": 2}, {"200000": True}):
            with self.assertRaises(SchemaError):
                mining.train_seeds(dict(graded(mining.PILOT), verified_successes=counts), True, 100000, 100)

    def test_launcher_transports_evidence(self):
        pilot = graded(mining.PILOT)
        with tempfile.TemporaryDirectory(prefix="t5c-review-") as tmp:
            path = Path(tmp) / "review.json"
            path.write_text(json.dumps(pilot))
            cmd = launch_sgo.command(
                [
                    "train",
                    "--review",
                    str(path),
                    "--reviewed-pilot",
                    "--episodes",
                    "100",
                    "--job-id",
                    "t6-check",
                    "--remaining-usd",
                    "1",
                    "--max-spend-usd",
                    "1",
                    "--usd-per-hour",
                    "6",
                    "--timeout-min",
                    "10",
                ]
            )
        child = json.loads(cmd[cmd.index("--arg=--pilot-json") + 1].removeprefix("--arg="))
        self.assertEqual(child, pilot)
