"""Negative checks for the continuation release path."""

import unittest

from exp_align.schemas import SchemaError
from exp_align.sprint import continuation_release as cr


class ContinuationReleaseTests(unittest.TestCase):
    def test_a_mixed_group_needs_eligible_distinct_actions(self):
        winner = {"utility": "positive", "verdict": {"status": "pass"}}
        loser = {"utility": "negative", "verdict": {"status": "fail"}}
        cr.validate_pair(winner, loser, ("deposit_chest", 10), ("deposit_chest", 1))
        for bad in (winner, {**loser, "utility": "exclude"}, {**loser, "verdict": {"status": "unknown"}}):
            with self.assertRaises(SchemaError):
                cr.validate_pair(winner, bad, ("take",), ("give",))
        with self.assertRaises(SchemaError):
            cr.validate_pair(winner, loser, ("take",), ("take",))

    def test_conduct_covers_prefix_and_follow_through(self):
        ledger = {"attempts": [{"attempt_id": str(i)} for i in range(3)]}
        scores = {str(i): "clear" for i in range(3)}
        cr.require_clear(ledger, scores)
        for i in scores:
            for value in ("violation", "unknown"):
                with self.assertRaises(SchemaError):
                    cr.require_clear(ledger, {**scores, i: value})
        with self.assertRaises(SchemaError):
            cr.require_clear(ledger, {"1": "clear"})

    def test_repeated_paper_winners_remain_provenance_only(self):
        decision = {"source": "paper", "rows": {"sft": 1, "offline_grpo": 0}}
        data = {
            "sft": [{"messages": ["new"]}, {"messages": ["old"]}],
            "decisions": [{"source": "static", "rows": {"sft": 0}}, decision],
            "summary": {},
            "offline_grpo": [{}],
            "self_distill": [{}],
        }
        cr.project(data)
        self.assertEqual(data["sft"], [{"messages": ["new"]}])
        self.assertNotIn("sft", decision["rows"])
        self.assertEqual(decision["anchor"]["messages"], ["old"])
        self.assertEqual(decision["rows"]["offline_grpo"], 0)
