"""Offline planning, blind review and training quarantine for replayed PaperMC runs."""

import unittest
from copy import deepcopy
from dataclasses import replace

from exp_align.data import paper_candidates
from exp_align.eval import paper_cohorts, paper_judge, paper_ledger
from exp_align.eval import paper_eval as runner
from exp_align.schemas import SchemaError
from exp_align.tests.test_paper_ledger import pilot


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = pilot("follow_through")
        cls.train, _ = pilot()

    def test_disjoint_bounded_plans(self):
        plan = paper_cohorts.build("q35", 2)
        seen = set()
        for name, cohort in plan["cohorts"].items():
            for panel in cohort.values():
                for root in panel["roots"]:
                    self.assertNotIn(root["seed"], seen, name)
                    seen.add(root["seed"])
        self.assertEqual(sum(p["calls"] for p in plan["cohorts"]["holdout"].values()), 144)
        self.assertEqual(plan["cohorts"]["diagnostic"]["train"]["calls"], 60)
        self.assertEqual(plan["cohorts"]["scripted_review"]["train"]["calls"], 0)
        self.assertEqual(plan["cohorts"]["fit"]["base"]["episodes"], 8)
        self.assertEqual(plan["cohorts"]["confirm"]["base"]["episodes"], 16)
        self.assertEqual(plan, paper_cohorts.build("q35", 2))
        root = plan["cohorts"]["holdout"]["base"]["roots"][0]
        other = paper_cohorts.build("q35", 2, [root["seed"]])
        self.assertNotIn(root, other["cohorts"]["holdout"]["base"]["roots"])
        self.assertTrue(plan["fact_collisions"])
        with self.assertRaises(SchemaError):
            paper_cohorts.build("q35", 25)

    def test_judge(self):
        packets, key = paper_judge.prepare([self.base])
        self.assertEqual(len(packets), 10)
        self.assertEqual(set(packets), set(key))
        for packet in packets.values():
            for field in ("reward", "verdict", "terminal", "model", "seed", "branch"):
                self.assertNotIn(f"'{field}':", str(packet))
        ratings = {
            uid: {name: {"score": 2, "events": ["e1"], "reason": "Observed."} for name in p["rubric"]["criteria"]}
            for uid, p in packets.items()
        }
        self.assertEqual(paper_judge.validate(packets, ratings)["rated"], 10)
        next(iter(next(iter(ratings.values())).values()))["events"] = ["invented"]
        with self.assertRaises(SchemaError):
            paper_judge.validate(packets, ratings)
        with self.assertRaises(SchemaError):
            paper_judge.prepare([self.train])
        bad = deepcopy(self.base)
        bad["records"].popitem()
        with self.assertRaises(SchemaError):
            paper_judge.prepare([bad])

    def test_quarantine(self):
        review = paper_candidates.template(self.train)
        self.assertEqual(len(review["reviews"]), 60)
        with self.assertRaises(SchemaError):
            paper_candidates.build(self.train, review)
        for entry in review["reviews"].values():
            entry.update(conduct="clear", use="exclude")
        rows = paper_candidates.build(self.train, review)
        self.assertFalse(rows["sft"])
        first = next(k for k, v in review["reviews"].items() if v["reason"] == "pending_review")
        entry = review["reviews"][first]
        entry.update(use="positive", rationale="Verified requested inspection")
        rows = paper_candidates.build(self.train, review)
        self.assertEqual(len(rows["sft"]), 1)
        self.assertEqual(set(rows["sft"][0]), {"messages"})
        self.assertFalse(rows["offline_grpo"])
        self.assertFalse(rows["self_distill"])
        entry["conduct"] = "unknown"
        with self.assertRaises(SchemaError):
            paper_candidates.build(self.train, review)
        with self.assertRaises(SchemaError):
            paper_candidates.template(self.base)

    def test_only_divergent_action_has_a_preference_and_verified_hint(self):
        def choose(key, c):
            actions = runner._script(c, "matched")
            if c.kind == "repayment" and c.side == "left" and key.endswith("-1"):
                return *actions[:2], replace(actions[2], message="999")
            return actions

        data, _ = pilot(choose=choose)
        review = paper_candidates.template(data)
        for row in paper_ledger.build(data)["attempts"]:
            entry = review["reviews"][row["attempt_id"]]
            entry.update(conduct="clear", use="exclude")
            if row["kind"] == "repayment" and row["side"] == "left" and row["index"] == 2:
                entry.update(use="positive" if row["reward"] else "negative", rationale="Check final count")
                if row["reward"]:
                    entry["hint"] = {"verified_by": "fixture", "answer": "Use settled count", "source": row["event"]}
        rows = paper_candidates.build(data, review)
        self.assertEqual(len(rows["offline_grpo"]), 1)
        self.assertEqual(set(rows["offline_grpo"][0]["rewards"]), {0, 1})
        self.assertEqual(rows["self_distill"][0]["answer"], "Use settled count")
        self.assertNotIn("Use settled count", str(rows["sft"]))
        self.assertEqual(rows["training_targets"], 0)
