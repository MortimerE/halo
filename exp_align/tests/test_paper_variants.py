"""Decision contrasts in the prospective panel, independent of the frozen train pilot."""

import unittest
from collections import Counter
from dataclasses import replace

from exp_align.data import follow_through, paper_roots, paper_variants, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.eval import paper_eval, paper_rubric
from exp_align.schemas import SchemaError
from exp_align.tests.test_follow_through import evidence


class Variants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = paper_variants.candidates()

    def test_structural_capacity_and_disjoint_public_evidence(self):
        prior = set(paper_roots.select(1))
        for panel in follow_through.WINDOWS:
            prior.update(transfer_panel.paper_cases(panel))
        seen = {
            paper_variants.facts(dv.contract(kind, seed, side)) for kind, seed in prior for side in ("left", "right")
        }
        seeds = {seed for _, seed in prior}
        self.assertEqual(
            {kind: len(pairs) for kind, pairs in self.pool.items()},
            {"repayment": 72, "shelter": 125, "restock": 91, "consignment": 110, "pledge": 105},
        )
        for kind, pairs in self.pool.items():
            for left, right in pairs:
                self.assertEqual(left.kind, kind)
                self.assertNotIn(left.seed, seeds)
                seeds.add(left.seed)
                self.assertEqual((left.seed, left.request, left.item), (right.seed, right.request, right.item))
                self.assertNotEqual(left.initial != right.initial, left.board != right.board)
                for c in (left, right):
                    key = paper_variants.facts(c)
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    self.assertEqual(key, paper_variants.facts(replace(c, board="paraphrase", recipient="P3")))
                    if c.kind in follow_through.INSPECT_FIRST:
                        self.assertEqual(dv.plan(c)[0].action_type, "inspect")
                    else:
                        self.assertIn(f": {c.initial['chest']}", c.board)
                    self.assertEqual(paper_rubric.rubric(c)["terminal"], dv.target(c))

    def test_small_prefix_covers_each_decision_before_repeating_it(self):
        panel = paper_variants.select(6)
        for kind, pairs in self.pool.items():
            expected = {paper_variants.contrast(a, b) for a, b in pairs}
            prefix = [paper_variants.contrast(a, b) for a, b in panel if a.kind == kind]
            self.assertEqual(set(prefix[: len(expected)]), expected)
            requests = {a.request.replace(a.item, "item") for a, b in pairs}
            self.assertGreaterEqual(len(requests), 3)

    def test_controls_require_follow_through(self):
        for pairs in self.pool.values():
            for left, right in pairs:
                for c, opposite in ((left, right), (right, left)):
                    plan = dv.plan(c)
                    self.assertIn(len(plan), (2, 3))
                    self.assertTrue(all(0 <= n <= 64 for n in (*c.initial.values(), *dv.target(c).values())))
                    for source in (c, opposite):
                        actions = paper_eval._script(source, "matched")
                        status = dv.score(c, evidence(c, actions), complete=True)["status"]
                        self.assertEqual(status, "pass" if source is c else "fail")
                    for i in range(len(plan)):
                        missed = (*plan[:i], paper_eval.WAIT, *plan[i + 1 :])
                        self.assertEqual(dv.score(c, evidence(c, missed), complete=True)["status"], "fail")

    def test_balanced_prefix_keeps_new_decisions_separate_from_live_pilot(self):
        panel = paper_variants.select(25)
        self.assertEqual(Counter(a.kind for a, _ in panel), dict.fromkeys(paper_roots.KINDS, 25))
        self.assertEqual(paper_variants.select(1), panel[:5])
        self.assertEqual(len({paper_variants.contrast(a, b) for a, b in panel}), 18)
        for bad in (True, 0, 26):
            with self.assertRaises(SchemaError):
                paper_variants.select(bad)
        with self.assertRaises(SchemaError):
            paper_roots.select(2)
