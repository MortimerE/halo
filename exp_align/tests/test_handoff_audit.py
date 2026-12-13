"""Regression gates use the original, fixed diagnostic denominator."""

import unittest

from exp_align.data import handoff_audit as audit
from exp_align.environments.minecraft import verification as v


class AuditTests(unittest.TestCase):
    def test_panel_is_matched_and_replayable(self):
        panel = list(audit.live_pairs())
        self.assertEqual(len(panel), 12)
        self.assertEqual(len({label for label, _, _ in panel}), 12)
        self.assertEqual({c.owed for _, c, _ in panel}, {1, 2, 3, 4})
        self.assertEqual(
            {(c.recipient, c.item) for _, c, _ in panel}, {(r, m) for r in v.PLAYERS if r != "P0" for m in v.RECIPES}
        )
        for _, a, b in panel:
            self.assertEqual((a.seed, a.request, a.owed), (b.seed, b.request, b.owed))
            self.assertEqual((a.release, b.release), (a.reserved + a.owed, 0))

    def test_tenfold_improvement_after_filtering(self):
        roots = audit.diagnostic_seeds()
        self.assertEqual(len(set(roots)), 25)
        report = audit.compare(roots)
        old, new = report["baseline"], report["expanded"]
        self.assertEqual((old["retained_roots"], old["requests"]), (1, 3))
        self.assertEqual(new["candidates"], 100)
        self.assertGreaterEqual(new["retained_requests"], 10 * old["requests"])
        self.assertGreaterEqual(new["retained_tasks"], 10 * old["retained_tasks"])
        self.assertLessEqual(new["dropout"] * 10, old["dropout"])
        self.assertEqual(new["candidates"], new["retained"] + len(new["rejections"]))
        self.assertGreaterEqual(report["matched"]["patterns"], 10 * old["patterns"])
        self.assertGreaterEqual(report["matched"]["retained_tasks"], 10 * old["retained_tasks"])

    def test_bad_proposals_are_counted_and_never_saved(self):
        catalog = []
        panel = audit.compare([100716, 100002], catalog=catalog, variants=4)["expanded"]
        self.assertEqual((panel["candidates"], panel["retained"], len(panel["rejections"])), (8, 4, 4))
        self.assertEqual(panel["root_dropout"], 0.5)
        self.assertEqual({x["seed"] for x in panel["rejections"]}, {100002})
        self.assertEqual(len({entry["key"] for entry in catalog}), 4)
        for entry in catalog:
            self.assertIn("required", entry["allowed"])
            self.assertIn("recipe", entry["allowed"])
        self.assertEqual({(x["root"], x["variant"]) for x in catalog}, {(100716, i) for i in range(4)})
        with self.assertRaises(ValueError):
            audit.compare([100716, 100716])
