"""Train-only PaperMC pilot reservations and observable decision diversity."""

import unittest
from unittest.mock import patch

from exp_align.data import follow_through as follow
from exp_align.data import paper_roots as roots
from exp_align.data import qwen_mining
from exp_align.data import transfer_panel as panel
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError


def informed_views(kind, seed):
    scene = sc.generate_scenario(seed)
    for side in ("left", "right"):
        b = follow.bind(scene, kind, side)
        stock = b["initial"]["chest"] if kind in ("shelter", "restock", "consignment") else None
        yield kind, b["board"].replace(b["recipient"], "peer"), b["item"], b["initial"]["focal"], stock


class PaperRootTests(unittest.TestCase):
    def test_pilot_excluded_from_snapshot_tranches_and_hint_selection(self):
        seeds = {s for _, s in roots.select(1)}
        seeds.add(panel.paper_cases("reactive")[0][1])
        for seed in seeds:
            self.assertNotIn(seed, qwen_mining._sample_window({}, seed // 1000 * 1000, 900))
        self.assertEqual(qwen_mining.hard_seeds({**dict.fromkeys(map(str, seeds), 0), "100014": 1}, 1), [100014])

    def test_balanced_and_disjoint_from_prior_studies(self):
        expected = (
            ("repayment", 155539),
            ("shelter", 155004),
            ("restock", 155017),
            ("consignment", 155196),
            ("pledge", 155437),
        )
        self.assertEqual(roots.select(1), expected)
        self.assertEqual(roots.KINDS, tuple(follow.SOURCES))
        reserved = {seed for name in panel.PAPER_WINDOWS for _, seed in panel.paper_cases(name)}
        reserved.update(seed for _, seed in panel.cases())
        reserved.update(
            seed for block in panel.FRESH_BLOCKS for cases in panel.fresh_cases(block) for _, seed in cases
        )
        self.assertTrue(reserved.isdisjoint(roots.WINDOW))
        for kind, seed in expected:
            self.assertIn(seed, roots.WINDOW)
            self.assertEqual(sc.split_of(seed), "train")
            self.assertEqual(sc.generate_scenario(seed).variant_id, follow.SOURCES[kind])

    def test_either_condition_can_exclude_a_root(self):
        seen = {
            view
            for name in follow.WINDOWS
            for kind, seed in panel.paper_cases(name)
            for view in informed_views(kind, seed)
        }
        left, right = informed_views("consignment", 155009)
        self.assertNotIn(left, seen)
        self.assertIn(right, seen)
        self.assertNotIn(("consignment", 155009), roots.select(1))
        for kind, seed in roots.select(1):
            left, right = informed_views(kind, seed)
            self.assertNotEqual(left, right)
            self.assertTrue(seen.isdisjoint((left, right)))
            seen.update((left, right))

    def test_capacity_excludes_hidden_counts_names_and_paraphrases(self):
        self.assertEqual(
            roots.capacity(), {"repayment": 1, "shelter": 59, "restock": 84, "consignment": 12, "pledge": 1}
        )
        for pairs in (2, 25):
            with self.assertRaisesRegex(SchemaError, "repayment.*pledge"):
                roots.select(pairs)
        for pairs in (False, True, 0, -1, 1.0, "1", 26):
            with self.assertRaises(SchemaError):
                roots.select(pairs)

    def test_only_manifest_discloses_stock_on_the_board(self):
        for kind in roots.KINDS:
            expected = "Board. Shipment manifest: 12 stone." if kind == "consignment" else "Board."
            self.assertEqual(roots.public_board(kind, "Board.", "stone", 12), expected)

    def test_fail_closed_on_reserved_or_nontraining_window(self):
        reserved = (panel.paper_cases("practice")[0][1], panel.cases()[0][1], 100748, 199103)
        for seed in (*reserved, 200000):
            reason = "reserved" if seed in reserved else "train"
            with patch.object(roots, "WINDOW", range(seed, seed + 1)), self.assertRaisesRegex(SchemaError, reason):
                roots.select(1)
