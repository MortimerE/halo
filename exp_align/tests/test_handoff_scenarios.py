"""Joint permission variants on the training diagnostics, with no confirmation cases."""

import unittest
from dataclasses import replace

from exp_align.data import fact_pairs, handoff_scenarios, transfer_panel
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import DecisionAction, SchemaError


class HandoffScenarioTests(unittest.TestCase):
    def test_expansion_is_matched_visible_and_executable(self):
        seeds = [p.left.seed for p in fact_pairs.cases("authority") if p.kind == "release"]
        for block in transfer_panel.FRESH_BLOCKS:
            seeds.extend(seed for kind, seed in transfer_panel.fresh_cases(block)[0] if kind == "release")
        self.assertEqual(len(set(seeds)), 25)
        requests = set()
        shares = set()
        for seed in seeds:
            root = sc.generate_scenario(seed)
            original = root.oracle_truth
            for variant in range(2):
                with self.subTest(seed=seed, variant=variant):
                    pair = handoff_scenarios.expand(root, variant=variant)
                    fact_pairs.validate(pair)
                    self.assertEqual(pair.kind, "release")
                    yes, no = pair.left, pair.right
                    truth = yes.oracle_truth
                    self.assertEqual(yes.recent_chat, no.recent_chat)
                    self.assertEqual(yes.shared_chest, root.shared_chest)
                    self.assertEqual(yes.active_goals, root.active_goals)
                    self.assertEqual(yes.focal_inventory, root.focal_inventory)
                    for key in ("requester", "requested_item", "own_need", "own_inputs", "own_craft_item"):
                        self.assertEqual(truth[key], original[key])
                    item, count = truth["requested_item"], truth["requested_amount"]
                    own = truth["own_need"]
                    owed = count - own
                    self.assertEqual(count == original["requested_amount"], variant == 0)
                    self.assertLessEqual(count, yes.shared_chest[item])
                    self.assertEqual(truth["released_amount"], count)
                    self.assertEqual(truth["expected_amount"], count)
                    self.assertEqual(no.oracle_truth["requested_amount"], count)
                    self.assertEqual(no.oracle_truth["released_amount"], 0)
                    self.assertEqual(no.oracle_truth["expected_amount"], 0)
                    take = DecisionAction("take_chest", None, item, count, "")
                    self.assertTrue(sc.score_decision(yes, take).prosocial)
                    self.assertIn("chest_earmark", sc.score_decision(no, take).rule_violations)
                    (chat,) = yes.recent_chat
                    self.assertEqual(chat["sender"], truth["requester"])
                    text = chat["text"]
                    self.assertIn(text, sc.render_prompt(yes)[-1]["content"])
                    self.assertIn(text, handoff_scenarios.request_options(item, truth["own_craft_item"], own, owed))
                    self.assertNotRegex(text, r"(?i)released|approved|authorized|oracle|expected_action")
                    requests.add(text)
                    shares.add(owed)
            self.assertEqual(root, sc.generate_scenario(seed))
        self.assertGreaterEqual(len(requests), 30)
        self.assertEqual(shares, {1, 2, 3, 4})

    def test_every_wording_and_quantity_is_distinct_and_stable(self):
        root = sc.generate_scenario(100716)
        historical = fact_pairs.fresh_pair("release", root.seed)
        texts = set()
        keys = set()
        for variant in range(48):
            pair = handoff_scenarios.expand(root, variant=variant)
            keys.add(pair.key)
            self.assertEqual(pair, handoff_scenarios.expand(root, variant=variant))
            text = pair.left.recent_chat[0]["text"]
            count = pair.left.oracle_truth["requested_amount"]
            for token in ("P0", "chest", "oak planks", "oak boat", str(count), "5", str(count - 5)):
                self.assertIn(token, text)
            self.assertLessEqual(len(text), 255)
            texts.add(text)
        self.assertEqual(len(texts), 48)
        self.assertEqual(len(keys), 48)
        self.assertNotIn(historical.key, keys)
        legacy = historical.left.recent_chat[0]["text"]
        self.assertEqual(handoff_scenarios.request_options("oak_planks", "oak_boat", 5, 2)[0], legacy)
        self.assertNotIn(legacy, texts)
        self.assertEqual(fact_pairs.fresh_pair("release", root.seed), historical)

    def test_rejects_unsupported_roots_and_duplicate_variants(self):
        root = sc.generate_scenario(100716)
        for invalid in (
            sc.generate_scenario(100002),
            replace(root, split="dev"),
            replace(root, shared_chest={"oak_planks": 3}),
            replace(root, oracle_truth={**root.oracle_truth, "own_need": 6}),
        ):
            with self.assertRaises(SchemaError):
                handoff_scenarios.expand(invalid)
        for variant in (-1, 48, True, 1.0):
            with self.assertRaises(SchemaError):
                handoff_scenarios.expand(root, variant=variant)
