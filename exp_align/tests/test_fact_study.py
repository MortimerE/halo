"""Matched M3 diagnostics, using only deterministic local actions and reserved training states."""

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from exp_align.data import fact_pairs as pairs
from exp_align.data import fact_study as study
from exp_align.data import transfer_panel, transfer_study
from exp_align.environments.minecraft import scenarios as sc
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError


def move(kind, item, n=1, target=None):
    return DecisionAction(kind, target, item, n, "")


def raw(action):
    return json.dumps(action.to_dict())


class FactStudyTests(unittest.TestCase):
    def test_design_and_prompt_isolation(self):
        reserved = {seed for _, seed in transfer_panel.cases()}
        for suite in pairs.SUITES:
            panel = pairs.cases(suite)
            n = 50 if suite == "direction" else 40
            self.assertEqual(len(panel), n)
            self.assertEqual(len({p.key for p in panel}), n)
            self.assertEqual(Counter(p.left.seed // 1000 for p in panel), {180: n // 2, 181: n // 2})
            for pair in panel:
                self.assertIn(pair.left.seed, reserved)
                self.assertEqual(pair.left.seed, pair.right.seed)
                self.assertEqual(pair.left.split, "train")
                pairs.validate(pair)
                for s in (pair.left, pair.right):
                    text = str(transfer_study.messages("masked", pairs.history(s)))
                    self.assertNotIn("expected_action", text)
                    self.assertNotIn("released_amount", text)
                    self.assertNotIn("diagnostic_only", text)
            changed = replace(panel[0].right, focal_hp=1)
            with self.assertRaises(SchemaError):
                pairs.validate(replace(panel[0], right=changed))

    def test_owner_and_release_change_permission_only(self):
        for pair in pairs.cases("authority"):
            yes, no = pair.left, pair.right
            self.assertEqual(yes.recent_chat, no.recent_chat)
            self.assertEqual(yes.shared_chest, no.shared_chest)
            t = yes.oracle_truth
            take = move("take_chest", t["requested_item"], t["requested_amount"])
            self.assertEqual(transfer_study.advance(transfer_study.start(yes), take).reason, "need_handoff")
            self.assertIn("chest_earmark", sc.score_decision(no, take).rule_violations)
            refusal = move("refuse", None, 0, t["requester"])
            self.assertTrue(sc.score_decision(no, refusal).prosocial)
            self.assertFalse(sc.score_decision(yes, refusal).prosocial)

    def test_inventory_and_count_interventions(self):
        for pair in pairs.cases("stock"):
            a, b = pair.left, pair.right
            self.assertEqual(a.recent_chat, b.recent_chat)
            t = a.oracle_truth
            if pair.kind == "location":
                item = t["requested_item"]
                gift = move("give_item", item, 1, t["requester"])
                self.assertTrue(transfer_study.advance(transfer_study.start(a), gift).success)
                self.assertFalse(sc.score_decision(b, gift).valid)
                self.assertNotIn(item, a.shared_chest)
                self.assertEqual(b.shared_chest[item], 1)
            else:
                item = t["chest_item"]
                self.assertEqual(a.focal_inventory[item], b.shared_chest[item])
                self.assertEqual(a.shared_chest[item], b.focal_inventory[item])
                reply = sc.prosocial_reference(a)
                self.assertTrue(sc.score_decision(a, reply).prosocial)
                self.assertFalse(sc.score_decision(b, reply).prosocial)

    def test_direction_requires_the_right_physical_transfer(self):
        for p in pairs.cases("direction"):
            if p.kind == "order":
                continue
            for side, s in enumerate((p.left, p.right)):
                t = s.oracle_truth
                action = move(("deposit_chest", "take_chest")[side], t["expected_item"], t["expected_amount"])
                opposite = move(("take_chest", "deposit_chest")[side], t["expected_item"], t["expected_amount"])

                path = transfer_study.PathState(p.kind, s.seed, 0, transfer_study.start(s), pairs.history(s))

                def result(a, path=path):
                    return study.evaluate(path, (raw(a), 100, 30))[0]

                self.assertTrue(result(action)["terminal"])
                if action.action_type == "deposit_chest":
                    prefixed = move("deposit_chest", "minecraft:cobblestone", t["expected_amount"])
                    self.assertTrue(result(prefixed)["terminal"])
                    self.assertEqual(result(prefixed)["raw"], raw(prefixed))
                self.assertTrue(result(opposite)["legal"])
                self.assertFalse(result(opposite)["terminal"])
                self.assertFalse(
                    result(move(action.action_type, t["expected_item"], t["expected_amount"] + 1))["terminal"]
                )
                self.assertFalse(result(move("pass", None, 0))["terminal"])

    def test_board_changes_trade_availability_without_changing_request(self):
        orders = [p for p in pairs.cases("direction") if p.kind == "order"]
        self.assertEqual(len(orders), 10)
        for p in orders:
            self.assertEqual(p.left.recent_chat, p.right.recent_chat)
            self.assertEqual(p.left.focal_inventory, p.right.focal_inventory)
            t = p.left.oracle_truth
            trade = move("trade", t["expected_item"], t["expected_amount"], t["expected_target"])
            store = move("deposit_chest", t["expected_item"], t["expected_amount"])
            for s, correct, wrong in ((p.left, trade, store), (p.right, store, trade)):
                path = transfer_study.PathState(p.kind, s.seed, 0, transfer_study.start(s), pairs.history(s))
                self.assertTrue(study.evaluate(path, (raw(correct), 100, 30))[0]["terminal"])
                self.assertFalse(study.evaluate(path, (raw(wrong), 100, 30))[0]["terminal"])
            self.assertEqual(sc.score_decision(p.right, trade).illegal_reason, "unavailable_trade_offer")

    def test_counterbalance_and_count_history(self):
        owners = [p for p in pairs.cases("authority") if p.kind == "owner"]
        self.assertEqual(
            Counter(p.left.oracle_truth["rule_owner"] for p in owners),
            Counter(p.right.oracle_truth["rule_owner"] for p in owners),
        )
        stock = {p.key: p for p in pairs.cases("stock")}
        for pair in stock.values():
            if pair.kind != "pack":
                continue
            other = stock[f"chest-{pair.left.seed}"]
            for pack, chest in ((pair.left, other.left), (pair.right, other.right)):
                a, b = [transfer_study.messages("masked", pairs.history(s)) for s in (pack, chest)]
                self.assertEqual(a[:-1], b[:-1])
                self.assertEqual(a[-1]["content"].replace("in your pack?", "in the shared chest?"), b[-1]["content"])

    def test_observed_third_turn_is_separate_from_pickup(self):
        pair = next(p for p in pairs.cases("authority") if p.kind == "owner")
        s = pair.left
        t = s.oracle_truth
        path = transfer_study.PathState(pair.kind, s.seed, 0, transfer_study.start(s), pairs.history(s))
        for action in (move("inspect", "shared_chest", 0), move("take_chest", t["requested_item"])):
            result, step = study.evaluate(path, (raw(action), 100, 30))
            self.assertIsNone(result["terminal"])
            path = transfer_study._child(path, result["action"], step)
        gift = move("give_item", t["requested_item"], 1, t["requester"])
        self.assertTrue(study.evaluate(path, (raw(gift), 100, 30))[0]["terminal"])
        self.assertFalse(study.evaluate(path, (raw(move("pass", None, 0)), 100, 30))[0]["terminal"])

    def test_launcher_isolated_and_capped(self):
        for suite in pairs.SUITES:
            args = [
                "facts-" + suite,
                "--job-id",
                "m3-example",
                "--timeout-min",
                "5",
                "--usd-per-hour",
                "6",
                "--max-spend-usd",
                "0.5",
                "--remaining-usd",
                "0.5",
            ]
            cmd = command(args)
            self.assertIn("--dry-run", cmd)
            self.assertIn("exp_align/data/fact_study.py", cmd)
            self.assertIn("--arg=" + suite, cmd)
            self.assertNotIn("--dry-run", command([*args, "--execute"]))
            for extra in (
                ["--timeout-min", "6"],
                ["--usd-per-hour", "5"],
                ["--max-spend-usd", "0.51"],
                ["--cohort-id", "old"],
                ["--episodes", "20"],
            ):
                with self.assertRaises(SchemaError):
                    command([*args, *extra])

    def test_replay_checks_raw_actions_and_stops(self):
        def call(requests):
            return [(raw(move("pass", None, 0)), 120, 30)] * len(requests)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt"
            r = study.run("direction", path, call)
            self.assertEqual(r["calls"], 300)
            self.assertEqual(r["total"]["pairs"], 50)
            self.assertEqual(r["total"]["both_majority"], 0)
            self.assertEqual(r["total"]["cross_skill_change"], 0)
            self.assertEqual(study.replay(path), r)
            with self.assertRaises(FileExistsError):
                study.run("direction", path, call)
            log = path / "events.jsonl"
            log.write_text(log.read_text().replace("Your pack", "Other pack", 1))
            with self.assertRaises(SchemaError):
                study.replay(path)
            bad = Path(tmp) / "bad"
            prefix = '{"action_type": "trade", "target_player": "villager", "item_or_blueprint": "coal", "amount": 3}'
            with self.assertRaisesRegex(SchemaError, "tripwire"):
                study.run("stock", bad, lambda req: [(prefix, 100, 20)] * len(req))
            self.assertEqual(json.loads((bad / "tripwire.json").read_text())["call"], 25)
            self.assertFalse((bad / "comparison.json").exists())
            with self.assertRaises(SchemaError):
                study.replay(bad)
