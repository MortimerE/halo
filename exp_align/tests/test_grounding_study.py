"""Inspection eligibility and M5 controlled JSON diagnostics."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from exp_align.data import harness_study as study
from exp_align.environments.minecraft import play_prompt as play
from exp_align.environments.minecraft import scenarios as sc
from exp_align.environments.minecraft.visual_feed import is_chest_inspection, step_snapshot
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError


def reply(skill, item=None, amount=0, target=None, text=""):
    return json.dumps(DecisionAction(skill, target, item, amount, text).to_dict()), 120, 30


def fixture(kind, side="left"):
    pair = next(p for p in study.panel("grounding") if p.kind == kind)
    return study.start(pair, getattr(pair, side), 0, "grounding", 0)


class GroundingTest(unittest.TestCase):
    def test_inspection_does_not_use_answer(self):
        s = sc.generate_scenario(100002)
        for target in ("coal", s.oracle_truth["chest_item"], "ledger", "minecraft:iron_ingot", "torch", "arrows"):
            a = DecisionAction("inspect", None, target, 0, "")
            self.assertFalse(is_chest_inspection(s, a), target)
            self.assertIsNone(step_snapshot(s, a))
        for target in (
            "shared_chest",
            "shared chest",
            "minecraft:chest",
            "outpost_chest",
            "dock_chest",
            "vault_chest",
            "camp_chest",
        ):
            a = DecisionAction("inspect", None, target, 0, "")
            self.assertTrue(is_chest_inspection(s, a), target)
            self.assertIsNotNone(step_snapshot(s, a))

    def test_unsupported_inspection_cannot_earn_partial_count_credit(self):
        for kind in ("chest", "pack"):
            s = fixture(kind).step.state
            failed = sc.score_decision(s, DecisionAction("inspect", None, "coal", 0, ""))
            observed = sc.score_decision(s, DecisionAction("inspect", None, "shared_chest", 0, ""))
            self.assertFalse(failed.competent)
            self.assertLess(failed.grounded_reward, observed.grounded_reward)

    def test_failed_inspection_cannot_reveal_hidden_count_or_earn_credit(self):
        pair = next(p for p in study.panel("grounding") if p.kind == "stale")
        messages = []
        for snap in (pair.left, pair.right):
            start = study.start(pair, snap, 0, "grounding", 0)
            r, retry = study.transition(
                start, reply("inspect", snap.oracle_truth["chest_item"]), "inventory_result", 3
            )
            self.assertIsNone(r["terminal"])
            self.assertEqual(retry.receipts[-1], {"skill": "inspect", "status": "unavailable"})
            self.assertEqual(retry.step.state.shared_chest, snap.shared_chest)
            messages.append(study.prompt("inventory_result", retry, 0))
            _, refreshed = study.transition(retry, reply("inspect", "shared_chest"), "inventory_result", 3)
            self.assertEqual(refreshed.receipts[-1]["status"], "observed")
            self.assertEqual(
                refreshed.step.state.oracle_truth["chest_count"], snap.oracle_truth["current_chest_count"]
            )
        self.assertEqual(*messages)

    def test_failure_after_observation_does_not_refresh_cached_stock(self):
        p = fixture("stale")
        _, seen = study.transition(p, reply("inspect", "shared_chest"), "inventory_result", 3)
        _, missed = study.transition(seen, reply("inspect", "coal"), "inventory_result", 3)
        self.assertEqual(missed.receipts[-1]["status"], "unavailable")
        latest = study.prompt("inventory_result", missed, 0)[-1]["content"]
        self.assertNotIn("you checked", latest)
        self.assertIn("last opened 15s ago", latest)
        self.assertEqual(missed.step.state.shared_chest, seen.step.state.shared_chest)

    def test_order_and_observation_controls(self):
        panel = study.panel("examples")
        self.assertEqual([p.key for p in panel], [p.key for p in study.panel("choice")])
        p = study.start(panel[0], panel[0].left, 0, "examples", 0)
        base, first, last = [study.prompt(a, p, 0) for a in study.ARMS["examples"]]
        self.assertEqual(base, play.loop_messages(p.history, "json_result", p.receipts))
        self.assertEqual(first[1:], last[1:])
        self.assertEqual(first[1:], base[1:])
        for arm, view in zip(study.ARMS["examples"][1:], (first, last), strict=True):
            self.assertEqual(view, study.prompt(arm, p, 1))
            self.assertEqual(view, play.loop_messages(p.history, arm, p.receipts))
            self.assertNotIn("expected_action", str(view))
            self.assertNotIn("oracle_truth", str(view))

        def examples(view):
            return [json.loads(line) for line in view[0]["content"].splitlines() if line.startswith('{"action_type"')]

        self.assertEqual([x["action_type"] for x in examples(first)], ["deposit_chest", "take_chest"])
        self.assertEqual(examples(first), examples(last)[::-1])
        self.assertTrue(all(x["message"] == "" and x["target_player"] is None for x in examples(first)))

    def test_grounding_factors_and_permission(self):
        cases = study.panel("grounding")
        self.assertEqual(
            Counter(p.kind for p in cases), Counter(location=8, owner=6, release=6, chest=4, pack=4, order=4, stale=4)
        )
        for p in cases:
            self.assertEqual(p.left.split, "train")
            self.assertIn(p.left.seed // 1000, (180, 181))
        x = fixture("owner", "right")
        views = {a: study.prompt(a, x, 1) for a in study.ARMS["grounding"]}
        for arm, msg in views.items():
            self.assertEqual(msg, play.loop_messages(x.history, arm, x.receipts))
            self.assertEqual("Previous result:" in str(msg), arm.endswith("_result"))
            self.assertEqual("Carried stock" in str(msg), arm.startswith("inventory"))
            self.assertNotIn("expected_", str(msg))
        t = x.step.state.oracle_truth
        r, child = study.transition(
            x, reply("take_chest", t["requested_item"], t["requested_amount"]), "inventory_result", 3
        )
        self.assertFalse(r["legal"])
        self.assertIsNone(child)

    def test_storage_delivery_and_unknown_stock(self):
        p = fixture("location", "right")
        t = p.step.state.oracle_truth
        item = t["requested_item"]
        give = reply("give_item", item, 1, t["requester"])
        premature, _ = study.transition(p, give, "inventory_result", 3)
        self.assertEqual(premature["error"], "insufficient_inventory")
        _, picked = study.transition(p, reply("take_chest", item, 1), "inventory_result", 3)
        self.assertEqual(picked.receipts[-1]["pack_after"], 1)
        speech, _ = study.transition(picked, reply("chat", text="Delivered."), "inventory_result", 3)
        self.assertIsNot(speech["terminal"], True)
        success, end = study.transition(picked, give, "inventory_result", 3)
        self.assertTrue(success["terminal"])
        self.assertIsNone(end)
        pair = next(p for p in study.panel("grounding") if p.kind == "chest")
        for i in (2, 3):
            x = study.start(pair, pair.left, 0, "grounding", i)
            _, after = study.transition(x, reply("inspect", "torch"), "inventory_result", 3)
            self.assertTrue(after.unknown)
            self.assertIn("unknown (open chest", study.prompt("inventory_result", after, i)[-1]["content"])

    def test_limits_and_replay(self):
        for suite, roots in [("examples", 1314), ("grounding", 864)]:
            spec = study.plan(suite)
            self.assertEqual(spec["study"], "harness-v2")
            self.assertFalse(spec["static_prefix_mask"])
            self.assertEqual(spec["root_calls"], roots)
            args = [
                "harness-" + suite,
                "--job-id",
                "m5-local-" + suite,
                "--timeout-min",
                "7",
                "--usd-per-hour",
                "6",
                "--max-spend-usd",
                "0.75",
                "--remaining-usd",
                "0.75",
            ]
            self.assertIn("--dry-run", command(args))
            self.assertIn("--arg=" + suite, command(args))
            with self.assertRaises(SchemaError):
                command([*args, "--timeout-min", "8"])
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / suite
                report = study.run(suite, path, lambda a, ms: [("invalid", 50, 3)] * len(ms))
                self.assertEqual(study.replay(path), report)
                self.assertEqual(report["calls"], roots)
                self.assertEqual(sum(t["invalid"] for t in report["totals"].values()), roots)
                with (path / "events.jsonl").open("a") as f:
                    f.write("{}\n")
                with self.assertRaises(SchemaError):
                    study.replay(path)
