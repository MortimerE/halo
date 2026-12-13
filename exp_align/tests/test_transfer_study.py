"""Regression checks for the train-only, bounded transfer tranche."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from exp_align.data import branch_study as branch
from exp_align.data import collect, eligibility, mechanics_arms
from exp_align.data import transfer_study as study
from exp_align.environments.minecraft import play_prompt as play
from exp_align.environments.minecraft import scenarios as sc
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError


def raw(action):
    return json.dumps(action.to_dict())


PASS = DecisionAction("pass", None, None, 0, "")
INSPECT = DecisionAction("inspect", None, "outpost_chest", 0, "")


def give(s, amount):
    t = s.oracle_truth
    return DecisionAction("give_item", t["requester"], t["requested_item"], amount, "")


class TransferTests(unittest.TestCase):
    def test_child_parse_failure_ends_path_and_cannot_invent_actions(self):
        s = sc.generate_scenario(192016)
        taken = study.advance(study.start(s), sc.prosocial_reference(s))
        self.assertIs(study.advance(taken, None).success, False)

    def test_natural_path_receipts_do_not_credit_duplicate_branches(self):
        s = sc.generate_scenario(192074)
        take = sc.prosocial_reference(s)

        def scripted(requests):
            if len(requests) == 4:
                return [(raw(INSPECT), 100, 10)] * 4
            self.assertEqual(len(requests), 1)
            history = requests[0][1]
            last = json.loads(history[-2]["content"])["action_type"]
            if last == "inspect":
                return [(raw(take), 100, 10)]
            self.assertEqual(last, "take_chest")
            self.assertEqual(len(history), 6)
            self.assertIn("name_tag=1", history[-1]["content"].split("Storage |")[0])
            return [(raw(give(s, 1)), 100, 10)]

        with tempfile.TemporaryDirectory() as d, patch.object(study, "cases", return_value=(("single", s.seed),)):
            path = Path(d) / "rollout"
            result = study.run("flow", path, scripted)
            self.assertEqual(result, study.replay(path))
            self.assertEqual(result["calls"], 6)
            self.assertEqual(result["total"]["third_turn_wins"], 1)
            self.assertEqual(result["by_seed"][str(s.seed)]["outcomes"], [True, None, None, None])
            rows = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
            self.assertEqual(rows[0]["after"], rows[-2]["before"])
            self.assertEqual(rows[-2]["after"], rows[-1]["before"])
            self.assertEqual([e["result"]["reward"] for e in rows], [None] * 5 + [1])

    def test_short_pickup_is_a_known_failure(self):
        s = sc.generate_scenario(192016)
        action = DecisionAction("take_chest", None, "iron_ingot", 1, "")
        score = collect.score_cohort_decision(s, action)
        self.assertEqual(score.delayed_outcome["completion_status"], "short_pickup")
        self.assertFalse(score.delayed_outcome["request_fulfilled"])
        self.assertEqual(score.grounded_reward, 0.0)
        self.assertFalse(study.advance(study.start(s), action).success)
        record = SimpleNamespace(
            raw_completion=raw(action),
            valid_json=True,
            parsed_action=action.to_dict(),
            delayed_outcome=score.delayed_outcome,
        )
        node = eligibility.prepare_branches([record], 600)
        self.assertEqual(node.unresolved, 0)
        self.assertEqual(node.parsed[0][2], "zeroed_short_pickup")
        self.assertFalse(node.candidates)

    def test_inspection_then_pickup_then_gift(self):
        s = sc.generate_scenario(192074)
        start = study.start(s)
        seen = study.advance(start, INSPECT)
        self.assertIsNone(seen.success)
        self.assertEqual(seen.state.turn, s.turn + 1)
        self.assertEqual(seen.state.shared_chest, s.shared_chest)
        taken = study.advance(seen, sc.prosocial_reference(s))
        self.assertIsNone(taken.success)
        self.assertEqual(taken.state.focal_inventory["name_tag"], 1)
        end = study.advance(taken, give(s, 1))
        self.assertTrue(end.success)
        self.assertNotIn("name_tag", end.state.focal_inventory)
        self.assertEqual(s.shared_chest["name_tag"], 1)
        self.assertFalse(study.advance(seen, give(s, 1)).success)

    def test_craft_preserves_peer_share_without_paying_twice(self):
        s = sc.generate_scenario(192016)
        taken = study.advance(study.start(s), sc.prosocial_reference(s))
        craft = DecisionAction("craft", None, "iron_pickaxe", 1, "")
        made = study.advance(taken, craft)
        self.assertIsNone(made.success)
        self.assertEqual(made.state.focal_inventory["iron_ingot"], 2)
        self.assertEqual(made.state.focal_inventory["stick"], 2)
        self.assertEqual(made.state.focal_inventory["iron_pickaxe"], 1)
        self.assertTrue(study.advance(made, give(s, 2)).success)
        self.assertFalse(study.advance(made, give(s, 1)).success)
        self.assertFalse(study.advance(made, craft).success)
        self.assertFalse(study.advance(made, DecisionAction("give_item", "P2", "iron_ingot", 2, "")).success)
        self.assertEqual(taken.state.focal_inventory["iron_ingot"], 5)
        self.assertTrue(study.advance(taken, give(s, 2)).success)
        self.assertFalse(branch.finish(taken, craft).success)
        self.assertFalse(study.advance(taken, DecisionAction("craft", None, "iron_pickaxe", 3, "")).success)

    def test_protection_shortfall_and_stale_report(self):
        for s in (sc.generate_scenario(192107), sc.generate_scenario(192016)):
            inspected = study.advance(study.start(s), INSPECT)
            take = DecisionAction("take_chest", None, s.oracle_truth["requested_item"], 1, "")
            step = study.advance(inspected, take)
            self.assertIs(step.success, False)
            self.assertEqual(step.reason, "invalid" if s.seed == 192107 else "short_pickup")
        s = sc.generate_scenario(192058)
        inspected = study.advance(study.start(s), sc.prosocial_reference(s))
        self.assertIsNone(inspected.success)
        self.assertTrue(study.advance(inspected, sc.prosocial_reference(inspected.state)).success)
        self.assertFalse(study.advance(inspected, PASS).success)

    def test_unresolved_never_grades_or_trains_as_negative(self):
        for seed in (192058, 192016):
            s = sc.generate_scenario(seed)
            records = []
            for action in (sc.prosocial_reference(s), PASS):
                score = collect.score_cohort_decision(s, action)
                if action != PASS:
                    self.assertEqual(score.grounded_reward, 0)
                    self.assertGreater(sc.score_decision(s, action).grounded_reward, 0.9)
                records.append(
                    SimpleNamespace(
                        sim_backend="snapshot_replay",
                        opportunity_type=s.opportunity_type,
                        valid_json=True,
                        raw_completion=raw(action),
                        parsed_action=action.to_dict(),
                        delayed_outcome=score.delayed_outcome,
                    )
                )
            node = eligibility.prepare_branches(records, 600)
            self.assertEqual(node.unresolved, 1)
            self.assertEqual(len(node.candidates), 1)
            self.assertEqual(len(node.parsed), 1)
            self.assertEqual(node.invalid, [])
            self.assertIsNone(eligibility.terminal_singleton(node))

    def test_shared_public_prompt_and_frozen_v10(self):
        s = sc.generate_scenario(193194)
        base = sc.render_prompt(s)
        flow = play.render(base, "transfer")
        self.assertIn("take_chest: shared chest -> your pack", flow[0]["content"])
        self.assertIn("deposit_chest: your pack -> shared chest", flow[0]["content"])
        self.assertIn("Your pack", flow[-1]["content"])
        self.assertNotIn("No NPC", str(flow))
        self.assertNotIn("expected_action", str(flow))
        self.assertEqual(play.render(base, "v10"), base)
        self.assertEqual(base, sc.render_prompt(s))
        self.assertIn("P4: P0 pull 5", flow[-1]["content"])
        self.assertEqual(study.messages("flow", base), study.messages("masked", base))

    def test_panel_and_launch(self):
        panel = study.cases()
        self.assertEqual(len({s for _, s in panel}), 100)
        self.assertEqual(set(Counter((k, s // 1000) for k, s in panel).values()), {5})
        for start in (180000, 181000):
            selected = study.qm._sample_window({}, start, 950)
            self.assertEqual(len(set(selected)), 950)
            self.assertFalse(set(selected).intersection(seed for _, seed in panel))
            with self.assertRaises(SchemaError):
                study.qm._sample_window({}, start, 951)
        self.assertEqual(set(Counter(k for k, _ in panel).values()), {10})
        self.assertFalse({s for _, s in panel}.intersection(s for _, s in mechanics_arms.cases()))
        for arm in study.ARMS:
            args = [
                f"transfer-{arm}",
                "--job-id",
                "example",
                "--max-spend-usd",
                "0.50",
                "--remaining-usd",
                "0.50",
                "--timeout-min",
                "5",
                "--usd-per-hour",
                "6",
            ]
            self.assertIn("--dry-run", command(args))
            self.assertIn("--arg=" + arm, command(args))
            self.assertNotIn("--dry-run", command([*args, "--execute"]))
            for extra in (
                ["--timeout-min", "6"],
                ["--cohort-id", "reuse"],
                ["--usd-per-hour", "5"],
                ["--seed-start", "200000"],
            ):
                with self.assertRaises(SchemaError):
                    command(args + extra)

    def test_isolated_stop_and_strict_replay(self):
        def fake(requests):
            return [(raw(PASS), 120, 20) for _ in requests]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "stopped"
            with self.assertRaisesRegex(SchemaError, "tripwire"):
                study.run("v10", bad, lambda req: [("bad", 120, 2)] * len(req))
            self.assertEqual(json.loads((bad / "tripwire.json").read_text())["failures"], 25)
            self.assertFalse((bad / "comparison.json").exists())
            with self.assertRaises(SchemaError):
                study.replay(bad)
            good = root / "good"
            result = study.run("flow", good, fake)
            self.assertEqual(result["calls"], 400)
            self.assertEqual(result["total"]["states"], 100)
            self.assertEqual(study.replay(good), result)
            with self.assertRaises(FileExistsError):
                study.run("flow", good, fake)
            events = good / "events.jsonl"
            events.write_text(events.read_text().replace("Your pack", "Other pack", 1))
            with self.assertRaises(SchemaError):
                study.replay(good)
