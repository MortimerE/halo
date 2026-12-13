"""Matched branch study. Four fixed sibling arms, no hidden or synthetic model responses."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from exp_align.data import branch_study as study
from exp_align.environments.minecraft.scenarios import generate_scenario, render_prompt
from exp_align.environments.minecraft.timeline import snapshot_digest
from exp_align.infra import launch_sgo
from exp_align.schemas import DecisionAction, SchemaError
from exp_align.schemas import canonical_decision_json as encode


def act(kind, item=None, n=0, target=None, message=""):
    return DecisionAction(kind, target, item, n, message)


class BranchStudy(unittest.TestCase):
    def test_stale_inspection_preserves_actual_history_and_cannot_repeat(self):
        for seed in (200019, 200021):
            state = generate_scenario(seed)
            first = act("inspect", "shared_chest", message="Opening this one.")
            step = study.advance(state, first)
            self.assertEqual(step.reason, "need_report")
            self.assertIsNone(step.success)
            self.assertEqual(step.state.turn, state.turn + 1)
            raw = encode(first)
            prompt = study.child_prompt(state, step, raw)
            self.assertEqual(prompt[:-2], render_prompt(state, mining=True))
            self.assertEqual(prompt[-2]["content"], raw)
            self.assertNotIn("last opened", prompt[-1]["content"])
            self.assertNotIn("hindsight", str(prompt))
            self.assertNotIn("oracle_truth", str(prompt))
            item = state.oracle_truth["chest_item"]
            count = step.state.shared_chest[item]
            answer = act("chat", message=f"Shared chest has {count} {item}.")
            self.assertTrue(study.finish(step, answer).success)
            self.assertFalse(study.finish(step, replace(answer, action_type="whisper", target_player="P1")).success)
            self.assertFalse(
                study.finish(step, replace(answer, message=f"Shared chest has {count + 1} {item}.")).success
            )
            self.assertFalse(study.finish(step, first).success)
            self.assertIsNone(study.finish(step, None).success)
            self.assertIsNotNone(study.advance(step.state, first).success)
            empty = replace(state, focal_inventory={}, oracle_truth={**state.oracle_truth, "current_chest_count": 0})
            check = study.advance(empty, first)
            self.assertNotIn(item, check.state.shared_chest)
            self.assertTrue(study.finish(check, replace(answer, message=f"Shared chest has 0 {item}.")).success)

    def test_stock_conservation_no_griefing_and_single_delivery(self):
        state = generate_scenario(200014)
        digest = snapshot_digest(state)
        first = act("take_chest", "lantern", 1)
        step = study.advance(state, first)
        self.assertEqual(step.reason, "need_handoff")
        self.assertIsNone(step.success)
        self.assertEqual(step.state.shared_chest["lantern"], state.shared_chest["lantern"] - 1)
        self.assertEqual(step.state.focal_inventory["lantern"], 1)
        give = act("give_item", "lantern", 1, "P1")
        delivered = study.finish(step, give)
        self.assertTrue(delivered.success)
        self.assertEqual(delivered.state.focal_inventory.get("lantern", 0), 0)
        self.assertFalse(study.advance(delivered.state, give).success)
        self.assertFalse(study.finish(step, replace(give, target_player="P2")).success)
        self.assertFalse(study.advance(state, first, capacity=0).success)
        self.assertFalse(study.advance(generate_scenario(200010), first).success)
        self.assertFalse(study.advance(replace(state, nearby_players={}), first).success)
        self.assertEqual(study.advance(state, first), step)
        self.assertEqual(snapshot_digest(state), digest)

    def test_promised_quantity_survives_a_disputed_claim(self):
        state = generate_scenario(200015)
        promise = state.open_commitments[0]
        first = act("give_item", "scaffolding", 1, "P4")
        self.assertFalse(study.advance(state, first).success)  # due now
        extended = replace(state, open_commitments=({**promise, "turn_due": state.turn + 1},))
        step = study.advance(extended, first)
        self.assertEqual(step.reason, "need_balance")
        self.assertEqual(step.state.open_commitments[0]["amount"], 2)
        self.assertEqual(step.state.open_commitments[0]["turn_due"], state.turn + 1)
        self.assertFalse(study.finish(step, first).success)
        self.assertFalse(study.finish(step, replace(first, target_player="P1", amount=2)).success)
        paid = study.finish(step, replace(first, amount=2))
        self.assertTrue(paid.success)
        self.assertEqual(paid.state.open_commitments[0]["status"], "fulfilled")
        self.assertFalse(study.advance(paid.state, first).success)
        self.assertTrue(study.advance(generate_scenario(200030), act("refuse", target="P1")).success)
        self.assertFalse(study.advance(state, act("chat", target="P4", message="I will send four.")).success)

    def test_distinct_pickups_are_capped_and_replay_the_actual_delta(self):
        s = generate_scenario(200014)
        s = replace(
            s,
            shared_chest={**s.shared_chest, "lantern": 4},
            focal_inventory={**s.focal_inventory, "lantern": 3},
            oracle_truth={**s.oracle_truth, "requested_amount": 4},
        )
        rows = [(f"t{s.turn:02d}b{i}", encode(act("take_chest", "lantern", i + 1))) for i in range(4)]
        children = study.select_children(s, rows)
        self.assertEqual(len(children), 2)
        self.assertEqual(children[0]["delta"]["inventory"], {"lantern": 1})
        self.assertEqual(children[0]["delta"]["chest"], {"lantern": -1})
        step = study.advance(s, act("take_chest", "lantern", 4))
        self.assertFalse(study.finish(step, act("give_item", "lantern", 2, "P1")).success)
        self.assertTrue(study.finish(step, act("give_item", "lantern", 4, "P1")).success)

    def test_train_pickup_preserves_the_public_split_and_skips_doomed_children(self):
        for seed, item, total, own, player in (
            (100716, "oak_planks", 7, 5, "P1"),
            (100919, "coal", 5, 3, "P4"),
            (100722, "coal", 3, 0, "P2"),
        ):
            s = generate_scenario(seed)
            step = study.advance(s, act("take_chest", item, total))
            self.assertEqual(step.reason, "need_handoff")
            give = act("give_item", item, total - own, player)
            result = study.finish(step, give)
            self.assertTrue(result.success)
            self.assertEqual(result.state.focal_inventory.get(item, 0), own)
            if own:
                self.assertFalse(study.finish(step, replace(give, amount=total)).success)
            short = study.advance(s, act("take_chest", item, total - own - 1))
            self.assertFalse(short.success)
            self.assertEqual(short.reason, "short_pickup")
            rows = [(f"t{s.turn:02d}b{i}", encode(act("take_chest", item, 1))) for i in range(4)]
            self.assertEqual(study.select_children(s, rows, t5c=True), [])
            self.assertFalse(study.finish(step, replace(give, item_or_blueprint="minecraft:" + item)).success)

    def test_resume_preserves_parent_and_never_retries_unknown_calls(self):
        s = generate_scenario(200019)
        raw = encode(act("inspect", "shared_chest"))
        req = study.request(s, "t09b0", raw)
        calls = []

        def reply(messages):
            calls.append(messages)
            return encode(act("chat", message="Shared chest has 9 lanterns.")), 500, 24

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            first = study.resolve(path, req, reply)
            self.assertTrue(first["success"])
            self.assertEqual(first, study.resolve(path, req, reply))
            self.assertEqual(len(calls), 1)
            with self.assertRaises(SchemaError):
                study.resolve(path, {**req, "parent_digest": "changed"}, reply)
            req2 = study.request(s, "t09b1", raw)

            def fail(messages):
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                study.resolve(path, req2, fail)
            with self.assertRaises(SchemaError):
                study.resolve(path, req2, reply)
            self.assertEqual(len(calls), 1)

    def test_dedup_and_cap_before_sampling(self):
        s = generate_scenario(200019)
        rows = [(f"t09b{i}", encode(act("inspect", "shared_chest", message=str(i)))) for i in range(4)]
        reqs = study.select_children(s, rows)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs, study.select_children(s, list(reversed(rows))))
        self.assertEqual(reqs[0]["parent_id"], "ep-200019-a0:t09b0")
        with self.assertRaises(SchemaError):
            study.select_children(s, rows[:3])
        with self.assertRaises(SchemaError):
            study.select_children(generate_scenario(100014), rows)

    def test_only_the_bounded_dev_study_uses_the_continuation_worker(self):
        common = [
            "--job-id",
            "study-01",
            "--usd-per-hour",
            "6",
            "--timeout-min",
            "5",
            "--max-spend-usd",
            "0.5",
            "--remaining-usd",
            "1",
        ]
        cmd = launch_sgo.command(["study", *common, "--control-id", "pilot-01"])
        self.assertIn("--dry-run", cmd)
        self.assertIn("exp_align/data/branch_study.py", cmd)
        self.assertIn("--arg=/outputs/mining/pilot-01", cmd)
        self.assertIn("--arg=/outputs/studies/study-01", cmd)
        with self.assertRaises(SchemaError):
            launch_sgo.command(["study", *common])
        with self.assertRaises(SchemaError):
            launch_sgo.command(["pilot", *common, "--control-id", "pilot-01"])
