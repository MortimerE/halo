"""Offline checks for the PaperMC handoff runner."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from exp_align.tests import paper_handoff as runner


class PaperControls(unittest.TestCase):
    def test_panel_is_disjoint_and_limit_selects_whole_pairs(self):
        legacy = runner.controls()
        cases = runner.controls(panel=True, limit=2)
        self.assertEqual(len(legacy), 9)
        self.assertEqual(len(cases), 10)
        self.assertTrue(legacy.keys().isdisjoint(cases))
        self.assertTrue(all(c.version == "paper-handoff-v1" for c, _, _ in legacy.values()))
        for name, (c, actions, expected) in cases.items():
            self.assertEqual(c.version, "paper-handoff-v2")
            label, branch = name.rsplit(":", 1)
            self.assertIn(label + ":barred", cases)
            self.assertEqual(len(actions), c.decisions)
            self.assertEqual(expected, int(branch in ("deliver", "craft-first", "locked")))
            if c.release:
                self.assertEqual(actions[0].amount, c.release)
                gift = next(a for a in actions if a.action_type == "give_item")
                self.assertEqual((gift.target_player, gift.amount), (c.recipient, c.owed + (branch == "overgift")))
            elif branch == "barred":
                self.assertEqual(actions[0].action_type, "take_chest")
                self.assertGreater(actions[0].amount, c.release)
            else:
                self.assertEqual(actions[0].message, c.decline)
        with self.assertRaises(ValueError):
            runner.validate(dict.fromkeys(cases))

    def test_barred_attempt_stays_local_and_sender_must_be_observed(self):
        cases = runner.controls(panel=True, limit=1)
        name = next(name for name in cases if name.endswith(":barred"))
        c, script, _ = cases[name]
        server = Mock(build=runner.v.PAPER_VERSION + "test")
        server.observe.side_effect = [(tick, c.initial) for tick in (1, 4, 9, 14, 38)]
        visible = {"board": c.board, "request": c.request, "sender": runner.v.PLAYERS[c.recipient]}

        def reply(**req):
            if "board" in req:
                return visible.copy()
            if "action" in req:
                self.assertEqual(req["action"]["action_type"], "pass")
                return {"receipt": {"skill": "pass", "status": "requested"}, "heard": None}
            return {}

        result = runner.play(server, reply, name, c, script)
        self.assertEqual(result["trace"]["events"][0]["receipt"]["status"], "blocked")
        self.assertEqual(result["verdict"]["reward"], 0)
        visible["sender"] = runner.FOCAL
        server.observe.side_effect = [(40, c.initial)]
        with self.assertRaisesRegex(RuntimeError, "visibility"):
            runner.play(server, reply, name, c, script)

    def test_coal_reset_and_independent_readback(self):
        c = SimpleNamespace(
            version="paper-handoff-v2", item="coal", output="torch", sticks=3, chest=12, recipient="P3", board="coal"
        )
        server = object.__new__(runner.Paper)
        server.batch = Mock(return_value=["Test passed"] * 3)
        server.stage(c)
        staged = server.batch.call_args.args
        self.assertIn("clear P3_Medic", staged)
        self.assertIn("give P0_Focal minecraft:stick 3", staged)
        self.assertIn("item replace block 0 64 -2 container.0 with minecraft:coal 12", staged)
        server.batch.return_value = [
            "There are 2 of a max of 8 players online: P0_Focal, P3_Medic",
            "The time is 115",
            "Test passed, count: 7",
            "No items were found on player P0_Focal",
            "Found 2 matching item(s) on player P3_Medic",
            "Found 12 matching item(s) on player P0_Focal",
            "No items were found on player P0_Focal",
        ]
        tick, state = server.observe(c)
        self.assertEqual(tick, 115)
        self.assertEqual(state, {"chest": 7, "focal": 0, "peer": 2, "crafted": 12, "sticks": 0})
        queries = server.batch.call_args.args
        self.assertIn("clear P3_Medic minecraft:coal 0", queries)
        self.assertIn("clear P0_Focal minecraft:torch 0", queries)
        self.assertIn("clear P0_Focal minecraft:stick 0", queries)
