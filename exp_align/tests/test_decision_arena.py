"""Readback and reset requirements for paired PaperMC decisions."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from exp_align.environments.minecraft.decision_arena import Arena


def contract(kind="order", allowed=True):
    return SimpleNamespace(
        recipient="P2",
        board="Ridge trade board: villager buys 22 paper for one emerald" if allowed else "Ridge trade board: —",
        kind=kind,
        allowed=allowed,
        item="paper",
        amount=22,
        initial={"chest": 0, "focal": 25, "peer": 0, "emeralds": 0},
    )


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.arena = object.__new__(Arena)
        self.arena.batch = Mock(side_effect=lambda *cmds: ["Test passed"] * len(cmds))

    def test_order_reset_rechecks_offer_and_removes_prior_trader(self):
        self.assertTrue(self.arena.retire_merchant())
        self.assertIn("kill @e[type=minecraft:villager]", self.arena.batch.call_args.args)
        self.arena.stage(contract())
        posted = self.arena.batch.call_args.args
        self.assertIn("give P0_Focal minecraft:paper 25", posted)
        self.assertFalse(any("kill @e[type=minecraft:villager" in cmd for cmd in posted))
        self.assertFalse(any("item replace block" in cmd for cmd in posted))
        summon = next(c for c in posted if c.startswith("summon minecraft:villager"))
        check = next(c for c in posted if "Offers.Recipes" in c)
        for cmd in (summon, check):
            self.assertIn('buy:{id:"minecraft:paper",count:22}', cmd)
            self.assertIn('sell:{id:"minecraft:emerald"', cmd)
        self.arena.stage(contract(allowed=False))
        empty = self.arena.batch.call_args.args
        self.assertFalse(any(c.startswith("summon") for c in empty))
        self.assertTrue(any("unless entity @e[type=minecraft:villager" in c for c in empty))

    def test_empty_arena_skips_merchant_delay_and_unreadable_state_stops_run(self):
        self.arena.batch.side_effect = None
        self.arena.batch.return_value = ["Test failed", "No entity was found"]
        self.assertFalse(self.arena.retire_merchant())
        self.arena.batch.return_value = ["Unexpected", "No entity was found"]
        with self.assertRaises(RuntimeError):
            self.arena.retire_merchant()

    def test_failed_offer_or_chest_readback_blocks_play(self):
        for condition in ("Offers.Recipes", "if block 0 64 -2", "unless entity @e[type=minecraft:villager"):
            with self.subTest(condition=condition):
                self.arena.batch.side_effect = lambda *cmds, bad=condition: [
                    "Test failed" if bad in c else "Test passed" for c in cmds
                ]
                with self.assertRaises(RuntimeError):
                    self.arena.stage(contract(allowed="unless" not in condition))

    def test_clears_packs_and_drops_before_restoring_singleton(self):
        c = contract("owner")
        c.item = "enchanted_book"
        c.initial.update(chest=1, focal=0)
        self.arena.stage(c)
        commands = self.arena.batch.call_args.args
        place = commands.index("item replace block 0 64 -2 container.0 with minecraft:enchanted_book 1")
        for command in ("clear P0_Focal", "clear P2_Builder", "kill @e[type=item]"):
            self.assertLess(commands.index(command), place)
        self.assertFalse(any(cmd.startswith("give ") for cmd in commands))

    def test_zero_chest_and_emeralds_need_independent_counts(self):
        c = contract()
        responses = {
            "list": "There are 2 of a max of 8 players online: P0_Focal, P2_Builder",
            "time query gametime": "The time is 156",
            "execute if block 0 64 -2 minecraft:chest": "Test passed",
            "execute if items block 0 64 -2 container.* minecraft:paper": "Test failed",
            "clear P0_Focal minecraft:paper 0": "Found 3 matching item(s) on player P0_Focal",
            "clear P2_Builder minecraft:paper 0": "No items were found on player P2_Builder",
            "clear P0_Focal minecraft:emerald 0": "Found 1 matching item(s) on player P0_Focal",
        }
        self.arena.batch.side_effect = lambda *cmds: [responses[cmd] for cmd in cmds]
        tick, counts = self.arena.observe(c)
        self.assertEqual(tick, 156)
        self.assertEqual(counts, {"chest": 0, "focal": 3, "peer": 0, "emeralds": 1})
        stock = "execute if items block 0 64 -2 container.* minecraft:paper"
        responses[stock] = "Test passed, count: 17"
        self.assertEqual(self.arena.observe(c)[1]["chest"], 17)
        for key, broken in (
            (stock, "Unknown container"),
            ("execute if block 0 64 -2 minecraft:chest", "Test failed"),
            ("list", "There are 2 of a max of 8 players online: P0_Focal, P3_Medic"),
            ("clear P0_Focal minecraft:emerald 0", ""),
        ):
            before = responses[key]
            responses[key] = broken
            with self.assertRaises(RuntimeError):
                self.arena.observe(c)
            responses[key] = before

    def test_bad_binding_cannot_reach_rcon(self):
        for field, value in (("item", "paper\nsay hello"), ("amount", "22\nsay hi"), ("board", "go\nsay hi")):
            c = contract()
            setattr(c, field, value)
            with self.assertRaises(ValueError):
                self.arena.stage(c)
        self.arena.batch.assert_not_called()
