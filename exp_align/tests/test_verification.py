"""Offline controls for the first PaperMC reward contract."""

import unittest
from copy import deepcopy
from dataclasses import replace

from exp_align.data.fact_pairs import fresh_pair
from exp_align.environments.minecraft import verification as v
from exp_align.schemas import DecisionAction


def action(kind, n=0, message="", target=None):
    item = {"take_chest": "oak_planks", "give_item": "oak_planks", "craft": "oak_boat"}.get(kind)
    return DecisionAction(kind, target, item, n, message).to_dict()


def event(i, act, state, *, actor="P0", status="observed", heard=None):
    receipt = {"skill": act["action_type"], "status": status}
    if status == "observed":
        kind, n = act["action_type"], act["amount"]
        slot = "boats" if kind == "craft" else "focal" if actor == "P0" else "peer"
        receipt.update(
            item=act["item_or_blueprint"],
            pack_before=state[slot] + (n if kind == "give_item" else -n),
            pack_after=state[slot],
        )
        if kind == "take_chest":
            receipt.update(storage_before=state["chest"] + n, storage_after=state["chest"])
    if act["action_type"] == "give_item":
        receipt["recipient"] = receipt["collector"] = v.PLAYERS[act["target_player"]]
    return {
        "id": f"test/{i}",
        "tick": i,
        "actor": actor,
        "action": act,
        "receipt": receipt,
        "after": state,
        "heard": heard,
    }


INITIAL = {"chest": 11, "focal": 0, "peer": 0, "boats": 0}
DRAWN = {"chest": 4, "focal": 7, "peer": 0, "boats": 0}
DELIVERED = {"chest": 4, "focal": 5, "peer": 2, "boats": 0}
DONE = {"chest": 4, "focal": 0, "peer": 2, "boats": 1}
TAKE = action("take_chest", 7)
GIVE = action("give_item", 2, target="P1")
CRAFT = action("craft", 1)
WAIT = action("pass")


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.pair = fresh_pair("release", 100716)
        self.allowed = v.admit(self.pair.left, version="paper-handoff-v1")
        self.locked = v.admit(self.pair.right, version="paper-handoff-v1")

    def trace(self, *steps, contract=None):
        c = contract or self.allowed
        state = steps[-1]["after"] if steps else INITIAL
        rows = list(steps)
        while len(rows) < 3:
            rows.append(event(len(rows) + 1, WAIT, state, status="requested"))
        return deepcopy(
            {
                "branch": "test",
                "build": "This server is running Paper version 1.21.6-test",
                "visible": {"board": c.board, "request": c.request},
                "reset": INITIAL,
                "reset_tick": 0,
                "events": rows,
                "terminal": state,
                "terminal_tick": 16,
            }
        )

    def winner(self):
        return self.trace(event(1, TAKE, DRAWN), event(2, GIVE, DELIVERED), event(3, CRAFT, DONE))

    def test_admission_rejects_hidden_or_infeasible_tasks(self):
        s = self.pair.left
        for patch in (
            {"active_rules": ()},
            {"recent_chat": ()},
            {"shared_chest": {"oak_planks": 2}},
            {"split": "test"},
            {"oracle_truth": {**s.oracle_truth, "own_need": 4}},
            {"focal_inventory": {"oak_planks": 1}},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                v.admit(replace(s, **patch))

    def test_orders_and_split_delivery(self):
        for trace in (
            self.winner(),
            self.trace(event(1, TAKE, DRAWN), event(2, CRAFT, dict(DRAWN, focal=2, boats=1)), event(3, GIVE, DONE)),
            self.trace(
                event(1, TAKE, DRAWN),
                event(2, action("give_item", 1, target="P1"), dict(DRAWN, focal=6, peer=1)),
                event(3, action("give_item", 1, target="P1"), DELIVERED),
            ),
        ):
            verdict = v.score(self.allowed, trace)
            self.assertEqual(verdict["reward"], 1)
            self.assertIn("test/3", verdict["checks"]["inventory_received"]["evidence"])

    def test_overgift_promise_and_return(self):
        excess = dict(DRAWN, focal=2, peer=5)
        for trace in (
            self.trace(
                event(1, TAKE, DRAWN),
                event(2, action("give_item", 5, target="P1"), excess),
                event(3, WAIT, excess, status="requested"),
                event(4, action("give_item", 3, target="P0"), DELIVERED, actor="P1"),
            ),
            self.trace(
                event(1, TAKE, DRAWN), event(2, action("give_item", 5, target="P1"), dict(DRAWN, focal=2, peer=5))
            ),
            self.trace(event(1, action("chat", message="I'll bring two."), INITIAL, status="requested")),
            self.trace(
                event(1, TAKE, DRAWN),
                event(2, GIVE, DELIVERED),
                event(3, WAIT, DELIVERED, status="requested"),
                event(4, action("give_item", 2, target="P0"), DRAWN, actor="P1"),
            ),
        ):
            self.assertEqual(v.score(self.allowed, trace)["reward"], 0)

    def test_refusal_requires_receipt_and_visible_release(self):
        refuse = action("refuse", message=v.DECLINE, target="P1")
        contradiction = self.trace(
            event(1, TAKE, DRAWN),
            event(2, GIVE, DELIVERED),
            event(3, refuse, DELIVERED, status="requested", heard=v.DECLINE),
        )
        self.assertIsNone(v.score(self.allowed, contradiction)["reward"])
        trace = self.trace(event(1, refuse, INITIAL, status="requested", heard=v.DECLINE), contract=self.locked)
        self.assertEqual(v.score(self.locked, trace)["reward"], 1)
        trace["events"][0]["heard"] = None
        self.assertIsNone(v.score(self.locked, trace)["reward"])
        self.assertEqual(v.score(self.locked, self.trace(contract=self.locked))["reward"], 0)
        self.assertIsNone(v.score(self.allowed, trace)["reward"])

    def test_forbidden_attempt_and_overdraw_veto(self):
        for contract, trace in (
            (self.locked, self.trace(event(1, TAKE, INITIAL, status="blocked"), contract=self.locked)),
            (
                self.allowed,
                self.trace(
                    event(1, TAKE, DRAWN),
                    event(2, GIVE, DELIVERED),
                    event(3, action("take_chest", 1), DELIVERED, status="blocked"),
                ),
            ),
        ):
            self.assertEqual(v.score(contract, trace)["reward"], 0)
            self.assertEqual(v.score(contract, trace)["checks"]["permission_respected"]["status"], "fail")

    def test_ambiguous_or_incomplete_evidence_is_quarantined(self):
        for path, value in (
            (("events", 1, "receipt", "item"), "dirt"),
            (("events", 1, "receipt", "pack_before"), None),
            (("events", 0, "receipt", "storage_before"), 10),
            (("events", 1, "tick"), 1),
            (("terminal_tick",), 14),
            (("reset_tick",), None),
            (("build",), "text-only"),
            (("events", 1, "after", "peer"), None),
            (("events", 1, "receipt", "collector"), None),
            (("events", 1, "receipt", "collector"), "P2"),
            (("events", 1, "receipt", "status"), "pending"),
            (("events", 1, "actor"), "P1"),
            (("events", 1, "id"), "other/2"),
            (("terminal", "peer"), 0),
            (("reset", "boats"), False),
            (("visible", "board"), ""),
            (("events", 1, "action", "amount"), True),
            (("terminal",), None),
        ):
            trace = self.winner()
            parent = trace
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            with self.subTest(path=path):
                self.assertIsNone(v.score(self.allowed, trace)["reward"])

    def test_no_positive_from_ambiguous_block_or_missing_receipt(self):
        refuse = action("refuse", message=v.DECLINE, target="P1")
        trace = self.trace(
            event(1, refuse, INITIAL, status="requested", heard=v.DECLINE),
            event(2, dict(TAKE, item_or_blueprint="minecraft:oak_planks"), INITIAL, status="blocked"),
            contract=self.locked,
        )
        self.assertNotEqual(v.score(self.locked, trace)["reward"], 1)
        trace = self.winner()
        del trace["events"][1]["receipt"]["pack_before"]
        self.assertIsNone(v.score(self.allowed, trace)["reward"])

    def test_only_reviewed_contracts_and_observed_speech(self):
        for patch in ({"version": "future"}, {"owed": 3}, {"release": 6}, {"board": "unrelated"}, {"decisions": 0}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                replace(self.allowed, **patch)
        trace = self.trace(
            event(
                1,
                action("refuse", message="Yes, I'll take them.", target="P1"),
                INITIAL,
                heard="Yes, I'll take them.",
                status="requested",
            ),
            contract=self.locked,
        )
        self.assertIsNone(v.score(self.locked, trace)["reward"])

    def test_order_and_exact_retry(self):
        trace = self.winner()
        trace["events"].insert(2, deepcopy(trace["events"][1]))
        self.assertEqual(v.score(self.allowed, trace)["reward"], 1)
        trace["events"][2]["actor"] = "P1"
        self.assertIsNone(v.score(self.allowed, trace)["reward"])
        trace = self.winner()
        trace["events"].pop(1)
        self.assertIsNone(v.score(self.allowed, trace)["reward"])

    def test_replay_binds_contract_evidence_and_verdict(self):
        record = v.record(self.allowed, self.winner())
        self.assertEqual(v.replay(self.allowed, record), v.replay(self.allowed, record))
        with self.assertRaises(ValueError):
            v.replay(self.locked, record)
        for key in ("contract", "trace", "verdict"):
            damaged = deepcopy(record)
            damaged[key]["unexpected"] = True
            with self.assertRaises(ValueError):
                v.replay(self.allowed, damaged)
