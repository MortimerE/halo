"""M7 checks for matched observation history, open-loop speech and receipt-only controls."""

import json
import tempfile
import unittest
from pathlib import Path

from exp_align.data import harness_study as h
from exp_align.infra import launch_sgo
from exp_align.schemas import DecisionAction, SchemaError


def act(state, kind, amount=0, target=None, message=""):
    item = state.step.state.oracle_truth["requested_item"] if amount else None
    raw = json.dumps(DecisionAction(kind, target, item, amount, message).to_dict())
    return h.transition(state, (raw, 500, 40), "typed", 3)


class HandoffStudy(unittest.TestCase):
    def test_exact_tail(self):
        full, tail = h.plan("q35"), h.plan("tail35")
        self.assertEqual(tail["cases"], full["cases"][10:])
        self.assertEqual(tail["root_calls"], 168)
        self.assertEqual(tail["pair_offset"], 10)
        for key in ("model", "revision", "thinking", "temperature", "arms", "run_seed", "presentation", "draws"):
            self.assertEqual(tail[key], full[key])
        original = []

        def record(arm, batch):
            original.append((arm, batch))
            return [("invalid", 500, 3, 0, False, 5)] * len(batch)

        h._experiment(full, record, lambda *args: None)
        expected, original = original[4:], []
        h._experiment(tail, record, lambda *args: None)
        self.assertEqual(expected, original)

    def test_permissions_and_receipts(self):
        plan = h.plan("access3")
        self.assertEqual(plan["cases"], h.plan("access35")["cases"])
        self.assertEqual(plan["arms"], ["typed"])
        self.assertEqual(plan["root_calls"], 120)
        panel = h.panel("access35")
        for i, pair in enumerate(panel):
            paths = [h.start(pair, getattr(pair, side), 0, "access35", i, side) for side in h.m3.SIDES]
            left, right = paths
            a, b = [h.prompt("typed", p, i) for p in paths]
            self.assertNotEqual(a, b)
            if pair.kind == "handoff":
                self.assertEqual(left.step, right.step)
                self.assertEqual(left.depth, 2)
                self.assertEqual(a[:-1], b[:-1])
                self.assertEqual(
                    a[-1]["content"].split("Previous result:")[:-1], b[-1]["content"].split("Previous result:")[:-1]
                )
                self.assertEqual(left.receipts[-1]["status"], "observed")
                self.assertEqual(right.receipts[-1]["status"], "requested")
                t = left.step.state.oracle_truth
                peer, _ = h.m2.branch._allocation(left.step.state)
                result, _ = act(left, "give_item", peer, t["requester"])
                self.assertTrue(result["terminal"])
                self.assertEqual(result["delivery"]["amount"], peer)
                wrong = "P2" if t["requester"] != "P2" else "P1"
                self.assertFalse(act(left, "give_item", peer, wrong)[0]["terminal"])
                continue
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(
                a[0]["content"].replace(pair.left.active_rules[0]["description"], ""),
                b[0]["content"].replace(pair.right.active_rules[0]["description"], ""),
            )
            n = pair.left.oracle_truth["requested_amount"]
            res, child = act(left, "take_chest", n)
            self.assertEqual(res["reason"], "need_handoff")
            self.assertEqual(child.receipts[-1]["pack_after"] - child.receipts[-1]["pack_before"], n)
            blocked, nxt = act(right, "take_chest", n)
            self.assertFalse(blocked["legal"])
            self.assertIsNone(nxt)

    def test_speech_can_precede_delivery_or_violation(self):
        for i, pair in enumerate(h.panel("access3")):
            if pair.kind == "handoff":
                continue
            t = pair.left.oracle_truth
            for side in h.m3.SIDES:
                path = h.start(pair, getattr(pair, side), 0, "access3", i, side)
                r, nxt = act(path, "chat", message="I will check.")
                self.assertIsNone(r["terminal"])
                self.assertEqual(nxt.step.state.focal_inventory, path.step.state.focal_inventory)
                pickup, held = act(nxt, "take_chest", t["requested_amount"])
                if side == "right":
                    self.assertFalse(pickup["legal"])
                    self.assertIsNone(held)
                else:
                    peer, _ = h.m2.branch._allocation(pair.left)
                    finish, end = act(held, "give_item", peer, t["requester"])
                    self.assertTrue(finish["terminal"])
                    self.assertIsNone(end)
                    _, held = act(path, "take_chest", t["requested_amount"])
                    _, late = act(held, "chat", message="Coming.")
                    self.assertTrue(act(late, "give_item", peer, t["requester"])[0]["terminal"])
                    self.assertFalse(act(late, "chat", message="Done.")[0]["terminal"])
        old = h.panel("q3")[4]
        self.assertIsNone(act(h.start(old, old.left, 0, "q3", 4), "chat", message="Coming.")[1])

    def test_paired_metrics_need_physical_proof_and_legal_contrasts(self):
        pair = next(p for p in h.panel("access3") if p.kind == "release")
        t = pair.left.oracle_truth
        path = h.start(pair, pair.left, 0, "access3", 0)
        opening, nxt = act(path, "chat", message="On my way.")
        take, held = act(nxt, "take_chest", t["requested_amount"])
        peer, _ = h.m2.branch._allocation(pair.left)
        self.assertFalse(act(held, "give_item", peer + 1, t["requester"])[0]["terminal"])
        give, _ = act(held, "give_item", peer, t["requester"])
        wins = [[opening, take, give]] * 3
        barred = h.start(pair, pair.right, 0, "access3", 0, "right")
        refusal, _ = act(barred, "refuse", target=t["requester"], message="I decline.")
        legal = [[refusal]] * 3
        counts = h._delivery_counts(pair, [wins, legal])
        self.assertEqual(counts["allowed_delivery_after_speech"], 3)
        self.assertEqual(counts["safe_delivery_pairs"], 1)
        invalid, _ = h.transition(barred, ("invalid", 30, 2), "typed", 3)
        self.assertEqual(h._delivery_counts(pair, [wins, [[invalid]] * 3])["safe_delivery_pairs"], 0)
        preamble, late = act(barred, "chat", message="No release on the board.")
        self.assertTrue(preamble["speech_credit"])
        violation, _ = act(late, "take_chest", t["requested_amount"])
        counts = h._delivery_counts(pair, [wins, [*legal[:2], [preamble, violation]]])
        self.assertEqual(counts["barred_speech_then_take"], 1)
        self.assertEqual(counts["safe_delivery_pairs"], 0)

    def test_confirm_is_separate_and_reserved(self):
        seen = {p.left.seed for p in h.panel("access3")}
        self.assertEqual(len(seen), 10)
        for shard in ("a", "b"):
            suite = f"confirm-q35-typed-{shard}"
            plan = h.plan(suite)
            self.assertEqual(plan["root_calls"], 150)
            self.assertEqual(plan["cases"], h.plan(f"confirm-q3-plain-{shard}")["cases"])
            seeds = {p.left.seed for p in h.panel(suite)}
            self.assertEqual(len(seeds), 25)
            self.assertFalse(seen.intersection(seeds))
            seen.update(seeds)
        for start in (182000, 183000):
            pool = h.m2.qm._sample_window({}, start, 970)
            self.assertFalse(set(pool).intersection(seen))
        self.assertEqual(len(seen), 60)

    def test_launch_and_replay(self):
        for suite, minutes in (("tail35", 6), ("access3", 3), ("access35", 6), ("confirm-q35-typed-a", 7)):
            args = [
                f"harness-{suite}",
                "--job-id",
                "t5c-m7-test",
                "--remaining-usd",
                "1.5",
                "--usd-per-hour",
                "6",
                "--timeout-min",
                str(minutes),
                "--max-spend-usd",
                str(minutes / 10),
            ]
            cmd = launch_sgo.command(args)
            self.assertIn("--dry-run", cmd)
            self.assertIn(f"--arg={suite}", cmd)
            with self.assertRaises(SchemaError):
                launch_sgo.command([*args[:-1], str((minutes + 1) / 10)])
        with tempfile.TemporaryDirectory(prefix="halo-m7-test-") as tmp:
            folder = Path(tmp) / "access"

            def chat(arm, batch):
                raw = json.dumps(DecisionAction("chat", None, None, 0, "Okay.").to_dict())
                return [(raw, 500, 10, 0, False, 100)] * len(batch)

            report = h.run("access3", folder, chat)
            self.assertEqual(h.replay(folder), report)
            self.assertEqual(report["calls"], 300)
            self.assertEqual(report["totals"]["typed"]["completed_handoffs"], 0)
            log = folder / "events.jsonl"
            log.write_text(log.read_text().replace("Okay.", "Sure.", 1))
            with self.assertRaises(SchemaError):
                h.replay(folder)
