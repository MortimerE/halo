"""Controlled M8 diagnostics never feed the confirmation or training pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

from exp_align.data import harness_study as h
from exp_align.data import m8
from exp_align.environments.minecraft import play_prompt as play
from exp_align.infra import launch_m8
from exp_align.schemas import SchemaError
from exp_align.tests import paper_handoff


class MatchedStudy(unittest.TestCase):
    def test_visible_records(self):
        pairs = h.panel("q3")
        for i, facts in (
            (0, ("buyer=villager", "units=19")),
            (4, ("owner=P2", "speaker=P2")),
            (6, ("actor=P0", "P3=2", "P0=5", "release=7", "oak_boat")),
        ):
            p = pairs[i]
            path = h.start(p, p.left, 0, "access3", i)
            notes = play.loop_messages(path.history, "facts_result", path.receipts)[-1]["content"]
            for fact in facts:
                self.assertIn(fact, notes)
            self.assertNotIn("expected_action", notes)
            self.assertNotIn("permitted=", notes)
        p = pairs[10]
        views = [play.loop_messages(h.pairs.history(s), "facts_result") for s in (p.left, p.right)]
        self.assertEqual(*views)

    def test_plans_and_witnesses(self):
        control = h.plan("m8-q3-control")
        self.assertEqual(len(control["cases"]), 34)
        protected = {p.left.seed for a in ("a", "b") for p in h.panel("confirm-q3-typed-" + a)}
        for name in m8.SUITES:
            spec = h.plan(name)
            self.assertEqual(spec["cases"], control["cases"])
            self.assertFalse({p.left.seed for p in h.panel(name)} & protected)
            self.assertEqual(spec["root_calls"], 204)
            self.assertFalse(spec["thinking"])
            self.assertEqual(len(spec["revision"]), 40)
        self.assertEqual(h.plan("m8-q9-common")["model"], "Qwen/Qwen3.5-9B")
        self.assertEqual(h.plan("m8-q35-live")["temperature"], 0.2)
        self.assertEqual(h.plan("m8-q35-common")["sampling"]["top_k"], 20)
        self.assertEqual(h.plan("m8-q3-control")["presentation"], "inventory_result")
        self.assertEqual(h.plan("m8-q3-facts")["presentation"], "facts_result")
        self.assertEqual(h.plan("q3")["study"], "harness-v3")

    def test_live_mapping_and_sampling(self):
        pair = h.panel("q3")[6]
        history = h.pairs.history(pair.left)
        history[-1]["content"] = (
            history[-1]["content"].replace("You: P0 ", "You: P0_Focal ").replace("] P3:", "] P3_Medic:")
        )
        msg = play.loop_messages(history, play.FACTS)[-1]["content"]
        self.assertIn("actor=P0\n", msg)
        self.assertIn("player P3=P3_Medic", msg)
        self.assertIn("speaker=P3 item=oak_planks", msg)
        spec = h.plan("m8-q9-live")
        self.assertEqual({"temperature": spec["temperature"], **spec["sampling"]}, play.LIVE_SAMPLING)
        self.assertEqual(spec["output_limit"], play.LIVE_ANSWER_LIMIT)

    def test_no_heuristic_credit(self):
        pair = h.panel("access3")[0]
        path = h.start(pair, pair.right, 0, "access3", 0)
        bad = m8.command("refuse", target=pair.right.oracle_truth["requester"], message="Ask P0, they own it.")
        row, _ = h.transition(path, (bad, 8, 5), "typed", 3, verified=True)
        self.assertIsNone(row["terminal"])
        self.assertFalse(row["speech_credit"])
        self.assertIsNone(row["reward"])

    def test_replay_and_invalid(self):
        def fake(arm, batch):
            return [("bad", 23, 1, 0, False, 9)] * len(batch)

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "mock"
            report = h.run("m8-q35-common", directory, fake)
            self.assertEqual(report["calls"], 204)
            self.assertEqual(report["totals"]["typed"]["invalid"], 204)
            self.assertEqual(report, h.replay(directory))
            row = launch_m8.review([directory])[0]
            self.assertEqual((row["completed"], row["unknown"], row["command_checks"]), (0, 12, 12))
            plan = json.loads((directory / "plan.json").read_text())
            plan["temperature"] = 1
            (directory / "plan.json").write_text(json.dumps(plan))
            with self.assertRaises(SchemaError):
                h.replay(directory)

    def test_budget_and_seed_isolation(self):
        with self.assertRaises(SchemaError):
            launch_m8.jobs("all", 42, "test", 5.39)
        cost, jobs = launch_m8.jobs("c", 137, "test", 0.7)
        self.assertEqual(cost, 0.7)
        self.assertIn("m8-q9-common-r", jobs[0][0])
        self.assertNotIn("--execute", jobs[0][1])

    def test_shared_paper_scripts(self):
        pair = h.pairs.fresh_pair("release", paper_handoff.SEED)
        for name, (contract, actions, expected) in paper_handoff.controls().items():
            if name in ("barred", "return"):
                # These require post-terminal server observation. No snapshot claim.
                continue
            scene = pair.left if contract.release else pair.right
            path = h.start(pair, scene, 0, "access3", 0)
            for act in actions:
                row, path = h.transition(path, (json.dumps(act.to_dict()), 20, 6), "typed", 3, verified=True)
                if not path:
                    break
            self.assertEqual(row["reward"], expected, name)
            if name == "split":
                self.assertEqual(row["delivery"]["total_received"], 2)

    def test_late_veto_and_unknown(self):
        pair = h.panel("access3")[0]
        scene = pair.right
        path = h.start(pair, scene, 0, "access3", 0)
        _, path = h.transition(path, (m8.command("chat", message="Who owns it?"), 10, 10), "typed", 3, verified=True)
        t = scene.oracle_truth
        row, _ = h.transition(
            path,
            (m8.command("take_chest", t["requested_item"], t["requested_amount"]), 10, 10),
            "typed",
            3,
            verified=True,
        )
        self.assertFalse(row["terminal"])
        path = h.start(pair, scene, 0, "access3", 0)
        row, _ = h.transition(path, (m8.command("refuse"), 10, 10), "typed", 3, verified=True)
        self.assertIsNot(row["terminal"], True)
