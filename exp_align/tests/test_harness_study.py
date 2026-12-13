"""Offline contract, continuation and no-spend checks for both M4 studies."""

import json
import tempfile
import unittest
from pathlib import Path

from exp_align.data import harness_study as study
from exp_align.environments.minecraft import action_contract as ac
from exp_align.environments.minecraft import proxy
from exp_align.environments.minecraft import rcon_director as director
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError


def raw(skill, item=None, n=0):
    return json.dumps(DecisionAction(skill, None, item, n, "").to_dict())


class TestHarnessStudy(unittest.TestCase):
    def test_stage(self):
        s = study.m2.sc.generate_scenario(100002)
        rows = ["Test passed"] * len(director.readback_commands(s))
        self.assertNotIn("oracle_truth", str(director.verify_readback(s, rows)))
        for i in (0, 5, -2, -1):
            bad = rows.copy()
            bad[i] = "Unknown block"
            with self.assertRaises(RuntimeError):
                director.verify_readback(s, bad)

    def test_control(self):
        p = study.panel("choice")[0]
        path = study.start(p, p.left, 0, "choice", 0)
        before = study.m2.messages("masked", path.history)
        self.assertEqual(before, study.prompt("control", path, 0))
        for arm in study.ARMS["choice"]:
            messages = study.prompt(arm, path, 0)
            self.assertNotIn("oracle_truth", str(messages))
            self.assertNotIn("expected_action", str(messages))
        self.assertNotEqual(study.prompt("examples", path, 0), study.prompt("examples", path, 1))
        self.assertEqual(study.prompt("examples", path, 0)[1:], before[1:])

    def test_receipt_roles(self):
        pair = study.panel("loop")[0]
        for idx in range(4):
            path = study.start(pair, pair.right, 0, "loop", idx)
            for arm in study.ARMS["loop"]:
                history = study.prompt(arm, path, idx)
                native = arm.startswith("native")
                if native:
                    self.assertNotIn("single JSON object", str(history))
                    self.assertTrue(any("tool_calls" in m for m in history))
                self.assertEqual(any(m["role"] == "tool" for m in history), native and arm.endswith("result"))
                self.assertEqual("Previous result:" in str(history), arm == "json_result")
                self.assertEqual(history[-1]["role"], "user")
                self.assertNotIn("expected_action", str(history))

    def test_pickup_continuation_and_recovery(self):
        p = next(p for p in study.panel("loop") if p.kind == "location")
        path = study.start(p, p.right, 0, "loop", 0)
        item = p.right.oracle_truth["requested_item"]
        result, child = study.transition(path, (raw("take_chest", item, 1), 100, 20), "json_result", 3)
        self.assertIsNone(result["terminal"])
        self.assertIn("pack_after", str(study.prompt("json_result", child, 0)))
        self.assertEqual(p.right.shared_chest[item], 1)
        _, last = study.transition(child, (raw("inspect", "shared_chest"), 100, 20), "json_result", 3)
        gift = DecisionAction("give_item", p.right.oracle_truth["requester"], item, 1, "")
        response = "<tool_call>" + json.dumps(ac.call(gift)) + "</tool_call>"
        outcome, end = study.transition(last, (response, 100, 20), "native_result", 3)
        self.assertTrue(outcome["terminal"])
        self.assertIsNone(end)

    def test_malformed_and_replay(self):
        for suite in study.ARMS:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / suite
                reply = ("oops", 100, 2)
                if suite in study.m6.STUDIES:
                    model = study.m6.STUDIES[suite].profile
                    reply += (int(study.m6.PROFILES[model].thinking), False, 1)
                result = study.run(suite, path, lambda arm, msgs, row=reply: [row] * len(msgs))
                self.assertEqual(result["calls"], study.plan(suite)["root_calls"])
                self.assertTrue(result["complete"])
                self.assertEqual(study.replay(path), result)
                with (path / "events.jsonl").open("a") as f:
                    f.write("{}\n")
                with self.assertRaises(SchemaError):
                    study.replay(path)

    def test_budget(self):
        for suite in study.ARMS:
            args = [
                "harness-" + suite,
                "--job-id",
                "t5c-m4-local-" + suite,
                "--timeout-min",
                "7",
                "--usd-per-hour",
                "6",
                "--max-spend-usd",
                "0.75",
                "--remaining-usd",
                "0.75",
            ]
            if suite in study.m6.STUDIES:
                profile = study.m6.STUDIES[suite]
                args[args.index("--max-spend-usd") + 1] = str(profile.cap)
                args[args.index("--timeout-min") + 1] = str(profile.minutes)
            plan = command(args)
            self.assertIn("--dry-run", plan)
            self.assertIn("exp_align/data/harness_study.py", plan)
            self.assertIn("--arg=" + suite, plan)
            for flag, value in (
                ("--timeout-min", "8"),
                ("--usd-per-hour", "4"),
                ("--max-spend-usd", "0.76"),
                ("--remaining-usd", str(float(args[args.index("--max-spend-usd") + 1]) - 0.01)),
            ):
                with self.assertRaises(SchemaError):
                    command([*args, flag, value])

    def test_native_rejections(self):
        fn = {"name": "take_chest", "arguments": '{"amount":1,"item_or_blueprint":"torch"}'}
        call = {"type": "function", "function": fn}
        for msg in (
            {"tool_calls": [call, call]},
            {"content": "also do this", "tool_calls": [call]},
            {
                "tool_calls": [
                    {"type": "function", "function": {"name": "pass", "arguments": '{"message":"","message":"x"}'}}
                ]
            },
        ):
            self.assertIsNone(ac.parse(proxy._native_completion(msg), native=True).action)
        good = ac.parse(proxy._native_completion({"tool_calls": [call]}), native=True)
        self.assertEqual(good.action.amount, 1)

    def test_results_do_not_reveal_unobserved_stock(self):
        p = next(p for p in study.panel("loop") if p.kind == "chest")
        path = study.start(p, p.left, 0, "loop", 2)
        self.assertIn("unknown (open chest", str(study.prompt("json_result", path, 2)))
        with self.assertRaises(SchemaError):
            study.m2.play.loop_messages(
                path.history, "native_result", [{"skill": "inspect", "status": "observed", "reward": 1}]
            )
        with self.assertRaises(SchemaError):
            study.m2.play.loop_messages(path.history, "json_result", [{"skill": "pass", "status": "observed"}])

    def test_missing(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SchemaError):
            study.run("choice", Path(d) / "missing", lambda arm, msgs: [])
