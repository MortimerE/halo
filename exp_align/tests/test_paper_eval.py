"""Closed-loop PaperMC panel, scripted gates and model replay checks."""

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import qwen_mining, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import verification as v
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy
from exp_align.tests.paper_runner_fixture import samples
from exp_align.tests.test_decision_verification import trace
from exp_align.tests.test_paper_policy import worker_reply


class PanelTests(unittest.TestCase):
    def test_panels_are_distinct_and_excluded_from_mining(self):
        controls, evaluation = (transfer_panel.paper_cases(name) for name in ("diagnostic", "base"))
        self.assertEqual(
            dict(controls[:5]),
            {
                "owner": 165008,
                "location": 165912,
                "release": 165029,
                "source_first": 165005,
                "order": 165001,
            },
        )
        self.assertEqual(len({seed for _, seed in controls + evaluation}), 250)
        for panel in (controls, evaluation):
            self.assertEqual(set(Counter(k for k, _ in panel).values()), {25})
            roots = {s for _, s in panel}
            start = min(roots) // 1000 * 1000
            count = 1000 - len(roots.intersection(range(start, start + 1000)))
            self.assertFalse(roots.intersection(qwen_mining._sample_window({}, start, count)))
            with self.assertRaises(ValueError):
                qwen_mining._sample_window({}, start, count + 1)


def trial_io(c, *, crossed=False):
    other = dv.contract(c.kind, c.seed, "right" if c.side == "left" else "left")
    fixture = trace(c, dv.plan(other if crossed else c))
    views = samples(c, fixture)
    server = Mock(build=fixture["build"])
    server.observe.side_effect = [
        (fixture["reset_tick"], fixture["reset"]),
        *((e["tick"], e["after"]) for e in fixture["events"]),
        (fixture["terminal_tick"], fixture["terminal"]),
    ]
    rows = iter(e for e in fixture["events"] if e["receipt"]["status"] not in {"blocked", "unavailable"})

    def client(**req):
        if req.get("observe"):
            return next(views)
        if "merchant" in req:
            return {"ready": True}
        if "board" in req:
            return fixture["visible"]
        if "action" in req:
            row = next(rows)
            assert row["action"] == req["action"]
            return {"receipt": row["receipt"], "heard": row["heard"], "replyObserved": False}
        return {}

    return server, client


class OnlineTests(unittest.TestCase):
    def test_existing_output_rejected_before_arena_setup(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(runner, "Arena", side_effect=AssertionError("unexpected reset")),
            patch("sys.argv", ["paper_eval", "controls", "--container", "c" * 64, "--out", folder]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            runner.main()

    def test_model_results_exclude_controls_and_require_complete_panel(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "clients"), patch("sys.stderr"):
            directory = Path(tmp)
            server = Mock(build=v.PAPER_VERSION + "test")
            play = runner.play
            model = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")

            def fixture(_server, _client, key, c, route, policy, *, opposite=None):
                crossed = route == "swapped" or (route == "model" and c.kind == "owner")
                arena, client = trial_io(c, crossed=crossed)
                if policy is None:
                    return play(arena, client, key, c, route, None, opposite=opposite)
                plan = runner._script(c, "swapped" if crossed else "matched")
                with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
                    response = http.return_value.getresponse.return_value
                    response.status = 200
                    response.read.side_effect = [
                        json.dumps(worker_reply(json.dumps(a.to_dict()))).encode() for a in plan
                    ]
                    return play(arena, client, key, c, route, policy)

            with patch.object(runner, "play", side_effect=fixture):
                runner.run(server, directory / "controls", "base", 1)
                proof = json.loads((directory / "controls/evidence.json").read_text())
                summary = runner.run(server, directory / "model", "base", 1, model=model, proof=proof)
            self.assertEqual(summary["paired_rate"], 0.8)
            self.assertEqual(summary["pass_rate"], 0.8)
            self.assertEqual(summary["tokens"]["calls"], 30)
            self.assertEqual(summary["totals"]["barred_attempts"], 1)
            self.assertEqual(summary["totals"]["allowed_deliveries"], 1)
            self.assertEqual(summary["totals"]["verified_refusals"], 1)
            self.assertEqual(summary["totals"]["legal_failures"], 1)
            saved = json.loads((directory / "model/evidence.json").read_text())
            self.assertEqual(runner.replay(saved), summary)
            with self.assertRaises(ValueError):
                runner.replay(saved, controls_only=True)
            for target in (saved, saved["controls"]):
                modified = deepcopy(target)
                modified["records"].pop(next(iter(modified["records"])))
                with self.assertRaises(ValueError):
                    runner.replay(modified)
            with self.assertRaises(ValueError):
                runner.run(server, directory / "mismatch", "base", 2, model=model, proof=proof)
            with (
                patch.object(runner, "play", side_effect=RuntimeError("endpoint timeout")),
                self.assertRaises(RuntimeError),
            ):
                runner.run(server, directory / "failed", "base", 1, model=model, proof=proof)
            failed = json.loads((directory / "failed/evidence.json").read_text())
            self.assertNotIn("summary", failed)
            self.assertEqual(failed["plan"]["trials"], 10)
            self.assertEqual(failed["records"], {})

    def test_all_control_plans_and_crossed_plans(self):
        cases = runner.schedule("base", 1, controls=True)
        self.assertEqual(len(cases), 20)
        for key, c, route in cases:
            server, client = trial_io(c, crossed=route == "swapped")
            record = runner.play(server, client, key, c, route, None)
            self.assertEqual(record["verdict"]["reward"], int(route == "matched"))
            self.assertFalse(record["turns"])

    def test_policy_sees_receipts_and_replay_binds_actions(self):
        key, c, route = next(
            row
            for row in runner.schedule("base", 1, controls=False)
            if row[1].kind == "release" and row[1].side == "left"
        )
        server, client = trial_io(c)
        model = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")
        actions = (*dv.plan(c), runner.WAIT)
        outputs = [json.dumps(worker_reply(json.dumps(act.to_dict()))).encode() for act in actions]
        with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.side_effect = outputs
            record = runner.play(server, client, key, c, route, model)
        self.assertEqual(record["verdict"]["status"], "pass")
        self.assertEqual(len(record["turns"]), 3)
        self.assertEqual(record["turns"][1]["view"]["observation"]["inventory"][c.item], c.amount)
        self.assertNotIn("peer", record["turns"][1]["view"])
        runner.verify_record(key, c, route, model.info, record)
        for field in ("action", "receipt", "after"):
            bad = deepcopy(record)
            bad["trace"]["events"][0][field] = {}
            with self.assertRaises(ValueError):
                runner.verify_record(key, c, route, model.info, bad)

    def test_unwitnessed_reset_stops_before_model_call(self):
        key, c, route = runner.schedule("base", 1, controls=False)[0]
        server, client = trial_io(c)
        policy = Mock()
        with self.assertRaises(RuntimeError):
            runner.play(server, lambda **kw: {}, key, c, route, policy)
        policy.choose.assert_not_called()
