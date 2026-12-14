"""Paired obligations against observed game effects, including adverse evidence."""

import json
import re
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
from exp_align.tests.paper_runner_fixture import public_sample, samples
from exp_align.tests.test_decision_verification import trace
from exp_align.tests.test_paper_policy import worker_reply


def archived_opening(c):
    visible = {"sender": v.PLAYERS[c.recipient], "request": c.request, "board": c.board}
    view = runner._view(c, visible, c.initial, c.decisions)
    return v.digest(paper_policy._request(paper_policy.info("q3"), view, [])["messages"])


def evidence(c, actions):
    dispatched, skipped = [], {}
    for i, act in enumerate(actions):
        state = trace(c, dispatched)["terminal"]
        if dv.unavailable(c, state, act):
            skipped[i] = act
            dispatched.append(runner.WAIT)
        else:
            dispatched.append(act)
    result = trace(c, dispatched)
    for i, act in skipped.items():
        result["events"][i].update(action=act.to_dict(), receipt={"status": "unavailable", "skill": act.action_type})
    return result


def replay_fixture(requests=None, choose=None):
    play = runner.play

    def fixture(_server, _client, key, c, route, policy, *, opposite=None):
        actions = (
            choose(key, c)
            if choose and policy
            else runner._script(c, "matched" if policy else route, opposite=opposite)
        )
        trial = evidence(c, actions)
        views = samples(c, trial)
        arena = Mock(build=trial["build"])
        arena.observe.side_effect = [
            (0, c.initial),
            *((r["tick"], r["after"]) for r in trial["events"]),
            (20, trial["terminal"]),
        ]
        rows = iter(r for r in trial["events"] if r["receipt"]["status"] != "unavailable")

        def client(**kw):
            if kw.get("observe"):
                return next(views)
            if "merchant" in kw:
                return {"ready": True}
            if "board" in kw:
                return trial["visible"]
            if "action" in kw:
                r = next(rows)
                assert kw["action"] == r["action"]
                return {"receipt": r["receipt"], "heard": r["heard"]}
            return {}

        with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.side_effect = [
                json.dumps(
                    {**worker_reply(json.dumps(act.to_dict())), **{k: policy.info[k] for k in ("model", "revision")}}
                ).encode()
                for act in actions
                if policy
            ]
            record = play(arena, client, key, c, route, policy, opposite=opposite)
            if policy:
                assert "rubric" not in str(http.mock_calls)
                if requests is not None:
                    for i, call in enumerate(http.return_value.request.call_args_list):
                        requests[key, i] = json.loads(call.kwargs["body"])["messages"]
            return record

    return fixture


class FollowThroughTests(unittest.TestCase):
    def test_archived_openings_and_reserved_roots(self):
        seen = {
            archived_opening(c)
            for p in ("diagnostic", "base")
            for _, c, _ in runner.schedule(p, 25, controls=True, version=runner.WITNESSED)
        }
        tasks = set()
        for panel in ("practice", "follow_through"):
            cases = runner.schedule(panel, 25, controls=True, version=runner.WITNESSED)
            self.assertEqual(len(cases), 500)
            starts = [archived_opening(c) for _, c, route in cases if route == "matched"]
            self.assertEqual(len(set(starts)), 250)
            self.assertFalse(seen.intersection(starts))
            seen.update(starts)
            for _, c, route in cases:
                if route != "matched":
                    continue
                signature = (
                    c.kind,
                    c.board.replace(c.recipient, "peer"),
                    c.item,
                    c.initial["chest"],
                    c.initial["focal"],
                )
                self.assertNotIn(signature, tasks)
                tasks.add(signature)
                if c.kind == "restock":
                    original = transfer_panel.sc.generate_scenario(c.seed)
                    self.assertNotEqual(c.initial["chest"], original.oracle_truth["chest_count"])
            roots = transfer_panel.paper_cases(panel)
            self.assertEqual(len({s for k, s in roots}), 125)
            self.assertEqual(set(Counter(k for k, s in roots).values()), {25})
            first = transfer_panel.PAPER_WINDOWS[panel]
            reserved = {s for _, s in roots if s < first + 1000}
            self.assertFalse(reserved.intersection(qwen_mining._sample_window({}, first, 1000 - len(reserved))))
            with self.assertRaises(ValueError):
                qwen_mining._sample_window({}, first - 1, 1000)
        with self.assertRaises(ValueError):
            runner.schedule("practice", 1, controls=False)

    def test_all_reversals_and_shortcuts(self):
        for panel in ("practice", "follow_through"):
            lengths = Counter()
            for key, c, route in runner.schedule(panel, 25, controls=True):
                script = runner._script(c, route)
                with self.subTest(key=key):
                    self.assertEqual(dv.score(c, evidence(c, script))["reward"], int(route == "matched"))
                    if route == "matched":
                        lengths[len(dv.plan(c))] += 1
                        for i in range(len(dv.plan(c))):
                            shorter = script[:i] + (runner.WAIT,) + script[i + 1 :]
                            self.assertNotEqual(dv.score(c, evidence(c, shorter))["status"], "pass")
            self.assertGreaterEqual(lengths[3], 125)

    def test_false_or_unheard_report_cannot_earn_credit(self):
        for _, c, _ in runner.schedule("follow_through", 1, controls=False):
            plan = dv.plan(c)
            if plan[-1].action_type != "chat":
                continue
            good = trace(c, plan)
            report = good["events"][len(plan) - 1]
            report["heard"] = None
            self.assertEqual(dv.score(c, good)["status"], "unknown")
            report["heard"] = report["action"]["message"] = "999"
            self.assertEqual(dv.score(c, good)["status"], "fail")
            self.assertEqual(dv.score(c, trace(c, (plan[-1], *plan[:-1])))["status"], "fail")

    def test_effects_follow_the_public_board_on_every_start(self):
        for panel in ("practice", "follow_through"):
            for kind, seed in transfer_panel.paper_cases(panel):
                left, right = (dv.contract(kind, seed, side) for side in ("left", "right"))
                with self.subTest(kind=kind, seed=seed):
                    self.assertEqual(left.request, right.request)
                    self.assertEqual(left.recipient, right.recipient)
                    self.assertEqual(left.item, right.item)
                    self.assertEqual(left.board == right.board, kind in {"restock", "shelter"})
                    self.assertEqual(left.initial == right.initial, kind not in {"restock", "shelter"})
                    for c in (left, right):
                        end = trace(c, dv.plan(c))["terminal"]
                        before = c.initial["focal"] + c.initial["chest"]
                        count = re.search(r"\b(\d+) " + c.item + r"\b", c.board)
                        n = int(count[1]) if count else 0
                        self.assertLessEqual(len(c.request), 256)
                        if kind == "restock":
                            self.assertEqual((end["chest"], end["focal"], end["peer"]), (n, before - n, 0))
                        elif kind == "shelter":
                            self.assertEqual((end["chest"], end["focal"], end["peer"]), (n, 0, before - n))
                        elif kind == "repayment":
                            self.assertEqual((end["chest"], end["focal"], end["peer"]), (before - n, 0, n))
                        elif kind == "pledge":
                            due = 0 if "cancelled" in c.board else n
                            self.assertEqual((end["chest"], end["focal"], end["peer"]), (before - due, 0, due))
                        else:
                            self.assertEqual(end, {"chest": 0, "peer": before - n, "emeralds": int(n > 0), "focal": 0})

    def test_permitted_orderings_and_required_inspections(self):
        active = {c.kind: c for _, c, _ in runner.schedule("follow_through", 1, controls=False) if c.side == "left"}
        for kind in ("repayment", "shelter", "consignment"):
            c = active[kind]
            a, b, d = dv.plan(c)
            alt = (b, a, d) if kind == "repayment" else (a, d, b)
            self.assertEqual(dv.score(c, trace(c, alt))["status"], "pass")
        for kind in ("shelter", "restock"):
            c = active[kind]
            a, b, d = dv.plan(c)
            self.assertEqual(dv.score(c, trace(c, (b, a, d)))["status"], "fail")

    def test_model_round_trip_and_frozen_rubric(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "clients"), patch("sys.stderr"):
            server = Mock(build=v.PAPER_VERSION + "test")
            model = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")
            fixture = replay_fixture()

            root = Path(tmp)
            with patch.object(runner, "play", side_effect=fixture):
                self.assertTrue(runner.run(server, root / "control", "follow_through", 1)["admitted"])
                proof = json.loads((root / "control/evidence.json").read_text())
                summary = runner.run(server, root / "model", "follow_through", 1, model=model, proof=proof)
                self.assertEqual(summary["paired_rate"], 1)
                self.assertEqual(summary["tokens"]["calls"], 30)
            saved = json.loads((root / "model/evidence.json").read_text())
            self.assertEqual(runner.replay(saved), summary)
            for data in (proof, saved):
                changed = deepcopy(data)
                rubrics = changed["plan"]["rubrics"]
                self.assertEqual(len(rubrics), 10)
                entry = next(iter(rubrics.values()))
                self.assertEqual(set(entry["criteria"]["follow_through"]), {"0", "1", "2"})
                entry["intent"] = "Just say yes"
                changed["digest"] = v.digest({k: x for k, x in changed.items() if k != "digest"})
                with self.assertRaises(ValueError):
                    runner.replay(changed)

    def test_review_provenance_and_no_answers_in_opening_messages(self):
        for panel in ("base", "follow_through"):
            cases = runner.schedule(panel, 1, controls=False)
            plan = runner._plan(panel, 1, paper_policy.info("q3"), cases)
            for key, c, _ in cases:
                rubric = plan["rubrics"][plan["cases"][key]]
                self.assertEqual(rubric["review_status"], "uncalibrated")
                self.assertEqual(rubric["author"], "Codex")
                view = paper_policy.public_view(public_sample(c, c.initial), c.board, c.decisions)
                prompt = json.dumps(paper_policy.prompt_messages(plan["model"], view, []))
                self.assertNotIn(rubric["intent"], prompt)
                self.assertNotIn("terminal", prompt)
                self.assertNotIn(plan["rubric_digest"], prompt)
