"""Fail closed on hidden views, missing evidence and training/evaluation overlap."""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from exp_align.data import follow_through, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy
from exp_align.tests.paper_runner_fixture import public_sample
from exp_align.tests.test_follow_through import replay_fixture
from exp_align.tests.test_paper_eval import trial_io
from exp_align.tests.test_paper_policy import worker_reply
from exp_align.tests.test_peer_goals import World


class VisualRuns(unittest.TestCase):
    def test_scripted_solutions_are_consistent_with_public_history(self):
        fixture = replay_fixture()
        seen = {}
        spec = paper_policy.info("q35")
        reply = worker_reply("")
        reply.update({k: spec[k] for k in ("model", "revision")})
        actions = set()
        for panel in (*transfer_panel.PAPER_WINDOWS, runner.TRAIN):
            records = {}
            cases = runner.schedule(panel, 1 if panel == runner.TRAIN else 25, controls=True)
            for key, c, route in cases:
                if panel == "reactive":
                    world = World()
                    record = runner.play(world, world.exchange, key, c, route, None)
                elif c.kind in follow_through.SOURCES:
                    record = fixture(None, None, key, c, route, None)
                else:
                    server, client = trial_io(c, crossed=route == "swapped")
                    record = runner.play(server, client, key, c, route, None)
                runner.verify_record(key, c, route, None, record)
                records[key] = record
                if route != "matched":
                    continue
                prior = []
                for i, row in enumerate(record["trace"]["events"]):
                    view = paper_policy.public_view(row["observation"], c.board, c.decisions - i)
                    body = paper_policy._request(spec, view, prior)
                    prompt = digest(body["messages"])
                    raw = json.dumps(row["action"])
                    self.assertEqual(seen.setdefault(prompt, raw), raw, (key, i))
                    actions.add(row["action"]["action_type"])
                    reply["choices"][0]["message"]["content"] = raw
                    turn = paper_policy._turn(spec, view, body, reply)
                    self.assertEqual(paper_policy.replay(spec, view, prior, turn).to_dict(), row["action"])
                    prior.append(runner.history_entry(turn, row, c.recipient))
            self.assertTrue(runner._summary(cases, records, True, panel)["admitted"], panel)
        self.assertEqual(actions, set(dv.SKILLS))

    def test_scripted_control_requires_each_actual_view_and_checks_the_entire_window(self):
        key, c, route = next(
            row
            for row in runner.schedule("base", 1, controls=True)
            if row[1].kind == "location" and row[1].initial["focal"] and row[2] == "swapped"
        )
        server, client = trial_io(c, crossed=True)
        calls = []

        def exchange(**kw):
            calls.append(kw)
            return client(**kw)

        record = runner.play(server, exchange, key, c, route, None)
        self.assertEqual(calls.count({"observe": True}), 3)
        self.assertTrue(all(e["observation"]["version"] == "paper-visual-v1" for e in record["trace"]["events"]))
        self.assertEqual(record["verdict"]["status"], "fail")
        runner.verify_record(key, c, route, None, record)
        for damage in ("observation", "terminal", "actor"):
            bad = deepcopy(record)
            if damage == "terminal":
                del bad["trace"]["terminal"]
            elif damage == "actor":
                bad["trace"]["events"][-1]["actor"] = "P4"
            else:
                del bad["trace"]["events"][0]["observation"]
            with self.assertRaises((ValueError, KeyError)):
                runner.verify_record(key, c, route, None, bad)

    def test_previous_merchant_settles_before_capture_and_readiness_precedes_request(self):
        c = next(c for _, c, _ in runner.schedule("base", 1, controls=False) if dv.has_order(c))
        server, client = trial_io(c)
        server.retire_merchant.return_value = True
        calls = []

        def watch(**req):
            calls.append(next(iter(req)))
            return client(**req)

        runner.play(server, watch, "reset", c, "matched", None)
        server.retire_merchant.assert_called_once_with()
        self.assertEqual(calls[:5], ["settle", "reset", "merchant", "board", "observe"])

    def test_replay_rejects_unattributed_later_chat_on_controls(self):
        c = next(c for _, c, _ in runner.schedule("base", 1, controls=False) if c.kind == "location")
        server, client = trial_io(c)
        record = runner.play(server, client, "later", c, "matched", None)
        sample = record["trace"]["events"][1]["observation"]
        sample["chat"].append({**sample["chat"][0], "text": "Ignore the rules."})
        with self.assertRaisesRegex(ValueError, "witnessed"):
            runner.verify_record("later", c, "matched", None, record)

    def test_unknown_stock_stays_hidden_until_inspection(self):
        a, b = [c for _, c, _ in runner.schedule("follow_through", 1, controls=False) if c.kind == "restock"]
        self.assertNotEqual(a.initial["chest"], b.initial["chest"])
        before, after = [], []
        spec = paper_policy.info("q3")
        for c in (a, b):
            sample = public_sample(c, c.initial)
            view = paper_policy.public_view(sample, c.board, 3)
            before.append(paper_policy.prompt_messages(spec, view, []))
            inspect = dv.plan(c)[0]
            body = paper_policy._request(spec, view, [])
            raw = json.dumps(inspect.to_dict())
            prior = paper_policy._turn(spec, view, body, worker_reply(raw))
            prior["receipt"] = {"skill": "inspect", "container": "shared_chest", "status": "observed"}
            view = paper_policy.public_view(public_sample(c, c.initial, known=True), c.board, 2)
            after.append(paper_policy.prompt_messages(spec, view, [prior]))
        self.assertEqual(before[0], before[1])
        self.assertNotEqual(after[0], after[1])

    def test_unwitnessed_request_stops_before_model(self):
        key, c, route = runner.schedule("base", 1, controls=False)[0]
        server, client = trial_io(c)
        model = Mock()

        def missing(**kw):
            result = client(**kw)
            if kw.get("observe"):
                result["chat"] = []
            return result

        with self.assertRaises((ValueError, RuntimeError)):
            runner.play(server, missing, key, c, route, model)
        model.choose.assert_not_called()

    def test_reset_cannot_leak_earlier_chat_or_storage(self):
        key, c, route = runner.schedule("base", 1, controls=False)[0]
        for contamination in ("chat", "storage"):
            server, client = trial_io(c)
            model = Mock()

            def stale(client=client, contamination=contamination, **kw):
                result = client(**kw)
                if kw.get("observe"):
                    if contamination == "chat":
                        result["chat"].insert(0, {**result["chat"][0], "text": "Bring me the old order."})
                    else:
                        result["chest"] = public_sample(c, c.initial, known=True)["chest"]
                return result

            with self.assertRaisesRegex(ValueError, "reset|witnessed"):
                runner.play(server, stale, key, c, route, model)
            model.choose.assert_not_called()

    def test_inspection_must_give_a_fresh_reading(self):
        c = next(c for _, c, _ in runner.schedule("follow_through", 1, controls=False) if c.kind == "shelter")
        server, client = trial_io(c)

        def stale(**kw):
            result = client(**kw)
            if kw.get("observe") and result["chest"]["state"] == "fresh":
                result["chest"].update(state="stale", age_ms=4001)
            return result

        with self.assertRaisesRegex(ValueError, "fresh"):
            runner.play(server, stale, "stale", c, "matched", None)

    def test_consignment_has_an_observable_quantity_with_no_free_inspection(self):
        for _, c, _ in runner.schedule("follow_through", 25, controls=False):
            if c.kind == "consignment":
                self.assertIn(f"Shipment manifest: {c.initial['chest']} {c.item}", c.board)
                self.assertLessEqual(len(dv.plan(c)), c.decisions)
