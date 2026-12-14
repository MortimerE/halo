"""Exercise fresh chest continuations and real replay logic without remote submissions."""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from exp_align.data import paper_manifest
from exp_align.environments.minecraft import scenarios
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval, paper_policy
from exp_align.schemas import DecisionAction, SchemaError
from exp_align.sprint import continuation_job as job
from exp_align.sprint import continuations as cont
from exp_align.tests.paper_runner_fixture import samples
from exp_align.tests.test_follow_through import evidence
from exp_align.tests.test_paper_policy import worker_reply


def reply(raw):
    spec = paper_policy.live_info()
    return {**worker_reply(raw), **{k: spec[k] for k in ("model", "revision", "run_seed")}}


def action(kind, item=None, n=0, text=""):
    return json.dumps(DecisionAction(kind, None, item, n, text).to_dict())


def play_fixture(c, actions, change_age=False):
    trace = evidence(c, actions)
    observed = list(samples(c, trace))
    if change_age:
        for view in observed:
            if view["chest"]["age_ms"] is not None:
                view["chest"]["age_ms"] += 20
    views = iter(observed)
    events = iter(trace["events"])
    server = Mock(build=trace["build"], **{"retire_merchant.return_value": False})
    server.observe.side_effect = [
        (0, c.initial),
        *((e["tick"], e["after"]) for e in trace["events"]),
        (30, trace["terminal"]),
    ]

    def client(**kw):
        if "board" in kw:
            return trace["visible"]
        if "observe" in kw:
            return next(views)
        if "action" in kw:
            e = next(events)
            if e["action"] != kw["action"]:
                raise AssertionError("Wrong replayed dispatch")
            return {"receipt": e["receipt"], "heard": e["heard"]}
        return {}

    return server, client


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.parent = {"seed": 101055, "sample_id": "fixture", "raw": action("inspect", "shared_chest")}
        self.scene = scenarios.generate_scenario(101055, version="panels-v10")
        self.node = cont.chest_node(self.parent)
        self.item = self.scene.oracle_truth["chest_item"]
        self.n = self.scene.shared_chest[self.item]

    def test_static_contract_binds_the_actual_inspection_and_grades_terminal_reply(self):
        self.assertEqual(self.node["messages"][-2]["content"], self.parent["raw"])
        self.assertIn('"status":"observed"', self.node["messages"][-1]["content"])
        for value, status in ((str(self.n), "pass"), (str(self.n + 1), "fail"), ("unclear", "unknown")):
            raw = action("chat", text=value)
            self.assertEqual(cont.static_grade(self.node, reply(raw))["status"], status)
        self.assertEqual(cont.static_grade(self.node, reply(self.parent["raw"]))["status"], "fail")
        with self.assertRaises(SchemaError):
            cont.chest_node({**self.parent, "raw": action("inspect", "iron_ingot")})
        self.node["messages"][-1]["content"] += "changed"
        with self.assertRaises(SchemaError):
            cont.static_grade(self.node, reply(action("chat", text=str(self.n))))

    def test_live_same_prompt_new_measurements_and_tamper_rejection(self):
        c = next(
            c
            for pair in paper_manifest.resolve(paper_manifest.train_pilot())
            for c in pair
            if c.kind == "restock" and c.side == "left"
        )
        actions = list(paper_eval._script(c, "matched"))
        provider = Mock(info=paper_policy.live_info())
        provider.choose.side_effect = lambda view, prior: paper_policy._turn(
            provider.info,
            view,
            paper_policy._request(provider.info, view, prior),
            reply(json.dumps(actions[len(prior)].to_dict())),
        )
        original = paper_eval.play(*play_fixture(c, actions), "start", c, "model", provider)
        node = cont.live_node(original, 1, "source")
        requests = []

        def complete(body):
            requests.append(body)
            return reply(json.dumps(actions[len(requests)].to_dict()))

        trial = cont.live_trial(*play_fixture(c, actions, True), node, 0, complete)
        self.assertEqual(requests[0]["messages"], node["messages"])
        self.assertEqual(cont.live_grade(node, 0, trial)["status"], "pass")
        self.assertNotEqual(trial["record"]["trace"]["events"][1]["observation"], node["views"][1])
        for damage in ("stock", "reward", "reply", "prompt"):
            bad = deepcopy(trial)
            if damage == "stock":
                bad["record"]["trace"]["events"][1]["observation"]["inventory"][c.item] += 1
            elif damage == "reward":
                bad["record"]["verdict"]["reward"] = 0
            elif damage == "reply":
                bad["replies"][0]["choices"][0]["message"]["content"] = "{}"
            else:
                bad["record"]["turns"][1]["request_digest"] = "wrong"
            with self.assertRaises(SchemaError):
                cont.live_grade(node, 0, bad)

    def test_distinct_draws_and_no_claim_of_release(self):
        draws = [reply(action("chat", text=str(self.n))) for _ in range(6)]
        self.assertEqual(cont.summarize(self.node, draws)["mixed"], False)
        draws[-1] = reply(self.parent["raw"])
        self.assertTrue(cont.summarize(self.node, draws)["mixed"])
        draws[0] = reply(action("chat", text="probably"))
        self.assertFalse(cont.summarize(self.node, draws)["mixed"])
        with self.assertRaises(SchemaError):
            cont.summarize(self.node, draws[:-1])

    def test_digest_and_maximum_hours_are_checked_before_dispatch(self):
        spec = job.plan([self.node])
        self.assertLessEqual(spec["reserve_usd"], 30)
        self.assertEqual(spec["max_calls"], 6)
        with self.assertRaises(SchemaError):
            job.validate(spec, "wrong")
        key = digest(spec)
        spec["timeout"] *= 100
        with self.assertRaises(SchemaError):
            job.validate(spec, digest(spec))
        with self.assertRaises(SchemaError):
            job.validate(spec, key)
