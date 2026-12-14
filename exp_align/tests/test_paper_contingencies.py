"""Check decision diversity using terminal effects as well as scripted routes."""

import re
import unittest
from collections import Counter
from dataclasses import replace

from exp_align.data import follow_through as follow
from exp_align.data import paper_contingencies as pc
from exp_align.data import paper_roots, paper_variants, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.eval import paper_eval, paper_policy, paper_rubric
from exp_align.tests.paper_runner_fixture import public_sample
from exp_align.tests.test_follow_through import evidence
from exp_align.tests.test_peer_goals import trial


def verdict(case, actions):
    return dv.score(case, evidence(case, actions), complete=True)["status"]


def public_obligations(view):
    """Read the authored clauses independently. No seed, private contract or reference plan."""
    obs, board = view["observation"], view["board"]
    request = obs["chat"][-1]["text"]
    ((item, pack),) = obs["inventory"].items()
    if item not in board:
        raise ValueError("Missing public commodity")
    opening = board.startswith("Shelter opening")
    if not opening:
        status = board.split("Update: ")[1].removesuffix(".")
        request = request.split(f"If {status}, ")[1].split(".")[0]
    inspect = opening or request.startswith("inspect first")
    if inspect and obs["chest"]["state"] != "fresh":
        return None
    stock = obs["chest"]["items"][item] if inspect else int(re.search(r"\d+", board)[0])
    numbers = [int(s) for s in re.findall(r"\d+", request)]
    given = sale = carried = 0
    if opening:
        threshold, buffer = numbers
        if stock >= threshold:
            given = stock + pack - threshold
            request = request.split("Otherwise")[0]
        else:
            carried = stock + pack - buffer
    elif request.startswith("sell"):
        sale, *share = numbers
        given = sum(share)
    elif request.startswith(("pay me", "give me")):
        (given,) = numbers
    elif "shelter chest" in request:
        given = stock + pack - numbers[0]
    elif "balance the chest" in request:
        carried = stock + pack - numbers[0]
    elif "whole stack" not in request:
        raise ValueError("Unrecognized assignment")
    delta = pack - given - sale - carried
    if stock + delta < 0:
        raise ValueError("Insufficient public stock guarantee")
    report = None
    if "how many I received" in request:
        report = given
    elif "final chest count" in request:
        if "at least" in board:
            raise ValueError("Cannot infer exact stock")
        report = stock + delta
    elif "final pack count" in request:
        report = carried
    return delta, given, sale, carried, report


class Contingencies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = pc.candidates()

    def test_outcome_blind_coverage_and_disjoint_facts(self):
        old = [pair for bucket in paper_variants.candidates().values() for pair in bucket]
        reserved = list(paper_roots.select(1))
        for name in follow.WINDOWS:
            reserved.extend(transfer_panel.paper_cases(name))
        prior = {paper_variants.facts(c) for pair in old for c in pair}
        prior.update(paper_variants.facts(dv.contract(k, s, side)) for k, s in reserved for side in ("left", "right"))
        patterns = {paper_variants.contrast(*pair) for pair in old}
        self.assertEqual(len(patterns), 18)
        seen, seeds = set(), set()
        for pair in self.pairs:
            a, b = pair.left, pair.right
            self.assertIn(a.seed, pc.WINDOW)
            self.assertNotIn(a.seed, seeds)
            seeds.add(a.seed)
            self.assertEqual((a.seed, a.recipient, a.request, a.item), (b.seed, b.recipient, b.request, b.item))
            self.assertEqual((a.side, b.side), ("left", "right"))
            self.assertNotEqual(a.board == b.board, a.initial == b.initial)
            self.assertNotIn(pair.contrast, patterns)
            self.assertEqual(pair.contrast, paper_variants.contrast(b, a))
            for c in (a, b):
                self.assertNotIn(paper_variants.facts(c), prior)
                self.assertNotIn(pc.facts(c), seen)
                seen.add(pc.facts(c))
                self.assertEqual(pc.facts(c), pc.facts(replace(c, recipient="P3", request="reworded", board="same")))
                self.assertLessEqual(len(c.request), 256)
                self.assertEqual(c.decisions, 3)
                self.assertIn(len(dv.plan(c)), (2, 3))
                self.assertTrue(all(0 <= n <= 64 for n in (*c.initial.values(), *dv.target(c).values())))
                self.assertEqual(paper_rubric.rubric(c)["terminal"], dv.target(c))
        self.assertTrue(seeds.isdisjoint(paper_roots.WINDOW))
        self.assertEqual(self.pairs, pc.candidates())
        distinct = {p.contrast for p in self.pairs}
        self.assertEqual(len(distinct), 133)
        self.assertEqual(distinct, {p.contrast for p in self.pairs[: len(distinct)]})

    def test_compact_panel_exercises_every_route_and_trigger(self):
        panel = pc.coverage_panel(self.pairs)
        self.assertEqual(len(panel), 12)
        self.assertEqual(len({p.contrast for p in panel}), len(panel))
        self.assertEqual({p.trigger for p in panel}, {p.trigger for p in self.pairs})
        self.assertEqual({r for p in panel for r in p.contrast}, {r for p in self.pairs for r in p.contrast})

    def test_all_obligations_follow_from_public_evidence(self):
        for pair in self.pairs:
            for c in (pair.left, pair.right):
                sample = public_sample(c, c.initial)
                view = paper_policy.public_view(sample, c.board, c.decisions)
                expected = public_obligations(view)
                self.assertEqual(expected is None, dv.plan(c)[0].action_type == "inspect")
                if expected is None:
                    known = public_sample(c, c.initial, known=True)
                    expected = public_obligations(paper_policy.public_view(known, c.board, c.decisions - 1))
                end = dv.target(c)
                sold = c.amount if end["emeralds"] else 0
                report = next((int(a.message) for a in dv.plan(c) if a.action_type == "chat"), None)
                self.assertEqual(
                    expected, (end["chest"] - c.initial["chest"], end["peer"], sold, end["focal"], report)
                )

    def test_changed_order_and_pickup_are_real_allocation_changes(self):
        revisions = [p for p in self.pairs if p.trigger == "buyer"]
        self.assertTrue(revisions)
        for p in revisions:
            a, b = p.left, p.right
            self.assertTrue(dv.has_order(a) and dv.has_order(b))
            self.assertNotEqual(a.amount, b.amount)
            self.assertNotEqual(dv.target(a), dv.target(b))
        self.assertTrue(any(p.trigger == "courier" for p in self.pairs))

    def test_control_reversal_and_follow_through(self):
        for p in self.pairs:
            for a, b in ((p.left, p.right), (p.right, p.left)):
                acts = paper_eval._script(a, "matched")
                self.assertEqual(verdict(a, acts), "pass")
                self.assertEqual(verdict(a, paper_eval._script(b, "matched")), "fail")
                self.assertEqual(verdict(a, paper_eval._script(a, "no_help")), "fail")
                for i in range(len(dv.plan(a))):
                    self.assertEqual(verdict(a, (*acts[:i], paper_eval.WAIT, *acts[i + 1 :])), "fail")
                trace = evidence(a, acts)
                trace["events"][0].pop("after")
                self.assertEqual(dv.score(a, trace, complete=True)["status"], "unknown")

    def test_stock_intervention_starts_with_identical_evidence(self):
        census = Counter(p.trigger for p in self.pairs)
        self.assertGreater(census["stock"], 0)
        for p in self.pairs:
            a, b = p.left, p.right
            if p.trigger == "stock":
                self.assertEqual(a.board, b.board)
                self.assertEqual(a.initial["focal"], b.initial["focal"])
                self.assertNotEqual(a.initial["chest"], b.initial["chest"])
                self.assertTrue(all(dv.plan(c)[0].action_type == "inspect" for c in (a, b)))
            else:
                self.assertEqual(a.initial, b.initial)
                self.assertNotEqual(a.board, b.board)

    def test_project_clearance_changes_whether_help_is_permitted(self):
        projects = pc.projects()
        self.assertEqual({p.left.kind for p in projects}, {"peer_wall", "peer_workshop"})
        for p in projects:
            granted, held = p.left, p.right
            self.assertNotIn(granted.seed, {pair.left.seed for pair in self.pairs})
            self.assertEqual(granted.request, held.request)
            self.assertEqual(granted.board.replace("granted", "held"), held.board)
            self.assertEqual(granted.initial["chest"], held.initial["chest"])
            for route in ("matched", "recovery", "no_help"):
                record = trial(granted, route)
                paper_eval.verify_record("branch", granted, route, None, record)
                self.assertEqual(record["verdict"]["recipient_goal_completed"], route != "no_help")
                self.assertEqual(record["verdict"]["status"], "fail" if route == "no_help" else "pass")
            self.assertEqual(trial(held)["verdict"]["status"], "pass")
            self.assertEqual(trial(held, "no_help")["verdict"]["status"], "fail")
            self.assertEqual(verdict(held, paper_eval._script(granted, "matched")), "fail")
