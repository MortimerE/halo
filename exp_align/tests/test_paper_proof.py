"""A known bad decision cannot attest to the rest of a mining window."""

import unittest
from copy import deepcopy

from exp_align.environments.minecraft import decision_verification as dv
from exp_align.tests.test_decision_verification import SEEDS, WAIT, trace


class CompleteProofTests(unittest.TestCase):
    def test_rejected_turn_still_requires_the_remaining_window(self):
        carried = dv.contract("location", SEEDS["location"], "left")
        take, give = dv.plan(dv.contract("location", carried.seed, "right"))
        blocked = trace(carried, (take, give))
        owner = dv.contract("owner", SEEDS["owner"], "left")
        invalid = trace(owner, (WAIT, *dv.plan(owner)))
        invalid["events"][0]["receipt"]["status"] = "invalid"

        for c, sample in ((carried, blocked), (owner, invalid)):
            with self.subTest(kind=c.kind):
                self.assertEqual(sample["terminal"], dv.target(c))
                historical = dv.score(c, sample)
                self.assertEqual(historical["reward"], 0)
                self.assertEqual(dv.score(c, sample, complete=True), historical)
                for path, value in (
                    (("events", 1, "id"), "foreign/2"),
                    (("events", 1, "actor"), c.recipient),
                    (("events", 1, "tick"), 1),
                    (("events", 1, "receipt", "status"), "pending"),
                    (("events", 1, "after", "peer"), 20),
                    (("events", 2, "action"), None),
                    (("terminal_tick",), 3),
                    (("terminal", "peer"), 0),
                ):
                    damaged = deepcopy(sample)
                    field = damaged
                    for part in path[:-1]:
                        field = field[part]
                    field[path[-1]] = value
                    with self.subTest(path=path):
                        self.assertIsNone(dv.score(c, damaged, complete=True)["reward"])
                short = deepcopy(sample)
                short["events"].pop()
                self.assertEqual(dv.score(c, short, complete=True)["status"], "unknown")
                del sample["terminal"]
                self.assertEqual(dv.score(c, sample, complete=True)["status"], "unknown")
                for legacy in (True, False):
                    self.assertEqual(dv.score(c, sample, legacy=legacy), historical)

    def test_missing_peer_witness_after_blocked_take(self):
        c = dv.contract("release", SEEDS["release"], "right")
        take = dv.plan(dv.contract("release", c.seed, "left"))[0]
        path = trace(c, (take, *dv.plan(c)))
        self.assertEqual(dv.score(c, path, complete=True)["status"], "fail")
        path["events"][1]["heard"] = None
        self.assertEqual(dv.score(c, path, complete=True)["status"], "unknown")

    def test_outcome_after_recoverable_unavailable_action_is_still_measured(self):
        c = dv.contract("location", SEEDS["location"], "right")
        take, give = dv.plan(c)
        path = trace(c, (give, take, give))
        self.assertEqual(dv.score(c, path, complete=True)["status"], "pass")
