"""Local verification of the attached Qwen worker, without network or inference."""

import unittest
from queue import Empty
from unittest.mock import Mock, patch

from exp_align.infra import paper_baseline as pb
from exp_align.tests.test_paper_policy import action, request, worker_reply


class Session(unittest.TestCase):
    def test_train_panel_has_its_own_bounded_worker(self):
        plan = pb.plan("train")
        self.assertEqual((plan["panel"], plan["max_model_calls"], plan["trials"]), ("train", 60, 20))
        self.assertEqual(plan["model"], pb.plan()["model"])
        self.assertEqual((plan["draws_per_side"], plan["pairs_per_kind"]), (2, 1))
        with self.assertRaises(ValueError):
            pb.plan("follow_through")
        with self.assertRaises(ValueError):
            pb.check_budget(1.49, "train")
        pb.check_budget(1.50, "train")
        q = Mock()
        q.get.side_effect = [(i, {"messages": []}) for i in range(61)]
        with patch("exp_align.eval.paper_worker.Worker") as worker:
            self.assertEqual(pb.serve(q, "train"), 60)
            self.assertEqual(worker.return_value.complete.call_count, 60)
            self.assertEqual(q.get.call_count, 60)
        model = pb.Attached(q, "train")
        model.index = 60
        with self.assertRaises(RuntimeError):
            model.choose(request(), [])

    def test_train_requires_matching_controls_before_spending(self):
        with (
            patch.object(pb, "application", side_effect=AssertionError("Unexpected worker")),
            self.assertRaises(ValueError),
        ):
            pb.run(Mock(build="x"), {"build": "old"}, Mock(exists=lambda: False), 1.50, "train")

    def test_bounds_and_version(self):
        plan = pb.plan()
        self.assertEqual((plan["max_model_calls"], plan["trials"]), (30, 10))
        self.assertEqual(plan["model"]["model"], "Qwen/Qwen3.5-4B")
        for remaining in (float("nan"), float("inf"), 0.49, -1):
            with self.assertRaises(ValueError):
                pb.check_budget(remaining)
        with self.assertRaises(ValueError):
            pb.runner._check_controls({"build": "local", "plan": {"version": "paper-reversals-v1"}}, plan, "local")

    def test_queue_only_gets_public_requests_and_has_a_hard_stop(self):
        q = Mock()
        q.get.side_effect = [(i, {"messages": []}) for i in range(31)]
        with patch("exp_align.eval.paper_worker.Worker") as worker:
            worker.return_value.complete.return_value = {"generated": True}
            self.assertEqual(pb.serve(q), 30)
            worker.assert_called_once_with("q35")
            self.assertEqual(worker.return_value.complete.call_count, 30)
            self.assertEqual(q.get.call_count, 30)
            self.assertEqual(q.put.call_count, 31)
        q.get.side_effect = [None]
        with patch("exp_align.eval.paper_worker.Worker"), self.assertRaises(TimeoutError):
            pb.serve(q)
        q.get.side_effect = Empty
        with self.assertRaises(TimeoutError):
            pb.receive(q, "ready")
        with (
            patch.object(pb, "application", side_effect=AssertionError("Unexpected worker")),
            self.assertRaises(ValueError),
        ):
            pb.run(Mock(build="x"), {"build": "old"}, Mock(exists=lambda: False), 0.5)

    def test_reply_binding_and_sequence(self):
        q = Mock()
        model = pb.Attached(q)
        body = pb.paper_policy._request(model.info, request(), [])
        reply = worker_reply(action())
        reply.update({k: model.info[k] for k in ("model", "revision")})
        q.get.return_value = (0, reply)
        turn = model.choose(request(), [])
        self.assertEqual(q.put.call_args.args[0], (0, body))
        self.assertEqual(pb.paper_policy.replay(model.info, request(), [], turn).amount, 7)
        with self.assertRaises(RuntimeError):
            model.choose(request(), [])
        model.index = 30
        with self.assertRaises(RuntimeError):
            model.choose(request(), [])
        self.assertEqual(q.put.call_count, 2)
