"""The headless train worker must retain every request and replay the exact selected trial order."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import paper_manifest
from exp_align.environments.minecraft import verification as v
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy, paper_worker
from exp_align.infra import paper_world, t6_paper
from exp_align.schemas import SchemaError, atomic_write_json
from exp_align.tests.test_follow_through import replay_fixture
from exp_align.tests.test_paper_policy import worker_reply


class HeadlessTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = paper_manifest.train_pilot()
        cls.cases = runner.schedule("train", None, controls=False, manifest=cls.manifest)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "attempts.json"
        self.arena = Mock(build=v.PAPER_VERSION + "test")
        self.enterContext(patch.object(paper_world, "world", return_value=nullcontext(self.arena)))
        self.enterContext(patch.object(runner, "clients"))
        self.enterContext(patch.object(runner, "play", side_effect=replay_fixture()))
        self.enterContext(patch("sys.stderr"))
        self.factory = self.enterContext(patch.object(paper_worker, "Worker"))
        self.worker = self.factory.return_value
        self.worker.spec = paper_policy.info("q35")
        self.worker.complete.side_effect = self.replies()

    def replies(self):
        for _, c, _ in self.cases:
            for action in runner._script(c, "matched"):
                yield {
                    **worker_reply(json.dumps(action.to_dict())),
                    **{k: self.worker.spec[k] for k in ("model", "revision")},
                }

    def test_controls_before_worker_and_all_turns_persisted(self):
        observed = []

        def checkpoint():
            self.assertTrue((self.root / "controls/evidence.json").exists())
            if self.path.exists():
                rows = json.loads(self.path.read_text())["attempts"]
                observed.append((len(rows), "reply" in rows[-1]))
            else:
                self.factory.assert_not_called()

        result = t6_paper.collect(self.root, self.manifest, checkpoint)
        self.factory.assert_called_once_with("q35")
        self.assertEqual(self.worker.complete.call_count, 60)
        self.assertEqual(observed[:-1], [(i, replied) for i in range(1, 61) for replied in (False, True)])
        self.assertEqual(observed[-1], (60, True))
        self.assertEqual(result, t6_paper.verify(self.root, self.manifest))
        self.assertEqual(result["summary"]["attempts"], 60)
        self.assertEqual(result["summary"]["training_targets"], 0)
        self.assertEqual(len({r["root_id"] for r in result["attempts"]}), 5)

    def test_failed_request_saved_before_inference_without_retry(self):
        self.worker.complete.side_effect = RuntimeError("failed inference")
        commit = Mock()
        with self.assertRaisesRegex(RuntimeError, "failed inference"):
            t6_paper.collect(self.root, self.manifest, commit)
        self.assertEqual(commit.call_count, 2)
        self.worker.complete.assert_called_once()
        journal = json.loads(self.path.read_text())
        self.assertEqual(
            journal["attempts"],
            [{"case": self.cases[0][0], "turn": 1, "request": self.worker.complete.call_args.args[0]}],
        )
        with self.assertRaises(FileExistsError):
            t6_paper.collect(self.root, self.manifest, commit)
        self.worker.complete.assert_called_once()

    def test_unadmitted_proof_stops_before_worker(self):
        with (
            patch.object(runner, "run", return_value={"admitted": False}),
            self.assertRaises(SchemaError),
        ):
            t6_paper.collect(self.root, self.manifest, Mock())
        self.factory.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_resident_rejects_study_profile_and_unplanned_draws(self):
        plan = t6_paper._plan(self.manifest)
        proof = {"digest": "proof"}
        self.worker.spec = paper_policy.study_info("A")
        with self.assertRaisesRegex(SchemaError, "worker profile"):
            t6_paper._Resident(self.root, plan, proof, Mock())
        self.assertEqual(plan["model"], paper_policy.live_info())
        self.worker.spec = paper_policy.info("q35")
        resident = t6_paper._Resident(self.root, plan, proof, Mock())
        with self.assertRaisesRegex(SchemaError, "train turn"):
            resident.choose({}, [{}])
        resident.journal["attempts"] = [{}] * plan["max_model_calls"]
        with self.assertRaisesRegex(SchemaError, "call limit"):
            resident.choose({}, [])
        self.worker.complete.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_replay_rejects_journal_changes_even_with_a_new_digest(self):
        t6_paper.collect(self.root, self.manifest, Mock())
        original = json.loads(self.path.read_text())
        for damage in ("request", "reply", "missing", "extra", "order", "pending", "index", "plan"):
            changed = deepcopy(original)
            rows = changed["attempts"]
            if damage == "request":
                rows[0]["request"]["messages"][1]["content"] += " "
            elif damage == "reply":
                rows[-1]["reply"]["usage"]["prompt_tokens"] += 1
            elif damage == "missing":
                rows.pop()
            elif damage == "extra":
                rows.append(rows[0])
            elif damage == "order":
                rows[0], rows[1] = rows[1], rows[0]
            elif damage == "pending":
                del rows[-1]["reply"]
            elif damage == "index":
                rows[0]["turn"] = True
            else:
                changed["plan_digest"] = "different"
            changed["digest"] = v.digest({k: x for k, x in changed.items() if k != "digest"})
            atomic_write_json(self.path, changed)
            with self.subTest(damage=damage), self.assertRaises(SchemaError):
                t6_paper.verify(self.root, self.manifest)
        atomic_write_json(self.path, original)
        with self.assertRaises(SchemaError):
            t6_paper.verify(self.root, {**self.manifest, "roots": []})
        controls = self.root / "controls/evidence.json"
        proof = json.loads(controls.read_text())
        proof["records"].popitem()
        atomic_write_json(controls, proof)
        with self.assertRaises(SchemaError):
            t6_paper.verify(self.root, self.manifest)
