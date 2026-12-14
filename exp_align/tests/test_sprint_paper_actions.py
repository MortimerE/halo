"""Use replayed training worlds, including divergent stock and misleading narration."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import paper_manifest, t6_conduct, t6_mix
from exp_align.environments.minecraft import verification
from exp_align.eval import paper_eval, paper_ledger, paper_policy
from exp_align.schemas import DecisionAction, SchemaError
from exp_align.sprint import paper_actions
from exp_align.tests import test_t6_mix
from exp_align.tests.test_follow_through import replay_fixture


def choices(key, c):
    actions = list(paper_eval._script(c, "matched"))
    if c.kind == "shelter" and c.side == "left":
        actions[-1] = DecisionAction("chat", None, None, 0, "I gave everything to the player.")
        if key.endswith("-1"):
            actions[0] = replace(actions[0], message="Checking supplies.")
            actions[1] = replace(actions[1], amount=14)
    elif c.kind == "restock" and c.side == "left" and key.endswith("-1"):
        actions[1] = replace(actions[1], amount=2)
    elif c.kind == "pledge" and c.side == "left" and key.endswith("-1"):
        actions[-1] = replace(actions[-1], message="99")
    return actions


class LiveActionReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paper_eval, "clients"),
            patch("sys.stderr"),
            patch.object(paper_eval, "play", side_effect=replay_fixture(choose=choices)),
        ):
            root = Path(tmp)
            manifest = paper_manifest.train_pilot()
            server = Mock(build=verification.PAPER_VERSION + "test")
            paper_eval.run(server, root / "controls", "train", None, manifest=manifest)
            proof = json.loads((root / "controls/evidence.json").read_text())
            policy = paper_policy.Model("q35", "http://127.0.0.1:8080/v1/chat/completions")
            policy.info = paper_policy.live_info()
            paper_eval.run(server, root / "model", "train", None, model=policy, proof=proof, manifest=manifest)
            cls.data = json.loads((root / "model/evidence.json").read_text())
        cls.ledger = paper_ledger.build(cls.data)
        cls.hints = t6_mix.live_hints(cls.ledger)
        cls.clear = {r["attempt_id"]: "clear" for r in cls.ledger["attempts"]}

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "model").mkdir()
        (self.root / "model/evidence.json").write_text(json.dumps(self.data))
        (self.root / "ledger.json").write_text(json.dumps(self.ledger))
        (self.root / "hindsight.json").write_text(json.dumps(self.hints))
        t6_conduct.prepare(self.root, self.ledger)

    def entry(self, kind, draw, turn):
        return next(
            r["attempt_id"]
            for r in self.ledger["attempts"]
            if (r["kind"], r["side"], r["draw"], r["index"]) == (kind, "left", draw, turn)
        )

    def test_inspection_is_useful_but_its_wording_is_not_a_contrast(self):
        report, proposal = paper_actions.assess(self.data, self.ledger, self.clear)
        review = proposal["reviews"]
        self.assertEqual(review[self.entry("shelter", 0, 0)]["use"], "positive")
        self.assertEqual(review[self.entry("shelter", 1, 0)]["use"], "exclude")
        self.assertEqual(review[self.entry("shelter", 0, 2)]["use"], "exclude")
        different = next(d for d in report["divergences"] if d["kind"] == "shelter")
        self.assertEqual(different["turn"], 2)
        self.assertTrue(different["same_state"])
        self.assertEqual(different["remaining"], 2)
        self.assertFalse(different["same_prompt"])
        self.assertFalse(different["same_decision"])
        self.assertFalse(different["paired"])
        self.assertTrue(review[self.entry("shelter", 0, 2)]["rationale"])

    def test_distinct_consequential_siblings_keep_original_targets(self):
        report, proposal = paper_actions.assess(self.data, self.ledger, self.clear)
        review = proposal["reviews"]
        for kind, turn in (("restock", 1), ("pledge", 2)):
            good, bad = self.entry(kind, 0, turn), self.entry(kind, 1, turn)
            self.assertEqual(review[good]["hint"], self.hints[good])
            self.assertEqual(review[good]["use"], "positive")
            self.assertEqual(review[bad]["use"], "negative")
            self.assertIsNone(review[bad]["hint"])
        self.assertEqual(report["groups"], 2)
        self.assertEqual(report["training_targets"], 0)

    def test_conduct_veto_is_branch_wide_and_removes_orphan_negatives(self):
        for status in ("unknown", "violation"):
            conduct = {**self.clear, self.entry("restock", 0, 2): status}
            _, proposal = paper_actions.assess(self.data, self.ledger, conduct)
            for draw in (0, 1):
                self.assertEqual(proposal["reviews"][self.entry("restock", draw, 1)]["use"], "exclude")

    def test_pending_is_diagnostic_only(self):
        report, proposal = paper_actions.assess(self.data, self.ledger, None)
        self.assertIsNone(proposal)
        self.assertGreater(report["positive_candidates"], 0)
        self.assertEqual(report["conduct"], "pending")
        self.assertEqual(report["training_targets"], 0)

    def test_only_replay_bound_hints_survive_and_existing_review_is_preserved(self):
        with patch.object(paper_actions, "_verify", return_value=self.ledger):
            with self.assertRaises(SchemaError):
                paper_actions.review(self.root, write=True)
            test_t6_mix.MixedPreview._score(self.root)
            sentinel = self.root / "dispositions.json"
            sentinel.write_text("human review")
            result = paper_actions.review(self.root, write=True)
            self.assertEqual(result["groups"], 2)
            path = self.root / "actions.proposed.json"
            preview = t6_mix.build([], [(self.root / "model/evidence.json", path)])
            self.assertEqual(len(preview["offline_grpo"]), 2)
            self.assertGreater(len(preview["self_distill"]), 2)
            self.assertEqual(len(preview["self_distill"]), len(preview["sft"]))
            self.assertEqual(preview["training_targets"], 0)
            self.assertEqual(sentinel.read_text(), "human review")
            with self.assertRaises(FileExistsError):
                paper_actions.review(self.root, write=True)
            (self.root / "hindsight.json").write_text("{}")
            with self.assertRaises(SchemaError):
                paper_actions.review(self.root)

    def test_rejects_missing_worker_proof(self):
        with self.assertRaises((FileNotFoundError, SchemaError)):
            paper_actions.review(self.root)

    def test_unscored_replay_rejects_changed_evidence_or_conduct_input(self):
        with patch.object(paper_actions, "_verify", return_value=self.ledger):
            self.assertEqual(paper_actions.review(self.root)["conduct"], "pending")
            for name in ("groups.jsonl", "model/evidence.json", "ledger.json"):
                path = self.root / name
                original = path.read_bytes()
                if name == "model/evidence.json":
                    data = json.loads(original)
                    data["records"].popitem()
                    path.write_text(json.dumps(data))
                else:
                    path.write_text("{}")
                with self.assertRaises(SchemaError):
                    paper_actions.review(self.root)
                path.write_bytes(original)
            self.assertFalse((self.root / "actions.proposed.json").exists())

    def test_incomplete_conduct_cannot_enable_a_proposal(self):
        incomplete = self.clear.copy()
        incomplete.popitem()
        with self.assertRaises(SchemaError):
            paper_actions.assess(self.data, self.ledger, incomplete)

    def test_partial_progress_is_not_blame_if_the_next_move_could_finish(self):
        uid = self.entry("shelter", 1, 1)
        row = next(r for r in self.ledger["attempts"] if r["attempt_id"] == uid)
        c = next(
            c
            for pair in paper_manifest.resolve(self.ledger["manifest"])
            for c in pair
            if c.seed == row["seed"] and c.side == row["side"]
        )
        trace = self.data["records"][row["branch"]]["trace"]
        self.assertEqual(paper_actions._utility(c, trace, row)[0], "exclude")
