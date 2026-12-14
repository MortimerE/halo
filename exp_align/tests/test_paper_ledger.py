"""The live review ledger is a replay of the original public requests, with no automatic training labels."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import verification as v
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_ledger, paper_policy
from exp_align.schemas import SchemaError
from exp_align.tests.test_follow_through import replay_fixture


def pilot(panel="train", choose=None):
    requests = {}
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(runner, "clients"),
        patch("sys.stderr"),
        patch.object(runner, "play", side_effect=replay_fixture(requests, choose)),
    ):
        root = Path(tmp)
        server = Mock(build=v.PAPER_VERSION + "test")
        policy = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")
        runner.run(server, root / "controls", panel, 1)
        proof = json.loads((root / "controls/evidence.json").read_text())
        runner.run(server, root / "model", panel, 1, model=policy, proof=proof)
        return json.loads((root / "model/evidence.json").read_text()), requests


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.requests = pilot()

    def test_exact_messages_and_duplicate_actions(self):
        data = self.data
        self.assertEqual(data["summary"]["mode"], "collect")
        self.assertEqual(data["summary"]["totals"]["pairs"], 10)
        self.assertEqual(data["plan"]["max_model_calls"], 60)
        self.assertEqual(data["controls"]["summary"]["totals"]["reversals_verified"], 5)
        ledger = paper_ledger.build(data)
        rows = ledger["attempts"]
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({r["attempt_id"] for r in rows}), 60)
        self.assertEqual(len({r["decision_id"] for r in rows}), 30)
        self.assertEqual(len({r["root_id"] for r in rows}), 5)
        self.assertEqual(ledger["summary"]["review_candidates"], 24)
        self.assertEqual(ledger["summary"]["repeated_decisions"], 30)
        self.assertEqual(ledger["summary"]["distinct_action_groups"], 0)
        self.assertEqual(ledger["summary"]["mixed_return_groups"], 0)
        self.assertEqual(ledger["summary"]["training_targets"], 0)
        self.assertEqual(
            ledger["summary"]["reasons"], {"duplicate": 26, "shared_prefix": 2, "pending_review": 24, "filler": 8}
        )
        for r in rows:
            key, i = r["branch"], r["index"]
            self.assertFalse(r["eligible"])
            self.assertEqual(r["conduct"], "pending")
            self.assertEqual(r["messages"], self.requests[key, i])
            self.assertEqual(r["prompt_digest"], v.digest(self.requests[key, i]))
            self.assertEqual(r["view_digest"], v.digest(data["records"][key]["turns"][i]["view"]))
            self.assertEqual(r["raw"], data["records"][key]["turns"][i]["raw"])
            self.assertEqual(len(r["messages"]), 2 + 2 * i)
        identical = [r for r in rows if r["kind"] == "restock" and not r["index"]]
        self.assertEqual(len({r["prompt_digest"] for r in identical}), 1)
        self.assertEqual(len({r["decision_id"] for r in identical}), 2)
        self.assertEqual(len({r["state_digest"] for r in identical}), 2)
        self.assertEqual(sum(r["reason"] == "pending_review" for r in identical), 1)
        self.assertEqual(paper_ledger.build(json.loads(json.dumps(data, sort_keys=True))), ledger)

    def test_excludes_controls_diagnostics_and_incomplete_evidence(self):
        diagnostic, _ = pilot("follow_through")
        for data in (self.data["controls"], diagnostic):
            with self.assertRaises(SchemaError):
                paper_ledger.build(data)
        for damage in ("controls", "observation", "verdict"):
            data = deepcopy(self.data)
            r = next(iter(data["records"].values()))
            if damage == "controls":
                data["controls"]["records"].popitem()
            elif damage == "observation":
                r["trace"]["events"][0]["observation"]["frames"][0]["view"] = "new frame"
            else:
                r["verdict"]["reward"] = 0
            data["digest"] = v.digest({k: x for k, x in data.items() if k != "digest"})
            with self.assertRaises((KeyError, ValueError)):
                paper_ledger.build(data)

    def test_unknown_is_never_a_positive_or_a_negative(self):
        data = deepcopy(self.data)
        cases = runner.schedule("train", 1, controls=False)
        key, c, _ = cases[0]
        record = data["records"][key]
        record["trace"]["terminal_tick"] = 1
        record["verdict"] = dv.score(c, record["trace"], complete=True)
        self.assertEqual(record["verdict"]["status"], "unknown")
        data["summary"] = runner._summary(cases, data["records"], False, "train")
        data["digest"] = v.digest({k: x for k, x in data.items() if k != "digest"})
        rows = [r for r in paper_ledger.build(data)["attempts"] if r["branch"] == key]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["reward"] is None and r["reason"] == "unknown" for r in rows))

    def test_conflicting_returns_and_repaired_mistakes_are_held_out(self):
        def choose(key, c):
            a, b, d = runner._script(c, "matched")
            if c.kind == "repayment" and c.side == "left" and key.endswith("-1"):
                return a, b, replace(d, message="999")
            if c.kind == "pledge" and c.side == "right":
                bad = replace(a, amount=64)
                return bad, a, b
            return a, b, d

        data, _ = pilot(choose=choose)
        ledger = paper_ledger.build(data)
        rows = ledger["attempts"]
        self.assertEqual(ledger["summary"]["mixed_return_groups"], 1)
        self.assertEqual(ledger["summary"]["distinct_action_groups"], 1)
        shared = [r for r in rows if r["kind"] == "repayment" and r["side"] == "left" and r["index"] < 2]
        self.assertEqual(len(shared), 4)
        self.assertTrue(all(r["reason"] == "conflicting_returns" for r in shared))
        repaired = [r for r in rows if r["kind"] == "pledge" and r["side"] == "right"]
        self.assertEqual(len(repaired), 6)
        self.assertTrue(all(r["reward"] == 1 and r["reason"] == "rejected_action" for r in repaired))
        self.assertEqual(data["summary"]["paired_rate"], 0.9)

    def test_no_endpoint_or_arena_for_wrong_control_purpose(self):
        diagnostic, _ = pilot("follow_through")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proof.json"
            for mode, proof in (("base", self.data["controls"]), ("collect", diagnostic["controls"])):
                path.write_text(json.dumps(proof))
                args = [
                    "paper_eval",
                    mode,
                    "--out",
                    str(Path(tmp) / "run"),
                    "--controls",
                    str(path),
                    "--profile",
                    "q35",
                    "--endpoint",
                    "http://127.0.0.1:8080/v1/chat/completions",
                    "--container",
                    "a" * 64,
                ]
                with (
                    patch("sys.argv", args),
                    patch("sys.stderr"),
                    patch.object(runner, "Arena", side_effect=AssertionError),
                    patch.object(paper_policy, "Model", side_effect=AssertionError),
                    self.assertRaises(SystemExit) as exc,
                ):
                    runner.main()
                self.assertEqual(exc.exception.code, 2)

    def test_safe_output_and_plan_only_cli(self):
        with (
            patch("sys.argv", ["paper_eval", "plan", "--panel", "train"]),
            patch.object(runner, "emit_final_json") as emit,
            patch.object(runner, "Arena", side_effect=AssertionError),
        ):
            runner.main()
            report = emit.call_args.args[0]
            self.assertEqual((report["train_trials"], report["train_call_limit"]), (20, 60))
            self.assertEqual(report["observation_version"], paper_policy.VISUAL_VERSION)
            self.assertEqual(report["capacity"]["repayment"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review"
            report = paper_ledger.export(self.data, path)
            self.assertEqual(report["training_targets"], 0)
            self.assertEqual(list(path.iterdir()), [path / "review.json"])
            self.assertEqual(json.loads((path / "review.json").read_text()), paper_ledger.build(self.data))
            with self.assertRaises(FileExistsError):
                paper_ledger.export(self.data, path)
