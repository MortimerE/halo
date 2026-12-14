"""A train proof must reverse the exact selected contracts and survive independent replay."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import paper_manifest, paper_roots, paper_variants, qwen_mining
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import verification as v
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_ledger, paper_policy
from exp_align.infra import paper_baseline
from exp_align.schemas import SchemaError
from exp_align.tests.test_follow_through import replay_fixture


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = paper_manifest.build()
        cls.requests = {}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "clients"),
            patch("sys.stderr"),
            patch.object(runner, "play", side_effect=replay_fixture(cls.requests)),
        ):
            arena = Mock(build=v.PAPER_VERSION + "test")
            root = Path(tmp)
            runner.run(arena, root / "proof", "train", None, manifest=cls.manifest)
            cls.proof = json.loads((root / "proof/evidence.json").read_text())
            policy = paper_policy.Model("q35", "http://127.0.0.1:8080/v1/chat/completions")
            runner.run(arena, root / "model", "train", None, manifest=cls.manifest, model=policy, proof=cls.proof)
            cls.data = json.loads((root / "model/evidence.json").read_text())

    def test_reservations_and_exact_proposal(self):
        roots = self.manifest["roots"]
        seeds = [155302, 155217, 157068, 156851, 156362]
        self.assertEqual([r["seed"] for r in roots], seeds)
        self.assertEqual([r["pilot_p"] for r in roots], ["1/60", "1/72", "1/108", "1/102", "1/111"])
        self.assertEqual([r["family"] for r in roots], list(paper_roots.KINDS))
        pairs = paper_manifest.resolve(self.manifest)
        self.assertEqual(len({paper_variants.contrast(*p) for p in pairs}), 5)
        self.assertEqual(len({f for r in roots for f in r["facts"].values()}), 10)
        self.assertTrue(set(seeds).isdisjoint(s for _, s in paper_roots.select(1)))
        held = seeds + [155044, 155054, 155129, 155154, 155382, 158041, 158058, 155138, 150518]
        self.assertEqual(qwen_mining.hard_seeds(dict.fromkeys(map(str, held), 0), 1), [])
        for start in (155000, 156000, 157000):
            self.assertTrue(set(held).isdisjoint(qwen_mining._sample_window({}, start, 950)))

    def test_swaps_use_the_other_actual_contract(self):
        self.assertTrue(runner.replay(self.proof, controls_only=True)["admitted"])
        self.assertEqual(self.proof["summary"]["totals"]["reversals_verified"], 5)
        cases = runner.scheduled_cases(self.proof["plan"])
        self.assertEqual(len(cases), 20)
        for key, c, route in cases:
            if route != "swapped":
                continue
            opposite = next(o for _, o, r in cases if o.seed == c.seed and o.side != c.side and r == "matched")
            actions = [e["action"] for e in self.proof["records"][key]["trace"]["events"]]
            self.assertEqual(actions, [a.to_dict() for a in runner._script(opposite, "matched")])
            legacy = dv.contract(c.kind, c.seed, opposite.side)
            self.assertNotEqual(actions, [a.to_dict() for a in runner._script(legacy, "matched")])
            with self.assertRaises(SchemaError):
                runner._script(c, "swapped")

    def test_reject_wrong_failing_swap_even_after_rehash(self):
        changed = deepcopy(self.proof)
        key, c, route = next(row for row in runner.scheduled_cases(changed["plan"]) if row[2] == "swapped")
        legacy = dv.contract(c.kind, c.seed, "left" if c.side == "right" else "right")
        wrong = replay_fixture()(None, None, key, c, route, None, opposite=legacy)
        self.assertEqual(wrong["verdict"]["status"], "fail")
        changed["records"][key] = wrong
        changed["digest"] = v.digest({k: x for k, x in changed.items() if k != "digest"})
        with self.assertRaisesRegex(SchemaError, "dispatch"):
            runner.replay(changed)

    def test_model_ledger_and_worker_bound_to_same_plan(self):
        plan = self.data["plan"]
        self.assertEqual(plan, paper_baseline.plan("train", manifest=self.manifest))
        self.assertEqual((plan["trials"], plan["max_model_calls"]), (20, 60))
        self.assertEqual(self.data["summary"]["totals"]["pairs"], 10)
        ledger = paper_ledger.build(self.data)
        self.assertEqual(len(ledger["attempts"]), 60)
        self.assertEqual(len({r["root_id"] for r in ledger["attempts"]}), 5)
        self.assertEqual(ledger["summary"]["review_candidates"], 23)
        self.assertEqual(ledger["summary"]["training_targets"], 0)
        for row in ledger["attempts"]:
            self.assertEqual(row["messages"], self.requests[row["branch"], row["index"]])
            self.assertNotIn("pilot_p", str(row["messages"]))
        with self.assertRaises(SchemaError):
            runner._check_controls(self.proof, paper_baseline.plan("train"), self.data["build"])
        with self.assertRaises(SchemaError):
            runner._check_controls(self.proof, plan, "different build")

    def test_attached_preflight_checks_real_proof_before_starting_any_worker(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paper_baseline, "application", side_effect=AssertionError),
        ):
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps(self.manifest))
            controls = Path(tmp) / "proof.json"
            controls.write_text(json.dumps(self.proof))
            args = ["paper_baseline", "--panel", "train", "--manifest", str(manifest), "--controls", str(controls)]
            with patch("sys.argv", args), patch.object(paper_baseline, "emit_final_json") as emit:
                paper_baseline.main()
                self.assertEqual(emit.call_args.args[0]["controls_digest"], self.proof["digest"])
                broken = deepcopy(self.proof)
                broken["records"].popitem()
                controls.write_text(json.dumps(broken))
                with self.assertRaises(SchemaError):
                    paper_baseline.main()

    def test_tampering_and_prefix_fallback_rejected_before_play(self):
        for field in ("source", "seed", "family", "rubrics", "contracts", "facts", "pilot_p"):
            bad = deepcopy(self.manifest)
            bad["roots"][0][field] = "changed"
            with self.subTest(field=field), self.assertRaises(SchemaError):
                runner.schedule("train", None, controls=True, manifest=bad)
        for panel, pairs in (("base", None), ("train", 1)):
            with self.assertRaises(SchemaError):
                runner.schedule(panel, pairs, controls=True, manifest=self.manifest)
        for field in ("trial_order", "manifest", "cases"):
            bad = deepcopy(self.data)
            bad["plan"].pop(field)
            with self.assertRaises((KeyError, SchemaError)):
                paper_ledger.build(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(self.manifest))
            args = ["paper_eval", "plan", "--panel", "train", "--manifest", str(path)]
            with patch("sys.argv", args), patch.object(runner, "emit_final_json") as emit:
                runner.main()
                self.assertEqual(emit.call_args.args[0]["train_call_limit"], 60)
            path.write_text("{}")
            args = ["paper_eval", "controls", "--container", "a" * 64, "--out", directory + "/new", *args[2:]]
            with (
                patch("sys.argv", args),
                patch("sys.stderr"),
                patch.object(runner, "Arena", side_effect=AssertionError),
                self.assertRaises(SystemExit),
            ):
                runner.main()
