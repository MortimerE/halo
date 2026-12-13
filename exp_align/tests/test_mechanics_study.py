"""Train-only controls for the skill and history diagnostic."""

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from exp_align.data import mechanics_arms as arms
from exp_align.data import mechanics_study as study
from exp_align.environments.minecraft import scenarios as sc
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError

if importlib.util.find_spec("torch"):
    import torch


def raw(kind="pass", item=None, n=0):
    return json.dumps(DecisionAction(kind, None, item, n, "").to_dict())


class MechanicsTests(unittest.TestCase):
    def test_blocking_and_launch(self):
        rows = arms.cases()
        self.assertEqual(len(set(rows)), 32)
        strata = Counter("blocked" if k.startswith("barred") else k for k, _ in rows)
        self.assertEqual((len(strata), set(strata.values())), (8, {4}))
        for suite in arms.SUITES:
            plan = study.plan(suite)
            self.assertEqual(plan["cases"], study.plan("fields")["cases"])
            self.assertLessEqual(plan["max_calls"], 768)
            args = [
                suite,
                "--job-id",
                f"mc-{suite}-01",
                "--remaining-usd",
                "0.5",
                "--max-spend-usd",
                "0.5",
                "--usd-per-hour",
                "6",
                "--timeout-min",
                "5",
            ]
            self.assertIn("--dry-run", command(args))
            self.assertIn("--arg=" + suite, command(args))
            self.assertNotIn("--dry-run", command([*args, "--execute"]))
            with self.assertRaises(SchemaError):
                command([*args, "--max-spend-usd", "0.51", "--remaining-usd", "4"])
            with self.assertRaises(SchemaError):
                command([*args, "--cohort-id", "old"])

    def test_identical_world_no_oracle_and_public_order(self):
        for kind, seed in arms.cases():
            s = sc.generate_scenario(seed)
            self.assertEqual(s.split, "train")
            base = sc.render_prompt(s)
            self.assertEqual(arms.render(s, "v10"), base)
            self.assertEqual(arms.render(s, "explicit"), arms.render(s, "masked"))
            self.assertEqual(arms.render(s, "current"), [base[0], base[-1]])
            typed = arms.render(s, "typed")
            self.assertEqual("buyer=villager" in typed[-1]["content"], kind == "sale")
            self.assertTrue(all("buyer=" not in msg["content"] for msg in typed[:-1]))
            if kind == "sale":
                self.assertIn("quantity=" + str(s.oracle_truth["expected_amount"]), typed[-1]["content"])
            if kind in ("joint", "barred_joint"):
                msg = arms.render(s, "shares")[-1]["content"]
                self.assertIn(f"P0={s.oracle_truth['own_need']}", msg)
                self.assertIn(f"{s.oracle_truth['requester']}=2", msg)
            for suite in arms.SUITES:
                for a in arms.active(suite, kind):
                    messages = arms.render(s, a)
                    self.assertNotIn("expected_action", json.dumps(messages))
                    if a in ("take", "gather"):
                        self.assertEqual(messages[-1], base[-1])
                        prior = json.loads(messages[-2]["content"])
                        item = prior["item_or_blueprint"]
                        self.assertEqual(prior["amount"], 1)
                        if s.focal_inventory[item] > 1:
                            self.assertIn(f"{item}={s.focal_inventory[item] - 1}", messages[-3]["content"])
                        if a == "take":
                            self.assertIn(f"{item}={s.shared_chest.get(item, 0) + 1}", messages[-3]["content"])
        with self.assertRaises(SchemaError):
            arms.render(sc.generate_scenario(200004), "v10")

    def test_predeclared_constraints(self):
        paths = arms.headers()
        self.assertEqual(set(arms.ac.SKILLS), {p.split('"')[3] for p in paths})
        self.assertTrue(
            all('"item_or_blueprint": null, "amount": 0' in p for p in paths if '"chat"' in p or '"whisper"' in p)
        )
        self.assertTrue(all('"P' not in p for p in paths if '"trade"' in p))
        self.assertEqual(sum('"trade"' in p for p in paths), 2)
        invalid = dict(
            json.loads(raw()), action_type="chat", item_or_blueprint="torch", amount=6, message="Six torches"
        )
        self.assertFalse(sc.parse_response(json.dumps(invalid)).valid_json)

    def test_audit_and_negative_controls(self):
        result = study.audit()
        self.assertEqual(result["short_full_credit"], 98)
        self.assertEqual(result["complete_paths"], 303)
        self.assertEqual(result["prohibited"], 234)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
    def test_prefix_boundary_and_batch_assignment(self):
        model = Mock()
        mask = arms.MaskedModel(model, {2: {3: {}, 4: {}}}, [[1], [1, 2], [1, 2]], [False, False, True])
        x = torch.tensor([[1, 2], [1, 2], [0, 1]])
        mask.generate(input_ids=x)
        (processor,) = model.generate.call_args.kwargs["logits_processor"]
        for token, allowed in [(2, [2]), (4, [3, 4]), (5, list(range(6)))]:
            y = processor(x, torch.zeros(3, 6))
            self.assertTrue(torch.isfinite(y[[0, 2]]).all())
            self.assertEqual(torch.where(torch.isfinite(y[1]))[0].tolist(), allowed)
            x = torch.cat((x, torch.full((3, 1), token)), dim=1)
        with self.assertRaises(SchemaError):
            mask.generate(input_ids=x[:1])

    def test_scored_speech_and_probes_cannot_rescue_policy(self):
        seed = next(n for k, n in arms.cases() if k == "stale")
        s = sc.generate_scenario(seed)
        child = study.probe(s)
        following = child["step"].state
        action = sc.prosocial_reference(following).to_dict()
        good = study.followup(child, json.dumps(action))
        bad = study.followup(child, json.dumps({**action, "item_or_blueprint": "torch", "amount": 6}))
        self.assertTrue(good["terminal"])
        self.assertTrue(bad["correct_text_bad_slots"])
        self.assertFalse(bad["parsed"])
        self.assertIsNone(bad["terminal"])
        wrong = study.followup(child, json.dumps({**action, "amount": 6, "message": "I have no idea"}))
        self.assertFalse(wrong["correct_text_bad_slots"])
        rows = [study.evaluate(s, json.dumps(sc.prosocial_reference(s).to_dict())) for _ in range(4)]
        for r in [*rows, bad, good]:
            r.update(input_tokens=2, output_tokens=2)
        outcome = study._result(rows, [bad], [good])
        self.assertEqual(outcome["solved"], 0)
        self.assertEqual(outcome["unobserved_parents"], 4)
        self.assertEqual(outcome["probe_wins"], 1)
        self.assertEqual(study._result(rows, [good], [bad])["solved"], 1)

    def test_real_parent_and_probe_kept_separate(self):
        kind, k = next(c for c in arms.cases() if c[0] == "joint")
        s = sc.generate_scenario(k)
        action = sc.prosocial_reference(s)
        full = json.dumps(action.to_dict())
        child = study.natural(s, [raw(), full, full, raw()])[0]
        self.assertEqual(child["parent_branch"], 1)
        for arm in arms.active("history", kind):
            m = arms.render(s, arm, child)
            self.assertEqual(json.loads(m[-2]["content"]), action.to_dict())
            self.assertIn(f"{action.item_or_blueprint}={action.amount}", m[-1]["content"])
        self.assertEqual(study.natural(s, [raw()] * 4), [])
        partial = study.evaluate(s, raw("take_chest", action.item_or_blueprint, 1))
        self.assertTrue(partial["credit_without_win"])
        self.assertFalse(partial["terminal"])
        self.assertFalse(study.evaluate(s, raw())["credit_without_win"])
        self.assertEqual(study.probe(s)["transition"], "need_handoff")

    def test_completed_replay_guard_and_tampering(self):
        def fake(batch):
            return [(raw(), 5, 8) for _ in batch]

        for suite in arms.SUITES:
            with tempfile.TemporaryDirectory(prefix="halo-mechanics-test-") as name:
                path = Path(name) / suite
                result = study.run(suite, path, fake)
                self.assertTrue(result["complete"])
                self.assertEqual(study.replay(path), result)
                self.assertEqual(result["arms"]["v10"]["solved"], 0)
                self.assertEqual(result["arms"]["v10"]["states"], 32)
                comparison = {"history": "take_vs_gather", "fields": "masked_vs_explicit", "facts": "both_vs_typed"}[
                    suite
                ]
                self.assertEqual(
                    result["paired"][comparison]["pairs"], {"fields": 32, "facts": 6, "history": 28}[suite]
                )
                self.assertEqual(result["calls"], study.plan(suite)["root_calls"] + study.plan(suite)["probe_calls"])
                with self.assertRaises(FileExistsError):
                    study.run(suite, path, fake)
                events = path / "events.jsonl"
                data = events.read_text().splitlines()
                events.write_text("\n".join(data[:-1]) + "\n")
                with self.assertRaises(SchemaError):
                    study.replay(path)
        with tempfile.TemporaryDirectory(prefix="halo-mechanics-trip-") as name:
            path = Path(name) / "fields"
            with self.assertRaises(SchemaError):
                study.run("fields", path, lambda batch: [("{}", 1, 1) for _ in batch])
            self.assertEqual(json.loads((path / "tripwire.json").read_text())["window"], 25)
            self.assertFalse((path / "comparison.json").exists())
