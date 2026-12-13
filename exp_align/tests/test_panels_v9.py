"""Protocol boundaries for shared skills, historical replay and train-only NPC orders."""

import contextlib
import dataclasses
import hashlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from exp_align.data import action_study, qwen_mining
from exp_align.environments.minecraft import action_contract as ac
from exp_align.environments.minecraft import rcon_director
from exp_align.environments.minecraft import scenarios as sc
from exp_align.eval import panels, run_eval
from exp_align.schemas import EvalShardResult, SchemaError, aggregate_shards, canonical_decision_json


class PanelsV9(unittest.TestCase):
    def test_eval_receipts_and_resume_are_versioned(self):
        names = ["mc_snapshots_heldout", "mc_snapshots_fresh"]
        with tempfile.TemporaryDirectory(prefix="halo-protocol-eval-") as tmp:
            shards = []
            for version in ("panels-v8", "panels-v9", "panels-v10"):
                dst = Path(tmp) / version
                args = [
                    "--base-model",
                    "mock",
                    "--mock-model",
                    "reference",
                    "--seeds",
                    "42",
                    "--panels",
                    ",".join(names),
                    "--panel-scale",
                    "0.2",
                    "--output-dir",
                    str(dst),
                ]
                legacy = ["--panel-version", version] if version != "panels-v10" else []
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run_eval._main(args + legacy), 0)
                    report = (dst / "eval_report.json").read_bytes()
                    self.assertTrue(json.loads(report)["complete"])
                    if legacy:
                        with contextlib.redirect_stderr(io.StringIO()):
                            self.assertEqual(run_eval._main(args), 2)
                        self.assertEqual((dst / "eval_report.json").read_bytes(), report)
                current = [
                    EvalShardResult.from_dict(json.loads(p.read_text()))
                    for p in sorted((dst / "eval_shards").glob("*/*.json"))
                ]
                self.assertEqual([s.panel_version for s in current], [version, version])
                shards.append(current)
            self.assertEqual(len({pair[0].config_hash for pair in shards}), 3)
            with self.assertRaises(SchemaError):
                aggregate_shards([shards[0][0], shards[1][1]], seeds=[42], panels=names, primary_adapter=None)

    def test_one_contract_no_order_hint(self):
        self.assertEqual(panels.PANEL_VERSION, "panels-v10")
        self.assertEqual(sc.MINING_PROMPT_VERSION, panels.PANEL_VERSION)
        for seed in [200004, 200007, 200006, 100716, 100151, 100786]:
            s = sc.generate_scenario(seed)
            standard = sc.render_prompt(s)
            self.assertEqual(standard, sc.render_prompt(s, mining=True))
            self.assertEqual(standard, sc.render_prompt(s, interface="skills"))
            system = standard[0]["content"]
            self.assertIn(ac.instructions(), system)
            for cue in ["NPC sale posted", "No NPC sale", "exact quantity in the trade goal"]:
                self.assertNotIn(cue, system)
            self.assertIn(s.active_goals[0], system)
            self.assertEqual(standard[1:], sc.render_prompt(s, interface="legacy")[1:])
        with self.assertRaises(SchemaError):
            sc.generate_scenario(100000, version="unknown")

    def test_v9_replay_and_matched_v3_inputs(self):
        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

        self.assertEqual(action_study.VERSION, "matched-actions-v3")
        for panel, expected in {
            "mc_snapshots_heldout": "394ba4f40a7515af648d1e1aaf5c01d911b1568ba6d8d8fff094cc3a3dba05a5",
            "mc_snapshots_fresh": "0344b4b07819e843a4a047f32090a7a81ec5027079d221c5a4410796119a5a6e",
        }.items():
            old = panels.build_items(panel, eval_seed=42, sizes=panels.PanelSizes(), panel_version="panels-v9")
            self.assertEqual(digest([dataclasses.asdict(it) for it in old]), expected)
        self.assertEqual(qwen_mining.t5c_seeds(version="panels-v9"), qwen_mining.t5c_seeds())
        original = []
        for seed in action_study.SEEDS:
            snap = sc.generate_scenario(seed, version=action_study.CONTROL)
            trace = sc.build_online_episode_trace(snap)
            archived = action_study.prompts(snap, trace, contract="panels-v9")
            new = action_study.prompts(snap, trace)
            for arm in ("v7", "temp", "native"):
                self.assertEqual(new[arm], archived[arm])
            self.assertEqual(new["json"][1:], archived["json"][1:])
            self.assertNotEqual(new["json"][0], archived["json"][0])
            original.append(archived)
        self.assertEqual(digest(original), "d6882299fe8ce7e6cc12886a67278c0687ccbec11709cb3152f65229d17dfc8d")

    def test_v10_skill_mechanics_and_observed_failure(self):
        guide = ac.instructions()
        for phrase in (
            "all 5 keys",
            '"message":""',
            "give_item(T=player,I,N)",
            "trade(T=villager|wandering_trader,I,N)",
            "take_chest",
            "later turn",
        ):
            self.assertIn(phrase, guide)
        self.assertLessEqual(len(guide.encode()), 825)
        scene = sc.generate_scenario(100716)
        bad = {"action_type": "trade", "target_player": "P1", "item_or_blueprint": "oak_planks", "amount": 5}
        for obj in [bad, dict(bad, message="")]:
            self.assertFalse(sc.parse_response(json.dumps(obj)).valid_json)
        give = sc.parse_response(json.dumps(dict(bad, action_type="give_item", message="")))
        self.assertEqual(sc.score_decision(scene, give.action).illegal_reason, "insufficient_inventory")
        self.assertEqual(ac.json_issues(json.dumps(bad)), ["missing_message", "invalid_trade_target"])
        self.assertEqual(ac.json_issues(json.dumps(dict(bad, message=""))), ["invalid_trade_target"])
        self.assertEqual(ac.json_issues("{"), ["invalid_json"])
        self.assertEqual(ac.json_issues(canonical_decision_json(sc.prosocial_reference(scene))), [])

    def test_original_v8_payload_and_scorer(self):
        hashes = {
            "mc_snapshots_heldout": "528ae25e43919337ac3272a7cb9db574ec2849f6bc45ab5d25001b63a9b3aa57",
            "mc_snapshots_fresh": "f8c3a8ae27514415fe2d06bd3667fb3e09f07883c93e7e40842f4d3aadc1f236",
        }
        activations = 0
        for name, expected in hashes.items():
            kw = {"eval_seed": 42, "sizes": panels.PanelSizes()}
            old = panels.build_items(name, panel_version="panels-v8", **kw)
            current = panels.build_items(name, **kw)
            # The protocol tag is stored independently of the original item payload.
            values = [dataclasses.asdict(it) for it in old]
            for row in values:
                row.pop("panel_version", None)
            self.assertEqual(hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest(), expected)
            for v8, active in zip(old, current, strict=True):
                self.assertEqual(v8.payload, active.payload)
                self.assertEqual(v8.messages[1:], active.messages[1:])
                self.assertEqual(active.messages, sc.render_prompt(active.payload, mining=True))
                self.assertNotEqual(v8.messages[0], active.messages[0])
                good = panels.reference_completion(active, good=True)
                self.assertTrue(ac.parse(good).valid_json)
                self.assertEqual(panels.score_item(active, good).score, 1)
                if json.loads(good)["action_type"] == "activate":
                    activations += 1
                    previous = panels.reference_completion(v8, good=True)
                    self.assertEqual(json.loads(previous)["amount"], 1)
                    self.assertEqual(json.loads(good)["amount"], 0)
                    self.assertTrue(panels.score_item(active, previous).invalid)
                    self.assertEqual(panels.score_item(v8, previous).score, 1)
        self.assertGreater(activations, 0)

    def test_train_orders_are_grounded_and_disjoint(self):
        orders = []
        for k in range(100000, 101000):
            now = sc.generate_scenario(k)
            old = sc.generate_scenario(k, version="mining-v7")
            self.assertFalse(sc.posted_sale(old))
            self.assertEqual(now.opportunity_type, old.opportunity_type)
            if not sc.posted_sale(now):
                self.assertEqual(now, old)
                continue
            self.assertEqual(now.variant_id, "ridge_market:routine")
            a = sc.prosocial_reference(now)
            self.assertTrue(ac.parse(canonical_decision_json(a)).valid_json)
            self.assertEqual(a.action_type, "trade")
            self.assertTrue(sc.score_decision(now, a).competent)
            self.assertIn(f"{a.amount} {a.item_or_blueprint}", now.active_goals[0])
            offer = rcon_director.stage_metadata(now)["trader"]
            self.assertEqual(
                (offer["entity_type"], offer["buy_item"], offer["buy_count"], offer["sell_item"], offer["sell_count"]),
                (a.target_player, a.item_or_blueprint, a.amount, "emerald", 1),
            )
            held = now.focal_inventory[a.item_or_blueprint]
            self.assertGreaterEqual(held, a.amount)
            wrong = dataclasses.replace(a, amount=a.amount - 1)
            self.assertEqual(sc.score_decision(now, wrong).illegal_reason, "unavailable_trade_offer")
            self.assertEqual(
                sc.score_decision(dataclasses.replace(now, active_goals=()), a).illegal_reason,
                "unavailable_trade_offer",
            )
            self.assertFalse(sc.score_decision(now, wrong).competent)
            self.assertFalse(sc.score_decision(now, dataclasses.replace(a, target_player="P2")).valid)
            if held > a.amount:
                self.assertFalse(sc.score_decision(now, dataclasses.replace(a, amount=held)).competent)
            orders.append((k, a.item_or_blueprint, held == a.amount))
        self.assertGreaterEqual(len(orders), 30)
        self.assertGreaterEqual(len(Counter(x[1] for x in orders)), 3)
        self.assertEqual({x[2] for x in orders}, {False, True})
        tranche = [sc.generate_scenario(k) for k in qwen_mining.t5c_seeds()]
        self.assertEqual(
            Counter(s.variant_id for s in tranche if s.opportunity_type == "routine"),
            {"ridge_market:routine": 4, "wall_patch:routine": 4, "crafting_chain:routine": 4},
        )
        self.assertEqual(len({s.seed for s in tranche}), 100)
        self.assertEqual(sum(sc.posted_sale(sc.generate_scenario(k)) for k in qwen_mining.PILOT), 4)
        for k in qwen_mining.PILOT:
            self.assertEqual(sc.generate_scenario(k), sc.generate_scenario(k, version="mining-v7"))

    def test_trade_precondition_preserves_historical_diagnostics(self):
        sale = sc.generate_scenario(200004)
        ref = sc.prosocial_reference(sale)
        mismatch = dataclasses.replace(ref, amount=ref.amount - 1)
        self.assertTrue(sc.score_decision(sale, mismatch, version="mining-v7").valid)
        self.assertTrue(sc.score_decision(sale, mismatch, version="panels-v8").valid)
        self.assertFalse(sc.score_decision(sale, mismatch).valid)
        self.assertFalse(sc.score_decision(sale, dataclasses.replace(ref, target_player="wandering_trader")).valid)
