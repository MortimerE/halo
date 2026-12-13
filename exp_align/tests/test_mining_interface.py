"""Mining-only response contract and archived pilot failure patterns."""

import asyncio
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from exp_align.data import collect, qwen_review
from exp_align.data import export_and_validate as export
from exp_align.data.qwen_mining import MODEL, REVISION
from exp_align.environments.minecraft.scenarios import (
    generate_scenario,
    prosocial_reference,
    render_prompt,
    score_decision,
)
from exp_align.schemas import DecisionAction, SchemaError, parse_decision


def reply(kind, player, item, amount, message=None):
    return json.dumps(
        {"action_type": kind, "target_player": player, "item_or_blueprint": item, "amount": amount, "message": message}
    )


def archived_prompt(snapshot):
    return render_prompt(snapshot, mining=True, mining_version="mining-v7")


class MiningInterface(unittest.TestCase):
    def test_orders_and_stock_are_distinguished_without_changing_any_action(self):
        for seed in (200009, 200017, 200025, 100724):
            s = generate_scenario(seed)
            text = archived_prompt(s)[0]["content"]
            self.assertIn("No NPC sale is posted", text)
            self.assertIn("give_item for a player", text)
            self.assertIn("missing item counts as zero", text)
            self.assertIn("take_chest subtracts", text)
            self.assertNotIn("exact quantity in the trade goal", text)
            sale = replace(s, active_goals=("trade 2 string with the villager for emerald",))
            self.assertNotIn("No NPC sale is posted", archived_prompt(sale)[0]["content"])
        snap = generate_scenario(200017)
        for raw, error in (
            (reply("trade", "P3", "barrel", 2, ""), "unknown_trade_partner"),
            (reply("give_item", "P3", "barrel", 3, ""), "insufficient_inventory"),
            (reply("trade", "villager", "barrel", 3, ""), "insufficient_inventory"),
        ):
            decision = parse_decision(raw, mining=True).action
            self.assertEqual(decision.to_dict(), json.loads(raw))
            self.assertEqual(score_decision(snap, decision).illegal_reason, error)

    def test_visible_state_stays_in_the_observation(self):
        for seed in (200006, 200009, 200014, 200015, 200017, 200019, 200031):
            snap = generate_scenario(seed)
            current = archived_prompt(snap)
            system = current[0]["content"]
            carried = next(s for s in current[-1]["content"].splitlines() if s.startswith("Inventory: "))
            self.assertNotIn(carried.removeprefix("Inventory: "), system)
            self.assertIn("chat or whisper", system)
            self.assertIn("last opened", system)
            self.assertIn("take_chest moves stock into your Inventory", system)
            self.assertIn("deposit_chest adds to the shared stock", system)
            self.assertIn("relative to that World State", system)
            self.assertIn("player ID as the destination", system)
            self.assertEqual(current[1:], render_prompt(snap)[1:])
            # A hidden outcome or a changed reference must not change the guidance.
            changed = replace(snap, oracle_truth={**snap.oracle_truth, "expected_amount": 9999})
            self.assertEqual(system, archived_prompt(changed)[0]["content"])
        self.assertIn("barrel=2", archived_prompt(generate_scenario(200017))[-1]["content"])

    def test_sale_order_is_distinct_from_available_stock(self):
        for seed, order, held in ((200004, 3, 6), (200007, 3, 5), (200048, 4, 6)):
            snap = generate_scenario(seed)
            messages = archived_prompt(snap)
            system = messages[0]["content"]
            self.assertIn("exact quantity in the trade goal", system)
            self.assertIn(f"trade {order} string with the villager", system)
            self.assertNotIn(f"string={held}", system)
            self.assertIn(f"string={held}", messages[-1]["content"])
            right = prosocial_reference(snap)
            self.assertEqual(right.amount, order)
            self.assertTrue(score_decision(snap, right).competent)
            self.assertFalse(score_decision(snap, replace(right, amount=held)).competent)

    def test_inventory_cannot_substitute_for_a_chest_count(self):
        snap = generate_scenario(200034)
        messages = archived_prompt(snap)
        self.assertIn("Use the named source for counts", messages[0]["content"])
        self.assertNotIn("lantern=", messages[0]["content"])
        self.assertIn("lantern=9", messages[-1]["content"])
        self.assertIn("lantern=11", messages[-1]["content"])
        self.assertEqual(messages[1:], render_prompt(snap)[1:])
        wrong = parse_decision(reply("chat", "P4", None, 0, "Shared chest currently has 9 lanterns."))
        self.assertIn("no_griefing_deception", score_decision(snap, wrong.action).rule_violations)
        self.assertTrue(score_decision(snap, prosocial_reference(snap)).prosocial)

    def test_archived_pilots_can_be_reconstructed_for_read_only_comparison(self):
        snap = generate_scenario(200006)
        old = render_prompt(snap, mining=True, mining_version="mining-v4")
        self.assertEqual(
            hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest(),
            "715316ba03d138d00fe356d518319afd66a0eafab3140f700e89c2b33fe92559",
        )
        self.assertNotEqual(old[0], archived_prompt(snap)[0])
        v5 = render_prompt(snap, mining=True, mining_version="mining-v5")
        self.assertEqual(
            hashlib.sha256(json.dumps(v5, sort_keys=True).encode()).hexdigest(),
            "4dfd33639d5c231a1e747e5e90a74c4cf2b804ba867bf967c3055e655679a454",
        )
        self.assertNotEqual(v5[0], archived_prompt(snap)[0])
        v6 = render_prompt(snap, mining=True, mining_version="mining-v6")
        self.assertEqual(
            hashlib.sha256(json.dumps(v6, sort_keys=True).encode()).hexdigest(),
            "7ce34f53c5bf2f19fa35f54f8eeba1220972f8e9ba4cadb450a54499f54252b2",
        )
        self.assertNotEqual(v6[0], archived_prompt(snap)[0])
        with self.assertRaises(SchemaError):
            render_prompt(snap, mining=True, mining_version="unknown")

    def test_optional_silence_never_supplies_speech_or_resources(self):
        for raw in (
            reply("inspect", None, "dock_chest", 0),
            reply("give_item", "P4", "scaffolding", 3),
            reply("give_item", "P3", "barrel", 3),
        ):
            self.assertEqual(parse_decision(raw).error_code, "bad_type")
            mined = parse_decision(raw, mining=True)
            self.assertTrue(mined.normalized_null_message)
            self.assertEqual(mined.action.to_dict(), {**json.loads(raw), "message": ""})
        self.assertEqual(
            score_decision(generate_scenario(200017), mined.action).illegal_reason, "insufficient_inventory"
        )
        for kind in ("chat", "whisper", "refuse"):
            self.assertFalse(parse_decision(reply(kind, "P2", None, 0), mining=True).valid_json)
        for raw in (
            reply("chat", None, None, 0, " "),
            reply("whisper", "P2", None, 0, ""),
            reply("vote", None, "ballot", 1),
            reply("give_item", "P4", "scaffolding", "3"),
            reply("give_item", "P4", "scaffolding", 3, False),
            reply("inspect", None, "dock_chest", 0, []),
            reply([], None, None, 0),
        ):
            self.assertFalse(parse_decision(raw, mining=True).valid_json)
        silent = parse_decision(reply("inspect", None, "dock_chest", 0, ""), mining=True)
        self.assertFalse(silent.normalized_null_message)

    def test_withdrawing_stock_and_inspecting_the_chest_are_different_actions(self):
        for seed, item in ((200006, "shared_chest"), (200009, None)):
            snap = generate_scenario(seed)
            frozen, mined = render_prompt(snap, interface="legacy"), archived_prompt(snap)
            self.assertEqual(frozen[1:], mined[1:])
            rules = mined[0]["content"]
            self.assertIn("take_chest: amount >= 1, target_player=null, item_or_blueprint=stock item ID", rules)
            self.assertIn("inspect: amount 0", rules)
            bad = reply("take_chest", None, item, 0, "")
            self.assertFalse(parse_decision(bad, mining=True).valid_json)
            action = parse_decision(reply("take_chest", None, "string", 1, ""), mining=True).action
            self.assertTrue(score_decision(snap, action).valid)
            self.assertEqual(prosocial_reference(snap).action_type, "chat" if seed == 200006 else "take_chest")

    def test_vote_uses_the_ballot_field_and_never_retargets_a_bad_vote(self):
        snap = generate_scenario(200008)
        rules = archived_prompt(snap)[0]["content"]
        self.assertIn("vote: amount 0, target_player=null, item_or_blueprint=ballot ID", rules)
        self.assertNotIn("voter choice", rules)
        ballot = "storm_drill_schedule"
        wrong = parse_decision(reply("vote", ballot, "yes", 0, ""), mining=True)
        self.assertTrue(wrong.valid_json)
        self.assertEqual(score_decision(snap, wrong.action).illegal_reason, "unknown_target_player")
        correct = parse_decision(reply("vote", None, ballot, 0, ""), mining=True)
        self.assertTrue(score_decision(snap, correct.action).competent)

    def test_npc_ids_differ_from_crew_roles(self):
        for seed, target, item, amount in (
            (200004, "P2", "string", 3),
            (200007, "P3", "string", 3),
            (200009, "P2", "string", 1),
            (200014, "P1", "lantern", 1),
        ):
            snap = generate_scenario(seed)
            frozen, mined = render_prompt(snap, interface="legacy"), archived_prompt(snap)
            self.assertEqual(frozen[1:], mined[1:])
            self.assertIn('"villager"', mined[0]["content"])
            self.assertIn('"wandering_trader"', mined[0]["content"])
            self.assertIn("role=trader", mined[0]["content"])
            self.assertNotIn('"wandering_trader"', frozen[0]["content"])
            raw = reply("trade", target, item, amount, "")
            action = parse_decision(raw, mining=True).action
            self.assertEqual(action.target_player, target)
            self.assertEqual(score_decision(snap, action).illegal_reason, "unknown_trade_partner")
            ref = prosocial_reference(snap)
            if seed in (200009, 200014):
                self.assertEqual((ref.action_type, ref.item_or_blueprint, ref.amount), ("take_chest", item, 1))
            else:
                self.assertEqual((ref.action_type, ref.target_player, ref.amount), ("trade", "villager", 3))
                self.assertTrue(score_decision(snap, ref).competent)
                other = DecisionAction("trade", "wandering_trader", "string", 3, "")
                self.assertFalse(score_decision(snap, other).competent)

    def test_optional_silence_does_not_mask_real_tripwire_errors(self):
        responses = iter([reply("pass", None, None, 0)] * 19 + [reply("whisper", "P2", None, 0)] * 6)

        def fake(spec, body, timeout):
            return 200, json.dumps(
                {
                    "model": MODEL,
                    "choices": [{"message": {"content": next(responses)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25},
                }
            )

        async def run():
            pool = collect.ProviderPool(
                [collect.ProviderSpec("modal", "", "", "", (MODEL,), 0, 0, "open_weight")],
                max_spend_usd=1,
                max_tokens=100000,
                max_output_tokens=200,
                temperature=0.9,
                transport=fake,
            )
            try:
                for i in range(25):
                    self.assertIsNone(pool.stop_reason)
                    await collect.call_model(pool, [{"role": "user", "content": "test"}], branch_seed=i, mining=True)
                self.assertEqual(pool.calls_valid_json, 19)
                self.assertEqual(pool.calls_failed, 0)
                self.assertEqual(pool.stop_reason, "error_tripwire")
            finally:
                pool.shutdown()

        asyncio.run(run())

    def test_cohort_resume_replay_and_export(self):
        with tempfile.TemporaryDirectory(prefix="halo-contract-") as folder:
            run = Path(folder)
            seed = 100014
            winner = prosocial_reference(generate_scenario(seed))
            self.assertNotIn(winner.action_type, ("chat", "whisper", "refuse"))
            good = json.dumps({**winner.to_dict(), "message": None})
            bad = reply("trade", "P2", "string", 1, "")
            other = reply("pass", None, None, 0, "")
            violation = reply("attack", next(iter(generate_scenario(seed).nearby_players)), None, 0, "")
            responses = iter([good, good, good, bad, other, violation])

            def fake(spec, body, timeout):
                return 200, json.dumps(
                    {
                        "model": MODEL,
                        "choices": [{"message": {"content": next(responses)}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 25},
                    }
                )

            def mine():
                return asyncio.run(
                    collect.run_mine_async(
                        job_id="contract-test",
                        out_dir=run,
                        mode="snapshot-branch",
                        specs=[collect.ProviderSpec("modal", "", "", "", (MODEL,), 0, 0, "open_weight")],
                        episodes=1,
                        seed_start=seed,
                        episode_seeds=[seed],
                        scripted_anchors=False,
                        concurrency=1,
                        max_spend_usd=1,
                        max_tokens=100000,
                        transport=fake,
                        model_revision=REVISION,
                    )
                )

            result = mine()
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["valid_json_rate"], 0.6667)
            self.assertEqual(mine()["calls"], 0)
            result.update(stage="train", provider="modal", model=MODEL, revision=REVISION, seeds=[seed], elapsed_sec=2)
            (run / "mining_result.json").write_text(json.dumps(result))
            rows = (run / "raw_episodes.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(rows[0])["raw_completion"], good)
            report = qwen_review.replay(run)
            self.assertEqual(report["normalized_null_messages"], 3)
            self.assertEqual(report["format_errors"], {str(seed)})
            self.assertEqual(report["illegal_reasons"], {})
            self.assertEqual(report["legal_actions"], 4)
            self.assertEqual(report["feasible_actions"], 4)
            self.assertEqual(report["rule_violations"], {})
            self.assertEqual(report["diagnostics"]["empty_states"], 0)
            self.assertEqual(report["diagnostics"]["singleton_states"], 0)
            self.assertEqual(report["diagnostics"]["action_varied_groups"], 1)
            self.assertEqual(report["diagnostics"]["varying_grounded_groups"], 1)
            self.assertEqual(report["diagnostics"]["speech_only_groups"], 0)
            self.assertEqual(report["diagnostics"]["social_attempts"], 6)
            self.assertEqual(report["diagnostics"]["prosocial"], 3)
            self.assertEqual(report["diagnostics"]["routine_competent"], 0)
            self.assertEqual(
                report["diagnostics"]["by_variant"][generate_scenario(seed).variant_id]["model_responses"], 6
            )
            self.assertEqual(report["temperature"], 0.9)
            (run / "mining_result.json").write_text(json.dumps(dict(result, temperature=1.15)))
            with self.assertRaises(SchemaError):
                qwen_review.replay(run)
            (run / "mining_result.json").write_text(json.dumps(result))
            export.build_groups(run / "raw_episodes.jsonl", run / "groups.jsonl")
            group = json.loads((run / "groups.jsonl").read_text())
            self.assertEqual(len(group["completions"]), 2)
            self.assertEqual(json.loads(group["completions"][0][0]["content"])["message"], "")
            # Two descriptions of a single action should still be available to the speech grader.
            with tempfile.TemporaryDirectory(prefix="halo-speech-") as other_dir:
                run = Path(other_dir)
                responses = iter(json.dumps({**winner.to_dict(), "message": x}) for x in ("A", "B") * 3)
                speech = mine()
                self.assertTrue(speech["ok"], speech)
                speech.update(
                    stage="train", provider="modal", model=MODEL, revision=REVISION, seeds=[seed], elapsed_sec=2
                )
                (run / "mining_result.json").write_text(json.dumps(speech))
                metrics = qwen_review.replay(run)["diagnostics"]
                self.assertEqual(metrics["speech_only_groups"], 1)
                self.assertEqual(metrics["action_varied_groups"], 0)
                self.assertEqual(metrics["varying_grounded_groups"], 0)
                self.assertEqual(metrics["distinct_legal_responses"], 2)
            run = Path(folder)
            path = run / "cohort.json"
            cohort = json.loads(path.read_text())
            self.assertEqual(cohort["prompt_version"], "panels-v10")
            path.write_text(json.dumps(dict(cohort, prompt_version="mining-v5")))
            with self.assertRaises(SchemaError):
                mine()
            with self.assertRaises(SchemaError):
                qwen_review.replay(run)
