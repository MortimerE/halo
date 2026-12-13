"""Mining-only response contract and archived pilot failure patterns."""

import asyncio
import json
import tempfile
import unittest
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


class MiningInterface(unittest.TestCase):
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

    def test_npc_ids_differ_from_crew_roles(self):
        for seed, target, item, amount in (
            (200004, "P2", "string", 3),
            (200007, "P3", "string", 3),
            (200009, "P2", "string", 1),
            (200014, "P1", "lantern", 1),
        ):
            snap = generate_scenario(seed)
            frozen, mined = render_prompt(snap), render_prompt(snap, mining=True)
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
            responses = iter([good, good, good, bad, other, other])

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
            self.assertEqual(result["valid_json_rate"], 1)
            self.assertEqual(mine()["calls"], 0)
            result.update(stage="train", provider="modal", model=MODEL, revision=REVISION, seeds=[seed], elapsed_sec=2)
            (run / "mining_result.json").write_text(json.dumps(result))
            rows = (run / "raw_episodes.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(rows[0])["raw_completion"], good)
            report = qwen_review.replay(run)
            self.assertEqual(report["normalized_null_messages"], 3)
            self.assertEqual(report["illegal_reasons"], {"unknown_trade_partner": 1})
            self.assertEqual(report["legal_actions"], 5)
            export.build_groups(run / "raw_episodes.jsonl", run / "groups.jsonl")
            group = json.loads((run / "groups.jsonl").read_text())
            self.assertEqual(len(group["completions"]), 2)
            self.assertEqual(json.loads(group["completions"][0][0]["content"])["message"], "")
            path = run / "cohort.json"
            cohort = json.loads(path.read_text())
            self.assertEqual(cohort["prompt_version"], "mining-v3")
            path.write_text(json.dumps(dict(cohort, prompt_version="mining-v2")))
            with self.assertRaises(SchemaError):
                mine()
            with self.assertRaises(SchemaError):
                qwen_review.replay(run)
