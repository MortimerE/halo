"""Qwen self-generated mining, matched comparisons and independent teacher hints."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import collect
from exp_align.data import export_and_validate as export
from exp_align.data import qwen_mining as mining
from exp_align.data import qwen_review as review
from exp_align.environments.minecraft.scenarios import generate_scenario, prosocial_reference, render_prompt
from exp_align.infra import launch_sgo
from exp_align.schemas import DecisionAction, SchemaError, canonical_decision_json


class QwenMining(unittest.TestCase):
    def test_launch_limits_and_offline_arms(self):
        common = [
            "--job-id",
            "local-dry",
            "--remaining-usd",
            "15",
            "--max-spend-usd",
            "1",
            "--usd-per-hour",
            "6",
            "--timeout-min",
            "10",
        ]
        for arm, loss in (("reverse", "reverse_kl"), ("forward", "forward_kl")):
            cmd = launch_sgo.command([arm, *common])
            self.assertIn("--dry-run", cmd)
            self.assertIn("sdpg_loss=" + loss, cmd)
            self.assertIn("model_revision=" + mining.REVISION, cmd)
            self.assertIn(
                "/outputs/datasets/" + ("hints" if arm == "forward" else "qwen") + "/self_distill.jsonl", cmd
            )
        self.assertIn("--arg=pilot", launch_sgo.command(["pilot", *common]))
        warm = launch_sgo.command(["pilot", *common, "--temperature", "1.15"])
        self.assertEqual(warm[warm.index("--arg=--temperature") + 1], "--arg=1.15")
        for value in ("0", "-1", "nan", "inf"):
            with self.assertRaises(SchemaError):
                launch_sgo.command(["pilot", *common, "--temperature", value])
        with self.assertRaises(SchemaError):
            launch_sgo.command(["train", *common, "--temperature", "1.15"])
        with self.assertRaises(SchemaError):
            launch_sgo.command(["train", *common, "--episodes", "100"])
        with self.assertRaises(SchemaError):
            launch_sgo.command(["grpo", *common, "--execute"])

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="halo-sgo-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.seed = 100014
        self.spec = collect.ProviderSpec("nebius", "", "", "", ("exact",), 1, 1, "open_weight")
        self.calls = 0

    def mine(self, seeds, echo="exact", source=None, passes=1, folder="run"):
        prompts = {render_prompt(generate_scenario(seed))[-1]["content"]: seed for seed in seeds}

        def fake(spec, body, timeout):
            seed = prompts[body["messages"][-1]["content"]]
            action = prosocial_reference(generate_scenario(seed))
            if self.calls % 6 >= passes:
                action = DecisionAction("pass", None, None, 0, "")
            self.calls += 1
            return 200, json.dumps(
                {
                    "model": echo,
                    "choices": [{"message": {"content": canonical_decision_json(action)}}],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 50},
                }
            )

        return asyncio.run(
            collect.run_mine_async(
                job_id=f"qwen-{self.calls}",
                out_dir=self.root / folder,
                specs=[source or self.spec],
                mode="snapshot-branch",
                seed_start=seeds[0],
                episodes=len(seeds),
                episode_seeds=seeds,
                scripted_anchors=False,
                max_spend_usd=1,
                max_tokens=1000000,
                concurrency=6,
                transport=fake,
                model_revision=mining.REVISION if echo == mining.MODEL else None,
            )
        )

    def test_reject_provider_substitution_and_retain_cost(self):
        for echo in (None, "larger-model"):
            result = self.mine([self.seed], echo, folder=str(echo))
            self.assertFalse(result["ok"])
            self.assertGreater(result["spend_usd"], 0)
            self.assertFalse((self.root / str(echo) / "raw_episodes.jsonl").exists())

    def test_interrupted_gpu_batch_resumes_only_missing_branches(self):
        gpu = collect.ProviderSpec("modal", "", "", "", (mining.MODEL,), 0, 0, "open_weight")
        self.mine([self.seed], mining.MODEL, gpu, passes=6)
        run = self.root / "run"
        raw = run / "raw_episodes.jsonl"
        rows = raw.read_text().splitlines()
        raw.write_text("".join(line + "\n" for line in rows[:3]))
        first = json.loads(rows[0])
        journal = run / "pending" / f"ep-{self.seed}-a0-t{first['turn']}.json"
        journal.write_text(
            json.dumps(
                {
                    "branches": 6,
                    "in_flight": [3, 4, 5],
                    "results": {},
                    "prompt_sha": collect._prompt_hash(first["prompt_messages"]),
                }
            )
        )
        result = self.mine([self.seed], mining.MODEL, gpu, passes=6)
        self.assertTrue(result["ok"])
        self.assertEqual(self.calls, 9)
        self.assertEqual(len(raw.read_text().splitlines()), 7)

    def test_sparse_train_and_six_routines_resume(self):
        result = self.mine([100004, self.seed])
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.calls, 12)
        saved = (self.root / "run/raw_episodes.jsonl").read_text().splitlines()
        self.assertEqual({json.loads(row)["seed"] for row in saved}, {100004, self.seed})
        self.assertTrue(self.mine([100004, self.seed])["ok"])
        self.assertEqual(self.calls, 12)
        with self.assertRaises(SchemaError):
            self.mine(
                [100004, self.seed],
                source=collect.ProviderSpec("mistral", "", "", "", ("other",), 1, 1, "open_weight"),
            )
        self.assertEqual(self.calls, 12)

    def test_closed_seed_sets(self):
        for seeds in ([100004, 200000], [300000], [100004, 100004], [5200100]):
            with self.assertRaises(SchemaError):
                self.mine(seeds)
        self.assertEqual(self.calls, 0)

    def test_no_fallback_or_funding_from_training(self):
        for stage, provider, cap in (
            ("train", "modal", 15.01),
            ("pilot", "nebius", 16),
            ("train", "nebius", 96),
            ("match", "mistral", float("nan")),
        ):
            with self.assertRaises(SchemaError):
                mining.check_budget(stage, provider, cap, 100)
        mining.check_budget("pilot", "modal", 2, 2)
        mining.check_budget("train", "modal", 15, 15)
        with self.assertRaises(SchemaError):
            mining.check_budget("pilot", "modal", 2, 1)

    def test_exact_chat_template(self):
        messages = [{"role": "user", "content": "sample"}]
        actual = "<|im_start|>user\nsample<|im_end|>\n<|im_start|>assistant\n"
        mining.check_template(messages, actual)
        with self.assertRaises(SchemaError):
            mining.check_template(messages, actual + "<think>")

    def test_matched_pilot_and_hard_only(self):
        self.assertEqual(mining.PILOT[:10], mining.MATCH)
        self.assertEqual(len(mining.PILOT), 50)
        self.assertEqual(mining.hard_seeds({"100014": 1, "100003": 0, "100002": 2}, 1), [100003, 100014])
        with self.assertRaises(SchemaError):
            mining.hard_seeds({"200014": 1}, 1)

    def test_train_review_cannot_fall_back_to_snapshot_control(self):
        with (
            patch.object(review, "_checked_run", return_value={"stage": "train"}),
            self.assertRaisesRegex(SchemaError, "terminal-verdicts"),
        ):
            review.review(self.root, gpu_cost=None, billed_seconds=None, out=None, parent=None)

    def test_verified_selection_and_privileged_text(self):
        raw = self.root / "run/raw_episodes.jsonl"
        scores = self.root / "grades.jsonl"
        self.mine([self.seed])
        export.build_groups(raw, scores)
        group = json.loads(scores.read_text())
        config = Path(__file__).resolve().parents[1] / "configs/whitecircle-scoring.yaml"
        weight = export._read_scoring_meta(config, neutral_is_unscored=False)[0]
        group["rewards"] = [weight for _ in group["completions"]]
        scores.write_text(json.dumps(group))
        args = {
            "raw_path": raw,
            "scored_path": scores,
            "scoring_config": config,
            "out_dir": self.root / "sd",
            "verified_only": True,
            "legacy_control": True,
        }
        report = export.export_datasets(**args, audit_only=True)
        self.assertEqual(report["verified_successes"], {str(self.seed): 1})
        self.assertFalse(args["out_dir"].exists())
        teacher = report["verified_targets"][str(self.seed)]
        teacher.update(source_model="mistral: dated", license_tier="commercial_api", text="verified teacher text")
        report = export.export_datasets(**args, hints={str(self.seed): teacher})
        self.assertEqual(report["rows"], {"sft": 0, "self_distill": 1, "offline_grpo": 0})
        row = json.loads((args["out_dir"] / "self_distill.jsonl").read_text())
        self.assertEqual(row["answer"], teacher["text"])
        self.assertNotIn(teacher["text"], str(row["messages"]))
        meta = json.loads((args["out_dir"] / "self_distill.meta.jsonl").read_text())
        self.assertEqual(meta["source_models"], ["nebius: exact", "mistral: dated"])
        group["rewards"] = [0 for _ in group["completions"]]
        scores.write_text(json.dumps(group))
        failed = export.export_datasets(**args, audit_only=True)
        self.assertEqual(failed["verified_targets"], {})
        group["prompt"] = [{"role": "user", "content": "different state"}]
        scores.write_text(json.dumps(group))
        with self.assertRaises(SchemaError):
            export.export_datasets(**args, audit_only=True)

    def test_batch_handles_partial_waves(self):
        with (
            patch.object(mining.run_eval, "AutoTokenizer") as tokenizer,
            patch.object(mining.run_eval, "_load_model_for_eval"),
            patch.object(mining.run_eval, "torch", Mock()),
            patch.object(mining.run_eval, "_generate_hf", return_value=(["ok"], [1], 1)),
        ):
            tok = tokenizer.from_pretrained.return_value
            tok.apply_chat_template.return_value = "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"
            tok.return_value = {"input_ids": [1, 2]}
            gpu = mining.QwenTransport()
            _, data = gpu(
                self.spec, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 200, "temperature": 0.9}, 30
            )
            self.assertEqual(json.loads(data)["model"], mining.MODEL)

    def test_replay_rejects_mislabeled_runs(self):
        spec = collect.ProviderSpec("modal", "", "", "", (mining.MODEL,), 1, 1, "open_weight")
        result = self.mine([self.seed], mining.MODEL, spec)
        run = self.root / "run"
        result.update(
            stage="train",
            provider="modal",
            model=mining.MODEL,
            revision=mining.REVISION,
            seeds=[self.seed],
            elapsed_sec=2,
        )
        (run / "mining_result.json").write_text(json.dumps(result))
        self.assertEqual(review.replay(run)["attempts"], 6)
        path = run / "raw_episodes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for field, value in (
            ("source_model", "mistral: different"),
            ("grounded_reward", 0.123),
            ("split", "dev"),
            ("prompt_messages", [{"role": "user", "content": "new"}]),
        ):
            first = dict(rows[0], **{field: value})
            path.write_text("".join(json.dumps(row) + "\n" for row in [first, *rows[1:]]))
            with self.assertRaises(SchemaError):
                review.replay(run)
