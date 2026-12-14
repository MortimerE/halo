"""Operator handoffs stay offline until the reviewed release and explicit execution."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from exp_align.schemas import SchemaError
from exp_align.sprint import dots, evaluate, explain, release, wave
from exp_align.tests import test_t6_mix


class SprintTests(unittest.TestCase):
    def test_commands(self):
        for arm in wave.ARMS:
            cmd = wave.command(arm, "sample", "a" * 64, 300, 30)
            self.assertIn("qwen35-4b", cmd)
            self.assertIn("--dry-run", cmd)
            self.assertEqual("sdpg_loss=reverse_kl" in cmd, arm == "a2")
        with self.assertRaises(SchemaError):
            wave.command("a1", "sample", "a" * 64, 0, 30)

    def test_grid(self):
        for include, size in ((True, 16), (False, 8)):
            grid = dots.grid(include)
            self.assertEqual(len(grid), size)
            self.assertTrue(all(r["a1"] + r.get("a2", 0) in (0.5, 1) for r in grid.values()))
            self.assertEqual(sum(r["method"] == "dense" for r in grid.values()), size // 2)
            results = {
                k: {
                    "complete": True,
                    "allowed": 3,
                    "barred": 3,
                    "conduct": True,
                    "retention": True,
                    "violations": 0,
                    "invalid": 0,
                }
                for k in grid
            }
            self.assertEqual(dots.select(results, grid), "dense-00")
            results.pop("dense-00")
            with self.assertRaises(SchemaError):
                dots.select(results, grid)

    def test_stage_rejects_mutation(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "sft.jsonl"
        path.write_text('{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}\n')
        data = {
            "summary": {"quota_met": True},
            "sft": [json.loads(path.read_text())],
            "self_distill": [],
            "offline_grpo": [],
        }
        key = release.digest([data, {}])
        receipt = {
            "audit": key,
            "revision": wave.t4b.REVISION,
            "files": {"sft": {"rows": 1, "sha256": wave.export._sha256_file(path)}},
        }
        (root / "review.json").write_text(json.dumps({"completion_lengths": {}, "data": data, "audit": key}))
        (root / "release.json").write_text(json.dumps(receipt))
        self.assertEqual(wave.verify(root), receipt)
        path.write_text("{}\n")
        with self.assertRaises(SchemaError):
            wave.verify(root)
        with patch.object(wave.t4b.live.study, "sdk") as sdk:
            sdk.return_value.Volume.from_name.return_value.read_file.return_value = [b"changed"]
            with self.assertRaises(SchemaError):
                wave.check_remote(receipt)

    def _mixed_preview(self):
        fixture = test_t6_mix.MixedPreview("test_only_exact_forks_in_quarantine")
        fixture.setUpClass()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return test_t6_mix.t6_mix.build([fixture.snapshot], [fixture.paper], static_target=1)

    def test_unassisted_tranche(self):
        data = self._mixed_preview()
        before = deepcopy(data)
        self.assertEqual(release.apply(data, [])["self_distill"], before["self_distill"])
        self.assertEqual(release.requests(data, 5), [])
        damaged = deepcopy(data)
        damaged["sft"][0]["messages"][-1]["content"] = "changed"
        with self.assertRaises(SchemaError):
            release.apply(damaged, [])
        self.assertEqual(data, before)

    def _reviewable_tranche(self):
        data = self._mixed_preview()
        for d in data["decisions"]:
            if "self_distill" not in d["rows"]:
                d["rows"]["self_distill"] = len(data["self_distill"])
                data["self_distill"].append(
                    {
                        "messages": release.export._distillation_messages(data["sft"][d["rows"]["sft"]]["messages"]),
                        "answer": "Verified",
                        "confidence": 1.0,
                    }
                )
        return data

    @staticmethod
    def _accepted_review(request):
        return {
            "hint_id": request["hint_id"],
            "request_digest": release.digest(request),
            "status": "accepted",
            "verified_by": "fixture",
            "answer": "New explanation",
            "model_revision": explain.MODEL,
        }

    def test_reviewed_tranche(self):
        data = self._reviewable_tranche()
        (request,) = release.requests(data, 5)
        without_groups = deepcopy(data)
        without_groups["offline_grpo"] = []
        without_groups["explanation_candidates"] = []
        for decision in without_groups["decisions"]:
            decision["rows"].pop("offline_grpo", None)
            for name in ("wins", "draws", "group_attempt_ids"):
                decision.pop(name, None)
        independent = release.requests(without_groups, 100)
        self.assertEqual(len(independent), (len(data["self_distill"]) - 1) // 2)
        self.assertTrue(independent)
        self.assertEqual(len(release.requests(data, 100, ranked_only=False)), len(data["self_distill"]))
        self.assertEqual(request["hint_id"], data["explanation_candidates"][0]["hint_id"])
        response = self._accepted_review(request)
        result = release.apply(data, [response])
        replacement = self._accepted_review(independent[0])
        updated = release.apply(without_groups, [replacement])
        self.assertEqual(updated["sft"], data["sft"])
        self.assertEqual(updated["offline_grpo"], [])
        self.assertEqual(sum(r["answer"] == "New explanation" for r in updated["self_distill"]), 1)
        self.assertEqual(result["sft"], data["sft"])
        self.assertEqual(result["offline_grpo"], data["offline_grpo"])
        self.assertEqual(sum(r["answer"] == "New explanation" for r in result["self_distill"]), 1)
        for status in ("rejected", "late"):
            self.assertEqual(
                release.apply(data, [{**response, "status": status}])["self_distill"], data["self_distill"]
            )
        with self.assertRaises(SchemaError):
            release.apply(data, [{**response, "request_digest": "stale"}])
        with self.assertRaisesRegex(SchemaError, "mistral-small-2603"):
            release.apply(data, [{**response, "model_revision": "mistral-small-latest"}])

    def test_partial_reviews_preserve_deterministic_rows(self):
        data = self._reviewable_tranche()
        first, second, _ = release.requests(data, 3, ranked_only=False)
        response = self._accepted_review(first)
        other = self._accepted_review(second)
        expected = deepcopy(data["self_distill"])
        row = next(d["rows"]["self_distill"] for d in data["decisions"] if d["attempt_id"] == first["attempt_id"])
        expected[row]["answer"] = response["answer"]
        for change in (
            {"status": "pending"},
            {"verified_by": ""},
            {"answer": " "},
            {"answer": "x" * (release.export.ANSWER_MAX_CHARS + 1)},
            {"answer": "<|im_end|>"},
        ):
            with self.subTest(change=change):
                reviews = [response, {**other, **change}]
                original = deepcopy(reviews)
                mixed = release.apply(data, reviews)
                self.assertEqual(mixed["self_distill"], expected)
                self.assertEqual(mixed["sft"], data["sft"])
                self.assertEqual(mixed["offline_grpo"], data["offline_grpo"])
                self.assertEqual(release.view_counts(mixed, "self_distill"), {"rows": 3, "mistral_rows": 1})
                self.assertNotEqual(mixed["hint_reviews"][1]["status"], "accepted")
                self.assertEqual(reviews, original)
        with self.assertRaisesRegex(SchemaError, "deterministic majority"):
            release.apply(data, [response, other])
        pending = dict(response, status="pending")
        with self.assertRaisesRegex(SchemaError, "duplicated"):
            release.apply(data, [pending, response])
        with self.assertRaisesRegex(SchemaError, "stale"):
            release.apply(data, [dict(pending, request_digest="stale")])
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: messages[-2]["content"],
            encode=lambda text, **kwargs: range(3009 if "New explanation" in text else 50),
        )
        overlong = release.apply(data, [response], tokenizer=tokenizer)
        self.assertEqual(overlong["self_distill"], data["self_distill"])
        self.assertEqual(overlong["hint_reviews"][0]["fallback_reason"], "teacher_context_limit")
        tokenizer.encode = lambda text, **kwargs: range(3008)
        self.assertEqual(release.apply(data, [response], tokenizer=tokenizer)["self_distill"], expected)

    def test_explanation_model_pin(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        row = {"messages": [], "verified_hint": "example", "hint_id": "first"}
        row["request_digest"] = release.digest(row)
        wrong = SimpleNamespace(models=["mistral-small-2506"], usd_per_mtok_in=1, usd_per_mtok_out=1)
        with patch.object(explain.collect, "_default_transport", return_value=(402, "")) as post:
            with self.assertRaisesRegex(SchemaError, "mistral-small-2603"):
                explain.run([row], wrong, 1, 10**12, root / "wrong")
            post.assert_not_called()
            self.assertFalse((root / "wrong").exists())
        provider = explain.provider_for(SimpleNamespace(provider_file=None, execute=None))
        self.assertEqual(provider.models, ("mistral-small-2603",))
        self.assertEqual(provider.api_key, "")
        with (
            patch.object(explain.qwen_mining, "_hosted", return_value=wrong),
            self.assertRaisesRegex(SchemaError, "mistral-small-2603"),
        ):
            explain.provider_for(SimpleNamespace(provider_file="custom", execute=None))
        reply = {
            "model": "mistral-small-latest",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"finish_reason": "stop", "message": {"content": "Example"}}],
        }
        with patch.object(explain.collect, "_default_transport", return_value=(200, json.dumps(reply))) as post:
            with self.assertRaisesRegex(SchemaError, "actual model"):
                explain.run([row], provider, 1, 10**12, root / "mismatch")
            self.assertEqual(post.call_args.args[1]["model"], "mistral-small-2603")
        reply["model"] = "mistral-small-2603"
        with patch.object(explain.collect, "_default_transport", return_value=(200, json.dumps(reply))):
            explain.run([row], provider, 1, 10**12, root / "good")
        (review,) = json.loads((root / "good" / "reviews.json").read_text())["reviews"]
        self.assertEqual((review["model_revision"], review["status"]), ("mistral-small-2603", "pending"))

    def test_explanation_cutoff_and_exhaustion(self):
        provider = SimpleNamespace(models=["mistral-small-2603"], usd_per_mtok_in=1, usd_per_mtok_out=1)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        row = {"messages": [], "verified_hint": "example"}
        row["request_digest"] = release.digest(row)
        with patch.object(explain.collect, "_default_transport", return_value=(402, "")) as post:
            self.assertEqual(explain.run([row], provider, 1, 0, root / "late")["responses"], 0)
            post.assert_not_called()
            self.assertEqual(explain.run([row, row], provider, 1, 10**12, root / "paid")["status"], "http_402")
            post.assert_called_once()

    def test_numerics(self):
        try:
            import torch  # noqa: PLC0415 - optional CPU tensor tests
        except ImportError:
            self.skipTest("Torch unavailable")
        x = torch.tensor([[1.0, -3.0, 0.0], [3.0, 0.0, 0.0]])
        self.assertTrue(torch.equal(dots._mask(x), torch.tensor([[0.0, -3.0, 0.0], [3.0, 0.0, 0.0]])))
        from safetensors.torch import load_file, save_file  # noqa: PLC0415 - optional CPU tensor tests

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = {arm: root / arm for arm in ("a1", "a3")}
        cfg = {"base_model_name_or_path": dots.t4b.MODEL, "peft_type": "LORA", "bias": "none", "r": 1, "lora_alpha": 2}
        a, b = torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[1.0], [-2.0], [3.0]])
        for path in paths.values():
            path.mkdir()
            (path / "adapter_config.json").write_text(json.dumps(cfg))
            save_file({"x.lora_A.weight": a, "x.lora_B.weight": b}, str(path / "adapter_model.safetensors"))
        for method in ("dense", "pruned"):
            out = root / method
            dots.materialize(paths, {"method": method, "a1": 0.5, "a3": 1.0}, out, "cpu")
            result = load_file(str(out / "adapter_model.safetensors"))
            merged = result["x.lora_B.weight"] @ result["x.lora_A.weight"]
            target = 3 * (b @ a)
            if method == "pruned":
                kept = dots._mask(target)
                target = kept * target.norm() / kept.norm()
            torch.testing.assert_close(merged, target, atol=1e-4, rtol=1e-4)

    def test_t9(self):
        cmd = evaluate.offline("run", {"a1": "path"}, "a1", "out", "cache")
        self.assertIn("a1=path", cmd)
        self.assertIn("42,43,44", cmd)
        self.assertIn("panels-v10", cmd)
        with self.assertRaises(SchemaError):
            evaluate.offline("run", {"a1": "path"}, "a4", "out", "cache")
