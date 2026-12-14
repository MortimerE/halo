"""Offline rehearsal and admission of independent workers from one mixed release."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from exp_align.schemas import SchemaError
from exp_align.sprint import release, wave
from exp_align.tests import test_t6_mix


def invoke(module, *args):
    output = io.StringIO()
    with patch.object(sys, "argv", ["sprint", *map(str, args)]), redirect_stdout(output):
        module.main()
    return json.loads(output.getvalue().splitlines()[-1])


class WaveTests(unittest.TestCase):
    def test_continue_a1_reads_the_whole_new_dataset_from_a_verified_step(self):
        previous = {"checkpoint": "runs/old-a1/ckpt/checkpoint-78", "step": 78}
        cmd = wave.command("a1", "more", "a" * 64, 843, 30, resume=previous)
        self.assertIn("resume_from_checkpoint=/outputs/runs/old-a1/ckpt/checkpoint-78", cmd)
        self.assertIn("ignore_data_skip=true", cmd)
        self.assertIn("max_steps=131", cmd)
        self.assertIn("more-a1", cmd)
        with self.assertRaises(SchemaError):
            wave.command("a2", "more", "a" * 64, 843, 30, resume=previous)
        with self.assertRaises(SchemaError):
            wave.command("a1", "old", "a" * 64, 843, 30, resume=previous)

    def test_resume_requires_full_state_and_matching_adapter(self):
        path = "runs/old-a1/ckpt/checkpoint-78"
        files = [
            "adapter_model.safetensors",
            "adapter_config.json",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        ]
        source = {"checkpoint": path, "step": 78, "sha256": wave.hashlib.sha256(b"adapter").hexdigest()}
        with patch.object(wave.t4b.live.study, "sdk") as sdk:
            volume = sdk.return_value.Volume.from_name.return_value
            volume.listdir.return_value = [SimpleNamespace(path=f"{path}/{name}", size=10) for name in files]
            volume.read_file.side_effect = lambda p: [b'{"global_step":78}' if p.endswith("json") else b"adapter"]
            wave.check_remote({"files": {}}, resume=source)
            with self.assertRaises(SchemaError):
                wave.check_remote({"files": {}}, resume={**source, "sha256": "0" * 64})
            with self.assertRaises(SchemaError):
                wave.check_remote({"files": {}}, resume={**source, "step": 79})
            volume.listdir.return_value.pop()
            with self.assertRaises(SchemaError):
                wave.check_remote({"files": {}}, resume=source)

    def test_grpo_includes_assistant_marker_in_the_completion_budget(self):
        prompt = [{"role": "user", "content": "Question"}]
        reply = [{"role": "assistant", "content": "x" * 220}]
        data = {"sft": [], "self_distill": [], "offline_grpo": [{"prompt": prompt, "completions": [reply]}]}
        text = "<|im_start|>user\nQuestion<|im_end|>\n"
        header = wave.MODEL_PRESETS[wave.PRESET].assistant_message_template

        def render(messages, *, add_generation_prompt, **kwargs):
            if messages == prompt:
                return text + header if add_generation_prompt else text
            return text + header + messages[-1]["content"] + "<|im_end|>\n"

        tokenizer = SimpleNamespace(apply_chat_template=render, encode=lambda value, **kw: list(value))
        with self.assertRaisesRegex(SchemaError, "GRPO truncation"):
            release.lengths(data, tokenizer)

    def test_remote_job_id_collision_blocks_even_a_new_local_directory(self):
        with patch.object(wave.t4b.live.study, "sdk") as sdk:
            volume = sdk.return_value.Volume.from_name.return_value
            volume.listdir.return_value = [SimpleNamespace(path="runs/mixed-01-a1")]
            with self.assertRaisesRegex(SchemaError, "mixed-01-a1"):
                wave.check_remote({"files": {}}, ["mixed-01-a1"])

    def test_halo_accepts_split_and_modal_dependencies(self):
        for arm in wave.ARMS:
            cmd = wave.command(arm, "rehearse", "a" * 64, 160, 30)
            self.assertIn("test_size=null", cmd)
            self.assertNotIn("--modal-secret", cmd)

    def test_offline_check_has_no_release_or_authority(self):
        with patch.object(wave.t4b.live.study, "sdk") as sdk:
            report = invoke(wave, "check")
            self.assertFalse(report["submitted"])
            self.assertNotIn("plan_digest", report)
            self.assertIsNone(report["release"])
            self.assertEqual(report["reserve_usd"], 15)
            self.assertEqual(set(report["jobs"]), set(wave.ARMS))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                invoke(wave, "check", "--execute", "bogus")
            sdk.assert_not_called()

    def test_replayed_release_to_three_independent_workers(self):
        fixture = test_t6_mix.MixedPreview("test_only_exact_forks_in_quarantine")
        fixture.setUpClass()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        root = fixture.paper[0].parent
        args = ["--snapshot", *fixture.snapshot, "--paper", *fixture.paper, "--static-target", 1]
        # Include verified inspection hints so that one explanation leaves a strict deterministic majority.
        review = json.loads(fixture.paper[1].read_text())
        hints = release.t6_mix.live_hints(release.t6_mix.paper_ledger.build(fixture.data))
        for uid, item in review["reviews"].items():
            if item["use"] == "positive":
                item["hint"] = hints[uid]
        fixture.paper[1].write_text(json.dumps(review))
        queue = root / "queue"
        invoke(release, "queue", *args, "--out", queue, "--limit", 1)
        (request,) = json.loads((queue / "requests.json").read_text())["requests"]
        result = {
            "hint_id": request["hint_id"],
            "request_digest": request["request_digest"],
            "status": "accepted",
            "answer": "Reviewed fixture explanation",
            "verified_by": "fixture",
            "model_revision": "mistral-small-2603",
        }
        reviews = root / "responses.json"
        reviews.write_text(json.dumps({"reviews": [result]}))
        args.extend(["--reviews", reviews])
        frozen = root / "frozen"
        with (
            patch.object(release.export, "AutoTokenizer"),
            patch.object(
                release,
                "lengths",
                return_value={"sft": [[10]] * 3, "self_distill": [[10, 10]] * 3, "offline_grpo": [[10, 10]] * 2},
            ),
            patch.object(release.t4b, "verify") as baseline,
        ):
            audit = invoke(release, "audit", *args, "--out", root / "audit")
            with self.assertRaises(SchemaError):
                invoke(release, "freeze", *args, "--approved-audit", "stale", "--out", frozen)
            invoke(release, "freeze", *args, "--approved-audit", audit["audit"], "--out", frozen)
            baseline.assert_called_once()
        inputs = [frozen, "--name", "mixed-01"]
        with patch.object(wave.t4b.live.study, "sdk") as sdk:
            plan = invoke(wave, "plan", *inputs)
            self.assertEqual(plan["release"]["audit"], audit["audit"])
            jobs = plan["jobs"]
            self.assertEqual(jobs["a2"]["loss"], "reverse_kl")
            self.assertEqual(jobs["a2"]["mistral_rows"], 1)
            self.assertEqual(jobs["a3"]["loss"], "dapo")
            self.assertEqual(jobs["a3"]["train_rows"], 4)
            self.assertEqual(len({j["worker_cache"] for j in jobs.values()}), 3)
            self.assertEqual(len({j["output_dir"] for j in jobs.values()}), 3)
            for job in jobs.values():
                self.assertIn(audit["audit"], job["dataset"])
                self.assertEqual(job["model_revision"], wave.t4b.REVISION)
            inputs.extend(["--execute", plan["plan_digest"]])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                invoke(wave, "launch", *inputs, "--remaining-usd", "15", "--slots", "2")
            inputs.extend(["--slots", "3"])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                invoke(wave, "launch", *inputs, "--remaining-usd", "14")
            sdk.assert_not_called()
            volume = sdk.return_value.Volume.from_name.return_value
            volume.read_file.side_effect = lambda path: [(frozen / path.split("/")[-1]).read_bytes()]
            submitted = []
            original = wave._submit

            def submit(job):
                output = json.dumps({"modal_app_id": f"ap-abc{len(submitted)}", "job_id": job.job_id})
                result = SimpleNamespace(stdout=output, stderr="", returncode=0)
                with (
                    patch.object(wave.launch_gpu.shutil, "which", return_value="modal"),
                    patch.object(wave.launch_gpu.subprocess, "run", return_value=result) as run,
                    redirect_stderr(io.StringIO()),
                ):
                    receipt = original(job)
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[:3], ["modal", "run", "--detach"])
                submitted.append(wave.launch_gpu.decode_job_spec(cmd[-1]))
                self.assertIn(job.job_id, receipt["watch_cmd"])
                return receipt

            with patch.object(wave, "_submit", side_effect=submit):
                invoke(wave, "launch", *inputs, "--remaining-usd", "15")
                for job in submitted:
                    self.assertEqual(job.env["HF_HOME"], jobs[job.job_id[-2:]]["worker_cache"])
                    self.assertEqual(job.output_job_id, job.job_id)
                    self.assertEqual(wave.digest(job.to_dict()), jobs[job.job_id[-2:]]["worker_digest"])
                with self.assertRaises(FileExistsError):
                    invoke(wave, "launch", *inputs, "--remaining-usd", "15")
                self.assertEqual(len(submitted), 3)
            (frozen / "offline_grpo.jsonl").write_text("{}\n")
            with self.assertRaises(SchemaError):
                invoke(wave, "plan", frozen, "--name", "different")
