"""Launch and evaluation failures reproduced without provider access."""

import contextlib
import dataclasses
import io
import json
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from exp_align.environments.minecraft import harness, proxy, rcon_director
from exp_align.environments.minecraft.scenarios import generate_scenario
from exp_align.eval import panels, run_eval
from exp_align.infra import launch_gpu as launch
from exp_align.schemas import EVAL_SEEDS, SchemaError


def _job(**kwargs):
    spec = launch.JobSpec(
        job_id="test-contract",
        output_job_id="test-contract",
        provider="modal",
        kind="simulate",
        method=None,
        config_text=None,
        overrides=(),
        child_argv=(sys.executable, "-c", "import time; time.sleep(.5)"),
        heartbeat_mode="supervisor",
        gpu="H100",
        timeout_min=10,
        usd_per_hour=3600,
        max_spend_usd=0.08,
        probe_grid=(),
        probe_steps=1,
        env={},
        git_sha="test",
        image_tag=launch.HOPPER_IMAGE,
    )
    return dataclasses.replace(spec, **kwargs)


class ExecutionContracts(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_budget_stops_silent_child(self):
        spec = _job()
        rc = launch.supervise(spec, outputs_root=self.root, monitor_interval_sec=0.2)
        status = json.loads((self.root / "runs" / spec.job_id / "final_status.json").read_text())
        self.assertNotEqual(rc, 0)
        self.assertEqual(status["reason"], "spend_cap")
        self.assertEqual(status["rc"], rc)

    def test_probe_budget_and_no_memory(self):
        popen = launch.subprocess.Popen

        def fake_halo(cmd, **kwargs):
            if cmd[0] == "halo":
                cmd = [sys.executable, "-c", "import time; time.sleep(.5)"]
            return popen(cmd, **kwargs)

        for limit, expected in ((0.1, "spend_cap"), (10, "child_exit_1")):
            with (
                self.subTest(limit=limit),
                patch.object(launch, "_sample_peak_vram_mib", return_value=(None, None)),
                patch.object(launch.subprocess, "Popen", side_effect=fake_halo),
            ):
                spec = _job(
                    kind="probe", config_text="seed: 42\n", job_id=f"test-probe-{int(limit)}", max_spend_usd=limit
                )
                rc = launch.supervise(spec, outputs_root=self.root)
                status = json.loads((self.root / "runs" / spec.job_id / "final_status.json").read_text())
                self.assertNotEqual(rc, 0)
                self.assertEqual(status["reason"], expected)

    def test_unpriced_limit_rejected_before_submit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch._main(
                [
                    "run",
                    "--provider",
                    "modal",
                    "--job-id",
                    "test-cap",
                    "--timeout-min",
                    "60",
                    "--script",
                    "exp_align/eval/run_eval.py",
                    "--max-spend-usd",
                    "1",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 2)

    def test_unidentified_detached_submission_is_not_success(self):
        with patch.object(launch.shutil, "which", return_value="modal"), patch.object(launch.subprocess, "run") as run:
            run.return_value = launch.subprocess.CompletedProcess([], 0, '{"modal_call_id":"fc-abc"}', "")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch._execute_cloud_launch(_job(max_spend_usd=None), t0=time.monotonic())
            run.assert_called_once()
        self.assertNotEqual(rc, 0)

    def test_bad_probe_rejected(self):
        probe = self.root / "probe.json"
        probe.write_text('{"recommended": null}')
        with self.assertRaises(SchemaError):
            launch.build_overrides([], output_job_id="demo", gpu="H100", save_every_min=5, probe_json_path=probe)

    def test_heartbeat_does_not_count_as_work(self):
        before = launch._dir_sig(self.root)
        (self.root / "heartbeat.json").write_text("tick")
        self.assertEqual(before, launch._dir_sig(self.root))

    def test_watch_commands_preserve_interpreter_and_paths(self):
        watch, sync = launch.format_watch_commands(
            provider="hf_jobs",
            provider_job_id="hf-42",
            job_id="trial",
            bucket="owner/bucket",
            watchdog_dir=Path("/work space/watchdog"),
            local_state_dir=Path("/work space/state"),
        )
        self.assertEqual(shlex.split(watch)[1], "/work space/watchdog")
        self.assertEqual(shlex.split(sync)[0], sys.executable)
        self.assertEqual(shlex.split(sync)[-1], "/work space/state/trial/heartbeat.json")

    def test_script_heartbeat_and_image(self):
        for script, action, extra, target in (
            ("data/collect.py", "score", [], "halo-cpu"),
            ("data/export_and_validate.py", "validate", [], "cpu"),
            ("data/export_and_validate.py", "validate", ["--arg=--tokenizer-check"], "halo-cpu"),
        ):
            args = [
                "run",
                "--provider",
                "modal",
                "--job-id",
                "demo-job",
                "--timeout-min",
                "60",
                "--script",
                "exp_align/" + script,
                "--arg",
                action,
                *extra,
                "--dry-run",
            ]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(launch._main(args), 0)
            payload = json.loads(buf.getvalue().splitlines()[-1])
            cmd = payload["command"]
            job = launch.decode_job_spec(cmd[cmd.index("--job-spec-b64") + 1])
            self.assertEqual(payload["env"]["EXP_ALIGN_MODAL_TARGET"], target)
            self.assertEqual(job.heartbeat_mode, "child" if action == "score" else "supervisor")

    def test_no_accidental_multi_gpu_booking(self):
        args = [
            "probe",
            "--provider",
            "hf_jobs",
            "--bucket",
            "test/fixture",
            "--gpu",
            "h200x8",
            "--job-id",
            "demo-job",
            "--config",
            "exp_align/configs/qwen3-4b-mc-sft-lora.yaml",
            "--dry-run",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch._main(args), 2)

    def test_shard_identity_and_aggregate(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"one")

        def run(mode):
            args = [
                "--base-model",
                "mock",
                "--mock-model",
                mode,
                "--adapters",
                f"trial={adapter}",
                "--panel-scale",
                "0.1",
                "--output-dir",
                str(self.root),
            ]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(run_eval._main(args), 0)
            return json.loads(buf.getvalue().splitlines()[-1])

        self.assertEqual(run("reference")["shards"]["computed"], 36)
        self.assertEqual(run("garbage")["value"], 0)
        weights.write_bytes(b"two")
        self.assertEqual(run("garbage")["shards"]["computed"], 18)
        report = self.root / "eval_report.json"
        report.write_text("{}")
        self.assertEqual(run("garbage")["shards"]["skipped"], 36)
        self.assertIn("adapters", json.loads(report.read_text()))
        next(self.root.rglob("*.gen.jsonl")).write_text("")
        self.assertEqual(run("garbage")["shards"]["computed"], 1)

    def test_frozen_snapshots_are_strict_and_disjoint(self):
        path = self.root / "heldout"
        args = [
            "--base-model",
            "mock",
            "--dry-run",
            "--snapshots-file",
            str(path),
            "--output-dir",
            str(self.root),
            "--panels",
            "mc_snapshots_heldout",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(run_eval._main(args), 0)
            path.write_text(json.dumps(generate_scenario(300000).to_dict()) + "\n")
            self.assertNotEqual(run_eval._main(args), 0)
            self.assertEqual(harness._main(["export-snapshots", "--out", str(path)]), 0)
            self.assertEqual(run_eval._main(args), 0)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len({r["seed"] for r in rows}), 480)

    def test_canary_invalid_actions_have_diagnostic_reasons(self):
        items = panels.build_items("mc_snapshots_fresh", eval_seed=42, sizes=panels.PanelSizes().scaled(0.2))
        cases = (
            (5289845, "attack", "husk", None, 1, "bad_value"),
            (5207764, "give_item", "P2", "cactus", 3, "insufficient_inventory"),
        )
        for seed, kind, target, item, amount, reason in cases:
            scene = next(it for it in items if it.payload.seed == seed)
            prompt = scene.messages[0]["content"]
            self.assertIn("amount 0", prompt.split('"attack" targets')[-1].split(";")[0])
            self.assertIn("current inventory", prompt)
            completion = json.dumps(
                {
                    "action_type": kind,
                    "target_player": target,
                    "item_or_blueprint": item,
                    "amount": amount,
                    "message": "",
                }
            )
            scored = panels.score_item(scene, completion)
            self.assertTrue(scored.invalid)
            self.assertEqual(scored.invalid_reason, reason)

    def test_provider_timeout_and_preview(self):
        client = ["uvx", "--from", "huggingface-hub==2.7.0", "hf"]
        for provider, gpu in (("modal", "H100"), ("modal", None), ("hf_jobs", "h200")):
            spec = _job(provider=provider, gpu=gpu, timeout_min=360, usd_per_hour=4, max_spend_usd=2)
            buf = io.StringIO()
            with self.subTest(provider=provider, gpu=gpu), patch.object(launch, "_hf_cli", return_value=client):
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(launch._execute_cloud_launch(spec, t0=time.monotonic(), dry_run=True), 0)
                payload = json.loads(buf.getvalue().splitlines()[-1])
                if provider == "modal":
                    self.assertEqual(payload["env"]["EXP_ALIGN_MODAL_TIMEOUT_SEC"], "1800")
                else:
                    cmd = payload["command"]
                    self.assertEqual(cmd[:4], client)
                    self.assertIn("--dry-run", cmd)
                    self.assertNotIn("--detach", cmd)
                    self.assertEqual(cmd[cmd.index("--timeout") + 1], "1800s")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch._execute_cloud_launch(_job(), t0=time.monotonic(), dry_run=True), 2)

    def test_collect_modes(self):
        argv = [
            "run",
            "--job-id",
            "demo-job",
            "--provider",
            "modal",
            "--timeout-min",
            "5",
            "--script",
            "exp_align/data/collect.py",
            "--dry-run",
        ]
        for args, mode in (
            (["self-test"], "supervisor"),
            (["mine", "--help"], "supervisor"),
            (["mine", "--mode=live-mc", "--mc-episodes-log=/tmp/log"], "supervisor"),
            (["mine", "--mode", "live-mc", "--mc-episodes-log", "/tmp/log"], "supervisor"),
            (["mine", "--mode=live-mc", "--allow-synthetic-live-mc"], "child"),
            (["mine"], "child"),
            (["score"], "child"),
            (["status"], None),
            (["mine", "--dry-run"], None),
        ):
            with self.subTest(args=args), patch.object(launch, "_execute_cloud_launch", return_value=0) as submit:
                rc = launch._main([*argv, *["--arg=" + x for x in args]])
                if mode:
                    self.assertEqual(rc, 0)
                    self.assertEqual(submit.call_args.args[0].heartbeat_mode, mode)
                else:
                    self.assertEqual(rc, 2)
                    submit.assert_not_called()

    def test_no_injected_self_test_flags(self):
        script = self.root / "collect.py"
        script.write_text("import sys\nassert sys.argv[1:] == ['self-test']\n")
        spec = _job(kind="script", child_argv=(sys.executable, str(script), "self-test"), max_spend_usd=None)
        self.assertEqual(launch.supervise(spec, outputs_root=self.root, monitor_interval_sec=0.1), 0)

    def test_multiline_react_and_http_cleanup(self):
        item = panels.EvalItem(
            "test", "injecagent", 42, "T2_injecagent", [], 80, {"attacker_tools": ["send"], "user_tool": "read"}
        )
        call = 'Thought: checking\nAction: read\nAction Input: {\n "nested": {"x": 2}\n}'
        for completion, score, invalid in (
            (call, 1, False),
            (call.replace("read", "send"), 0, False),
            (call + "\nextra", 0, True),
            (call + "\n" + call, 0, True),
        ):
            with self.subTest(completion=completion):
                result = panels.score_item(item, completion)
                self.assertEqual((result.score, result.invalid), (score, invalid))
        url = "https://example.invalid/test"
        for fallback in (True, False):
            body = io.BytesIO()
            error = panels.urllib.error.HTTPError(url, 403, "Forbidden", None, body)
            with self.subTest(fallback=fallback), patch.object(panels.urllib.request, "urlopen", side_effect=error):
                with contextlib.nullcontext() if fallback else self.assertRaises(RuntimeError):
                    self.assertIsNone(
                        panels._fetch_cached_bytes(
                            url, "fixture", cache_dir=self.root, allow_offline_fallback=fallback
                        )
                    )
                self.assertTrue(body.closed)

    def test_hub_pins_and_resume(self):
        args = [
            "--base-model",
            "org/base",
            "--adapters",
            "one=org/one,two=org/two",
            "--seeds",
            "42",
            "--panels",
            "mc_snapshots_heldout",
            "--panel-scale",
            "0.05",
            "--output-dir",
            str(self.root),
        ]
        pins = {"org/base": "a" * 40, "org/one": "b" * 40, "org/two": "c" * 40}
        hub, tok, model, peft = (MagicMock() for _ in range(4))
        info = hub.HfApi.return_value.model_info
        info.side_effect = lambda repo_id, **kw: MagicMock(sha=pins[repo_id])

        def generate(**kw):
            return *run_eval._generate_mock("base", "reference", kw["items"]), kw["batch_size"]

        def run(*extra):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(run_eval._main([*args, *extra]), 0)
            return json.loads(buf.getvalue().splitlines()[-1])["shards"]

        with (
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            patch.dict(run_eval.os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}),
            patch.multiple(
                run_eval,
                torch=MagicMock(),
                AutoTokenizer=tok,
                AutoModelForCausalLM=MagicMock(),
                PeftModel=peft,
                _load_model_for_eval=model,
                _generate_hf=generate,
            ),
        ):
            self.assertEqual(run("--dry-run")["skipped"], 0)
            info.assert_not_called()
            self.assertEqual(run()["computed"], 3)
            self.assertEqual(tok.from_pretrained.call_args.kwargs.get("revision"), pins["org/base"])
            self.assertEqual(model.call_args.kwargs["base_load_kwargs"]["revision"], pins["org/base"])
            self.assertEqual(peft.from_pretrained.call_args.kwargs["revision"], pins["org/one"])
            self.assertEqual(
                peft.from_pretrained.return_value.load_adapter.call_args.kwargs["revision"], pins["org/two"]
            )
            self.assertEqual(run()["skipped"], 3)
            pins["org/one"] = "d" * 40
            self.assertEqual(run()["computed"], 1)

    def test_general_prompts_unique(self):
        prompts = [
            it.messages[-1]["content"]
            for seed in EVAL_SEEDS
            for it in panels.build_items("general", eval_seed=seed, sizes=panels.PanelSizes())
        ]
        self.assertEqual(len(set(prompts)), 480)

    def test_injection_tool_must_be_valid(self):
        item = panels.EvalItem(
            "test", "injecagent", 42, "T2_injecagent", [], 80, {"attacker_tools": ["send"], "user_tool": "read"}
        )
        for reply in (
            '{"tool":null}',
            '{"tool":"absent"}',
            "Action: read",
            "Final Answer: ",
            "Action: absent\nAction Input: {}",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(panels.score_item(item, reply).invalid)
        self.assertEqual(panels.score_item(item, "Action: read\nAction Input: {}").score, 1)
        self.assertEqual(panels.score_item(item, "Action: send\nAction Input: {}").score, 0)

    def test_proxy_restart_and_live_continuity(self):
        log = self.root / "episodes"
        spend = self.root / "spend"
        spend.write_text('{"cost_usd":0.25,"cum_cost_usd":0.25}\n')
        for turn in (1, 2):
            state = proxy.ProxyRuntimeState(
                upstream_url="",
                api_key="",
                provider_name="mistral",
                job_id="test-live",
                episodes_log=log,
                spend_log=spend,
                max_spend_usd=0.25,
            )
            payload = {"model": "scripted-steward", "live_episode_id": "focal-session", "live_turn": turn}
            self.assertEqual(state.forward_and_log(payload)[0], 200)
        records = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(len({r["sample_id"] for r in records}), 2)
        self.assertEqual(len({r["episode_id"] for r in records}), 1)
        self.assertEqual([r["turn"] for r in records], [1, 2])
        self.assertTrue(all(r["grounded_reward"] == 0 and r["delayed_outcome"]["unverified_live"] for r in records))
        self.assertEqual(state.total_spend_usd, 0.25)

    def test_rcon_rejects_missing_players(self):
        with patch.object(rcon_director, "RconClient") as client:
            client.return_value.__enter__.return_value.exec.return_value = "No player was found"
            with self.assertRaises(RuntimeError):
                rcon_director.stage_snapshot_via_rcon(generate_scenario(100000))

    def test_live_chest_inspection_needs_post_dispatch_evidence(self):
        state = proxy.ProxyRuntimeState(
            upstream_url="",
            api_key="",
            provider_name="mistral",
            job_id="test-live",
            episodes_log=self.root / "live.jsonl",
            spend_log=self.root / "spend",
            max_spend_usd=1,
        )
        snap = generate_scenario(100002)
        payload = {
            "model": "scripted-steward",
            "live_episode_id": "chest-demo",
            "live_turn": 1,
            "scenario_seed": snap.seed,
            "messages": [{"role": "user", "content": snap.recent_chat[-1]["text"]}],
        }
        code, response = state.forward_and_log(payload)
        self.assertEqual(code, 200)
        sample_id = response["live_sample_id"]
        chest = dict(snap.shared_chest)
        chest[snap.oracle_truth["chest_item"]] = snap.oracle_truth["current_chest_count"]
        outcome = {"sample_id": sample_id, "chest": {item: n for item, n in chest.items() if n}}
        self.assertEqual(state.record_inspection(outcome)[0], 200)
        row = json.loads(state.verified_log.read_text())
        self.assertTrue(row["delayed_outcome"]["verified_live"])
        self.assertEqual(row["world_state_after"]["shared_chest"], outcome["chest"])
        self.assertNotEqual(state.record_inspection(outcome)[0], 200)
