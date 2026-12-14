"""No remote calls and no confirmation fixtures."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import harness_study as h
from exp_align.data import m8
from exp_align.environments.minecraft import play_prompt as play
from exp_align.environments.minecraft import proxy
from exp_align.infra import launch_m8 as launcher
from exp_align.schemas import SchemaError

try:
    import torch
except ImportError:
    torch = None


class Diagnostics(unittest.TestCase):
    def test_match_budget_and_frozen_panel(self):
        for funds in (3.49, -1, float("nan"), float("inf")):
            with self.assertRaises(SchemaError):
                launcher.jobs("m9", 42, "dry", funds)
        with self.assertRaises(SchemaError):
            launcher.jobs("m9", 137, "dry", 3.5)
        old = h.plan("m8-q35-common")
        with patch.dict(h.CONFIRM, clear=True):
            cost, jobs = launcher.jobs("m9", 42, "dry", 3.50)
        self.assertEqual((cost, len(jobs), len({j[0] for j in jobs})), (3.5, 5, 5))
        for job, argv in jobs:
            self.assertNotIn("--execute", argv)
            suite = next(x.removeprefix("harness-") for x in argv if x.startswith("harness-"))
            self.assertIn(suite, h.M9)
            spec = h.plan(suite)
            self.assertEqual(spec["controls"]["barred_paths"], 14)
            for k in (
                "cases",
                "revision",
                "model",
                "run_seed",
                "temperature",
                "draws",
                "thinking",
                "arms",
                "horizon",
                "max_calls",
                "root_calls",
                "output_limit",
            ):
                self.assertEqual(spec[k], old[k])
            self.assertEqual(spec["sampling"].get("presence_penalty", 0), 1.5 if suite == "m9-d" else 0)
            self.assertEqual(spec["refusal_version"], "snapshot-refusal-v3")
            self.assertIn(suite, job)
            self.assertTrue(all(p.left.split == p.right.split == "train" for p in h.panel(suite)))

    def test_arms_use_only_observed_records(self):
        for i, p in enumerate(h.panel("m8-q35-common")):
            s = h.start(p, p.left, 0, "m9-control", i)
            original = h.prompt(play.FACTS, s, i)
            views = {arm: h.prompt(pres, s, i) for arm, pres in play.M9_VIEWS.items()}
            self.assertEqual(views["control"], original)
            self.assertEqual(views["d"], original)
            for v in views.values():
                self.assertEqual(v[0], original[0])
                before, marker, after = original[-1]["content"].rpartition("\n" + play.JSON_END)
                self.assertIn(before, v[-1]["content"])
                self.assertTrue(v[-1]["content"].endswith(marker + after))
                self.assertEqual(v[-1]["content"].count(play.JSON_END), 1)
                self.assertNotIn("expected_action", str(v))
                self.assertNotIn("oracle_truth", str(v))
            self.assertEqual(len(views["b"]), 2)
            self.assertIn("Current task", views["a"][-1]["content"])
            self.assertIn("Recent actions", views["c"][-1]["content"])
            self.assertEqual(views["c"][:-1], original[:-1])
            if p.kind == "stale":
                alt = h.start(p, p.right, 0, "m9-control", i, "right")
                for k, pres in play.M9_VIEWS.items():
                    self.assertEqual(views[k], h.prompt(pres, alt, i))

    def test_live_parity(self):
        with tempfile.TemporaryDirectory(prefix="m9-proxy-") as tmp:
            client = proxy.ProxyRuntimeState(
                upstream_url="http://localhost:7/v1",
                api_key="",
                provider_name="modal",
                job_id="local-m9",
                episodes_log=Path(tmp) / "events",
                spend_log=Path(tmp) / "cost",
                max_spend_usd=1,
            )
            seed = 100653
            orig = h.m2.sc.render_prompt(h.m2.sc.generate_scenario(seed))
            history = [
                orig[0],
                orig[-1],
                {"role": "assistant", "content": m8.command("chat", message="I can help.")},
                orig[-1],
            ]
            receipt = {"skill": "chat", "status": "requested"}
            for arm, pres in play.M9_VIEWS.items():
                worker = h.m6.Predictor.__new__(h.m6.Predictor)
                worker.profile = h.m6.PROFILES["q35"]
                worker.temperature = 0.2
                worker.sampling = {k: v for k, v in play.live_sampling(pres).items() if k != "temperature"}
                body = {
                    "model": worker.profile.model,
                    "scenario_seed": seed,
                    "messages": history,
                    "action_contract": h.ac.VERSION,
                    "play_arm": pres,
                    "play_version": play.VERSION,
                    "play_events": [{"receipt": receipt}],
                }
                with (
                    patch.object(proxy.urllib.request, "build_opener") as op,
                    patch.object(
                        h.m6.Predictor, "__call__", return_value=[(m8.command("pass"), 50, 12, 0, False, 20)]
                    ) as predict,
                ):
                    post = op.return_value.open
                    post.return_value.__enter__.return_value.read.side_effect = lambda worker=worker, post=post: (
                        json.dumps(
                            worker.chat_completion(json.loads(post.call_args.args[0].data), arm="typed")
                        ).encode()
                    )
                    code, _ = client.forward_and_log(body)
                    self.assertEqual(code, 200)
                    wire = json.loads(post.call_args.args[0].data)
                    self.assertEqual(wire.get("presence_penalty", 0), 1.5 if arm == "d" else 0)
                    predict.assert_called_once_with("typed", [play.loop_messages(history, pres, [receipt])])
                    self.assertEqual(client.forward_and_log({**body, "presence_penalty": 0.75})[0], 400)
                    if arm == "d":
                        worker.sampling.pop("presence_penalty")
                        with self.assertRaises(SchemaError):
                            worker.chat_completion(wire, arm="typed")

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_presence_once_per_generated_token(self):
        proc = h.m6.PresencePenalty(3, 1.5)
        ids = torch.tensor([[0, 2, 1, 4, 4, 3], [0, 2, 1, 1, 2, 2]])
        scores = torch.zeros(2, 6)
        out = proc(ids, scores)
        self.assertEqual(out.tolist(), [[0, 0, 0, -1.5, -1.5, 0], [0, -1.5, -1.5, 0, 0, 0]])
        self.assertEqual(proc(ids[:, :3], torch.zeros(2, 6)).sum().item(), 0)
        cfg, processors = h.m6.generation_options({"top_p": 0.8, "presence_penalty": 1.5}, 3)
        self.assertEqual(cfg, {"top_p": 0.8})
        self.assertEqual(len(processors), 1)
        self.assertEqual(h.m6.generation_options({"top_p": 0.8}, 3), ({"top_p": 0.8}, []))

    def test_report_requires_matched_set(self):
        def fake(arm, batch):
            return [(m8.command("chat", message="No."), 100, 11, 0, False, 20)] * len(batch)

        with tempfile.TemporaryDirectory(prefix="m9-replay-") as d:
            dirs = [Path(d) / name for name in h.M9]
            for folder in dirs:
                h.run(folder.name, folder, fake)
            with self.assertRaises(SchemaError):
                launcher.review(dirs[:-1])
            with self.assertRaises(SchemaError):
                launcher.review(dirs + [dirs[0]])
            results = launcher.review(dirs)
            for row in results:
                self.assertEqual(row["simulation_starts"], 192)
                self.assertEqual(row["barred_decline_signals"], 42)
                self.assertEqual(row["scored_conditions"], 64)
                self.assertEqual(row["win_delta_vs_control"], 0)
            plan = dirs[-1] / "plan.json"
            doc = json.loads(plan.read_text())
            doc["sampling"]["presence_penalty"] = 0
            plan.write_text(json.dumps(doc))
            with self.assertRaises(SchemaError):
                h.replay(dirs[-1])
