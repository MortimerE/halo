"""M6 checkpoint, rendering, comparison and replay boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_align.data import harness_study as h
from exp_align.data import qwen_compare as qc
from exp_align.data.action_decode import ActionProcessor, Cursor, Grammar
from exp_align.environments.minecraft import action_contract as ac
from exp_align.environments.minecraft import play_prompt, proxy, scenarios
from exp_align.infra import launch_sgo
from exp_align.schemas import MODEL_PRESETS, SchemaError

try:
    import torch
except ImportError:
    torch = None


class Characters:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def get_vocab(self):
        return {chr(i): i for i in range(128)}


class ModelStudyTest(unittest.TestCase):
    def test_frozen_design(self):
        plans = [h.plan(s) for s in qc.PROFILES]
        self.assertEqual(len(plans), 3)
        for spec in plans:
            self.assertEqual(spec["cases"], plans[0]["cases"])
            self.assertEqual(spec["arms"], ["plain", "typed"])
            self.assertEqual(spec["root_calls"], len(spec["cases"]) * 12)
            self.assertEqual(spec["output_limit"], 200)
            self.assertEqual(spec["horizon"], 3)
            self.assertEqual(spec["presentation"], "inventory_result")
            self.assertEqual(spec["run_seed"], 42)
            self.assertEqual(len(spec["revision"]), 40)
        self.assertNotEqual(plans[0]["model"], plans[1]["model"])
        self.assertEqual(plans[1]["revision"], plans[2]["revision"])
        self.assertEqual([p["thinking"] for p in plans], [False, False, True])
        self.assertTrue(all(180000 <= p.left.seed < 182000 for p in h.panel("q35")))
        for i, p in enumerate(h.panel("q35")):
            path = h.start(p, p.left, 0, "q35", i)
            self.assertFalse(path.legacy_inspection)
            view = play_prompt.loop_messages(path.history, "inventory_result", path.receipts)
            for arm in ("plain", "typed"):
                self.assertEqual(h.prompt(arm, path, i), view)
        self.assertEqual(h.plan("grounding")["study"], "harness-v2")

    def test_replay_counts_invalid_and_truncated(self):
        with tempfile.TemporaryDirectory(prefix="halo-m6-test-") as tmp:
            folders = []
            for suite in qc.PROFILES:
                path = Path(tmp) / suite
                folders.append(path)

                def generate(arm, batch, suite=suite):
                    thinking = suite == "q35think"
                    return [
                        ("", 100, qc.THINK_LIMIT if thinking else 1, qc.THINK_LIMIT if thinking else 0, thinking, 1)
                    ] * len(batch)

                result = h.run(suite, path, generate)
                self.assertTrue(result["complete"])
                self.assertEqual(h.replay(path), result)
                self.assertEqual(result["totals"]["typed"]["invalid"], result["calls"] // 2)
            report = h.compare(folders)
            self.assertEqual(len(report["arms"]), 6)
            self.assertEqual(report["arms"]["q35think/typed"]["unclosed"], result["calls"] // 2)
            self.assertEqual(report["contrasts"]["thinking/typed"]["delta_wins"], 0)
            with self.assertRaises(SchemaError):
                h.compare([folders[0]] * 3)
            plan = folders[1] / "plan.json"
            data = json.loads(plan.read_text())
            data["revision"] = "0" * 40
            plan.write_text(json.dumps(data))
            with self.assertRaises(SchemaError):
                h.replay(folders[1])

    def test_thinking_never_becomes_an_action(self):
        tok = Characters()
        hidden = list(b'{"action_type":"pass"}')
        body = list(b'{"action_type":"chat"}')
        result = qc.split_output(hidden + [250] + body + [255, 255], tok, [255], 250)
        self.assertEqual(result, (bytes(body).decode(), len(hidden) + 1 + len(body), len(hidden) + 1, False))
        self.assertEqual(qc.split_output(hidden + [255], tok, [255], 250), ("", len(hidden), len(hidden), True))
        for reply in (("leak", 5, 4, 4, True, 1), ("", 5, 0, 0, False, 1), ("", 5, 514, 514, True, 1)):
            with self.assertRaises(SchemaError):
                qc.check_usage("q35think", reply)
        with self.assertRaises(SchemaError):
            qc.check_usage("q3", ("", 5, 3, 1, False, 1))

    def test_typed_fields_and_no_scenario_mask(self):
        g = Grammar(Characters())

        def allowed_after(prefix):
            c = Cursor(g)
            for token in prefix.encode():
                self.assertIn(token, c.allowed())
                c.advance(token)
            return c.allowed()

        def header(name, target):
            return json.dumps({"action_type": name, "target_player": target})[:-1] + ', "item_or_blueprint": "'

        self.assertNotIn(ord("P"), allowed_after('{"action_type": "trade", "target_player": "'))
        for npc in ("villager", "wandering_trader"):
            allowed_after(header("trade", npc))
        for name in ("inspect", "take_chest"):
            self.assertNotIn(ord('"'), allowed_after(header(name, None)))
        self.assertIn(ord("x"), allowed_after(header("inspect", None)))
        prefix = header("take_chest", None) + 'coal", "amount": '
        self.assertNotIn(ord("0"), allowed_after(prefix))
        self.assertIn(ord("0"), allowed_after(prefix + "1"))
        self.assertEqual(allowed_after(header("inspect", None) + 'coal", "amount": '), (ord("0"),))
        for skill, item, n, target, key in [
            ("trade", "coal", 1, "P2", "trade_target_errors"),
            ("inspect", None, 0, None, "inspect_missing_object"),
            ("take_chest", "coal", 0, None, "zero_withdrawal"),
        ]:
            raw = json.dumps(
                {"action_type": skill, "item_or_blueprint": item, "amount": n, "target_player": target, "message": ""}
            )
            self.assertFalse(ac.parse(raw).valid_json)
            self.assertEqual(qc.field_errors({"raw": raw, "parsed": False})[key], 1)

    @unittest.skipIf(torch is None, "needs torch")
    def test_thinking_budget_and_mask_are_per_row(self):
        processor = ActionProcessor(Grammar(Characters()), 2, 2, 255, 2, 250, 2)
        ids = torch.tensor([[1, 1], [1, 1]])

        def allowed():
            return processor(ids, torch.zeros((2, 256))).isfinite()

        self.assertTrue(allowed().all())
        ids = torch.cat((ids, torch.tensor([[250], [99]])), dim=1)
        mask = allowed()
        self.assertTrue(mask[0, ord("{")])
        self.assertEqual(mask[0].sum(), 1)
        self.assertTrue(mask[1].all())
        ids = torch.cat((ids, torch.tensor([[ord("{")], [99]])), dim=1)
        mask = allowed()
        self.assertTrue(mask[1, 255])
        self.assertEqual(mask[1].sum(), 1)
        ids = torch.cat((ids, torch.tensor([[ord('"')], [255]])), dim=1)
        self.assertEqual(allowed()[:, 255].tolist(), [True, True])

    def test_mindcraft_receipt_prompt_and_profile(self):
        model = MODEL_PRESETS["qwen35-4b"].hub_id
        seed = 100653
        messages = scenarios.render_prompt(scenarios.generate_scenario(seed))
        messages = [messages[0], messages[-1]]
        body = {
            "scenario_seed": seed,
            "model": model,
            "action_contract": ac.VERSION,
            "messages": messages,
            "play_arm": qc.PRESENTATION,
            "play_version": play_prompt.VERSION,
            "play_events": [],
            "temperature": 0.2,
            "max_tokens": 256,
        }
        instance = qc.Predictor.__new__(qc.Predictor)
        instance.profile = qc.PROFILES["q35"]
        instance.temperature = 0.2
        reply = json.dumps(
            {"action_type": "pass", "target_player": None, "item_or_blueprint": None, "amount": 0, "message": ""}
        )
        with tempfile.TemporaryDirectory(prefix="halo-m6-live-") as tmp:
            root = Path(tmp)
            state = proxy.ProxyRuntimeState(
                upstream_url="http://localhost:7/v1",
                api_key="",
                provider_name="modal",
                job_id="local-check",
                episodes_log=root / "log",
                spend_log=root / "cost",
                max_spend_usd=1,
            )
            with (
                patch.object(proxy.urllib.request, "build_opener") as op,
                patch.object(qc.Predictor, "__call__", return_value=[(reply, 90, 20, 0, False, 10)]) as predict,
            ):
                post = op.return_value.open
                post.return_value.__enter__.return_value.read.side_effect = lambda: json.dumps(
                    instance.chat_completion(json.loads(post.call_args.args[0].data), arm="typed")
                ).encode()
                code, result = state.forward_and_log(body)
                self.assertEqual(code, 200, result)
                predict.assert_called_once_with("typed", [play_prompt.loop_messages(messages, qc.PRESENTATION, [])])
                self.assertEqual(result["choices"][0]["message"]["content"], reply)
                with self.assertRaises(SchemaError):
                    instance.chat_completion({**body, "model": "wrong"}, arm="typed")

    def test_launcher_limits(self):
        for s in qc.PROFILES:
            args = [
                "harness-" + s,
                "--job-id",
                "model-check",
                "--usd-per-hour",
                "6",
                "--remaining-usd",
                "1.5",
                "--timeout-min",
                "4",
                "--max-spend-usd",
                "0.4",
            ]
            command = launch_sgo.command(args)
            self.assertIn("--dry-run", command)
            self.assertIn("--arg=" + s, command)
            with self.assertRaises(SchemaError):
                launch_sgo.command([*args, "--max-spend-usd", "0.75"])
