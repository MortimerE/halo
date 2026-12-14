"""Contract tests for the four diagnostic Paper arms."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import qwen_mining as qm
from exp_align.eval import paper_policy as policy
from exp_align.eval import paper_study as study
from exp_align.infra import paper_study as launcher
from exp_align.schemas import SchemaError
from exp_align.tests.test_paper_policy import action, worker_reply
from exp_align.tests.test_paper_visual_policy import view


def history(arm, raw, *, status="unavailable"):
    spec = policy.study_info(arm)
    before = view(pack={"coal": 6})
    body = policy._request(spec, before, [])
    reply = {**worker_reply(raw), "model": spec["model"], "revision": spec["revision"]}
    turn = policy._turn(spec, before, body, reply)
    event = {**turn, "receipt": {"skill": policy.parse(raw).action_type, "status": status}}
    messages = policy.prompt_messages(spec, view(2), [event])
    return turn, messages


class StudyPrompt(unittest.TestCase):
    def test_template_trims_edges_only(self):
        messages = [{"role": "assistant", "content": " \nA  B \t"}]
        for preset in ("qwen35-4b", "qwen3-4b"):
            suffix = qm.MODEL_PRESETS[preset].assistant_message_template
            text = "<|im_start|>assistant\nA  B<|im_end|>\n" + suffix
            if preset == "qwen35-4b":
                qm.check_template(messages, text, preset=preset)
            else:
                with self.assertRaises(SchemaError):
                    qm.check_template(messages, text, preset=preset)
            with self.assertRaises(SchemaError):
                qm.check_template(messages, text.replace("A  B", "A B"), preset=preset)

    def test_factorial(self):
        raw = action(item="shared_chest")
        messages = {arm: history(arm, raw)[1] for arm in "ABCD"}
        self.assertEqual(messages["A"][:2], policy.prompt_messages(policy.info("q35"), view(pack={"coal": 6}), []))
        self.assertEqual(messages["A"][:-1], messages["C"][:-1])
        self.assertEqual(messages["B"][:-1], messages["D"][:-1])
        self.assertEqual(messages["A"][1:], messages["B"][1:])
        self.assertEqual(messages["C"][1:], messages["D"][1:])
        for arm, rows in messages.items():
            self.assertEqual("I=item_id" in rows[0]["content"], arm in "BD")
            self.assertEqual("Argument feedback" in rows[-1]["content"], arm in "CD")
            self.assertIn('"status":"unavailable"', rows[-1]["content"])

    def test_public_only(self):
        deposit = action("deposit_chest", "coal", 9)
        self.assertIn("exceeds", history("C", deposit)[1][-1]["content"])
        for raw, status in ((deposit, "blocked"), (action(item="coal"), "unavailable")):
            self.assertNotIn("Argument feedback", history("D", raw, status=status)[1][-1]["content"])

    def test_raw_preserved(self):
        raw = " \n" + action(item="shared_chest", message="a</think>b<|im_end|>") + " \n"
        turn, rows = history("D", raw)
        self.assertEqual(turn["raw"], raw)
        self.assertNotIn("</think>", rows[2]["content"])
        self.assertNotIn("<|im_end|>", rows[2]["content"])
        self.assertEqual(policy.parse(rows[2]["content"]), policy.parse(raw))

    def test_unrecognized_arm(self):
        with self.assertRaises(SchemaError):
            policy.study_info("AB")


class StudyRun(unittest.TestCase):
    def test_panel_is_disjoint_matched_and_pinned(self):
        plans = [study.plan(arm) for arm in policy.ARMS]
        self.assertTrue(all(p["cases"] == plans[0]["cases"] for p in plans))
        models = {key: c for key, c, _ in study.cases(False)}
        self.assertEqual(len(models), 14)
        self.assertEqual(sum(c.decisions for c in models.values()), study.CALLS)
        earlier = {155004, 155017, 155196, 155437, 155539, 155012, 155018, 155024, 155109, 155138}
        self.assertFalse({c.seed for c in models.values()} & earlier)
        self.assertEqual(len(study.cases(True)), 28)
        for key, c, _ in study.cases(True):
            self.assertEqual(models[key.rsplit("-", 1)[0] + "-model"], c)
        with self.assertRaises(SchemaError):
            study.admit({})

    def test_attempt_saved_on_error_and_no_retry(self):
        worker = Mock()
        worker.spec = policy.info("q35")
        worker.complete.side_effect = SchemaError("Pinned Qwen template mismatch")
        attempts = []
        save = Mock()
        model = study.Direct("A", worker, attempts, save)
        model.key = "test"
        with self.assertRaisesRegex(SchemaError, "template mismatch"):
            model.choose(view(), [])
        self.assertEqual(attempts, [{"case": "test", "turn": 1, "request": policy._request(model.info, view(), [])}])
        worker.complete.assert_called_once()
        save.assert_called_once()
        model.attempts = [{}] * study.CALLS
        with self.assertRaises(SchemaError):
            model.choose(view(), [])
        worker.complete.assert_called_once()

    def test_replay_cannot_switch_arm_or_change_sampler(self):
        turn, _ = history("A", action(item="shared_chest"))
        self.assertIsNotNone(policy.replay(policy.study_info("A"), turn["view"], [], turn))
        for spec in (policy.study_info("C"), {**policy.study_info("A"), "run_seed": 43}):
            with self.assertRaises(SchemaError):
                policy.replay(spec, turn["view"], [], turn)

    def test_launch_four_detached_apps_and_guard_output(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(launcher, "sdk"),
            patch.object(launcher, "application") as application,
            patch.object(launcher, "emit_final_json"),
        ):
            applications = []
            for arm in policy.ARMS:
                app, fn = Mock(), Mock()
                app.app_id = f"app-{arm}"
                app.run.return_value = nullcontext()
                fn.spawn.return_value.object_id = f"call-{arm}"
                applications.append((app, fn))
            application.side_effect = applications
            out = Path(tmp) / "run"
            for amount in (None, 5.99, float("nan"), float("inf")):
                with self.assertRaises(SchemaError):
                    launcher.launch(out, amount)
            self.assertFalse(out.exists())
            launcher.launch(out, 6)
            receipt = json.loads((out / "launch.json").read_text())
            self.assertEqual(len({job["path"] for job in receipt["jobs"].values()}), 4)
            for (app, fn), arm in zip(applications, policy.ARMS, strict=True):
                app.run.assert_called_once_with(detach=True)
                fn.spawn.assert_called_once()
                self.assertEqual(fn.spawn.call_args.args[2], arm)
                self.assertEqual(receipt["jobs"][arm]["call"], f"call-{arm}")
            with self.assertRaises(FileExistsError):
                launcher.launch(out, 6)

    def test_partial_launch_is_recoverable(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(launcher, "sdk") as sdk,
            patch.object(launcher, "application") as application,
            patch.object(launcher, "emit_final_json"),
            patch.object(launcher, "compare") as compare,
        ):
            app, fn = Mock(), Mock()
            app.app_id = "app"
            app.run.return_value = nullcontext()
            fn.spawn.return_value.object_id = "call"
            application.side_effect = [(app, fn), RuntimeError("disconnect")]
            out = Path(tmp) / "run"
            with self.assertRaisesRegex(RuntimeError, "disconnect"):
                launcher.launch(out, 6)
            receipt = json.loads((out / "launch.json").read_text())
            self.assertEqual(list(receipt["jobs"]), ["A"])
            volume = sdk.return_value.Volume.from_name.return_value
            volume.read_file.side_effect = [[b'{"status":"failed"}'], [b'{"attempts":[{}]}']]
            launcher.fetch(out)
            self.assertTrue((out / "A/evidence.json").exists())
            compare.assert_not_called()
