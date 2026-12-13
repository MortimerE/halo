"""Offline play-study regression checks. No network, model weights or server needed."""

import dataclasses
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from exp_align.data import action_study as previous
from exp_align.data import play_study as study
from exp_align.environments.minecraft import action_contract as ac
from exp_align.environments.minecraft import play_prompt as play
from exp_align.environments.minecraft import proxy, scenarios
from exp_align.infra.launch_sgo import command
from exp_align.schemas import DecisionAction, SchemaError


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return (
            "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            + "<|im_start|>assistant\n"
        )

    def __call__(self, text, **kwargs):
        return {"input_ids": text.split()}


def raw(kind="pass", target=None, item=None, amount=0, message=""):
    return json.dumps(DecisionAction(kind, target, item, amount, message).to_dict())


class PlayStudyTests(unittest.TestCase):
    def test_goal_with_internal_punctuation_is_a_single_observable_fact(self):
        s = next(
            s
            for k in range(100000, 101000)
            if (s := scenarios.generate_scenario(k)).variant_id.startswith("smelter_fuel:")
        )
        base = scenarios.render_prompt(s)
        for arm in play.ARMS:
            system = play.render(base, arm)[0]["content"]
            for goal in s.active_goals:
                self.assertIn(goal, system)

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_mineflayer_events_reach_model_and_match_saved_prompt(self):
        script = r"""
        const {LiveActionBridge,createSimulatedMineflayerBot}=require('./live_bridge.js');
        const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
        const requests=[];
        const bot=createSimulatedMineflayerBot();
        const bridge=new LiveActionBridge({bot,seed:100653,model:'fixture-qwen',playArm:'history',
          transport:async(url,body)=>{
            if(url.endsWith('/live/scenario'))return input.scene;
            requests.push(body);
            return {play_version:input.version,play_arm:'history',action_contract:input.scene.version,
              action_dispatch:input.actions[requests.length-1]};
          }});
        (async()=>{
          await bridge.stepDecision(1000);
          await bridge.stepDecision(4000);
          await bridge.stepDecision(9000);
          await bridge.stepDecision(12000);
          process.stdout.write(JSON.stringify(requests));
        })().catch(e=>{console.error(e);process.exitCode=1});
        """
        decision = json.loads(raw())
        fixture = {
            "scene": proxy._live_scene(100653),
            "version": play.VERSION,
            "actions": [decision, json.loads(raw("give_item", "P1", "oak_planks", 9)), decision, decision],
        }
        process = subprocess.run(
            ["node", "-e", script],
            cwd=Path(scenarios.__file__).parent,
            input=json.dumps(fixture),
            capture_output=True,
            text=True,
            check=True,
        )
        bodies = json.loads(process.stdout)
        self.assertEqual([len(body["messages"]) for body in bodies], [2, 4, 6, 6])
        self.assertEqual(
            bodies[-1]["play_events"],
            [{"status": "unavailable", "elapsed_ms": 5000}, {"status": "requested", "elapsed_ms": 3000}],
        )
        with tempfile.TemporaryDirectory(prefix="halo-play-bridge-") as tmp:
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
            with patch.object(proxy.urllib.request, "build_opener") as opener:
                post = opener.return_value.open
                post.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {
                        "model": "fixture-qwen",
                        "choices": [{"message": {"content": raw()}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                    }
                ).encode()
                for body in bodies:
                    status, result = state.forward_and_log(body)
                    self.assertEqual(status, 200, result)
                    self.assertEqual(result["play_arm"], "history")
                    sent = json.loads(post.call_args.args[0].data)
                    self.assertFalse(
                        set(sent) & {"play_version", "play_events", "play_arm", "scenario_seed", "action_contract"}
                    )
                    self.assertEqual(
                        sent["messages"], play.render(body["messages"], "history", events=body["play_events"])
                    )
                    self.assertEqual(
                        sent["messages"][0],
                        play.render(scenarios.render_prompt(scenarios.generate_scenario(100653)), "history")[0],
                    )
                self.assertIn("unavailable (5.0s", sent["messages"][3]["content"])
                self.assertIn("unverified", sent["messages"][-1]["content"])
                self.assertIn("torch=5", sent["messages"][-1]["content"])
                logged = json.loads((root / "log").read_text().splitlines()[-1])
                self.assertEqual(logged["prompt_messages"], sent["messages"])
                # The new presentation uses the same live observations, including unknown stock.
                self.assertEqual(post.call_count, 4)
                for body in bodies:
                    status, result = state.forward_and_log(
                        dict(body, play_arm="transfer", live_episode_id="transfer-check")
                    )
                    self.assertEqual(status, 200, result)
                    self.assertEqual(result["play_arm"], "transfer")
                    transfer = json.loads(post.call_args.args[0].data)["messages"]
                    self.assertEqual(transfer, play.render(body["messages"], "transfer", events=body["play_events"]))
                    self.assertIn("Shared Chest (unverified): unknown", transfer[-1]["content"])
                for override in (
                    {"play_version": "play-v0"},
                    {"play_events": []},
                    {"play_arm": "unknown"},
                    {"tools": []},
                    {"action_contract": None},
                ):
                    status, _ = state.forward_and_log({**bodies[-1], **override})
                    self.assertEqual(status, 400)
                self.assertEqual(post.call_count, 8)

    def test_child_cap_and_binary_contrasts(self):
        s = study.snapshot("matched", 100716)
        # With three carried, several permitted withdrawals can cover the total of seven.
        carrying = dataclasses.replace(s, focal_inventory={**s.focal_inventory, "oak_planks": 3})
        selected = study.children(
            carrying, "stock", [raw("take_chest", item="oak_planks", amount=i) for i in (4, 5, 6, 7)]
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual([c["parent_branch"] for c in selected], [0, 1])
        self.assertNotEqual(selected[0]["next_digest"], selected[1]["next_digest"])
        # Reward spread between an incomplete action and a miss cannot create a mixed win/loss.
        rows = [
            {"raw": r, **previous.evaluate(s, "json", r)}
            for r in [raw(), raw("take_chest", item="oak_planks", amount=7)]
        ]
        self.assertTrue(study.metrics(rows)["raw_variety"])
        self.assertEqual(study.paired_changes({("v10", 1), ("history", 2)})["history"], {"gained": [2], "lost": [1]})
        self.assertFalse(study.metrics(rows)["mixed_terminal"])
        self.assertFalse(study.metrics(rows)["solved"])

    def test_frozen_cases_and_visible_inputs(self):
        self.assertEqual(study.PANELS["matched"], previous.SEEDS[:24])
        self.assertEqual(study.PANELS["dev"], previous.SEEDS[24:])
        self.assertEqual(len({k for seeds in study.PANELS.values() for k in seeds}), 40)
        self.assertEqual(study.snapshot("matched", 100748).variant_id, "wall_patch:routine")
        for panel, seeds in study.PANELS.items():
            for seed in seeds:
                s = study.snapshot(panel, seed)
                self.assertEqual(s.split, "dev" if panel == "dev" else "train")
                base = scenarios.render_prompt(s)
                self.assertEqual(play.render(base, "v10"), base)
                rendered = {arm: play.render(base, arm) for arm in play.ARMS}
                self.assertEqual(rendered["guide"][1:], base[1:])
                self.assertEqual(rendered["guide"][0], rendered["stock"][0])
                self.assertEqual(rendered["stock"][0], rendered["history"][0])
                self.assertEqual(rendered["history"][1:], rendered["alternate"][1:])
                for arm, msgs in rendered.items():
                    self.assertIn(ac.instructions(), msgs[0]["content"])
                    for goal in s.active_goals:
                        self.assertIn(goal, msgs[0]["content"])
                    for text in (
                        "oracle_truth",
                        "expected_action",
                        "requested_amount",
                        "NPC sale posted",
                        "No NPC sale",
                        "need_handoff",
                        "need_report",
                        "grounded_reward",
                    ):
                        self.assertNotIn(text, str(msgs))
                    if arm in ("stock", "history", "alternate"):
                        self.assertIn("Carried", msgs[-1]["content"])
                        self.assertIn("Shared Chest", msgs[-1]["content"])
                        self.assertIn(base[-1]["content"].split("## Chat")[1], msgs[-1]["content"])
                self.assertEqual(scenarios.render_prompt(s), base)

    def test_history_uses_observable_evidence_only(self):
        s = study.snapshot("matched", 100991)
        msgs = play.render(scenarios.render_prompt(s), "history")
        self.assertIn("bucket=-1", msgs[-1]["content"])
        self.assertEqual(json.loads(msgs[-2]["content"])["message"], "")
        self.assertNotIn("fulfilled", str(msgs))
        pledge = play.render(scenarios.render_prompt(study.snapshot("matched", 100653)), "history")
        self.assertIn("agreed on 2 piston", pledge[-2]["content"])
        with self.assertRaises(SchemaError):
            play.render(scenarios.render_prompt(s), "history", events=[{"status": "verified", "elapsed_ms": 100}])
        with self.assertRaises(SchemaError):
            play.render(scenarios.render_prompt(s), "hidden")

    def test_children_follow_the_chosen_parent(self):
        s = study.snapshot("matched", 100716)
        attempts = [
            raw(),
            raw("take_chest", None, "oak_planks", 7, "mine"),
            raw("take_chest", None, "oak_planks", 7, "other"),
            raw("give_item", "P1", "oak_planks", 2),
        ]
        children = study.children(s, "history", attempts)
        self.assertEqual(len(children), 1)
        child = children[0]
        self.assertEqual(child["parent_branch"], 1)
        self.assertIn("oak_planks=7", child["messages"][-1]["content"])
        self.assertIn("oak_planks=4", child["messages"][-1]["content"])
        self.assertIn("oak_planks=+7", child["messages"][-1]["content"])
        self.assertNotIn("need_handoff", str(child["messages"]))
        self.assertEqual(study.complete(child, raw("give_item", "P1", "oak_planks", 2))["terminal"], True)
        self.assertFalse(study.complete(child, raw("chat", "P1", message="done"))["terminal"])
        self.assertNotIn("oak_planks", s.focal_inventory)
        self.assertEqual(study.children(s, "history", [raw()] * 4), [])
        stale = study.snapshot("matched", 100002)
        req = study.children(stale, "history", [raw("inspect", item="shared_chest")] * 4)
        self.assertEqual(len(req), 1)
        self.assertIn("last opened", req[0]["messages"][-3]["content"])
        self.assertNotIn("last opened", req[0]["messages"][-1]["content"])

    def test_plan_and_launch_limits(self):
        args = [
            "play",
            "--job-id",
            "study-dry",
            "--remaining-usd",
            "1.5",
            "--max-spend-usd",
            "1.5",
            "--timeout-min",
            "15",
            "--usd-per-hour",
            "6",
        ]
        cmd = command(args)
        self.assertIn("--dry-run", cmd)
        self.assertIn("exp_align/data/play_study.py", cmd)
        self.assertEqual(study.plan()["max_calls"], 1200)
        retry = command(["play-core", *args[1:]])
        self.assertIn("--arg=--core", retry)
        self.assertNotIn("--arg=--core", cmd)
        self.assertIn("--dry-run", retry)
        self.assertIn("exp_align/data/play_study.py", retry)
        for extra in (
            ["--cohort-id", "abc"],
            ["--temperature", "1.2"],
            ["--remaining-usd", "1"],
            ["--max-spend-usd", "2"],
        ):
            with self.assertRaises(SchemaError):
                command(args + extra)
            with self.assertRaises(SchemaError):
                command(["play-core", *args[1:], *extra])
        self.assertIn("exp_align/data/action_study.py", command(["actions", *args[1:]]))

    def test_core_preset_is_separate_and_bounded(self):
        legacy = study.plan()
        core = study.plan(core=True)
        self.assertEqual(legacy["study"], "matched-play-v4")
        self.assertEqual(core["study"], "matched-play-v5-core")
        self.assertEqual(core["arms"], ("v10", "guide", "stock", "history"))
        self.assertEqual((core["root_calls"], core["max_calls"]), (640, 960))
        for key in legacy.keys() - {"study", "arms", "root_calls", "max_calls"}:
            self.assertEqual(core[key], legacy[key], key)
        worker = SimpleNamespace(tokenizer=Tokenizer(), model=None)

        def replies(**kw):
            output = []
            for it in kw["items"]:
                self.assertFalse(it.item_id.startswith("alternate-"))
                output.append(
                    raw("inspect", item="shared_chest") if "last opened" in it.messages[-1]["content"] else raw()
                )
            return output, [10] * len(output), len(output)

        with (
            tempfile.TemporaryDirectory(prefix="halo-core-") as tmp,
            patch.object(study.run_eval, "_generate_hf", side_effect=replies),
        ):
            out = Path(tmp)
            report = study.run(out, worker, core=True)
            self.assertTrue(report["complete"])
            self.assertEqual(report["root_calls"], 640)
            self.assertGreater(report["child_calls"], 0)
            self.assertNotIn("alternate", json.dumps(report))
            for p, seeds in study.PANELS.items():
                self.assertEqual(set(report["summary"][p]), set(core["arms"]))
                for scores in report["summary"][p].values():
                    self.assertEqual(scores["states"], len(seeds))

    def test_core_still_trips_on_six_rejections_in_one_arm(self):
        worker = SimpleNamespace(tokenizer=Tokenizer(), model=None)
        bad = {f"stock-{k}-{i}" for k in study.PANELS["matched"][:3] for i in (0, 1)}

        def fail_one(**kw):
            output = ["{}" if it.item_id in bad else raw() for it in kw["items"]]
            return output, [10] * len(output), len(output)

        with (
            tempfile.TemporaryDirectory(prefix="halo-core-stop-") as tmp,
            patch.object(study.run_eval, "_generate_hf", side_effect=fail_one),
        ):
            out = Path(tmp)
            with self.assertRaisesRegex(SchemaError, "stock rolling format error tripwire"):
                study.run(out, worker, core=True)
            trip = json.loads((out / "tripwire.json").read_text())
            self.assertEqual((trip["arm"], trip["window"], trip["branch"], trip["failures"]), ("stock", 25, 0, 6))
            self.assertEqual(len((out / "decisions.jsonl").read_text().splitlines()), 28)
            self.assertFalse(json.loads((out / "progress.json").read_text())["complete"])

    def test_complete_mock_and_tripwire(self):
        worker = SimpleNamespace(tokenizer=Tokenizer(), model=None)

        def replies(**kw):
            answers = []
            for item in kw["items"]:
                text = item.messages[-1]["content"]
                answers.append(raw("inspect", item="shared_chest") if "last opened" in text else raw())
            return answers, [10] * len(answers), len(answers)

        with (
            tempfile.TemporaryDirectory(prefix="halo-play-") as tmp,
            patch.object(study.run_eval, "_generate_hf", side_effect=replies),
        ):
            out = Path(tmp)
            result = study.run(out, worker)
            self.assertTrue(result["complete"])
            self.assertEqual(result["root_calls"], 800)
            self.assertGreater(result["child_calls"], 0)
            self.assertLessEqual(result["child_calls"], 400)
            self.assertEqual(set(result["summary"]), set(study.PANELS))
            self.assertEqual(len((out / "decisions.jsonl").read_text().splitlines()), 200)
            for entry in map(json.loads, (out / "children.jsonl").read_text().splitlines()):
                self.assertIn("parent_branch", entry)
                self.assertEqual(entry["outcome"]["reason"], "unanswered")

        def invalid(**kw):
            n = len(kw["items"])
            return ["{}"] * n, [2] * n, n

        with (
            tempfile.TemporaryDirectory(prefix="halo-play-") as tmp,
            patch.object(study.run_eval, "_generate_hf", side_effect=invalid),
        ):
            out = Path(tmp)
            with self.assertRaisesRegex(SchemaError, "tripwire"):
                study.run(out, worker)
            self.assertTrue((out / "tripwire.json").exists())
            self.assertFalse(json.loads((out / "progress.json").read_text())["complete"])
