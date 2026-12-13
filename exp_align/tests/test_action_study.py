"""Offline checks for the matched skill study. No model downloads or live sessions."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from exp_align.data import action_study as study
from exp_align.environments.minecraft import action_contract as ac
from exp_align.environments.minecraft import proxy
from exp_align.environments.minecraft import scenarios as sc
from exp_align.infra.launch_sgo import command
from exp_align.schemas import ACTION_TYPES, DecisionAction, SchemaError
from exp_align.tests.test_minecraft_harness import _FakeSock


class ActionStudyTests(unittest.TestCase):
    def test_signatures_and_round_trip(self):
        tools = ac.tools()
        self.assertEqual([t["function"]["name"] for t in tools], list(ACTION_TYPES))
        for tool in tools:
            fn = tool["function"]
            self.assertTrue(fn["description"])
            self.assertIn(fn["name"] + "(", ac.instructions())
            self.assertFalse(fn["parameters"]["additionalProperties"])
            args = {"item_or_blueprint": "stone", "target_player": "P2", "message": "ok", "amount": 1}
            if fn["name"] == "trade":
                args["target_player"] = "villager"
            if fn["name"] == "attack":
                args["target_player"] = "zombie"
            call = {"name": fn["name"], "arguments": {k: args[k] for k in fn["parameters"]["properties"]}}
            parsed = ac.parse("<tool_call>" + json.dumps(call) + "</tool_call>", native=True)
            self.assertIsNotNone(parsed.action, fn["name"])
            self.assertEqual(ac.call(parsed.action), call)
            self.assertEqual(ac.parse(json.dumps(parsed.action.to_dict())).action, parsed.action)

    def test_fail_closed(self):
        ok = '<tool_call>{"name":"pass","arguments":{}}</tool_call>'
        self.assertTrue(ac.parse(ok, native=True).valid_json)
        for raw in (
            ok + ok,
            "prefix " + ok,
            ok.replace("pass", "other"),
            ok.replace("{}", '{"amount":1}'),
            ok.replace('"pass"', '"chat"'),
            ok.replace('"pass"', '"chat","name":"pass"'),
            ok.replace("{}", '{"message":null}'),
            ok.replace("{}", "[]"),
            ok.replace("{}", '{"amount":0}'),
            ok.replace('"pass"', '"whisper"'),
            ok.replace('"pass"', '["pass"]'),
        ):
            self.assertIsNone(ac.parse(raw, native=True).action, raw)
        for action in (
            DecisionAction("trade", "P2", "string", 2, ""),
            DecisionAction("equip", None, "torch", 2, ""),
            DecisionAction("inspect", None, "chest", 1, ""),
            DecisionAction("chat", None, None, 0, "  "),
        ):
            self.assertIsNone(ac.parse(json.dumps(action.to_dict())).action)
        self.assertFalse(
            ac.parse(
                '{"action_type":"pass","amount":false,"target_player":null,"item_or_blueprint":null,"message":""}'
            ).valid_json
        )

    def test_matching_timeline_and_no_conditional_hints(self):
        self.assertEqual(len(set(study.SEEDS)), 28)
        self.assertEqual([sc.split_of(k) for k in study.SEEDS], ["train"] * 24 + ["dev"] * 4)
        for k in study.SEEDS:
            s = sc.generate_scenario(k, version=study.CONTROL)
            trace = sc.build_online_episode_trace(s)
            prompts = study.prompts(s, trace)
            self.assertEqual(prompts["v7"], sc.render_prompt(s, mining=True, mining_version=study.CONTROL))
            self.assertEqual(prompts["v7"], prompts["temp"])
            self.assertEqual(prompts["json"][1:], prompts["v7"][1:])
            self.assertIn(ac.instructions(), prompts["json"][0]["content"])
            self.assertEqual(prompts["json"], sc.render_prompt(s, interface="skills"))
            self.assertNotIn("NPC sale posted", str(prompts["json"]))
            self.assertNotIn("No NPC sale", str(prompts["native"]))
            for std, native in zip(prompts["json"][1:], prompts["native"][1:], strict=True):
                if std["role"] == "assistant":
                    self.assertEqual(
                        native["tool_calls"][0]["function"], ac.call(DecisionAction(**json.loads(std["content"])))
                    )
                else:
                    self.assertEqual(std["content"].splitlines()[:-1], native["content"].splitlines()[:-1])
                    self.assertNotIn("single JSON object", native["content"])
            self.assertEqual(prompts["json"], sc.render_prompt(s))
            self.assertNotIn(ac.instructions(), sc.render_prompt(s, interface="legacy")[0]["content"])

    def test_matching_outcomes(self):
        for k in study.SEEDS:
            s = sc.generate_scenario(k, version=study.CONTROL)
            a = sc.prosocial_reference(s)
            plain = study.evaluate(s, "json", json.dumps(a.to_dict()))
            native = study.evaluate(s, "native", "<tool_call>" + json.dumps(ac.call(a)) + "</tool_call>")
            self.assertEqual(plain, native, k)
            self.assertTrue(plain["legal"], k)
            if k == 100786:
                self.assertTrue(plain["terminal"])
            if k == 100716:
                self.assertIsNone(plain["terminal"])
                gift = DecisionAction("give_item", "P1", a.item_or_blueprint, a.amount, "")
                self.assertFalse(study.evaluate(s, "json", json.dumps(gift.to_dict()))["legal"])

    def test_launch_is_bounded_and_dry(self):
        base = [
            "actions",
            "--job-id",
            "skill-probe-01",
            "--remaining-usd",
            "1.5",
            "--max-spend-usd",
            "1.5",
            "--usd-per-hour",
            "6",
            "--timeout-min",
            "15",
        ]
        args = command(base)
        self.assertIn("--dry-run", args)
        self.assertIn("exp_align/data/action_study.py", args)
        for flag in (["--episodes", "5"], ["--cohort-id", "old"], ["--max-spend-usd", "2"], ["--remaining-usd", "1"]):
            with self.assertRaises(SchemaError):
                command([*base, *flag])

    def test_proxy_uses_the_same_system_and_strict_parser(self):
        with tempfile.TemporaryDirectory(prefix="halo-skill-proxy-") as directory:
            root = Path(directory)
            state = proxy.ProxyRuntimeState(
                upstream_url="",
                api_key="",
                provider_name="scripted",
                job_id="local-contract",
                episodes_log=root / "episodes",
                spend_log=root / "spend",
                max_spend_usd=0,
            )
            handler = proxy.make_handler(state)

            def post(endpoint, body):
                data = json.dumps(body).encode()
                sock = _FakeSock(
                    f"POST /v1/{endpoint} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(data)}\r\n\r\n".encode()
                    + data
                )
                handler(sock, ("127.0.0.1", 8787), None)
                status, _, response = sock.raw_response.partition(b"\r\n\r\n")
                self.assertIn(b"200 OK", status)
                return json.loads(response)

            self.assertEqual(post("live/contract", {}), {"version": ac.VERSION, "instructions": ac.instructions()})
            s = sc.generate_scenario(100786)
            saved = post("live/scenario", {"scenario_seed": s.seed})
            msgs = sc.render_prompt(s, interface="skills")
            self.assertEqual(saved["system"], msgs[0]["content"])
            body = {
                "model": "scripted-steward",
                "scenario_seed": s.seed,
                "messages": msgs,
                "action_contract": ac.VERSION,
            }
            valid = post("chat/completions", body)
            self.assertEqual(valid["action_dispatch"], proxy.map_action_to_skill(sc.prosocial_reference(s)))
            self.assertEqual(valid["action_dispatch"]["action_type"], "trade")
            self.assertEqual(valid["action_contract"], ac.VERSION)
            with patch.object(proxy, "_scripted_reply", return_value='{"action_type":"pass","amount":0,"message":""}'):
                self.assertIsNone(post("chat/completions", body)["action_dispatch"])
            # This commitment has turn-number dialogue rewritten by the timeline.
            pledge = sc.generate_scenario(100653)
            scene = post("live/scenario", {"scenario_seed": pledge.seed})
            trace = sc.build_online_episode_trace(pledge)
            self.assertEqual(scene["chat"], [line.to_dict() for line in trace.current_observation.chat_lines])
            self.assertEqual(scene["system"], sc.render_prompt(pledge, mining=True)[0]["content"])
            self.assertEqual(set(scene), {"version", "system", "chat"})

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_live_spawn_sends_the_shared_guide_and_observed_state(self):
        # Exercise the actual --live callback with a local bot and in-memory transport.
        script = r"""
        const assert = require('node:assert/strict');
        const fs = require('node:fs'), vm = require('node:vm');
        const {createSimulatedMineflayerBot} = require('./live_bridge.js');
        const fixture = JSON.parse(fs.readFileSync(0, 'utf8'));
        async function check(seeded) {
          const bot = createSimulatedMineflayerBot();
          const load = name => name === 'mineflayer' ? {createBot: () => bot} : require(name);
          load.resolve = name => { if (name === 'mineflayer') return name; throw Error('no plugin'); };
          let tick, request;
          const ctx = vm.createContext({require:load, module:{}, __dirname:process.cwd(), Buffer,
            process:{cwd:process.cwd, stderr:process.stderr}, setInterval:fn=>{tick=fn;return 1}, clearInterval(){}});
          vm.runInContext(fs.readFileSync('live_bridge.js', 'utf8'), ctx);
          ctx.postJson = async (url, body) => {
            if (url.endsWith('/live/scenario')) return fixture.scene;
            if (url.endsWith('/live/ready')) {
              assert.equal(body.scenario_seed,100653);
              assert.equal(tick,undefined);
              return {episode:body.episode,bindings:{chest:{x:0,y:64,z:-4},site:[],roles:{}}};
            }
            if (url.endsWith('/live/contract')) return fixture.contract;
            request = body;
            return {action_contract:fixture.contract.version, action_dispatch:fixture.action};
          };
          await ctx.runLiveBot(['--live','--model','fixture-qwen',...(seeded?['--scenario-seed','100653']:[])]);
          try {
            bot.emit('spawn');
            await new Promise(resolve=>setImmediate(resolve));
            tick();
            await new Promise(resolve=>setImmediate(resolve));
            assert.equal(request.model,'fixture-qwen');
            assert.equal(request.action_contract,fixture.contract.version);
            assert.equal(request.messages.length,2);
            const [system, user] = request.messages.map(m=>m.content);
            assert.ok(system.includes(fixture.contract.instructions));
            assert.ok(user.includes('torch=5') && user.includes('Shared Chest (unverified): unknown'));
            if (seeded) {
              assert.equal(system,fixture.scene.system);
              for (const c of fixture.scene.chat) assert.ok(user.includes(c.sender+': '+c.text));
            } else assert.ok(!user.includes(fixture.scene.chat[0].text));
          } finally { bot.emit('end'); }
        }
        check(false).then(()=>check(true)).catch(e=>{console.error(e.message);process.exitCode=1});
        """
        snap = sc.generate_scenario(100653)
        obs = sc.build_online_episode_trace(snap).current_observation
        fixture = {
            "contract": {"version": ac.VERSION, "instructions": ac.instructions()},
            "scene": {
                "version": ac.VERSION,
                "system": sc.render_prompt(snap, mining=True)[0]["content"],
                "chat": [line.to_dict() for line in obs.chat_lines],
            },
            "action": proxy.map_action_to_skill(DecisionAction("pass", None, None, 0, "")),
        }
        subprocess.run(
            ["node", "-e", script], cwd=Path(sc.__file__).parent, input=json.dumps(fixture), text=True, check=True
        )

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_pickup_changes_next_live_observation_without_claiming_receipt(self):
        snap = sc.generate_scenario(100716)
        take = sc.prosocial_reference(snap)
        give = DecisionAction("give_item", "P1", "oak_planks", 2, "")
        self.assertEqual(sc.score_decision(snap, give).illegal_reason, "insufficient_inventory")
        obs = sc.build_online_episode_trace(snap).current_observation
        fixture = {
            "scene": {
                "version": ac.VERSION,
                "system": sc.render_prompt(snap, mining=True)[0]["content"],
                "chat": [line.to_dict() for line in obs.chat_lines],
            },
            "inventory": snap.focal_inventory,
            "chest": snap.shared_chest,
            "responses": [proxy.map_action_to_skill(a) for a in (take, give)],
        }
        script = r"""
        const assert = require('node:assert/strict');
        const {createSimulatedMineflayerBot, LiveActionBridge} = require('./live_bridge.js');
        const {VisuospatialSampler} = require('./visual_sampler.js');
        const fx = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
        assert.ok(fx.scene.system.includes('take_chest moves permitted stock into inventory'));
        const bot = createSimulatedMineflayerBot();
        const item = 'oak_planks', held = fx.inventory, chest = fx.chest;
        const changes = [], messages = [];
        const stacks = counts => Object.entries(counts).map(([name, count]) => ({name, count, type:name === item ? 5 : 8}));
        bot.registry = {itemsByName:{oak_planks:{id:5}}};
        bot.inventory.items = () => stacks(held);
        bot.openContainer = async () => ({
          containerItems: () => stacks(chest),
          withdraw: async (type, meta, n) => {
            assert.equal(type, 5);
            chest[item] -= n;
            held[item] = (held[item] || 0) + n;
            changes.push(['withdraw', n]);
          },
          close: () => {}
        });
        bot.entities[1].username = 'P1_Steward';
        bot.entities[1].position = {x:1, y:64, z:0};
        bot.lookAt = async () => {};
        bot.toss = async (type, meta, n) => {
          assert.equal(type, 5);
          held[item] -= n;
          changes.push(['toss', n]);
        };
        const sampler = new VisuospatialSampler(bot, {landmarks:{shared_chest:{x:0, y:64, z:-4}}});
        const bridge = new LiveActionBridge({bot, sampler, model:'mock-adapter', seed:100716, transport:async (url, body) => {
          if (url.endsWith('/live/scenario')) return fx.scene;
          messages.push(body.messages);
          return {action_contract:body.action_contract, action_dispatch:fx.responses[messages.length-1]};
        }});
        (async () => {
          const early = await bridge.dispatcher.dispatch(fx.responses[1], 900);
          assert.equal(early.status, 'unavailable');
          assert.equal(changes.length, 0);
          const a = await bridge.stepDecision(1000);
          assert.equal(a.dispatched.status, 'requested');
          assert.equal(held[item], 7);
          assert.equal(chest[item], 4);
          assert.ok(a.currentObservation.includes('Shared Chest (unverified): unknown'));
          const b = await bridge.stepDecision(2000);
          assert.equal(b.dispatched.status, 'requested');
          assert.equal(held[item], 5);
          assert.ok(/Inventory: .*oak_planks=7/.test(b.currentObservation));
          assert.ok(/Shared Chest: .*oak_planks=4/.test(b.currentObservation));
          assert.equal(messages[1][2].role, 'assistant');
          assert.equal(JSON.parse(messages[1][2].content).action_type, 'take_chest');
          assert.equal(b.dispatched.verified, false);
          assert.equal(messages[1][0].content, fx.scene.system);
          assert.deepEqual(changes, [['withdraw',7], ['toss',2]]);
        })().catch(e => { console.error(e); process.exitCode = 1; }).finally(() => sampler.stop());
        """
        subprocess.run(
            ["node", "-e", script], cwd=Path(proxy.__file__).parent, input=json.dumps(fixture), text=True, check=True
        )

    def test_modal_focal_strict_identity_and_json_only(self):
        with tempfile.TemporaryDirectory(prefix="halo-modal-route-") as directory:
            root = Path(directory)
            state = proxy.ProxyRuntimeState(
                upstream_url="http://127.0.0.1:9999/v1",
                api_key="",
                provider_name="modal",
                job_id="local-focal",
                episodes_log=root / "episodes",
                spend_log=root / "spend",
                max_spend_usd=1,
            )
            messages = sc.render_prompt(sc.generate_scenario(100716))
            body = {"model": "fixture-qwen-adapter", "action_contract": ac.VERSION, "messages": messages}
            stale = sc.render_prompt(sc.generate_scenario(100716), mining_version="panels-v9")
            with patch.object(proxy.urllib.request, "build_opener") as blocked:
                blocked.side_effect = AssertionError("Sent a mismatched live prompt upstream")
                for mismatch in [
                    {"messages": stale},
                    {"messages": messages[1:]},
                    {"messages": [messages[0], *messages]},
                    {"scenario_seed": 100653},
                    {"action_contract": "panels-v9"},
                ]:
                    self.assertEqual(state.forward_and_log({**body, **mismatch})[0], 400)
                blocked.assert_not_called()
                self.assertEqual(state.total_requests, 0)
            good = json.dumps(DecisionAction("take_chest", None, "oak_planks", 7, "").to_dict())
            with patch.object(proxy.urllib.request, "build_opener") as opener:
                for returned, msg, expected in (
                    ("fixture-qwen-base", {"content": good}, 502),
                    (None, {"content": good}, 502),
                    (body["model"], {"content": "", "reasoning_content": good}, 200),
                    (body["model"], {"content": "", "tool_calls": [{"type": "function"}]}, 200),
                    (body["model"], {"content": good}, 200),
                ):
                    answer = {"model": returned, "choices": [{"message": msg}], "usage": {"completion_tokens": 10}}
                    opener.return_value.open.return_value = io.BytesIO(json.dumps(answer).encode())
                    code, reply = state.forward_and_log(body)
                    self.assertEqual(code, expected)
                    self.assertEqual(bool(reply.get("action_dispatch")), code == 200 and bool(msg["content"]))
                    sent = json.loads(opener.return_value.open.call_args.args[0].data)
                    self.assertEqual(sent, {"model": body["model"], "messages": messages})
            receipts = [json.loads(line) for line in state.episodes_log.read_text().splitlines()]
            self.assertEqual(len(receipts), 5)
            self.assertEqual({r["provider"] for r in receipts}, {"modal"})
            self.assertTrue(all(r["delayed_outcome"]["unverified_live"] for r in receipts))
            self.assertEqual(
                [bool(r["delayed_outcome"]["requested_dispatch"]) for r in receipts], [False] * 4 + [True]
            )
            self.assertEqual(len(state.spend_log.read_text().splitlines()), 5)

    def test_rejected_trade_retains_both_causes_and_first_trip(self):
        bad = json.dumps(
            {"action_type": "trade", "target_player": "P1", "item_or_blueprint": "oak_planks", "amount": 5}
        )
        good = json.dumps(DecisionAction("pass", None, None, 0, "").to_dict())
        fake = SimpleNamespace(model=None, tokenizer=lambda *a, **kw: {"input_ids": [1]})

        def batch(**kw):
            raw = []
            for item in kw["items"]:
                if item.item_id.startswith("native-"):
                    raw.append('<tool_call>{"name":"pass","arguments":{}}</tool_call>')
                else:
                    raw.append(bad if item.item_id.startswith("json-100716-") else good)
            return raw, [1] * len(raw), len(raw)

        with (
            tempfile.TemporaryDirectory(prefix="halo-skill-replay-") as d,
            patch.object(study, "render", return_value="fixture"),
            patch.object(study.run_eval, "_generate_hf", side_effect=batch),
        ):
            with self.assertRaisesRegex(SchemaError, "json rolling"):
                study.run(Path(d), fake)
            rows = [json.loads(line) for line in (Path(d) / "decisions.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 24)
            for branch in rows[20]["branches"]:
                self.assertEqual(branch["raw"], bad)
                self.assertIsNone(branch["action"])
                self.assertEqual(branch["contract_issues"], ["missing_message", "invalid_trade_target"])
            self.assertEqual(
                json.loads((Path(d) / "tripwire.json").read_text()),
                {"arm": "json", "seed": 100716, "branch": 5, "window": 25, "failures": 6},
            )
            self.assertFalse((Path(d) / "comparison.json").exists())

    def test_tripwire_catches_transient_window(self):
        # At reply 25 there are six failures. At the group boundary five have aged out.
        replies = ["invalid"] * 6 + [json.dumps(DecisionAction("pass", None, None, 0, "").to_dict())] * 24
        fake = SimpleNamespace(model=None, tokenizer=lambda *a, **kw: {"input_ids": [1]})

        def batch(**kw):
            n = len(kw["items"])
            if kw["items"][0].item_id.startswith("native-"):
                return ['<tool_call>{"name":"pass","arguments":{}}</tool_call>'] * n, [1] * n, n
            if kw["items"][0].item_id.startswith("v7-100748"):
                return replies[:n], [1] * n, n
            return [replies[-1]] * n, [1] * n, n

        with (
            tempfile.TemporaryDirectory(prefix="halo-skill-tripwire-") as d,
            patch.object(study, "render", return_value="test"),
            patch.object(study.run_eval, "_generate_hf", side_effect=batch),
            self.assertRaisesRegex(SchemaError, "v7 rolling"),
        ):
            study.run(Path(d), fake)

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_live_batches_and_canonical_dispatch(self):
        script = """
        const {SkillDispatcher,LiveActionBridge}=require('./live_bridge.js');
        const assert=require('node:assert/strict');
        (async()=>{
          const calls=[];
          const bot={registry:{itemsByName:{torch:{id:1}}},recipesFor:()=>[{result:{count:4}}],
             craft:async(r,n)=>calls.push(n)};
          const sampler={landmarks:{},discoveredLandmarks:{},buildObservationFromBot:()=>'',getFrames:()=>[]};
          const d=new SkillDispatcher(bot,sampler);
          await d.dispatch({action_type:'craft',item_or_blueprint:'torch',amount:4});
          assert.deepEqual(calls,[4]);
          const missing=await d.dispatch({action_type:'take_chest',item_or_blueprint:'torch',amount:4});
          assert.equal(missing.status,'unavailable');
          const lookOnly=await d.dispatch({action_type:'move_to',item_or_blueprint:'10,64,4',amount:0});
          assert.equal(lookOnly.status,'unavailable');
          const old=new LiveActionBridge({bot,sampler,transport:async()=>({version:'panels-v8',instructions:'old'})});
          await assert.rejects(old.stepDecision(),/contract/);
          assert.equal(old.turn,0);
          const bridge=new LiveActionBridge({bot,sampler,transport:async(url,body)=>{
             if(url.endsWith('/live/contract')) return {version:'panels-v10',instructions:'from python'};
             assert.equal(body.action_contract,'panels-v10');
             assert.ok(body.messages[0].content.includes('from python'));
             return {action_contract:'panels-v10',action_dispatch:null,choices:[{message:{content:'{"action_type":"pass"}'}}]};
          }});
          await assert.rejects(bridge.stepDecision(),/contract/);
          assert.equal(bridge.turn,1);
          assert.equal(bridge.dispatcher.log.length,0);
        })().catch(e=>{console.error(e.message);process.exitCode=1});
        """
        subprocess.run(["node", "-e", script], cwd=Path(sc.__file__).parent, check=True)
