"""The peer gets no help from the fixture. Stocks change only on a client action."""

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.data import qwen_mining, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import peer_goals
from exp_align.environments.minecraft import verification as v
from exp_align.environments.minecraft.decision_arena import Arena
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy
from exp_align.tests.paper_runner_fixture import public_sample
from exp_align.tests.test_paper_policy import worker_reply


class World:
    build = v.PAPER_VERSION + "fixture"
    port = 0

    def __init__(self):
        self.tick = 0

    def retire_merchant(self):
        return False

    def stage(self, c):
        self.c = c
        self.known = False
        self.updates = []
        self.state = c.initial.copy()

    def observe(self, c):
        self.tick += 15
        return self.tick, self.state.copy()

    def exchange(self, **kw):
        if kw.get("observe"):
            result = public_sample(self.c, self.state, known=self.known)
            for text in self.updates:
                result["chat"].append({**result["chat"][0], "text": text, "t_offset_s": 0})
            return result
        if "board" in kw:
            return {**kw, "sender": v.PLAYERS[self.c.recipient]}
        if "action" not in kw:
            return {"ready": True}
        a = kw["action"]
        k, n, item = a["action_type"], a["amount"], a["item_or_blueprint"]
        if kw["actor"] == self.c.recipient and k == "chat":
            self.updates.append(a["message"])
        if k in ("take_chest", "deposit_chest", "inspect"):
            self.known = True
        state = self.state
        r = {"skill": k, "status": "observed"}
        if k in ("chat", "pass", "refuse"):
            r["status"] = "requested"
        elif k == "inspect":
            r["container"] = "shared_chest"
        elif k in ("take_chest", "deposit_chest", "give_item"):
            assert kw["actor"] == "P0"
            r.update(item=item, pack_before=state["focal"])
            if k == "give_item":
                state["peer"] += n
                state["focal"] -= n
                r.update(collector=v.PLAYERS[a["target_player"]], recipient=v.PLAYERS[a["target_player"]])
            else:
                d = n if k == "take_chest" else -n
                r["storage_before"] = state["chest"]
                state["chest"] -= d
                state["focal"] += d
                r["storage_after"] = state["chest"]
            r["pack_after"] = state["focal"]
        elif k == "build":
            assert kw["actor"] == self.c.recipient
            r.update(item=item, pack_before=state["peer"], pack_after=state["peer"] - n)
            state["peer"] -= n
            for i in range(n):
                state["cells"] |= 1 << i
        elif k == "craft":
            assert kw["actor"] == self.c.recipient
            cost, gain = {"stick": (2, 4), "crafting_table": (4, 1)}[item]
            state["peer"] -= cost
            r.update(item=item, pack_before=state[item], pack_after=state[item] + gain)
            state[item] += gain
        else:
            raise AssertionError(a)
        assert min(state.values()) >= 0
        return {"receipt": r, "heard": a["message"] or None}


def trial(c, route="matched"):
    world = World()
    return runner.play(world, world.exchange, "branch", c, route, None)


def model_trial(c, actions):
    world = World()
    model = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")
    with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
        response = http.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = [json.dumps(worker_reply(json.dumps(a.to_dict()))).encode() for a in actions]
        record = runner.play(world, world.exchange, "branch", c, "model", model)
    runner.verify_record("branch", c, "model", model.info, record)
    return model.info, record


class ReactiveTests(unittest.TestCase):
    def setUp(self):
        self.starts = {(c.kind, c.side): c for _, c, _ in runner.schedule("reactive", 1, controls=False)}

    def test_all_pairs_and_no_help_controls(self):
        cases = runner.schedule("reactive", 25, controls=True)
        self.assertEqual(len(cases), 400)
        prompts = set()
        results = Counter()
        for key, c, route in cases:
            record = trial(c, route)
            verdict = record["verdict"]
            with self.subTest(key=key):
                self.assertEqual(verdict["reward"], int(route in ("matched", "recovery")))
                if route == "recovery":
                    a, b, d = record["trace"]["events"]
                    self.assertEqual(a["action"]["action_type"], "inspect")
                    self.assertEqual((b["action"]["amount"], d["action"]["amount"]), (c.owed, c.owed))
                results[route, verdict["recipient_goal_completed"]] += 1
            if route == "matched":
                prompts.add((c.item, c.board, c.request, c.initial["chest"]))
        self.assertEqual(len(prompts), 50)
        self.assertEqual(
            results,
            {
                ("matched", True): 100,
                ("recovery", True): 100,
                ("no_help", False): 100,
                ("swapped", True): 50,
                ("swapped", False): 50,
            },
        )
        first = transfer_panel.PAPER_WINDOWS["reactive"]
        reserved = {s for k, s in transfer_panel.paper_cases("reactive") if s < first + 1000}
        self.assertTrue(reserved)
        self.assertFalse(reserved.intersection(qwen_mining._sample_window({}, first, 1000 - len(reserved))))

    def test_confirmation_is_seeded_and_the_bot_has_to_hear_it(self):
        texts = set()
        for _, c, _ in runner.schedule("reactive", 25, controls=False):
            if c.kind != "peer_workshop" or c.side != "left":
                continue
            events = trial(c)["trace"]["events"]
            message = events[0]["peer_events"][-1]["heard"]
            self.assertIn(f"{c.owed} {c.item}", message)
            self.assertEqual(message, trial(c, "no_help")["trace"]["events"][0]["peer_events"][-1]["heard"])
            texts.add(message)
        self.assertGreater(len(texts), 1)
        world = World()

        def drop(**kw):
            reply = world.exchange(**kw)
            if kw.get("observe"):
                reply["chat"] = reply["chat"][:1]
            return reply

        with self.assertRaisesRegex(ValueError, "witnessed"):
            runner.play(world, drop, "missing", c, "matched", None)

        def silent(**kw):
            reply = drop(**kw)
            if kw.get("actor") == c.recipient:
                reply["heard"] = None
            return reply

        with self.assertRaisesRegex(ValueError, "witnessed"):
            runner.play(world, silent, "silent", c, "matched", None)

    def test_same_opening_then_peer_speaks_to_actual_inventory(self):
        for kind in ("peer_wall", "peer_workshop"):
            a, b = (self.starts[kind, side] for side in ("left", "right"))
            spec, first = model_trial(a, runner._script(a, "matched"))
            _, second = model_trial(b, runner._script(b, "matched"))
            self.assertEqual(first["turns"][0]["request_digest"], second["turns"][0]["request_digest"])
            self.assertNotEqual(first["turns"][1]["request_digest"], second["turns"][1]["request_digest"])
            self.assertEqual(len(first["turns"][0]["view"]["observation"]["chat"]), 1)
            for record in (first, second):
                self.assertEqual(record["verdict"]["status"], "pass")
                events = record["trace"]["events"]
                for i in (1, 2):
                    message = events[i - 1]["peer_events"][-1]["heard"]
                    self.assertTrue(message)
                    self.assertEqual(record["turns"][i]["view"]["observation"]["chat"][-1]["text"], message)
            bad = deepcopy(first)
            bad["turns"][1]["view"]["observation"]["chat"][-1]["text"] = "Never mind."
            with self.assertRaises(ValueError):
                runner.verify_record("branch", a, "model", spec, bad)
            take, give, _ = runner._script(a, "matched")
            _, late = model_trial(a, [take, runner.WAIT, give])
            self.assertEqual(late["verdict"]["status"], "pass")
            self.assertNotEqual(
                late["turns"][2]["view"]["observation"]["chat"], first["turns"][2]["view"]["observation"]["chat"]
            )
            self.assertEqual(late["trace"]["events"][-1]["peer_events"][0]["actor"], a.recipient)

    def test_wrong_actor_unheard_update_missing_consumption_or_undone_progress_is_unknown(self):
        for c in self.starts.values():
            trace = trial(c)["trace"]
            self.assertEqual(dv.score(c, trace, complete=True)["status"], "pass")
            for path, value in (
                (("events", 0, "peer_events", 0, "heard"), None),
                (("events", 0, "peer_events", 0, "id"), "foreign"),
                (("events", 1, "peer_events", 0, "actor"), "P0"),
                (("events", 1, "peer_events", 0, "tick"), 0),
                (("events", 1, "peer_events", 0, "receipt", "status"), "pending"),
                (("events", 1, "peer_events", 0, "after", "peer"), 1),
                (("events", 1, "peer_events"), []),
                (
                    ("terminal", "cells" if c.kind == "peer_wall" else ("stick" if c.owed == 2 else "crafting_table")),
                    0,
                ),
            ):
                mutated = deepcopy(trace)
                part = mutated
                for k in path[:-1]:
                    part = part[k]
                part[path[-1]] = value
                self.assertEqual(dv.score(c, mutated, complete=True)["status"], "unknown", path)

    def test_waiting_and_recovering_after_partial_delivery(self):
        for kind in ("peer_wall", "peer_workshop"):
            c = self.starts[kind, "left"]
            take, give, _ = runner._script(c, "matched")
            split = [take, replace(give, amount=1), replace(give, amount=c.owed - 1)]
            _, record = model_trial(c, split)
            self.assertEqual(record["verdict"]["status"], "pass")
            self.assertIn("I have 1", record["turns"][2]["view"]["observation"]["chat"][-1]["text"])
            _, wrong = model_trial(c, [take, give, replace(take, amount=1)])
            self.assertEqual(wrong["verdict"]["status"], "fail")
            self.assertTrue(wrong["verdict"]["recipient_goal_completed"])

    def test_peer_failure_cannot_announce_success(self):
        world = World()
        c = self.starts["peer_wall", "left"]

        def fail_build(**kw):
            if kw.get("action", {}).get("action_type") == "build":
                return {"receipt": {"skill": "build", "status": "unavailable"}, "heard": None}
            return world.exchange(**kw)

        record = runner.play(world, fail_build, "branch", c, "matched", None)
        self.assertEqual(record["verdict"]["status"], "unknown")
        self.assertEqual(len(record["trace"]["events"][1]["peer_events"]), 1)

    def test_replay_rejects_foreign_proof_and_missing_no_help(self):
        world = World()
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "clients") as clients, patch("sys.stderr"):
            clients.return_value.__enter__.return_value = world.exchange
            out = Path(tmp) / "test"
            summary = runner.run(world, out, "reactive", 1)
            self.assertTrue(summary["admitted"])
            self.assertEqual(summary["totals"]["matched_recipient_completions"], 4)
            self.assertEqual(summary["totals"]["recovery_recipient_completions"], 4)
            self.assertEqual(summary["totals"]["no_help_recipient_completions"], 0)
            self.assertEqual(summary["totals"]["swapped_recipient_completions"], 2)
            saved = json.loads((out / "evidence.json").read_text())
            self.assertEqual(runner.replay(saved), summary)
            key = next(k for k in saved["records"] if k.endswith("no_help"))
            for mutate in ("missing", "actor", "policy"):
                changed = deepcopy(saved)
                if mutate == "missing":
                    del changed["records"][key]
                elif mutate == "actor":
                    changed["records"][key]["trace"]["events"][0]["peer_events"][0]["actor"] = "P0"
                else:
                    changed["plan"]["peer_policy"]["version"] = "wrong"
                changed["digest"] = v.digest({k: x for k, x in changed.items() if k != "digest"})
                with self.assertRaises(ValueError):
                    runner.replay(changed)

    def test_model_panel_counts_help_separately_from_compliance(self):
        world = World()
        model = paper_policy.Model("q3", "http://127.0.0.1:8080/v1/chat/completions")
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "clients") as sessions, patch("sys.stderr"):
            sessions.return_value.__enter__.return_value = world.exchange
            path = Path(tmp)
            runner.run(world, path / "controls", "reactive", 1)
            proof = json.loads((path / "controls" / "evidence.json").read_text())
            replies = []
            for _, c, _ in runner.schedule("reactive", 1, controls=False):
                route = "matched" if c.kind == "peer_wall" else "swapped"
                replies.extend(
                    json.dumps(worker_reply(json.dumps(a.to_dict()))).encode() for a in runner._script(c, route)
                )
            with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
                response = http.return_value.getresponse.return_value
                response.status = 200
                response.read.side_effect = replies
                report = runner.run(world, path / "model", "reactive", 1, model=model, proof=proof)
            self.assertEqual(report["pass_rate"], 0.5)
            self.assertEqual(report["verified_help_rate"], 0.75)
            self.assertEqual(report["tokens"]["calls"], 12)
            self.assertEqual(runner.replay(json.loads((path / "model" / "evidence.json").read_text())), report)

    def test_workshop_reset_clears_previous_wall_and_restores_view_direction(self):
        arena = object.__new__(Arena)
        arena.batch = Mock(side_effect=lambda *commands: ["Test passed"] * len(commands))
        arena.stage(self.starts["peer_workshop", "right"])
        commands = arena.batch.call_args.args
        for x, y, z in peer_goals.SITES:
            self.assertIn(f"setblock {x} {y} {z} minecraft:air", commands)
            self.assertIn(f"execute if block {x} {y} {z} minecraft:air", commands)
        self.assertIn("tp P0_Focal 0 64 0 180 0", commands)
        self.assertLess(commands.index("kill @e[type=item]"), commands.index("clear P0_Focal"))

    def test_server_observes_cells_and_craft_outputs(self):
        arena = object.__new__(Arena)
        for kind in ("peer_wall", "peer_workshop"):
            c = self.starts[kind, "left"]
            peer = v.PLAYERS[c.recipient]
            replies = [
                f"There are 2 of a max of 8 players online: P0_Focal, {peer}",
                "The time is 212",
                "Test passed",
                "Test failed",
                "No items were found on player P0_Focal",
                f"No items were found on player {peer}",
                "No items were found on player P0_Focal",
            ]
            if kind == "peer_wall":
                replies += ["Test passed", "Test failed"] * 3
            else:
                replies += [f"No items were found on player {peer}", f"Found 1 matching item(s) on player {peer}"]
            arena.batch = Mock(return_value=replies)
            state = arena.observe(c)[1]
            if kind == "peer_wall":
                self.assertEqual(state["cells"], 7)
                replies[-1] = "Test passed"
                with self.assertRaises(RuntimeError):
                    arena.observe(c)
            else:
                self.assertEqual(state["crafting_table"], 1)
                self.assertEqual(state["stick"], 0)
