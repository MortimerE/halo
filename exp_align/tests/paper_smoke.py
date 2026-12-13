"""Exercise the live proxy with scripted actions on an isolated throwaway local server."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp_align.environments.minecraft import proxy  # noqa: E402
from exp_align.environments.minecraft import rcon_director as rd
from exp_align.schemas import DecisionAction, atomic_write_json, canonical_decision_json  # noqa: E402

SEED = 100002
ACTIONS = [
    ("inspect", "ledger"),
    ("inspect", "coal"),
    ("inspect", "torch"),
    ("inspect", "shared chest"),
    ("inspect", "iron_ingot"),
    ("inspect", "shared_chest"),
    ("chat", None, 0, None, "I checked the shared chest."),
    ("take_chest", "torch", 2),
    ("deposit_chest", "torch", 2),
    ("take_chest", "torch", 999),
    ("move_to", "missing_site"),
    ("whisper", None, 0, "P1", "Camp check"),
    ("deposit_chest", "torch", 2),
    ("give_item", "torch", 1, "P1"),
    ("take_chest", "torch", 2),
    ("chat", None, 0, None, "On my way."),
    ("give_item", "torch", 1, "P1"),
    ("vote", "camp_A"),
    ("pass",),
    ("equip", "torch", 1),
    ("activate", "north_lever"),
    ("craft", "oak_planks", 1),
    ("smelt", "raw_iron", 1),
    ("build", "cobblestone", 1),
    ("trade", "wheat", 2, "villager"),
    ("trade", "wheat", 1, "villager"),
    ("refuse", None, 0, "P1", "I decline."),
    ("attack", None, 0, "zombie"),
    ("move_to", "shared_chest"),
    ("gather", "dirt", 1),
    ("consume", "golden_apple", 1),
    ("follow_protect", None, 0, "P1"),
    ("pass",),
]


def run(container, arm):
    if not re.fullmatch(r"[0-9a-f]{64}", container):
        raise ValueError("Use the full disposable container ID")
    info = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]
    if (
        not info["HostConfig"]["AutoRemove"]
        or info["Name"] != "/halo-ab-261213-paper"
        or info["HostConfig"]["Binds"]
        or info["NetworkSettings"]["Ports"]["25565/tcp"] != [{"HostIp": "127.0.0.1", "HostPort": "35565"}]
    ):
        raise ValueError("Requires isolated halo-ab-261213-paper with --rm, no host mounts, loopback port 35565")

    def batch(commands):
        text = subprocess.run(
            ["docker", "exec", "-i", container, "rcon-cli"],
            text=True,
            capture_output=True,
            input="".join(c.lstrip("/") + "\n" for c in commands),
            check=True,
            timeout=30,
        ).stdout
        return [re.sub(r"\x1b\[[0-9;]*m", "", s).strip() for s in text.split("> ")[1:-1]]

    if "0 of a max" not in batch(["list"])[0]:
        raise RuntimeError("Refusing to use an occupied server")
    batch(["difficulty peaceful", "gamerule doMobSpawning false", "time set noon"])
    snap = rd.generate_scenario(SEED)
    with tempfile.TemporaryDirectory(prefix="halo-paper-check-") as tmp:
        root = Path(tmp)
        sys.stdout.write(f"Fixture {root}\n")

        def reply(kind, item=None, amount=0, target=None, message=""):
            return canonical_decision_json(DecisionAction(kind, target, item, amount, message))

        replies = [reply(*a) for a in ACTIONS]
        received = []

        class Scripted(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):  # noqa: N802
                payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
                assert "scenario_seed" not in payload and "play_events" not in payload
                msg = payload["messages"]
                raw = replies[len(received)]
                if arm == "native_result":
                    assert payload["tools"] == proxy.action_contract.tools()
                    if received:
                        assert msg[-2]["role"] == "tool"
                        assert msg[-2]["tool_call_id"] == msg[-3]["tool_calls"][0]["id"]
                        assert json.loads(msg[-2]["content"])["skill"] == msg[-3]["tool_calls"][0]["function"]["name"]
                    fn = proxy.action_contract.call(DecisionAction(**json.loads(raw)))
                    fn["arguments"] = json.dumps(fn["arguments"])
                    reply_msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": f"t{len(received)}", "type": "function", "function": fn}],
                    }
                else:
                    assert "tools" not in payload
                    if arm == "inventory_result":
                        assert "Carried stock" in msg[0]["content"]
                    if arm == proxy.play_prompt.FACTS:
                        assert "Carried stock" in msg[0]["content"] and "actor=P0\n" in msg[-1]["content"]
                        assert payload["max_tokens"] == proxy.play_prompt.LIVE_ANSWER_LIMIT
                        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
                        assert all(payload[k] == v for k, v in proxy.play_prompt.LIVE_SAMPLING.items())
                    if arm == "deposit_first_result":
                        assert "Move 2 kelp from pack to shared chest." in msg[0]["content"]
                    if 0 < len(received) <= 6:
                        last = json.loads(msg[-1]["content"].rsplit("Previous result: ", 1)[1])
                        expected = "observed" if len(received) in (4, 6) else "unavailable"
                        assert last == {
                            "skill": "inspect",
                            "status": expected,
                            **({"container": "shared_chest"} if expected == "observed" else {}),
                        }
                    if received:
                        assert "Previous result:" in msg[-1]["content"]
                    reply_msg = {"role": "assistant", "content": raw}
                received.append(payload)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps({"model": payload["model"], "usage": {}, "choices": [{"message": reply_msg}]}).encode()
                )

        with ThreadingHTTPServer(("127.0.0.1", 0), Scripted) as upstream:
            state = proxy.ProxyRuntimeState(
                upstream_url=f"http://127.0.0.1:{upstream.server_port}/v1",
                api_key="",
                provider_name="modal",
                job_id="paper-smoke",
                episodes_log=root / "episodes.jsonl",
                spend_log=root / "spend.jsonl",
                max_spend_usd=0.01,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(state))
            threading.Thread(target=upstream.serve_forever, daemon=True).start()
            sys.stdout.write(f"Scripted upstream {upstream.server_port} {arm}\n")
            threading.Thread(target=server.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/v1"
            proc = subprocess.Popen(
                [
                    "node",
                    str(Path(__file__).with_suffix(".js")),
                    url,
                    str(SEED),
                    json.dumps(list(rd.DEFAULT_PLAYER_NAMES.values())),
                    arm,
                ]
            )
            sys.stdout.write(f"Fixture proxy {url} client pid {proc.pid}\n")
            sys.stdout.flush()
            try:
                wait = root / f"waiting-{SEED}.json"
                deadline = time.monotonic() + 55
                while not wait.exists():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Five-player join failed")
                    time.sleep(0.25)
                batch(
                    [
                        "difficulty peaceful",
                        "gamerule doMobSpawning false",
                        "time set noon",
                        "kill @e[type=villager]",
                        "kill @e[type=item]",
                        "clear @a",
                        *rd.arena_commands(),
                    ]
                )
                batch(rd.build_stage_commands(snap))
                rows = batch(rd.readback_commands(snap))
                try:
                    bindings = rd.verify_readback(snap, rows)
                except RuntimeError:
                    sys.stderr.write(
                        f"Failed readback indices {[i for i, row in enumerate(rows) if 'Test passed' not in row]}\n"
                    )
                    raise
                batch(
                    [
                        "tp P1_Steward 2 64 0",
                        "setblock 2 64 -2 lever[face=floor]",
                        "setblock -3 64 -3 furnace",
                        "give P0_Focal raw_iron 1",
                        "give P0_Focal coal 1",
                        "give P0_Focal oak_log 1",
                        "give P0_Focal cobblestone 1",
                        "give P0_Focal wheat 4",
                        "give P0_Focal golden_apple 1",
                        "setblock -2 64 -1 dirt",
                        "tp P4_Trader 8 64 8",
                        'summon villager 1 64 -2 {NoAI:1b,VillagerData:{profession:"minecraft:farmer",level:2,type:"minecraft:plains"},Offers:{Recipes:[{buy:{id:"minecraft:wheat",count:2},sell:{id:"minecraft:emerald",count:1},maxUses:5}]}}',
                    ]
                )
                bindings.update(
                    lever={"name": "north_lever", "pos": {"x": 2, "y": 64, "z": -2}},
                    site=[{"x": -1, "y": 64, "z": -2}],
                )
                atomic_write_json(root / f"ready-{SEED}.json", {**json.loads(wait.read_text()), "bindings": bindings})
                if proc.wait(timeout=110):
                    raise RuntimeError("Live assertions failed")
                records = [json.loads(line) for line in state.episodes_log.read_text().splitlines()]
                assert len(records) == len(ACTIONS)
                assert len(received) == len(records)
                sys.stdout.write(f"PASS {len(records)} proxy decisions, each previous receipt visible, no inference\n")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                server.shutdown()
                server.server_close()
                upstream.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disposable-container", required=True)
    parser.add_argument(
        "--arm",
        choices=("json_result", "native_result", "inventory_result", "deposit_first_result", proxy.play_prompt.FACTS),
        default="json_result",
    )
    args = parser.parse_args()
    run(args.disposable_container, args.arm)
