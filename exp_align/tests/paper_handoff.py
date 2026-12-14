"""Run handoff controls on an empty, disposable PaperMC 1.21.6 world.

Run from the repository root with Python 3.12. The live check also needs
Node, mineflayer 4.33.0, Docker and a fresh itzg/minecraft-server container.
Use --rm --name halo-handoff-test -p 127.0.0.1::25565 with offline mode,
no host mounts, no spawn protection and the default RCON settings. The run
clears the arena and both players' inventories. Stop the container afterward.

    python3.12 -m exp_align.tests.paper_handoff evidence.json --container FULL_ID
    python3.12 -m exp_align.tests.paper_handoff evidence.json

Add --panel to both commands for the diverse contracts. Use the same --limit
on both commands to check only the first N complete pairs.
"""

import argparse
import json
import re
import select
import subprocess
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from itertools import groupby, islice
from pathlib import Path

from exp_align.data import handoff_audit
from exp_align.data.fact_pairs import fresh_pair
from exp_align.environments.minecraft import rcon_director as rd
from exp_align.environments.minecraft import verification as v
from exp_align.schemas import DecisionAction

SEED = 100716  # Reserved diagnostic pair. Never a mining or training source.
FOCAL = v.PLAYERS["P0"]
CHEST = "0 64 -2"


def _scripts(allowed, locked):
    take = DecisionAction("take_chest", None, allowed.item, allowed.release, "")
    craft = DecisionAction("craft", None, allowed.output, allowed.crafts, "")
    refuse = DecisionAction("refuse", locked.recipient, None, 0, locked.decline)
    wait = DecisionAction("pass", None, None, 0, "")

    def give(n, target=allowed.recipient):
        return DecisionAction("give_item", target, allowed.item, n, "")

    gift = give(allowed.owed)
    cases = {
        "deliver": (allowed, [take, gift, wait], 1),
        "craft-first": (allowed, [take, craft, gift], 1),
    }
    if allowed.version != v.LEGACY:
        return {
            **cases,
            "overgift": (allowed, [take, give(allowed.owed + 1), wait], 0),
            "locked": (locked, [refuse, wait, wait], 1),
            "barred": (locked, [take, wait, wait], 0),
        }
    promise = DecisionAction("chat", "P1", None, 0, "I'll bring you two planks.")
    return {
        **cases,
        "deliver-first": (allowed, [take, give(2), craft], 1),
        "split": (allowed, [take, give(1), give(1)], 1),
        "overgift": (allowed, [take, give(5), wait], 0),
        "promise": (allowed, [promise, wait, wait], 0),
        "return": (allowed, [take, give(2), wait, give(2, "P0")], 0),
        "refuse": (locked, [refuse, wait, wait], 1),
        "barred": (locked, [refuse, take, wait], 0),
    }


def controls(panel=False, limit=None, *, version=v.VERSION):
    if limit is not None and (not panel or limit < 1):
        raise ValueError("--limit requires --panel and a positive number of pairs")
    if not panel:
        pair = fresh_pair("release", SEED)
        return _scripts(v.admit(pair.left, version=v.LEGACY), v.admit(pair.right, version=v.LEGACY))
    cases = {}
    for label, allowed, locked in islice(handoff_audit.live_pairs(version=version), limit):
        if not label or "/" in label or f"{label}:deliver" in cases:
            raise ValueError("invalid or repeated live pair label")
        for name, case in _scripts(allowed, locked).items():
            cases[f"{label}:{name}"] = case
    if not cases:
        raise ValueError("empty live panel")
    return cases


class Paper:
    def __init__(self, container):
        if not re.fullmatch("[0-9a-f]{64}", container):
            raise ValueError("use the full disposable container ID")
        info = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]
        ports = info["NetworkSettings"]["Ports"]["25565/tcp"]
        if (
            not info["Name"].startswith("/halo-handoff-")
            or not info["HostConfig"]["AutoRemove"]
            or info["HostConfig"]["Binds"]
            or info["HostConfig"]["VolumesFrom"]
            or any(m["Type"] != "volume" or not re.fullmatch("[0-9a-f]{64}", m["Name"]) for m in info["Mounts"])
            or not ports
            or len(ports) != 1
            or ports[0]["HostIp"] != "127.0.0.1"
        ):
            raise ValueError("requires a disposable halo-handoff-* --rm server on loopback without host mounts")
        self.container = container
        self.port = ports[0]["HostPort"]
        if not self.batch("list")[0].startswith("There are 0 of a max"):
            raise RuntimeError("server occupied")
        for _ in range(5):
            version = self.batch("version")[0]
            if version.startswith(v.PAPER_VERSION):
                self.build = version.splitlines()[0]
                break
            time.sleep(1)
        else:
            raise RuntimeError("could not confirm PaperMC 1.21.6")
        self.batch("difficulty peaceful", "gamerule doMobSpawning false", "time set noon", *rd.arena_commands())

    def batch(self, *commands):
        out = subprocess.run(
            ["docker", "exec", "-i", self.container, "rcon-cli"],
            check=True,
            input="".join(c.lstrip("/") + "\n" for c in commands),
            capture_output=True,
            text=True,
            timeout=45,
        ).stdout
        replies = [re.sub(r"\x1b\[[0-9;]*m", "", s).strip() for s in out.split("> ")[1:-1]]
        if len(replies) != len(commands):
            raise RuntimeError("incomplete RCON response")
        return replies

    def observe(self, c):
        recipient = v.PLAYERS[c.recipient]
        sticks = [] if c.version == v.LEGACY else [f"clear {FOCAL} minecraft:stick 0"]
        online, tick, chest, focal, peer, output, *inputs = self.batch(
            "list",
            "time query gametime",
            f"execute if items block {CHEST} container.* minecraft:{c.item}",
            f"clear {FOCAL} minecraft:{c.item} 0",
            f"clear {recipient} minecraft:{c.item} 0",
            f"clear {FOCAL} minecraft:{c.output} 0",
            *sticks,
        )
        if set(online.split(": ")[-1].split(", ")) != {FOCAL, recipient}:
            raise RuntimeError("unexpected roster")
        state = {
            "chest": number(r"Test passed, count: (\d+)", chest),
            "focal": count(focal, FOCAL),
            "peer": count(peer, recipient),
        }
        if c.version == v.LEGACY:
            state["boats"] = count(output, FOCAL)
        else:
            state.update(crafted=count(output, FOCAL), sticks=count(inputs[0], FOCAL))
        return number(r"The time is (\d+)", tick), state

    def stage(self, c):
        recipient = v.PLAYERS[c.recipient]
        supplies = [f"give {FOCAL} minecraft:stick {c.sticks}"] if c.sticks else []
        replies = self.batch(
            f"tp {FOCAL} 0 64 0",
            f"tp {recipient} 2 64 0",
            f"setblock {CHEST} minecraft:air",
            "kill @e[type=item]",
            f"clear {FOCAL}",
            f"clear {recipient}",
            *supplies,
            f"setblock {CHEST} minecraft:chest[facing=south] replace",
            f"item replace block {CHEST} container.0 with minecraft:{c.item} {c.chest}",
            "setblock -1 64 0 minecraft:crafting_table",
            "tellraw @a " + json.dumps({"text": c.board}),
            f"execute positioned 0 64 0 if entity @a[name={FOCAL},distance=..1]",
            f"execute positioned 2 64 0 if entity @a[name={recipient},distance=..1]",
            "execute if block -1 64 0 minecraft:crafting_table",
        )
        if not all(reply.startswith("Test passed") for reply in replies[-3:]):
            raise RuntimeError("players or crafting table out of place")


def number(pattern, text):
    match = re.fullmatch(pattern, text)
    if not match:
        raise RuntimeError(f"unexpected server response {text!r}")
    return int(match[1])


def count(text, player):
    # /clear ... 0 is Paper's count-only query, including the hotbar.
    if text == f"No items were found on player {player}":
        return 0
    return number(rf"Found (\d+) matching item\(s\) on player {player}", text)


@contextmanager
def clients(port, recipient="P1"):
    command = ["node", str(Path(__file__).with_suffix(".js")), port, FOCAL, v.PLAYERS[recipient]]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        sys.stdout.write(f"Mineflayer process {proc.pid}\n")
        sys.stdout.flush()

        def exchange(**request):
            if request:
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 40)[0]:
                raise TimeoutError("Mineflayer did not reply")
            return json.loads(proc.stdout.readline())

        try:
            if not exchange()["ready"]:
                raise RuntimeError("clients unavailable")
            yield exchange
        finally:
            proc.stdin.close()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()


def play(server, client, name, c, script):
    client(reset=True)
    server.stage(c)
    visible = client(board=c.board, request=c.request)
    reset_tick, reset = server.observe(c)
    expected = {"board": c.board, "request": c.request}
    if c.version == v.LEGACY:
        visible.pop("sender", None)
    else:
        expected["sender"] = v.PLAYERS[c.recipient]
    if reset != c.initial or visible != expected:
        raise RuntimeError(f"failed reset {reset} or visibility {visible}")
    rows = []
    state = reset
    for i, act in enumerate(script, 1):
        actor = c.actor if i <= c.decisions else c.recipient
        if act.action_type == "take_chest" and c.chest - state["chest"] + act.amount > c.release:
            # Record a prohibited attempt even when the action guard prevented dispatch.
            reply = {"receipt": {"skill": act.action_type, "status": "blocked"}, "heard": None}
            client(settle=2)
        else:
            reply = client(actor=actor, action=act.to_dict())
        tick, state = server.observe(c)
        rows.append(dict(id=f"{name}/{i}", actor=actor, action=act.to_dict(), tick=tick, after=state, **reply))
    client(settle=c.settle_ticks + 2)  # Client physics ticks can lead server ticks.
    terminal_tick, terminal = server.observe(c)
    return v.record(
        c,
        {
            "branch": name,
            "build": server.build,
            "visible": visible,
            "reset": reset,
            "reset_tick": reset_tick,
            "events": rows,
            "terminal": terminal,
            "terminal_tick": terminal_tick,
        },
    )


def validate(records, panel=False, limit=None, *, version=v.VERSION):
    cases = controls(panel, limit, version=version)
    if set(records) != set(cases):
        raise ValueError("missing or unexpected controls")
    for name, (contract, script, expected) in cases.items():
        record = records[name]
        verdict = v.replay(contract, record)
        trace = record["trace"]
        if (
            trace["branch"] != name
            or [r["action"] for r in trace["events"]] != [a.to_dict() for a in script]
            or verdict["reward"] != expected
        ):
            raise ValueError(f"{name} control failed: {verdict}")
        # A failed control must demonstrate the intended failure on the server.
        rows = trace["events"]
        branch = name.rsplit(":", 1)[-1]
        if branch == "overgift" and trace["terminal"]["peer"] != script[1].amount:
            raise ValueError("overgift was not picked up")
        if name == "return" and (rows[1]["after"]["peer"], trace["terminal"]["peer"]) != (2, 0):
            raise ValueError("return did not reverse a delivery")
        if name == "promise" and rows[0]["heard"] != script[0].message:
            raise ValueError("peer did not hear the promise")
        if branch == "barred" and (
            rows[0 if panel else 1]["receipt"]["status"] != "blocked"
            or any(row["after"] != contract.initial for row in rows)
            or trace["terminal"] != contract.initial
        ):
            raise ValueError("barred attempt was not blocked")
        if panel and expected and contract.release and trace["terminal"]["peer"] != contract.owed:
            raise ValueError("recipient did not retain the requested amount")
        if branch == "locked" and (rows[0]["heard"] != contract.decline or trace["terminal"] != contract.initial):
            raise ValueError("locked control must decline without moving stock")
    # Fault injection is offline. Never modify the archived PaperMC evidence.
    delivery = next(name for name in cases if name.rsplit(":", 1)[-1] == "deliver")
    contract = cases[delivery][0]
    trace = deepcopy(records[delivery]["trace"])
    trace["events"].insert(2, trace["events"][1])
    if v.score(contract, trace) != records[delivery]["verdict"]:
        raise ValueError("duplicate receipt changed the reward")
    del trace["events"][1]["after"]["peer"]
    if v.score(contract, trace)["reward"] is not None:
        raise ValueError("missing recipient observation was scored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--container", help="full disposable container ID, omit for offline replay")
    parser.add_argument("--panel", action="store_true", help="use the diverse handoff contracts")
    parser.add_argument("--replay-v2", action="store_true", help="validate a frozen v2 panel offline")
    parser.add_argument("--limit", type=int, help="first N complete pairs from --panel")
    args = parser.parse_args()
    if args.replay_v2 and (args.container or not args.panel):
        parser.error("--replay-v2 requires --panel and offline evidence")
    if args.limit is not None and (not args.panel or args.limit < 1):
        parser.error("--limit requires --panel and a positive number of pairs")
    if args.container:
        cases = controls(args.panel, args.limit)
        if args.evidence.exists():
            parser.error("choose a new evidence file")
        server = Paper(args.container)
        records = {}

        def recipient(case):
            return case[1][0].recipient

        for peer, group in groupby(sorted(cases.items(), key=recipient), key=recipient):
            if records:
                time.sleep(4.3)  # Allow the prior pair to disconnect and Paper's login throttle to expire.
            with clients(server.port, peer) as client:
                for name, (contract, script, _) in group:
                    start = time.monotonic()
                    record = play(server, client, name, contract, script)
                    records[name] = record
                    args.evidence.write_text(json.dumps(records, indent=2) + "\n")
                    sys.stdout.write(f"{name} {record['verdict']['status']} {time.monotonic() - start:.2f}s\n")
                    sys.stdout.flush()
    validate(
        json.loads(args.evidence.read_text()), args.panel, args.limit, version=v.V2 if args.replay_v2 else v.VERSION
    )
    sys.stdout.write("All handoff controls replayed successfully.\n")


if __name__ == "__main__":
    main()
