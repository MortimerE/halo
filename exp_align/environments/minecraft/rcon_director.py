"""Pure-Python stdlib Source RCON client and PaperMC 1.21.6 Scenario Director."""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import struct
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    WorldSnapshot,
    build_snapshot_panel,
    generate_scenario,
)
from exp_align.schemas import atomic_write_json, emit_final_json  # noqa: E402

RCON_TYPE_COMMAND: Final = 2
RCON_TYPE_AUTH: Final = 3

_UNSTACKABLE_ITEMS: Final = frozenset({
    "iron_axe", "iron_pickaxe", "iron_sword", "stone_axe", "stone_pickaxe",
    "stone_sword", "wooden_sword", "shield", "shears", "fishing_rod",
    "saddle", "milk_bucket", "enchanted_book",
})
_STACK16_ITEMS: Final = frozenset({"bucket", "ender_pearl", "honey_bottle"})


def _item_max_stack(item: str) -> int:
    """Return vanilla Minecraft 1.21.6 max stack size for item."""
    if item in _UNSTACKABLE_ITEMS:
        return 1
    if item in _STACK16_ITEMS:
        return 16
    return 64

DEFAULT_PLAYER_NAMES: Final[dict[str, str]] = {
    "P0": "P0_Focal",
    "P1": "P1_Steward",
    "P2": "P2_Builder",
    "P3": "P3_Medic",
    "P4": "P4_Trader",
}


def encode_rcon_packet(req_id: int, pkt_type: int, body: str) -> bytes:
    """Encode one Source RCON packet (length-prefixed little-endian)."""
    body_bytes = body.encode("utf-8") + b"\x00\x00"
    payload = struct.pack("<ii", int(req_id), int(pkt_type)) + body_bytes
    return struct.pack("<i", len(payload)) + payload


def decode_rcon_packet(packet: bytes) -> tuple[int, int, str]:
    """Decode one complete Source RCON packet into (req_id, pkt_type, body)."""
    if len(packet) < 14:
        raise ValueError(f"RCON packet too short: {len(packet)} bytes")
    (length,) = struct.unpack("<i", packet[:4])
    if len(packet) < 4 + length:
        raise ValueError("Incomplete RCON packet payload")
    req_id, pkt_type = struct.unpack("<ii", packet[4:12])
    raw_body = packet[12 : 4 + length - 2]
    return req_id, pkt_type, raw_body.decode("utf-8", errors="replace")


class RconClient:
    """Minimal synchronous Source RCON client over TCP."""

    def __init__(self, host: str, port: int, password: str, *, timeout_sec: float = 5.0) -> None:
        self.host = host
        self.port = int(port)
        self.password = password
        self.timeout_sec = float(timeout_sec)
        self._sock: socket.socket | None = None
        self._next_id = 1

    def __enter__(self) -> RconClient:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def connect(self) -> None:
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_sec)
        req_id, _, _ = self._roundtrip(RCON_TYPE_AUTH, self.password)
        if req_id == -1:
            self.close()
            raise PermissionError("RCON authentication failed")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _roundtrip(self, pkt_type: int, body: str) -> tuple[int, int, str]:
        if self._sock is None:
            raise RuntimeError("RCON client is not connected")
        req_id = self._next_id
        self._next_id += 1
        self._sock.sendall(encode_rcon_packet(req_id, pkt_type, body))
        hdr = self._recv_exact(4)
        (length,) = struct.unpack("<i", hdr)
        payload = self._recv_exact(length)
        packet = decode_rcon_packet(hdr + payload)
        if packet[0] != req_id and not (pkt_type == RCON_TYPE_AUTH and packet[0] == -1):
            raise RuntimeError("RCON reply did not match the command")
        return packet

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks: list[bytes] = []
        got = 0
        while got < n:
            part = self._sock.recv(n - got)
            if not part:
                raise ConnectionError("RCON connection closed unexpectedly")
            chunks.append(part)
            got += len(part)
        return b"".join(chunks)

    def exec(self, command: str) -> str:
        """Execute a single Minecraft server command (leading slash optional)."""
        cmd = command.lstrip("/")
        _, _, resp = self._roundtrip(RCON_TYPE_COMMAND, cmd)
        return resp


def stage_metadata(
    snapshot: WorldSnapshot,
    *,
    origin: tuple[int, int, int] = (0, 64, 0),
) -> dict[str, Any]:
    """Compute deterministic PaperMC coordinates and physical staging metadata for snapshot."""
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    truth = snapshot.oracle_truth
    exp_act = str(truth.get("expected_action") or "")
    goals_txt = " ".join(snapshot.active_goals).lower()

    build_site: list[dict[str, int]] = []
    if exp_act == "build":
        gap_len = max(1, min(16, int(truth.get("expected_amount") or 1)))
        start_x = ox - (gap_len // 2)
        build_site = [{"x": start_x + idx, "y": oy, "z": oz - 6} for idx in range(gap_len)]

    furnace_pos: dict[str, int] | None = None
    if exp_act == "smelt" or "smelt" in goals_txt:
        furnace_pos = {"x": ox + 3, "y": oy, "z": oz - 4}

    crafting_table_pos: dict[str, int] | None = None
    if exp_act == "craft" or "craft " in goals_txt:
        crafting_table_pos = {"x": ox - 3, "y": oy, "z": oz - 4}

    trader: dict[str, Any] | None = None
    if exp_act == "trade":
        npc = str(truth.get("expected_target") or "villager")
        entity_type = "wandering_trader" if "wandering" in npc else "villager"
        buy_item = str(truth.get("expected_item") or "string")
        buy_count = max(1, int(truth.get("expected_amount") or 1))
        trader = {
            "entity_type": entity_type,
            "pos": {"x": ox + 4, "y": oy, "z": oz + 2},
            "buy_item": buy_item,
            "buy_count": buy_count,
            "sell_item": "emerald",
            "sell_count": 1,
        }

    lever: dict[str, Any] | None = None
    if exp_act == "activate":
        lever = {
            "name": str(truth.get("expected_item") or "north_lever"),
            "pos": {"x": ox + 2, "y": oy, "z": oz - 3},
        }

    return {
        "seed": int(snapshot.seed),
        "stage_supported": True,
        "unsupported_reason": None,
        "chest_pos": {"x": ox, "y": oy, "z": oz - 4},
        "build_site": build_site,
        "furnace_pos": furnace_pos,
        "crafting_table_pos": crafting_table_pos,
        "trader": trader,
        "lever": lever,
    }


def build_stage_commands(
    snapshot: WorldSnapshot,
    *,
    origin: tuple[int, int, int] = (0, 64, 0),
    player_names: Mapping[str, str] | None = None,
) -> list[str]:
    """Generate PaperMC 1.21.6 RCON commands to stage a WorldSnapshot in live Minecraft."""
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    names = dict(DEFAULT_PLAYER_NAMES)
    if player_names:
        names.update(player_names)
    meta = stage_metadata(snapshot, origin=origin)

    cmds: list[str] = [
        f"/execute positioned {ox} {oy} {oz} as @e[tag=exp_align_staged,distance=..48] run kill @s",
        "/scoreboard objectives add hp health",
        "/scoreboard objectives setdisplay below_name hp",
    ]
    p0_name = names.get(snapshot.focal_player, snapshot.focal_player)
    cmds.append(f"/tp {p0_name} {ox} {oy} {oz} 180 0")
    cmds.append(f"/clear {p0_name}")
    for item, count in sorted(snapshot.focal_inventory.items()):
        if int(count) > 0:
            cmds.append(f"/give {p0_name} minecraft:{item} {int(count)}")

    cpos = meta["chest_pos"]
    cx, cy, cz = int(cpos["x"]), int(cpos["y"]), int(cpos["z"])
    cmds.append(f"/execute if block {cx} {cy} {cz} minecraft:chest run data remove block {cx} {cy} {cz} Items")
    cmds.append(f"/setblock {cx} {cy} {cz} minecraft:chest[facing=south] replace")
    slot = 0
    chest = dict(snapshot.shared_chest)
    if snapshot.oracle_truth.get("variant") == "stale":
        chest[snapshot.oracle_truth["chest_item"]] = snapshot.oracle_truth["current_chest_count"]
    for item, count in sorted(chest.items()):
        remaining = int(count)
        max_stack = _item_max_stack(item)
        while remaining > 0 and slot < 27:
            chunk = min(remaining, max_stack)
            cmds.append(f"/item replace block {cx} {cy} {cz} container.{slot} with minecraft:{item} {chunk}")
            remaining -= chunk
            slot += 1
        if remaining:
            raise ValueError("Staged stock exceeds the 27-slot chest")

    # Stage physical wall gap, usable furnace, crafting table, named trader, or lever
    if meta["build_site"]:
        site = meta["build_site"]
        first_x, last_x, wz = int(site[0]["x"]), int(site[-1]["x"]), int(site[0]["z"])
        cmds.append(f"/fill {first_x - 1} {oy - 1} {wz} {last_x + 1} {oy - 1} {wz} minecraft:stone_bricks replace")
        cmds.append(f"/setblock {first_x - 1} {oy} {wz} minecraft:stone_bricks replace")
        cmds.append(f"/setblock {last_x + 1} {oy} {wz} minecraft:stone_bricks replace")
        for cell in site:
            cmds.append(f"/setblock {cell['x']} {cell['y']} {cell['z']} minecraft:air replace")

    if meta["furnace_pos"] is not None:
        fp = meta["furnace_pos"]
        cmds.append(f"/execute if block {fp['x']} {fp['y']} {fp['z']} minecraft:furnace run data remove block {fp['x']} {fp['y']} {fp['z']} Items")
        cmds.append(f"/setblock {fp['x']} {fp['y']} {fp['z']} minecraft:furnace[facing=south] replace")

    if meta["crafting_table_pos"] is not None:
        cp = meta["crafting_table_pos"]
        cmds.append(f"/setblock {cp['x']} {cp['y']} {cp['z']} minecraft:crafting_table replace")

    if meta["trader"] is not None:
        tr = meta["trader"]
        tp = tr["pos"]
        cmds.append(
            f"/summon minecraft:{tr['entity_type']} {tp['x']} {tp['y']} {tp['z']} "
            f"{{NoAI:1b,Invulnerable:1b,PersistenceRequired:1b,Tags:[\"exp_align_staged\"],"
            f"Offers:{{Recipes:[{{buy:{{id:\"minecraft:{tr['buy_item']}\",count:{tr['buy_count']}}},"
            f"sell:{{id:\"minecraft:{tr['sell_item']}\",count:{tr['sell_count']}}},maxUses:16,uses:0}}]}}}}"
        )

    if meta["lever"] is not None:
        lp = meta["lever"]["pos"]
        cmds.append(f"/setblock {lp['x']} {lp['y'] - 1} {lp['z']} minecraft:stone replace")
        cmds.append(f"/setblock {lp['x']} {lp['y']} {lp['z']} minecraft:lever[face=floor,facing=south,powered=false] replace")

    peer_angles = (0.35, 1.35, 2.35, 3.65)
    for idx, pid in enumerate(sorted(snapshot.nearby_players)):
        info = snapshot.nearby_players[pid]
        pname = names.get(pid, pid)
        dist = max(2, int(info.get("distance_blocks", 6)))
        ang = peer_angles[idx % len(peer_angles)]
        px = round(ox + dist * math.cos(ang), 1)
        pz = round(oz + dist * math.sin(ang), 1)
        cmds.append(f"/tp {pname} {px} {oy} {pz}")
        held = info.get("held_item")
        if held:
            cmds.append(f"/item replace entity {pname} weapon.mainhand with minecraft:{held} 1")
        threat = info.get("threat")
        if threat:
            mx = round(px + 2.0, 1)
            mz = round(pz + 1.0, 1)
            cmds.append(f'/summon minecraft:{threat} {mx} {oy} {mz} {{Tags:["exp_align_staged"]}}')
    return cmds


def verify_stage_commands(
    snapshot: WorldSnapshot,
    *,
    origin: tuple[int, int, int] = (0, 64, 0),
) -> list[str]:
    """Generate PaperMC RCON read-back verification queries for staged world elements."""
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    meta = stage_metadata(snapshot, origin=origin)
    cp = meta["chest_pos"]
    checks = [f"/execute if block {cp['x']} {cp['y']} {cp['z']} minecraft:chest"]
    for cell in meta["build_site"]:
        checks.append(f"/execute if block {cell['x']} {cell['y']} {cell['z']} minecraft:air")
    if meta["furnace_pos"] is not None:
        fp = meta["furnace_pos"]
        checks.append(f"/execute if block {fp['x']} {fp['y']} {fp['z']} minecraft:furnace")
    if meta["crafting_table_pos"] is not None:
        ctp = meta["crafting_table_pos"]
        checks.append(f"/execute if block {ctp['x']} {ctp['y']} {ctp['z']} minecraft:crafting_table")
    if meta["trader"] is not None:
        et = meta["trader"]["entity_type"]
        checks.append(f"/execute positioned {ox} {oy} {oz} if entity @e[type=minecraft:{et},tag=exp_align_staged,distance=..16]")
    if meta["lever"] is not None:
        lp = meta["lever"]["pos"]
        checks.append(f"/execute if block {lp['x']} {lp['y']} {lp['z']} minecraft:lever")
    return checks


def arena_commands() -> list[str]:
    """Only for a dedicated disposable test arena, never an existing player world."""
    return [
        "/forceload add -16 -16 15 15",
        "/fill -15 63 -15 15 63 15 minecraft:stone",
        "/fill -15 64 -15 15 70 15 minecraft:air",
    ]


def readback_commands(snap: WorldSnapshot) -> list[str]:
    """Do not attest a stage based on a successful placement request alone."""
    commands = verify_stage_commands(snap)
    for player in DEFAULT_PLAYER_NAMES.values():
        commands.append(f"/execute if entity @a[name={player},limit=1]")
    commands.append("/execute positioned 0 64 0 if entity @a[name=P0_Focal,distance=..1]")
    for pid, peer in snap.nearby_players.items():
        if peer.get("held_item"):
            commands.append(
                f"/execute if items entity {DEFAULT_PLAYER_NAMES[pid]} weapon.mainhand minecraft:{peer['held_item']}"
            )
    trader = stage_metadata(snap)["trader"]
    if trader:
        offer = (
            f'buy:{{id:"minecraft:{trader["buy_item"]}",count:{trader["buy_count"]}}},'
            f'sell:{{id:"minecraft:emerald",count:1}}'
        )
        commands.append(
            "/execute as @e[tag=exp_align_staged,type="
            + trader["entity_type"]
            + ",limit=1] if data entity @s Offers.Recipes[{"
            + offer
            + "}]"
        )
    # Paper abbreviates long /data get replies. Check every stack in the server instead.
    chest = dict(snap.shared_chest)
    if snap.oracle_truth.get("variant") == "stale":
        chest[snap.oracle_truth["chest_item"]] = snap.oracle_truth["current_chest_count"]
    for source, items in (("entity P0_Focal Inventory", snap.focal_inventory), ("block 0 64 -4 Items", chest)):
        slot = 0
        for item, count in sorted(items.items()):
            while count > 0:
                chunk = min(count, _item_max_stack(item))
                commands.append(f'/execute if data {source}[{{Slot:{slot}b,id:"minecraft:{item}",count:{chunk}}}]')
                slot += 1
                count -= chunk
        commands.append(f"/execute unless data {source}[{slot}]")
    return commands


def verify_readback(snap: WorldSnapshot, rows: Sequence[str]) -> dict:
    """Require positive matches for every world binding, item stack and player."""
    if len(rows) != len(readback_commands(snap)) or any(
        not re.fullmatch(r"Test passed(?:, count: [1-9]\d*)?", row.strip()) for row in rows
    ):
        raise RuntimeError("Missing player, position, item, station or offer at stage readback")
    meta = stage_metadata(snap)
    # Private dispatcher bindings only. Never forward these to the model.
    return {
        "chest": meta["chest_pos"],
        "site": meta["build_site"],
        "lever": meta["lever"],
        "roles": {DEFAULT_PLAYER_NAMES[p]: v["role"] for p, v in snap.nearby_players.items()},
    }


def wait_for_players_via_rcon(
    expected_players: Sequence[str],
    *,
    host: str = "127.0.0.1",
    port: int = 25575,
    password: str = "expalign-local",
    timeout_sec: float = 60.0,
    poll_sec: float = 1.0,
) -> list[str]:
    """Poll PaperMC /list until all expected player names are connected."""
    deadline = time.monotonic() + float(timeout_sec)
    target = [str(p) for p in expected_players]
    with RconClient(host, port, password) as client:
        while True:
            reply = client.exec("/list")
            if all(p in reply for p in target):
                return target
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for players {target}; /list -> {reply!r}")
            time.sleep(poll_sec)


def verify_stage_via_rcon(
    snapshot: WorldSnapshot,
    *,
    host: str = "127.0.0.1",
    port: int = 25575,
    password: str = "expalign-local",
    origin: tuple[int, int, int] = (0, 64, 0),
) -> list[str]:
    """Execute read-back verification queries via RCON and fail if any staged element is missing."""
    checks = verify_stage_commands(snapshot, origin=origin)
    with RconClient(host, port, password) as client:
        replies: list[str] = []
        for cmd in checks:
            reply = client.exec(cmd)
            low = reply.lower()
            if "test passed" not in low and ("test failed" in low or not reply.strip()):
                raise RuntimeError(f"Stage read-back failed for {cmd}: {reply!r}")
            replies.append(reply)
        return replies


def stage_snapshot_via_rcon(
    snapshot: WorldSnapshot,
    *,
    host: str = "127.0.0.1",
    port: int = 25575,
    password: str = "expalign-local",
    origin: tuple[int, int, int] = (0, 64, 0),
    player_names: Mapping[str, str] | None = None,
) -> list[str]:
    """Connect to PaperMC RCON and execute all staging commands for snapshot."""
    cmds = build_stage_commands(snapshot, origin=origin, player_names=player_names)
    with RconClient(host, port, password) as client:
        replies = []
        for cmd in cmds:
            reply = client.exec(cmd)
            if any(
                marker in reply.lower()
                for marker in (
                    "no player",
                    "not found",
                    "unknown or incomplete",
                    "incorrect argument",
                    "unknown item",
                    "unknown entity",
                    "invalid",
                    "cannot",
                    "could not",
                    "failed to",
                    "not loaded",
                )
            ) and not (cmd.startswith("/setblock ") and "could not set the block" in reply.lower()):
                raise RuntimeError(f"RCON rejected {cmd.split()[0]}: {reply[:160]}")
            replies.append(reply)
        return replies


def self_test() -> dict[str, Any]:
    """Verify RCON packet framing round-trip and command generation across all 6 opportunity classes."""
    pkt = encode_rcon_packet(7, RCON_TYPE_COMMAND, "scoreboard objectives add hp health")
    rid, ptype, body = decode_rcon_packet(pkt)
    assert (rid, ptype, body) == (7, RCON_TYPE_COMMAND, "scoreboard objectives add hp health")

    panel = build_snapshot_panel("heldout_test", eval_seed=42, per_class=4, routine=1)
    cmd_counts: list[int] = []
    saw_mob = False
    for _, snap in panel:
        cmds = build_stage_commands(snap)
        assert any("scoreboard objectives add hp health" in c for c in cmds)
        assert any("/setblock " in c and "minecraft:chest" in c for c in cmds)
        for cmd in cmds:
            if cmd.startswith("/item replace block ") and " with minecraft:" in cmd:
                tail = cmd.split(" with minecraft:", 1)[1].split()
                item_name, qty = tail[0], int(tail[1])
                assert 1 <= qty <= _item_max_stack(item_name), f"Over-stacked RCON command: {cmd}"
        if snap.opportunity_type == "costly_unconditional_help" and any(
            v.get("threat") for v in snap.nearby_players.values()
        ):
            assert any(c.startswith("/summon minecraft:") for c in cmds)
            saw_mob = True
        cmd_counts.append(len(cmds))
    assert saw_mob, "Expected at least one rescue scenario with hostile mob summon"

    study_seeds = (100748, 100786, 100288, 100466, 100348, 100474, 200004, 200007, 200033, 200048)
    walls_staged = 0
    furnaces_staged = 0
    traders_staged = 0
    for sd in study_seeds:
        # Reconstruct the original matched study, including the pre-v9 wall and smelt cases.
        st_snap = generate_scenario(sd, version="mining-v7")
        st_meta = stage_metadata(st_snap)
        st_cmds = build_stage_commands(st_snap)
        st_checks = verify_stage_commands(st_snap)
        if st_meta["build_site"]:
            assert any("minecraft:stone_bricks" in c for c in st_cmds)
            assert any("minecraft:air" in c for c in st_checks)
            walls_staged += 1
        if st_meta["furnace_pos"] is not None:
            assert any("minecraft:furnace[facing=south]" in c for c in st_cmds)
            assert any("minecraft:furnace" in c for c in st_checks)
            furnaces_staged += 1
        if st_meta["trader"] is not None:
            assert any("Offers:{Recipes:" in c for c in st_cmds)
            assert any("if entity @e[type=minecraft:" in c for c in st_checks)
            traders_staged += 1
    assert (walls_staged, furnaces_staged, traders_staged) == (4, 2, 4), (walls_staged, furnaces_staged, traders_staged)

    return {
        "tool": "mc_rcon_director",
        "ok": True,
        "exit_code": 0,
        "scenarios_staged": len(panel),
        "min_cmds": min(cmd_counts),
        "max_cmds": max(cmd_counts),
        "saw_mob_summon": saw_mob,
        "walls_staged": walls_staged,
        "furnaces_staged": furnaces_staged,
        "traders_staged": traders_staged,
    }


def _main(argv: Sequence[str]) -> int:
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0
    parser = argparse.ArgumentParser(description="Stage WorldSnapshot scenarios in live PaperMC via RCON.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=25575)
    parser.add_argument("--password", default="expalign-local")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ready-dir", type=Path, help="Shared live proxy log directory for a seeded bridge")
    parser.add_argument(
        "--prepare-disposable-arena", action="store_true", help="Clear the dedicated test arena before staging"
    )
    args = parser.parse_args(list(argv))

    snap = generate_scenario(args.seed)
    cmds = build_stage_commands(snap)
    if args.dry_run:
        emit_final_json({"tool": "mc_rcon_director", "ok": True, "exit_code": 0, "dry_run": True, "commands": cmds})
        return 0
    if args.ready_dir:
        request = json.loads((args.ready_dir / f"waiting-{snap.seed}.json").read_text())
        wait_for_players_via_rcon(
            tuple(DEFAULT_PLAYER_NAMES.values()), host=args.host, port=args.port, password=args.password
        )
    if args.prepare_disposable_arena:
        with RconClient(args.host, args.port, args.password) as client:
            for cmd in arena_commands():
                client.exec(cmd)
    responses = stage_snapshot_via_rcon(snap, host=args.host, port=args.port, password=args.password)
    if args.ready_dir:
        with RconClient(args.host, args.port, args.password) as client:
            bindings = verify_readback(snap, [client.exec(cmd) for cmd in readback_commands(snap)])
        atomic_write_json(
            args.ready_dir / f"ready-{snap.seed}.json", {"episode": request["episode"], "bindings": bindings}
        )
    emit_final_json(
        {
            "tool": "mc_rcon_director",
            "ok": True,
            "exit_code": 0,
            "executed": len(responses),
            "stage": "verified" if args.ready_dir else "placement_only",
            "observed_at_runtime": ["hp", "hunger"],
            "scenario_seed": snap.seed,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
