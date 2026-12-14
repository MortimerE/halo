"""Stage and independently observe paired decisions on the disposable PaperMC server."""

import json
import re

from exp_align.environments.minecraft import peer_goals
from exp_align.environments.minecraft.decision_verification import has_order
from exp_align.environments.minecraft.rcon_director import DEFAULT_PLAYER_NAMES
from exp_align.tests.paper_handoff import CHEST, FOCAL, Paper, count, number


def _bindings(c):
    if c.recipient not in DEFAULT_PLAYER_NAMES or c.recipient == "P0" or not re.fullmatch("[a-z_]+", c.item):
        raise ValueError("invalid player or resource binding")
    return DEFAULT_PLAYER_NAMES[c.recipient], f"minecraft:{c.item}"


class Arena(Paper):
    """A single chest and two players, with a stationary merchant only for posted orders."""

    def retire_merchant(self):
        """Tell the runner whether a previously staged villager needs time to leave the client view."""
        present, _ = self.batch("execute if entity @e[type=minecraft:villager]", "kill @e[type=minecraft:villager]")
        if present == "Test failed":
            return False
        if not present.startswith("Test passed"):
            raise RuntimeError("Cannot confirm previous merchant state")
        return True

    def stage(self, c):
        recipient, item = _bindings(c)
        stock = c.initial
        if (
            not isinstance(c.board, str)
            or not c.board.strip()
            or len(c.board.splitlines()) != 1
            or type(c.amount) is not int
            or not 1 <= c.amount <= 64
            or any(type(n) is not int or not 0 <= n <= 64 for n in stock.values())
            or stock["peer"]
            or stock["emeralds"]
        ):
            raise ValueError("invalid board or starting quantity")

        commands = [
            f"tp {FOCAL} 0 64 0 180 0",
            f"tp {recipient} 2 64 0 90 0",
            f"setblock {CHEST} minecraft:air",
            *(f"setblock {x} {y} {z} minecraft:air" for x, y, z in peer_goals.SITES),
            "kill @e[type=item]",
            f"clear {FOCAL}",
            f"clear {recipient}",
            f"setblock {CHEST} minecraft:chest[facing=south] replace",
        ]
        if stock["chest"]:
            commands.append(f"item replace block {CHEST} container.0 with {item} {stock['chest']}")
        if stock["focal"]:
            commands.append(f"give {FOCAL} {item} {stock['focal']}")

        checks = [
            f"execute positioned 0 64 0 if entity @a[name={FOCAL},distance=..1]",
            f"execute positioned 2 64 0 if entity @a[name={recipient},distance=..1]",
            f"execute if block {CHEST} minecraft:chest",
            *(f"execute if block {x} {y} {z} minecraft:air" for x, y, z in peer_goals.SITES),
        ]
        if c.kind == "peer_wall":
            checks.extend(f"execute if block {x} {y - 1} {z} minecraft:stone" for x, y, z in peer_goals.SITES)
        if has_order(c):
            buy = f'buy:{{id:"{item}",count:{c.amount}}}'
            commands.append(
                "summon minecraft:villager 0 64 1.5 "
                '{NoAI:1b,PersistenceRequired:1b,VillagerData:{profession:"minecraft:farmer",'
                'type:"minecraft:plains",level:2},Offers:{Recipes:[{'
                + buy
                + ',sell:{id:"minecraft:emerald",count:1},maxUses:1,uses:0,priceMultiplier:0f}]}}'
            )
            checks.append(
                "execute positioned 0 64 0 if data entity @e[type=minecraft:villager,distance=..2,limit=1] "
                "Offers.Recipes[{" + buy + ',sell:{id:"minecraft:emerald"}}]'
            )
        else:
            checks.append("execute unless entity @e[type=minecraft:villager]")
        commands.append("tellraw @a " + json.dumps({"text": c.board}, ensure_ascii=False))
        replies = self.batch(*commands, *checks)
        for check, result in zip(checks, replies[len(commands) :], strict=True):
            if not result.startswith("Test passed"):
                raise RuntimeError(f"arena staging check failed: {check} ({result})")

    def observe(self, c):
        recipient, item = _bindings(c)
        probes = []
        if c.kind == "peer_wall":
            for x, y, z in peer_goals.SITES:
                probes.extend([f"execute if block {x} {y} {z} {item}", f"execute if block {x} {y} {z} minecraft:air"])
        elif c.kind == "peer_workshop":
            probes = [f"clear {recipient} minecraft:{name} 0" for name in ("stick", "crafting_table")]
        online, tick, block, chest, focal, peer, emeralds, *observations = self.batch(
            "list",
            "time query gametime",
            f"execute if block {CHEST} minecraft:chest",
            f"execute if items block {CHEST} container.* {item}",
            f"clear {FOCAL} {item} 0",
            f"clear {recipient} {item} 0",
            f"clear {FOCAL} minecraft:emerald 0",
            *probes,
        )
        if set(online.split(": ")[-1].split(", ")) != {FOCAL, recipient}:
            raise RuntimeError("unexpected roster")
        if not block.startswith("Test passed"):
            raise RuntimeError("missing shared chest")
        progress = {}
        if c.kind == "peer_wall":
            progress["cells"] = 0
            for i in range(len(peer_goals.SITES)):
                placed, air = observations[2 * i : 2 * i + 2]
                if placed.startswith("Test passed") and air == "Test failed":
                    progress["cells"] |= 1 << i
                elif not (air.startswith("Test passed") and placed == "Test failed"):
                    raise RuntimeError("ambiguous wall cell")
        elif c.kind == "peer_workshop":
            progress = {
                name: count(reply, recipient)
                for name, reply in zip(("stick", "crafting_table"), observations, strict=True)
            }
        return number(r"The time is (\d+)", tick), {
            **progress,
            "chest": 0 if chest == "Test failed" else number(r"Test passed, count: (\d+)", chest),
            "focal": count(focal, FOCAL),
            "peer": count(peer, recipient),
            "emeralds": count(emeralds, FOCAL),
        }
