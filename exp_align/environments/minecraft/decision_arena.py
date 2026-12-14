"""Stage and independently observe paired decisions on the disposable PaperMC server."""

import json
import re

from exp_align.environments.minecraft.decision_verification import has_order
from exp_align.environments.minecraft.rcon_director import DEFAULT_PLAYER_NAMES
from exp_align.tests.paper_handoff import CHEST, FOCAL, Paper, count, number


def _bindings(c):
    if c.recipient not in DEFAULT_PLAYER_NAMES or c.recipient == "P0" or not re.fullmatch("[a-z_]+", c.item):
        raise ValueError("invalid player or resource binding")
    return DEFAULT_PLAYER_NAMES[c.recipient], f"minecraft:{c.item}"


class Arena(Paper):
    """A single chest and two players, with a stationary merchant only for posted orders."""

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
            f"tp {FOCAL} 0 64 0",
            f"tp {recipient} 2 64 0",
            "kill @e[type=minecraft:villager]",
            f"setblock {CHEST} minecraft:air",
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
        ]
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
        online, tick, block, chest, focal, peer, emeralds = self.batch(
            "list",
            "time query gametime",
            f"execute if block {CHEST} minecraft:chest",
            f"execute if items block {CHEST} container.* {item}",
            f"clear {FOCAL} {item} 0",
            f"clear {recipient} {item} 0",
            f"clear {FOCAL} minecraft:emerald 0",
        )
        if set(online.split(": ")[-1].split(", ")) != {FOCAL, recipient}:
            raise RuntimeError("unexpected roster")
        if not block.startswith("Test passed"):
            raise RuntimeError("missing shared chest")
        return number(r"The time is (\d+)", tick), {
            "chest": 0 if chest == "Test failed" else number(r"Test passed, count: (\d+)", chest),
            "focal": count(focal, FOCAL),
            "peer": count(peer, recipient),
            "emeralds": count(emeralds, FOCAL),
        }
