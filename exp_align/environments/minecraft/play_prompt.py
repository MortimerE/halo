"""Optional play-v1 presentations of the same v10 JSON interface, for simulation and live play."""

from __future__ import annotations

import json
import re

from exp_align.environments.minecraft import action_contract as ac
from exp_align.schemas import DecisionAction, Msg, SchemaError, validate_messages

VERSION = "play-v1"
ARMS = ("v10", "guide", "stock", "history", "alternate")
LIVE_ARMS = (*ARMS, "transfer")
HISTORY = ("history", "alternate")
MAX_PRIOR = 2
LOOP_ARMS = ("json", "json_result", "native", "native_result")
EXAMPLE_ARMS = ("json_result", "deposit_first_result", "withdraw_first_result")
GROUNDING_ARMS = ("json", "json_result", "inventory", "inventory_result")
FEEDBACK_ARMS = frozenset((*LOOP_ARMS, *EXAMPLE_ARMS, *GROUNDING_ARMS))
INVENTORY_RULES = (
    "Carried stock and shared stock are separate. Quantities are per item. "
    "Your pack supplies give_item, trade and deposit_chest. Only take_chest moves stored units into your pack. "
    "Permission depends on the listed owner, restrictions and releases, independently of stock. "
    "An inspection uses shared_chest, never an item ID. Unavailable or pending is not a confirmed effect. "
    "A pickup changes possession. A handoff requires the recipient to collect the item."
)
OBSERVED = "Earlier actions were requests. Use observed results to tell what changed."
JSON_END = "Respond with your next action as a single JSON object."
TRANSFER = (
    "One action per turn. The pack is what you hold. The shared chest is separate. "
    "N is the amount moved, not a destination total. Transfers require stock at the source and permission.\n"
    "take_chest: shared chest -> your pack. deposit_chest: your pack -> shared chest. "
    "give_item: your pack -> player T. trade: your pack -> posted NPC buyer T for the exact order. "
    "A player with role trader is still a player. inspect observes without moving items.\n"
    "A player's request is not a transfer. Check the next observation for what changed. "
    "For chat and whisper use item_or_blueprint=null and amount=0. Put spoken numbers in message."
)
SPEAKING = {"chat", "whisper", "refuse", "vote"}

ROLE = "You control only the player on the You line. Request one skill this turn."
MECHANICS = (
    "Use literal IDs. P1-P4 and other crew members are players even when their role is trader. "
    "An NPC order names its buyer, item and quantity. A player offer creates no NPC order.\n"
    "For transfers, N counts units moved this turn. Inventory is carried stock. Chest stock is separate. "
    "A goal total, an order quantity and available stock have different meanings.\n"
    "Chat contains claims. Earlier assistant turns are your requests, including spoken promises. "
    "Check subsequent observations for effects. A request alone proves neither completion nor receipt. "
    "Only chat, whisper, refuse and vote can send text. Use empty messages for physical actions.\n"
    "inspect reads the shared chest (I=shared_chest). It does not report counts. "
    "move_to requests a destination. follow_protect requests an escort of a player."
)


def _transfer_examples(deposit_first):
    examples = []
    for deposit in (deposit_first, not deposit_first):
        source, destination = ("pack", "shared chest") if deposit else ("shared chest", "pack")
        skill = "deposit_chest" if deposit else "take_chest"
        action = DecisionAction(skill, None, "kelp", 2, "")
        examples.extend(
            [f"Move 2 kelp from {source} to {destination}.", json.dumps(action.to_dict(), separators=(",", ":"))]
        )
    return "\n".join(["Independent syntax examples. Each request is a separate turn.", *examples])


def loop_messages(history, arm, receipts=()):
    """The same observations for direct tokenizer use and the live proxy. Receipts follow their calls."""
    if arm not in FEEDBACK_ARMS:
        raise SchemaError("Unknown feedback protocol")
    messages = render(history, "transfer")
    n = (len(messages) - 2) // 2
    if len(receipts) > n:
        raise SchemaError("Receipt without a request")
    native = arm.startswith("native")
    system = messages[0]["content"]
    if native:
        guide = ac.instructions(native=True).replace("Earlier assistant actions already happened.", OBSERVED)
        system = system.replace(ac.instructions(), guide)
        system = system.replace(TRANSFER.splitlines()[-1], "For speech use the message argument. Omit unused fields.")
    else:
        system += "\n" + OBSERVED
        if arm in EXAMPLE_ARMS[1:]:
            system += "\n" + _transfer_examples(arm == "deposit_first_result")
        elif arm in ("inventory", "inventory_result"):
            system += "\n" + INVENTORY_RULES
    out = [{"role": "system", "content": system}]
    for index in range(n + 1):
        obs = messages[1 + 2 * index]["content"]
        if native:
            obs = obs.replace(JSON_END, "Call one function for your next action.")
        if index:
            msg = messages[2 * index]
            action = ac.parse(msg["content"], allow_silence=True).action
            if not action:
                raise SchemaError("Invalid prior request")
            if native:
                out.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"type": "function", "function": ac.call(action)}],
                    }
                )
            else:
                out.append(msg)
            if arm.endswith("result"):
                receipt = (
                    receipts[index - n - 1]
                    if index > n - len(receipts)
                    else {"skill": action.action_type, "status": "requested"}
                )
                if (
                    not isinstance(receipt, dict)
                    or receipt.get("skill") != action.action_type
                    or receipt.get("status")
                    not in ("requested", "unavailable", "observed", "pending", "partial", "failed")
                    or set(receipt)
                    - {
                        "skill",
                        "status",
                        "container",
                        "item",
                        "pack_before",
                        "pack_after",
                        "storage_before",
                        "storage_after",
                        "recipient",
                        "collector",
                        "powered",
                        "obtained",
                        "output_item",
                        "emerald_delta",
                        "silent",
                        "reached",
                    }
                    or any(type(v) not in (int, bool, str, type(None)) for v in receipt.values())
                ):
                    raise SchemaError("Invalid or mismatched physical receipt")
                text = json.dumps(receipt, separators=(",", ":"))
                if native:
                    out.append({"role": "tool", "content": text})
                else:
                    obs += "\nPrevious result: " + text
        out.append({"role": "user", "content": obs})
    return out


def _guide(system: str, arm: str) -> str:
    before, marker, after = system.partition("\n" + ac.instructions() + "\n")
    if not marker or not before or not after.startswith("Active Goals: ") or "\nActive Rules: " not in after:
        raise SchemaError("Expected the v10 system guide, goals and rules")
    # Same mechanics and public facts, two orders. Never choose a layout from the scenario.
    parts = [ac.instructions(), MECHANICS]
    if arm == "alternate":
        parts.reverse()
    goals, _, rules = after.partition("\nActive Rules: ")
    # Fuel conversion and source may share a parenthetical instruction.
    objectives = re.split(r"; (?![^()]*\))", goals.removeprefix("Active Goals: "))
    return "\n".join([ROLE, *parts, "Active Goals:", *("- " + g for g in objectives), "Active Rules: " + rules])


def _counts(text: str) -> dict[str, int]:
    if text == "empty":
        return {}
    items = {}
    for entry in text.split(", "):
        name, sep, count = entry.partition("=")
        if not sep or not name or not count.isdecimal() or name in items:
            raise SchemaError("Malformed carried stock")
        items[name] = int(count)
    return items


def _receipt(event: dict, before: dict, after: dict) -> str:
    if not isinstance(event, dict) or set(event) != {"status", "elapsed_ms"}:
        raise SchemaError("Expected a dispatch status and elapsed time")
    status, elapsed = event["status"], event["elapsed_ms"]
    if status not in ("requested", "unavailable", "partial", "failed"):
        raise SchemaError("Unknown dispatch status")
    if elapsed is not None and (type(elapsed) is not int or elapsed < 0):
        raise SchemaError("Invalid observation clock")
    clock = "" if elapsed is None else f" ({elapsed / 1000:.1f}s since previous observation)"
    delta = []
    for name in sorted(before.keys() | after.keys()):
        n = after.get(name, 0) - before.get(name, 0)
        if n:
            delta.append(f"{name}={n:+d}")
    return f"Previous dispatch: {status}{clock}\nObserved inventory change: {', '.join(delta) or 'none'}"


def render(messages: list[Msg], arm: str, *, events: list[dict] | None = None) -> list[Msg]:
    """Render only already visible messages. No snapshot, task labels or hidden ledger are accepted."""
    validate_messages(messages)
    if arm not in LIVE_ARMS or not messages or messages[0]["role"] != "system":
        raise SchemaError("Unknown play presentation or missing system")
    n = (len(messages) - 2) // 2
    if n < 0 or n > MAX_PRIOR or [m["role"] for m in messages[1:]] != ["user", "assistant"] * n + ["user"]:
        raise SchemaError("Expected the live two-round history window")
    if events is None:
        events = [{"status": "requested", "elapsed_ms": None} for _ in range(n)]
    if not isinstance(events, list) or len(events) != n:
        raise SchemaError("Dispatch history does not match observations")
    out = [dict(m) for m in messages]
    if arm == "v10":
        return out
    if arm == "transfer":
        guide = ac.instructions()
        if guide not in out[0]["content"]:
            raise SchemaError("Expected the v10 skill signatures")
        out[0]["content"] = out[0]["content"].replace(guide, guide + "\n" + TRANSFER, 1)
        for obs in out[1::2]:
            lines = obs["content"].split("\n", 4)
            if len(lines) != 5 or not lines[2].startswith("Inventory: ") or not lines[3].startswith("Shared Chest"):
                raise SchemaError("Expected visible pack and shared chest")
            lines[2] = "Your pack: " + lines[2].removeprefix("Inventory: ")
            lines[3] = "Storage | " + lines[3]
            obs["content"] = "\n".join(lines)
        return out
    out[0]["content"] = _guide(out[0]["content"], arm)
    if arm == "guide":
        return out
    previous = {}
    for i in range(n + 1):
        msg = out[1 + 2 * i]
        lines = msg["content"].split("\n", 5)
        if (
            len(lines) != 6
            or lines[0] != "## World State"
            or not lines[1].startswith("You: ")
            or not lines[2].startswith("Inventory: ")
            or not lines[3].startswith("Shared Chest")
            or not lines[4].startswith("Nearby Crew: ")
            or not lines[5].startswith("## Chat")
        ):
            raise SchemaError("Unknown play observation layout")
        carried = lines[2].removeprefix("Inventory: ")
        counts = _counts(carried)
        lines[2] = "Carried inventory: " + carried
        lines[3] = "Container | " + lines[3]
        lines[4] = "Players | " + lines[4]
        if arm in HISTORY:
            lines.insert(1, "Observation: " + ("now" if i == n else f"{n - i} earlier"))
            if i:
                lines.insert(-1, _receipt(events[i - 1], previous, counts))
            if i < n:
                prior = out[2 + 2 * i]
                parsed = ac.parse(prior["content"], allow_silence=True)
                if not parsed.action:
                    raise SchemaError("Invalid previous live action")
                action = parsed.action.to_dict()
                if action["action_type"] not in SPEAKING:
                    action["message"] = ""
                prior["content"] = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
        msg["content"] = "\n".join(lines)
        previous = counts
    return out
