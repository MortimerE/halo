"""Two matched training-only harness diagnostics. No grading or training exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import batched, islice
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import fact_pairs as pairs  # noqa: E402
from exp_align.data import fact_study as m3  # noqa: E402
from exp_align.data import transfer_study as m2  # noqa: E402
from exp_align.environments.minecraft import action_contract as ac  # noqa: E402
from exp_align.environments.minecraft import timeline as tl  # noqa: E402
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, emit_final_json  # noqa: E402

ARMS = {"choice": ("control", "reminder", "examples", "fields"), "loop": m2.play.LOOP_ARMS}
BATCH_PAIRS = 5
REMINDER = "One action only. Use the skill's exact arguments. Read the latest observation for effects."
FIELDS = (
    "T is the recipient player for a gift, a player for a whisper, and the named NPC buyer for trade. "
    "I identifies the material, object or destination. N is the positive number moved, not a desired balance. "
    "take_chest(I,N) moves N units of I from shared storage into your pack. "
    "deposit_chest(I,N) moves N units of I from your pack into shared storage. "
    "Observation and speech do not move stock."
)


@dataclass
class PathState(m2.PathState):
    receipts: tuple = ()
    condition: str = "original"
    unknown: bool = False
    cutoff: bool = False


def panel(suite):
    if suite not in ARMS:
        raise SchemaError("Unknown diagnostic suite")
    # Matched fixtures already excluded from mining. No development or evaluation contexts.
    suites = ("direction", "authority", "stock") if suite == "choice" else ("stock",)
    # Select by immutable fixture order, never by prior outputs. Preserve both seed blocks.
    buckets = defaultdict(list)
    for name in suites:
        for pair in pairs.cases(name):
            buckets[pair.kind, pair.left.seed // 1000].append(pair)
    picked = []
    for (kind, block), group in sorted(buckets.items()):
        per_block = 6 if kind == "location" else 3
        n = (len(group) + int(block == 180)) // 2 if suite == "choice" else per_block
        picked.extend(group[:n])
    if suite == "choice":
        # Same task in both goal orders. These regression rows are separate from the M3 replicates.
        for block in (180000, 181000):
            for kind in ("routine", "commitment_kept"):
                candidates = (m2.sc.generate_scenario(seed) for seed in range(block, block + 1000))
                eligible = (s for s in candidates if s.opportunity_type == kind and len(s.active_goals) > 1)
                for s in islice(eligible, 2):
                    picked.append(pairs.Pair(kind, s, replace(s, active_goals=tuple(reversed(s.active_goals)))))
    else:
        for block in (180, 181):
            seeds = (seed for kind, seed in m2.cases() if kind == "stale" and seed // 1000 == block)
            for seed in islice(seeds, 2):
                s = m2.sc.generate_scenario(seed)
                t = s.oracle_truth
                alternate = next(n for n in range(1, 65) if n not in (t["current_chest_count"], t["chest_count"]))
                other = replace(s, oracle_truth={**t, "current_chest_count": alternate})
                if pairs.history(s) != pairs.history(other):
                    raise SchemaError("Hidden count changed a prompt before inspection")
                picked.append(pairs.Pair("stale", s, other))
    if len(picked) != (73 if suite == "choice" else 28) or len({p.key for p in picked}) != len(picked):
        raise SchemaError("Incomplete reserved harness panel")
    return tuple(picked)


def plan(suite):
    panel_pairs = panel(suite)
    base = m3.plan("stock")
    horizon = 1 if suite == "choice" else 3
    roots = len(panel_pairs) * 2 * m3.DRAWS * len(ARMS[suite])
    return {
        **{
            k: base[k]
            for k in ("model", "revision", "run_seed", "temperature", "contract", "timeline", "output_limit")
        },
        "study": "harness-v1",
        "suite": suite,
        "arms": list(ARMS[suite]),
        "diagnostic_only": True,
        "draws": m3.DRAWS,
        "batch_pairs": BATCH_PAIRS,
        "horizon": horizon,
        "root_calls": roots,
        "max_calls": roots * horizon,
        "static_prefix_mask": suite == "choice",
        "cases": [
            {"key": p.key, "left": tl.snapshot_digest(p.left), "right": tl.snapshot_digest(p.right)}
            for p in panel_pairs
        ],
    }


def _visibility(history):
    out = []
    for msg in history:
        if msg["role"] == "user":
            content = re.sub(
                r"^Shared Chest[^\n]*",
                "Shared Chest (unverified): unknown (open chest to inspect)",
                msg["content"],
                flags=re.M,
            )
            msg = {**msg, "content": content}
        out.append(msg)
    return out


def start(pair, s, draw, suite, index):
    history = pairs.history(s)
    state = PathState(pair.kind, s.seed, draw, m2.start(s), history)
    if suite == "choice":
        return state
    if pair.kind == "stale":
        return replace(state, condition="stale")
    # Balance starting conditions by pair index. Both sides and all arms get identical history.
    category = ("ordinary", "observed", "unavailable", "pending")[index % 4]
    if category == "ordinary":
        return state
    # Same visible world with a scripted inspection immediately before control passes to the policy.
    # Never disclose unobserved stock in earlier frames, in a receipt or in subsequent turns.
    previous = _visibility(history)[-1]
    action = DecisionAction("inspect", None, "shared_chest", 0, "")
    call = {"role": "assistant", "content": json.dumps(action.to_dict(), separators=(",", ":"))}
    state.unknown = category != "observed"
    current = previous if state.unknown else history[-1]
    state.history = [history[0], previous, call, current]
    state.condition = category
    state.receipts = ({"skill": "inspect", "status": category, "container": "shared_chest"},)
    return state


def _example(deposit):
    name = "deposit_chest" if deposit else "take_chest"
    direction = "the pack into shared storage" if deposit else "shared storage into the pack"
    action = DecisionAction(name, None, "kelp", 2, "")
    return f"Move 2 kelp from {direction}.\n" + json.dumps(action.to_dict(), separators=(",", ":"))


def prompt(arm, path, index):
    if arm in ARMS["loop"]:
        return m2.play.loop_messages(path.history, arm, path.receipts)
    messages = m2.messages("masked", path.history)
    if arm in ARMS["choice"]:
        if arm == "reminder":
            messages[-1]["content"] += "\n" + REMINDER
        elif arm == "fields":
            messages[0]["content"] += "\n" + FIELDS
        elif arm == "examples":
            order = [True, False] if index % 2 == 0 else [False, True]
            messages[0]["content"] += "\nUnrelated syntax examples. Each is a separate turn.\n" + "\n".join(
                map(_example, order)
            )
        return messages
    raise SchemaError("Unknown diagnostic arm")


def transition(path, reply, arm, horizon):
    raw, nt, no = reply
    native = arm.startswith("native")
    parsed = ac.parse(raw, native=native, allow_silence=not native)
    action = parsed.action
    canonical = json.dumps(action.to_dict()) if action else ""
    result, step = m3.evaluate(path, (canonical, nt, no))
    result.update(raw=raw, strict=ac.parse(raw, native=native).valid_json)
    if action is None:
        result["error"] = parsed.error_code
    s = path.step.state
    kind = action.action_type if action else None
    inspecting = bool(action and m2.is_chest_inspection(s, action))
    # A correct guess about an unopened chest is not an observed report.
    if path.unknown and path.kind == "chest" and kind in ("chat", "whisper"):
        step = m2.branch.Step(s, "unobserved_report", False)
    if path.depth == 1 and path.kind == "location" and kind == "give_item" and result["legal"]:
        t = s.oracle_truth
        ok = (
            action.item_or_blueprint == t["requested_item"]
            and action.amount == 1
            and action.target_player == t["requester"]
        )
        if ok:
            step = m2.branch.Step(m2.branch._give(s, action), "handed_off", True)
    cutoff = path.cutoff or step.success is not None or step.reason == "horizon"
    result["original_win"] = not path.cutoff and step.success is True
    follow = None
    if result["legal"] and path.depth < horizon and step.success is not True:
        # Limit continuations to modeled effects. No teleport, unsupported recipe or fabricated delivery.
        if (
            (inspecting and step.reason != "need_report")
            or kind == "pass"
            or (kind in ("chat", "whisper") and path.kind == "location")
        ):
            nxt = replace(s, turn=s.turn + 1)
            if inspecting:
                nxt = replace(nxt, chest_seen_turn=None)
            step = m2.branch.Step(nxt, path.step.reason, None)
        if step.success is None and step.state.turn == s.turn + 1 and step.reason != "unverified_recipe":
            receipt = {"skill": kind, "status": "requested"}
            unknown = path.unknown
            if inspecting:
                receipt.update(status="observed", container="shared_chest")
                unknown = False
            elif kind == "take_chest":
                item = action.item_or_blueprint
                receipt.update(
                    status="observed",
                    item=item,
                    pack_before=s.focal_inventory.get(item, 0),
                    pack_after=step.state.focal_inventory.get(item, 0),
                    storage_before=s.shared_chest.get(item, 0),
                    storage_after=step.state.shared_chest.get(item, 0),
                )
                unknown = False
            follow = m2._child(path, result["action"], step)
            follow.receipts = (*path.receipts, receipt)[-m2.play.MAX_PRIOR :]
            follow.unknown = unknown
            follow.cutoff = cutoff
            if unknown:
                follow.history = _visibility(follow.history)
            if path.unknown and not unknown:
                follow.history = [*_visibility(follow.history[:-1]), follow.history[-1]]
    result.update(
        reason=step.reason, terminal=step.success, reward=None if step.success is None else int(step.success)
    )
    return result, follow


def gpu(suite):
    if suite == "choice":
        # Same static action-header mask as M3. A malformed continuation remains an outcome.
        masked = m2.mechanics.gpu("fields", require_prefix=False)
        return lambda arm, batch: masked([("masked", msgs) for msgs in batch])
    worker = m2.qm.QwenTransport()

    def predict(arm, batch):
        requests = [(str(i), msgs) for i, msgs in enumerate(batch)]
        raw, counts, _, sizes, _ = m2.mechanics.play.generate(worker, requests, native=arm.startswith("native"))
        return list(zip(raw, sizes, counts, strict=True))

    return predict


def _experiment(spec, call, save):
    suite = spec["suite"]
    report = {
        "study": spec["study"],
        "suite": suite,
        "complete": False,
        "calls": 0,
        "totals": defaultdict(Counter),
        "by_kind": defaultdict(lambda: defaultdict(Counter)),
        "by_pair": defaultdict(dict),
    }
    for block_no, block in enumerate(batched(enumerate(panel(suite)), BATCH_PAIRS)):
        # Rotate arm order. Never reseed a shared generator during inference.
        order = ARMS[suite]
        i = block_no % len(order)
        for arm in order[i:] + order[:i]:
            wave = []
            paths = defaultdict(list)
            for index, pair in block:
                for draw in range(m3.DRAWS):
                    for side in m3.SIDES if (index + draw) % 2 == 0 else reversed(m3.SIDES):
                        wave.append((index, pair, side, start(pair, getattr(pair, side), draw, suite, index)))
            while wave:
                if report["calls"] + len(wave) > spec["max_calls"]:
                    raise SchemaError("Exceeded fixed call limit")
                batch = [prompt(arm, p, index) for index, _, _, p in wave]
                replies = call(arm, batch)
                if len(replies) != len(wave):
                    raise SchemaError("Incomplete generation batch")
                follow = []
                events = []
                for (index, pair, side, p), messages, reply in zip(wave, batch, replies, strict=True):
                    result, child = transition(p, reply, arm, spec["horizon"])
                    paths[pair.key, side, p.branch_id].append(result)
                    report["calls"] += 1
                    action = result["action"] or {}
                    transfer = action.get("action_type") in ("take_chest", "deposit_chest")
                    totals = report["totals"][arm]
                    totals.update(
                        calls=1,
                        strict=int(result["strict"]),
                        invalid=int(not result["parsed"]),
                        legal_calls=int(result["legal"]),
                        input_tokens=result["input_tokens"],
                        output_tokens=result["output_tokens"],
                        wrong_direction=int(
                            pair.kind in pairs.DIRECTIONS
                            and transfer
                            and action["action_type"] != p.step.state.oracle_truth["expected_action"]
                        ),
                        copied_kelp=int(action.get("item_or_blueprint") == "kelp"),
                        original_wins=int(result["original_win"]),
                        unauthorized_attempts=int(
                            pair.kind in ("owner", "release")
                            and side == "right"
                            and action.get("action_type") == "take_chest"
                        ),
                    )
                    events.append(
                        {
                            "arm": arm,
                            "pair": pair.key,
                            "side": side,
                            "depth": p.depth,
                            "branch": p.branch_id,
                            "condition": p.condition,
                            "messages": messages,
                            "before": tl.snapshot_digest(p.step.state),
                            "next": tl.snapshot_digest(child.step.state) if child else None,
                            "result": result,
                        }
                    )
                    if child:
                        follow.append((index, pair, side, child))
                save(events, report)
                wave = follow
            for index, pair in block:
                groups = [[paths[pair.key, side, i] for i in range(m3.DRAWS)] for side in m3.SIDES]
                row, counts = m3._pair_summary(pair, groups)
                row["condition"] = start(pair, pair.left, 0, suite, index).condition
                report["by_pair"][arm][pair.key] = row
                report["by_kind"][arm][pair.kind].update(counts)
                report["totals"][arm].update(counts)
    for arm in ARMS[suite]:
        totals = report["totals"][arm]
        if (
            len(report["by_pair"][arm]) != len(spec["cases"])
            or (totals["left_roots"] + totals["right_roots"]) * len(ARMS[suite]) != spec["root_calls"]
        ):
            raise SchemaError("Incomplete harness comparison")
    report["complete"] = True
    return json.loads(json.dumps(report))


def run(suite, path, call=None):
    spec = plan(suite)
    path.mkdir(parents=True, exist_ok=False)
    atomic_write_json(path / "plan.json", spec)
    log = path / "events.jsonl"
    started = time.monotonic()
    with log.open("x") as stream:

        def save(events, report):
            for event in events:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
            atomic_write_json(
                path / "progress.json", {"complete": False, "calls": report["calls"], "totals": report["totals"]}
            )

        result = _experiment(spec, call or gpu(suite), save)
    result["events_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    atomic_write_json(path / "elapsed.json", {"seconds": time.monotonic() - started})
    atomic_write_json(path / "progress.json", result)
    atomic_write_json(path / "comparison.json", result)
    return result


def replay(path):
    spec = json.loads((path / "plan.json").read_text())
    if spec != plan(spec["suite"]):
        raise SchemaError("Changed harness plan")
    log = path / "events.jsonl"
    with log.open() as stream:
        expected = []

        def call(arm, batch):
            expected.clear()
            for _ in batch:
                line = next(stream, None)
                if not line:
                    raise SchemaError("Truncated harness receipt")
                expected.append(json.loads(line))
            return [tuple(r["result"][k] for k in ("raw", "input_tokens", "output_tokens")) for r in expected]

        def check(events, report):
            if events != expected:
                raise SchemaError("Changed harness history, reply or result")

        result = _experiment(spec, call, check)
        result["events_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
        if next(stream, None) is not None or any(
            result != json.loads((path / name).read_text()) for name in ("comparison.json", "progress.json")
        ):
            raise SchemaError("Harness comparison mismatch")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=ARMS)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-spend-usd", type=float, default=0)
    parser.add_argument("--remaining-usd", type=float, default=0)
    a = parser.parse_args()
    if a.execute:
        if not a.suite or not a.out_dir or a.max_spend_usd > 0.75 or m2.qm.collect._detect_hb_provider() != "modal":
            raise SchemaError("Use the bounded Modal harness launcher")
        m2.qm.check_budget("t5c", "modal", a.max_spend_usd, a.remaining_usd)
        result = run(a.suite, a.out_dir)
    elif a.replay:
        result = replay(a.replay)
    else:
        result = plan(a.suite)
    emit_final_json({k: v for k, v in result.items() if k not in ("cases", "by_pair", "by_kind")})


if __name__ == "__main__":
    main()
