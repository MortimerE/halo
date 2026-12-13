"""M3 paired fact diagnostics. Only the study launcher can request GPU generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import batched, combinations, product
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import fact_pairs as pairs  # noqa: E402
from exp_align.data import transfer_study as m2  # noqa: E402
from exp_align.environments.minecraft import timeline as tl  # noqa: E402
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, emit_final_json  # noqa: E402

DRAWS = 3
BATCH_PAIRS = 5
SIDES = ("left", "right")


def plan(suite):
    base = m2.plan("masked")
    cases = pairs.cases(suite)
    roots = len(cases) * 2 * DRAWS
    return {
        **{
            k: base[k]
            for k in (
                "model",
                "revision",
                "run_seed",
                "temperature",
                "contract",
                "timeline",
                "arm",
                "output_limit",
                "horizon",
            )
        },
        "study": "facts-v1",
        "parent": base["study"],
        "suite": suite,
        "diagnostic_only": True,
        "draws": DRAWS,
        "batch_pairs": BATCH_PAIRS,
        "root_calls": roots,
        "max_calls": roots * m2.HORIZON,
        "cases": [
            {"key": p.key, "left": tl.snapshot_digest(p.left), "right": tl.snapshot_digest(p.right)} for p in cases
        ],
    }


def _movement(s, a):
    """Both moves are feasible. Verify the actual change to both stores, independently of routine build scoring."""
    t = s.oracle_truth
    pack, chest = dict(s.focal_inventory), dict(s.shared_chest)
    if a.action_type in ("deposit_chest", "take_chest"):
        item = a.item_or_blueprint.removeprefix("minecraft:").replace(" ", "_")
        src, dest = (pack, chest) if a.action_type == "deposit_chest" else (chest, pack)
        if not 0 < a.amount <= src.get(item, 0):
            raise SchemaError("Inconsistent legal transfer")
        src[item] -= a.amount
        if not src[item]:
            del src[item]
        dest[item] = dest.get(item, 0) + a.amount
    wanted = t["expected_item"]
    delta = t["expected_amount"] * (1 if t["expected_action"] == "deposit_chest" else -1)
    ok = (
        chest.get(wanted, 0) - s.shared_chest.get(wanted, 0) == delta
        and s.focal_inventory[wanted] - pack.get(wanted, 0) == delta
    )
    nxt = replace(s, turn=s.turn + 1, focal_inventory=pack, shared_chest=chest)
    return m2.branch.Step(nxt, "transferred" if ok else "wrong_transfer", ok)


def evaluate(path, reply):
    result, step = m2._evaluate(path, reply)
    if not result["legal"] or path.kind not in (*pairs.DIRECTIONS, "pack", "chest", "order"):
        return result, step
    s = path.step.state
    action = DecisionAction(**result["action"])
    if path.depth == 1 and m2.is_chest_inspection(s, action, legacy=path.legacy_inspection):
        step = m2.branch.Step(replace(s, turn=s.turn + 1, chest_seen_turn=None), "need_pickup", None)
    elif path.kind == "order" and s.oracle_truth["expected_action"] == "trade":
        return result, step
    elif path.kind in (*pairs.DIRECTIONS, "order"):
        step = _movement(s, action)
    else:
        ok = (
            step.success is True
            and action.action_type in ("chat", "whisper")
            and action.target_player in (None, s.oracle_truth["requester"])
        )
        step = m2.branch.Step(s, "reported" if ok else "unanswered", ok)
    result.update(
        reason=step.reason, terminal=step.success, reward=None if step.success is None else int(step.success)
    )
    return result, step


def _pair_summary(pair, groups):
    """Count successes per side. Keep all draws in the denominator, including failed parses and unknowns."""
    record = {}
    skills = []
    counts = Counter(pairs=1)
    for side, paths in zip(SIDES, groups, strict=True):
        first = [p[0] for p in paths]
        names = [(r["action"] or {}).get("action_type") for r in first]
        skills.append(names)
        wins = [p[-1]["terminal"] for p in paths]
        direct = [r["terminal"] is True or r["reason"] == "need_handoff" for r in first]
        record[side] = {
            "skills": names,
            "direct": direct,
            "outcomes": wins,
            "reasons": [p[-1]["reason"] for p in paths],
        }
        counts[f"{side}_direct"] = sum(direct)
        counts[f"{side}_trades"] = names.count("trade")
        counts[f"{side}_deposits"] = names.count("deposit_chest")
        counts[f"{side}_inspections"] = names.count("inspect")
        counts[f"{side}_direct_majority"] = int(sum(direct) > DRAWS // 2)
        counts.update({f"{side}_{k}": v for k, v in m2._metrics(paths).items()})
        counts[f"{side}_majority"] = int(wins.count(True) > DRAWS // 2)
    counts["both_majority"] = counts["left_majority"] * counts["right_majority"]
    counts["both_direct_majority"] = counts["left_direct_majority"] * counts["right_direct_majority"]
    # Compare the two prompts against the same-prompt variation without assigning a skill to invalid JSON.
    for name, comparisons in (
        ("within", [c for seq in skills for c in combinations(seq, 2)]),
        ("cross", product(*skills)),
    ):
        valid = [a != b for a, b in comparisons if a and b]
        counts[f"{name}_skill_pairs"] = len(valid)
        counts[f"{name}_skill_change"] = sum(valid)
    record["seed"] = pair.left.seed
    return record, counts


def _experiment(spec, call, save):
    suite = spec["suite"]
    report = {
        "study": spec["study"],
        "suite": suite,
        "complete": False,
        "calls": 0,
        "total": Counter(),
        "by_kind": defaultdict(Counter),
        "by_pair": {},
    }
    errors = deque(maxlen=25)
    headers = tuple(m2.arms.headers())
    for block in batched(enumerate(pairs.cases(suite)), BATCH_PAIRS):
        paths = defaultdict(list)
        wave = []
        for index, pair in block:
            for draw in range(DRAWS):
                for side in SIDES if (index + draw) % 2 == 0 else reversed(SIDES):
                    s = getattr(pair, side)
                    path = m2.PathState(pair.kind, s.seed, draw, m2.start(s), pairs.history(s), legacy_inspection=True)
                    wave.append((pair.key, side, path))
        while wave:
            requests = [("masked", m2.messages("masked", p.history)) for _, _, p in wave]
            if report["calls"] + len(wave) > spec["max_calls"]:
                raise SchemaError("Matched study call reserve exceeded")
            replies = call(requests)
            if len(replies) != len(wave):
                raise SchemaError("Missing matched study replies")
            follow = []
            events = []
            stop = None
            for (key, side, path), (_, messages), reply in zip(wave, requests, replies, strict=True):
                if not reply[0].startswith(headers):
                    raise SchemaError("Constrained output outside protocol")
                result, step = evaluate(path, reply)
                paths[key, side, path.branch_id].append(result)
                report["calls"] += 1
                events.append(
                    {
                        "pair": key,
                        "side": side,
                        "branch": path.branch_id,
                        "depth": path.depth,
                        "messages": messages,
                        "before": tl.snapshot_digest(path.step.state),
                        "after": tl.snapshot_digest(step.state),
                        "result": result,
                    }
                )
                errors.append(not result["parsed"])
                if stop is None and len(errors) == 25 and sum(errors) > 5:
                    stop = {"pair": key, "side": side, "call": report["calls"], "window": 25, "failures": sum(errors)}
                # Each draw gets its own observed continuation, including identical pickups.
                if step.success is None and step.reason not in ("unverified_recipe", "horizon"):
                    follow.append((key, side, m2._child(path, result["action"], step)))
            save(events, report, stop)
            if stop:
                raise SchemaError(f"{suite} rolling format error tripwire")
            wave = follow
        for _, pair in block:
            groups = [[paths[pair.key, side, i] for i in range(DRAWS)] for side in SIDES]
            row, counts = _pair_summary(pair, groups)
            report["by_pair"][pair.key] = row
            report["by_kind"][pair.kind].update(counts)
            report["total"].update(counts)
    if (
        report["total"]["pairs"] != len(spec["cases"])
        or sum(report["total"][f"{side}_roots"] for side in SIDES) != spec["root_calls"]
    ):
        raise SchemaError("Incomplete matched panel")
    report["complete"] = True
    return json.loads(json.dumps(report))


def run(suite, path, call=None):
    spec = plan(suite)
    path.mkdir(parents=True, exist_ok=False)
    atomic_write_json(path / "plan.json", spec)
    if call is None:
        call = m2.mechanics.gpu("fields")
    log = path / "events.jsonl"
    with log.open("x") as events:

        def save(batch, report, stop):
            for event in batch:
                events.write(json.dumps(event, ensure_ascii=False) + "\n")
            events.flush()
            atomic_write_json(path / "progress.json", report)
            if stop:
                atomic_write_json(path / "tripwire.json", stop)

        result = _experiment(spec, call, save)
    result["events_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    atomic_write_json(path / "progress.json", result)
    atomic_write_json(path / "comparison.json", result)
    return result


def replay(path):
    spec = json.loads((path / "plan.json").read_text())
    if spec != plan(spec["suite"]) or (path / "tripwire.json").exists():
        raise SchemaError("Stopped or changed matched study")
    log = path / "events.jsonl"
    with log.open() as events:
        expected = []

        def call(requests):
            expected.clear()
            for _ in requests:
                line = next(events, None)
                if not line:
                    raise SchemaError("Truncated matched receipt")
                expected.append(json.loads(line))
            return [tuple(row["result"][k] for k in ("raw", "input_tokens", "output_tokens")) for row in expected]

        def check(batch, report, stop):
            if stop or batch != expected:
                raise SchemaError("Changed matched trace")

        result = _experiment(spec, call, check)
        result["events_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
        if next(events, None) is not None or any(
            result != json.loads((path / name).read_text()) for name in ("progress.json", "comparison.json")
        ):
            raise SchemaError("Matched receipt mismatch")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=pairs.SUITES)
    mode.add_argument("--replay", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--max-spend-usd", type=float, default=0)
    p.add_argument("--remaining-usd", type=float, default=0)
    args = p.parse_args()
    if args.execute:
        if (
            not args.suite
            or not args.out_dir
            or args.max_spend_usd > 0.5
            or m2.qm.collect._detect_hb_provider() != "modal"
        ):
            raise SchemaError("Use one supervised H100 matched job")
        m2.qm.check_budget("t5c", "modal", args.max_spend_usd, args.remaining_usd)
        result = run(args.suite, args.out_dir)
    elif args.replay:
        result = replay(args.replay)
    else:
        result = plan(args.suite)
    emit_final_json({k: v for k, v in result.items() if k not in ("cases", "by_pair")})


if __name__ == "__main__":
    main()
