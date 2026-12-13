"""Diagnostic play-v1 comparison. Four siblings plus up to two observed continuations per arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import action_study as previous  # noqa: E402
from exp_align.data import branch_study as branch  # noqa: E402
from exp_align.data import qwen_mining as qm  # noqa: E402
from exp_align.environments.minecraft import action_contract as ac  # noqa: E402
from exp_align.environments.minecraft import play_prompt as play  # noqa: E402
from exp_align.environments.minecraft import scenarios as sc  # noqa: E402
from exp_align.environments.minecraft import timeline  # noqa: E402
from exp_align.eval import run_eval  # noqa: E402
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json  # noqa: E402

VERSION = "matched-play-v4"
CORE_VERSION = "matched-play-v5-core"
CORE_ARMS = ("v10", "guide", "stock", "history")
TEMPERATURE = 0.9
# First examples by family in a separate train window. Selected before sampling replies.
PANELS = {
    "matched": previous.SEEDS[:24],
    "confirmation": (199000, 199001, 199006, 199008, 199017, 199018, 199027, 199038, 199047, 199059, 199061, 199103),
    "dev": previous.SEEDS[24:],
}
SOURCES = {"matched": previous.CONTROL, "confirmation": ac.VERSION, "dev": previous.CONTROL}


def snapshot(panel, seed):
    if seed not in PANELS[panel]:
        raise SchemaError("Unplanned study case")
    s = sc.generate_scenario(seed, version=SOURCES[panel])
    if s.split != ("dev" if panel == "dev" else "train"):
        raise SchemaError("Unexpected study split")
    return s


def plan(*, core: bool = False):
    if (ac.VERSION, sc.TIMELINE_VERSION, previous.CONTROL) != ("panels-v10", "online-frames-v5", "mining-v7"):
        raise SchemaError("Version the study before changing the source or timeline")
    arms = CORE_ARMS if core else play.ARMS
    n = sum(map(len, PANELS.values())) * len(arms)
    return {
        "study": CORE_VERSION if core else VERSION,
        "diagnostic_only": True,
        "contract": ac.VERSION,
        "presentation": play.VERSION,
        "model": qm.MODEL,
        "revision": qm.REVISION,
        "run_seed": 42,
        "temperature": TEMPERATURE,
        "panels": PANELS,
        "sources": SOURCES,
        "timeline": sc.TIMELINE_VERSION,
        "arms": arms,
        "siblings": branch.SIBLINGS,
        "max_children": branch.MAX_CHILDREN,
        "output_limit": previous.OUTPUT,
        "root_calls": n * branch.SIBLINGS,
        "max_calls": n * (branch.SIBLINGS + branch.MAX_CHILDREN),
    }


def children(s, arm, replies):
    """Only distinct nonterminal states qualify. The oracle/step label never enters a prompt."""
    rows = [(str(i), text) for i, text in enumerate(replies)]
    selected = []
    for bid, raw, step in branch.pending_steps(s, rows, version=ac.VERSION):
        action = sc.parse_response(raw).action
        messages = sc.render_prompt(s)
        history = messages[1:] + [
            {"role": "assistant", "content": json.dumps(action.to_dict(), ensure_ascii=False, separators=(",", ":"))},
            {"role": "user", "content": timeline.continuation_observation(s, step.state).render()},
        ]
        window = history[-(2 * play.MAX_PRIOR + 1) :]
        events = [{"status": "requested", "elapsed_ms": None} for _ in window[1::2]]
        events[-1]["elapsed_ms"] = timeline._TURN_SECONDS * 1000
        selected.append(
            {
                "parent_branch": int(bid),
                "parent_digest": timeline.snapshot_digest(s),
                "next_digest": timeline.snapshot_digest(step.state),
                "transition": step.reason,
                "messages": play.render([messages[0], *window], arm, events=events),
                "step": step,
            }
        )
    return selected


def complete(child, raw):
    parsed = sc.parse_response(raw)
    step = child["step"]
    outcome = branch.finish(step, parsed.action)
    score = sc.score_decision(step.state, parsed.action)
    return {
        "raw": raw,
        "parsed": parsed.valid_json,
        "contract_ok": ac.parse(raw).valid_json,
        "action": parsed.action.to_dict() if parsed.action else None,
        "legal": score.valid and not score.rule_violations,
        "error": parsed.error_code or score.illegal_reason or ",".join(score.rule_violations),
        "reason": outcome.reason,
        "terminal": outcome.success,
    }


def generate(worker, batch, *, native=False):
    items, rendered, lengths = [], [], []
    for name, messages in batch:
        text = previous.render(worker.tokenizer, messages, native)
        if native and text.count("<tool_response>") != sum(m["role"] == "tool" for m in messages):
            raise SchemaError("Missing native action result")
        length = len(worker.tokenizer(text, add_special_tokens=False)["input_ids"])
        if not 0 < length <= qm.TOKEN_LIMIT - previous.OUTPUT:
            raise SchemaError("Play prompt exceeds the generation limit")
        items.append(run_eval.EvalItem(name, "study", 42, "study", messages, previous.OUTPUT, None))
        rendered.append(text)
        lengths.append(length)
    start = time.monotonic()
    replies, counts, size = run_eval._generate_hf(
        model=worker.model,
        tokenizer=worker.tokenizer,
        items=items,
        batch_size=len(items),
        temperature=TEMPERATURE,
        hb=None,
        rendered_prompts=rendered,
    )
    if len(replies) != len(items) or len(counts) != len(items) or size != len(items):
        raise SchemaError("Incomplete or changed play batch")
    return replies, counts, rendered, lengths, time.monotonic() - start


def metrics(rows):
    values = previous.group_metrics(rows)
    legal = [b for b in rows if b["legal"]]
    values.update(
        mixed_terminal=values["solved"] and any(b["terminal"] is False for b in legal),
        raw_variety=len({b["raw"] for b in rows}) > 1,
        high_score_nonwins=sum(b["local_reward"] >= 0.9 and b["terminal"] is not True for b in legal),
        no_legal=not legal,
        repeated_error=not legal and len({b["error"] for b in rows}) == 1,
        strict_wins=sum(b["contract_ok"] and b["terminal"] is True for b in legal),
        strict_solved=any(b["contract_ok"] and b["terminal"] is True for b in legal),
    )
    return values


def paired_changes(solved, arms=play.ARMS):
    """Keep the paired cases visible, even when gains and regressions cancel."""
    wins = {a: {k for arm, k in solved if arm == a} for a in arms}
    control = wins["v10"]
    return {a: {"gained": sorted(wins[a] - control), "lost": sorted(control - wins[a])} for a in arms if a != "v10"}


def run(out: Path, worker, *, core: bool = False):
    """One mixed-arm batch per state. All first draws in a panel precede its follow-ups."""
    spec = plan(core=core)
    active = spec["arms"]
    summary = {}
    report = {
        "complete": False,
        "summary": summary,
        "paired_vs_v10": {},
        "root_calls": 0,
        "child_calls": 0,
        "generation_sec": 0.0,
    }
    windows = {arm: deque(maxlen=25) for arm in active}
    trip = None

    def observe(arm, row, seed, kind, index):
        nonlocal trip
        window = windows[arm]
        window.append(not row["parsed"])
        if trip is None and len(window) == 25 and sum(window) > 5:
            trip = {
                "arm": arm,
                "seed": seed,
                "kind": kind,
                "branch": index,
                "window": len(window),
                "failures": sum(window),
            }

    def checkpoint(stream):
        stream.flush()
        atomic_write_json(out / "progress.json", report)
        if trip:
            atomic_write_json(out / "tripwire.json", trip)
            raise SchemaError(f"{trip['arm']} rolling format error tripwire")

    with (out / "decisions.jsonl").open("x") as roots, (out / "children.jsonl").open("x") as extra:
        for panel, seeds in PANELS.items():
            summary[panel] = {a: defaultdict(int) for a in active}
            pending = []
            solved = set()
            for j, seed in enumerate(seeds):
                s = snapshot(panel, seed)
                trace = sc.build_online_episode_trace(s)
                base = sc.render_prompt(s, episode_trace=trace)
                start = j % len(active)
                arms = active[start:] + active[:start]
                batch = []
                for arm in arms:
                    messages = play.render(base, arm)
                    batch.extend((f"{arm}-{seed}-{i}", messages) for i in range(branch.SIBLINGS))
                replies, tokens, texts, sizes, elapsed = generate(worker, batch)
                report["root_calls"] += len(batch)
                report["generation_sec"] += elapsed
                for idx, arm in enumerate(arms):
                    offset = idx * branch.SIBLINGS
                    answers = replies[offset : offset + branch.SIBLINGS]
                    rows = []
                    for i, reply in enumerate(answers):
                        b = previous.evaluate(s, "json", reply)
                        if not b["parsed"]:
                            b["contract_issues"] = ac.json_issues(reply)
                        observe(arm, b, seed, "root", i)
                        rows.append({"branch": i, "raw": reply, "output_tokens": tokens[offset + i], **b})
                    m = metrics(rows)
                    totals = summary[panel][arm]
                    for key, value in m.items():
                        totals[key] += value
                    totals["states"] += 1
                    totals["input_tokens"] += sizes[offset] * len(rows)
                    totals["output_tokens"] += sum(b["output_tokens"] for b in rows)
                    totals["solved_with_children"] += m["solved"]
                    if m["solved"]:
                        solved.add((arm, seed))
                    record = {
                        "panel": panel,
                        "seed": seed,
                        "split": s.split,
                        "variant": s.variant_id,
                        "arm": arm,
                        "trace_digest": trace.digest,
                        "rendered_prompt": texts[offset],
                        "prompt_sha256": hashlib.sha256(texts[offset].encode()).hexdigest(),
                        "input_tokens": sizes[offset],
                        "branches": rows,
                        "metrics": m,
                    }
                    roots.write(json.dumps(record, ensure_ascii=False) + "\n")
                    pending.extend((seed, arm, c) for c in children(s, arm, answers))
                checkpoint(roots)

            report["paired_vs_v10"][panel] = {"first": paired_changes(solved, active)}
            for start in range(0, len(pending), 20):
                wave = pending[start : start + 20]
                batch = [(f"{arm}-{seed}-{c['parent_branch']}-child", c["messages"]) for seed, arm, c in wave]
                replies, tokens, texts, sizes, elapsed = generate(worker, batch)
                report["child_calls"] += len(batch)
                report["generation_sec"] += elapsed
                for i, (seed, arm, child) in enumerate(wave):
                    b = complete(child, replies[i])
                    observe(arm, b, seed, "child", child["parent_branch"])
                    totals = summary[panel][arm]
                    totals["child_calls"] += 1
                    totals["child_legal"] += b["legal"]
                    totals["child_parsed"] += b["parsed"]
                    totals["child_input_tokens"] += sizes[i]
                    totals["child_output_tokens"] += tokens[i]
                    totals["child_" + b["reason"]] += 1
                    if b["terminal"] is True and (arm, seed) not in solved:
                        totals["solved_with_children"] += 1
                        solved.add((arm, seed))
                    extra.write(
                        json.dumps(
                            {
                                "panel": panel,
                                "seed": seed,
                                "arm": arm,
                                **{k: v for k, v in child.items() if k not in ("step", "messages")},
                                "rendered_prompt": texts[i],
                                "prompt_sha256": hashlib.sha256(texts[i].encode()).hexdigest(),
                                "input_tokens": sizes[i],
                                "output_tokens": tokens[i],
                                "outcome": b,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                checkpoint(extra)
            report["paired_vs_v10"][panel]["with_children"] = paired_changes(solved, active)
            checkpoint(extra)
    if report["root_calls"] != spec["root_calls"] or report["root_calls"] + report["child_calls"] > spec["max_calls"]:
        raise SchemaError("Unexpected study call count")
    report["complete"] = True
    atomic_write_json(out / "progress.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--core", action="store_true", help="Fresh four-arm study excluding the alternate guide order")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--max-spend-usd", type=float, default=0)
    p.add_argument("--remaining-usd", type=float, default=0)
    args = p.parse_args()
    spec = plan(core=args.core)
    for panel, seeds in PANELS.items():
        for seed in seeds:
            base = sc.render_prompt(snapshot(panel, seed))
            for arm in spec["arms"]:
                play.render(base, arm)
    if not args.execute:
        emit_final_json(spec)
        return 0
    qm.check_budget("t5c", "modal", args.max_spend_usd, args.remaining_usd)
    if not args.out_dir:
        raise SchemaError("Fresh play study directory required")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.out_dir / "plan.json", spec)
    report = run(args.out_dir, qm.QwenTransport(), core=args.core)
    atomic_write_json(args.out_dir / "comparison.json", {**spec, **report})
    emit_final_json({**spec, **report})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
