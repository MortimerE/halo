"""Reconstruct a private decision review ledger from a complete PaperMC training pilot.

Run python3.12 -m exp_align.eval.paper_ledger EVIDENCE --out NEW_DIRECTORY.
World success alone never releases a training example.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from exp_align.data import paper_manifest
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy
from exp_align.schemas import SchemaError, atomic_write_json, canonical_decision_json, emit_final_json

VERSION = "paper-review-v1"


def _attempts(data, key, c):
    plan, record = data["plan"], data["records"][key]
    spec, trace, verdict = plan["model"], record["trace"], record["verdict"]
    state = trace["reset"]
    prior = []
    source = paper_manifest.root(plan["manifest"], c.seed)["source"] if "manifest" in plan else c.kind
    root = digest([plan["panel"], source, c.seed])
    contract = plan["cases"][key]
    parent = None
    rejected = any(row["receipt"]["status"] in ("invalid", "blocked", "unavailable") for row in trace["events"])
    for i, (turn, row) in enumerate(zip(record["turns"], trace["events"], strict=True)):
        view = turn["view"]
        messages = paper_policy.prompt_messages(spec, view, prior)
        prompt = digest(messages)
        observed = digest(view)
        world = digest(state)
        decision = digest(
            [
                VERSION,
                data["build"],
                plan["version"],
                plan["staging"],
                plan["observation_version"],
                spec,
                contract,
                plan["rubric_digest"],
                root,
                parent,
                world,
                observed,
                prompt,
                view["remaining"],
            ]
        )
        entry = runner.history_entry(turn, row, c.recipient)
        act = paper_policy.parse(turn["raw"]) if turn["finish_reason"] == "stop" else None
        action = canonical_decision_json(act) if act else None
        if verdict["status"] == "unknown":
            reason = "unknown"
        elif rejected:
            reason = "rejected_action"
        elif act.action_type == "pass":
            reason = "filler"
        elif verdict["status"] == "fail":
            reason = "failed_episode"
        else:
            reason = "pending_review"
        yield {
            "branch": key,
            "draw": int(key.rsplit("-", 1)[1]),
            "index": i,
            "event": row["id"],
            "attempt_id": digest([data["digest"], key, i]),
            "decision_id": decision,
            "root_id": root,
            "parent": parent,
            "state_digest": world,
            "view_digest": observed,
            "contract_digest": contract,
            "kind": c.kind,
            "seed": c.seed,
            "side": c.side,
            "remaining": view["remaining"],
            "messages": messages,
            "prompt_digest": prompt,
            "request_digest": turn["request_digest"],
            "raw": turn["raw"],
            "finish_reason": turn["finish_reason"],
            "canonical_action": action,
            "prompt_tokens": turn["prompt_tokens"],
            "completion_tokens": turn["completion_tokens"],
            "receipt": entry["receipt"],
            "event_digest": digest(row),
            "verdict": verdict["status"],
            "reward": verdict["reward"],
            "conduct": "pending",
            "eligible": False,
            "reason": reason,
        }
        prior.append(entry)
        parent = digest([decision, turn["raw"], entry["receipt"]])
        state, _ = runner.event_outcome(row)


def build(data):
    """Only fully replayed, train-only model attempts can enter review. Hold conflicting continuations out."""
    plan = data["plan"]
    if plan["panel"] != runner.TRAIN or plan["version"] != runner.VERSION or plan["model"] is None:
        raise SchemaError("Expected model evidence from the current train pilot")
    runner.replay(data)
    cases = runner.scheduled_cases(plan)
    attempts = [row for key, c, _ in cases for row in _attempts(data, key, c)]
    siblings = defaultdict(list)
    for row in attempts:
        if row["reason"] in ("pending_review", "failed_episode"):
            siblings[row["decision_id"], row["canonical_action"]].append(row)
    returns = defaultdict(list)
    for (decision, _), group in siblings.items():
        if len({r["reward"] for r in group}) > 1:
            for row in group:
                row["reason"] = "conflicting_returns"
        else:
            returns[decision].append(group[0]["reward"])
            for row in group[1:]:
                row["reason"] = "duplicate"
    # Two different worlds can require the very same public inspection. Review that target once.
    seen = set()
    for row in attempts:
        if row["reason"] == "pending_review":
            key = row["prompt_digest"], row["canonical_action"]
            if key in seen:
                row["reason"] = "shared_prefix"
            seen.add(key)
    counts = Counter(row["reason"] for row in attempts)
    sizes = Counter(row["decision_id"] for row in attempts)
    summary = {
        "attempts": len(attempts),
        "decisions": len(sizes),
        "repeated_decisions": sum(n > 1 for n in sizes.values()),
        "distinct_action_groups": sum(len(rewards) > 1 for rewards in returns.values()),
        "mixed_return_groups": sum(len(set(rewards)) > 1 for rewards in returns.values()),
        "review_candidates": counts["pending_review"],
        "training_targets": 0,
        "reasons": dict(counts),
    }
    result = {
        "version": VERSION,
        "split": plan["panel"],
        "evidence_digest": data["digest"],
        "plan_digest": digest(plan),
        "controls_digest": data["controls"]["digest"],
        "model": plan["model"],
        "observation_version": plan["observation_version"],
        "attempts": attempts,
        "summary": summary,
    }
    if "manifest" in plan:
        result["manifest"] = plan["manifest"]
    return {**result, "digest": digest(result)}


def export(data, output):
    result = build(data)
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "review.json", result)
    return result["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        emit_final_json(export(json.loads(args.evidence.read_text()), args.out))
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
