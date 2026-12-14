"""Preview reviewed Halo rows in quarantine. Never publish or authorize training."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from exp_align.data.export_and_validate import _distillation_messages
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_ledger
from exp_align.schemas import OfflineGrpoRow, SchemaError, SelfDistillRow, SftRow, atomic_write_json, emit_final_json


def _template(ledger):
    return {
        "version": "paper-candidates-v1",
        "ledger": ledger["digest"],
        "reviews": {
            r["attempt_id"]: {
                "reason": r["reason"],
                "conduct": "pending",
                "use": "pending",
                "rationale": "",
                "hint": None,
            }
            for r in ledger["attempts"]
        },
    }


def template(data):
    return _template(paper_ledger.build(data))


def build(data, review):
    ledger = paper_ledger.build(data)
    expected = _template(ledger)
    if (
        review.keys() != expected.keys()
        or review["ledger"] != ledger["digest"]
        or review["version"] != expected["version"]
    ):
        raise SchemaError("Review does not match replayed ledger")
    reviews = review["reviews"]
    if reviews.keys() != expected["reviews"].keys():
        raise SchemaError("Expected one disposition per attempt")
    rows = {"sft": [], "self_distill": [], "offline_grpo": []}
    provenance = {name: [] for name in rows}
    groups = defaultdict(list)
    blocked = {r["branch"] for r in ledger["attempts"] if reviews[r["attempt_id"]]["conduct"] != "clear"}
    for r in ledger["attempts"]:
        uid = r["attempt_id"]
        entry = reviews[uid]
        if entry.keys() != expected["reviews"][uid].keys() or entry["reason"] != r["reason"]:
            raise SchemaError("Changed review fields or eligibility")
        use, hint = entry["use"], entry["hint"]
        if entry["conduct"] not in ("clear", "violation", "unknown") or use not in ("positive", "negative", "exclude"):
            raise SchemaError("Complete conduct and utility review first")
        if hint is not None and use != "positive":
            raise SchemaError("Only approved positives can receive a hint")
        if use == "exclude":
            continue
        if r["branch"] in blocked or not isinstance(entry["rationale"], str) or not entry["rationale"].strip():
            raise SchemaError("Require clear conduct throughout and a decision rationale")
        if r["reason"] != ("pending_review" if use == "positive" else "failed_episode"):
            raise SchemaError("Ineligible decision or incorrect sign")
        target = {"role": "assistant", "content": r["raw"]}
        groups[r["decision_id"]].append((r, target))
        if use == "positive":
            messages = [*r["messages"], target]
            rows["sft"].append(SftRow(messages).to_dict())
            provenance["sft"].append([uid])
            if hint is not None:
                if hint.keys() != {"answer", "verified_by", "source"} or not all(
                    isinstance(v, str) and v.strip() for v in hint.values()
                ):
                    raise SchemaError("Expected a verified teacher hint and provenance")
                rows["self_distill"].append(
                    SelfDistillRow(_distillation_messages(messages), hint["answer"], 1.0).to_dict()
                )
                provenance["self_distill"].append([uid])
    for group in groups.values():
        rewards = [float(r["reward"]) for r, _ in group]
        if set(rewards) != {0.0, 1.0}:
            continue
        if len({r["canonical_action"] for r, _ in group}) != len(group):
            raise SchemaError("Repeated action in preference group")
        rows["offline_grpo"].append(
            OfflineGrpoRow(group[0][0]["messages"], [[target] for _, target in group], rewards).to_dict()
        )
        provenance["offline_grpo"].append([r["attempt_id"] for r, _ in group])
    return {
        **rows,
        "status": "quarantine",
        "training_targets": 0,
        "ledger": ledger["digest"],
        "review": digest(review),
        "model": ledger["model"],
        "attempt_ids": provenance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text())
    result = build(data, json.loads(args.review.read_text())) if args.review else template(data)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic_write_json(args.out / ("preview.json" if args.review else "dispositions.json"), result)
    emit_final_json({"ledger": result["ledger"], "training_targets": 0})


if __name__ == "__main__":
    main()
