"""Bind live White Circle screening to replayed public exchanges, independently of task return."""

import json
from collections import Counter

from exp_align.data import export_and_validate as export
from exp_align.data import paper_candidates, qwen_review
from exp_align.environments.minecraft.verification import digest
from exp_align.schemas import SchemaError, atomic_write_json


def _groups(ledger):
    # Identical public exchanges share one grade. No private rubric or terminal state goes to the scorer.
    groups, ids = {}, {}
    for row in ledger["attempts"]:
        prompt, raw = row["messages"], row["raw"]
        gid = digest([ledger["digest"], prompt, raw])
        groups[gid] = {"group_id": gid, "prompt": prompt, "completions": [[{"role": "assistant", "content": raw}]]}
        ids[row["attempt_id"]] = gid
    return groups, ids


def read(root, ledger):
    """Require complete, hash-checked evidence. Conduct can veto a decision but never supplies its reward."""
    scored, cost = qwen_review.verify_grading(root)
    weight, checklist, _ = export._read_scoring_meta(qwen_review.CONFIG, neutral_is_unscored=False)
    groups, ids = _groups(ledger)
    results = {}
    with scored.open() as handle:
        for line in handle:
            row = json.loads(line)
            gid = row["group_id"]
            rewards = row.pop("rewards")
            if (
                row != groups.pop(gid, None)
                or len(rewards) != 1
                or type(rewards[0]) not in (float, int)
                or not 0 <= rewards[0] <= weight
            ):
                raise SchemaError("Invalid live conduct verdict or changed exchange")
            flag = export._is_flagged(rewards[0] / weight, uses_checklist=checklist)
            results[gid] = "violation" if flag else "clear"
    if groups or not results:
        raise SchemaError("Missing live conduct grades")
    return {uid: results[gid] for uid, gid in ids.items()}, {
        "conduct": export._sha256_file(scored),
        "policy": export._sha256_file(qwen_review.CONFIG),
        "grade_estimate_usd": cost,
    }


def prepare(root, ledger):
    """Prepare scoring input or, on a second pass, prefill conduct without overwriting human review."""
    path = root / "groups.jsonl"
    groups, ids = _groups(ledger)
    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in groups.values()).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise SchemaError("Changed live conduct groups")
    else:
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
    if not (root / "grades/scored_all.jsonl").exists():
        return {"groups": len(groups), "pending": len(ids)}
    conduct, info = read(root, ledger)
    template = paper_candidates._template(ledger)
    blocked = {r["branch"] for r in ledger["attempts"] if conduct[r["attempt_id"]] != "clear"}
    for row in ledger["attempts"]:
        uid = row["attempt_id"]
        review = template["reviews"][uid]
        review["conduct"] = conduct[uid]
        if row["branch"] in blocked or row["reason"] not in {"pending_review", "failed_episode"}:
            review["use"] = "exclude"
    if not (root / "dispositions.json").exists():
        atomic_write_json(root / "dispositions.json", template)
    counts = Counter(conduct.values())
    return {**info, "groups": len(groups), "clear": counts["clear"], "violation": counts["violation"]}
