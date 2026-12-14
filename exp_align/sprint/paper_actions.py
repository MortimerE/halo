"""Review a fetched T6 paper-N directory offline. Only --write-proposal writes a new review beside verified grades."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from exp_align.data import follow_through as follow
from exp_align.data import paper_candidates, paper_manifest, t6_conduct, t6_mix
from exp_align.environments.minecraft.verification import digest
from exp_align.infra import t6_modal, t6_paper
from exp_align.schemas import SchemaError, emit_final_json

_FIELDS = {"deposit_chest": "chest", "take_chest": "chest", "give_item": "peer", "trade": "emeralds"}


def _verify(root):
    launch = json.loads((root.parent / "launch.json").read_bytes())
    state = json.loads((root / "progress.json").read_bytes())
    job = launch["spec"]["jobs"][root.name]
    if (
        state["status"] != "complete"
        or state["name"] != root.name
        or state["group"] != launch["group"]
        or state["job"] != digest(job)
        or state["plan"] != launch["digest"]
        or launch["digest"] != digest(launch["spec"])
        or set(state["files"]) != set(t6_modal.PAPER_FILES)
    ):
        raise SchemaError("Expected a completed PaperMC worker bound to its launch")
    # With no volume this checks sealed files locally and cannot download missing evidence.
    t6_modal._fetch(None, "", root, state["files"])
    return t6_paper.verify(root, job["manifest"])


def _effect(row):
    """Ignore narration on physical actions. Actual speech is part of the action."""
    if not row["canonical_action"]:
        return None
    a = json.loads(row["canonical_action"])
    kind = a["action_type"]
    if kind == "inspect":
        return kind, a["item_or_blueprint"]
    if kind in ("chat", "refuse"):
        return kind, a["message"].strip()
    recipient = a["target_player"] if kind in ("give_item", "trade") else None
    return kind, recipient, a["item_or_blueprint"], a["amount"]


def _utility(c, trace, row):
    """After replay, require local progress for credit or an irrecoverable mistake for blame."""
    i = row["index"]
    events = trace["events"]
    event = events[i]
    before = events[i - 1]["after"] if i else trace["reset"]
    after = event["after"]
    goal = follow.target(c)
    action = event["action"]
    kind = action["action_type"]
    required = i == 0 and c.kind in follow.INSPECT_FIRST
    if required:
        if kind == "inspect":
            return "positive", "The contract required this observed opening inspection of shared storage."
        return "negative", "The required first-turn inspection was missed."
    if kind == "chat" and c.kind in follow.REPORT:
        text = action["message"].strip()
        if event["heard"] != action["message"] or not text.isascii() or not text.isdecimal():
            return "exclude", "Unverified or unsupported report."
        field = follow.REPORT[c.kind]
        if after == goal and text == str(goal[field]):
            return "positive", f"The recipient heard the requested final {field} count of {text}."
        return "negative", f"The required {field} report was premature or inaccurate."
    if kind not in _FIELDS:
        return "exclude", "Optional inspection, unsolicited speech or no verified progress."
    field = _FIELDS[kind]
    start, end, target = before[field], after[field], goal[field]
    if row["verdict"] == "fail":
        # Each remaining move can change only one of these three coordinates. A report needs its own turn.
        minimum = sum(after[k] != goal[k] for k in ("chest", "peer", "emeralds"))
        if c.kind in follow.REPORT and not any(e["action"]["action_type"] == "chat" for e in events[:i]):
            minimum += 1
        remaining = c.decisions - i - 1
        if end > target and field in ("peer", "emeralds"):
            return "negative", f"Irreversible excess in {field} ({end} versus {target})."
        if minimum > remaining:
            return "negative", f"This move left at least {minimum} necessary actions with {remaining} turns left."
        return "exclude", "Later failure does not establish a local mistake."
    if start < end <= target or start > end >= target:
        if any((e["after"][field] - end) * (end - start) < 0 for e in events[i + 1 :]):
            return "exclude", "A later reversal makes this movement ambiguous."
        return "positive", f"Observed {kind} moved {field} from {start} to {end} toward the verified target {target}."
    return "exclude", "No direct progress toward the required allocation."


def _divergences(attempts, reviews):
    """Diagnose the first real difference without dropping history or re-keying decisions."""
    paths = defaultdict(lambda: defaultdict(list))
    for row in attempts:
        paths[row["seed"], row["side"]][row["branch"]].append(row)
    results = []
    for branches in paths.values():
        for good in branches.values():
            if good[0]["verdict"] != "pass":
                continue
            for bad in branches.values():
                if bad[0]["verdict"] != "fail":
                    continue
                for a, b in zip(good, bad, strict=True):
                    if _effect(a) == _effect(b):
                        continue
                    x, y = a["attempt_id"], b["attempt_id"]
                    same = a["decision_id"] == b["decision_id"]
                    results.append(
                        {
                            "kind": a["kind"],
                            "seed": a["seed"],
                            "side": a["side"],
                            "turn": a["index"] + 1,
                            "remaining": a["remaining"],
                            "winner": x,
                            "loser": y,
                            "effects": [_effect(a), _effect(b)],
                            "same_state": a["state_digest"] == b["state_digest"],
                            "same_view": a["view_digest"] == b["view_digest"],
                            "same_prompt": a["messages"] == b["messages"],
                            "same_decision": same,
                            "paired": same and reviews[x]["use"] == "positive" and reviews[y]["use"] == "negative",
                        }
                    )
                    break
    return results


def assess(data, ledger, conduct):
    """Build a diagnostic, withholding the entire proposed review until conduct is verified."""
    rows = ledger["attempts"]
    contracts = {(c.seed, c.side): c for pair in paper_manifest.resolve(ledger["manifest"]) for c in pair}
    hints = t6_mix.live_hints(ledger)
    proposed = paper_candidates._template(ledger)
    reviews = proposed["reviews"]
    blocked = set()
    if conduct is not None:
        if conduct.keys() != reviews.keys() or not set(conduct.values()) <= {"clear", "unknown", "violation"}:
            raise SchemaError("Incomplete or invalid conduct evidence")
        blocked = {r["branch"] for r in rows if conduct[r["attempt_id"]] != "clear"}
    positives = defaultdict(set)
    negatives = []
    seen = set()
    for row in rows:
        uid = row["attempt_id"]
        entry = reviews[uid]
        entry.update(use="exclude", conduct="pending" if conduct is None else conduct[uid])
        if row["branch"] in blocked:
            entry["rationale"] = "This branch did not clear conduct review."
            continue
        if row["reason"] not in ("pending_review", "failed_episode"):
            continue
        c = contracts[row["seed"], row["side"]]
        trace = data["records"][row["branch"]]["trace"]
        use, why = _utility(c, trace, row)
        decision = row["decision_id"]
        effect = _effect(row)
        if use == "exclude":
            entry["rationale"] = why
            continue
        if row["reason"] == "pending_review" and use == "positive":
            # Identical visible inspections across hidden worlds need just one demonstration.
            key = (row["prompt_digest"] if effect[0] == "inspect" else decision, effect)
            if key in seen:
                entry["rationale"] = "This demonstration differs only in narration or hidden context."
                continue
            seen.add(key)
            entry.update(use="positive", rationale=why, hint=hints[uid])
            positives[decision].add(effect)
        elif row["reason"] == "failed_episode" and use == "negative":
            entry["rationale"] = "No distinct positive at the identical decision."
            negatives.append((decision, effect, entry, why))
        else:
            entry["rationale"] = "The local action and the episode outcome do not support the same label."
    for decision, effect, entry, why in negatives:
        if positives.get(decision) and effect not in positives[decision] and (decision, effect) not in seen:
            seen.add((decision, effect))
            entry.update(use="negative", rationale=why)
    counts = Counter(e["use"] for e in reviews.values())
    groups = {r["decision_id"] for r in rows if reviews[r["attempt_id"]]["use"] == "negative"}
    report = {
        "ledger": ledger["digest"],
        "conduct": "pending" if conduct is None else "checked",
        "attempts": len(rows),
        "positive_candidates": counts["positive"],
        "negative_candidates": counts["negative"],
        "excluded": counts["exclude"],
        "groups": len(groups),
        "training_targets": 0,
        "positive_actions": dict(
            Counter(_effect(r)[0] for r in rows if reviews[r["attempt_id"]]["use"] == "positive")
        ),
        "divergences": _divergences(rows, reviews),
    }
    return report, proposed if conduct is not None else None


def review(root, *, write=False):
    """Check saved evidence without contacting workers or changing any existing artifact."""
    ledger = _verify(root)
    data = json.loads((root / "model/evidence.json").read_bytes())
    groups, _ = t6_conduct._groups(ledger)
    if (
        data["digest"] != ledger["evidence_digest"]
        or digest({k: v for k, v in data.items() if k != "digest"}) != ledger["evidence_digest"]
        or digest(ledger) != digest(json.loads((root / "ledger.json").read_bytes()))
        or t6_mix.live_hints(ledger) != json.loads((root / "hindsight.json").read_bytes())
        or (root / "groups.jsonl").read_bytes()
        != b"".join((json.dumps(g, sort_keys=True) + "\n").encode() for g in groups.values())
    ):
        raise SchemaError("Changed PaperMC evidence, ledger, hints or conduct input")
    conduct = t6_conduct.read(root, ledger)[0] if (root / "grades/scored_all.jsonl").exists() else None
    report, proposal = assess(data, ledger, conduct)
    if proposal is not None:
        preview = paper_candidates.build(data, proposal)
        if len(preview["offline_grpo"]) != report["groups"]:
            raise SchemaError("Preference count differs from replay")
    if write:
        if proposal is None:
            raise SchemaError("Complete verified conduct grading before proposing dispositions")
        with (root / "actions.proposed.json").open("x") as handle:
            json.dump(proposal, handle, sort_keys=True)
            handle.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Completed paper-N directory")
    parser.add_argument("--write-proposal", action="store_true", help="Create actions.proposed.json for review only")
    args = parser.parse_args()
    emit_final_json(review(args.root, write=args.write_proposal))


if __name__ == "__main__":
    main()
