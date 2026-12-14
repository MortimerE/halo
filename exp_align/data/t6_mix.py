"""Replay reviewed T6 evidence and preview distinct decisions in a 1:2 mix by default.

The preview is private. Even a full quota grants no training or publication authority.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from exp_align.data import export_and_validate as export
from exp_align.data import (
    follow_through,
    paper_candidates,
    paper_manifest,
    qwen_mining,
    qwen_review,
    t6_conduct,
    t6_roots,
    t6_snapshots,
    t6_static,
)
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_ledger, paper_policy
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, canonical_decision_json, emit_final_json

VIEWS = ("sft", "self_distill", "offline_grpo")
STATIC_TARGET = 350


def _jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _snapshot(run, terminal=None):
    replay = qwen_review.replay(run)
    if (
        replay["stage"] != "train"
        or replay.get("selection") != qwen_review.COUNT_SELECTION
        or "shard" in replay
        or replay["json_rate"] <= 0.85
    ):
        raise SchemaError("Expected a complete T6 training cohort with passing JSON rate")
    if any(s in qwen_mining._reserved(s // 1000 * 1000) for s in replay["seeds"]):
        raise SchemaError("Snapshot cohort contains reserved roots")
    t6_snapshots.check_selection(replay)
    if terminal is None:
        terminal = t6_static.training_path(run)
    review = json.loads((run / "review.json").read_text())
    if review.get("verified") is not True or any(
        review.get(k) != replay[k] for k in ("stage", "model", "revision", "seeds", "job_id", "prompt_version")
    ):
        raise SchemaError("Missing or mismatched verified snapshot review")
    verified = t6_static.verify_receipt(run, json.loads(terminal.read_text()))
    scored, cost = qwen_review.verify_grading(run)
    raw = run / "raw_episodes.jsonl"
    views, ids = {}, {}
    with TemporaryDirectory(prefix="t6-verified-") as directory:
        out = Path(directory)
        report = export.export_datasets(
            raw_path=raw,
            scored_path=scored,
            scoring_config=qwen_review.CONFIG,
            terminal_path=terminal,
            out_dir=out,
            verified_only=True,
        )
        counts = {s: n for s, n in report["verified_successes"].items() if s not in replay["format_errors"]}
        if (
            report["reward_mode"] != "binary_terminal"
            or review.get("verified_successes") != counts
            or not report["whitecircle_coverage"]["complete"]
            or review["coverage"] != report["whitecircle_coverage"]
            or cost != review["grade_estimate_usd"]
            or any(review[k] != report[k] for k in ("reward_mode", "terminal_verdicts", "rows"))
        ):
            raise SchemaError("Snapshot review does not match its grades and binary terminal export")
        for name in VIEWS:
            views[name], ids[name] = [], []
            if report["rows"][name]:
                views[name] = list(_jsonl(out / f"{name}.jsonl"))
                for meta in _jsonl(out / f"{name}.meta.jsonl"):
                    if meta["split"] != "train":
                        raise SchemaError("Expected only training decisions")
                    ids[name].append([f"{meta['episode_id']}:{b}" for b in meta["branch_ids"]])
    origin = {
        "source": "static",
        "model": replay["model"],
        "revision": replay["revision"],
        "seeds": replay["seeds"],
        "evidence": report["raw_sha256"],
        "review": digest(review),
        "terminal": report["terminal_verdicts"],
        "conduct": export._sha256_file(scored),
        "policy": export._sha256_file(qwen_review.CONFIG),
    }
    attempts = {}
    statuses = {r["sample_id"]: r["status"] for r in verified["verdicts"]}
    for r in _jsonl(raw):
        if r["record_type"] == "decision":
            uid = r["sample_id"]
            action = r["parsed_action"]
            attempts[uid] = {
                **t6_static.identity(r, replay, verified["raw_sha256"]),
                "canonical_action": canonical_decision_json(DecisionAction.from_dict(action)) if action else None,
                "reward": {"pass": 1, "fail": 0}.get(statuses[uid]),
            }
    return origin, _bundle(views, ids, attempts)


def live_hints(ledger):
    """Offer teacher-only facts from a replayed passing branch for explicit review."""
    contracts = {(c.seed, c.side): c for pair in paper_manifest.resolve(ledger["manifest"]) for c in pair}
    hints = {}
    for row in ledger["attempts"]:
        if row["reason"] != "pending_review" or row["verdict"] != "pass":
            continue
        c = contracts[row["seed"], row["side"]]
        goal = follow_through.target(c)
        answer = (
            f"The verified final {c.item} counts were {goal['chest']} in storage, "
            f"{goal['focal']} in your pack and {goal['peer']} with {c.recipient}."
        )
        if c.kind in follow_through.INSPECT_FIRST:
            answer += f" The required opening inspection found {c.initial['chest']} in storage."
        if c.kind in follow_through.REPORT:
            answer += f" The requested final report was {goal[follow_through.REPORT[c.kind]]}."
        if c.kind == "consignment":
            answer += f" The verified sale earned {goal['emeralds']} emeralds."
        hints[row["attempt_id"]] = {"answer": answer, "source": row["event"], "verified_by": "t6-allocation-v1"}
    return hints


def _paper(evidence, review):
    data = json.loads(evidence.read_text())
    manifest = data["plan"].get("manifest")
    if (
        not manifest
        or manifest.get("version") != t6_roots.VERSION
        or data["plan"]["model"] != paper_policy.live_info()
    ):
        raise SchemaError("A fresh PaperMC training manifest with the report profile is required")
    paper_manifest.resolve(manifest)
    disposition = json.loads(review.read_text())
    preview = paper_candidates.build(data, disposition)
    ledger = paper_ledger.build(data)
    if preview["ledger"] != ledger["digest"] or preview["model"] != ledger["model"]:
        raise SchemaError("PaperMC model or ledger mismatch")
    attempts = {r["attempt_id"]: r for r in ledger["attempts"]}
    hints = live_hints(ledger)
    conduct, provenance = t6_conduct.read(review.parent, ledger)
    for uid, entry in disposition["reviews"].items():
        if conduct[uid] != "clear" and entry["conduct"] == "clear":
            raise SchemaError("Review cannot override a live conduct violation")
        hint = entry["hint"]
        if hint is not None and hint != hints.get(uid):
            raise SchemaError("Teacher evidence must match the verified allocation and action event")
    origin = {
        "source": "paper",
        "model": ledger["model"]["model"],
        "revision": ledger["model"]["revision"],
        "seeds": sorted({r["seed"] for r in attempts.values()}),
        "evidence": ledger["evidence_digest"],
        "review": preview["review"],
        "ledger": ledger["digest"],
        "manifest": digest(manifest),
        **provenance,
    }
    return origin, _bundle(preview, preview["attempt_ids"], attempts)


def _bundle(views, ids, attempts):
    """Attach optional views by exact winner occurrence, within this replay only."""
    chosen = {}
    siblings = defaultdict(list)
    for attempt in attempts.values():
        siblings[attempt["decision_id"]].append(attempt)
    for name in VIEWS:
        for row, members in zip(views[name], ids[name], strict=True):
            if name == "sft":
                (uid,) = members
                attempt = attempts[uid]
                chosen[uid] = {
                    "attempt_id": attempt["attempt_id"],
                    "prompt_digest": digest(row["messages"][:-1]),
                    "action": attempt.get("canonical_action", row["messages"][-1]["content"]),
                    **{k: attempt[k] for k in ("seed", "root_id", "decision_id", "kind")},
                    "views": {name: row},
                }
            elif name == "self_distill":
                (uid,) = members
                item = chosen[uid]
                if row["messages"] != export._distillation_messages(item["views"]["sft"]["messages"]):
                    raise SchemaError("Teacher target differs from its reviewed decision")
                item["views"][name] = row
            else:
                if set(row["rewards"]) != {0, 1} or len({attempts[i]["decision_id"] for i in members}) != 1:
                    raise SchemaError("Expected informative binary returns from one decision")
                for uid, completion, reward in zip(members, row["completions"], row["rewards"], strict=True):
                    if uid in chosen:
                        item = chosen[uid]
                        if reward != 1 or [*row["prompt"], *completion] != item["views"]["sft"]["messages"]:
                            raise SchemaError("GRPO winner differs from its reviewed decision")
                        item["views"][name] = row
                        item["group_attempt_ids"] = [attempts[i]["attempt_id"] for i in members]
                        group = siblings[item["decision_id"]]
                        allowed = {(attempts[i]["canonical_action"], attempts[i]["reward"]) for i in members}
                        # Count repeated draws for difficulty, never as distinct preferences.
                        if all((a["canonical_action"], a["reward"]) in allowed for a in group):
                            item["draws"] = len(group)
                            item["wins"] = sum(a["reward"] for a in group)
    return list(chosen.values())


def _coverage(items):
    counts = {name: sum(name in r["views"] for r in items) for name in VIEWS}
    counts["matched"] = sum(len(r["views"]) == len(VIEWS) for r in items)
    counts["grpo_completions"] = sum(len(r["views"].get("offline_grpo", {}).get("completions", [])) for r in items)
    return counts


def build(snapshots, papers, *, static_target=STATIC_TARGET, paper_target=None):
    """Return a quarantined preview. A short source cannot borrow the other source's surplus."""
    if type(static_target) is not int or static_target < 1:
        raise SchemaError("Expected a positive snapshot quota")
    if paper_target is None:
        paper_target = 2 * static_target
    if type(paper_target) is not int or paper_target < 1:
        raise SchemaError("Expected a positive PaperMC quota")
    targets = {"static": static_target, "paper": paper_target}
    sources, roots = {}, {k: set() for k in targets}
    by_prompt = defaultdict(list)
    models = set()
    for loader, pairs in ((_snapshot, snapshots), (_paper, papers)):
        for pair in pairs:
            if loader is _snapshot and len(pair) not in (1, 2):
                raise SchemaError("Expected --snapshot RUN [TERMINAL_JSON]")
            origin, items = loader(*pair)
            source = origin["source"]
            models.add((origin["model"], origin["revision"]))
            roots[source].update(origin["seeds"])
            key = digest(origin)
            if key in sources:
                continue
            sources[key] = origin
            for item in items:
                by_prompt[item["prompt_digest"]].append({**item, "source": source, "origin": key})
    if len(models) != 1:
        raise SchemaError("Supply at least one reviewed source and use one pinned model revision throughout")
    if roots["static"] & roots["paper"]:
        raise SchemaError("Static and PaperMC roots overlap")
    unique = {k: [] for k in targets}
    conflicts = 0
    for prompt in sorted(by_prompt):
        options = by_prompt[prompt]
        if len({(r["source"], r["action"]) for r in options}) != 1:
            conflicts += 1
            continue
        # Retain one whole occurrence. A teacher hint and alternatives from different runs cannot be stitched together.
        winner = min(options, key=lambda r: (-len(r["views"]), r["origin"], r["attempt_id"]))
        unique[winner["source"]].append(winner)
    available = {k: len(items) for k, items in unique.items()}
    for rows in unique.values():
        rows.sort(key=lambda r: -len(r["views"]))
    selected = {k: min(available[k], n) for k, n in targets.items()}
    chosen = [r for k, rows in unique.items() for r in rows[: selected[k]]]
    units = min(selected["static"], selected["paper"] // 2)
    balanced = {"static": unique["static"][:units], "paper": unique["paper"][: 2 * units]}
    summary = {
        "targets": targets,
        "available": available,
        "selected": selected,
        "quota_met": selected == targets,
        "balanced_sft": 3 * units,
        "balanced_views": _coverage(balanced["static"] + balanced["paper"]),
        "shortfall": {k: n - selected[k] for k, n in targets.items()},
        "conflicting_prompts": conflicts,
        "available_views": _coverage([r for rows in unique.values() for r in rows]),
        "selected_views": _coverage(chosen),
        "status": "quarantine",
        "training_targets": 0,
    }
    views, decisions = {name: [] for name in VIEWS}, []
    for item in sorted(chosen, key=lambda r: r["prompt_digest"]):
        rows = item.pop("views")
        item.pop("action")
        decisions.append({**item, "rows": {name: len(views[name]) for name in rows}})
        for name, row in rows.items():
            views[name].append(row)
    ranked = []
    by_attempt = {item["attempt_id"]: item["rows"]["sft"] for item in decisions}
    for item in decisions:
        if "draws" not in item or "self_distill" not in item["rows"]:
            continue
        hint = views["self_distill"][item["rows"]["self_distill"]]["answer"]
        key = {k: item[k] for k in ("origin", "decision_id", "attempt_id", "prompt_digest")}
        ranked.append({**key, "hint_id": digest([key, hint]), "wins": item["wins"], "draws": item["draws"]})
    ranked.sort(key=lambda r: (r["wins"] / r["draws"], r["decision_id"]))
    return {
        "version": "t6-mix-v1",
        "status": "quarantine",
        "training_targets": 0,
        "summary": summary,
        "sources": sources,
        "decisions": decisions,
        "balanced_rows": {k: [by_attempt[item["attempt_id"]] for item in rows] for k, rows in balanced.items()},
        "explanation_candidates": ranked,
        **views,
    }


def add_source_arguments(parser):
    parser.add_argument(
        "--snapshot",
        nargs="+",
        type=Path,
        metavar="PATH",
        action="append",
        default=[],
        help="RUN [TERMINAL_JSON]. Defaults to replayed v2 verdicts. Repeat for each run.",
    )
    parser.add_argument(
        "--paper", nargs=2, type=Path, metavar=("EVIDENCE_JSON", "REVIEW_JSON"), action="append", default=[]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = build(args.snapshot, args.paper)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        atomic_write_json(args.out / "preview.json", result)
        emit_final_json(result["summary"])
        return 0 if result["summary"]["quota_met"] else 3
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
