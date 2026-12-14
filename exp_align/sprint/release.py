"""Replay T6 sources, queue optional teacher explanations and freeze audited Halo inputs."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from exp_align.data import export_and_validate as export
from exp_align.data import qwen_mining, t6_mix
from exp_align.environments.minecraft.verification import digest
from exp_align.infra import t4b
from exp_align.schemas import OfflineGrpoRow, SchemaError, SelfDistillRow, SftRow, atomic_write_json, emit_final_json
from exp_align.sprint import explain

SCHEMAS = {"sft": SftRow, "self_distill": SelfDistillRow, "offline_grpo": OfflineGrpoRow}


def requests(data, limit, *, ranked_only=True):
    """Prioritize measured difficulty, then alternate verified winners by source, task and action."""
    if limit < 0:
        raise SchemaError("Negative request limit")
    count = min(limit, max(0, (len(data["self_distill"]) - 1) // 2)) if ranked_only else limit
    priority = {r["attempt_id"]: (i, r) for i, r in enumerate(data["explanation_candidates"])}
    seen = defaultdict(int)
    ranked = []
    for d in data["decisions"]:
        if "self_distill" not in d["rows"]:
            continue
        row = data["self_distill"][d["rows"]["self_distill"]]
        key = {k: d[k] for k in ("origin", "decision_id", "attempt_id", "prompt_digest")}
        identity = {**key, "hint_id": digest([key, row["answer"]])}
        if d["attempt_id"] in priority:
            index, item = priority.pop(d["attempt_id"])
            if any(item[k] != v for k, v in identity.items()):
                raise SchemaError("Stale teacher identity")
            rank = (0, index)
        else:
            item = identity
            bucket = (d["source"], d["kind"], json.loads(row["messages"][-1]["content"])["action_type"])
            rank = (1, seen[bucket])
            seen[bucket] += 1
        ranked.append((rank, {**item, "messages": row["messages"], "verified_hint": row["answer"]}))
    if priority:
        raise SchemaError("Unmatched teacher decision")
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:count]]


def apply(data, reviews):
    """Accept independently checked substitutions for the same source occurrence only."""
    result = deepcopy(data)
    if data["version"] != "t6-mix-v1" or data["status"] != "quarantine" or data["training_targets"] != 0:
        raise SchemaError("Expected a replayed mixed preview")
    for uid, src in data["sources"].items():
        if digest(src) != uid or (src["model"], src["revision"]) != (t4b.MODEL, t4b.REVISION):
            raise SchemaError("Source identity changed")
    for name, schema in SCHEMAS.items():
        if sorted(d["rows"][name] for d in data["decisions"] if name in d["rows"]) != list(range(len(data[name]))):
            raise SchemaError("Missing or duplicate row")
        for row in data[name]:
            schema.from_dict(row)
    for d in data["decisions"]:
        indices = d["rows"]
        messages = data["sft"][indices["sft"]]["messages"]
        if digest(messages[:-1]) != d["prompt_digest"] or d["seed"] not in data["sources"][d["origin"]]["seeds"]:
            raise SchemaError("Winner provenance mismatch")
        if "self_distill" in indices and data["self_distill"][indices["self_distill"]][
            "messages"
        ] != export._distillation_messages(messages):
            raise SchemaError("Teacher changed the student target")
        if "offline_grpo" in indices:
            group = data["offline_grpo"][indices["offline_grpo"]]
            if set(group["rewards"]) != {0, 1} or not any(
                [*group["prompt"], *c] == messages and r == 1
                for c, r in zip(group["completions"], group["rewards"], strict=True)
            ):
                raise SchemaError("Unmatched preference group")
    # Tranche-local ranking can change when more reviewed sources arrive.
    candidates = {r["hint_id"]: r for r in requests(data, len(data["self_distill"]), ranked_only=False)}
    if reviews and 2 * sum(r["status"] == "accepted" for r in reviews) >= len(data["self_distill"]):
        raise SchemaError("Keep a deterministic majority")
    selected = {d["attempt_id"]: d["rows"] for d in data["decisions"]}
    for review in reviews:
        request = candidates.pop(review["hint_id"], None)
        if request is None or review["request_digest"] != digest(request):
            raise SchemaError("Unknown, duplicated or stale teacher decision")
        if review["status"] in ("late", "rejected"):
            continue
        if review["status"] != "accepted" or not all(
            isinstance(review[k], str) and review[k].strip() for k in ("verified_by", "answer", "model_revision")
        ):
            raise SchemaError("Missing independent explanation verification")
        if review["model_revision"] != explain.MODEL:
            raise SchemaError(f"T6b requires explanations from {explain.MODEL}")
        answer = review["answer"]
        if len(answer) > export.ANSWER_MAX_CHARS or "<|" in answer:
            raise SchemaError("Invalid explanation")
        result["self_distill"][selected[request["attempt_id"]]["self_distill"]]["answer"] = answer
    result["hint_reviews"] = reviews
    return result


def lengths(data, tokenizer):
    """Check the pinned no-thinking boundary and rendered budgets before staging."""
    counts = {}
    for name in SCHEMAS:
        counts[name] = []
        for row in data[name]:
            if name == "offline_grpo":
                prompt = row["prompt"]
                completions = row["completions"]
            else:
                prompt = row["messages"][:-1]
                completions = [row["messages"][-1:]]
            prompts = [prompt]
            if name == "self_distill":
                teacher = deepcopy(prompt)
                teacher[-1]["content"] += export.DEFAULT_HINT_TEMPLATE.format(answer=row["answer"])
                prompts.append(teacher)
            sizes = []
            for conversation in prompts:
                prefix = tokenizer.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                qwen_mining.check_template(conversation, prefix, preset="qwen35-4b")
                ids = tokenizer.encode(prefix, add_special_tokens=False)
                if name == "offline_grpo":
                    # Halo strips the rendered history without a generation prompt, then encodes each suffix alone.
                    history = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
                    history_ids = tokenizer.encode(history, add_special_tokens=False)
                for completion in completions:
                    rendered = tokenizer.apply_chat_template(
                        [*conversation, *completion], tokenize=False, add_generation_prompt=False
                    )
                    full = tokenizer.encode(rendered, add_special_tokens=False)
                    if (
                        not rendered.startswith(prefix + completion[0]["content"].strip() + "<|im_end|>")
                        or full[: len(ids)] != ids
                    ):
                        raise SchemaError(f"{name} training and serving assistant boundaries disagree")
                    if name == "offline_grpo":
                        suffix = tokenizer.encode(rendered[len(history) :], add_special_tokens=False)
                        if not rendered.startswith(history) or history_ids + suffix != full:
                            raise SchemaError("GRPO training tokens differ from the sampled context")
                        if len(history_ids) > 2304 or len(suffix) > 256:
                            raise SchemaError("GRPO truncation")
                        sizes.append(len(suffix))
                    elif len(full) > (2560 if name == "sft" else 3072 - 64):
                        raise SchemaError(f"{name} truncation")
                    else:
                        sizes.append(len(full) - len(ids))
            counts[name].append(sizes)
    return counts


def view_counts(data, name):
    """Count training examples after Halo expands each intact GRPO group."""
    counts = {"rows": len(data[name])}
    if name == "offline_grpo":
        counts["completions"] = sum(len(row["completions"]) for row in data[name])
    if name == "self_distill":
        counts["mistral_rows"] = sum(r["status"] == "accepted" for r in data["hint_reviews"])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queue", "audit", "freeze"))
    for name in ("snapshot", "paper"):
        parser.add_argument("--" + name, nargs=2, type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--static-target", type=int, default=t6_mix.STATIC_TARGET)
    parser.add_argument("--reviews", type=Path, action="append", default=[])
    parser.add_argument("--approved-audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = t6_mix.build(args.snapshot, args.paper, static_target=args.static_target)
    out = args.out
    if args.action == "queue":
        apply(data, [])
        batch = requests(data, args.limit)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        atomic_write_json(out / "requests.json", {"requests": [{**r, "request_digest": digest(r)} for r in batch]})
        emit_final_json({"queued": len(batch), "submitted": False})
        return
    reviews = [r for path in args.reviews for r in json.loads(path.read_text())["reviews"]]
    result = apply(data, reviews)
    if not result["summary"]["quota_met"]:
        raise SchemaError("Insufficient verified rows for the declared 1:2 quota")
    if export.AutoTokenizer is None:
        raise SchemaError("Audit in the training image with the pinned tokenizer")
    tok = export.AutoTokenizer.from_pretrained(t4b.MODEL, revision=t4b.REVISION, local_files_only=True)
    checks = lengths(result, tok)
    key = digest([result, checks])
    if args.action == "freeze":
        if args.approved_audit != key:
            raise SchemaError("Pass the exact audited digest after split, mask and 100-row review")
        t4b.verify()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic_write_json(out / "review.json", {"data": result, "completion_lengths": checks, "audit": key})
    if args.action == "freeze":
        files = {}
        for name in SCHEMAS:
            if not result[name]:
                continue
            path = out / f"{name}.jsonl"
            with path.open("x") as handle:
                for row in result[name]:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
            files[name] = {"sha256": export._sha256_file(path), **view_counts(result, name)}
        atomic_write_json(out / "release.json", {"audit": key, "files": files, "revision": t4b.REVISION})
    emit_final_json(
        {
            "audit": key,
            "rows": result["summary"]["selected_views"],
            "mistral_rows": view_counts(result, "self_distill")["mistral_rows"],
            "frozen": args.action == "freeze",
        }
    )


if __name__ == "__main__":
    main()
