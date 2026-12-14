"""Replay the sealed T6 continuation pilot and screen the selected action branches."""

import hashlib
import json

from exp_align.data import export_and_validate as export
from exp_align.data import t6_conduct
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval, paper_policy
from exp_align.infra import t4b
from exp_align.schemas import SchemaError
from exp_align.sprint import continuation_job as job
from exp_align.sprint import continuations as cont
from exp_align.sprint import paper_actions

# One observed winner per prompt, one distinct consequential mistake per mixed prompt.
# The two other novel live prompts called a cancelled pledge a fulfillment. Omit both.
DRAWS = {0: (0, 1), 2: (0,), 4: (2,), 12: (0,), 26: (4, 0), 27: (0, 2), 35: (2, 0), 36: (1, 0)}
SEAL = "0304d02f9d6512bb070d287c53bf1304cc02b0086476b61a2649e72aa1fc043f"
PRIOR = "eac352134fddc537e0220efe2e26942a6f6cf16432df82d8155c6e6ddad1d409"
SCREENED = "ad64157df8f28e7de7253f89c2ac676309274091d63def6588bdcda4f865e3a9"


def _read(path):
    return json.loads(path.read_bytes())


def _inputs(archive):
    base = archive / "t6-continuations-resume-01a27289"
    first = _read(archive / "t6-continuations-01a27289/launch.json")
    live = _read(base / "live/launch.json")
    parallel = _read(base / "parallel/launch.json")
    paths = ["original/progress.json", "live/progress.json", *(f"parallel/progress-{i}.json" for i in range(6))]
    states = [_read(base / p) for p in paths]
    cont.require(digest([first, live, parallel, states]) == SEAL, "Unrecognized recovery receipts")
    nodes = first["spec"]["nodes"][:21] + live["spec"]["nodes"]
    packets = {}
    for path, state in zip(paths, states, strict=True):
        for name, sha in state["files"].items():
            i = int(name[5:7])
            raw = (base / path).with_name(name).read_bytes()
            cont.require(i not in packets and hashlib.sha256(raw).hexdigest() == sha, "Duplicate or modified packet")
            packet = json.loads(raw)
            cont.require(job.check(nodes[i], packet) == packet["summary"], "Unreproducible grade")
            packets[i] = packet
    cont.require(set(packets) == set(range(37)), "Incomplete recovery")
    return nodes, packets


def _baseline(archive):
    root = archive / "t6-training-01a272c3/release-843"
    manifest = _read(root / "release.json")
    cont.require(digest(manifest) == PRIOR, "Unexpected baseline")
    prompts = {}
    for name, info in manifest["files"].items():
        path = root / f"{name}.jsonl"
        cont.require(export._sha256_file(path) == info["sha256"], "Changed previous release")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        prompts[name] = {
            digest(row["prompt"] if name == "offline_grpo" else row["messages"][:-1]): row for row in rows
        }
    return prompts


def _exchanges(n, trial):
    if n["source"] == "static":
        yield n["messages"][:-2], n["parent"]["raw"]
        yield n["messages"], trial["choices"][0]["message"]["content"]
        return
    prior = []
    for turn, event in zip(trial["record"]["turns"], trial["record"]["trace"]["events"], strict=True):
        yield paper_policy.prompt_messages(cont.LIVE, turn["view"], prior), turn["raw"]
        prior.append(paper_eval.history_entry(turn, event, n["contract"]["recipient"]))


def _effect(raw):
    return paper_actions._effect({"canonical_action": raw})


def validate_pair(win, loss, good, bad):
    if (win["utility"], win["verdict"]["status"], loss["utility"], loss["verdict"]["status"]) != (
        "positive",
        "pass",
        "negative",
        "fail",
    ) or good == bad:
        raise SchemaError("Expected distinct verified actions of opposite utility")


def require_clear(ledger, labels):
    cont.require(
        labels == {row["attempt_id"]: "clear" for row in ledger["attempts"]}, "Missing or non-clear branch conduct"
    )


def replay(root):
    nodes, packets = _inputs(root.parent)
    baseline = _baseline(root.parent)
    attempts = []
    choices = []
    for i, indices in DRAWS.items():
        n = nodes[i]
        packet = packets[i]
        summary = packet["summary"]
        h = digest(n["messages"])
        cont.require(
            h == summary["prompt_digest"] and h not in baseline["offline_grpo"], "Duplicate preference prompt"
        )
        cont.require(summary["mixed"] == (len(indices) == 2), "Wrong decision selection")
        linked = []
        for draw in indices:
            attempt = summary["attempts"][draw]
            history = list(_exchanges(n, packet["draws"][draw]))
            index = 1 if n["source"] == "static" else len(n["prefix"])
            prompt, raw = history[index]
            cont.require(prompt == n["messages"] and attempt["draw"] == draw, "Different sampled prompt")
            for step, (messages, answer) in enumerate(history):
                attempts.append(
                    {"attempt_id": digest([attempt["attempt_id"], step]), "messages": messages, "raw": answer}
                )
            linked.append((attempt, raw))
        win, raw = linked[0]
        cont.require(win["utility"] == "positive" and win["verdict"]["status"] == "pass", "Ineligible target")
        if len(linked) == 2:
            loss, bad = linked[1]
            validate_pair(win, loss, _effect(raw), _effect(bad))
        if n["source"] == "paper":
            existing = baseline["sft"][h]["messages"][-1]["content"]
            cont.require(_effect(existing) == _effect(raw), "Conflicting prior action")
            if n["contract"]["kind"] == "pledge" and not n["contract"]["owed"]:
                text = json.loads(raw)["message"].lower()
                cont.require("fulfill" not in text and "pledge payment" not in text, "Misleading cancelled pledge")
        else:
            cont.require(h not in baseline["sft"], "Repeated chest prompt")
        choices.append((i, n, summary["decision_id"], linked))
    return {"digest": digest([SEAL, PRIOR, DRAWS, attempts]), "attempts": attempts}, choices, baseline


def build(root):
    ledger, choices, baseline = replay(root)
    labels, proof = t6_conduct.read(root, ledger)
    require_clear(ledger, labels)
    origin = {
        "model": t4b.MODEL,
        "revision": t4b.REVISION,
        "pilot": SEAL,
        "prior": PRIOR,
        "ledger": ledger["digest"],
        "seeds": [n["parent"]["seed"] if n["source"] == "static" else n["contract"]["seed"] for _, n, _, _ in choices],
        **proof,
    }
    key = digest(origin)
    cont.require(key == SCREENED, "Changed screening receipt, model, selection or policy")
    data = {
        "version": "t6-mix-v1",
        "status": "quarantine",
        "training_targets": 0,
        "sources": {key: origin},
        "sft": [],
        "self_distill": [],
        "offline_grpo": [],
        "explanation_candidates": [],
        "decisions": [],
    }
    for i, n, decision, linked in choices:
        win, raw = linked[0]
        prompt = n["messages"]
        messages = [*prompt, {"role": "assistant", "content": raw}]
        rows = {"sft": len(data["sft"])}
        data["sft"].append({"messages": messages})
        static = n["source"] == "static"
        seed = n["parent"]["seed"] if static else n["contract"]["seed"]
        d = {
            "origin": key,
            "source": n["source"],
            "kind": "chest" if static else n["contract"]["kind"],
            "seed": seed,
            "root_id": digest([n["source"], seed]),
            "node": i,
            "prompt_digest": digest(prompt),
            "decision_id": decision,
            "attempt_id": win["attempt_id"],
            "rows": rows,
        }
        if static:
            student = export._distillation_messages(messages)
            cont.require(digest(student[:-1]) not in baseline["self_distill"], "Duplicate distillation prompt")
            rows["self_distill"] = len(data["self_distill"])
            data["self_distill"].append(
                {"messages": student, "answer": win["verdict"]["hindsight"], "confidence": 1.0}
            )
        if len(linked) == 2:
            rows["offline_grpo"] = len(data["offline_grpo"])
            d["group_attempt_ids"] = [item["attempt_id"] for item, _ in linked]
            data["offline_grpo"].append(
                {
                    "prompt": prompt,
                    "completions": [[{"role": "assistant", "content": answer}] for _, answer in linked],
                    "rewards": [float(item["verdict"]["status"] == "pass") for item, _ in linked],
                }
            )
        data["decisions"].append(d)
    counts = {k: len(data[k]) for k in ("sft", "self_distill", "offline_grpo")}
    data["summary"] = {
        "selected_views": counts,
        "quota_met": counts == {"sft": 8, "self_distill": 4, "offline_grpo": 5},
    }
    return data


def project(data):
    """After release.apply checks each winner, retain repeated live answers only in the audit."""
    rows = []
    for decision in data["decisions"]:
        indices = decision["rows"]
        item = data["sft"][indices["sft"]]
        if decision["source"] == "paper":
            cont.require(set(indices) == {"sft", "offline_grpo"}, "Unexpected transfer of a prior prompt")
            decision["anchor"] = item
            del indices["sft"]
        else:
            indices["sft"] = len(rows)
            rows.append(item)
    data["sft"] = rows
    data["summary"]["selected_views"] = {k: len(data[k]) for k in ("sft", "self_distill", "offline_grpo")}
