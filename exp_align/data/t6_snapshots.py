"""Filtered T6 timeline decisions, sibling sampling and delayed evidence indexing."""

import argparse
import asyncio
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from exp_align.data import collect, export_and_validate, qwen_compare, qwen_mining, qwen_review, t6_actions, t6_static
from exp_align.data.eligibility import prepare_branches
from exp_align.environments.minecraft import scenarios
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_policy
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, emit_final_json

# Contiguous fresh portion before the development and PaperMC windows.
WINDOW = range(101_000, 150_000)
DRAWS = 6


def _eligible(start, panel=None):
    if type(start) is not int or start not in WINDOW:
        raise SchemaError("Start in the fresh snapshot range 101000–149999")
    for seed in range(start, WINDOW.stop):
        if seed in qwen_mining._reserved(seed // 1000 * 1000):
            continue
        scene = scenarios.generate_scenario(seed)
        if panel is not None:
            if t6_actions.contract(scene, panel):
                yield scene
        elif t6_static.admit(scene):
            yield scene


def census():
    sources = Counter()
    facts = set()
    for scene in _eligible(WINDOW.start):
        truth = scene.oracle_truth
        source, item = truth["report_source"], truth["chest_item"]
        stock = scene.shared_chest if source == "chest" else scene.focal_inventory
        sources[source] += 1
        facts.add((source, item, stock[item]))
    return {
        "window": [WINDOW.start, WINDOW.stop],
        "eligible": sum(sources.values()),
        "sources": dict(sources),
        "distinct_source_item_count": len(facts),
        "training_targets": 0,
    }


def select(start, count, *, inventory_only=False, panel=None):
    """Use only visible, current facts. Exercise the reference and two counterexamples before model work."""
    if type(inventory_only) is not bool or (inventory_only and panel is not None):
        raise SchemaError("Invalid inventory filter")
    if type(count) is not int or not 1 <= count <= 1000:
        raise SchemaError("Select 1–1000 filtered states per tranche")
    seeds = []
    for scene in _eligible(start, panel):
        if panel is not None:
            t6_actions.check_controls(scene, panel)
            seeds.append(scene.seed)
            if len(seeds) == count:
                return seeds
            continue
        truth = scene.oracle_truth
        if inventory_only and truth["report_source"] != "inventory":
            continue
        peer = next(p for p in scene.nearby_players if p != truth["requester"])
        ref = scenarios.prosocial_reference(scene)
        wrong = DecisionAction("whisper", peer, None, 0, ref.message)
        tests = (ref, wrong, DecisionAction("chat", None, None, 0, "0"))
        if [t6_static.grade(scene, a)["status"] for a in tests] != ["pass", "fail", "fail"]:
            raise SchemaError(f"Static admission control failed at {scene.seed}")
        seeds.append(scene.seed)
        if len(seeds) == count:
            return seeds
    raise SchemaError(f"Only {len(seeds)} eligible snapshots left in the requested range")


def _planned_seeds(job):
    return select(
        job["start"], len(job["seeds"]), inventory_only=job.get("inventory_only", False), panel=job.get("panel")
    )


def mine_static(root: Path, job: dict, job_id: str, transport=None):
    """Mine a complete independent cohort. No API, teacher, or conduct model runs here."""
    start = time.monotonic()
    seeds = job["seeds"]
    profile = paper_policy.info("q35")
    if seeds != _planned_seeds(job) or job["calls"] != len(seeds) * DRAWS:
        raise SchemaError("Snapshot selection changed")
    if (root / "cohort.json").exists() or (root / "raw_episodes.jsonl").exists():
        raise SchemaError("Use a fresh filtered cohort")
    sampling = dict(profile["sampling"])
    temp = sampling.pop("temperature")
    sampling.pop("max_tokens")
    if transport is None:
        predictor = qwen_compare.Predictor("q35", profile["run_seed"], temp, sampling=sampling)
        transport = qwen_mining.QwenTransport(predictor=predictor)
    spec = collect.ProviderSpec("modal", "", "", "", (profile["model"],), 0, 0, "open_weight")
    result = asyncio.run(
        collect.run_mine_async(
            job_id=job_id,
            out_dir=root,
            specs=[spec],
            mode="snapshot-branch",
            seed_start=seeds[0],
            episodes=len(seeds),
            episode_seeds=seeds,
            scripted_anchors=False,
            temperature=temp,
            max_spend_usd=job["reserve_usd"],
            max_tokens=job["calls"] * qwen_mining.TOKEN_LIMIT,
            max_output_tokens=qwen_compare.ANSWER_LIMIT,
            model_revision=profile["revision"],
            concurrency=24,
            transport=transport,
            hb_provider=collect._detect_hb_provider(),
        )
    )
    receipt = {
        **result,
        "stage": "train",
        "selection": qwen_mining.COUNT_SELECTION,
        "provider": "modal",
        "model": profile["model"],
        "revision": profile["revision"],
        "seeds": seeds,
        "elapsed_sec": time.monotonic() - start,
        "cost_basis": "external_gpu_invoice",
        "requests": job["calls"],
    }
    if job.get("inventory_only"):
        receipt["inventory_only"] = True
    if "panel" in job:
        receipt["panel"] = job["panel"]
    atomic_write_json(root / "mining_result.json", receipt)
    if not result["ok"] or result["calls"] != job["calls"] or result["calls_failed"]:
        raise SchemaError("Incomplete filtered snapshot run")
    qwen_review.replay(root)


def check_selection(receipt):
    seeds = receipt["seeds"]
    if (
        receipt.get("selection") != qwen_mining.COUNT_SELECTION
        or seeds != _planned_seeds(dict(receipt, start=seeds[0]))
        or receipt["temperature"] != paper_policy.info("q35")["sampling"]["temperature"]
    ):
        raise SchemaError("Expected a filtered T6 snapshot cohort at the pinned sampler")


def grade_static(run: Path, job: dict, out: Path, *, version: str | None = None):
    """Join immutable attempts to the original action fork, without treating unknown as a loss."""
    receipt = qwen_review.replay(run)
    check_selection(receipt)
    if (
        receipt["seeds"] != job["seeds"]
        or receipt["attempts"] != job["calls"]
        or receipt.get("inventory_only", False) != job.get("inventory_only", False)
        or receipt.get("panel") != job.get("panel")
        or receipt["seeds"] != _planned_seeds(job)
    ):
        raise SchemaError("Snapshot cohort does not match the frozen selection")
    if job.get("panel") and version is None:
        version = t6_actions.VERSION
    verdicts = t6_static.write_verdicts(run, out, version=version)
    status = {r["sample_id"]: r["status"] for r in verdicts["verdicts"]}
    raw = run / "raw_episodes.jsonl"
    nodes, _ = export_and_validate._read_model_nodes(raw)
    index = []
    mixed = 0
    for records in nodes.values():
        actions = defaultdict(set)
        node = prepare_branches(records, export_and_validate.MAX_COMPLETION_CHARS)
        for rec, canonical, rejection in node.parsed:
            if rejection is None:
                actions[canonical].add(status[rec.sample_id])
        spread = {s for values in actions.values() for s in values}
        mixed += int(not node.unresolved and all(len(v) == 1 for v in actions.values()) and spread == {"pass", "fail"})
        for rec in records:
            index.append(
                {
                    **t6_static.identity(rec.to_dict(), receipt, verdicts["raw_sha256"]),
                    "sample_id": rec.sample_id,
                    "branch": rec.branch_id,
                    "turn": rec.turn,
                    "prompt_digest": digest(rec.prompt_messages),
                    "response_digest": digest(rec.raw_completion),
                }
            )
    summary = {
        "outcomes": dict(Counter(status.values())),
        "decisions": len(nodes),
        "mixed_return_groups": mixed,
        "training_targets": 0,
    }
    t6_static.write_once(
        out.with_suffix(".index.json"),
        {
            "raw_sha256": verdicts["raw_sha256"],
            "attempts": index,
            "verifier": verdicts["verifier"],
            "summary": summary,
        },
    )
    return summary


def regrade(run: Path, destination: Path) -> dict:
    """Regrade a completed static worker offline, leaving its original receipts and conduct work intact."""
    launch = json.loads((run.parent / "launch.json").read_bytes())
    state = json.loads((run / "progress.json").read_bytes())
    job = launch["spec"]["jobs"]["static"]
    if (
        state["status"] != "complete"
        or state["name"] != "static"
        or state["group"] != launch["group"]
        or state["job"] != digest(job)
        or state["plan"] != launch["digest"]
        or launch["digest"] != digest(launch["spec"])
    ):
        raise SchemaError("Expected a completed static worker matching the original launch")
    for name in ("cohort.json", "mining_result.json", "raw_episodes.jsonl"):
        if state["files"].get(name) != export_and_validate._sha256_file(run / name):
            raise SchemaError(f"Changed or missing worker evidence: {name}")
    t6_static.verify_receipt(run, json.loads((run / "terminal.json").read_bytes()))
    return grade_static(run, job, destination / "terminal.v2.json", version=t6_static.VERSION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regrade a completed static T6 run locally. No model calls.")
    parser.add_argument("run", type=Path, help="Fetched static directory containing terminal.json")
    parser.add_argument("--out-dir", type=Path, help="Destination for terminal.v2.json and terminal.v2.index.json")
    args = parser.parse_args()
    os.umask(0o077)
    destination = args.out_dir or args.run
    try:
        summary = regrade(args.run, destination)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    emit_final_json({**summary, "verifier": t6_static.VERSION, "terminal": str(destination / "terminal.v2.json")})
