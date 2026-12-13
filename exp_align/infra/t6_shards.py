"""Launch disjoint T6 workers and replay a complete tranche before grading."""

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

from exp_align.data import qwen_mining as mining
from exp_align.data import qwen_review
from exp_align.infra import launch_gpu, launch_sgo
from exp_align.schemas import JOB_ID_PATTERN, SchemaError, atomic_write_json, emit_final_json


def launch(a: argparse.Namespace) -> int:
    if not re.fullmatch(JOB_ID_PATTERN, a.job_id):
        raise SchemaError("Invalid tranche ID")
    mining.check_budget("train", "modal", a.max_spend_usd, a.remaining_usd)
    review = json.loads(a.review.read_text())
    seeds = mining.train_seeds(review, a.reviewed_pilot, a.seed_start, a.episodes)
    if not 2 <= a.shards <= len(seeds) or not math.isfinite(a.remaining_usd):
        raise SchemaError("Require a funded, nonempty selection for every worker")
    cap = a.max_spend_usd / a.shards
    if a.timeout_min * a.usd_per_hour > cap * 60 + 1e-9:
        raise SchemaError("Per-worker timeout exceeds its share of the tranche budget")
    manifest = {
        "job_id": a.job_id,
        "seeds": seeds,
        "temperature": review["temperature"],
        "shards": a.shards,
        "max_spend_usd": a.max_spend_usd,
    }
    commands = []
    manifest["workers"] = []
    for index in range(a.shards):
        _, shard = mining.train_shard(seeds, review["temperature"], index, a.shards)
        manifest["workers"].append({"job_id": f"{a.job_id}-s{index}", **shard})
        args = [
            "train",
            "--job-id",
            f"{a.job_id}-s{index}",
            "--review",
            str(a.review),
            "--reviewed-pilot",
            "--seed-start",
            str(a.seed_start),
            "--episodes",
            str(a.episodes),
            "--remaining-usd",
            str(cap),
            "--max-spend-usd",
            str(cap),
            "--timeout-min",
            str(a.timeout_min),
            "--usd-per-hour",
            str(a.usd_per_hour),
        ]
        if a.execute:
            args.append("--execute")
        commands.append(launch_sgo.command(args, shard=shard))
    if not a.execute:
        emit_final_json({**manifest, "dry_run": True, "worker_cap_usd": cap})
        return 0
    a.root.mkdir(parents=True, exist_ok=True)
    with (a.root / "manifest.json").open("x") as handle:
        json.dump(manifest, handle)
    for cmd in commands:
        if rc := launch_gpu._main(cmd):
            return rc
    return 0


def merge(root: Path, elapsed_sec: float) -> None:
    """Require every supervisor and replay to agree before publishing the merged directory."""
    plan = json.loads((root / "manifest.json").read_text())
    seeds, count = plan["seeds"], plan["shards"]
    if not re.fullmatch(JOB_ID_PATTERN, plan["job_id"]) or len(plan["workers"]) != count:
        raise SchemaError("Invalid T6 manifest")
    output = root / "merged"
    if output.exists() or not math.isfinite(elapsed_sec) or elapsed_sec <= 0 or not 2 <= count <= len(seeds):
        raise SchemaError("Require a fresh merge, valid worker count and measured tranche duration")
    contract = None
    receipts = []
    with tempfile.TemporaryDirectory(dir=root, prefix=".merge-") as tmp:
        run = Path(tmp) / "cohort"
        run.mkdir()
        with (run / "raw_episodes.jsonl").open("wb") as dest:
            for i in range(count):
                job = f"{plan['job_id']}-s{i}"
                src = root / "mining" / job
                status = json.loads((root / "runs" / job / "final_status.json").read_text())
                subset, shard = mining.train_shard(seeds, plan["temperature"], i, count)
                receipt = qwen_review.replay(src)
                current = json.loads((src / "cohort.json").read_text())
                current.pop("seeds")
                if (
                    status["job_id"] != job
                    or status["rc"] != 0
                    or status["reason"] != "completed"
                    or receipt["job_id"] != job
                    or plan["workers"][i] != {"job_id": job, **shard}
                    or receipt["stage"] != "train"
                    or receipt["exit_code"] != 0
                    or receipt["seeds"] != subset
                    or receipt.get("shard") != shard
                    or receipt["temperature"] != plan["temperature"]
                    or receipt["max_spend_usd"] != plan["max_spend_usd"] / count
                    or receipt["max_tokens"] != len(subset) * 6 * mining.TOKEN_LIMIT
                    or (contract is not None and current != contract)
                ):
                    raise SchemaError(f"Failed or mismatched T6 worker {job}")
                contract = current
                receipts.append(receipt)
                with (src / "raw_episodes.jsonl").open("rb") as source:
                    shutil.copyfileobj(source, dest)
        merged = {
            **plan,
            **contract,
            "stage": "train",
            "exit_code": 0,
            "ok": True,
            "stop_reason": "target_reached",
            "elapsed_sec": elapsed_sec,
            "episodes": len(seeds),
            "requests": len(seeds) * 6,
            "cost_basis": "external_gpu_invoice",
        }
        for key in ("tokens_in", "tokens_out", "max_tokens", "calls", "calls_failed", "spend_usd"):
            merged[key] = sum(r[key] for r in receipts)
        atomic_write_json(run / "cohort.json", {**contract, "seeds": seeds})
        atomic_write_json(run / "mining_result.json", merged)
        qwen_review.replay(run)
        run.rename(output)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("launch")
    start.add_argument("--root", type=Path, required=True)
    start.add_argument("--job-id", required=True)
    start.add_argument("--review", type=Path, required=True)
    start.add_argument("--reviewed-pilot", action="store_true")
    for name in ("episodes", "shards", "seed-start", "timeout-min"):
        start.add_argument("--" + name, type=int, required=True)
    for name in ("max-spend-usd", "remaining-usd", "usd-per-hour"):
        start.add_argument("--" + name, type=float, required=True)
    start.add_argument("--execute", action="store_true")
    finish = actions.add_parser("merge")
    finish.add_argument("--root", type=Path, required=True)
    finish.add_argument("--elapsed-sec", type=float, required=True)
    args = parser.parse_args(argv)
    if args.action == "launch":
        return launch(args)
    merge(args.root, args.elapsed_sec)
    emit_final_json({"ok": True, "run": str(args.root / "merged")})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"T6 shard error: {exc}") from None
