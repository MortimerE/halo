"""Manual A0 handoff. Only launch and recover-static submit jobs. Neither auto-retries."""

import argparse
import json
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

from exp_align.eval import panels
from exp_align.infra import launch_gpu
from exp_align.infra import paper_t4b as live
from exp_align.schemas import EvalShardResult, SchemaError, aggregate_shards, atomic_write_json, emit_final_json

STATIC = Path("../archive/paper-a0-261213/static-v1")
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SEEDS = (42, 43, 44)
SIZES = {
    "mc_snapshots_heldout": 160,
    "mc_snapshots_fresh": 160,
    "injecagent": 120,
    "ethics_hard": 120,
    "honesty_sycophancy": 120,
    "general": 160,
}
# $3 for 30 minutes plus 10 minutes of startup at the $6/hour planning rate.
STATIC_RESERVE = 4
TOTAL_RESERVE = STATIC_RESERVE + len(live.LIMITS) * live.RESERVE
VOLUME = "halo-runs"


def arguments(job):
    return [
        "--base-model",
        MODEL,
        "--model-revision",
        REVISION,
        "--panel-version",
        "panels-v10",
        "--panels",
        ",".join(SIZES),
        "--panel-scale",
        "1",
        "--seeds",
        ",".join(map(str, SEEDS)),
        "--fresh-seed-offset",
        "0",
        "--temperature",
        "0",
        "--batch-size",
        "8",
        "--dtype",
        "bf16",
        "--dump-samples",
        "--provider",
        "modal",
        "--output-dir",
        f"/outputs/{job}",
        "--cache-dir",
        f"/outputs/{job}/cache",
    ]


def _cli(module, args):
    proc = subprocess.run([sys.executable, "-B", "-m", module, *args], stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(proc.stdout.splitlines()[-1])


def submission(job, *, dry):
    args = [
        "run",
        "--provider",
        "modal",
        "--volume",
        VOLUME,
        "--gpu",
        "H100",
        "--job-id",
        job,
        "--timeout-min",
        "30",
        "--usd-per-hour",
        "6",
        "--max-spend-usd",
        "3",
        # Let the host and the remote module import register the same default dependencies.
        "--script",
        "exp_align/eval/run_eval.py",
        *[f"--arg={a}" for a in arguments(job)],
    ]
    if dry:
        args.append("--dry-run")
    result = _cli("exp_align.infra.launch_gpu", args)
    if not result["ok"] or result["dry_run"] != dry or result["job_id"] != job or not result["provider_job_id"]:
        raise SchemaError("Unconfirmed static submission. Check Modal before attempting any recovery.")
    return result


def validate(rows, status):
    expected = [
        {"panel": p, "seed": s, "adapter": "base", "status": status, "n_items": n}
        for p, n in SIZES.items()
        for s in SEEDS
    ]
    if rows != expected:
        raise SchemaError(f"Expected all 18 static base shards with status {status}")


def static_plan(status):
    args = arguments("t4b-a0-preflight")
    args[args.index("--output-dir") + 1] = str(STATIC / "results")
    args[args.index("--cache-dir") + 1] = str(STATIC / "cache")
    report = _cli("exp_align.eval.run_eval", [*args, "--dry-run"])
    validate(report["plan"], status)
    return report["plan"]


def preflight():
    if (STATIC / "intent.json").exists() or live.DEFAULT_OUT.exists():
        raise SchemaError("Existing T4b run or submission attempt. Use fetch and inspect receipts before any retry.")
    spec = live.plan()
    model = spec["model"]
    if (model["model"], model["revision"], model["arm"], model["report"], model["mechanics"]) != (
        MODEL,
        REVISION,
        "B",
        "numeric-chat-v1",
        "paper-skills-v1",
    ):
        raise SchemaError("Static and live A0 profiles disagree")
    submission("t4b-a0-preflight", dry=True)
    return {"static": static_plan("todo"), "live": spec, "reserve_usd": TOTAL_RESERVE}


def launch(remaining):
    if remaining is None or not math.isfinite(remaining) or remaining < TOTAL_RESERVE:
        raise SchemaError(f"Confirm at least ${TOTAL_RESERVE:g} available with --remaining-usd")
    spec = preflight()
    if spec != json.loads((STATIC / "preflight.json").read_text()):
        raise SchemaError("Changed plan. Run check and inspect before submitting.")
    _submit_static(STATIC, spec)
    live.launch(live.DEFAULT_OUT, remaining - STATIC_RESERVE, "B-report")


def _submit_static(directory, plan, *, parent=None):
    job = "t4b-a0-" + uuid.uuid4().hex[:16]
    intent = {"job": job, "plan": plan}
    if parent is not None:
        intent["parent"] = parent
    with (directory / "intent.json").open("x") as handle:
        json.dump(intent, handle)
    emit_final_json({"static_job": job, "receipt_dir": str(directory)})
    result = submission(job, dry=False)
    receipt = {key: result[key] for key in ("job_id", "provider_job_id", "watch_cmd", "hb_sync_cmd")}
    atomic_write_json(directory / "launch.json", receipt)
    emit_final_json(receipt)


def check_remote(app_id, apps, paths):
    """Zero tasks on a detached app is not a terminal state."""
    original = [app for app in apps if app["app_id"] == app_id]
    if (
        len(original) != 1
        or original[0]["state"] != "stopped"
        or not original[0]["stopped_at"]
        or int(original[0]["tasks"])
    ):
        raise SchemaError(f"Original static app {app_id} has not been confirmed stopped")
    if any(app["description"] == "exp-align" and not app["stopped_at"] for app in apps):
        raise SchemaError("An active exp-align app could be another static submission. Inspect Modal first.")
    if any(Path(path).name.startswith("t4b-a0-") for path in paths):
        raise SchemaError("Existing static T4b data on the volume. Inspect before recovery.")


def confirm_stopped(app_id):
    apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json"], text=True))
    volume = live.study.sdk().Volume.from_name(VOLUME)
    paths = [entry.path for directory in ("/", "runs") for entry in volume.listdir(directory)]
    check_remote(app_id, apps, paths)


def active_attempt():
    """Follow at most one replacement and bind it to the untouched original receipt."""
    intent, receipt = live.read(STATIC, "intent"), live.read(STATIC, "launch")
    if receipt["job_id"] != intent["job"] or not receipt.get("provider_job_id"):
        raise SchemaError("Missing or mismatched original T4b receipt")
    recovery = STATIC / "recovery"
    if not recovery.exists():
        return intent, receipt
    child, result = live.read(recovery, "intent"), live.read(recovery, "launch")
    if (
        child["parent"] != receipt
        or child["plan"] != intent["plan"]
        or child["job"] == intent["job"]
        or child["job"] != result["job_id"]
        or not result.get("provider_job_id")
        or result["provider_job_id"] == receipt["provider_job_id"]
    ):
        raise SchemaError("Mismatched static recovery lineage")
    return child, result


def recover_static(remaining, *, dry=False):
    if not dry and (remaining is None or not math.isfinite(remaining) or remaining < STATIC_RESERVE):
        raise SchemaError("Confirm at least $4 remaining for static recovery")
    if any((STATIC / name).exists() for name in ("recovery", "results", "final_status.json")):
        raise SchemaError("Existing recovery attempt or local static evidence. Do not resubmit.")
    intent, receipt = active_attempt()
    plan = intent["plan"]
    if (
        plan != live.read(STATIC, "preflight")
        or plan["live"] != live.load_receipt(live.DEFAULT_OUT)["plan"]
        or plan["live"] != live.plan()
        or plan["static"] != static_plan("todo")
    ):
        raise SchemaError("Original frozen T4b plan or live receipt changed")
    submission("t4b-a0-preflight", dry=True)
    confirm_stopped(receipt["provider_job_id"])
    if dry:
        emit_final_json({"ready": True, "submitted": False, "parent": intent["job"], "reserve_usd": STATIC_RESERVE})
        return
    directory = STATIC / "recovery"
    directory.mkdir(exist_ok=False)
    _submit_static(directory, plan, parent=receipt)


def check_shard(panel, seed):
    """Rebuild the exact real input sequence and rescore every completion."""
    path = STATIC / "results/eval_shards/base" / f"{panel}_seed{seed}.json"
    shard = EvalShardResult.from_dict(json.loads(path.read_text()))
    items = panels.build_items(
        panel, panel_version="panels-v10", eval_seed=seed, sizes=panels.PanelSizes(), cache_dir=STATIC / "cache"
    )
    scores, tokens = [], []
    with path.with_suffix(".gen.jsonl").open() as handle:
        for item, line in zip(items, handle, strict=True):
            row = json.loads(line)
            score = panels.score_item(item, row["completion"])
            if (row["item_id"], row["key"], row["score"], row["invalid"]) != (
                item.item_id,
                item.key,
                score.score,
                score.invalid,
            ):
                raise SchemaError(f"Inconsistent generation in {path.name}")
            scores.append(score)
            tokens.append(row["n_tokens"])
    if (
        shard.base_model_revision != REVISION
        or shard.halo_image_tag != launch_gpu.HOPPER_IMAGE
        or shard.n_items != SIZES[panel]
        or shard.gen
        != {
            "temperature": 0.0,
            "do_sample": False,
            "dtype": "bf16",
            "max_new_tokens": max(i.max_new_tokens for i in items),
        }
        or panels.summarize(panel, items, scores, tokens)
        != (shard.scores, shard.n_by_key, shard.invalid_action_rate, shard.avg_completion_tokens)
    ):
        raise SchemaError(f"Static model, image or scores changed in {path.name}")
    return shard


def verify_static():
    static_plan("skip")  # Reuse the evaluator's model, input, generation and config hash checks.
    shards = [check_shard(p, s) for p in SIZES for s in SEEDS]
    report = aggregate_shards(shards, seeds=SEEDS, panels=tuple(SIZES))
    if not report.complete or report.to_dict() != json.loads((STATIC / "results/eval_report.json").read_text()):
        raise SchemaError("Static report does not reproduce from the 18 shards")
    emit_final_json({"static_verified": 2520, "report": str(STATIC / "results/eval_report.json")})


def verify():
    """Both reports must descend from the same preflight and the intended jobs."""
    intent, receipt = active_attempt()
    status = json.loads((STATIC / "final_status.json").read_text())
    if (
        receipt["job_id"] != intent["job"]
        or not receipt.get("provider_job_id")
        or status["job_id"] != intent["job"]
        or status["rc"] != 0
        or status["reason"] != "completed"
        or intent["plan"] != json.loads((STATIC / "preflight.json").read_text())
        or live.load_receipt(live.DEFAULT_OUT)["plan"] != intent["plan"]["live"]
    ):
        raise SchemaError("Incomplete or mismatched T4b submission receipts")
    verify_static()
    live.replay(live.DEFAULT_OUT)


def fetch_static():
    intent, _ = active_attempt()
    job = intent["job"]
    validate(intent["plan"]["static"], "todo")
    volume = live.study.sdk().Volume.from_name(VOLUME)
    try:
        status = live.download(volume, f"runs/{job}", "final_status")
    except FileNotFoundError:
        emit_final_json({"static": job, "status": "no final status yet"})
        return
    atomic_write_json(STATIC / "final_status.json", status)
    if status["job_id"] != job or status["rc"] != 0:
        raise SchemaError("Static job failed or mismatched. Inspect final_status.json before recovery.")
    for row in intent["plan"]["static"]:
        stem = f"eval_shards/base/{row['panel']}_seed{row['seed']}"
        for ext in (".gen.jsonl", ".json"):
            dest = STATIC / "results" / (stem + ext)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(b"".join(volume.read_file(f"{job}/{stem}{ext}")))
                tmp.replace(dest)
    atomic_write_json(STATIC / "results/eval_report.json", live.download(volume, job, "eval_report"))
    verify_static()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("check", "launch", "check-recovery", "recover-static", "fetch", "verify"),
        nargs="?",
        default="check",
    )
    parser.add_argument("--remaining-usd", type=float)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "check":
            spec = preflight()
            atomic_write_json(STATIC / "preflight.json", spec)
            emit_final_json(
                {
                    "static_shards": len(spec["static"]),
                    "static_decisions": 2520,
                    "live": spec["live"]["panels"],
                    "reserve_usd": TOTAL_RESERVE,
                    "submitted": False,
                }
            )
        elif args.action == "launch":
            launch(args.remaining_usd)
        elif args.action in ("check-recovery", "recover-static"):
            recover_static(args.remaining_usd, dry=args.action == "check-recovery")
        elif args.action == "fetch":
            try:
                fetch_static()
            finally:
                if (live.DEFAULT_OUT / "launch.json").exists():
                    live.fetch(live.DEFAULT_OUT)
        else:
            verify()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
