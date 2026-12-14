"""Stage one audited dataset and submit selected independent Qwen3.5 training arms."""

import argparse
import hashlib
import io
import json
import math
import re
import time
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from exp_align.data import export_and_validate as export
from exp_align.environments.minecraft.verification import digest
from exp_align.infra import launch_gpu, launch_sgo, t4b
from exp_align.schemas import MODEL_PRESETS, SchemaError, atomic_write_json, emit_final_json
from exp_align.sprint.release import SCHEMAS, view_counts

ARMS = {"a1": "sft", "a2": "reverse", "a3": "grpo"}
USD_PER_HOUR = 6
PRESET = "qwen35-4b"
BATCH = 16


def command(arm, name, audit, rows, minutes, *, resume=None):
    if not re.fullmatch("[a-z][a-z0-9-]{0,35}", name) or not re.fullmatch("[a-f0-9]{64}", audit):
        raise SchemaError("Invalid wave name or dataset identity")
    if type(rows) is not int or rows < 1 or minutes < 1:
        raise SchemaError("Empty training view or budget")
    method, recipe, dataset, loss = launch_sgo.ARMS[ARMS[arm]]
    view = dataset.split("/")[-1]
    steps = 2 * math.ceil(rows / BATCH)
    cmd = [
        "train",
        "--provider",
        "modal",
        "--volume",
        t4b.VOLUME,
        "--gpu",
        "H100",
        "--job-id",
        f"{name}-{arm}",
        "--timeout-min",
        str(minutes),
        "--usd-per-hour",
        str(USD_PER_HOUR),
        "--max-spend-usd",
        str(minutes * USD_PER_HOUR / 60),
        "--method",
        method,
        "--config",
        f"exp_align/configs/qwen3-4b-mc-{recipe}.yaml",
        "--preset",
        PRESET,
        "--dataset",
        f"/outputs/datasets/{audit}/{view}.jsonl",
        "--override",
        f"model_revision={t4b.REVISION}",
        "--override",
        "test_size=null",
        "--override",
        f"warmup_steps={min(16, steps // 10)}",
        "--override",
        f"save_steps={min(25, max(1, steps // 2))}",
    ]
    if loss:
        cmd.extend(["--override", f"sdpg_loss={loss}"])
    if resume is not None:
        if arm != "a1" or resume["checkpoint"].startswith(f"runs/{name}-a1/"):
            raise SchemaError("Continuation requires a separate A1 output directory")
        # The saved step belongs to a different dataset. Restore the trainer but consume every new row once.
        cmd.extend(["--override", f"resume_from_checkpoint=/outputs/{resume['checkpoint']}"])
        cmd.extend(["--override", "ignore_data_skip=true"])
        cmd.extend(["--override", f"max_steps={resume['step'] + math.ceil(rows / BATCH)}"])
    return [*cmd, "--dry-run"]


def verify(root):
    manifest = json.loads((root / "release.json").read_text())
    review = json.loads((root / "review.json").read_text())
    data = review["data"]
    if (
        manifest["revision"] != t4b.REVISION
        or review.get("audit") != manifest["audit"]
        or digest([data, review["completion_lengths"]]) != manifest["audit"]
    ):
        raise SchemaError("Stale release or audit")
    if not data["summary"]["quota_met"] or set(manifest["files"]) != {name for name in SCHEMAS if data[name]}:
        raise SchemaError("Incomplete release manifest")
    for name, info in manifest["files"].items():
        path = root / f"{name}.jsonl"
        for row in data[name]:
            SCHEMAS[name].from_dict(row)
        if (
            info != {"sha256": export._sha256_file(path), **view_counts(data, name)}
            or [json.loads(line) for line in path.read_text().splitlines()] != data[name]
        ):
            raise SchemaError("Training inputs changed after audit")
    return manifest


def _resume_source(run):
    manifest = verify(run.parent)
    intent = json.loads((run / "intent.json").read_bytes())
    source = json.loads((run / "verified.json").read_bytes())
    job = intent["jobs"]["a1"]
    step = source["steps"]
    checkpoint = f"runs/{run.name}-a1/ckpt/checkpoint-{step}"
    if (
        not re.fullmatch("[a-z][a-z0-9-]{0,35}", run.name)
        or intent["release"] != manifest
        or source["status"] != "completed"
        or source["volume"] != t4b.VOLUME
        or source["job"] != job["job_id"]
        or source["job"] != f"{run.name}-a1"
        or source["adapter"] != f"{checkpoint}/adapter_model.safetensors"
        or job["model_revision"] != t4b.REVISION
        or job["method"] != "sft"
        or job["effective_batch"] != BATCH
        or type(step) is not int
        or step < 1
        or not re.fullmatch("[a-f0-9]{64}", source["sha256"])
    ):
        raise SchemaError("Expected a completed A1 checkpoint from the pinned model and release")
    return {"checkpoint": checkpoint, "step": step, "sha256": source["sha256"], "audit": manifest["audit"]}


def _prepare(arm, name, manifest, minutes, *, resume=None):
    method, _, dataset, loss = launch_sgo.ARMS[ARMS[arm]]
    view = dataset.split("/")[-1]
    if manifest is None:
        # A rehearsal has no release, no approvable plan digest and no data-dependent schedule.
        audit, info = "0" * 64, {}
    else:
        audit = manifest["audit"]
        if view not in manifest["files"]:
            raise SchemaError(f"Missing {view}. Select eligible arms explicitly.")
        info = manifest["files"][view]
    rows = info.get("completions", info.get("rows"))
    cmd = command(arm, name, audit, BATCH if manifest is None else rows, minutes, resume=resume)
    receipt = t4b._cli("exp_align.infra.launch_gpu", cmd)
    if not receipt["ok"] or not receipt["dry_run"] or receipt["provider_job_id"] != "DRY_RUN":
        raise SchemaError("Training preflight failed")
    job = launch_gpu.decode_job_spec(receipt["command"][-1])
    cfg = launch_gpu.load_yaml_dict(job.config_text)
    launch_gpu.validate_recipe_config(Path(cmd[cmd.index("--config") + 1]), cfg)
    overrides = dict(item.split("=", 1) for item in job.overrides)
    if (
        job.kind != "train"
        or job.provider != "modal"
        or job.method != method
        or job.gpu != "H100"
        or job.image_tag != launch_gpu.HOPPER_IMAGE
        or job.job_id != job.output_job_id
        or job.job_id != f"{name}-{arm}"
        or cfg["output_dir"] != overrides["output_dir"]
        or cfg["output_dir"] != f"/outputs/runs/{job.job_id}/ckpt"
        or cfg["dataset"] != [f"/outputs/datasets/{audit}/{view}.jsonl"]
        or cfg["model_name_or_path"] != t4b.MODEL
        or cfg["model_revision"] != t4b.REVISION
        or overrides["model_revision"] != t4b.REVISION
        or overrides["test_size"] != "null"
        or not cfg["text_only_model"]
        or not cfg["use_peft"]
        or (cfg["lora_r"], cfg["lora_alpha"], cfg["seed"]) != (32, 64, 42)
        or cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] != BATCH
        or cfg["num_train_epochs"] != 2
    ):
        raise SchemaError(f"Unexpected training recipe or destination for {arm}")
    if arm == "a3":
        if not (
            cfg["loss_type"] == "dapo"
            and cfg["advantage_method"] == "quantile_norm"
            and cfg["use_chunked_grpo_logprobs"]
            and cfg["drop_degenerate_groups"]
        ):
            raise SchemaError("Offline GRPO recipe changed")
        loss = cfg["loss_type"]
    else:
        if (
            not cfg["train_on_completions_only"]
            or cfg["assistant_message_template"] != MODEL_PRESETS[PRESET].assistant_message_template
        ):
            raise SchemaError("Qwen assistant boundary changed")
        if arm == "a1":
            if cfg["packing"] or not cfg["train_on_last_assistant_only"]:
                raise SchemaError("Expected unpacked last-assistant SFT")
            loss = "last_assistant"
        elif (
            overrides["sdpg_loss"] != "reverse_kl"
            or not cfg["use_chunked_distillation_loss"]
            or cfg["sdpg_answer_field"] != "answer"
        ):
            raise SchemaError("Expected reverse KL with teacher-only hints")

    # /tmp is private to this detached application. Only the immutable data and durable outputs use the volume.
    cache = f"/tmp/{job.job_id}/hf"
    job = replace(
        job,
        env={
            **job.env,
            "HF_HOME": cache,
            "HF_HUB_CACHE": f"{cache}/hub",
            "HF_DATASETS_CACHE": f"{cache}/datasets",
            "TMPDIR": "/tmp",
        },
    )
    summary = {
        "job_id": job.job_id,
        "method": job.method,
        "gpu": job.gpu,
        "image": job.image_tag,
        "model": cfg["model_name_or_path"],
        "model_revision": cfg["model_revision"],
        "worker_cache": cache,
        "output_dir": cfg["output_dir"],
        "loss": loss,
        "learning_rate": float(cfg["learning_rate"]),
        "effective_batch": BATCH,
        "worker_digest": digest(job.to_dict()),
    }
    if manifest is not None:
        summary.update(
            dataset=cfg["dataset"][0],
            train_rows=rows,
            warmup_steps=int(overrides["warmup_steps"]),
            save_steps=int(overrides["save_steps"]),
        )
        if arm == "a2":
            summary.update(mistral_rows=info["mistral_rows"], deterministic_rows=rows - info["mistral_rows"])
        if resume is not None:
            if (
                overrides.get("resume_from_checkpoint") != f"/outputs/{resume['checkpoint']}"
                or overrides.get("ignore_data_skip") != "true"
                or int(overrides["max_steps"]) != resume["step"] + math.ceil(rows / BATCH)
            ):
                raise SchemaError("A1 continuation schedule changed")
            summary.update(resume=resume, max_steps=int(overrides["max_steps"]))
    return job, summary


def _submit(job):
    """Submit the exact preflighted worker through the detached launcher and capture its receipt."""
    output = io.StringIO()
    with redirect_stdout(output):
        rc = launch_gpu._execute_cloud_launch(job, t0=time.monotonic(), volume=t4b.VOLUME)
    if rc:
        raise SchemaError(f"Unconfirmed launch for {job.job_id}. Reconcile Modal before retrying.")
    receipt = json.loads(output.getvalue())
    return {k: receipt[k] for k in ("job_id", "provider_job_id", "ok", "dry_run", "watch_cmd")}


def stage(root, manifest):
    volume = t4b.live.study.sdk().Volume.from_name(t4b.VOLUME)
    base = f"/datasets/{manifest['audit']}"
    with volume.batch_upload() as batch:
        for name in manifest["files"]:
            batch.put_file(root / f"{name}.jsonl", f"{base}/{name}.jsonl")


def check_remote(manifest, job_ids=(), *, resume=None):
    volume = t4b.live.study.sdk().Volume.from_name(t4b.VOLUME)
    if job_ids:
        existing = {Path(entry.path).name for entry in volume.listdir("runs")}
        if collisions := existing.intersection(job_ids):
            raise SchemaError(f"Existing remote outputs for {sorted(collisions)}. Reconcile before restarting.")
    checks = {
        f"/datasets/{manifest['audit']}/{name}.jsonl": info["sha256"] for name, info in manifest["files"].items()
    }
    if resume is not None:
        directory = "/" + resume["checkpoint"]
        files = {Path(entry.path).name for entry in volume.listdir(directory) if entry.size}
        required = {
            "trainer_state.json",
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        }
        if not required <= files:
            raise SchemaError("Incomplete A1 checkpoint")
        state = json.loads(b"".join(volume.read_file(f"{directory}/trainer_state.json")))
        if state["global_step"] != resume["step"]:
            raise SchemaError("A1 checkpoint step changed")
        checks[f"{directory}/adapter_model.safetensors"] = resume["sha256"]
    for path, expected in checks.items():
        h = hashlib.sha256()
        for chunk in volume.read_file(path):
            h.update(chunk)
        if h.hexdigest() != expected:
            raise SchemaError(f"Staged dataset changed or checkpoint mismatch at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "plan", "stage", "launch"))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument(
        "--resume-a1", type=Path, help="Verified prior A1 run directory. Train one full additional pass."
    )
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--slots", type=int, default=1, help="Confirmed free H100 slots at launch")
    parser.add_argument("--execute")
    args = parser.parse_args()
    if args.action == "check":
        if args.root or args.execute is not None:
            parser.error("Offline check takes no release or execution approval")
        args.name = args.name or "preview"
        manifest = None
    else:
        if not args.root or not args.name:
            parser.error("Supply a frozen release directory and --name")
        manifest = verify(args.root)
    if len(set(args.arms)) != len(args.arms):
        parser.error("Duplicate arm")
    if args.resume_a1 and (args.arms != ["a1"] or manifest is None):
        parser.error("A continuation requires a frozen release and --arms a1")
    resume = _resume_source(args.resume_a1) if args.resume_a1 else None
    workers, jobs = {}, {}
    for arm in args.arms:
        workers[arm], jobs[arm] = _prepare(arm, args.name, manifest, args.minutes, resume=resume)
    # The H100 worker's startup_timeout is min(timeout, 1200 seconds).
    reserve = len(jobs) * (args.minutes + min(args.minutes, 20)) * USD_PER_HOUR / 60
    spec = {"release": manifest, "jobs": jobs, "minutes": args.minutes, "reserve_usd": reserve}
    if args.action == "check":
        emit_final_json({**spec, "submitted": False})
        return
    if args.action == "plan":
        emit_final_json({**spec, "plan_digest": digest(spec), "submitted": False})
        return
    if args.execute != digest(spec):
        parser.error("Review the current plan and provide --execute PLAN_DIGEST")
    if args.action == "stage":
        stage(args.root, manifest)
        check_remote(manifest, resume=resume)
        emit_final_json({"staged": manifest["audit"]})
        return
    if args.slots < len(jobs):
        parser.error("Confirm one available H100 slot per selected arm with --slots")
    if args.remaining_usd is None or not math.isfinite(args.remaining_usd) or reserve > min(145, args.remaining_usd):
        parser.error("Confirm remaining shared budget after all reservations")
    check_remote(manifest, [job.job_id for job in workers.values()], resume=resume)
    run = args.root / args.name
    run.mkdir(mode=0o700, exist_ok=False)
    atomic_write_json(run / "intent.json", spec)
    for arm, job in workers.items():
        receipt = _submit(job)
        if (
            not receipt["ok"]
            or receipt["dry_run"]
            or not receipt["provider_job_id"]
            or receipt["job_id"] != f"{args.name}-{arm}"
        ):
            raise SchemaError("Unconfirmed launch. Reconcile provider jobs before any further submission.")
        atomic_write_json(run / f"{arm}.json", receipt)
        emit_final_json(receipt)


if __name__ == "__main__":
    main()
