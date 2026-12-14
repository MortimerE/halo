"""Stage one audited dataset and submit selected independent Qwen3.5 training arms."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from exp_align.data import export_and_validate as export
from exp_align.environments.minecraft.verification import digest
from exp_align.infra import launch_gpu, launch_sgo, t4b
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json
from exp_align.sprint.release import SCHEMAS

ARMS = {"a1": "sft", "a2": "reverse", "a3": "grpo"}


def command(arm, name, audit, rows, minutes, *, dry=True):
    if not re.fullmatch("[a-z][a-z0-9-]{0,35}", name) or not re.fullmatch("[a-f0-9]{64}", audit):
        raise SchemaError("Invalid wave name or dataset identity")
    if type(rows) is not int or rows < 1 or minutes < 1:
        raise SchemaError("Empty training view or budget")
    method, recipe, dataset, loss = launch_sgo.ARMS[ARMS[arm]]
    view = dataset.split("/")[-1]
    steps = 2 * math.ceil(rows / 16)
    cmd = [
        "train",
        "--provider",
        "modal",
        "--volume",
        t4b.VOLUME,
        "--gpu",
        "H100",
        "--modal-secret",
        "none",
        "--job-id",
        f"{name}-{arm}",
        "--timeout-min",
        str(minutes),
        "--usd-per-hour",
        "6",
        "--max-spend-usd",
        str(minutes / 10),
        "--method",
        method,
        "--config",
        f"exp_align/configs/qwen3-4b-mc-{recipe}.yaml",
        "--preset",
        "qwen35-4b",
        "--dataset",
        f"/outputs/datasets/{audit}/{view}.jsonl",
        "--override",
        f"model_revision={t4b.REVISION}",
        "--override",
        "test_size=0",
        "--override",
        f"warmup_steps={min(16, steps // 10)}",
        "--override",
        f"save_steps={min(25, max(1, steps // 2))}",
    ]
    if loss:
        cmd.extend(["--override", f"sdpg_loss={loss}"])
    if dry:
        cmd.append("--dry-run")
    return cmd


def verify(root):
    manifest = json.loads((root / "release.json").read_text())
    review = json.loads((root / "review.json").read_text())
    data = review["data"]
    if manifest["revision"] != t4b.REVISION or digest([data, review["completion_lengths"]]) != manifest["audit"]:
        raise SchemaError("Stale release or audit")
    if not data["summary"]["quota_met"] or set(manifest["files"]) != {name for name in SCHEMAS if data[name]}:
        raise SchemaError("Incomplete release manifest")
    for name, info in manifest["files"].items():
        if name not in ("sft", "self_distill", "offline_grpo"):
            raise SchemaError("Unknown training view")
        path = root / f"{name}.jsonl"
        for row in data[name]:
            SCHEMAS[name].from_dict(row)
        if (
            info["sha256"] != export._sha256_file(path)
            or info["rows"] != len(data[name])
            or [json.loads(line) for line in path.read_text().splitlines()] != data[name]
        ):
            raise SchemaError("Training inputs changed after audit")
    return manifest


def stage(root, manifest):
    volume = t4b.live.study.sdk().Volume.from_name(t4b.VOLUME)
    base = f"/datasets/{manifest['audit']}"
    with volume.batch_upload() as batch:
        for name in manifest["files"]:
            batch.put_file(root / f"{name}.jsonl", f"{base}/{name}.jsonl")


def check_remote(manifest):
    volume = t4b.live.study.sdk().Volume.from_name(t4b.VOLUME)
    for name, info in manifest["files"].items():
        h = hashlib.sha256()
        for chunk in volume.read_file(f"/datasets/{manifest['audit']}/{name}.jsonl"):
            h.update(chunk)
        if h.hexdigest() != info["sha256"]:
            raise SchemaError("Staged dataset changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "stage", "launch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--execute")
    args = parser.parse_args()
    manifest = verify(args.root)
    calls = {}
    if len(set(args.arms)) != len(args.arms):
        parser.error("Duplicate arm")
    for arm in args.arms:
        view = launch_sgo.ARMS[ARMS[arm]][2].split("/")[-1]
        if view not in manifest["files"]:
            parser.error(f"Missing {view}. Select eligible arms explicitly.")
        cmd = command(arm, args.name, manifest["audit"], manifest["files"][view]["rows"], args.minutes)
        receipt = t4b._cli("exp_align.infra.launch_gpu", cmd)
        if not receipt["ok"] or not receipt["dry_run"]:
            raise SchemaError("Training preflight failed")
        calls[arm] = cmd[:-1]
    reserve = len(calls) * (args.minutes + 10) / 10
    recipes = {
        arm: digest(launch_gpu.render_config(Path(cmd[cmd.index("--config")+1]),preset="qwen35-4b",
            dataset=cmd[cmd.index("--dataset")+1],output_job_id=cmd[cmd.index("--job-id")+1]))
        for arm,cmd in calls.items()
    }
    spec = {"release": manifest, "commands": calls, "recipes":recipes, "reserve_usd": reserve}
    if args.action == "plan":
        emit_final_json({**spec, "plan_digest": digest(spec), "submitted": False})
        return
    if args.execute != digest(spec):
        parser.error("Review the current plan and provide --execute PLAN_DIGEST")
    if args.action == "stage":
        stage(args.root, manifest)
        check_remote(manifest)
        emit_final_json({"staged": manifest["audit"]})
        return
    if args.remaining_usd is None or not math.isfinite(args.remaining_usd) or reserve > min(145, args.remaining_usd):
        parser.error("Confirm remaining shared budget after all reservations")
    check_remote(manifest)
    run = args.root / args.name
    run.mkdir(mode=0o700, exist_ok=False)
    atomic_write_json(run / "intent.json", spec)
    for arm, cmd in calls.items():
        receipt = t4b._cli("exp_align.infra.launch_gpu", cmd)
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
