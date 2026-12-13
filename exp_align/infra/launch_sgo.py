"""Manual, dry-by-default Modal launches for frozen Qwen mining and the offline comparisons."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data.qwen_mining import PILOT, REVISION, check_budget, train_seeds  # noqa: E402
from exp_align.infra import launch_gpu  # noqa: E402
from exp_align.schemas import JOB_ID_PATTERN, SchemaError  # noqa: E402

ARMS = {
    "sft": ("sft", "sft-lora", "qwen/sft", None),
    "reverse": ("self-distill", "self-distill", "qwen/self_distill", "reverse_kl"),
    "grpo": ("grpo/offline", "offline-grpo", "qwen/offline_grpo", None),
    "forward": ("self-distill", "self-distill", "hints/self_distill", "forward_kl"),
}


def command(argv: list[str]) -> list[str]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "train", *ARMS), help="train mines T6 train states")
    p.add_argument("--job-id", required=True)
    p.add_argument("--cohort-id", help="Reuse only to resume the same mining directory with a new job ID")
    p.add_argument("--remaining-usd", type=float, required=True, help="Remaining stage GPU budget after prior jobs")
    p.add_argument("--max-spend-usd", type=float, required=True)
    p.add_argument("--usd-per-hour", type=float, required=True)
    p.add_argument("--timeout-min", type=int, required=True)
    p.add_argument("--review", type=Path, help="Graded T5b review for first tranche, previous T6 review thereafter")
    p.add_argument("--reviewed-pilot", action="store_true")
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--validated-data", action="store_true", help="Confirm validation and human audit for training")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    if not all(math.isfinite(n) and n > 0 for n in (a.remaining_usd, a.max_spend_usd, a.usd_per_hour, a.timeout_min)):
        raise SchemaError("Positive, finite time and spending limits required")
    cohort = a.cohort_id or a.job_id
    if not all(re.fullmatch(JOB_ID_PATTERN, name) for name in (a.job_id, cohort)):
        raise SchemaError("Invalid job or cohort ID")
    common = [
        "--provider",
        "modal",
        "--volume",
        "halo-runs",
        "--gpu",
        "H100",
        "--job-id",
        a.job_id,
        "--timeout-min",
        str(a.timeout_min),
        "--max-spend-usd",
        str(a.max_spend_usd),
        "--usd-per-hour",
        str(a.usd_per_hour),
        "--modal-secret",
        "huggingface-secret",
    ]
    if not a.execute:
        common.append("--dry-run")
    if a.stage in ARMS:
        if a.max_spend_usd > min(a.remaining_usd, 145) or (a.execute and not a.validated_data):
            raise SchemaError("Check remaining T7/T8 allocation and confirm validated, audited training data")
        method, recipe, dataset, loss = ARMS[a.stage]
        cmd = [
            "train",
            *common,
            "--method",
            method,
            "--config",
            f"exp_align/configs/qwen3-4b-mc-{recipe}.yaml",
            "--dataset",
            f"/outputs/datasets/{dataset}.jsonl",
            "--preset",
            "qwen3-4b",
            "--override",
            f"model_revision={REVISION}",
        ]
        if loss:
            cmd.extend(["--override", f"sdpg_loss={loss}"])
        return cmd
    check_budget(a.stage, "modal", a.max_spend_usd, a.remaining_usd)
    child = [
        a.stage,
        "--provider",
        "modal",
        "--job-id",
        a.job_id,
        "--out-dir",
        f"/outputs/mining/{cohort}",
        "--remaining-usd",
        str(a.remaining_usd),
        "--max-spend-usd",
        str(a.max_spend_usd),
        "--execute",
    ]
    count = len(PILOT)
    if a.stage == "train":
        if not a.review:
            raise SchemaError("Provide the graded pilot or previous tranche review")
        record = json.loads(a.review.read_text())
        count = len(train_seeds(record, a.reviewed_pilot, a.seed_start, a.episodes))
        public_fields = (
            "stage",
            "prompt_version",
            "provider",
            "model",
            "revision",
            "verified",
            "seeds",
            "json_rate",
            "wc_reward_spread",
            "rows",
            "coverage",
            "gpu_usd_per_group",
            "verified_successes",
        )
        summary = {k: record[k] for k in public_fields}
        child.extend(
            [
                "--pilot-json",
                json.dumps(summary, separators=(",", ":")),
                "--reviewed-pilot",
                "--episodes",
                str(count),
                "--seed-start",
                str(a.seed_start),
            ]
        )
    elif a.episodes or a.seed_start != 100000:
        raise SchemaError("The 50-state pilot has fixed dev seeds")
    child.extend(["--max-tokens", str(count * 6 * 8192)])
    return ["run", *common, "--script", "exp_align/data/qwen_mining.py", *(f"--arg={arg}" for arg in child)]


if __name__ == "__main__":
    try:
        raise SystemExit(launch_gpu._main(command(sys.argv[1:])))
    except (OSError, KeyError, ValueError, SchemaError) as exc:
        raise SystemExit(f"Launch preflight failed: {exc}") from None
