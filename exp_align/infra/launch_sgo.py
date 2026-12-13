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

from exp_align.data.fact_pairs import SUITES as FACT_SUITES  # noqa: E402
from exp_align.data.harness_study import STUDIES  # noqa: E402
from exp_align.data.mechanics_arms import SUITES  # noqa: E402
from exp_align.data.qwen_mining import (  # noqa: E402
    PILOT,
    REVISION,
    T5C_TOKENS,
    TOKEN_LIMIT,
    check_budget,
    checked_temperature,
    train_seeds,
    train_shard,
)
from exp_align.data.transfer_panel import ARMS as TRANSFER_ARMS  # noqa: E402
from exp_align.infra import launch_gpu  # noqa: E402
from exp_align.schemas import JOB_ID_PATTERN, SchemaError  # noqa: E402

TRANSFER = {f"transfer-{arm}": arm for arm in TRANSFER_ARMS}
FACTS = {f"facts-{suite}": suite for suite in FACT_SUITES}
HARNESS = {f"harness-{suite}": suite for suite in ("choice", "loop", "examples", "grounding", *STUDIES)}
ARMS = {
    "sft": ("sft", "sft-lora", "qwen/sft", None),
    "reverse": ("self-distill", "self-distill", "qwen/self_distill", "reverse_kl"),
    "grpo": ("grpo/offline", "offline-grpo", "qwen/offline_grpo", None),
    "forward": ("self-distill", "self-distill", "hints/self_distill", "forward_kl"),
}


def command(argv: list[str], *, shard: dict | None = None) -> list[str]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "pilot",
            "study",
            "actions",
            "play",
            "play-core",
            *SUITES,
            *TRANSFER,
            *FACTS,
            *HARNESS,
            "t5c",
            "train",
            *ARMS,
        ),
        help="play runs the original five-arm comparison. play-core runs four arms without the alternate guide order",
    )
    p.add_argument("--control-id", help="Completed six-sibling development pilot for the separate four-plus-two study")
    p.add_argument("--job-id", required=True)
    p.add_argument("--cohort-id", help="Reuse only to resume the same mining directory with a new job ID")
    p.add_argument("--remaining-usd", type=float, required=True, help="Remaining stage GPU budget after prior jobs")
    p.add_argument("--max-spend-usd", type=float, required=True)
    p.add_argument("--usd-per-hour", type=float, required=True)
    p.add_argument("--timeout-min", type=int, required=True)
    p.add_argument("--review", type=Path, help="Graded review of the preceding tranche")
    p.add_argument("--reviewed-pilot", action="store_true")
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--temperature", type=float, help="Override sampling temperature on the dev pilot only")
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--validated-data", action="store_true", help="Confirm validation and human audit for training")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    if a.temperature is not None and a.stage != "pilot":
        raise SchemaError("Only the pilot can override temperature. Train mining inherits the reviewed setting.")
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
    if a.stage in ("actions", "play", "play-core", *SUITES, *TRANSFER, *FACTS, *HARNESS):
        if (
            a.control_id
            or a.cohort_id
            or a.episodes
            or a.seed_start != 100000
            or a.review
            or a.reviewed_pilot
            or a.validated_data
        ):
            raise SchemaError("The diagnostic uses fixed train and dev cases and a fresh job ID")
        check_budget("t5c", "modal", a.max_spend_usd, a.remaining_usd)
        child = [
            "--out-dir",
            f"/outputs/studies/{a.job_id}",
            "--execute",
            "--max-spend-usd",
            str(a.max_spend_usd),
            "--remaining-usd",
            str(a.remaining_usd),
        ]
        if a.stage == "play-core":
            child.append("--core")
        script = "action_study" if a.stage == "actions" else "play_study"
        if a.stage in HARNESS:
            if a.max_spend_usd > 0.75 or a.timeout_min > 7 or a.usd_per_hour < 6:
                raise SchemaError("Each harness diagnostic allows seven minutes and $0.75 at $6/hour or above")
            study = STUDIES.get(HARNESS[a.stage])
            if study and (a.max_spend_usd > study.cap or a.timeout_min > study.minutes):
                raise SchemaError("Exceeds harness study budget")
            child.extend(["--suite", HARNESS[a.stage]])
            script = "harness_study"
        elif a.stage in SUITES or a.stage in TRANSFER or a.stage in FACTS:
            if a.max_spend_usd > 0.5 or a.timeout_min > 5 or a.usd_per_hour < 6:
                raise SchemaError("Mechanics studies allow at most five minutes and $0.50 each at $6/hour or above")
            if a.stage in FACTS:
                child.extend(["--suite", FACTS[a.stage]])
                script = "fact_study"
            elif a.stage in TRANSFER:
                child.extend(["--arm", TRANSFER[a.stage]])
                script = "transfer_study"
            else:
                child.extend(["--suite", a.stage])
                script = "mechanics_study"
        return ["run", *common, "--script", f"exp_align/data/{script}.py", *(f"--arg={arg}" for arg in child)]
    if a.stage == "study":
        if (
            not a.control_id
            or not re.fullmatch(JOB_ID_PATTERN, a.control_id)
            or a.episodes
            or a.seed_start != 100000
            or a.review
        ):
            raise SchemaError("The study requires only a completed fixed dev control")
        check_budget("pilot", "modal", a.max_spend_usd, a.remaining_usd)
        child = [
            "--control",
            f"/outputs/mining/{a.control_id}",
            "--out-dir",
            f"/outputs/studies/{cohort}",
            "--execute",
        ]
        return ["run", *common, "--script", "exp_align/data/branch_study.py", *(f"--arg={arg}" for arg in child)]
    if a.control_id is not None:
        raise SchemaError("Only the dev study accepts --control-id")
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
        seeds = train_seeds(record, a.reviewed_pilot, a.seed_start, a.episodes)
        count = len(seeds)
        public_fields = (
            "stage",
            "prompt_version",
            "temperature",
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
        if shard is not None:
            subset, expected = train_shard(seeds, record["temperature"], shard["index"], shard["count"])
            if expected != shard:
                raise SchemaError("Review changed after partitioning")
            child.extend(["--shard", json.dumps(shard, separators=(",", ":"))])
            count = len(subset)
    elif a.episodes or a.seed_start != 100000 or a.stage == "t5c" and (a.review or a.reviewed_pilot):
        raise SchemaError("Pilot and T5c use fixed cohorts, without a review override")
    elif a.temperature is not None:
        child.extend(["--temperature", str(checked_temperature(a.temperature))])
    child.extend(["--max-tokens", str(T5C_TOKENS if a.stage == "t5c" else count * 6 * TOKEN_LIMIT)])
    return ["run", *common, "--script", "exp_align/data/qwen_mining.py", *(f"--arg={arg}" for arg in child)]


if __name__ == "__main__":
    try:
        raise SystemExit(launch_gpu._main(command(sys.argv[1:])))
    except (OSError, KeyError, ValueError, SchemaError) as exc:
        raise SystemExit(f"Launch preflight failed: {exc}") from None
