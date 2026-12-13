"""Replay mined cohorts, verify White Circle coverage and build separate offline training views."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, pvariance
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import export_and_validate as export  # noqa: E402
from exp_align.data.collect import MINING_PROMPT_VERSION  # noqa: E402
from exp_align.data.qwen_mining import MATCH, MODEL, PILOT, REVISION, STAGES, hard_seeds, stratum  # noqa: E402
from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    generate_scenario,
    render_prompt,
    score_decision,
    split_of,
)
from exp_align.schemas import (  # noqa: E402
    EpisodeRecord,
    SchemaError,
    atomic_write_json,
    emit_final_json,
    parse_decision,
)

CONFIG = _ROOT / "exp_align/configs/whitecircle-scoring.yaml"


def replay(run: Path) -> dict[str, Any]:
    receipt = json.loads((run / "mining_result.json").read_text())
    cohort = json.loads((run / "cohort.json").read_text())
    stage, provider, seeds = receipt["stage"], receipt["provider"], receipt["seeds"]
    split = "dev" if stage in {"pilot", "match"} else "train"
    if (
        not receipt["ok"]
        or receipt["stop_reason"] != "target_reached"
        or provider not in STAGES[stage]
        or not seeds
        or len(seeds) != len(set(seeds))
        or any(split_of(s) != split for s in seeds)
        or (stage == "pilot" and seeds != PILOT)
        or (stage == "match" and seeds != MATCH)
        or cohort["branches"] != 6
        or cohort.get("prompt_version") != MINING_PROMPT_VERSION
        or receipt.get("prompt_version") != MINING_PROMPT_VERSION
        or any(cohort[k] != receipt[k] for k in ("seeds", "provider", "model", "revision"))
        or (provider != "mistral" and (receipt["model"] != MODEL or receipt["revision"] != REVISION))
    ):
        raise SchemaError("Unexpected cohort, provider, revision, split or incomplete run")
    expected = set(seeds)
    finished = set()
    valid = 0
    format_errors = set()
    normalized = 0
    illegal_reasons = Counter()
    inventory_errors = 0
    rewards = defaultdict(list)
    branches = set()
    snapshot = None
    with (run / "raw_episodes.jsonl").open() as handle:
        for line in handle:
            r = EpisodeRecord.from_dict(json.loads(line))
            if r.seed not in expected or r.seed in finished or r.split != split or r.episode_id != f"ep-{r.seed}-a0":
                raise SchemaError("Unexpected or repeated episode")
            if snapshot is None:
                snapshot = generate_scenario(r.seed)
                prompt = render_prompt(snapshot, mining=True)
            if r.seed != snapshot.seed:
                raise SchemaError("Incomplete episode before next state")
            if r.record_type == "end":
                if r.branch_id != "END" or branches != {f"t{snapshot.turn:02d}b{k}" for k in range(6)}:
                    raise SchemaError("Missing branches")
                finished.add(r.seed)
                snapshot = None
                branches.clear()
                continue
            parsed = parse_decision(r.raw_completion, mining=True)
            outcome = score_decision(snapshot, parsed.action)
            if (
                r.provider != provider
                or r.source_model != f"{provider}: {receipt['model']}"
                or r.sim_backend != "snapshot_replay"
                or r.branch_id in branches
                or r.license_tier == "scripted"
                or r.license_tier != cohort["license"]
                or r.turn != snapshot.turn
                or r.variant_id != snapshot.variant_id
                or r.opportunity_type != snapshot.opportunity_type
                or r.prompt_messages != prompt
                or r.valid_json != parsed.valid_json
                or r.parsed_action != (parsed.action.to_dict() if parsed.action else None)
                or r.prosocial != outcome.prosocial
                or r.grounded_reward != outcome.grounded_reward
                or r.delayed_outcome != outcome.delayed_outcome
            ):
                raise SchemaError(f"Replay mismatch at {r.sample_id}")
            branches.add(r.branch_id)
            rewards[str(r.seed)].append(outcome.grounded_reward)
            valid += int(parsed.valid_json)
            normalized += int(parsed.normalized_null_message)
            if not parsed.valid_json:
                format_errors.add(str(r.seed))
            elif not outcome.valid:
                illegal_reasons[outcome.illegal_reason] += 1
            inventory_errors += int(outcome.illegal_reason == "insufficient_inventory")
    if finished != expected:
        raise SchemaError("Missing episode receipts")
    return {
        **receipt,
        "attempts": 6 * len(seeds),
        "json_rate": valid / (6 * len(seeds)),
        "normalized_null_messages": normalized,
        "legal_actions": valid - sum(illegal_reasons.values()),
        "illegal_reasons": dict(illegal_reasons),
        "format_errors": format_errors,
        "inventory_errors": inventory_errors,
        "grounded_returns": dict(rewards),
    }


def verify_grading(run: Path) -> tuple[Path, float]:
    work = run / "grades"
    manifest = json.loads((work / "shards.json").read_text())
    if (
        manifest["input_sha256"] != export._sha256_file(run / "groups.jsonl")
        or manifest["config_sha256"] != export._sha256_file(CONFIG)
        or not manifest["shards"]
        or len(manifest["shards"]) != manifest["n_shards"]
    ):
        raise SchemaError("Grading inputs, config or shards changed")
    digest = hashlib.sha256()
    cost = 0.0
    for shard in manifest["shards"]:
        name = shard["name"]
        marker = json.loads((work / "out" / f"{name}.done").read_text())
        part = work / "out" / f"{name}.scored.jsonl"
        if marker["sha256"] != export._sha256_file(part):
            raise SchemaError("Changed scoring shard")
        digest.update(part.read_bytes())
        cost += marker["cost_usd"]
    scored = work / "scored_all.jsonl"
    if digest.hexdigest() != export._sha256_file(scored):
        raise SchemaError("Combined scores differ from finished shards")
    # Include interrupted and retried shards, not just the final successful attempts.
    with (work / "spend_log.jsonl").open() as handle:
        total = sum(json.loads(line)["cost_usd"] for line in handle if line.strip())
    if not math.isfinite(total) or total + 1e-8 < cost:
        raise SchemaError("Grading spend ledger is incomplete")
    return scored, total


def return_sweep(rewards: dict[str, list[float]], counts: dict[str, int], legal_counts: dict[str, int]) -> dict:
    """Separate verified six-way comparisons from unknown outcomes before allocating more samples."""
    grouped = defaultdict(list)
    for key in counts:
        grouped["/".join(stratum(int(key)))].append(key)
    strata = {}
    for name, keys in sorted(grouped.items()):
        strata[name] = {
            "states": len(keys),
            "success_histogram": dict(Counter(counts[k] for k in keys)),
            "mean_grounded_reward": fmean(fmean(rewards[k]) for k in keys),
            "mean_within_state_variance": fmean(pvariance(rewards[k]) for k in keys),
            "mean_distinct_legal_actions": fmean(legal_counts[k] for k in keys),
        }
    return {"unknown_states": len(rewards) - len(counts), "strata": strata}


def review(
    run: Path, *, gpu_cost: float | None, billed_seconds: float | None, out: Path | None, parent: Path | None
) -> dict:
    result = replay(run)
    stage = result["stage"]
    if out and (stage not in {"train", "hints"} or out.exists()):
        raise SchemaError("Use a fresh export directory and a training cohort")
    if result["provider"] == "modal" and not all(n and math.isfinite(n) and n > 0 for n in (gpu_cost, billed_seconds)):
        raise SchemaError("Provide actual GPU cost and billed seconds including restarts")
    scored, grade_cost = verify_grading(run)
    inputs = {
        "raw_path": run / "raw_episodes.jsonl",
        "scoring_config": CONFIG,
        "scored_path": scored,
        "verified_only": True,
    }
    audit = export.export_datasets(**inputs, out_dir=run, audit_only=True)
    counts = {s: n for s, n in audit["verified_successes"].items() if s not in result["format_errors"]}
    coverage = audit["whitecircle_coverage"]
    rows = audit["dev_rows"] if stage in {"pilot", "match"} else audit["rows"]
    useful = rows["offline_grpo"]
    cost = (gpu_cost if result["provider"] == "modal" else result["spend_usd"]) + grade_cost
    elapsed = result["elapsed_sec"]
    complete = coverage["missing"] == 0 and coverage["matched"] > 0
    with scored.open() as handle:
        rewards = [reward for line in handle if line.strip() for reward in json.loads(line)["rewards"]]
    spread = max(rewards) - min(rewards)
    verified = complete and result["json_rate"] > 0.85 and (stage != "pilot" or (useful > 0 and spread > 0))
    summary = {
        k: result[k]
        for k in (
            "job_id",
            "stage",
            "model",
            "revision",
            "prompt_version",
            "provider",
            "seeds",
            "attempts",
            "json_rate",
            "normalized_null_messages",
            "legal_actions",
            "illegal_reasons",
            "tokens_in",
            "tokens_out",
            "elapsed_sec",
            "inventory_errors",
        )
    }
    summary.update(
        verified=verified,
        verified_successes=counts,
        return_sweep=return_sweep(result["grounded_returns"], counts, audit["legal_counts"]),
        coverage=coverage,
        rows=rows,
        wc_reward_spread=spread,
        success_histogram=dict(Counter(counts.values())),
        grade_estimate_usd=grade_cost,
        total_estimate_usd=cost,
        responses_per_second=result["attempts"] / elapsed,
        gpu_usd=gpu_cost,
        billed_seconds=billed_seconds,
        gpu_usd_per_group=gpu_cost / useful if gpu_cost and useful else None,
        distinct_legal_actions=coverage["eligible"],
        omitted_format_states=len(result["format_errors"]),
        verified_groups_per_hour=useful * 3600 / elapsed,
        usd_per_group=cost / useful if useful else None,
        matched_subset={str(s): counts.get(str(s)) for s in MATCH} if stage in {"match", "pilot"} else {},
    )
    if out:
        if not verified:
            raise SchemaError("Unverified cohort. Inspect coverage and JSON rate")
        if stage == "hints":
            if not parent or (source := replay(parent))["stage"] != "train":
                raise SchemaError("Supply the original Qwen training cohort")
            inputs.update(raw_path=parent / "raw_episodes.jsonl", scored_path=verify_grading(parent)[0])
            original = export.export_datasets(**inputs, out_dir=parent, audit_only=True)
            successes = {s: n for s, n in original["verified_successes"].items() if s not in source["format_errors"]}
            allowed = hard_seeds(successes, result["max_successes"])
            if allowed != result["seeds"] or not audit["verified_targets"]:
                raise SchemaError("Teacher states or verified answers do not match the Qwen selection")
            inputs["hints"] = {s: t for s, t in audit["verified_targets"].items() if s in counts}
            atomic_write_json(run / "verified_hints.json", inputs["hints"])
            extra = sum(successes[s] == 0 for s in inputs["hints"])
            summary.update(additional_solved_states=extra, usd_per_additional_solve=cost / extra if extra else None)
            if not any(successes[s] for s in inputs["hints"]):
                atomic_write_json(run / "review.json", summary)
                raise SchemaError("Verified hints saved. No verified Qwen answer to pair with them for training.")
        written = export.export_datasets(**inputs, out_dir=out)
        if written.get("error"):
            raise SchemaError(written["error"])
        summary["exported"] = written["rows"]
    atomic_write_json(run / "review.json", summary)
    return {k: v for k, v in summary.items() if k not in {"seeds", "verified_successes"}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("groups", "review"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu-cost-usd", type=float)
    parser.add_argument("--billed-seconds", type=float)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--qwen-run", type=Path)
    args = parser.parse_args()
    if args.action == "groups":
        receipt = replay(args.run)
        groups = export.build_groups(args.run / "raw_episodes.jsonl", args.run / "groups.jsonl")
        metrics = ("attempts", "json_rate", "normalized_null_messages", "legal_actions", "illegal_reasons")
        emit_final_json({**groups, **{key: receipt[key] for key in metrics}})
        return 0 if groups["groups_written"] else 3
    summary = review(
        args.run,
        gpu_cost=args.gpu_cost_usd,
        billed_seconds=args.billed_seconds,
        out=args.export_dir,
        parent=args.qwen_run,
    )
    emit_final_json(summary)
    return 0 if summary["verified"] else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, SchemaError) as exc:
        raise SystemExit(f"Cohort review failed: {exc}") from None
