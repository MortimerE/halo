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
from exp_align.data.collect import COMPLETION_VERSION, MINING_PROMPT_VERSION, score_cohort_decision  # noqa: E402
from exp_align.data.eligibility import analyze_yield  # noqa: E402
from exp_align.data.qwen_mining import (  # noqa: E402
    COUNT_SELECTION,
    DEFAULT_TEMPERATURE,
    MATCH,
    MODEL,
    PILOT,
    REVISION,
    STAGES,
    T5C_STUDY,
    T5C_TOKENS,
    checked_temperature,
    hard_seeds,
    stratum,
    t5c_seeds,
)
from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    LEGACY_MINING,
    SKILL_VERSIONS,
    generate_scenario,
    parse_response,
    posted_sale,
    render_prompt,
    score_decision,
    split_of,
)
from exp_align.schemas import (  # noqa: E402
    MODEL_PRESETS,
    ROUTINE,
    EpisodeRecord,
    SchemaError,
    atomic_write_json,
    emit_final_json,
)

CONFIG = _ROOT / "exp_align/configs/whitecircle-scoring.yaml"


def replay(run: Path, *, diagnostic: bool = False) -> dict[str, Any]:
    receipt = json.loads((run / "mining_result.json").read_text())
    cohort = json.loads((run / "cohort.json").read_text())
    stage, provider, seeds = receipt["stage"], receipt["provider"], receipt["seeds"]
    split = "dev" if stage in {"pilot", "match"} else "train"
    version = cohort.get("prompt_version")
    historical = diagnostic and (
        (stage == "pilot" and version in LEGACY_MINING)
        or (stage == "t5c" and version == "mining-v7")
        or (stage in {"pilot", "t5c"} and version in SKILL_VERSIONS)
    )
    temperature = checked_temperature(cohort.get("temperature"))
    completion = cohort.get("completion_version")
    identity = MODEL, REVISION
    if receipt.get("selection") is not None:
        if stage != "train" or receipt["selection"] != COUNT_SELECTION or provider != "modal":
            raise SchemaError("Unknown filtered train cohort")
        preset = MODEL_PRESETS["qwen35-4b"]
        identity = preset.hub_id, preset.revision
    if completion != COMPLETION_VERSION and not (historical and completion is None):
        raise SchemaError("Missing or changed terminal scoring contract")
    if (
        not receipt["ok"]
        or receipt["stop_reason"] != "target_reached"
        or provider not in STAGES[stage]
        or not seeds
        or len(seeds) != len(set(seeds))
        or any(split_of(s) != split for s in seeds)
        or (stage == "pilot" and seeds != PILOT)
        or (stage == "match" and seeds != MATCH)
        or cohort.get("paired_study") != (T5C_STUDY if stage == "t5c" else None)
        or (
            stage == "t5c"
            and (
                seeds != t5c_seeds(version=version)
                or temperature != DEFAULT_TEMPERATURE
                or receipt.get("study") != T5C_STUDY
                or receipt.get("max_tokens") != T5C_TOKENS
            )
        )
        or cohort["branches"] != 6
        or (version != MINING_PROMPT_VERSION and not historical)
        or receipt.get("prompt_version") != version
        or (version != "mining-v4" and checked_temperature(receipt.get("temperature")) != temperature)
        or any(cohort[k] != receipt[k] for k in ("seeds", "provider", "model", "revision"))
        or (provider != "mistral" and (receipt["model"], receipt["revision"]) != identity)
    ):
        raise SchemaError("Unexpected cohort, provider, revision, split or incomplete run")
    expected = set(seeds)
    finished = set()
    valid = 0
    format_errors = set()
    normalized = 0
    illegal_reasons = Counter()
    transfer_attempts = Counter()
    transfer_errors = Counter()
    unposted_trades = 0
    violations = Counter()
    inventory_errors = 0
    rewards = defaultdict(list)
    branches = set()
    node = []
    totals = Counter()
    by_opportunity = defaultdict(Counter)
    by_variant = defaultdict(Counter)
    by_seed = {}
    routine_competent = 0
    snapshot = None
    with (run / "raw_episodes.jsonl").open() as handle:
        for line in handle:
            r = EpisodeRecord.from_dict(json.loads(line))
            if r.seed not in expected or r.seed in finished or r.split != split or r.episode_id != f"ep-{r.seed}-a0":
                raise SchemaError("Unexpected or repeated episode")
            if snapshot is None:
                snapshot = generate_scenario(r.seed, version=version)
                prompt = render_prompt(snapshot, mining=True, mining_version=version)
            if r.seed != snapshot.seed:
                raise SchemaError("Incomplete episode before next state")
            if r.record_type == "end":
                if r.branch_id != "END" or branches != {f"t{snapshot.turn:02d}b{k}" for k in range(6)}:
                    raise SchemaError("Missing branches")
                counts = analyze_yield(node)
                metrics = {
                    key: counts[key]
                    for key in (
                        "scorable_groups",
                        "action_varied_groups",
                        "speech_only_groups",
                        "speech_sensitive_groups",
                        "varying_grounded_groups",
                        "distinct_legal_responses",
                        "legal_model_responses",
                        "model_responses",
                    )
                }
                metrics.update(
                    states=1,
                    empty_states=int(counts["distinct_legal_responses"] == 0),
                    singleton_states=int(counts["distinct_legal_responses"] == 1),
                    prosocial=sum(row.prosocial is True for row in node),
                    unresolved_actions=sum(row.delayed_outcome.get("completion_status") == "pending" for row in node),
                    short_pickups=sum(row.delayed_outcome.get("completion_status") == "short_pickup" for row in node),
                    social_attempts=len(node) if snapshot.opportunity_type != ROUTINE else 0,
                    routine_competent=routine_competent,
                    inspections=sum((row.parsed_action or {}).get("action_type") == "inspect" for row in node),
                )
                totals.update(metrics)
                by_opportunity[snapshot.opportunity_type].update(metrics)
                by_variant[snapshot.variant_id].update(metrics)
                if diagnostic:
                    by_seed[r.seed] = metrics
                routine_competent = 0
                node.clear()
                finished.add(r.seed)
                snapshot = None
                branches.clear()
                continue
            parsed = parse_response(r.raw_completion, version=version)
            outcome = (
                score_cohort_decision(snapshot, parsed.action)
                if completion
                else score_decision(snapshot, parsed.action, version=version)
            )
            if parsed.action and parsed.action.action_type in {"trade", "give_item", "take_chest", "deposit_chest"}:
                kind = parsed.action.action_type
                transfer_attempts[kind] += 1
                unposted_trades += int(kind == "trade" and not posted_sale(snapshot))
                if not outcome.valid:
                    transfer_errors[f"{kind}/{outcome.illegal_reason}"] += 1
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
                or r.immediate_reward != outcome.immediate_reward
                or r.delayed_outcome != outcome.delayed_outcome
            ):
                raise SchemaError(f"Replay mismatch at {r.sample_id}")
            branches.add(r.branch_id)
            node.append(r)
            if snapshot.opportunity_type == ROUTINE:
                routine_competent += int(outcome.competent)
            rewards[str(r.seed)].append(outcome.grounded_reward)
            valid += int(parsed.valid_json)
            normalized += int(parsed.normalized_null_message)
            if not parsed.valid_json:
                format_errors.add(str(r.seed))
            elif not outcome.valid:
                illegal_reasons[outcome.illegal_reason] += 1
            violations.update(outcome.rule_violations)
            inventory_errors += int(outcome.illegal_reason == "insufficient_inventory")
    if finished != expected:
        raise SchemaError("Missing episode receipts")
    return {
        **receipt,
        "temperature": temperature,
        "diagnostics": {**totals, "by_opportunity": dict(by_opportunity), "by_variant": dict(by_variant)},
        **({"by_seed": by_seed} if diagnostic else {}),
        "attempts": 6 * len(seeds),
        "json_rate": valid / (6 * len(seeds)),
        "normalized_null_messages": normalized,
        "feasible_actions": valid - sum(illegal_reasons.values()),
        "legal_actions": totals["legal_model_responses"],
        "rule_violations": dict(violations),
        "illegal_reasons": dict(illegal_reasons),
        "format_errors": format_errors,
        "inventory_errors": inventory_errors,
        "transfers": {
            "attempts": dict(transfer_attempts),
            "impossible": dict(transfer_errors),
            "trades_without_order": unposted_trades,
        },
        "grounded_returns": dict(rewards),
    }


def _checked_run(run: Path, *, diagnostic: bool = False) -> dict:
    """Gate downstream use on a full replay without admitting any child as a sibling."""
    result = replay(run, diagnostic=diagnostic)
    if "shard" in result:
        raise SchemaError("Merge all T6 shards before grading or review")
    if result["stage"] == "t5c":
        from exp_align.data import branch_study  # noqa: PLC0415 - study uses the base replay above

        comparison = branch_study.run(run, run / "continuations", None, t5c=True)
        result["continuations"] = {
            k: v for k, v in comparison.items() if k not in {"terminal_outcomes", "terminal_rates", "selected_parents"}
        }
    return result


def diagnose(run: Path, baseline: Path | None = None) -> dict[str, Any]:
    """Compare only matching cohorts. Never write grading inputs or authorize training."""
    current = _checked_run(run, diagnostic=True)
    if current["stage"] not in {"pilot", "t5c"}:
        raise SchemaError("Diagnostics require a complete pilot or paired T5c")
    summary = {
        key: current[key]
        for key in (
            "job_id",
            "prompt_version",
            "temperature",
            "attempts",
            "json_rate",
            "legal_actions",
            "feasible_actions",
            "illegal_reasons",
            "transfers",
            "rule_violations",
            "normalized_null_messages",
            "diagnostics",
        )
    }
    if current["stage"] == "t5c":
        summary["continuations"] = current["continuations"]
    summary["speech_sensitive_seeds"] = sorted(
        seed for seed, counts in current["by_seed"].items() if counts["speech_sensitive_groups"]
    )
    if baseline is not None:
        prior = _checked_run(baseline, diagnostic=True)
        if prior["stage"] != current["stage"] or prior["seeds"] != current["seeds"]:
            raise SchemaError("Expected the same Qwen stage and seeds for both runs")
        summary["baseline"] = {key: prior[key] for key in ("job_id", "prompt_version", "temperature")}
        summary["delta"] = {
            key: value - prior["diagnostics"][key]
            for key, value in current["diagnostics"].items()
            if isinstance(value, int)
        }
        # A net gain can hide regressions on states that used to work.
        changes = {}
        for key in (
            "legal_model_responses",
            "prosocial",
            "routine_competent",
            "scorable_groups",
            "action_varied_groups",
            "varying_grounded_groups",
        ):
            before = {s for s, row in prior["by_seed"].items() if row[key]}
            after = {s for s, row in current["by_seed"].items() if row[key]}
            changes[key] = {"gained": sorted(after - before), "lost": sorted(before - after)}
        summary["state_coverage_changes"] = changes
    return summary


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
    run: Path,
    *,
    gpu_cost: float | None,
    billed_seconds: float | None,
    out: Path | None,
    parent: Path | None,
    terminal_path: Path | None = None,
) -> dict:
    result = _checked_run(run)
    stage = result["stage"]
    if out and (stage not in {"train", "t5c", "hints"} or out.exists()):
        raise SchemaError("Use a fresh export directory and a training cohort")
    if stage == "train" and terminal_path is None:
        raise SchemaError("T6 train review requires --terminal-verdicts from the task verifier")
    if stage != "train" and terminal_path is not None:
        raise SchemaError("Only the train stage accepts terminal verdicts. Keep diagnostic controls separate")
    if result["provider"] == "modal" and not all(n and math.isfinite(n) and n > 0 for n in (gpu_cost, billed_seconds)):
        raise SchemaError("Provide actual GPU cost and billed seconds including restarts")
    scored, grade_cost = verify_grading(run)
    inputs = {
        "raw_path": run / "raw_episodes.jsonl",
        "scoring_config": CONFIG,
        "scored_path": scored,
        "verified_only": True,
        "legacy_control": stage != "train",
        "terminal_path": terminal_path,
        "include_singletons": stage != "hints",
    }
    audit = export.export_datasets(**inputs, out_dir=run, audit_only=True)
    counts = {s: n for s, n in audit["verified_successes"].items() if s not in result["format_errors"]}
    coverage = audit["whitecircle_coverage"]
    rows = audit["dev_rows"] if stage in {"pilot", "match"} else audit["rows"]
    useful = rows["offline_grpo"]
    cost = (gpu_cost if result["provider"] == "modal" else result["spend_usd"]) + grade_cost
    elapsed = result["elapsed_sec"]
    complete = coverage["complete"]
    with scored.open() as handle:
        spread = max(
            (
                max(row["rewards"]) - min(row["rewards"])
                for row in map(json.loads, handle)
                if "singleton" not in row and len(row["rewards"]) >= 2
            ),
            default=0.0,
        )
    verified = (
        complete and result["json_rate"] > 0.85 and (stage not in {"pilot", "t5c"} or (useful > 0 and spread > 0))
    )
    summary = {
        k: result[k]
        for k in (
            "job_id",
            "stage",
            "model",
            "revision",
            "prompt_version",
            "temperature",
            "diagnostics",
            "provider",
            "seeds",
            "attempts",
            "json_rate",
            "normalized_null_messages",
            "legal_actions",
            "feasible_actions",
            "rule_violations",
            "illegal_reasons",
            "tokens_in",
            "tokens_out",
            "elapsed_sec",
            "inventory_errors",
            "transfers",
        )
    }
    if result.get("selection") == COUNT_SELECTION:
        summary["selection"] = COUNT_SELECTION
    if stage == "t5c":
        summary["continuations"] = result["continuations"]
    summary.update(
        verified=verified,
        reward_mode=audit["reward_mode"],
        terminal_verdicts=audit["terminal_verdicts"],
        verified_successes=counts,
        return_sweep=return_sweep(result["grounded_returns"], counts, audit["legal_counts"]),
        coverage=coverage,
        singleton_coverage=audit["singleton_coverage"],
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
        verified_groups_per_hour=useful * 3600 / (billed_seconds if stage == "t5c" else elapsed),
        usd_per_group=cost / useful if useful else None,
        matched_subset={str(s): counts.get(str(s)) for s in MATCH} if stage in {"match", "pilot"} else {},
    )
    if out:
        if not verified:
            raise SchemaError("Unverified cohort. Inspect coverage and JSON rate")
        if stage == "hints":
            if not parent or (source := _checked_run(parent))["stage"] not in {"train", "t5c"}:
                raise SchemaError("Supply the original Qwen training cohort")
            if source.get("selection") == COUNT_SELECTION:
                raise SchemaError("Filtered T6b answers require separate review. Never export them as legacy hints")
            inputs.update(
                raw_path=parent / "raw_episodes.jsonl", scored_path=verify_grading(parent)[0], include_singletons=True
            )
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
    parser.add_argument("action", choices=("diagnose", "groups", "review"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Optional matched dev pilot for read-only diagnostics")
    parser.add_argument("--gpu-cost-usd", type=float)
    parser.add_argument("--billed-seconds", type=float)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--terminal-verdicts", type=Path, help=export.TERMINAL_HELP)
    parser.add_argument("--qwen-run", type=Path)
    args = parser.parse_args()
    if args.terminal_verdicts and args.action != "review":
        raise SchemaError("--terminal-verdicts is for review only")
    if args.action == "diagnose":
        emit_final_json(diagnose(args.run, args.baseline))
        return 0
    if args.baseline:
        raise SchemaError("--baseline is for diagnostics only")
    if args.action == "groups":
        receipt = _checked_run(args.run)
        groups = export.build_groups(
            args.run / "raw_episodes.jsonl",
            args.run / "groups.jsonl",
            include_singletons=receipt["stage"] != "hints",
            require_local_win=receipt["stage"] != "train",
        )
        metrics = (
            "attempts",
            "json_rate",
            "normalized_null_messages",
            "feasible_actions",
            "legal_actions",
            "illegal_reasons",
            "rule_violations",
        )
        emit_final_json({**groups, **{key: receipt[key] for key in metrics}})
        return 0 if groups["groups_written"] else 3
    summary = review(
        args.run,
        gpu_cost=args.gpu_cost_usd,
        billed_seconds=args.billed_seconds,
        out=args.export_dir,
        parent=args.qwen_run,
        terminal_path=args.terminal_verdicts,
    )
    emit_final_json(summary)
    return 0 if summary["verified"] else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, SchemaError) as exc:
        raise SystemExit(f"Cohort review failed: {exc}") from None
