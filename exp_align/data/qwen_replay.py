"""Check the original Qwen cohort and its recorded decisions before grading or export."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from exp_align.data.collect import COMPLETION_VERSION, MINING_PROMPT_VERSION, score_cohort_decision
from exp_align.data.eligibility import analyze_yield
from exp_align.data.qwen_mining import (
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
    t5c_seeds,
)
from exp_align.environments.minecraft.scenarios import (
    LEGACY_MINING,
    SKILL_VERSIONS,
    generate_scenario,
    parse_response,
    posted_sale,
    render_prompt,
    score_decision,
    split_of,
)
from exp_align.schemas import (
    MODEL_PRESETS,
    ROUTINE,
    EpisodeRecord,
    SchemaError,
)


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
