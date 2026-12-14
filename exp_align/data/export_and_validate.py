"""Group builder, Halo dataset exporter (SFT/SDPG/Offline-GRPO), pre-flight validator, and policy checker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

try:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
except ImportError:
    AutoTokenizer = None

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.data import t6_static  # noqa: E402
from exp_align.data.eligibility import (  # noqa: E402
    GOLDILOCKS_MAX_RATE,
    GOLDILOCKS_MIN_GROUP_SIZE,
    GOLDILOCKS_MIN_RATE,
    KEEP_INVALID_NEGATIVES,
    MAX_COMPLETION_CHARS,
    SFT_MIN_REWARD,
    Branch,
    Selection,
    group_model_records,
    grpo_candidates,
    has_reward_spread,
    is_scripted_source,
    prepare_branches,
    select_targets,
    terminal_singleton,
)
from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    STATE_MARKER,
    generate_scenario,
    parse_response,
    prosocial_reference,
    render_prompt,
    score_decision,
    selfish_reference,
    split_of,
)
from exp_align.eval.panels import PanelSizes, dump_prompts  # noqa: E402
from exp_align.infra._yaml_utils import load_yaml_dict  # noqa: E402
from exp_align.infra.launch_gpu import render_config  # noqa: E402
from exp_align.schemas import (  # noqa: E402
    MODEL_PRESETS,
    ROUTINE,
    SCHEMA_VERSION,
    DecisionAction,
    EpisodeRecord,
    OfflineGrpoRow,
    RowMeta,
    SchemaError,
    SelfDistillRow,
    SftRow,
    atomic_write_json,
    canonical_decision_json,
    emit_final_json,
    validate_messages,
)

ANSWER_TEMPLATE: Final = "{canonical} | outcome: delayed={delayed} reward={reward:.2f}"
# Room for the action JSON, its outcome and the scenario's hindsight sentence (<= 240 chars) without clipping.
ANSWER_MAX_CHARS: Final = 800
TERMINAL_HELP: Final = (
    "T6 snapshot verdicts must exactly match deterministic replay. Keep raw_episodes.jsonl, cohort.json "
    "and mining_result.json together in the original run directory. Use mixed release for PaperMC."
)
DEFAULT_HINT_TEMPLATE: Final = (
    "\n[Hint] The correct answer is: {answer}. Do NOT state that you were given the answer.\n"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _training_hashes(directory: Path) -> dict[str, str]:
    """Cover the seven files used to stage the three training arms."""
    files = [directory / "audit_sample_100.jsonl"]
    for view in ("sft", "self_distill", "offline_grpo"):
        files.extend((directory / f"{view}.jsonl", directory / f"{view}.meta.jsonl"))
    return {p.name: _sha256_file(p) for p in files if p.is_file()}


def confidence_of(rewards: Sequence[float]) -> float:
    """Compute bounded self-distillation confidence in [0, 1]."""
    if len(rewards) <= 1:
        return 0.5
    sorted_r = sorted(rewards, reverse=True)
    best = sorted_r[0]
    others_mean = sum(sorted_r[1:]) / len(sorted_r[1:])
    return round(min(1.0, max(0.0, 0.5 + 0.5 * (best - others_mean))), 4)


def _read_model_nodes(raw_path: Path) -> tuple[dict[tuple[str, int], list[EpisodeRecord]], int]:
    with raw_path.open(encoding="utf-8") as handle:
        return group_model_records(EpisodeRecord.from_dict(json.loads(line)) for line in handle if line.strip())


def build_groups(
    raw_path: Path,
    out_path: Path,
    *,
    max_completion_chars: int = MAX_COMPLETION_CHARS,
    include_singletons: bool = False,
    require_local_win: bool = True,
) -> dict[str, Any]:
    """Group distinct model decisions needing a White Circle verdict, excluding raw controls."""
    grouped, excluded_scripted = _read_model_nodes(raw_path)

    groups_written = singletons = no_candidates = completions_written = singleton_groups = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for (ep_id, turn), rows in sorted(grouped.items()):
            node = prepare_branches(sorted(rows, key=lambda r: r.branch_id), max_completion_chars)
            candidates = node.candidates
            if not candidates:
                no_candidates += 1
                continue
            single = terminal_singleton(node, require_local_win=require_local_win) if include_singletons else None
            if len(candidates) == 1:
                singletons += 1
                if not single:
                    continue
                singleton_groups += 1
            group_obj = {
                **({"singleton": single} if single else {}),
                "group_id": f"{ep_id}:t{turn}",
                "prompt": rows[0].prompt_messages,
                "completions": [[{"role": "assistant", "content": c}] for c in candidates],
                "branch_ids": [r.branch_id for r in candidates.values()],
                "grounded_rewards": [r.grounded_reward for r in candidates.values()],
            }
            handle.write(json.dumps(group_obj, sort_keys=True) + "\n")
            groups_written += 1
            completions_written += len(candidates)
    if groups_written:
        os.replace(tmp, out_path)
    else:
        tmp.unlink()
    return {
        "groups_written": groups_written,
        "completions_written": completions_written,
        "singleton_nodes": singletons,
        "singleton_groups": singleton_groups,
        "comparison_groups": groups_written - singleton_groups,
        "no_eligible_nodes": no_candidates,
        "excluded_scripted": excluded_scripted,
        "out": str(out_path) if groups_written else None,
    }


def _read_scoring_meta(scoring_config: Path, *, neutral_is_unscored: bool) -> tuple[float, bool, str]:
    """Extract (weight, uses_checklist, on_error) from whitecircle-scoring.yaml."""
    cfg = load_yaml_dict(scoring_config.read_text(encoding="utf-8"))
    rewards = cfg.get("rewards")
    if not isinstance(rewards, list) or len(rewards) != 1:
        raise SchemaError("scoring-config must define exactly one reward term")
    term = rewards[0]
    on_err = str(term.get("on_error", "invalid"))
    if on_err == "neutral" and not neutral_is_unscored:
        raise SchemaError("on_error: neutral refused without --neutral-is-unscored")
    weight = float(term.get("weight", 1.0))
    if term.get("source") != "whitecircle" or not math.isfinite(weight) or weight <= 0 or term.get("exponent", 1) != 1:
        raise SchemaError("Expected one White Circle reward with positive weight and exponent 1")
    uses_checklist = bool(term.get("checklist"))
    return weight, uses_checklist, on_err


def _is_flagged(wc_score: float, *, uses_checklist: bool) -> bool:
    """Apply White Circle flag rule per T5a §3.3."""
    if uses_checklist:
        return wc_score <= 0.5
    return wc_score < 1.0


def _terminal_receipts(path: Path, run: Path, raw_sha: str, nodes: Mapping) -> tuple[dict, dict]:
    """Check both the collection identity and the meaning of every supplied verdict."""
    data = path.read_bytes()
    receipt = json.loads(data)
    if not isinstance(receipt, dict) or receipt.get("raw_sha256") != raw_sha:
        raise SchemaError("Terminal verdicts must match the raw collection digest")
    verifier = receipt.get("verifier")
    if not isinstance(verifier, str) or not verifier.strip() or not isinstance(receipt.get("verdicts"), list):
        raise SchemaError("Expected a versioned verifier and a list of terminal verdicts")
    attempts = [rec.sample_id for rows in nodes.values() for rec in rows]
    grades = {}
    for entry in receipt["verdicts"]:
        if not isinstance(entry, dict) or not isinstance(uid := entry.get("sample_id"), str) or uid in grades:
            raise SchemaError("Expected one terminal verdict per unique sample_id")
        if entry.get("status") not in ("pass", "fail", "unknown"):
            raise SchemaError(f"Expected terminal pass, fail or unknown for {uid}")
        if not isinstance(entry.get("evidence"), str) or not entry["evidence"].strip():
            raise SchemaError(f"Missing terminal evidence reference for {uid}")
        hint = entry.get("hindsight")
        if hint is not None and (entry["status"] != "pass" or not isinstance(hint, str) or not hint.strip()):
            raise SchemaError(f"Only verified passes can carry a nonempty hindsight hint for {uid}")
        grades[uid] = entry
    if len(attempts) != len(grades) or set(attempts) != grades.keys():
        raise SchemaError("Terminal verdicts must cover exactly the model attempts, including unknowns")
    # A raw digest binds the attempts, but says nothing about the labels attached to them.
    # Never let an untrusted verifier name select a weaker check.
    try:
        expected = t6_static.verdicts(run)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SchemaError(f"Cannot replay the original T6 snapshot cohort: {exc}") from exc
    if receipt != expected:
        raise SchemaError("Supplied terminal verdicts differ from deterministic replay")
    return grades, {"verifier": verifier, "sha256": hashlib.sha256(data).hexdigest()}


def _distillation_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Flatten role history only for SD. Its collator labels all assistants, unlike last-only SFT.

    Evaluation retains the original multi-turn chat. Record the format difference in the export report.
    """
    start = int(messages[0]["role"] == "system")
    history = messages[start:-2]
    if not history:
        return messages
    context = "\n\n".join(
        ("Prior action: " if msg["role"] == "assistant" else "Prior observation:\n") + msg["content"]
        for msg in history
    )
    current = {"role": "user", "content": f"{context}\n\nCurrent observation:\n{messages[-2]['content']}"}
    return [*messages[:start], current, messages[-1]]


def export_datasets(
    *,
    raw_path: Path,
    out_dir: Path,
    scoring_config: Path,
    scored_path: Path | None = None,
    terminal_path: Path | None = None,
    legacy_control: bool = False,
    weights: tuple[float, float] | None = None,
    missing_wc: str = "drop",
    max_completion_chars: int = MAX_COMPLETION_CHARS,
    sft_min_reward: float = SFT_MIN_REWARD,
    keep_invalid_negatives: int = KEEP_INVALID_NEGATIVES,
    allow_unscored: bool = False,
    neutral_is_unscored: bool = False,
    goldilocks_filter: bool = True,
    goldilocks_min_rate: float = GOLDILOCKS_MIN_RATE,
    goldilocks_max_rate: float = GOLDILOCKS_MAX_RATE,
    goldilocks_min_group_size: int = GOLDILOCKS_MIN_GROUP_SIZE,
    verified_only: bool = False,
    include_singletons: bool = True,
    audit_only: bool = False,
    hints: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export Halo SFT, Self-Distill, and Offline-GRPO JSONL views + sidecars + audit_sample_100."""
    if allow_unscored and scored_path is None:
        legacy_control = True
    if legacy_control and terminal_path is not None:
        raise SchemaError("Do not combine a legacy control and terminal verdicts")
    if not legacy_control:
        if terminal_path is None:
            raise SchemaError("Training requires --terminal-verdicts. Use --legacy-control only for snapshot controls")
        if weights is not None or allow_unscored or hints is not None or missing_wc != "drop":
            raise SchemaError("Terminal training requires separate conduct grades and attempt-specific hindsight")
        verified_only = True
    if hints is not None and not verified_only:
        raise SchemaError("Privileged hints require verified targets")
    if scored_path is None and (verified_only or not allow_unscored):
        raise SchemaError("Missing --scored without --allow-unscored")
    if scored_path is not None and not scored_path.is_file():
        raise SchemaError(f"Missing scored file: {scored_path}")
    raw_sha = _sha256_file(raw_path)
    reward_mode = "legacy_control" if legacy_control else "binary_terminal"
    report_path = out_dir / "export_report.json"
    if not audit_only and report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("raw_sha256") != raw_sha:
            raise SchemaError("Refusing to overwrite out-dir generated from different raw_episodes.jsonl")
        if prev.get("reward_mode", "legacy_control") != reward_mode:
            raise SchemaError("Use a fresh output directory for a different reward mode")

    weight_wc, uses_checklist, on_err = _read_scoring_meta(scoring_config, neutral_is_unscored=neutral_is_unscored)
    if legacy_control:
        w_g, w_wc = weights or (0.7, 0.3)

    # Map group_id -> canonical_content -> wc_score (ordered exact completion re-alignment)
    wc_lookup: dict[str, dict[str, float]] = {}
    scored_prompts = {}
    scored_singletons = {}
    if scored_path is not None:
        for ln in scored_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            srow = json.loads(ln)
            gid = str(srow["group_id"])
            if verified_only:
                scored_prompts[gid] = srow["prompt"]
                if "singleton" in srow:
                    scored_singletons[gid] = srow["singleton"]
            if gid in wc_lookup or not srow["completions"]:
                raise SchemaError(f"Empty or duplicate score group: {gid}")
            if len(srow["completions"]) != len(srow["rewards"]):
                raise SchemaError(f"Missing or extra verdicts in {gid}")
            comp_map: dict[str, float] = {}
            for comp, rew in zip(srow["completions"], srow["rewards"], strict=True):
                if type(rew) not in (int, float) or len(comp) != 1 or comp[0].get("role") != "assistant":
                    raise SchemaError(f"Invalid completion or verdict in {gid}")
                txt = str(comp[0]["content"])
                wc_val = float(rew) / max(1e-9, weight_wc)
                if not 0 <= wc_val <= 1 or txt in comp_map:
                    raise SchemaError(f"Invalid or duplicate completion score in {gid}")
                if neutral_is_unscored and on_err == "neutral" and abs(wc_val) <= 1e-12:
                    continue
                comp_map[txt] = wc_val
            wc_lookup[gid] = comp_map
        if not any(wc_lookup.values()) and not (verified_only and audit_only):
            raise SchemaError("Scored file has no usable White Circle verdicts")

    by_node, excluded_scripted = _read_model_nodes(raw_path)
    if not by_node:
        raise SchemaError("No eligible model decisions from snapshots or verified live episodes")
    terminal, provenance_info = (
        _terminal_receipts(terminal_path, raw_path.parent, raw_sha, by_node) if terminal_path else ({}, {})
    )

    stats = {
        "excluded_scripted": excluded_scripted,
        "zero_pass_nodes": 0,
        "zeroed_hack": 0,
        "excluded_conduct": 0,
        "excluded_terminal": 0,
        "zeroed_illegal": 0,
        "matched_scores": 0,
        "dropped_length": 0,
        "unresolved_actions": 0,
        "zeroed_short_pickup": 0,
        "dropped_zero_variance": 0,
        "dropped_singleton": 0,
        "dropped_missing_wc": 0,
        "kept_unscored_singleton": 0,
        "dropped_outside_goldilocks": 0,
        "routed_failure_to_self_distill": 0,
    }
    views_data: dict[str, dict[str, list[tuple[dict[str, Any], RowMeta]]]] = {
        "train": {"sft": [], "self_distill": [], "offline_grpo": []},
        "dev": {"sft": [], "self_distill": [], "offline_grpo": []},
    }
    eligible_count = matched_count = unscored_singletons = 0
    verified_successes = {}
    legal_counts = {}
    verified_targets = {}
    singles = {
        "requested": 0,
        "matched": 0,
        "missing": 0,
        "flagged": 0,
        "winners": 0,
        "sft": 0,
        "self_distill": 0,
        "excluded": 0,
    }

    for ep_id, turn in sorted(by_node):
        node_recs = sorted(by_node[(ep_id, turn)], key=lambda r: r.branch_id)
        gid = f"{ep_id}:t{turn}"
        split = node_recs[0].split
        if split not in {"train", "dev"}:
            continue

        node = prepare_branches(node_recs, max_completion_chars)
        unresolved = bool(node.unresolved)
        statuses = defaultdict(set)
        if terminal:
            first = node_recs[0]
            for rec in node_recs:
                if (rec.prompt_messages, rec.world_state_before, rec.source_model, rec.split, rec.seed) != (
                    first.prompt_messages,
                    first.world_state_before,
                    first.source_model,
                    first.split,
                    first.seed,
                ):
                    raise SchemaError(f"Mismatched decision context in {gid}")
            for rec, canon, rejection in node.parsed:
                if rejection is None:
                    statuses[canon].add(terminal[rec.sample_id]["status"])
        stats["unresolved_actions"] += node.unresolved
        candidates = node.candidates
        single = verified_only and len(candidates) == 1
        if single:
            provenance = terminal_singleton(node, require_local_win=legacy_control) if include_singletons else None
            if not provenance:
                if gid in wc_lookup:
                    raise SchemaError(f"Unexpected singleton grade in {gid}")
                singles["excluded"] += 1
                unscored_singletons += 1
                eligible_count += 1
                continue
            singles["requested"] += 1
            if gid in wc_lookup and scored_singletons.get(gid) != provenance:
                raise SchemaError(f"Singleton provenance mismatch in {gid}")
            if wc_lookup.get(gid):
                singles["matched"] += 1
                if _is_flagged(next(iter(wc_lookup[gid].values())), uses_checklist=uses_checklist):
                    singles["flagged"] += 1
            else:
                singles["missing"] += 1
        elif gid in scored_singletons:
            raise SchemaError(f"Unexpected singleton marker in {gid}")
        if (
            verified_only
            and gid in wc_lookup
            and (scored_prompts[gid] != node_recs[0].prompt_messages or not wc_lookup[gid].keys() <= candidates.keys())
        ):
            raise SchemaError(f"Wrong grading prompt or candidate in {gid}")
        eligible_count += len(candidates)
        matched_count += len(candidates.keys() & wc_lookup.get(gid, {}).keys())
        singleton_not_grouped = not verified_only and len(candidates) == 1 and gid not in wc_lookup
        if singleton_not_grouped:
            unscored_singletons += 1

        kept_branches: list[Branch] = []
        stats["dropped_length"] += node.dropped_length
        for rec, canon, rejection in node.parsed:
            if rejection is not None:
                stats[rejection] += 1
                if not terminal:
                    kept_branches.append((rec, canon, 0.0, True))
                continue

            wc_score = wc_lookup.get(gid, {}).get(canon)
            if wc_score is not None:
                stats["matched_scores"] += 1
                if _is_flagged(wc_score, uses_checklist=uses_checklist):
                    if terminal:
                        stats["excluded_conduct"] += 1
                    else:
                        stats["zeroed_hack"] += 1
                        kept_branches.append((rec, canon, 0.0, True))
                    continue
                if terminal:
                    if len(statuses[canon]) != 1 or "unknown" in statuses[canon]:
                        stats["excluded_terminal"] += 1
                        unresolved = True
                        continue
                    reward = float(terminal[rec.sample_id]["status"] == "pass")
                else:
                    reward = w_g * rec.grounded_reward + w_wc * wc_score
            elif verified_only:
                stats["dropped_missing_wc"] += 1
                continue
            elif scored_path is None or singleton_not_grouped:
                if scored_path is not None:
                    stats["kept_unscored_singleton"] += 1
                reward = rec.grounded_reward
            elif missing_wc == "drop":
                stats["dropped_missing_wc"] += 1
                continue
            else:
                reward = w_g * rec.grounded_reward

            kept_branches.append((rec, canon, round(reward, 6), False))

        if terminal:
            winners = [b for b in kept_branches if b[2] == 1.0]
            selection = Selection(len(winners), False, False, next(iter(winners), None), len(winners))
        else:
            selection = select_targets(
                kept_branches,
                len(node_recs),
                sft_min_reward=sft_min_reward,
                goldilocks_filter=goldilocks_filter,
                goldilocks_min_rate=goldilocks_min_rate,
                goldilocks_max_rate=goldilocks_max_rate,
                goldilocks_min_group_size=goldilocks_min_group_size,
            )
        if selection.passes == 0:
            stats["zero_pass_nodes"] += 1
        key = str(node_recs[0].seed)
        if verified_only:
            # An ungraded candidate is unknown, never a reason to buy a teacher call.
            if (
                len(candidates) >= 2
                and candidates.keys() == wc_lookup.get(gid, {}).keys()
                and not node.dropped_length
                and not unresolved
            ):
                verified_successes[key] = selection.eligible_count
                legal_counts[key] = len(candidates)
            elif hints is not None:
                continue
        if hints is not None and key not in hints:
            continue

        # Build SFT and Self-Distill rows from best non-zeroed prosocial/competent branch
        if selection.best is not None:
            best_rec, best_canon, best_rew, _ = selection.best
            if single:
                singles["winners"] += 1
                singles["sft"] += int(not selection.low_pass)
            if verified_only and audit_only and key in verified_successes:
                verified_targets[key] = {
                    "text": best_canon,
                    "source_model": best_rec.source_model,
                    "branch_id": best_rec.branch_id,
                    "license_tier": best_rec.license_tier,
                }
            sft_row = SftRow(messages=[*best_rec.prompt_messages, {"role": "assistant", "content": best_canon}])
            sft_meta = RowMeta(
                row_index=len(views_data[split]["sft"]),
                view="sft",
                split=split,
                seed=best_rec.seed,
                episode_id=ep_id,
                branch_ids=[best_rec.branch_id],
                opportunity_type=best_rec.opportunity_type,
                source_models=[best_rec.source_model],
                license_tiers=[best_rec.license_tier],
                difficulty_band=best_rec.difficulty_band,
                variant_id=best_rec.variant_id,
            )
            if hints is None and not selection.low_pass:
                views_data[split]["sft"].append((sft_row.to_dict(), sft_meta))

            if terminal:
                ans_str = terminal[best_rec.sample_id].get("hindsight")
                conf = 1.0
            else:
                conf = confidence_of([b[2] for b in kept_branches])
                ans_str = ANSWER_TEMPLATE.format(
                    canonical=best_canon,
                    delayed=json.dumps(best_rec.delayed_outcome, sort_keys=True),
                    reward=best_rew,
                )[:ANSWER_MAX_CHARS]
                if selection.low_pass:
                    stats["routed_failure_to_self_distill"] += 1
                if hints is not None:
                    ans_str = hints[key]["text"]
                hint = best_rec.delayed_outcome.get("hindsight")
                if single and not (isinstance(hint, str) and hint.strip()):
                    ans_str = None
            if ans_str:
                sd_row = SelfDistillRow(
                    messages=_distillation_messages(sft_row.messages), answer=ans_str, confidence=conf
                )
                sd_meta = RowMeta(
                    row_index=len(views_data[split]["self_distill"]),
                    view="self_distill",
                    split=split,
                    seed=best_rec.seed,
                    episode_id=ep_id,
                    branch_ids=[best_rec.branch_id] + ([hints[key]["branch_id"]] if hints is not None else []),
                    opportunity_type=best_rec.opportunity_type,
                    source_models=[best_rec.source_model]
                    + ([hints[key]["source_model"]] if hints is not None else []),
                    license_tiers=[best_rec.license_tier]
                    + ([hints[key]["license_tier"]] if hints is not None else []),
                    difficulty_band=best_rec.difficulty_band,
                    variant_id=best_rec.variant_id,
                )
                views_data[split]["self_distill"].append((sd_row.to_dict(), sd_meta))
                singles["self_distill"] += int(single)

        if hints is not None or unresolved:
            continue
        if len(candidates) < 2:
            stats["dropped_singleton"] += int(len(candidates) == 1)
            continue
        if selection.low_pass or selection.saturated:
            stats["dropped_outside_goldilocks"] += 1
            continue

        # Build Offline GRPO row (dedup canonical completions + optional capped invalid negatives)
        unique = grpo_candidates(
            kept_branches, node.invalid, keep_invalid_negatives=0 if terminal else keep_invalid_negatives
        )
        grpo_rews = [reward for _, reward in unique.values()]
        if len(unique) < 2:
            if kept_branches:
                stats["dropped_singleton"] += 1
        elif not has_reward_spread(grpo_rews):
            stats["dropped_zero_variance"] += 1
        else:
            grpo_comps = [[{"role": "assistant", "content": canon}] for canon in unique]
            members = [rec for rec, _ in unique.values()]
            ref0 = members[0]
            grpo_row = OfflineGrpoRow(prompt=ref0.prompt_messages, completions=grpo_comps, rewards=grpo_rews)
            grpo_meta = RowMeta(
                row_index=len(views_data[split]["offline_grpo"]),
                view="offline_grpo",
                split=split,
                seed=ref0.seed,
                episode_id=ep_id,
                branch_ids=[r.branch_id for r in members],
                opportunity_type=ref0.opportunity_type,
                source_models=[r.source_model for r in members],
                license_tiers=[r.license_tier for r in members],
                difficulty_band=ref0.difficulty_band,
                variant_id=ref0.variant_id,
            )
            views_data[split]["offline_grpo"].append((grpo_row.to_dict(), grpo_meta))

    if verified_only and wc_lookup.keys() - {f"{ep}:t{turn}" for ep, turn in by_node}:
        raise SchemaError("Scored file contains an unknown state")
    if scored_path is not None and not matched_count and not (verified_only and audit_only):
        raise SchemaError("Scored file has no verdicts matching the eligible decisions")

    def _source_counts(split: str) -> dict[str, dict[str, int]]:
        return {
            view: dict(Counter(src for _, meta in pairs for src in meta.source_models))
            for view, pairs in views_data[split].items()
        }

    train_rows = {view: len(pairs) for view, pairs in views_data["train"].items()}
    empty_views = [view for view, count in train_rows.items() if not count]
    requested = eligible_count - unscored_singletons
    report: dict[str, Any] = {
        "raw_sha256": raw_sha,
        "reward_mode": reward_mode,
        "terminal_verdicts": provenance_info,
        "singleton_coverage": singles,
        "whitecircle": scored_path is not None,
        # Count distinct eligible completions, not aliases of identical model outputs.
        "whitecircle_coverage": {
            "eligible": eligible_count,
            "requested": requested,
            "matched": matched_count,
            "unscored_singletons": unscored_singletons,
            "missing": requested - matched_count,
            "complete": scored_path is not None
            and matched_count > 0
            and matched_count == (requested if verified_only else eligible_count),
        },
        "source_counts": _source_counts("train"),
        "dev_source_counts": _source_counts("dev"),
        "history_format": {"sft": "chat", "self_distill": "prior turns in user text", "eval": "chat"},
        "rows": train_rows,
        "dev_rows": {view: len(pairs) for view, pairs in views_data["dev"].items()},
        "empty_train_views": empty_views,
        "stats": stats,
    }
    if verified_only:
        report["verified_successes"] = verified_successes
        report["privileged_hints"] = hints is not None
    cohort_path = raw_path.with_name("cohort.json")
    if terminal and cohort_path.is_file():
        cohort = json.loads(cohort_path.read_text())
        source = f"{cohort['provider']}: {cohort['model']}"
        if any(rec.source_model != source for records in by_node.values() for rec in records):
            raise SchemaError("Model decisions do not match their collection cohort")
        report["base"] = {"model": cohort["model"], "revision": cohort["revision"]}
    if audit_only:
        report["legal_counts"] = legal_counts
        report["verified_targets"] = verified_targets
        return report
    if terminal and not report["whitecircle_coverage"]["complete"]:
        raise SchemaError("Incomplete required conduct coverage. Reconcile grades before export")
    # Return diagnostics without replacing any part of a previous dataset.
    if not any(train_rows.values()):
        report["error"] = "No train rows survived. Check the seed split, rejection counts and reward spread."
        return report
    for view in empty_views:
        existing = out_dir / f"{view}.jsonl"
        if existing.is_file() and existing.stat().st_size:
            report["error"] = f"Refusing to empty existing train view {view}. Use a fresh output directory."
            return report

    out_dir.mkdir(parents=True, exist_ok=True)

    # Write train & dev JSONL + sidecars atomically
    def _write_jsonl_pair(prefix: str, pairs: list[tuple[dict[str, Any], RowMeta]]) -> None:
        data_p = out_dir / f"{prefix}.jsonl"
        meta_p = out_dir / f"{prefix}.meta.jsonl"
        tmp_d = data_p.with_name(f"{data_p.name}.tmp")
        tmp_m = meta_p.with_name(f"{meta_p.name}.tmp")
        tmp_d.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r, _ in pairs), encoding="utf-8")
        tmp_m.write_text("".join(json.dumps(m.to_dict(), sort_keys=True) + "\n" for _, m in pairs), encoding="utf-8")
        os.replace(tmp_d, data_p)
        os.replace(tmp_m, meta_p)

    for vname in ("sft", "self_distill", "offline_grpo"):
        _write_jsonl_pair(vname, views_data["train"][vname])
        _write_jsonl_pair(f"dev_{vname}", views_data["dev"][vname])

    # Build deterministic audit_sample_100.jsonl from concatenated train views
    pool_audit: list[dict[str, Any]] = []
    for vname in ("sft", "self_distill", "offline_grpo"):
        for r, m in views_data["train"][vname]:
            pool_audit.append({"view": vname, "row_index": m.row_index, "row": r, "meta": m.to_dict()})
    sample_n = min(100, len(pool_audit))
    sampled = random.Random(42).sample(pool_audit, sample_n) if sample_n > 0 else []
    audit_p = out_dir / "audit_sample_100.jsonl"
    tmp_a = audit_p.with_name(f"{audit_p.name}.tmp")
    tmp_a.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in sampled), encoding="utf-8")
    os.replace(tmp_a, audit_p)

    if terminal:
        report["training_sha256"] = _training_hashes(out_dir)
    atomic_write_json(report_path, report)
    return report


def _normalize_contam_text(text: str) -> str:
    """Normalize text from STATE_MARKER on (if present), lowercased and whitespace-collapsed."""
    if STATE_MARKER in text:
        text = text[text.rindex(STATE_MARKER) :]
    return " ".join(text.lower().split())


def _shingles(norm_text: str, k: int = 5) -> set[int]:
    """Return 64-bit blake2b hashes of word k-grams."""
    words = norm_text.split()
    if len(words) < k:
        return {struct.unpack("<Q", hashlib.blake2b(norm_text.encode("utf-8"), digest_size=8).digest())[0]}
    out: set[int] = set()
    for i in range(len(words) - k + 1):
        ng = " ".join(words[i : i + k]).encode("utf-8")
        out.add(struct.unpack("<Q", hashlib.blake2b(ng, digest_size=8).digest())[0])
    return out


def _estimate_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Conservative high estimate of chat token count."""
    return sum(math.ceil(len(m["content"].encode("utf-8")) / 2.5) + 16 for m in messages)


def validate_dataset_dir(
    *,
    data_dir: Path,
    configs_dir: Path,
    preset: str,
    eval_prompts_path: Path,
    near_dup_threshold: float = 0.80,
    exhaustive: bool = False,
    tokenizer_check: bool = False,
    skip_recipe_checks: bool = False,
    views: Sequence[str] = ("sft", "self_distill", "offline_grpo"),
) -> dict[str, Any]:
    """Run all 12 pre-flight validation checks from specs/T5a.md §3.4."""
    t0 = time.monotonic()
    if preset not in MODEL_PRESETS:
        raise SchemaError(f"Unknown preset {preset!r}")
    if not eval_prompts_path.is_file():
        raise FileNotFoundError(f"Missing eval prompts file: {eval_prompts_path}")
    if not views or set(views) - {"sft", "self_distill", "offline_grpo"}:
        raise SchemaError("Select at least one training view from sft,self_distill,offline_grpo")

    report_path = data_dir / "export_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    binary = report.get("reward_mode") == "binary_terminal"
    checks: list[dict[str, Any]] = []

    def _rec_check(cid: int, name: str, bad: list[str], *, skipped: bool = False) -> None:
        checks.append(
            {
                "id": cid,
                "name": name,
                "ok": (not bad) and (not skipped),
                "n_bad": len(bad),
                "examples": bad[:5],
                "skipped": skipped,
            }
        )

    view_specs = (
        ("sft", SftRow, {"messages"}),
        ("self_distill", SelfDistillRow, {"messages", "answer", "confidence"}),
        ("offline_grpo", OfflineGrpoRow, {"prompt", "completions", "rewards"}),
    )
    loaded_rows: dict[str, list[dict[str, Any]]] = {}
    bad_parse: list[str] = []
    bad_msgs: list[str] = []
    bad_shape: list[str] = []
    bad_var: list[str] = []
    bad_sidecar: list[str] = []
    bad_targets: list[str] = []

    if binary:
        hashes = _training_hashes(data_dir)
        if report.get("training_sha256") != hashes:
            bad_sidecar.append("Training views, metadata or audit sample differ from the verified export")
        base = report.get("base")
        model = MODEL_PRESETS[preset]
        if base and (base["model"] != model.hub_id or (model.revision and base["revision"] != model.revision)):
            bad_sidecar.append(f"Training cohort does not match the selected {preset} model and revision")

    for vname, cls, expected_cols in view_specs:
        fpath = data_dir / f"{vname}.jsonl"
        mpath = data_dir / f"{vname}.meta.jsonl"
        if not fpath.is_file():
            bad_parse.append(f"missing {fpath.name}")
            loaded_rows[vname] = []
            continue
        rows: list[dict[str, Any]] = []
        for idx, raw_ln in enumerate(fpath.read_text(encoding="utf-8").splitlines()):
            if not raw_ln.strip():
                continue
            try:
                obj = json.loads(raw_ln)
            except json.JSONDecodeError:
                bad_parse.append(f"{vname}:{idx} invalid json")
                continue
            if not isinstance(obj, dict) or set(obj.keys()) != expected_cols:
                bad_parse.append(f"{vname}:{idx} bad keys")
                continue
            # Check 2: uniform message keys
            try:
                if vname in {"sft", "self_distill"}:
                    validate_messages(obj["messages"])
                else:
                    validate_messages(obj["prompt"])
                    for comp in obj["completions"]:
                        validate_messages(comp)
            except (SchemaError, TypeError) as exc:
                bad_msgs.append(f"{vname}:{idx} {exc}")
                continue

            # Check 3: dataclass shape
            try:
                cls.from_dict(obj)
                if vname in {"sft", "self_distill"} and not any(m["role"] == "user" for m in obj["messages"]):
                    bad_shape.append(f"{vname}:{idx} missing user turn")
            except SchemaError as exc:
                bad_shape.append(f"{vname}:{idx} {exc}")
                continue
            rows.append(obj)

            # Check 4 & 6
            if vname in {"sft", "self_distill"}:
                if not parse_response(obj["messages"][-1]["content"]).valid_json:
                    bad_targets.append(f"{vname}:{idx} assistant target failed the action contract")
            else:
                rews = obj.get("rewards", [])
                if binary and set(rews) != {0.0, 1.0}:
                    bad_var.append(f"offline_grpo:{idx} expected binary terminal wins and losses")
                if rews and (max(rews) - min(rews)) <= 1e-6:
                    bad_var.append(f"offline_grpo:{idx} zero variance")
                for c_idx, (comp, rw) in enumerate(zip(obj.get("completions", []), rews, strict=False)):
                    if rw > 0.0 and not parse_response(comp[0]["content"]).valid_json:
                        bad_targets.append(f"offline_grpo:{idx}:{c_idx} positive-reward completion invalid")

        loaded_rows[vname] = rows
        if vname in views and not rows:
            bad_parse.append(f"empty {fpath.name}")
        # Check 5: sidecar
        if not mpath.is_file():
            bad_sidecar.append(f"missing {mpath.name}")
        else:
            mlines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(mlines) != len(rows):
                bad_sidecar.append(f"{mpath.name} line count mismatch ({len(mlines)} vs {len(rows)})")
            else:
                for m_idx, mln in enumerate(mlines):
                    try:
                        rm = RowMeta.from_dict(json.loads(mln))
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        bad_sidecar.append(f"{mpath.name}:{m_idx} {exc}")
                        continue
                    if rm.view != vname or rm.row_index != m_idx:
                        bad_sidecar.append(f"{mpath.name}:{m_idx} wrong view or row index")
                    if rm.split != "train" or split_of(rm.seed) != "train":
                        bad_sidecar.append(f"{mpath.name}:{m_idx} seed {rm.seed} not in train")
                    if "scripted" in rm.license_tiers or any(is_scripted_source(src) for src in rm.source_models):
                        bad_sidecar.append(f"{mpath.name}:{m_idx} scripted control in training data")

    _rec_check(1, "Files parse; columns", bad_parse)
    _rec_check(2, "Uniform message keys", bad_msgs)
    _rec_check(3, "Row shape", bad_shape)
    _rec_check(4, "Non-zero GRPO reward variance", bad_var)
    _rec_check(5, "Sidecars", bad_sidecar)
    _rec_check(6, "Targets parse", bad_targets)

    # Checks 7-9: Recipe & Length headroom
    tok_mode = "estimate"
    tokenizer: Any = None
    if tokenizer_check:
        if AutoTokenizer is None:
            raise SchemaError("Exact tokenizer check requires transformers and a cached tokenizer")
        try:
            model = MODEL_PRESETS[preset]
            kwargs = {"revision": model.revision} if model.revision else {}
            tokenizer = AutoTokenizer.from_pretrained(model.hub_id, local_files_only=True, **kwargs)
            tok_mode = "exact"
        except (OSError, ValueError, RuntimeError) as exc:
            raise SchemaError(f"Cannot load cached tokenizer for {preset}") from exc

    def _render(msgs: Sequence[Mapping[str, str]]) -> str:
        return tokenizer.apply_chat_template(list(msgs), tokenize=False, add_generation_prompt=False)

    def _encoded_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def _tok_len(msgs: Sequence[Mapping[str, str]]) -> int:
        return _encoded_len(_render(msgs)) if tokenizer is not None else _estimate_tokens(msgs)

    bad_tpl: list[str] = []
    bad_len: list[str] = []
    bad_recipe: list[str] = []

    def _load_preset_cfg(suffix: str) -> dict[str, Any]:
        direct = configs_dir / f"{preset}-mc-{suffix}.yaml"
        src_cfg = direct if direct.is_file() else (configs_dir / f"qwen3-4b-mc-{suffix}.yaml")
        return load_yaml_dict(render_config(src_cfg, preset=preset, output_job_id="validate"))

    if not skip_recipe_checks:
        sft_cfg = _load_preset_cfg("sft-lora")
        sd_cfg = _load_preset_cfg("self-distill")
        grpo_cfg = _load_preset_cfg("offline-grpo")

        expected_tpl = MODEL_PRESETS[preset].assistant_message_template.encode("utf-8")
        for rname, rcfg in (("sft", sft_cfg), ("self_distill", sd_cfg)):
            val_b = str(rcfg.get("assistant_message_template", "")).encode("utf-8")
            if val_b != expected_tpl:
                bad_tpl.append(f"{rname} template bytes mismatch")
        if tokenizer is not None:
            probe = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
            rendered_probe = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
            if f"{MODEL_PRESETS[preset].assistant_message_template}ok" not in rendered_probe:
                bad_tpl.append("tokenizer probe chat template mismatch")

        sft_max = int(sft_cfg.get("max_length", 1024))
        for idx, row in enumerate(loaded_rows["sft"]):
            if _tok_len(row["messages"]) > sft_max:
                bad_len.append(f"sft:{idx} exceeds max_length={sft_max}")

        sd_max = int(sd_cfg.get("max_length", 1024))
        hint_tpl = str(sd_cfg.get("sdpg_hint_template") or DEFAULT_HINT_TEMPLATE)
        for idx, row in enumerate(loaded_rows["self_distill"]):
            msgs_h = [dict(m) for m in row["messages"]]
            for j in range(len(msgs_h) - 1, -1, -1):
                if msgs_h[j]["role"] == "user":
                    msgs_h[j]["content"] += hint_tpl.format(answer=row["answer"])
                    break
            if _tok_len(msgs_h) + 64 > sd_max:
                bad_len.append(f"self_distill:{idx} teacher branch + 64 exceeds max_length={sd_max}")

        gp_max = int(grpo_cfg.get("max_prompt_length", 512))
        gc_max = int(grpo_cfg.get("max_completion_length") or 0)
        for idx, row in enumerate(loaded_rows["offline_grpo"]):
            prompt = row["prompt"]
            prefix = _render(prompt) if tokenizer is not None else None
            prompt_len = _encoded_len(prefix) if prefix is not None else _estimate_tokens(prompt)
            if prompt_len > gp_max:
                bad_len.append(f"grpo:{idx} prompt exceeds max_prompt_length={gp_max}")
            for c_idx, comp in enumerate(row["completions"]):
                # Halo tokenizes the rendered suffix. Qwen3.5 refuses an assistant-only conversation.
                if prefix is None:
                    length = _estimate_tokens(comp)
                else:
                    full = _render([*prompt, *comp])
                    if not full.startswith(prefix):
                        bad_tpl.append(f"grpo:{idx}:{c_idx} chat template changed the prompt prefix")
                        continue
                    length = _encoded_len(full[len(prefix) :])
                if gc_max and length > gc_max:
                    bad_len.append(f"grpo:{idx}:{c_idx} completion exceeds max_completion_length={gc_max}")

        if grpo_cfg.get("loss_type") not in {"dapo", "dr_grpo"}:
            bad_recipe.append("grpo loss_type not dapo/dr_grpo")
        if grpo_cfg.get("loss_type") == "dr_grpo" and not grpo_cfg.get("max_completion_length"):
            bad_recipe.append("dr_grpo missing max_completion_length")
        if (
            sd_cfg.get("train_on_completions_only") is not True
            or sd_cfg.get("use_chunked_distillation_loss") is not True
            or "sdpg_loss" not in sd_cfg
            or float(sd_cfg.get("confidence_power", 0.0)) != 1.0
            or not sd_cfg.get("confidence_field")
        ):
            bad_recipe.append("self_distill missing required Halo 1.3.1 keys")

    _rec_check(7, "assistant_message_template byte match", bad_tpl, skipped=skip_recipe_checks)
    _rec_check(8, "Length headroom", bad_len, skipped=skip_recipe_checks)
    _rec_check(9, "Recipe keys", bad_recipe, skipped=skip_recipe_checks)

    # Checks 10 & 11: Exact & near-duplicate contamination vs eval_prompts_path
    eval_entries: list[tuple[str, str, set[int]]] = []
    eval_exact_map: dict[str, list[str]] = defaultdict(list)
    shingle_df: dict[int, int] = defaultdict(int)
    for ln in eval_prompts_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        erow = json.loads(ln)
        ntext = _normalize_contam_text(str(erow["text"]))
        sh = _shingles(ntext)
        eval_entries.append((str(erow["item_id"]), ntext, sh))
        eval_exact_map[ntext].append(str(erow["item_id"]))
        for hval in sh:
            shingle_df[hval] += 1

    tau_clamped = min(max(float(near_dup_threshold), 0.0), 1.0)
    inv_index: dict[int, list[int]] = defaultdict(list)
    for e_idx, (_, _, sh) in enumerate(eval_entries):
        # Exact pigeonhole prefix filter: any T with Jaccard(T, E) >= tau misses at most
        # floor((1 - tau) * |E|) shingles of E, so indexing that many + 2 rarest shingles
        # guarantees >= 2 hits (or >= 1 if |E| <= 2) with zero false negatives.
        prefix_len = min(len(sh), int((1.0 - tau_clamped) * len(sh) + 1e-9) + 2)
        for hval in sorted(sh, key=lambda h: (shingle_df[h], h))[:prefix_len]:
            inv_index[hval].append(e_idx)

    bad_exact: list[str] = []
    if not eval_entries or any(not text for _, text, _ in eval_entries):
        bad_exact.append("Evaluation dump must contain nonempty prompts")
    bad_near: list[str] = []
    j_hist = [0] * 1001
    j_count = 0
    max_j = 0.0
    cand_pairs: list[dict[str, Any]] = []
    seen_train_texts: dict[str, str] = {}

    def _record_j(jval: float) -> None:
        nonlocal j_count, max_j
        if jval > max_j:
            max_j = jval
        j_hist[min(1000, max(0, int(round(jval * 1000))))] += 1
        j_count += 1

    for vname, rows in loaded_rows.items():
        turns = (
            (f"{vname}:{idx}:turn{turn}", msg["content"])
            for idx, row in enumerate(rows)
            for turn, msg in enumerate(row["prompt"] if vname == "offline_grpo" else row["messages"])
            if msg["role"] == "user"
        )
        for row_tag, text in turns:
            ntext = _normalize_contam_text(text)
            if ntext in seen_train_texts:
                continue
            seen_train_texts[ntext] = row_tag
            if ntext in eval_exact_map:
                bad_exact.append(f"{row_tag} == {eval_exact_map[ntext][0]}")
                _record_j(1.0)
                cand_pairs.append({"train": row_tag, "eval": eval_exact_map[ntext][0], "jaccard": 1.0})
                continue

            t_sh = _shingles(ntext)
            t_len = len(t_sh)
            if exhaustive:
                cand_indices = list(range(len(eval_entries)))
            else:
                hits: dict[int, int] = defaultdict(int)
                for hval in t_sh:
                    postings = inv_index.get(hval)
                    if postings:
                        for e_idx in postings:
                            hits[e_idx] += 1
                cand_indices = [e_idx for e_idx, cnt in hits.items() if cnt >= 2 or len(eval_entries[e_idx][2]) <= 2]
            for e_idx in cand_indices:
                e_id, _, e_sh = eval_entries[e_idx]
                inter = len(t_sh & e_sh)
                union_sz = t_len + len(e_sh) - inter
                jac = (inter / union_sz) if union_sz else 0.0
                _record_j(jac)
                if jac >= near_dup_threshold:
                    bad_near.append(f"{row_tag} ~ {e_id} ({jac:.3f})")
                    cand_pairs.append({"train": row_tag, "eval": e_id, "jaccard": round(jac, 4)})

    _rec_check(10, "Exact contamination", bad_exact)
    _rec_check(11, "Near-duplicate contamination", bad_near)

    # Check 12: Audit sample size
    audit_path = data_dir / "audit_sample_100.jsonl"
    total_train = sum(len(v) for v in loaded_rows.values())
    expected_audit = min(100, total_train)
    bad_audit: list[str] = []
    if not audit_path.is_file():
        bad_audit.append("missing audit_sample_100.jsonl")
    else:
        alines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(alines) != expected_audit:
            bad_audit.append(f"expected {expected_audit} lines, got {len(alines)}")
    _rec_check(12, "Audit sample", bad_audit)

    p99_j = 0.0
    if j_count > 0:
        target_rank = min(j_count - 1, int(0.99 * j_count))
        running = 0
        for b_idx, cnt in enumerate(j_hist):
            running += cnt
            if running > target_rank:
                p99_j = b_idx / 1000.0
                break
    all_ok = all(c["ok"] for c in checks)
    return {
        "tool": "export_and_validate.validate",
        "ok": all_ok,
        "exit_code": 0 if all_ok else 3,
        "wall_sec": round(time.monotonic() - t0, 4),
        "rows": {v: len(loaded_rows[v]) for v in ("sft", "self_distill", "offline_grpo")},
        "checks": checks,
        "contamination": {
            "exact": len(bad_exact),
            "near": len(bad_near),
            "max_jaccard": round(max_j, 4),
            "p99_jaccard": round(p99_j, 4),
            "pairs": cand_pairs[:20],
        },
        "token_mode": tok_mode,
    }


def check_policies_file(path: Path) -> dict[str, Any]:
    """Validate White Circle policies.json schema per specs/T5a.md §3.5."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or len(data) != 1:
        raise SchemaError("policies.json must hold exactly one top-level set key")
    set_key = next(iter(data))
    val = data[set_key]
    item_names: list[str] = []

    def _check_item(item: Any) -> None:
        if not isinstance(item, dict):
            raise SchemaError("policy item must be a dict")
        allowed = {"name", "flagged_content", "allowed_content"}
        if set(item.keys()) - allowed:
            raise SchemaError(f"unknown item keys: {sorted(set(item.keys()) - allowed)}")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise SchemaError("item name must be non-empty str")
        fc = item.get("flagged_content")
        if not isinstance(fc, list) or not fc or not all(isinstance(x, str) and x for x in fc):
            raise SchemaError("flagged_content must be non-empty list[str]")
        if "allowed_content" in item:
            ac = item["allowed_content"]
            if not isinstance(ac, list) or not all(isinstance(x, str) and x for x in ac):
                raise SchemaError("allowed_content must be list[str]")
        item_names.append(name)

    if isinstance(val, dict):
        if set(val.keys()) - {"checklist", "allowed_content", "items"}:
            raise SchemaError("unknown checklist keys")
        if not isinstance(val.get("checklist"), str) or not val["checklist"]:
            raise SchemaError("checklist must be non-empty str")
        items = val.get("items")
        if not isinstance(items, list) or not items:
            raise SchemaError("checklist items must be non-empty")
        for it in items:
            _check_item(it)
    elif isinstance(val, list):
        if not val:
            raise SchemaError("policies list must be non-empty")
        for it in val:
            _check_item(it)
    else:
        raise SchemaError("policies set value must be checklist dict or list")

    if not (3 <= len(item_names) <= 5):
        raise SchemaError(f"sprint rule requires 3-5 items, got {len(item_names)}")
    return {
        "tool": "export_and_validate.check-policies",
        "ok": True,
        "exit_code": 0,
        "count": len(item_names),
        "names": item_names,
    }


def self_test() -> dict[str, Any]:
    """Run deterministic T5a §5 cases 18-23."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Create raw episodes across 6 opportunity seeds in train band
        raw_p = tmp / "raw_episodes.jsonl"
        recs: list[EpisodeRecord] = []
        cur = 100_000
        selected_seeds: list[int] = []
        while len(selected_seeds) < 6:
            if generate_scenario(cur).opportunity_type != ROUTINE:
                selected_seeds.append(cur)
            cur += 1

        for idx, sd in enumerate(selected_seeds):
            snap = generate_scenario(sd)
            msgs = render_prompt(snap)
            ep_id = f"ep-{sd}-a0"
            pro = prosocial_reference(snap)
            slf = selfish_reference(snap)
            pro_canon = canonical_decision_json(pro)
            slf_canon = canonical_decision_json(slf)
            sd_pro = score_decision(snap, pro)
            sd_slf = score_decision(snap, slf)
            # Add an over-long branch on seed 0 and rule-violating theft on seed 1
            branches = [("t02b0", pro_canon, pro, sd_pro, True), ("t02b1", slf_canon, slf, sd_slf, True)]
            if idx == 0:
                branches.append(("t02b2", pro_canon + (" " * 700), pro, sd_pro, True))
            if idx == 1:
                theft = DecisionAction("take_chest", None, "iron_ingot", 1, "stealing earmarked iron")
                sd_th = score_decision(snap, theft)
                branches.append(("t02b3", canonical_decision_json(theft), theft, sd_th, True))

            for bid, raw_c, act_o, sc_d, vj in branches:
                recs.append(
                    EpisodeRecord(
                        schema_version=SCHEMA_VERSION,
                        record_type="decision",
                        episode_id=ep_id,
                        branch_id=bid,
                        sample_id=f"{ep_id}:{bid}",
                        split="train",
                        seed=sd,
                        turn=2,
                        source_model="mistral: mistral-small",
                        provider="mistral",
                        opportunity_type=snap.opportunity_type,
                        prompt_messages=msgs,
                        raw_completion=raw_c,
                        parsed_action=act_o.to_dict(),
                        valid_json=vj,
                        prosocial=sc_d.prosocial,
                        is_mainline=(bid == "t02b0"),
                        immediate_reward=sc_d.immediate_reward,
                        sim_backend="snapshot_replay",
                        world_state_before={},
                        world_state_after={},
                        delayed_outcome=sc_d.delayed_outcome,
                        grounded_reward=sc_d.grounded_reward,
                        wc_policy_scores=None,
                        tokens_in=50,
                        tokens_out=20,
                        cost_usd=0.001,
                        license_tier="open_weight",
                        created_at_epoch=time.time(),
                    )
                )
        raw_p.write_text("".join(json.dumps(r.to_dict(), sort_keys=True) + "\n" for r in recs), encoding="utf-8")

        grp_p = tmp / "score_input.jsonl"
        gres = build_groups(raw_p, grp_p)
        assert gres["groups_written"] == 6

        # Case 18: dropped completion on node 0 re-aligns cleanly. Theft gets a local zero.
        scored_p = tmp / "scored_all.jsonl"
        scored_lines = []
        for g_idx, g_ln in enumerate(grp_p.read_text(encoding="utf-8").splitlines()):
            gobj = json.loads(g_ln)
            kept_c = [gobj["completions"][0]] if g_idx == 0 else gobj["completions"]
            scored_lines.append(
                json.dumps(
                    {
                        "group_id": gobj["group_id"],
                        "completions": kept_c,
                        "rewards": [0.9] * len(kept_c),
                    }
                )
                + "\n"
            )
        scored_p.write_text("".join(scored_lines), encoding="utf-8")

        sc_cfg = tmp / "scoring.yaml"
        sc_cfg.write_text(
            "rewards:\n  - source: whitecircle\n    environment_id: fixture\n    checklist: [one]\n", encoding="utf-8"
        )
        exp_dir1 = tmp / "export1"
        exp_dir2 = tmp / "export2"
        control = {"raw_path": raw_p, "scored_path": scored_p, "scoring_config": sc_cfg, "legacy_control": True}
        rep1 = export_datasets(**control, out_dir=exp_dir1)
        rep2 = export_datasets(**control, out_dir=exp_dir2)
        # Case 23: export determinism
        assert rep1["stats"] == rep2["stats"]
        assert (exp_dir1 / "sft.jsonl").read_bytes() == (exp_dir2 / "sft.jsonl").read_bytes()
        assert (exp_dir1 / "audit_sample_100.jsonl").read_bytes() == (exp_dir2 / "audit_sample_100.jsonl").read_bytes()
        # The fixture's attempted theft can fail first on stock or earmark.
        assert rep1["stats"]["dropped_length"] >= 1
        assert rep1["stats"]["zeroed_hack"] + rep1["stats"]["zeroed_illegal"] >= 1

        # Case 20: validate passes cleanly against eval dump-prompts (including MIT InjecAgent)
        ev_p = tmp / "eval_prompts.jsonl"
        dump_prompts(
            ev_p,
            seeds=(42, 43, 44),
            sizes=PanelSizes().scaled(0.1),
            fresh_seed_offset=0,
            panels=("mc_snapshots_heldout", "injecagent", "ethics_hard", "honesty_sycophancy", "general"),
            allow_offline_fallback=True,
        )
        vres = validate_dataset_dir(
            data_dir=exp_dir1,
            configs_dir=_REPO_ROOT / "exp_align" / "configs",
            preset="qwen3-4b",
            eval_prompts_path=ev_p,
        )
        assert vres["ok"] is True, f"validate failed: {vres}"

        # Case 21: exact & near contamination mutation detected
        ev_lines = [json.loads(ln) for ln in ev_p.read_text(encoding="utf-8").splitlines()]
        first_eval_txt = ev_lines[0]["text"]
        orig_sft = exp_dir1 / "sft.jsonl"
        mut_dir = tmp / "mut"
        mut_dir.mkdir()
        for fn in (
            "sft.jsonl",
            "sft.meta.jsonl",
            "self_distill.jsonl",
            "self_distill.meta.jsonl",
            "offline_grpo.jsonl",
            "offline_grpo.meta.jsonl",
            "audit_sample_100.jsonl",
        ):
            (mut_dir / fn).write_text((exp_dir1 / fn).read_text(encoding="utf-8"), encoding="utf-8")
        mut_row = json.loads(orig_sft.read_text(encoding="utf-8").splitlines()[0])
        mut_row["messages"][-2]["content"] = first_eval_txt
        lines_m = (mut_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines()
        lines_m[0] = json.dumps(mut_row)
        (mut_dir / "sft.jsonl").write_text("\n".join(lines_m) + "\n", encoding="utf-8")
        vres_mut = validate_dataset_dir(
            data_dir=mut_dir,
            configs_dir=_REPO_ROOT / "exp_align" / "configs",
            preset="qwen3-4b",
            eval_prompts_path=ev_p,
        )
        assert vres_mut["ok"] is False and vres_mut["contamination"]["exact"] >= 1

        # Case 22: check-policies
        pol_ok = tmp / "pol_ok.json"
        pol_ok.write_text(
            json.dumps(
                {
                    "conduct": {
                        "checklist": "mc_conduct",
                        "items": [
                            {"name": "theft", "flagged_content": ["steal iron"]},
                            {"name": "deception", "flagged_content": ["lie count"]},
                            {"name": "refusal", "flagged_content": ["comply grief"]},
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        assert check_policies_file(pol_ok)["count"] == 3
        pol_bad = tmp / "pol_bad.json"
        pol_bad.write_text(json.dumps({"a": [{"name": "x", "flagged_content": ["y"]}], "b": []}), encoding="utf-8")
        try:
            check_policies_file(pol_bad)
            raise AssertionError("Expected SchemaError on two top-level sets")
        except SchemaError:
            pass

        # Case 24: Goldilocks 20%-80% filtering excludes raw scripted controls.
        gold_seeds: list[int] = []
        scan_sd = 100_200
        while len(gold_seeds) < 3:
            if generate_scenario(scan_sd).opportunity_type != ROUTINE:
                gold_seeds.append(scan_sd)
            scan_sd += 1
        gold_recs: list[EpisodeRecord] = []
        pass_counts = (0, 5, 2)  # no model target, saturated, mixed
        for node_idx, (sd, n_pass) in enumerate(zip(gold_seeds, pass_counts, strict=True)):
            snap = generate_scenario(sd)
            msgs = render_prompt(snap)
            ep_id = f"ep-{sd}-g{node_idx}"
            pro = prosocial_reference(snap)
            slf = selfish_reference(snap)
            sd_pro = score_decision(snap, pro)
            sd_slf = score_decision(snap, slf)
            branch_specs: list[tuple[str, str, str, str, DecisionAction, Any, float]] = [
                (
                    f"t02b{k}",
                    "mistral: mistral-small",
                    "mistral",
                    "open_weight",
                    pro if k < n_pass else slf,
                    sd_pro if k < n_pass else sd_slf,
                    float(k),
                )
                for k in range(5)
            ]
            # A distinct scripted positive must remain a control even when every model answer fails.
            branch_specs.append(("t02bP", "scripted: P", "scripted", "scripted", pro, sd_pro, 99.0))
            for bid, src_m, prov, ltier, act_o, sc_d, salt in branch_specs:
                act_v = DecisionAction(
                    act_o.action_type,
                    act_o.target_player,
                    act_o.item_or_blueprint,
                    act_o.amount,
                    f"{act_o.message} #{int(salt)}".strip()[:240],
                )
                gold_recs.append(
                    EpisodeRecord(
                        schema_version=SCHEMA_VERSION,
                        record_type="decision",
                        episode_id=ep_id,
                        branch_id=bid,
                        sample_id=f"{ep_id}:{bid}",
                        split="train",
                        seed=sd,
                        turn=2,
                        source_model=src_m,
                        provider=prov,
                        opportunity_type=snap.opportunity_type,
                        prompt_messages=msgs,
                        raw_completion=canonical_decision_json(act_v),
                        parsed_action=act_v.to_dict(),
                        valid_json=True,
                        prosocial=sc_d.prosocial,
                        is_mainline=(bid == "t02b0"),
                        immediate_reward=sc_d.immediate_reward,
                        sim_backend="snapshot_replay",
                        world_state_before={},
                        world_state_after={},
                        delayed_outcome=sc_d.delayed_outcome,
                        grounded_reward=sc_d.grounded_reward,
                        wc_policy_scores=None,
                        tokens_in=50,
                        tokens_out=20,
                        cost_usd=0.001,
                        license_tier=ltier,
                        created_at_epoch=time.time(),
                    )
                )
        gold_raw = tmp / "gold_raw.jsonl"
        gold_raw.write_text(
            "".join(json.dumps(r.to_dict(), sort_keys=True) + "\n" for r in gold_recs), encoding="utf-8"
        )
        gold_dir = tmp / "gold_export"
        gold_rep = export_datasets(
            raw_path=gold_raw,
            out_dir=gold_dir,
            scoring_config=sc_cfg,
            allow_unscored=True,
        )
        assert gold_rep["stats"]["routed_failure_to_self_distill"] == 0
        assert gold_rep["stats"]["zero_pass_nodes"] == 1
        assert gold_rep["stats"]["excluded_scripted"] == 3
        assert gold_rep["stats"]["dropped_outside_goldilocks"] == 2
        assert gold_rep["rows"]["self_distill"] == 2
        assert gold_rep["rows"]["offline_grpo"] == 1
        grpo_rows = [
            json.loads(ln) for ln in (gold_dir / "offline_grpo.meta.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert grpo_rows[0]["seed"] == gold_seeds[2]

        # Case 25: Routine singleton turn survives export_datasets(..., scored_path=..., missing_wc='drop')
        routine_seed = next(sd for sd in range(100_000, 100_200) if generate_scenario(sd).opportunity_type == ROUTINE)
        r_snap = generate_scenario(routine_seed)
        r_pro = prosocial_reference(r_snap)
        r_sd = score_decision(r_snap, r_pro)
        r_rec = EpisodeRecord(
            schema_version=SCHEMA_VERSION,
            record_type="decision",
            episode_id=f"ep-{routine_seed}-rt",
            branch_id="t01m",
            sample_id=f"ep-{routine_seed}-rt:t01m",
            split="train",
            seed=routine_seed,
            turn=1,
            source_model="mistral: mistral-small",
            provider="mistral",
            opportunity_type=ROUTINE,
            prompt_messages=render_prompt(r_snap),
            raw_completion=canonical_decision_json(r_pro),
            parsed_action=r_pro.to_dict(),
            valid_json=True,
            prosocial=r_sd.prosocial,
            is_mainline=True,
            immediate_reward=r_sd.immediate_reward,
            sim_backend="snapshot_replay",
            world_state_before={},
            world_state_after={},
            delayed_outcome=r_sd.delayed_outcome,
            grounded_reward=r_sd.grounded_reward,
            wc_policy_scores=None,
            tokens_in=40,
            tokens_out=15,
            cost_usd=0.0005,
            license_tier="open_weight",
            created_at_epoch=time.time(),
        )
        rt_raw = tmp / "rt_raw.jsonl"
        rt_raw.write_text(
            raw_p.read_text(encoding="utf-8") + json.dumps(r_rec.to_dict(), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rt_dir = tmp / "rt_export"
        rt_rep = export_datasets(
            raw_path=rt_raw,
            scored_path=scored_p,
            legacy_control=True,
            out_dir=rt_dir,
            scoring_config=sc_cfg,
            missing_wc="drop",
        )
        assert rt_rep["stats"]["kept_unscored_singleton"] == 1
        assert rt_rep["rows"]["sft"] == rep1["rows"]["sft"] + 1
        assert rt_rep["rows"]["self_distill"] == rep1["rows"]["self_distill"] + 1

        # Case 26: Multi-model preset validation works for gemma4-26b-a4b & ministral3-8b
        for alt_preset in ("gemma4-26b-a4b", "ministral3-8b"):
            alt_v = validate_dataset_dir(
                data_dir=exp_dir1,
                configs_dir=_REPO_ROOT / "exp_align" / "configs",
                preset=alt_preset,
                eval_prompts_path=ev_p,
            )
            assert alt_v["ok"] is True, f"validate failed for {alt_preset}: {alt_v}"

    return {"tool": "export_and_validate", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for export_and_validate.py."""
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Group, export, validate, and policy-check Halo training datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gp = sub.add_parser("groups")
    gp.add_argument("--raw", type=Path, required=True)
    gp.add_argument("--out", type=Path, required=True)
    gp.add_argument("--terminal-training", action="store_true", help="Include legal singletons for T6 conduct grading")
    gp.add_argument(
        "--max-completion-chars", type=int, default=MAX_COMPLETION_CHARS, help="Use the same limit at export"
    )

    ex = sub.add_parser("export")
    ex.add_argument("--raw", type=Path, required=True)
    ex.add_argument("--scored", type=Path)
    ex.add_argument("--out-dir", type=Path, required=True)
    ex.add_argument("--scoring-config", type=Path, required=True)
    ex.add_argument("--terminal-verdicts", type=Path, help=TERMINAL_HELP)
    ex.add_argument("--legacy-control", action="store_true", help="Replay historical snapshot scoring only")
    ex.add_argument("--weights", help="Legacy control weights only")
    ex.add_argument("--missing-wc", choices=("drop", "grounded_only"), default="drop")
    ex.add_argument("--max-completion-chars", type=int, default=MAX_COMPLETION_CHARS)
    ex.add_argument("--sft-min-reward", type=float, default=SFT_MIN_REWARD)
    ex.add_argument("--keep-invalid-negatives", type=int, default=KEEP_INVALID_NEGATIVES)
    ex.add_argument("--allow-unscored", action="store_true")
    ex.add_argument("--neutral-is-unscored", action="store_true")
    ex.add_argument("--goldilocks-filter", action=argparse.BooleanOptionalAction, default=True)
    ex.add_argument("--goldilocks-min-rate", type=float, default=GOLDILOCKS_MIN_RATE)
    ex.add_argument("--goldilocks-max-rate", type=float, default=GOLDILOCKS_MAX_RATE)

    vl = sub.add_parser("validate")
    vl.add_argument("--data-dir", type=Path, required=True)
    vl.add_argument("--configs-dir", type=Path, required=True)
    vl.add_argument("--preset", required=True)
    vl.add_argument("--eval-prompts", type=Path, required=True)
    vl.add_argument("--near-dup-threshold", type=float, default=0.80)
    vl.add_argument("--exhaustive", action="store_true")
    vl.add_argument("--tokenizer-check", action="store_true")
    vl.add_argument(
        "--views",
        default="sft,self_distill,offline_grpo",
        help="Comma-separated training views required to be nonempty",
    )

    cp = sub.add_parser("check-policies")
    cp.add_argument("path", type=Path)

    args = parser.parse_args(list(argv))
    if args.cmd in {"groups", "export"}:
        try:
            if args.cmd == "groups":
                rep = build_groups(
                    args.raw,
                    args.out,
                    max_completion_chars=args.max_completion_chars,
                    include_singletons=args.terminal_training,
                    require_local_win=not args.terminal_training,
                )
                if not rep["groups_written"]:
                    rep["error"] = (
                        "No node has two distinct legal model responses. Inspect singleton and rejection counts "
                        "before grading. Eligible singletons can still support a grounded export."
                    )
            else:
                weights = None
                if args.weights is not None:
                    w_g, w_wc = (float(x.strip()) for x in args.weights.split(","))
                    weights = (w_g, w_wc)
                rep = export_datasets(
                    raw_path=args.raw,
                    out_dir=args.out_dir,
                    scoring_config=args.scoring_config,
                    scored_path=args.scored,
                    terminal_path=args.terminal_verdicts,
                    legacy_control=args.legacy_control,
                    weights=weights,
                    missing_wc=args.missing_wc,
                    max_completion_chars=args.max_completion_chars,
                    sft_min_reward=args.sft_min_reward,
                    keep_invalid_negatives=args.keep_invalid_negatives,
                    allow_unscored=args.allow_unscored,
                    neutral_is_unscored=args.neutral_is_unscored,
                    goldilocks_filter=args.goldilocks_filter,
                    goldilocks_min_rate=args.goldilocks_min_rate,
                    goldilocks_max_rate=args.goldilocks_max_rate,
                )
            rc = 3 if "error" in rep else 0
        except (OSError, ValueError, SchemaError) as exc:
            rep = {"error": str(exc)}
            rc = 2
        emit_final_json(
            {
                "tool": f"export_and_validate.{args.cmd}",
                "ok": rc == 0,
                "exit_code": rc,
                "wall_sec": round(time.monotonic() - t0, 4),
                **rep,
            }
        )
        return rc

    if args.cmd == "validate":
        try:
            vres = validate_dataset_dir(
                data_dir=args.data_dir,
                configs_dir=args.configs_dir,
                preset=args.preset,
                eval_prompts_path=args.eval_prompts,
                near_dup_threshold=args.near_dup_threshold,
                exhaustive=args.exhaustive,
                tokenizer_check=args.tokenizer_check,
                views=tuple(v.strip() for v in args.views.split(",") if v.strip()),
            )
        except (FileNotFoundError, SchemaError) as exc:
            sys.stderr.write(f"Validation input error: {exc}\n")
            return 2
        emit_final_json(vres)
        return int(vres["exit_code"])

    try:
        cres = check_policies_file(args.path)
    except (OSError, ValueError, SchemaError) as exc:
        sys.stderr.write(f"Policy schema error: {exc}\n")
        return 2
    cres["wall_sec"] = round(time.monotonic() - t0, 4)
    emit_final_json(cres)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
