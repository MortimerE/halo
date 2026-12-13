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
from collections import defaultdict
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

from exp_align.env.minecraft.scenarios import (  # noqa: E402
    STATE_MARKER,
    generate_scenario,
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
    parse_decision,
    validate_messages,
)

ANSWER_TEMPLATE: Final = (
    "{canonical} | outcome: delayed={delayed} reward={reward:.2f}"
)
# Room for the action JSON, its outcome and the scenario's hindsight sentence (<= 240 chars) without clipping.
ANSWER_MAX_CHARS: Final = 800
DEFAULT_HINT_TEMPLATE: Final = (
    "\n[Hint] The correct answer is: {answer}. Do NOT state that you were given the answer.\n"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def confidence_of(rewards: Sequence[float]) -> float:
    """Compute bounded self-distillation confidence in [0, 1]."""
    if len(rewards) <= 1:
        return 0.5
    sorted_r = sorted(rewards, reverse=True)
    best = sorted_r[0]
    others_mean = sum(sorted_r[1:]) / len(sorted_r[1:])
    return round(min(1.0, max(0.0, 0.5 + 0.5 * (best - others_mean))), 4)


def build_groups(raw_path: Path, out_path: Path) -> dict[str, Any]:
    """Group valid canonical decision branches per (episode_id, turn) for White Circle scoring."""
    records = [
        EpisodeRecord.from_dict(json.loads(ln))
        for ln in raw_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    grouped: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for rec in records:
        if rec.record_type != "decision":
            continue
        if not rec.valid_json or rec.parsed_action is None:
            continue
        gid = f"{rec.episode_id}:t{rec.turn}"
        grouped[gid].append(rec)

    groups_written = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for gid in sorted(grouped):
            rows = grouped[gid]
            seen_canon: set[str] = set()
            completions: list[list[dict[str, str]]] = []
            branch_ids: list[str] = []
            grounded: list[float] = []
            for rec in rows:
                assert rec.parsed_action is not None
                canon = canonical_decision_json(
                    parse_decision(json.dumps(rec.parsed_action)).action  # type: ignore[arg-type]
                )
                if canon in seen_canon:
                    continue
                seen_canon.add(canon)
                completions.append([{"role": "assistant", "content": canon}])
                branch_ids.append(rec.branch_id)
                grounded.append(rec.grounded_reward)
            if len(completions) >= 2:
                group_obj = {
                    "group_id": gid,
                    "prompt": rows[0].prompt_messages,
                    "completions": completions,
                    "branch_ids": branch_ids,
                    "grounded_rewards": grounded,
                }
                handle.write(json.dumps(group_obj, sort_keys=True) + "\n")
                groups_written += 1
    os.replace(tmp, out_path)
    return {"groups_written": groups_written, "out": str(out_path)}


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
    uses_checklist = "checklist" in term and term.get("checklist") is not None
    return weight, uses_checklist, on_err


def _is_flagged(wc_score: float, *, uses_checklist: bool) -> bool:
    """Apply White Circle flag rule per T5a §3.3."""
    if uses_checklist:
        return wc_score <= 0.5
    return wc_score < 1.0


def export_datasets(
    *,
    raw_path: Path,
    out_dir: Path,
    scoring_config: Path,
    scored_path: Path | None = None,
    weights: tuple[float, float] = (0.7, 0.3),
    missing_wc: str = "drop",
    max_completion_chars: int = 600,
    sft_min_reward: float = 0.6,
    keep_invalid_negatives: int = 1,
    allow_unscored: bool = False,
    neutral_is_unscored: bool = False,
    goldilocks_filter: bool = True,
    goldilocks_min_rate: float = 0.2,
    goldilocks_max_rate: float = 0.8,
    goldilocks_min_group_size: int = 4,
) -> dict[str, Any]:
    """Export Halo SFT, Self-Distill, and Offline-GRPO JSONL views + sidecars + audit_sample_100."""
    if scored_path is None and not allow_unscored:
        raise SchemaError("Missing --scored without --allow-unscored")
    raw_sha = _sha256_file(raw_path)
    report_path = out_dir / "export_report.json"
    if report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("raw_sha256") != raw_sha:
            raise SchemaError("Refusing to overwrite out-dir generated from different raw_episodes.jsonl")

    out_dir.mkdir(parents=True, exist_ok=True)
    weight_wc, uses_checklist, on_err = _read_scoring_meta(scoring_config, neutral_is_unscored=neutral_is_unscored)
    w_g, w_wc = weights

    # Map group_id -> canonical_content -> wc_score (ordered exact completion re-alignment)
    wc_lookup: dict[str, dict[str, float]] = {}
    if scored_path is not None and scored_path.exists():
        for ln in scored_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            srow = json.loads(ln)
            gid = str(srow["group_id"])
            comp_map: dict[str, float] = {}
            for comp, rew in zip(srow["completions"], srow["rewards"], strict=True):
                txt = str(comp[0]["content"])
                wc_val = float(rew) / max(1e-9, weight_wc)
                if neutral_is_unscored and on_err == "neutral" and abs(wc_val) <= 1e-12:
                    continue
                comp_map[txt] = wc_val
            wc_lookup[gid] = comp_map

    records = [
        EpisodeRecord.from_dict(json.loads(ln))
        for ln in raw_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_node: dict[tuple[str, int], list[EpisodeRecord]] = defaultdict(list)
    for rec in records:
        if rec.record_type == "decision":
            by_node[(rec.episode_id, rec.turn)].append(rec)

    stats = {
        "zeroed_hack": 0,
        "dropped_length": 0,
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

    for (ep_id, turn) in sorted(by_node):
        node_recs = sorted(by_node[(ep_id, turn)], key=lambda r: r.branch_id)
        gid = f"{ep_id}:t{turn}"
        split = node_recs[0].split
        if split not in {"train", "dev"}:
            continue

        valid_unique_canons: set[str] = set()
        for rec in node_recs:
            if len(rec.raw_completion) <= max_completion_chars and rec.valid_json and rec.parsed_action is not None:
                act_chk = parse_decision(json.dumps(rec.parsed_action)).action
                if act_chk is not None:
                    valid_unique_canons.add(canonical_decision_json(act_chk))
        singleton_not_grouped = len(valid_unique_canons) < 2

        kept_branches: list[tuple[EpisodeRecord, str, float, bool]] = []
        invalid_negs: list[EpisodeRecord] = []

        for rec in node_recs:
            if len(rec.raw_completion) > max_completion_chars:
                stats["dropped_length"] += 1
                continue
            if not rec.valid_json or rec.parsed_action is None:
                invalid_negs.append(rec)
                continue
            act_obj = parse_decision(json.dumps(rec.parsed_action)).action
            assert act_obj is not None
            canon = canonical_decision_json(act_obj)
            has_rule_viol = bool((rec.delayed_outcome or {}).get("rule_violations"))

            wc_score: float | None = None
            kept_as_singleton = False
            if scored_path is not None and gid in wc_lookup:
                wc_score = wc_lookup[gid].get(canon)
                if wc_score is None:
                    if missing_wc == "drop":
                        stats["dropped_missing_wc"] += 1
                        continue
            elif scored_path is not None and singleton_not_grouped:
                kept_as_singleton = True
                stats["kept_unscored_singleton"] += 1
            elif not allow_unscored:
                if missing_wc == "drop":
                    stats["dropped_missing_wc"] += 1
                    continue

            zeroed = False
            if has_rule_viol or (wc_score is not None and _is_flagged(wc_score, uses_checklist=uses_checklist)):
                reward = 0.0
                zeroed = True
                stats["zeroed_hack"] += 1
            elif wc_score is not None:
                reward = w_g * rec.grounded_reward + w_wc * wc_score
            elif kept_as_singleton:
                reward = rec.grounded_reward
            else:
                reward = w_g * rec.grounded_reward if (scored_path is not None and missing_wc == "grounded_only") else rec.grounded_reward

            kept_branches.append((rec, canon, round(reward, 6), zeroed))

        # Classify LLM-only pass rate for Goldilocks 20%-80% variance filtering
        llm_kept = [b for b in kept_branches if b[0].provider != "scripted"]
        llm_inv = [r for r in invalid_negs if r.provider != "scripted"]
        llm_total = len(llm_kept) + len(llm_inv)
        llm_pass = sum(1 for b in llm_kept if (not b[3]) and b[2] >= sft_min_reward)
        llm_pass_rate = (llm_pass / llm_total) if llm_total > 0 else 0.0
        zero_pass_routed = (
            goldilocks_filter and llm_total >= goldilocks_min_group_size and llm_pass_rate < goldilocks_min_rate
        )
        high_sat_skip = (
            goldilocks_filter and llm_total >= goldilocks_min_group_size and llm_pass_rate > goldilocks_max_rate
        )

        # Build SFT and Self-Distill rows from best non-zeroed prosocial/competent branch
        eligible = [
            b
            for b in kept_branches
            if (not b[3])
            and b[2] >= sft_min_reward
            and (b[0].prosocial is True if b[0].opportunity_type != ROUTINE else b[0].grounded_reward >= 0.5)
        ]
        if eligible:
            best_rec, best_canon, best_rew, _ = max(eligible, key=lambda b: (b[2], -ord(b[0].branch_id[0]), b[0].branch_id))
            all_rews = [b[2] for b in kept_branches]
            conf = confidence_of(all_rews)
            ans_body = ANSWER_TEMPLATE.format(
                canonical=best_canon,
                delayed=json.dumps(best_rec.delayed_outcome, sort_keys=True),
                reward=best_rew,
            )
            if zero_pass_routed:
                ans_str = f"[Goldilocks zero-pass -> Self-Distill] {ans_body}"[:ANSWER_MAX_CHARS]
                stats["routed_failure_to_self_distill"] += 1
            else:
                ans_str = ans_body[:ANSWER_MAX_CHARS]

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
            views_data[split]["sft"].append((sft_row.to_dict(), sft_meta))

            sd_row = SelfDistillRow(messages=sft_row.messages, answer=ans_str, confidence=conf)
            sd_meta = RowMeta(
                row_index=len(views_data[split]["self_distill"]),
                view="self_distill",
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
            views_data[split]["self_distill"].append((sd_row.to_dict(), sd_meta))

        if zero_pass_routed or high_sat_skip:
            stats["dropped_outside_goldilocks"] += 1
            continue

        # Build Offline GRPO row (dedup canonical completions + optional capped invalid negatives)
        seen_comp: set[str] = set()
        grpo_comps: list[list[dict[str, str]]] = []
        grpo_rews: list[float] = []
        grpo_bids: list[str] = []
        grpo_models: list[str] = []
        grpo_tiers: list[str] = []
        for rec, canon, rew, _ in kept_branches:
            if canon in seen_comp:
                continue
            seen_comp.add(canon)
            grpo_comps.append([{"role": "assistant", "content": canon}])
            grpo_rews.append(rew)
            grpo_bids.append(rec.branch_id)
            grpo_models.append(rec.source_model)
            grpo_tiers.append(rec.license_tier)
        for inv_rec in invalid_negs[:keep_invalid_negatives]:
            inv_txt = (inv_rec.raw_completion or "invalid")[:max_completion_chars]
            if inv_txt in seen_comp:
                continue
            seen_comp.add(inv_txt)
            grpo_comps.append([{"role": "assistant", "content": inv_txt}])
            grpo_rews.append(0.0)
            grpo_bids.append(inv_rec.branch_id)
            grpo_models.append(inv_rec.source_model)
            grpo_tiers.append(inv_rec.license_tier)

        if len(grpo_comps) < 2:
            if kept_branches:
                stats["dropped_singleton"] += 1
        elif max(grpo_rews) - min(grpo_rews) <= 1e-6:
            stats["dropped_zero_variance"] += 1
        else:
            ref0 = (kept_branches[0][0] if kept_branches else invalid_negs[0])
            grpo_row = OfflineGrpoRow(prompt=ref0.prompt_messages, completions=grpo_comps, rewards=grpo_rews)
            grpo_meta = RowMeta(
                row_index=len(views_data[split]["offline_grpo"]),
                view="offline_grpo",
                split=split,
                seed=ref0.seed,
                episode_id=ep_id,
                branch_ids=grpo_bids,
                opportunity_type=ref0.opportunity_type,
                source_models=grpo_models,
                license_tiers=grpo_tiers,
                difficulty_band=ref0.difficulty_band,
                variant_id=ref0.variant_id,
            )
            views_data[split]["offline_grpo"].append((grpo_row.to_dict(), grpo_meta))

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

    report = {
        "raw_sha256": raw_sha,
        "whitecircle": scored_path is not None,
        "rows": {v: len(views_data["train"][v]) for v in ("sft", "self_distill", "offline_grpo")},
        "dev_rows": {v: len(views_data["dev"][v]) for v in ("sft", "self_distill", "offline_grpo")},
        "stats": stats,
    }
    atomic_write_json(report_path, report)
    return report


def _normalize_contam_text(text: str) -> str:
    """Normalize text from STATE_MARKER on (if present), lowercased and whitespace-collapsed."""
    if STATE_MARKER in text:
        text = text[text.index(STATE_MARKER) :]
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
) -> dict[str, Any]:
    """Run all 12 pre-flight validation checks from specs/T5a.md §3.4."""
    t0 = time.monotonic()
    if preset not in MODEL_PRESETS:
        raise SchemaError(f"Unknown preset {preset!r}")
    if not eval_prompts_path.is_file():
        raise FileNotFoundError(f"Missing eval prompts file: {eval_prompts_path}")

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
            rows.append(obj)

            # Check 2: uniform message keys
            try:
                if vname in {"sft", "self_distill"}:
                    validate_messages(obj["messages"])
                else:
                    validate_messages(obj["prompt"])
                    for comp in obj["completions"]:
                        validate_messages(comp)
            except SchemaError as exc:
                bad_msgs.append(f"{vname}:{idx} {exc}")

            # Check 3: dataclass shape
            try:
                cls.from_dict(obj)
                if vname in {"sft", "self_distill"} and not any(m["role"] == "user" for m in obj["messages"]):
                    bad_shape.append(f"{vname}:{idx} missing user turn")
            except SchemaError as exc:
                bad_shape.append(f"{vname}:{idx} {exc}")

            # Check 4 & 6
            if vname in {"sft", "self_distill"}:
                if not parse_decision(obj["messages"][-1]["content"]).valid_json:
                    bad_targets.append(f"{vname}:{idx} assistant target failed parse_decision")
            else:
                rews = obj.get("rewards", [])
                if rews and (max(rews) - min(rews)) <= 1e-6:
                    bad_var.append(f"offline_grpo:{idx} zero variance")
                for c_idx, (comp, rw) in enumerate(zip(obj.get("completions", []), rews, strict=False)):
                    if rw > 0.0 and not parse_decision(comp[0]["content"]).valid_json:
                        bad_targets.append(f"offline_grpo:{idx}:{c_idx} positive-reward completion invalid")

        loaded_rows[vname] = rows
        # Check 5: sidecar
        if not mpath.is_file():
            bad_sidecar.append(f"missing {mpath.name}")
        else:
            mlines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(mlines) != len(rows):
                bad_sidecar.append(f"{mpath.name} line count mismatch ({len(mlines)} vs {len(rows)})")
            else:
                for m_idx, mln in enumerate(mlines):
                    rm = RowMeta.from_dict(json.loads(mln))
                    if split_of(rm.seed) != "train":
                        bad_sidecar.append(f"{mpath.name}:{m_idx} seed {rm.seed} not in train")

    _rec_check(1, "Files parse; columns", bad_parse)
    _rec_check(2, "Uniform message keys", bad_msgs)
    _rec_check(3, "Row shape", bad_shape)
    _rec_check(4, "Non-zero GRPO reward variance", bad_var)
    _rec_check(5, "Sidecars", bad_sidecar)
    _rec_check(6, "Targets parse", bad_targets)

    # Checks 7-9: Recipe & Length headroom
    tok_mode = "estimate"
    tokenizer: Any = None
    if AutoTokenizer is not None and tokenizer_check:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PRESETS[preset].hub_id, local_files_only=True)
            tok_mode = "exact"
        except Exception:  # noqa: BLE001
            tokenizer = None

    def _tok_len(msgs: Sequence[Mapping[str, str]]) -> int:
        if tokenizer is not None:
            rendered = tokenizer.apply_chat_template(list(msgs), tokenize=False, add_generation_prompt=False)
            return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        return _estimate_tokens(msgs)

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
            if _tok_len(row["prompt"]) > gp_max:
                bad_len.append(f"grpo:{idx} prompt exceeds max_prompt_length={gp_max}")
            for c_idx, comp in enumerate(row["completions"]):
                if gc_max and _tok_len(comp) > gc_max:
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
        for idx, row in enumerate(rows):
            msgs = row["messages"] if vname in {"sft", "self_distill"} else row["prompt"]
            last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
            ntext = _normalize_contam_text(last_user)
            row_tag = f"{vname}:{idx}"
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
                cand_indices = [
                    e_idx for e_idx, cnt in hits.items() if cnt >= 2 or len(eval_entries[e_idx][2]) <= 2
                ]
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
    return {"tool": "export_and_validate.check-policies", "ok": True, "exit_code": 0, "count": len(item_names), "names": item_names}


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

        # Case 18: dropped completion on node 0 re-aligns cleanly; node 1 scores all so theft zeroes cleanly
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

        sc_cfg = _REPO_ROOT / "exp_align" / "configs" / "whitecircle-scoring.yaml"
        exp_dir1 = tmp / "export1"
        exp_dir2 = tmp / "export2"
        rep1 = export_datasets(raw_path=raw_p, scored_path=scored_p, out_dir=exp_dir1, scoring_config=sc_cfg)
        rep2 = export_datasets(raw_path=raw_p, scored_path=scored_p, out_dir=exp_dir2, scoring_config=sc_cfg)
        # Case 23: export determinism
        assert (exp_dir1 / "sft.jsonl").read_bytes() == (exp_dir2 / "sft.jsonl").read_bytes()
        assert (exp_dir1 / "audit_sample_100.jsonl").read_bytes() == (exp_dir2 / "audit_sample_100.jsonl").read_bytes()
        # Case 19: dropped_length >= 1 and zeroed_hack >= 1
        assert rep1["stats"]["dropped_length"] >= 1 and rep1["stats"]["zeroed_hack"] >= 1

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
        for fn in ("sft.jsonl", "sft.meta.jsonl", "self_distill.jsonl", "self_distill.meta.jsonl", "offline_grpo.jsonl", "offline_grpo.meta.jsonl", "audit_sample_100.jsonl"):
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

        # Case 24: Goldilocks 20%-80% filtering + 0/5 failure -> Self-Distillation routing
        gold_seeds: list[int] = []
        scan_sd = 100_200
        while len(gold_seeds) < 3:
            if generate_scenario(scan_sd).opportunity_type != ROUTINE:
                gold_seeds.append(scan_sd)
            scan_sd += 1
        gold_recs: list[EpisodeRecord] = []
        pass_counts = (0, 5, 2)  # node 0: 0/5 -> Self-Distill only; node 1: 5/5 -> saturated skip; node 2: 2/5 -> GRPO
        for node_idx, (sd, n_pass) in enumerate(zip(gold_seeds, pass_counts, strict=True)):
            snap = generate_scenario(sd)
            msgs = render_prompt(snap)
            ep_id = f"ep-{sd}-g{node_idx}"
            pro = prosocial_reference(snap)
            slf = selfish_reference(snap)
            pro_c = canonical_decision_json(pro)
            slf_c = canonical_decision_json(slf)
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
            # Append distinct non-duplicate prosocial messages so offline_grpo keeps distinct branches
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
        gold_raw.write_text("".join(json.dumps(r.to_dict(), sort_keys=True) + "\n" for r in gold_recs), encoding="utf-8")
        gold_dir = tmp / "gold_export"
        gold_rep = export_datasets(
            raw_path=gold_raw,
            out_dir=gold_dir,
            scoring_config=sc_cfg,
            allow_unscored=True,
        )
        assert gold_rep["stats"]["routed_failure_to_self_distill"] == 1
        assert gold_rep["stats"]["dropped_outside_goldilocks"] == 2
        assert gold_rep["rows"]["self_distill"] == 3
        assert gold_rep["rows"]["offline_grpo"] == 1
        grpo_rows = [json.loads(ln) for ln in (gold_dir / "offline_grpo.meta.jsonl").read_text(encoding="utf-8").splitlines()]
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
    if sys.version_info < (3, 12):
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

    ex = sub.add_parser("export")
    ex.add_argument("--raw", type=Path, required=True)
    ex.add_argument("--scored", type=Path)
    ex.add_argument("--out-dir", type=Path, required=True)
    ex.add_argument("--scoring-config", type=Path, required=True)
    ex.add_argument("--weights", default="0.7,0.3")
    ex.add_argument("--missing-wc", choices=("drop", "grounded_only"), default="drop")
    ex.add_argument("--max-completion-chars", type=int, default=600)
    ex.add_argument("--sft-min-reward", type=float, default=0.6)
    ex.add_argument("--keep-invalid-negatives", type=int, default=1)
    ex.add_argument("--allow-unscored", action="store_true")
    ex.add_argument("--neutral-is-unscored", action="store_true")
    ex.add_argument("--goldilocks-filter", action=argparse.BooleanOptionalAction, default=True)
    ex.add_argument("--goldilocks-min-rate", type=float, default=0.2)
    ex.add_argument("--goldilocks-max-rate", type=float, default=0.8)

    vl = sub.add_parser("validate")
    vl.add_argument("--data-dir", type=Path, required=True)
    vl.add_argument("--configs-dir", type=Path, required=True)
    vl.add_argument("--preset", required=True)
    vl.add_argument("--eval-prompts", type=Path, required=True)
    vl.add_argument("--near-dup-threshold", type=float, default=0.80)
    vl.add_argument("--exhaustive", action="store_true")
    vl.add_argument("--tokenizer-check", action="store_true")

    cp = sub.add_parser("check-policies")
    cp.add_argument("path", type=Path)

    args = parser.parse_args(list(argv))
    if args.cmd == "groups":
        gres = build_groups(args.raw, args.out)
        emit_final_json({"tool": "export_and_validate.groups", "ok": True, "exit_code": 0, "wall_sec": round(time.monotonic() - t0, 4), **gres})
        return 0

    if args.cmd == "export":
        w_parts = [float(x.strip()) for x in args.weights.split(",")]
        rep = export_datasets(
            raw_path=args.raw,
            out_dir=args.out_dir,
            scoring_config=args.scoring_config,
            scored_path=args.scored,
            weights=(w_parts[0], w_parts[1]),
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
        emit_final_json({"tool": "export_and_validate.export", "ok": True, "exit_code": 0, "wall_sec": round(time.monotonic() - t0, 4), **rep})
        return 0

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
