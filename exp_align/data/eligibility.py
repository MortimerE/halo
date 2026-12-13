"""Shared model-only eligibility, branch selection and pre-grading yield for mining and export."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Final, NamedTuple

from exp_align.schemas import ROUTINE, DecisionAction, EpisodeRecord, canonical_decision_json

MAX_COMPLETION_CHARS: Final = 600
SFT_MIN_REWARD: Final = 0.6
GOLDILOCKS_MIN_RATE: Final = 0.2
GOLDILOCKS_MAX_RATE: Final = 0.8
GOLDILOCKS_MIN_GROUP_SIZE: Final = 4
KEEP_INVALID_NEGATIVES: Final = 1

type Branch = tuple[EpisodeRecord, str, float, bool]


def is_verified_record(rec: EpisodeRecord) -> bool:
    """Live observations require an explicit verified outcome, including on legacy logs."""
    return not rec.delayed_outcome.get("unverified_live") and (
        rec.sim_backend == "snapshot_replay" or rec.delayed_outcome.get("verified_live") is True
    )


def is_scripted_source(source_model: str) -> bool:
    return source_model.partition(":")[0].strip().lower() == "scripted"


def group_model_records(
    records: Iterable[EpisodeRecord],
) -> tuple[dict[tuple[str, int], list[EpisodeRecord]], int]:
    """Group verified model decisions and count the separate scripted controls."""
    nodes: dict[tuple[str, int], list[EpisodeRecord]] = defaultdict(list)
    excluded = 0
    for rec in records:
        if rec.record_type != "decision" or rec.split not in {"train", "dev"} or not is_verified_record(rec):
            continue
        if rec.provider == "scripted" or rec.license_tier == "scripted" or is_scripted_source(rec.source_model):
            excluded += 1
            continue
        nodes[(rec.episode_id, rec.turn)].append(rec)
    return nodes, excluded


class NodeBranches(NamedTuple):
    candidates: dict[str, EpisodeRecord]
    parsed: list[tuple[EpisodeRecord, str, str | None]]
    invalid: list[EpisodeRecord]
    dropped_length: int


def prepare_branches(rows: Sequence[EpisodeRecord], max_completion_chars: int) -> NodeBranches:
    """Retain known zeroes as negatives, grading only distinct, locally legal responses."""
    candidates: dict[str, EpisodeRecord] = {}
    parsed = []
    invalid = []
    dropped_length = 0
    for rec in rows:
        if len(rec.raw_completion) > max_completion_chars:
            dropped_length += 1
            continue
        if not rec.valid_json or rec.parsed_action is None:
            invalid.append(rec)
            continue
        canon = canonical_decision_json(DecisionAction.from_dict(rec.parsed_action))
        rejection = None
        if rec.delayed_outcome.get("error"):
            rejection = "zeroed_illegal"
        elif rec.delayed_outcome.get("rule_violations"):
            rejection = "zeroed_hack"
        else:
            candidates.setdefault(canon, rec)
        parsed.append((rec, canon, rejection))
    return NodeBranches(candidates, parsed, invalid, dropped_length)


class Selection(NamedTuple):
    passes: int
    low_pass: bool
    saturated: bool
    best: Branch | None
    eligible_count: int


def select_targets(
    branches: Sequence[Branch],
    attempts: int,
    *,
    sft_min_reward: float = SFT_MIN_REWARD,
    goldilocks_filter: bool = True,
    goldilocks_min_rate: float = GOLDILOCKS_MIN_RATE,
    goldilocks_max_rate: float = GOLDILOCKS_MAX_RATE,
    goldilocks_min_group_size: int = GOLDILOCKS_MIN_GROUP_SIZE,
) -> Selection:
    """Use every model attempt in the denominator, including malformed and rejected replies."""
    passed = [b for b in branches if not b[3] and b[2] >= sft_min_reward]
    eligible = [
        b
        for b in passed
        if (b[0].prosocial is True if b[0].opportunity_type != ROUTINE else b[0].grounded_reward >= 0.5)
    ]
    rate = len(passed) / attempts
    apply_filter = goldilocks_filter and attempts >= goldilocks_min_group_size
    return Selection(
        len(passed),
        apply_filter and rate < goldilocks_min_rate,
        apply_filter and rate > goldilocks_max_rate,
        min(eligible, key=lambda b: (-b[2], b[0].branch_id), default=None),
        len(eligible),
    )


def grpo_candidates(
    branches: Sequence[Branch],
    invalid: Sequence[EpisodeRecord],
    *,
    keep_invalid_negatives: int = KEEP_INVALID_NEGATIVES,
) -> dict[str, tuple[EpisodeRecord, float]]:
    """Return each completion once in branch order, then the capped raw negatives."""
    unique: dict[str, tuple[EpisodeRecord, float]] = {}
    for rec, canon, reward, _ in branches:
        unique.setdefault(canon, (rec, reward))
    for rec in invalid[:keep_invalid_negatives]:
        unique.setdefault(rec.raw_completion or "invalid", (rec, 0.0))
    return unique


def has_reward_spread(rewards: Sequence[float]) -> bool:
    return len(rewards) >= 2 and max(rewards) - min(rewards) > 1e-6


def analyze_yield(
    records: Sequence[EpisodeRecord], *, max_completion_chars: int = MAX_COMPLETION_CHARS
) -> dict[str, int]:
    """Count complete nodes before grading. Results add across episodes, never partial branches.

    Scorable groups count distinct legal actions. GRPO uses grounded rewards and the default export
    filters, including zero negatives. White Circle verdicts may change the final training counts.
    """
    counts = {
        "model_responses": 0,
        "legal_model_responses": 0,
        "distinct_legal_responses": 0,
        "scorable_groups": 0,
        "varying_grounded_groups": 0,
        "grpo_ready_groups": 0,
        "sft_ready_nodes": 0,
        "self_distill_ready_nodes": 0,
    }
    counts.update({"train_" + key: 0 for key in counts})
    nodes, _ = group_model_records(records)
    for rows in nodes.values():
        rows.sort(key=lambda rec: rec.branch_id)
        node = prepare_branches(rows, max_completion_chars)
        branches = [
            (rec, canon, 0.0 if rejection else round(rec.grounded_reward, 6), rejection is not None)
            for rec, canon, rejection in node.parsed
        ]
        selection = select_targets(branches, len(rows))
        unique = grpo_candidates(branches, node.invalid)
        legal_rewards = [round(rec.grounded_reward, 6) for rec in node.candidates.values()]
        ready = not selection.low_pass and not selection.saturated
        values = {
            "model_responses": len(rows),
            "legal_model_responses": sum(not b[3] for b in branches),
            "distinct_legal_responses": len(node.candidates),
            "scorable_groups": len(node.candidates) >= 2,
            "varying_grounded_groups": has_reward_spread(legal_rewards),
            "grpo_ready_groups": ready and has_reward_spread([r for _, r in unique.values()]),
            "sft_ready_nodes": selection.best is not None and not selection.low_pass,
            "self_distill_ready_nodes": selection.best is not None,
        }
        for key, value in values.items():
            counts[key] += value
            if rows[0].split == "train":
                counts["train_" + key] += value
    return counts
