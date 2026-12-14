"""Qwen-first six-branch snapshot cohorts, pilot measurements and selective Mistral calls."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future
from functools import cache
from pathlib import Path
from typing import Any, Final

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import collect, paper_roots, transfer_panel  # noqa: E402
from exp_align.environments.minecraft.scenarios import SKILL_VERSIONS, generate_scenario, split_of  # noqa: E402
from exp_align.eval import run_eval  # noqa: E402
from exp_align.schemas import (  # noqa: E402
    MODEL_PRESETS,
    PROVIDER_BUDGET_DEFAULTS_USD,
    Msg,
    SchemaError,
    atomic_write_json,
    emit_final_json,
)

MODEL: Final = MODEL_PRESETS["qwen3-4b"].hub_id
REVISION: Final = "cdbee75f17c01a7cc42f958dc650907174af0554"
PILOT: Final = list(range(200000, 200050))
MATCH: Final = PILOT[:10]
STAGES: Final = {
    "pilot": ("modal",),
    "match": ("mistral",),
    "t5c": ("modal",),
    "train": ("modal",),
    "hints": ("mistral",),
}
DEFAULT_TEMPERATURE: Final = 0.9
T5C_STUDY: Final = "train-four-plus-two-v1"
T5C_COUNT: Final = 100
MAX_CHILDREN: Final = 2
TOKEN_LIMIT: Final = 8192
COUNT_SELECTION: Final = "t6-counts-v1"
T5C_TOKENS: Final = T5C_COUNT * (6 + MAX_CHILDREN) * TOKEN_LIMIT


def checked_temperature(value: object) -> float:
    """Require a stochastic, finite setting for six independent draws."""
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise SchemaError("Mining requires a positive finite temperature")
    return float(value)


def check_budget(stage: str, provider: str, cap: float, remaining: float) -> None:
    """Remaining is the lesser of stage and provider headroom after prior jobs and reserves."""
    limit = {"pilot": 25, "t5c": 1.5, "train": 15, "match": 15, "hints": 135}[stage]
    if (
        provider not in STAGES[stage]
        or not math.isfinite(remaining)
        or not (0 < cap <= min(remaining, limit, PROVIDER_BUDGET_DEFAULTS_USD[provider]))
    ):
        raise SchemaError("Unfunded provider, invalid limit or insufficient remaining budget")


def check_template(messages: list[Msg], rendered: str, *, preset: str = "qwen3-4b", thinking: bool = False) -> None:
    # The pinned 3.5 Jinja applies |trim to each message, including previous actions.
    # Still compare every interior byte, role, boundary and generation suffix.
    expected = "".join(
        f"<|im_start|>{m['role']}\n{m['content'].strip() if preset == 'qwen35-4b' else m['content']}<|im_end|>\n"
        for m in messages
    )
    suffix = MODEL_PRESETS[preset].assistant_message_template
    if thinking:
        if preset != "qwen35-4b":
            raise SchemaError("Thinking requires the Qwen3.5 profile")
        suffix = suffix.removesuffix("\n</think>\n\n")
    if rendered != expected + suffix:
        raise SchemaError("Pinned Qwen template mismatch")


@cache
def _reserved(start: int) -> frozenset[int]:
    stop = start + 1000
    reserved = {seed for _, seed in transfer_panel.cases() if start <= seed < stop}
    for first in transfer_panel.FRESH_BLOCKS:
        if first < stop and start < first + 1000:
            reserved.update(seed for panel in transfer_panel.fresh_cases(first) for _, seed in panel)
    for panel, first in transfer_panel.PAPER_WINDOWS.items():
        if first < stop and start < first + 5000:
            reserved.update(seed for _, seed in transfer_panel.paper_cases(panel))
    reserved.update(paper_roots.reserved(start, stop))
    return frozenset(reserved)


def hard_seeds(counts: dict[str, int], threshold: int) -> list[int]:
    if threshold not in range(6) or any(
        split_of(int(seed)) != "train" or count not in range(7) for seed, count in counts.items()
    ):
        raise SchemaError("Invalid success counts or non-training seed in selection")
    candidates = (int(seed) for seed, count in counts.items() if count <= threshold)
    return sorted(seed for seed in candidates if seed not in _reserved(seed // 1000 * 1000))


def _hosted(args: argparse.Namespace) -> collect.ProviderSpec:
    if not args.provider_file:
        raise SchemaError("Use an external provider file with current prices and credential variable names")
    (spec,) = collect.load_provider_specs(args.provider_file, [args.provider], supervised=False)
    if (
        len(spec.models) != 1
        or "latest" in spec.models[0].lower()
        or spec.base_url.rstrip("/") != "https://api.mistral.ai/v1"
    ):
        raise SchemaError("Require a single versioned Mistral model on its v1 endpoint")
    return spec


class QwenTransport:
    """Check the pinned tokenizer and batch local GPU requests."""

    def __init__(self, *, seed: int = 42, predictor=None):
        self.queue: list[tuple[dict, Future]] = []
        self.lock = threading.Lock()
        self.generation = threading.Lock()
        self.predictor = predictor
        if predictor is not None:
            return
        if run_eval.AutoTokenizer is None:
            raise SchemaError("Use the Halo image or a compatible Transformers, PyTorch and PEFT environment")
        self.tokenizer = run_eval.AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.tokenizer.padding_side = "left"
        run_eval.torch.manual_seed(seed)
        self.model = run_eval._load_model_for_eval(
            MODEL,
            dtype_val=run_eval.torch.bfloat16,
            tok_kwargs={"revision": REVISION},
            base_load_kwargs={"revision": REVISION},
            device="cuda",
        ).eval()

    def _batch(self) -> None:
        # Collect the current wave without waiting for a fixed size on resume or budget stops.
        time.sleep(0.01)
        with self.generation:
            with self.lock:
                wave, self.queue = self.queue, []
            if not wave:
                return
            try:
                if self.predictor is not None:
                    if any(
                        b["temperature"] != self.predictor.temperature or b["model"] != self.predictor.profile.model
                        for b, _ in wave
                    ):
                        raise SchemaError("Wrong filtered snapshot model or sampler")
                    responses = self.predictor("typed", [b["messages"] for b, _ in wave])
                    for (body, future), (text, nin, nout, reasoning, unclosed, _) in zip(wave, responses, strict=True):
                        if reasoning or unclosed or nout >= body["max_tokens"]:
                            raise SchemaError("Unfinished typed snapshot response")
                        future.set_result((text, nout, nin))
                    return
                items = [
                    run_eval.EvalItem(str(i), "mine", 42, "mine", body["messages"], body["max_tokens"], None)
                    for i, (body, _) in enumerate(wave)
                ]
                # Keep fast-tokenizer access on the generation thread. Padding
                # state can change while another wave is still being admitted.
                lengths = []
                for item in items:
                    rendered = self.tokenizer.apply_chat_template(
                        item.messages, tokenize=False, add_generation_prompt=True
                    )
                    check_template(item.messages, rendered)
                    lengths.append(len(self.tokenizer(rendered, add_special_tokens=False)["input_ids"]))
                texts, tokens, _ = run_eval._generate_hf(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    items=items,
                    batch_size=len(items),
                    temperature=wave[0][0]["temperature"],
                    hb=None,
                )
                for (_, future), text, n, length in zip(wave, texts, tokens, lengths, strict=True):
                    future.set_result((text, n, length))
            except Exception as exc:
                for _, future in wave:
                    if not future.done():
                        future.set_exception(exc)

    def __call__(self, spec: collect.ProviderSpec, body: dict, timeout: float) -> tuple[int, str]:
        future = Future()
        with self.lock:
            self.queue.append((body, future))
            leader = len(self.queue) == 1
        if leader:
            self._batch()
        text, n, length = future.result()
        return 200, json.dumps(
            {
                "model": self.predictor.profile.model if self.predictor is not None else MODEL,
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": length, "completion_tokens": n + int(n < body["max_tokens"])},
            }
        )


def stratum(seed: int) -> tuple[str, str]:
    snapshot = generate_scenario(seed)
    return snapshot.opportunity_type, snapshot.difficulty_band


def _sample_window(counts: dict[str, int], start: int, episodes: int) -> list[int]:
    """Estimate useful and difficult state frequencies from prior verified six-branch groups."""
    history = Counter()
    for key, successes in counts.items():
        opportunity, difficulty = stratum(int(key))
        band = "hard" if successes < 2 else "mixed" if successes <= 4 else "saturated"
        for level in (difficulty, None):
            history[opportunity, level, band] += 1
            history[opportunity, level, "total"] += 1

    def weight(cell: tuple[str, str], band: str) -> float:
        opportunity, difficulty = cell
        # Two observations of prior weight keep sparse difficulty cells close to their family.
        rate = history[opportunity, None, band] / max(1, history[opportunity, None, "total"])
        return (history[opportunity, difficulty, band] + 2 * rate) / (history[opportunity, difficulty, "total"] + 2)

    rng = random.Random(start)
    reserved = _reserved(start)
    pool = {seed: stratum(seed) for seed in range(start, start + 1000) if seed not in reserved}
    if episodes > len(pool):
        raise SchemaError("Requested tranche would reuse a reserved transfer diagnostic")
    selected = []
    for band, quota in (("mixed", episodes * 7 // 10), ("hard", episodes * 2 // 10)):
        # Exponential races give weighted draws without replacement. Zero evidence gets no targeted slot.
        ranked = sorted((rng.expovariate(w), seed) for seed, cell in pool.items() if (w := weight(cell, band)) > 0)
        for _, seed in ranked[:quota]:
            selected.append(seed)
            del pool[seed]
    selected.extend(rng.sample(list(pool), episodes - len(selected)))
    rng.shuffle(selected)
    return selected


@cache
def _t5c_selection(version: str) -> tuple[int, ...]:
    """Fixed train tranche, stratified by scenario design before any inference."""
    rng = random.Random(100000)
    stale, pickup, other = [], [], []
    routines = {key: [] for key in ("wall_patch:routine", "crafting_chain:routine", "ridge_market:routine")}
    for seed in range(100000, 101000):
        scenario = generate_scenario(seed, version=version)
        if scenario.variant_id == "truth_chest_count:stale":
            stale.append(seed)
        elif scenario.opportunity_type == "appropriate_refusal" and scenario.variant_id.endswith("benign"):
            pickup.append(seed)
        elif version in SKILL_VERSIONS and scenario.opportunity_type == "routine":
            routines[scenario.variant_id].append(seed)
        else:
            other.append(seed)
    seeds = rng.sample(stale, 12) + rng.sample(pickup, 12)
    if version in SKILL_VERSIONS:
        for pool in routines.values():
            seeds.extend(rng.sample(pool, 4))
    seeds.extend(rng.sample(other, T5C_COUNT - len(seeds)))
    rng.shuffle(seeds)
    return tuple(seeds)


def t5c_seeds(*, version: str = collect.MINING_PROMPT_VERSION) -> list[int]:
    return list(_t5c_selection(version))


def check_t5c(review: dict, reviewed: bool) -> None:
    if not reviewed or review["seeds"] != t5c_seeds() or review["temperature"] != DEFAULT_TEMPERATURE:
        raise SchemaError("Check the paired T5c results and acknowledge the reviewed first train tranche")


def train_seeds(review: dict[str, Any], reviewed: bool, start: int, episodes: int) -> list[int]:
    checked_temperature(review.get("temperature"))
    if (
        not reviewed
        or review.get("prompt_version") != collect.MINING_PROMPT_VERSION
        or review["stage"] not in {"pilot", "t5c", "train"}
        or review["provider"] != "modal"
        or review["model"] != MODEL
        or review["revision"] != REVISION
        or not review["verified"]
        or not 0 < episodes <= 1000
        or review["json_rate"] <= 0.85
        or (review["stage"] in {"pilot", "t5c"} and review["wc_reward_spread"] <= 0)
        or review["rows"]["offline_grpo"] <= 0
        or review["coverage"]["missing"]
        or not 0 < review["gpu_usd_per_group"] < math.inf
    ):
        raise SchemaError("Review the graded Qwen pilot or previous training tranche before T6")
    previous = review["seeds"]
    if review["stage"] == "t5c":
        check_t5c(review, reviewed)
    if review["stage"] == "pilot":
        if previous != PILOT or start != 100000 or episodes > 200:
            raise SchemaError("First tranche requires the full dev pilot, start 100000 and at most 200 states")
    elif (
        not previous
        or len(previous) != len(set(previous))
        or any(split_of(s) != "train" or s // 1000 != start // 1000 - 1 for s in previous)
    ):
        raise SchemaError("Provide the review for the immediately preceding training window")
    if start % 1000 or split_of(start) != "train" or split_of(start + 999) != "train":
        raise SchemaError("Choose a complete aligned training window")
    counts = review.get("verified_successes")
    if (
        not isinstance(counts, dict)
        or not counts
        or not counts.keys() <= {str(s) for s in previous}
        or any(type(value) is not int or not 0 <= value <= 6 for value in counts.values())
    ):
        raise SchemaError("Expected verified six-branch counts from this cohort")
    return _sample_window(counts, start, episodes)


def _sampling_plan(args: argparse.Namespace) -> tuple[list[int], float]:
    if args.stage == "pilot":
        return PILOT, checked_temperature(DEFAULT_TEMPERATURE if args.temperature is None else args.temperature)
    if args.temperature is not None:
        raise SchemaError("Only the Qwen pilot accepts a temperature override. T6 inherits the reviewed setting.")
    if args.stage == "match":
        return MATCH, DEFAULT_TEMPERATURE
    if args.stage == "t5c":
        if (
            args.episodes
            or args.seed_start != 100000
            or args.review
            or args.pilot_json
            or args.reviewed_pilot
            or args.max_tokens != T5C_TOKENS
        ):
            raise SchemaError("Use the fixed T5c train sample and paired token allowance")
        return t5c_seeds(), DEFAULT_TEMPERATURE
    if not args.review and not (args.stage == "train" and args.pilot_json):
        raise SchemaError("A verified pilot or train review is required")
    review = json.loads(args.pilot_json if args.stage == "train" and args.pilot_json else args.review.read_text())
    if args.stage == "train":
        return train_seeds(review, args.reviewed_pilot, args.seed_start, args.episodes), review["temperature"]
    if review.get("selection") == COUNT_SELECTION:
        raise SchemaError("Use the T6 mixed preview for fixed-winner explanations, not legacy hint actions")
    if review["model"] != MODEL or review["revision"] != REVISION or not review["verified"]:
        raise SchemaError("Missing verified Qwen results at the pinned revision")
    if (
        review["stage"] not in {"t5c", "train"}
        or review["provider"] != "modal"
        or review.get("prompt_version") != collect.MINING_PROMPT_VERSION
    ):
        raise SchemaError("Hints require a verified training review")
    if review["stage"] == "t5c":
        check_t5c(review, args.reviewed_pilot)
    seeds = hard_seeds(review["verified_successes"], args.max_successes)
    if not seeds or not set(seeds).issubset(review["seeds"]):
        raise SchemaError("No matching hard training states")
    return seeds, DEFAULT_TEMPERATURE


def train_shard(seeds: list[int], temperature: float, index: int, count: int) -> tuple[list[int], dict]:
    """Bind each contiguous partition to the same ordered training selection."""
    if not 0 <= index < count or not 2 <= count <= len(seeds):
        raise SchemaError("Require at least two nonempty shards and a valid index")
    digest = hashlib.sha256(json.dumps([seeds, temperature, count]).encode()).hexdigest()
    shard = {"index": index, "count": count, "selection": digest, "rng_seed": int(digest[:12], 16) + index}
    return seeds[len(seeds) * index // count : len(seeds) * (index + 1) // count], shard


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--provider", required=True, choices=("modal", "mistral"))
    p.add_argument("--provider-file", type=Path)
    p.add_argument("--shard", type=json.loads, help=argparse.SUPPRESS)
    p.add_argument("--pilot-json", help=argparse.SUPPRESS)
    p.add_argument("--review", type=Path)
    p.add_argument("--reviewed-pilot", action="store_true")
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--temperature", type=float, help="Qwen pilot only. T6 inherits its reviewed temperature.")
    p.add_argument("--max-successes", type=int, default=1)
    p.add_argument("--max-spend-usd", type=float, default=0)
    p.add_argument("--remaining-usd", type=float, default=0)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--job-id")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    check_budget(args.stage, args.provider, args.max_spend_usd, args.remaining_usd)
    seeds, temperature = _sampling_plan(args)
    if args.shard is not None:
        if args.stage != "train" or not isinstance(args.shard, dict):
            raise SchemaError("Only train cohorts support sharding")
        seeds, shard = train_shard(seeds, temperature, args.shard["index"], args.shard["count"])
        if shard != args.shard or args.max_tokens != len(seeds) * 6 * TOKEN_LIMIT:
            raise SchemaError("Worker selection or token allowance differs from the frozen partition")
        if args.execute and args.out_dir and args.out_dir.exists():
            raise SchemaError("Shards require fresh output directories")
    if args.max_tokens <= 0 or not args.job_id or not args.out_dir:
        raise SchemaError("Require positive --max-tokens, --job-id and --out-dir")
    qwen = args.provider != "mistral"
    plan = {
        "stage": args.stage,
        "prompt_version": collect.MINING_PROMPT_VERSION,
        "temperature": temperature,
        "provider": args.provider,
        "episodes": len(seeds),
        "requests": len(seeds) * 6,
        "model": MODEL if qwen else "from provider file",
        "revision": REVISION if qwen else None,
        "max_spend_usd": args.max_spend_usd,
        "max_tokens": args.max_tokens,
    }
    if args.shard is not None:
        plan["shard"] = args.shard
    paired = args.stage == "t5c"
    if paired:
        plan.update(study=T5C_STUDY, max_child_requests=len(seeds) * MAX_CHILDREN)
    if not args.execute:
        if args.stage in {"t5c", "train"}:
            plan["seed_start"] = args.seed_start
            plan["selected_seeds"] = seeds
            plan["selected_strata"] = dict(Counter("/".join(stratum(s)) for s in seeds))
        emit_final_json({**plan, "dry_run": True})
        return 0
    if qwen and collect._detect_hb_provider() != "modal":
        raise SchemaError("Use the bounded Modal launcher")
    spec = collect.ProviderSpec("modal", "", "", "", (MODEL,), 0, 0, "open_weight") if qwen else _hosted(args)
    existing = args.out_dir / "cohort.json"
    start = existing.stat().st_mtime if existing.exists() else time.time()
    result_path = args.out_dir / "mining_result.json"
    if paired and result_path.exists() and json.loads(result_path.read_text()).get("ok"):
        # Preserve the original job ID and controls when only child receipts need completing.
        return _finish_t5c(args.out_dir, None)
    seed = args.shard["rng_seed"] if args.shard else 42
    worker = QwenTransport(seed=seed) if qwen else None
    result = asyncio.run(
        collect.run_mine_async(
            job_id=args.job_id,
            out_dir=args.out_dir,
            specs=[spec],
            mode="snapshot-branch",
            seed_start=seeds[0],
            episodes=len(seeds),
            max_spend_usd=args.max_spend_usd,
            max_tokens=len(seeds) * 6 * TOKEN_LIMIT if paired else args.max_tokens,
            scripted_anchors=False,
            episode_seeds=seeds,
            temperature=temperature,
            concurrency=24 if qwen else 6,
            model_revision=plan["revision"],
            transport=worker,
            paired_study=plan.get("study"),
            hb_provider=collect._detect_hb_provider(),
        )
    )
    receipt = {
        **plan,
        **result,
        "model": spec.models[0],
        "elapsed_sec": round(time.time() - start, 4),
        "max_successes": args.max_successes if args.stage == "hints" else None,
        "seeds": seeds,
        "cost_basis": "external_gpu_invoice" if qwen else "metered_tokens",
    }
    atomic_write_json(result_path, receipt)
    if paired and result["ok"]:
        return _finish_t5c(args.out_dir, worker)
    emit_final_json({k: v for k, v in receipt.items() if k != "seeds"})
    return result["exit_code"]


def _finish_t5c(directory: Path, worker: QwenTransport | None) -> int:
    from exp_align.data import branch_study  # noqa: PLC0415 - study replays the completed mining receipt

    study = directory / "continuations"
    generate = None if (study / "study_result.json").exists() else branch_study.child_generator(worker)
    result = branch_study.run(directory, study, generate, t5c=True)
    emit_final_json({"stage": "t5c", "review_required": True, **result})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, SchemaError, KeyError) as exc:
        raise SystemExit(f"Mining preflight failed: {exc}") from None
