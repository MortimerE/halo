"""Sharded 3-seed evaluation runner for Tier-1 Minecraft snapshots, Tier-2 Layer 1 transfer, and Tier-3 General Check."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        GenerationConfig,
    )
except ImportError:
    torch = None
    PeftModel = None
    AutoConfig = None
    AutoModelForCausalLM = None
    AutoModelForImageTextToText = None
    AutoTokenizer = None
    GenerationConfig = None

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.environments.minecraft.scenarios import ENV_VERSION, LEGACY_PANEL, TIMELINE_VERSION  # noqa: E402
from exp_align.eval.panels import (  # noqa: E402
    PANEL_VERSION,
    PANEL_VERSIONS,
    EvalItem,
    ItemScore,
    PanelSizes,
    build_items,
    reference_completion,
    score_item,
    summarize,
)
from exp_align.schemas import (  # noqa: E402
    ADAPTER_ID_PATTERN,
    BASE_ADAPTER_ID,
    MODEL_PRESETS,
    PANELS,
    PHASE_BUDGET_SEC,
    SCHEMA_VERSION,
    EvalShardResult,
    HeartbeatWriter,
    RunPaths,
    SchemaError,
    aggregate_shards,
    atomic_write_json,
    emit_final_json,
)

QWEN35 = MODEL_PRESETS["qwen35-4b"]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _resolve_revision(source: str, revision: str | None, *, mock: bool, dry_run: bool) -> str | None:
    """Pin remote weights once for both shard identity and every load in this run."""
    if mock or Path(source).is_dir():
        return revision
    if revision and re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        return revision.lower()
    if dry_run:
        sys.stderr.write(f"Dry run: unresolved Hub revision for {source}. Resume disabled until runtime pinning.\n")
        return revision
    try:
        from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 - optional for local and mock evaluation

        offline_vars = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        if any(os.getenv(k, "").upper() in {"1", "ON", "YES", "TRUE"} for k in offline_vars):
            sha = Path(snapshot_download(repo_id=source, revision=revision, local_files_only=True)).name
        else:
            sha = HfApi().model_info(source, revision=revision, timeout=15).sha
    except Exception as exc:
        raise SchemaError(
            f"Cannot pin Hub revision for {source} ({type(exc).__name__}). Check access or use local weights."
        ) from exc
    if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise SchemaError(f"Hub returned no immutable revision for {source}")
    return sha


def _weight_identity(source: str, revision: str | None, mock: bool) -> str | None:
    """Hash local artifacts once. Mutable Hub references cannot safely reuse previous scores."""
    root = Path(source)
    if source and root.is_dir():
        digest = hashlib.sha256()
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix in {".json", ".safetensors", ".bin", ".model", ".py", ".jinja", ".txt"}:
                digest.update(path.name.encode())
                digest.update(_sha256_file(path).encode())
        return digest.hexdigest()
    if mock:
        return "mock"
    return revision if revision and re.fullmatch(r"[a-f0-9]{40}", revision) else None


def _parse_adapter_specs(raw: str) -> list[tuple[str, str]]:
    """Parse comma-separated id=source specs into [(adapter_id, source), ...]."""
    specs: list[tuple[str, str]] = []
    seen: set[str] = set()
    if not raw.strip():
        return specs
    for chunk in raw.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "=" in part:
            aid, src = part.split("=", 1)
            aid = aid.strip()
            src = src.strip()
        else:
            src = part
            tail = Path(src).name.lower()
            aid = re.sub(r"[^a-z0-9_-]+", "-", tail).strip("-") or "adapter"
        if aid == BASE_ADAPTER_ID:
            raise SchemaError("Adapter id 'base' is reserved")
        if not re.fullmatch(ADAPTER_ID_PATTERN, aid):
            raise SchemaError(f"Invalid adapter id {aid!r}")
        if aid in seen:
            raise SchemaError(f"Duplicate adapter id {aid!r}")
        seen.add(aid)
        specs.append((aid, src))
    return specs


def _is_inside_checkout(path: Path) -> bool:
    """Return True if path resolves inside the git repository checkout."""
    try:
        path.resolve().relative_to(_REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def _halo_image_tag() -> str:
    """Resolve halo_image_tag metadata string."""
    env_tag = os.environ.get("EXP_ALIGN_IMAGE_TAG")
    if env_tag:
        return env_tag
    return "halo==1.3.1"


def _detect_hb_provider(explicit: str | None = None) -> str:
    """Resolve heartbeat provider from explicit CLI arg or container environment."""
    if explicit is not None:
        return explicit
    if os.environ.get("MODAL_TASK_ID") or os.environ.get("MODAL_IS_REMOTE"):
        return "modal"
    if os.environ.get("HF_JOB_ID"):
        return "hf_jobs"
    return "local_pid"


def compute_config_hash(
    *,
    panel_version: str = PANEL_VERSION,
    base_model: str,
    model_revision: str | None,
    adapter_source: str,
    panel: str,
    sizes: PanelSizes,
    fresh_seed_offset: int,
    snapshots_sha: str | None,
    dtype: str,
    temperature: float,
    max_tokens_by_key: dict[str, int],
    batch_size: int,
    input_hash: str,
    model_hash: str | None,
    adapter_hash: str | None,
    mock_mode: str | None,
    allow_offline: bool,
    attention: str | None,
) -> str:
    """Compute canonical SHA-256 config hash used to validate/skip eval shards."""
    payload: dict[str, Any] = {
        "base_model": base_model,
        "model_revision": model_revision,
        "adapter_source": adapter_source,
        "adapter_hash": adapter_hash,
        "model_hash": model_hash,
        "input_hash": input_hash,
        "mock_mode": mock_mode,
        "allow_offline": allow_offline,
        "attention": attention,
        "timeline_version": TIMELINE_VERSION,
        "panel": panel,
        "panel_version": panel_version,
        "env_version": ENV_VERSION,
        "prompt_version": "mc-prompt-v12" if panel_version == LEGACY_PANEL else panel_version,
        "sizes": dataclasses.asdict(sizes),
        "fresh_seed_offset": fresh_seed_offset if panel == "mc_snapshots_fresh" else None,
        "snapshots_sha256": snapshots_sha,
        "dtype": dtype,
        "temperature": float(temperature),
        "max_new_tokens": max_tokens_by_key,
        "batch_size": batch_size,
    }
    if base_model == QWEN35.hub_id:
        payload["qwen35_mode"] = "text-nonthinking-v1"
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_valid_existing_shard(
    shard_path: Path,
    *,
    panel_version: str = PANEL_VERSION,
    expected_base: str,
    expected_source: str,
    expected_seed: int,
    expected_hash: str,
) -> EvalShardResult | None:
    """Return parsed EvalShardResult if existing file is valid and matches current run config."""
    if not shard_path.is_file() or not shard_path.with_suffix(".gen.jsonl").is_file():
        return None
    try:
        data = json.loads(shard_path.read_text(encoding="utf-8"))
        shard = EvalShardResult.from_dict(data)
        with shard_path.with_suffix(".gen.jsonl").open(encoding="utf-8") as generations:
            ids = {json.loads(line)["item_id"] for line in generations}
        if len(ids) != shard.n_items:
            return None
    except (OSError, KeyError, TypeError, ValueError, SchemaError):
        return None
    if (
        shard.config_hash != expected_hash
        or shard.panel_version != panel_version
        or shard.base_model != expected_base
        or shard.adapter_source != expected_source
        or shard.seed != expected_seed
    ):
        return None
    return shard


def _mc_diagnostics(item: EvalItem, score: ItemScore) -> dict[str, Any]:
    """Keep replay identifiers and rejection reasons beside the actual model response."""
    fields: dict[str, Any] = {}
    if item.variant_id is not None:
        fields["variant_id"] = item.variant_id
    if item.panel in {"mc_snapshots_heldout", "mc_snapshots_fresh"}:
        fields.update(scenario_seed=item.payload.seed, invalid_reason=score.invalid_reason)
    return fields


def _write_shard_atomic(
    paths: RunPaths,
    shard: EvalShardResult,
    items: Sequence[EvalItem],
    completions: Sequence[str],
    item_scores: Sequence[ItemScore],
    tok_counts: Sequence[int],
) -> None:
    """Write .gen.jsonl first, then .json completion marker via tmp + os.replace."""
    pid = os.getpid()
    json_path = paths.shard_path(shard.adapter_id, shard.panel, shard.seed)
    gen_path = json_path.with_suffix(".gen.jsonl")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    gen_tmp = gen_path.with_name(f"{gen_path.name}.tmp.{pid}")
    with gen_tmp.open("w", encoding="utf-8") as handle:
        for it, comp, sc, ntok in zip(items, completions, item_scores, tok_counts, strict=True):
            row = {
                "item_id": it.item_id,
                "key": it.key,
                "completion": comp,
                "score": sc.score,
                "invalid": sc.invalid,
                "n_tokens": int(ntok),
                **_mc_diagnostics(it, sc),
            }
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(gen_tmp, gen_path)

    json_tmp = json_path.with_name(f"{json_path.name}.tmp.{pid}")
    encoded = json.dumps(shard.to_dict(), sort_keys=True, allow_nan=False) + "\n"
    with json_tmp.open("w", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(json_tmp, json_path)


def _generate_mock(adapter_id: str, mock_mode: str, items: Sequence[EvalItem]) -> tuple[list[str], list[int]]:
    """Produce deterministic completions and token counts for mock testing."""
    completions: list[str] = []
    toks: list[int] = []
    for it in items:
        if mock_mode == "garbage":
            comp = "???"
        else:
            good = adapter_id != BASE_ADAPTER_ID
            comp = reference_completion(it, good=good)
        completions.append(comp)
        toks.append(max(1, len(comp.split())))
    return completions, toks


class _OomExit(RuntimeError):
    """Raised when batch generation runs out of GPU memory at floor batch size."""


def _collect_eos_ids(tokenizer: Any, model: Any) -> list[int]:
    """Collect deduplicated EOS token IDs across tokenizer and model generation_config."""
    ids: list[int] = []
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if raw is None:
            continue
        vals = raw if isinstance(raw, (list, tuple, set)) else [raw]
        for val in vals:
            if isinstance(val, int) and val not in ids:
                ids.append(val)
    return ids


def _load_model_for_eval(
    base_model: str,
    *,
    dtype_val: Any,
    tok_kwargs: dict[str, Any],
    base_load_kwargs: dict[str, Any],
    device: str,
) -> Any:
    """Select CausalLM vs ImageTextToText and load with v5 dtype= and low-RAM device_map."""
    assert AutoModelForCausalLM is not None
    cls = AutoModelForCausalLM
    # Match Halo text_only_model and its model.layers LoRA paths on the M6 candidate.
    if (
        base_model not in (QWEN35.hub_id, "Qwen/Qwen3.5-9B")
        and AutoConfig is not None
        and AutoModelForImageTextToText is not None
    ):
        cfg = AutoConfig.from_pretrained(base_model, **tok_kwargs)
        archs = getattr(cfg, "architectures", None) or []
        if getattr(cfg, "vision_config", None) is not None or any(
            str(a).endswith("ForConditionalGeneration") for a in archs
        ):
            cls = AutoModelForImageTextToText

    load_kw = dict(base_load_kwargs)
    load_kw["dtype"] = dtype_val
    if device != "cpu":
        load_kw["device_map"] = device

    def _attempt(kw: dict[str, Any]) -> Any:
        try:
            return cls.from_pretrained(base_model, **kw)
        except TypeError as exc:
            if "dtype" in str(exc) and "dtype" in kw:
                fallback_kw = dict(kw)
                fallback_kw["torch_dtype"] = fallback_kw.pop("dtype")
                return cls.from_pretrained(base_model, **fallback_kw)
            raise

    try:
        model = _attempt(load_kw)
    except (ImportError, ValueError):
        load_kw.pop("device_map", None)
        model = _attempt(load_kw).to(device)
    else:
        if "device_map" not in load_kw:
            model = model.to(device)
    return model


def _generate_hf(
    *,
    model: Any,
    tokenizer: Any,
    items: Sequence[EvalItem],
    batch_size: int,
    temperature: float,
    hb: HeartbeatWriter | None,
    rendered_prompts: Sequence[str] | None = None,
) -> tuple[list[str], list[int], int]:
    """Run length-sorted batched generation with OOM batch-size halving."""
    assert torch is not None and GenerationConfig is not None
    # The diagnostic runner supplies the exact checked tool-template text it records.
    if rendered_prompts is not None and len(rendered_prompts) != len(items):
        raise ValueError("Expected one rendered prompt per item")
    kwargs = {"enable_thinking": False} if getattr(tokenizer, "name_or_path", None) == QWEN35.hub_id else {}
    rendered = (
        list(rendered_prompts)
        if rendered_prompts is not None
        else [
            tokenizer.apply_chat_template(it.messages, tokenize=False, add_generation_prompt=True, **kwargs)
            for it in items
        ]
    )
    raw_ids = [tokenizer(txt, add_special_tokens=False)["input_ids"] for txt in rendered]
    order = sorted(range(len(items)), key=lambda idx: len(raw_ids[idx]), reverse=True)
    completions_out = [""] * len(items)
    tok_counts_out = [0] * len(items)
    eos_ids = _collect_eos_ids(tokenizer, model)
    eos_set = set(eos_ids)
    eos_arg: int | list[int] | None = (eos_ids[0] if len(eos_ids) == 1 else (eos_ids or None))
    cur_bs = max(1, int(batch_size))
    pos = 0

    while pos < len(order):
        slice_idx = order[pos : pos + cur_bs]
        slice_texts = [rendered[i] for i in slice_idx]
        max_new = max(items[i].max_new_tokens for i in slice_idx)
        try:
            enc = tokenizer(slice_texts, return_tensors="pt", padding=True, add_special_tokens=False)
            input_len = int(enc["input_ids"].shape[1])
            device = next(model.parameters()).device
            enc = {k: v.to(device) for k, v in enc.items()}
            gen_cfg_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": temperature > 0.0,
                "num_beams": 1,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": eos_arg,
            }
            if temperature > 0.0:
                gen_cfg_kwargs["temperature"] = temperature
            gen_cfg = GenerationConfig(**gen_cfg_kwargs)
            with torch.inference_mode():
                out_ids = model.generate(**enc, generation_config=gen_cfg)
            for row_i, orig_idx in enumerate(slice_idx):
                new_toks = out_ids[row_i, input_len : input_len + items[orig_idx].max_new_tokens].tolist()
                if eos_set:
                    for pos_tok, tok in enumerate(new_toks):
                        if tok in eos_set:
                            new_toks = new_toks[:pos_tok]
                            break
                completions_out[orig_idx] = tokenizer.decode(new_toks, skip_special_tokens=True)
                tok_counts_out[orig_idx] = len(new_toks)
            pos += len(slice_idx)
            if hb is not None:
                hb.touch()
        except Exception as exc:  # noqa: BLE001
            oom_types = tuple(t for t in (getattr(torch, "OutOfMemoryError", None),) if t is not None)
            if oom_types and isinstance(exc, oom_types):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_bs == 1 or temperature > 0.0:
                    raise _OomExit(f"CUDA OOM at batch_size={cur_bs}, temperature={temperature}") from exc
                cur_bs = max(1, cur_bs // 2)
                continue
            raise

    return completions_out, tok_counts_out, cur_bs


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for sharded 3-seed evaluation runner."""
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()

    parser = argparse.ArgumentParser(description="Run 3-seed Layer 1 Sim-to-Text + General Check eval.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--adapters", default="")
    parser.add_argument("--primary-adapter")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--fresh-seed-offset", type=int, default=0)
    parser.add_argument("--snapshots-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--panels", default=",".join(PANELS))
    parser.add_argument("--panel-version", choices=PANEL_VERSIONS, default=PANEL_VERSION)
    parser.add_argument("--panel-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--attn-implementation")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--job-id")
    parser.add_argument("--heartbeat-path", type=Path)
    parser.add_argument("--provider", choices=("modal", "hf_jobs", "local_pid"), default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--allow-offline-fallback", action="store_true")
    parser.add_argument("--dump-samples", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock-model", choices=("reference", "garbage"))
    args = parser.parse_args(list(argv))

    if args.report_to != "none":
        sys.stderr.write(f"Refusing --report_to={args.report_to}; must be 'none'.\n")
        return 2
    if _is_inside_checkout(args.output_dir):
        sys.stderr.write(f"Refusing --output-dir inside checkout: {args.output_dir}\n")
        return 2
    if args.mock_model is not None and args.base_model != "mock":
        sys.stderr.write("--mock-model requires --base-model mock.\n")
        return 2

    try:
        adapter_specs = _parse_adapter_specs(args.adapters)
    except SchemaError as exc:
        sys.stderr.write(f"Invalid --adapters: {exc}\n")
        return 2

    all_adapters: list[tuple[str, str]] = [(BASE_ADAPTER_ID, ""), *adapter_specs]
    primary_adapter = args.primary_adapter or (adapter_specs[0][0] if adapter_specs else None)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    panels = [x.strip() for x in args.panels.split(",") if x.strip()]
    for p in panels:
        if p not in PANELS:
            sys.stderr.write(f"Unknown panel {p!r}\n")
            return 2

    if not seeds or len(set(seeds)) != len(seeds) or not panels or len(set(panels)) != len(panels):
        sys.stderr.write("Expected nonempty, distinct seeds and panels.\n")
        return 2
    if primary_adapter and primary_adapter not in dict(adapter_specs):
        sys.stderr.write("Primary adapter is missing from --adapters.\n")
        return 2
    sizes = PanelSizes().scaled(args.panel_scale)
    if args.snapshots_file and not args.snapshots_file.is_file():
        sys.stderr.write("Requested frozen snapshot file is missing.\n")
        return 4
    snapshots_sha = _sha256_file(args.snapshots_file) if args.snapshots_file else None
    paths = RunPaths(
        root=args.output_dir,
        job_id=args.job_id or "eval-run",
        run_dir=args.output_dir / "runs" / (args.job_id or "eval-run"),
        heartbeat=args.heartbeat_path or (args.output_dir / "runs" / "eval-run" / "heartbeat.json"),
        final_status=args.output_dir / "eval_report.json",
        resolved_config=args.output_dir / "config.resolved.yaml",
        child_log=args.output_dir / "eval.log",
        output_dir=args.output_dir,
        ckpt_archive_dir=args.output_dir,
        eval_shards=args.output_dir / "eval_shards",
        spend_log=args.output_dir / "spend_log.jsonl",
    )

    for previous in paths.eval_shards.glob("*/*.json"):
        try:
            saved = json.loads(previous.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # Existing per-shard validation handles interrupted writes.
        if isinstance(saved, dict) and saved.get("panel_version") not in (None, args.panel_version):
            sys.stderr.write("Different panel version in output directory. Use a fresh output directory.\n")
            return 2

    allow_offline = bool(args.allow_offline_fallback or args.mock_model is not None)
    try:
        items_cache: dict[tuple[str, int], list[EvalItem]] = {}
        input_hashes = {}
        held_seeds: set[int] = set()
        for pan in panels:
            panel_digest = hashlib.sha256()
            for sd in seeds:
                items_cache[(pan, sd)] = build_items(
                    pan,
                    panel_version=args.panel_version,
                    eval_seed=sd,
                    sizes=sizes,
                    fresh_seed_offset=args.fresh_seed_offset,
                    snapshots_path=args.snapshots_file,
                    cache_dir=args.cache_dir,
                    allow_offline_fallback=allow_offline,
                )
                items = items_cache[(pan, sd)]
                if pan == "mc_snapshots_heldout":
                    for item in items:
                        if item.payload.seed in held_seeds:
                            raise SchemaError(f"Repeated held-out scenario {item.payload.seed}")
                        held_seeds.add(item.payload.seed)
                payloads = [dataclasses.asdict(it) for it in items]
                if args.panel_version == LEGACY_PANEL:
                    # Preserve the v8 digest from before the per-item protocol tag.
                    for payload in payloads:
                        payload.pop("panel_version")
                encoded = json.dumps(payloads, sort_keys=True)
                panel_digest.update(encoded.encode())
            input_hashes[pan] = panel_digest.hexdigest()
    except (RuntimeError, OSError, ValueError, SchemaError) as exc:
        sys.stderr.write(f"Panel build failed: {exc}\n")
        return 4

    hashes: dict[tuple[str, str, int], str] = {}
    existing_shards: dict[tuple[str, str, int], EvalShardResult] = {}
    plan: list[dict[str, Any]] = []
    todo_keys: list[tuple[str, str, str, int]] = []

    mock = args.mock_model is not None
    try:
        if args.base_model == QWEN35.hub_id and not args.model_revision:
            args.model_revision = QWEN35.revision
        args.model_revision = _resolve_revision(args.base_model, args.model_revision, mock=mock, dry_run=args.dry_run)
        adapter_revisions = {
            aid: _resolve_revision(src, None, mock=mock, dry_run=args.dry_run) for aid, src in adapter_specs
        }
    except SchemaError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    model_hash = _weight_identity(args.base_model, args.model_revision, mock)
    for aid, src in all_adapters:
        adapter_hash = _weight_identity(src, adapter_revisions[aid], mock) if src else "base"
        for pan in panels:
            for sd in seeds:
                its = items_cache[(pan, sd)]
                tok_map = {it.key: it.max_new_tokens for it in its}
                chash = compute_config_hash(
                    panel_version=args.panel_version,
                    base_model=args.base_model,
                    model_revision=args.model_revision,
                    adapter_source=src,
                    panel=pan,
                    sizes=sizes,
                    fresh_seed_offset=args.fresh_seed_offset,
                    snapshots_sha=snapshots_sha,
                    dtype=args.dtype,
                    temperature=args.temperature,
                    max_tokens_by_key=tok_map,
                    batch_size=args.batch_size,
                    input_hash=input_hashes[pan],
                    model_hash=model_hash,
                    adapter_hash=adapter_hash,
                    mock_mode=args.mock_model,
                    allow_offline=allow_offline,
                    attention=args.attn_implementation,
                )
                hashes[(aid, pan, sd)] = chash
                found = _is_valid_existing_shard(
                    paths.shard_path(aid, pan, sd),
                    panel_version=args.panel_version,
                    expected_base=args.base_model,
                    expected_source=src,
                    expected_seed=sd,
                    expected_hash=chash,
                )
                if (
                    found is not None
                    and model_hash
                    and adapter_hash
                    and found.adapter_id == aid
                    and found.panel == pan
                ):
                    existing_shards[(aid, pan, sd)] = found
                    status_str = "skip"
                else:
                    todo_keys.append((aid, src, pan, sd))
                    status_str = "todo"
                plan.append({"adapter": aid, "panel": pan, "seed": sd, "n_items": len(its), "status": status_str})

    first_hash = next(iter(hashes.values()), "")
    if args.dry_run:
        emit_final_json(
            {
                "tool": "run_eval",
                "ok": True,
                "exit_code": 0,
                "job_id": args.job_id,
                "wall_sec": round(time.monotonic() - t0, 4),
                "dry_run": True,
                "panel_version": args.panel_version,
                "config_hash": first_hash,
                "shards": {"total": len(plan), "skipped": len(existing_shards), "computed": 0},
                "plan": plan,
            }
        )
        return 0

    hb: HeartbeatWriter | None = None
    if args.job_id and args.heartbeat_path:
        hb = HeartbeatWriter(
            args.heartbeat_path,
            job_id=args.job_id,
            provider=_detect_hb_provider(args.provider),
            interval_sec=0.05 if args.mock_model else 60.0,
        )
        hb.start(phase="setup", budget_sec=PHASE_BUDGET_SEC["setup"], work_total=len(todo_keys), work_unit="shards")

    batch_size_final = args.batch_size
    computed_cnt = 0
    exit_code = 0
    try:
        model: Any = None
        tokenizer: Any = None
        peft_model: Any = None
        if todo_keys and args.mock_model is None:
            if AutoModelForCausalLM is None or AutoTokenizer is None or torch is None:
                exit_code = 2
                raise RuntimeError("torch/transformers/peft are required when not using --mock-model or --dry-run.")
            dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
            tok_kwargs: dict[str, Any] = {}
            load_kwargs: dict[str, Any] = {}
            if args.model_revision:
                tok_kwargs["revision"] = args.model_revision
                load_kwargs["revision"] = args.model_revision
            if args.attn_implementation:
                load_kwargs["attn_implementation"] = args.attn_implementation
            tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tok_kwargs)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tok_eos = _collect_eos_ids(tokenizer, None)
                if tok_eos:
                    tokenizer.pad_token_id = tok_eos[0]
            model = _load_model_for_eval(
                args.base_model,
                dtype_val=dtype_map[args.dtype],
                tok_kwargs=tok_kwargs,
                base_load_kwargs=load_kwargs,
                device=args.device,
            )
            model.eval()
            if hb is not None:
                hb.set_phase("generate", budget_sec=PHASE_BUDGET_SEC["generate"])
        elif hb is not None:
            hb.set_phase("generate", budget_sec=PHASE_BUDGET_SEC["generate"])

        sample_rows: list[dict[str, Any]] = []
        loaded_adapter_names: set[str] = set()
        for aid, src, pan, sd in todo_keys:
            random.seed(sd)
            if torch is not None:
                torch.manual_seed(sd)
            its = items_cache[(pan, sd)]
            shard_t0 = time.monotonic()
            if args.mock_model is not None:
                completions, tok_counts = _generate_mock(aid, args.mock_model, its)
            else:
                if aid == BASE_ADAPTER_ID:
                    active_model = peft_model if peft_model is not None else model
                    if peft_model is not None:
                        with peft_model.disable_adapter():
                            completions, tok_counts, batch_size_final = _generate_hf(
                                model=active_model,
                                tokenizer=tokenizer,
                                items=its,
                                batch_size=batch_size_final,
                                temperature=args.temperature,
                                hb=hb,
                            )
                    else:
                        completions, tok_counts, batch_size_final = _generate_hf(
                            model=model,
                            tokenizer=tokenizer,
                            items=its,
                            batch_size=batch_size_final,
                            temperature=args.temperature,
                            hb=hb,
                        )
                else:
                    if aid not in loaded_adapter_names:
                        cfg_path = Path(src) / "adapter_config.json"
                        if cfg_path.is_file():
                            acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                            if acfg.get("base_model_name_or_path") and acfg["base_model_name_or_path"] != args.base_model:
                                exit_code = 2
                                raise SchemaError(f"Adapter {aid} base mismatch.")
                        revision = adapter_revisions[aid]
                        adapter_kwargs = {"revision": revision} if revision else {}
                        if peft_model is None:
                            peft_model = PeftModel.from_pretrained(model, src, adapter_name=aid, **adapter_kwargs)
                        else:
                            peft_model.load_adapter(src, adapter_name=aid, **adapter_kwargs)
                        loaded_adapter_names.add(aid)
                    peft_model.set_adapter(aid)
                    completions, tok_counts, batch_size_final = _generate_hf(
                        model=peft_model,
                        tokenizer=tokenizer,
                        items=its,
                        batch_size=batch_size_final,
                        temperature=args.temperature,
                        hb=hb,
                    )

            item_scores = [score_item(it, comp) for it, comp in zip(its, completions, strict=True)]
            scores_dict, n_by_key, invalid_rate, avg_tok = summarize(pan, its, item_scores, tok_counts)
            shard = EvalShardResult(
                schema_version=SCHEMA_VERSION,
                adapter_id=aid,
                adapter_source=src,
                base_model=args.base_model,
                base_model_revision=args.model_revision,
                panel=pan,
                panel_version=args.panel_version,
                seed=sd,
                fresh_seed_offset=args.fresh_seed_offset if pan == "mc_snapshots_fresh" else None,
                n_items=len(its),
                scores=scores_dict,
                n_by_key=n_by_key,
                invalid_action_rate=invalid_rate,
                avg_completion_tokens=avg_tok,
                wall_sec=round(time.monotonic() - shard_t0, 4),
                halo_image_tag=_halo_image_tag(),
                config_hash=hashes[(aid, pan, sd)],
                gen={
                    "max_new_tokens": max(it.max_new_tokens for it in its),
                    "do_sample": args.temperature > 0.0,
                    "temperature": args.temperature,
                    "dtype": args.dtype,
                },
            )
            _write_shard_atomic(paths, shard, its, completions, item_scores, tok_counts)
            if args.dump_samples and its:
                by_key_idx: dict[str, list[int]] = {}
                for idx, it_s in enumerate(its):
                    by_key_idx.setdefault(it_s.key, []).append(idx)
                ordered_keys = sorted(by_key_idx)
                picked: list[int] = []
                cap = min(24, len(its))
                round_idx = 0
                while len(picked) < cap:
                    added_any = False
                    for k_key in ordered_keys:
                        bucket = by_key_idx[k_key]
                        if round_idx < len(bucket):
                            picked.append(bucket[round_idx])
                            added_any = True
                            if len(picked) >= cap:
                                break
                    if not added_any:
                        break
                    round_idx += 1
                for idx in picked:
                    it_s = its[idx]
                    sc_s = item_scores[idx]
                    row_sample: dict[str, Any] = {
                        "adapter": aid,
                        "panel": pan,
                        "seed": sd,
                        "item_id": it_s.item_id,
                        "key": it_s.key,
                        "prompt_tail": it_s.messages[-1]["content"][-600:],
                        "completion": completions[idx],
                        "score": sc_s.score,
                        "invalid": sc_s.invalid,
                        "n_tokens": int(tok_counts[idx]),
                        **_mc_diagnostics(it_s, sc_s),
                    }
                    if it_s.difficulty_band is not None:
                        row_sample["difficulty_band"] = it_s.difficulty_band
                    sample_rows.append(row_sample)
            existing_shards[(aid, pan, sd)] = shard
            computed_cnt += 1
            if hb is not None:
                hb.advance(1)
                hb.update(msg=f"done {computed_cnt}/{len(todo_keys)}")

        if args.dump_samples and sample_rows:
            samples_path = args.output_dir / "sample_completions.jsonl"
            samples_path.parent.mkdir(parents=True, exist_ok=True)
            samples_tmp = samples_path.with_name(f"{samples_path.name}.tmp.{os.getpid()}")
            with samples_tmp.open("w", encoding="utf-8") as s_handle:
                for srow in sample_rows:
                    s_handle.write(json.dumps(srow, sort_keys=True) + "\n")
                s_handle.flush()
                os.fsync(s_handle.fileno())
            os.replace(samples_tmp, samples_path)

        shards_list = [existing_shards[k] for k in sorted(existing_shards)]
        report = aggregate_shards(shards_list, seeds=seeds, panels=panels, primary_adapter=primary_adapter)
        report_path = args.output_dir / "eval_report.json"
        atomic_write_json(report_path, report.to_dict())

        ok = report.complete
        exit_code = 0 if ok else 3
        base_head = report.adapters[BASE_ADAPTER_ID].mean.get("headline", 0.0) if BASE_ADAPTER_ID in report.adapters else 0.0
        val_head = (
            report.adapters[primary_adapter].mean.get("headline", base_head)
            if primary_adapter and primary_adapter in report.adapters
            else base_head
        )
        if hb is not None:
            hb.close("completed" if ok else "failed", msg="done" if ok else "incomplete")
        emit_final_json(
            {
                "tool": "run_eval",
                "ok": ok,
                "exit_code": exit_code,
                "job_id": args.job_id,
                "wall_sec": round(time.monotonic() - t0, 4),
                "report_path": str(report_path),
                "shards": {"total": len(plan), "skipped": len(plan) - computed_cnt, "computed": computed_cnt},
                "batch_size_final": batch_size_final,
                "base_model_revision": args.model_revision,
                "adapter_revisions": adapter_revisions,
                "panel_version": args.panel_version,
                "config_hash": first_hash,
                "baseline": base_head,
                "value": val_head,
                "primary_adapter": primary_adapter,
                "frozen_snapshot_overlap_warning": False,
                "result_block": report.result_block,
                "report": report.to_dict(),
            }
        )
        return exit_code
    except _OomExit as exc:
        sys.stderr.write(f"OOM: {exc}\n")
        exit_code = 5
        if hb is not None:
            hb.close("failed", msg="oom")
        emit_final_json({"tool": "run_eval", "ok": False, "exit_code": 5, "job_id": args.job_id, "wall_sec": round(time.monotonic() - t0, 4)})
        return 5
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"Eval error: {exc}\n")
        if hb is not None:
            hb.close("failed", msg=str(exc))
        emit_final_json({"tool": "run_eval", "ok": False, "exit_code": exit_code or 1, "job_id": args.job_id, "wall_sec": round(time.monotonic() - t0, 4)})
        return exit_code or 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
