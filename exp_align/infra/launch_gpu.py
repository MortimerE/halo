"""Cloud GPU launcher, in-container supervisor, heartbeat sync, and sizing probe CLI."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Self

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.schemas import (  # noqa: E402
    JOB_ID_PATTERN,
    MODEL_PRESETS,
    PHASE_BUDGET_SEC,
    SCHEMA_VERSION,
    HeartbeatWriter,
    SchemaError,
    SpendLogRecord,
    atomic_write_json,
    emit_final_json,
    run_paths,
)

BLACKWELL_IMAGE: Final = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
HOPPER_IMAGE: Final = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
DEFAULT_ARCHIVE_INTERVAL_SEC: Final = 1800.0
DEFAULT_SAVE_EVERY_MIN: Final = 5
MAX_ARCHIVED_CHECKPOINTS: Final = 2

_LOSS_RE: Final = re.compile(r"['\"]loss['\"]\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)", re.IGNORECASE)
_GRAD_NORM_RE: Final = re.compile(
    r"['\"]grad_norm['\"]\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)",
    re.IGNORECASE,
)
_STEP_RE: Final = re.compile(r"\b(?:step|global_step)['\"\s:=]+(\d+)\b", re.IGNORECASE)
_CKPT_DIR_RE: Final = re.compile(r"^checkpoint-(\d+)$")

_SELF_DISTILL_FORBIDDEN_KEYS: Final = frozenset(
    {"packing", "padding_free", "eval_packing", "generate_eval_examples", "num_eval_examples"}
)
_OFFLINE_GRPO_FORBIDDEN_KEYS: Final = frozenset(
    {"conversation_field", "rewards", "scale_rewards", "use_maxrl", "max_length"}
)


def _strip_yaml_comment(line: str) -> str:
    """Strip unquoted YAML comment suffix cleanly."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline JSON-style value without PyYAML."""
    val = raw.strip()
    if not val or val in {"null", "Null", "NULL", "~"}:
        return None
    if val in {"true", "True", "TRUE"}:
        return True
    if val in {"false", "False", "FALSE"}:
        return False
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return bytes(val[1:-1], "utf-8").decode("unicode_escape")
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [] if not inner else [_parse_yaml_scalar(item) for item in inner.split(",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in inner.split(","):
            if ":" not in part:
                raise ValueError(f"Unsupported inline YAML mapping entry: {part!r}")
            k, v = part.split(":", 1)
            out[k.strip()] = _parse_yaml_scalar(v)
        return out
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    """Minimal deterministic YAML subset parser for flat/nested mappings and lists."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    def parse_block(idx: int, base_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        indent, content = tokens[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens):
                ind, txt = tokens[idx]
                if ind < base_indent or not txt.startswith("- "):
                    break
                item_raw = txt[2:].strip()
                if ":" in item_raw and not item_raw.startswith(('"', "'", "{", "[")):
                    first_k, first_v = item_raw.split(":", 1)
                    obj: dict[str, Any] = {first_k.strip(): _parse_yaml_scalar(first_v)}
                    idx += 1
                    item_indent = ind + 2
                    while idx < len(tokens) and tokens[idx][0] >= item_indent and not tokens[idx][1].startswith("- "):
                        sub_ind, sub_txt = tokens[idx]
                        if ":" not in sub_txt:
                            raise ValueError(f"Unsupported YAML line in list item: {sub_txt!r}")
                        sk, sv = sub_txt.split(":", 1)
                        if sv.strip():
                            obj[sk.strip()] = _parse_yaml_scalar(sv)
                            idx += 1
                        else:
                            nested, idx = parse_block(idx + 1, sub_ind + 2)
                            obj[sk.strip()] = nested
                    items.append(obj)
                else:
                    items.append(_parse_yaml_scalar(item_raw))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            ind, txt = tokens[idx]
            if ind < base_indent or txt.startswith("- "):
                break
            if ":" not in txt:
                raise ValueError(f"Unsupported YAML mapping line: {txt!r}")
            key, val_raw = txt.split(":", 1)
            key = key.strip()
            if val_raw.strip():
                mapping[key] = _parse_yaml_scalar(val_raw)
                idx += 1
            else:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > ind:
                    nested, idx = parse_block(idx, tokens[idx][0])
                    mapping[key] = nested
                else:
                    mapping[key] = {}
        return mapping, idx

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML must be a mapping")
    return parsed


def _format_yaml_scalar(val: Any) -> str:
    """Format scalar YAML value cleanly."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    s = str(val)
    return json.dumps(s)


def _fallback_yaml_dump(obj: Mapping[str, Any], indent: int = 0) -> str:
    """Serialize mapping to clean YAML text without PyYAML."""
    lines: list[str] = []
    pad = " " * indent
    for key, val in obj.items():
        if isinstance(val, Mapping):
            if not val:
                lines.append(f"{pad}{key}: {{}}")
            else:
                lines.append(f"{pad}{key}:")
                lines.append(_fallback_yaml_dump(val, indent + 2).rstrip("\n"))
        elif isinstance(val, list):
            if not val:
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}:")
                for item in val:
                    if isinstance(item, Mapping):
                        items_kv = list(item.items())
                        first_k, first_v = items_kv[0]
                        lines.append(f"{pad}  - {first_k}: {_format_yaml_scalar(first_v)}")
                        for sk, sv in items_kv[1:]:
                            lines.append(f"{pad}    {sk}: {_format_yaml_scalar(sv)}")
                    else:
                        lines.append(f"{pad}  - {_format_yaml_scalar(item)}")
        else:
            lines.append(f"{pad}{key}: {_format_yaml_scalar(val)}")
    return "\n".join(lines) + "\n"


def load_yaml_dict(text: str) -> dict[str, Any]:
    """Parse YAML text into a dictionary using PyYAML or stdlib fallback."""
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _fallback_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError("YAML config top-level must be a mapping")
    return data


def dump_yaml_dict(data: Mapping[str, Any]) -> str:
    """Dump dictionary to YAML string using PyYAML or stdlib fallback."""
    if yaml is not None:
        return str(yaml.safe_dump(dict(data), sort_keys=False))
    return _fallback_yaml_dump(data)


def validate_recipe_config(path: Path, data: Mapping[str, Any]) -> None:
    """Verify Halo 1.3.1 required and forbidden keys for exp_align recipes."""
    name = path.name
    if "whitecircle-scoring" in name:
        if set(data.keys()) != {"rewards"}:
            raise SchemaError(f"{name}: scoring config must hold only 'rewards'")
        return
    common_required = {
        "seed",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "save_only_model",
        "resume_from_checkpoint",
        "eval_strategy",
        "test_size",
        "report_to",
        "logging_steps",
        "logging_first_step",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "gradient_checkpointing_kwargs",
        "dataloader_num_workers",
        "model_name_or_path",
        "output_dir",
        "dataset",
    }
    missing = sorted(common_required - set(data.keys()))
    if missing:
        raise SchemaError(f"{name}: missing required keys {missing}")
    if data["save_only_model"] is not False:
        raise SchemaError(f"{name}: save_only_model must be false for exact resume")
    if "self-distill" in name:
        bad = sorted(_SELF_DISTILL_FORBIDDEN_KEYS & set(data.keys()))
        if bad:
            raise SchemaError(f"{name}: contains refused self-distill keys {bad}")
    if "offline-grpo" in name:
        bad = sorted(_OFFLINE_GRPO_FORBIDDEN_KEYS & set(data.keys()))
        if bad:
            raise SchemaError(f"{name}: contains refused offline-grpo keys {bad}")
        if data.get("loss_type") not in {"dapo", "dr_grpo"}:
            raise SchemaError(f"{name}: loss_type must be 'dapo' or 'dr_grpo'")


@dataclass(frozen=True, slots=True)
class JobSpec:
    """Serialized launcher-to-container specification."""

    job_id: str
    provider: str
    kind: str
    method: str | None
    config_text: str | None
    overrides: tuple[str, ...]
    child_argv: tuple[str, ...]
    heartbeat_mode: str
    output_job_id: str
    gpu: str | None
    timeout_min: int
    usd_per_hour: float | None
    max_spend_usd: float | None
    probe_grid: tuple[tuple[int, int, bool], ...]
    probe_steps: int
    env: dict[str, str]
    git_sha: str
    image_tag: str
    archive_interval_sec: float = DEFAULT_ARCHIVE_INTERVAL_SEC

    def to_dict(self) -> dict[str, Any]:
        """Serialize JobSpec to JSON-ready dict."""
        return {
            "schema_version": SCHEMA_VERSION,
            "job_id": self.job_id,
            "provider": self.provider,
            "kind": self.kind,
            "method": self.method,
            "config_text": self.config_text,
            "overrides": list(self.overrides),
            "child_argv": list(self.child_argv),
            "heartbeat_mode": self.heartbeat_mode,
            "output_job_id": self.output_job_id,
            "gpu": self.gpu,
            "timeout_min": self.timeout_min,
            "usd_per_hour": self.usd_per_hour,
            "max_spend_usd": self.max_spend_usd,
            "probe_grid": [list(row) for row in self.probe_grid],
            "probe_steps": self.probe_steps,
            "env": dict(self.env),
            "git_sha": self.git_sha,
            "image_tag": self.image_tag,
            "archive_interval_sec": self.archive_interval_sec,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Self:
        """Deserialize JobSpec from mapping."""
        return cls(
            job_id=str(d["job_id"]),
            provider=str(d["provider"]),
            kind=str(d["kind"]),
            method=str(d["method"]) if d.get("method") is not None else None,
            config_text=str(d["config_text"]) if d.get("config_text") is not None else None,
            overrides=tuple(str(x) for x in d.get("overrides", ())),
            child_argv=tuple(str(x) for x in d.get("child_argv", ())),
            heartbeat_mode=str(d["heartbeat_mode"]),
            output_job_id=str(d["output_job_id"]),
            gpu=str(d["gpu"]) if d.get("gpu") is not None else None,
            timeout_min=int(d["timeout_min"]),
            usd_per_hour=float(d["usd_per_hour"]) if d.get("usd_per_hour") is not None else None,
            max_spend_usd=float(d["max_spend_usd"]) if d.get("max_spend_usd") is not None else None,
            probe_grid=tuple((int(r[0]), int(r[1]), bool(r[2])) for r in d.get("probe_grid", ())),
            probe_steps=int(d.get("probe_steps", 10)),
            env={str(k): str(v) for k, v in dict(d.get("env", {})).items()},
            git_sha=str(d["git_sha"]),
            image_tag=str(d["image_tag"]),
            archive_interval_sec=float(d.get("archive_interval_sec", DEFAULT_ARCHIVE_INTERVAL_SEC)),
        )


def encode_job_spec(spec: JobSpec) -> str:
    """Encode JobSpec to URL-safe base64 string."""
    raw = json.dumps(spec.to_dict(), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_job_spec(b64_text: str) -> JobSpec:
    """Decode base64 JobSpec payload."""
    raw = base64.urlsafe_b64decode(b64_text.encode("ascii"))
    return JobSpec.from_dict(json.loads(raw.decode("utf-8")))


def resolve_image_tag(gpu: str | None) -> str:
    """Map GPU family to pinned Halo 1.3.1 image."""
    if gpu in {"B200", "rtx-pro-6000"}:
        return BLACKWELL_IMAGE
    return HOPPER_IMAGE


def compute_save_steps(steps_per_sec: float, save_every_min: int) -> int:
    """Derive save_steps for target minute cadence from measured throughput."""
    return max(1, round(float(steps_per_sec) * 60.0 * int(save_every_min)))


def render_config(
    config_path: Path,
    *,
    preset: str | None = None,
    dataset: str | None = None,
    output_job_id: str,
) -> str:
    """Load YAML recipe, apply preset/dataset/output_dir substitutions, and refuse unfilled placeholders."""
    data = load_yaml_dict(config_path.read_text(encoding="utf-8"))
    if preset is not None:
        if preset not in MODEL_PRESETS:
            raise SchemaError(f"Unknown preset {preset!r}")
        p = MODEL_PRESETS[preset]
        data["model_name_or_path"] = p.hub_id
        if p.revision is not None:
            data["model_revision"] = p.revision
        if "assistant_message_template" in data:
            data["assistant_message_template"] = p.assistant_message_template
    if dataset is not None:
        data["dataset"] = [dataset]
    data["output_dir"] = f"/outputs/runs/{output_job_id}/ckpt"
    rendered = dump_yaml_dict(data)
    if "__FILL_" in rendered:
        raise SchemaError("Rendered config still contains __FILL_ placeholder")
    return rendered


def build_overrides(
    user_overrides: Sequence[str],
    *,
    output_job_id: str,
    gpu: str | None,
    save_every_min: int | None = None,
    probe_json_path: Path | None = None,
) -> tuple[str, ...]:
    """Assemble validated scalar Halo CLI overrides."""
    cleaned: list[str] = []
    for item in user_overrides:
        if "=" not in item:
            raise SchemaError(f"Override must be key=value, got {item!r}")
        cleaned.append(item)
    cleaned.append(f"output_dir=/outputs/runs/{output_job_id}/ckpt")
    cleaned.append("report_to=none")
    if gpu == "rtx-pro-6000":
        cleaned.append("attn_implementation=sdpa")
    if save_every_min is not None and probe_json_path is not None:
        probe_data = json.loads(probe_json_path.read_text(encoding="utf-8"))
        sps = float((probe_data.get("recommended") or {}).get("steps_per_sec") or 0.0)
        if sps > 0:
            cleaned.append(f"save_steps={compute_save_steps(sps, save_every_min)}")
    return tuple(cleaned)


def median_of_five(values: Sequence[float]) -> float | None:
    """Return median of last 5 values or None if fewer than 5 exist."""
    if len(values) < 5:
        return None
    window = list(values)[-5:]
    non_finite = [v for v in window if not math.isfinite(v)]
    if len(non_finite) >= 3:
        return non_finite[0]
    finite = [v for v in window if math.isfinite(v)]
    if not finite:
        return float("nan")
    return float(statistics.median(finite))


def scrape_log_metrics(line: str) -> tuple[int | None, float | None, float | None]:
    """Extract (step, loss, grad_norm) from a child log line."""
    step_m = _STEP_RE.search(line)
    loss_m = _LOSS_RE.search(line)
    grad_m = _GRAD_NORM_RE.search(line)
    step = int(step_m.group(1)) if step_m else None
    loss = float(loss_m.group(1)) if loss_m else None
    grad = float(grad_m.group(1)) if grad_m else None
    return step, loss, grad


def find_latest_complete_checkpoint(output_dir: Path) -> Path | None:
    """Return newest complete checkpoint-N containing trainer_state.json."""
    if not output_dir.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for entry in output_dir.iterdir():
        if not entry.is_dir():
            continue
        m = _CKPT_DIR_RE.match(entry.name)
        if not m:
            continue
        if (entry / "trainer_state.json").is_file():
            step_num = int(m.group(1))
            if step_num > best_step:
                best_step = step_num
                best_path = entry
    return best_path


def snapshot_30m_archive(
    ckpt_dir: Path,
    archive_dir: Path,
    *,
    max_keep: int = MAX_ARCHIVED_CHECKPOINTS,
) -> Path | None:
    """Atomically copy a completed checkpoint into sibling ckpt_30m_archive and prune older copies."""
    if not (ckpt_dir / "trainer_state.json").is_file():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / ckpt_dir.name
    if target.exists():
        return target
    staging = archive_dir / f".{ckpt_dir.name}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(ckpt_dir, staging)
    os.replace(staging, target)

    archived: list[tuple[int, Path]] = []
    for entry in archive_dir.iterdir():
        m = _CKPT_DIR_RE.match(entry.name)
        if m and entry.is_dir():
            archived.append((int(m.group(1)), entry))
    archived.sort(key=lambda pair: pair[0])
    while len(archived) > max_keep:
        _, oldest = archived.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)
    return target


def _dir_sig(root: Path) -> tuple[float, int]:
    """Return (max_mtime, total_bytes) of regular files under root."""
    if not root.exists():
        return 0.0, 0
    max_m = 0.0
    total = 0
    for entry in root.iterdir():
        try:
            st = entry.stat()
        except OSError:
            continue
        max_m = max(max_m, st.st_mtime)
        total += st.st_size
    return max_m, total


def _parse_probe_grid(text: str) -> tuple[tuple[int, int, bool], ...]:
    """Parse semi-colon separated 'batch,accum,packing' probe grid."""
    rows: list[tuple[int, int, bool]] = []
    for chunk in text.split(";"):
        part = chunk.strip()
        if not part:
            continue
        fields = [f.strip() for f in part.split(",")]
        if len(fields) != 3:
            raise SchemaError(f"Invalid probe grid entry: {part!r}")
        packing_flag = fields[2].lower() in {"1", "true", "yes"}
        rows.append((int(fields[0]), int(fields[1]), packing_flag))
    if not rows:
        raise SchemaError("Probe grid must not be empty")
    return tuple(rows)


def _sample_peak_vram_mib() -> tuple[int | None, int | None]:
    """Query used and total VRAM in MiB via nvidia-smi if available."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    proc = subprocess.run(
        [smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, None
    first = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 2:
        return None, None
    try:
        return int(float(parts[0])), int(float(parts[1]))
    except ValueError:
        return None, None


def _run_probe(spec: JobSpec, paths: Any, hb: HeartbeatWriter | None) -> int:
    """Execute sizing probe grid rows and write probe.json."""
    rows: list[dict[str, Any]] = []
    cfg_data = load_yaml_dict(spec.config_text or "{}")
    max_len = int(cfg_data.get("max_length") or 2048)
    grid = spec.probe_grid or ((4, 4, True),)
    if hb is not None:
        hb.set_phase("train", budget_sec=PHASE_BUDGET_SEC["train"])
    for idx, (bsz, gacc, pack) in enumerate(grid):
        row_out = paths.run_dir / "probe" / str(idx) / "ckpt"
        row_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "halo",
            "launch",
            spec.method or "sft",
            str(paths.resolved_config),
            f"--max_steps={spec.probe_steps}",
            f"--per_device_train_batch_size={bsz}",
            f"--gradient_accumulation_steps={gacc}",
            f"--packing={'true' if pack else 'false'}",
            "--save_strategy=no",
            "--eval_strategy=no",
            f"--output_dir={row_out}",
            "--report_to=none",
        ]
        t_row = time.monotonic()
        proc = subprocess.run(cmd, cwd="/workspace" if Path("/workspace").exists() else str(_REPO_ROOT), capture_output=True, text=True, check=False)
        elapsed = max(1e-3, time.monotonic() - t_row)
        peak_mib, total_mib = _sample_peak_vram_mib()
        sec_per_step = elapsed / max(1, spec.probe_steps)
        toks_step = (bsz * gacc * max_len) if pack else None
        toks_sec = (toks_step / sec_per_step) if toks_step is not None else None
        usd_mtok = (
            (spec.usd_per_hour / (toks_sec * 3600.0) * 1e6)
            if (toks_sec is not None and toks_sec > 0 and spec.usd_per_hour is not None)
            else None
        )
        rows.append(
            {
                "batch_size": bsz,
                "grad_accum": gacc,
                "packing": pack,
                "ok": proc.returncode == 0,
                "error": None if proc.returncode == 0 else "\n".join(proc.stderr.splitlines()[-20:]),
                "sec_per_step": round(sec_per_step, 4),
                "steps_per_sec": round(1.0 / sec_per_step, 4),
                "tokens_per_step_est": toks_step,
                "tokens_per_sec_est": round(toks_sec, 2) if toks_sec is not None else None,
                "usd_per_mtok_est": round(usd_mtok, 4) if usd_mtok is not None else None,
                "peak_vram_mib": peak_mib,
                "total_vram_mib": total_mib,
            }
        )
        if hb is not None:
            hb.advance(1)
    ok_rows = [
        r
        for r in rows
        if r["ok"]
        and (
            r["peak_vram_mib"] is None
            or r["total_vram_mib"] is None
            or r["peak_vram_mib"] <= 0.9 * r["total_vram_mib"]
        )
    ]
    rec = max(ok_rows, key=lambda r: float(r["tokens_per_sec_est"] or 0.0)) if ok_rows else None
    atomic_write_json(
        paths.run_dir / "probe.json",
        {
            "job_id": spec.job_id,
            "gpu": spec.gpu,
            "image_tag": spec.image_tag,
            "rows": rows,
            "recommended": rec,
        },
    )
    return 0 if rec is not None else 1


def _run_preflight_record(run_dir: Path) -> None:
    """Record nvidia-smi and df -h /outputs into launch.json when available."""
    info: dict[str, Any] = {"ts_epoch": time.time(), "nvidia_smi": None, "df": None}
    smi = shutil.which("nvidia-smi")
    if smi:
        proc = subprocess.run([smi], capture_output=True, text=True, check=False)
        info["nvidia_smi"] = proc.stdout.strip()
    df_bin = shutil.which("df")
    if df_bin and Path("/outputs").exists():
        proc = subprocess.run([df_bin, "-h", "/outputs"], capture_output=True, text=True, check=False)
        info["df"] = proc.stdout.strip()
    atomic_write_json(run_dir / "launch.json", info)


def supervise(
    spec: JobSpec,
    *,
    commit: Callable[[], None] | None = None,
    outputs_root: Path = Path("/outputs"),
    monitor_interval_sec: float = 30.0,
    hb_interval_sec: float = 60.0,
    deadline_margin_sec: float = 120.0,
    phase_budgets: Mapping[str, int] | None = None,
) -> int:
    """Run in-container training/eval supervisor with dual 5m/30m checkpoint redundancy."""
    budgets = dict(PHASE_BUDGET_SEC)
    if phase_budgets:
        budgets.update(phase_budgets)
    paths = run_paths(outputs_root, spec.job_id)
    if paths.heartbeat.exists():
        sys.stderr.write(f"Refusing existing heartbeat at {paths.heartbeat}\n")
        return 2
    try:
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        probe_write = paths.run_dir / ".write_check"
        probe_write.write_text("ok", encoding="utf-8")
        probe_write.unlink()
    except OSError as exc:
        sys.stderr.write(f"Run dir not writable ({paths.run_dir}): {exc}\n")
        return 2

    hb: HeartbeatWriter | None = None
    if spec.heartbeat_mode == "supervisor":
        hb = HeartbeatWriter(
            paths.heartbeat,
            job_id=spec.job_id,
            provider=spec.provider if spec.provider in {"modal", "hf_jobs"} else "local_pid",
            spend_capped=spec.usd_per_hour is not None,
            interval_sec=hb_interval_sec,
            after_write=commit,
        )
        if spec.usd_per_hour is not None:
            hb.update(spend_usd=0.0)
        hb.start(phase="setup", budget_sec=budgets["setup"], work_total=1, work_unit="jobs")

    rc = 1
    reason = "unknown"
    t_start = time.monotonic()
    last_lines: deque[str] = deque(maxlen=50)
    loss_hist: deque[float] = deque(maxlen=5)
    grad_hist: deque[float] = deque(maxlen=5)
    last_archive_time = t_start
    last_archived_name: str | None = None

    try:
        if spec.config_text is not None:
            paths.resolved_config.write_text(spec.config_text, encoding="utf-8")
        _run_preflight_record(paths.run_dir)

        if spec.kind == "prewarm":
            preset_key = spec.env.get("EXP_ALIGN_PRESET", "qwen3-4b")
            hub_id = MODEL_PRESETS[preset_key].hub_id
            rev_arg = f", revision={MODEL_PRESETS[preset_key].revision!r}" if MODEL_PRESETS[preset_key].revision else ""
            cmd = [
                sys.executable,
                "-c",
                f"from huggingface_hub import snapshot_download; snapshot_download({hub_id!r}{rev_arg})",
            ]
        elif spec.kind == "probe":
            rc = _run_probe(spec, paths, hb)
            reason = "completed" if rc == 0 else f"child_exit_{rc}"
            return rc
        elif spec.kind == "train":
            if not spec.method:
                raise SchemaError("JobSpec.method required for train")
            cmd = [
                "halo",
                "launch",
                spec.method,
                str(paths.resolved_config),
                *(f"--{o}" for o in spec.overrides),
            ]
        elif spec.kind == "script":
            cmd = [*spec.child_argv, "--job-id", spec.job_id, "--heartbeat-path", str(paths.heartbeat)]
        else:
            cmd = list(spec.child_argv)

        proc = subprocess.Popen(
            cmd,
            cwd="/workspace" if Path("/workspace").exists() else str(_REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        phase_lock = threading.Lock()
        in_train = [False]

        def _reader() -> None:
            assert proc.stdout is not None
            with paths.child_log.open("a", encoding="utf-8") as log_f:
                for line in proc.stdout:
                    log_f.write(line)
                    log_f.flush()
                    sys.stderr.write(line)
                    last_lines.append(line.rstrip("\n"))
                    if hb is not None:
                        hb.touch()
                        step, loss, grad = scrape_log_metrics(line)
                        if step is not None or loss is not None:
                            with phase_lock:
                                if not in_train[0]:
                                    in_train[0] = True
                                    hb.set_phase("train", budget_sec=budgets["train"])
                            hb.advance(1)
                        if loss is not None:
                            loss_hist.append(loss)
                            med_l = median_of_five(loss_hist)
                            if med_l is not None:
                                hb.update(loss=med_l)
                        if grad is not None:
                            grad_hist.append(grad)
                            med_g = median_of_five(grad_hist)
                            if med_g is not None:
                                hb.update(grad_norm=med_g)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        prev_sig = _dir_sig(paths.run_dir)
        hf_home = Path(os.environ.get("HF_HOME", str(outputs_root / "hf")))
        prev_hf_sig = _dir_sig(hf_home)
        deadline_sec = max(1.0, float(spec.timeout_min) * 60.0 - deadline_margin_sec)

        while proc.poll() is None:
            time.sleep(monitor_interval_sec)
            now_mono = time.monotonic()
            cur_sig = _dir_sig(paths.run_dir)
            cur_hf_sig = _dir_sig(hf_home)
            if cur_sig != prev_sig or cur_hf_sig != prev_hf_sig:
                prev_sig = cur_sig
                prev_hf_sig = cur_hf_sig
                if hb is not None:
                    hb.touch()

            latest_ckpt = find_latest_complete_checkpoint(paths.output_dir)
            if latest_ckpt is not None:
                st_file = latest_ckpt / "trainer_state.json"
                if hb is not None:
                    hb.update(last_checkpoint_epoch=st_file.stat().st_mtime)
                if (
                    now_mono - last_archive_time >= spec.archive_interval_sec
                    and latest_ckpt.name != last_archived_name
                ):
                    archived = snapshot_30m_archive(latest_ckpt, paths.ckpt_archive_dir)
                    if archived is not None:
                        last_archived_name = latest_ckpt.name
                        last_archive_time = now_mono
                        if commit is not None:
                            commit()

            if hb is not None and spec.usd_per_hour is not None:
                elapsed_h = (now_mono - t_start) / 3600.0
                hb.update(spend_usd=round(elapsed_h * spec.usd_per_hour, 6))

            if spec.heartbeat_mode == "child" and commit is not None:
                commit()

            if now_mono - t_start >= deadline_sec:
                reason = "deadline"
                proc.terminate()
                try:
                    proc.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10.0)
                break

        reader_thread.join(timeout=5.0)
        rc = proc.returncode if proc.returncode is not None else 1
        if reason != "deadline":
            reason = "completed" if rc == 0 else f"child_exit_{rc}"
        if hb is not None:
            hb.set_phase("finalize", budget_sec=budgets["finalize"])
    except Exception as exc:  # noqa: BLE001
        reason = f"exception: {exc}"
        rc = 1
    finally:
        wall = round(time.monotonic() - t_start, 3)
        if spec.usd_per_hour is not None:
            cost = round((wall / 3600.0) * spec.usd_per_hour, 6)
            srec = SpendLogRecord(
                ts_epoch=time.time(),
                job_id=spec.job_id,
                provider=spec.provider,
                model=spec.gpu or "cpu",
                kind="gpu",
                tokens_in=0,
                tokens_out=0,
                cost_usd=cost,
                cum_cost_usd=cost,
                estimated=True,
            )
            paths.spend_log.parent.mkdir(parents=True, exist_ok=True)
            with paths.spend_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(srec.to_dict(), sort_keys=True) + "\n")

        ckpts = sorted(p.name for p in paths.output_dir.iterdir()) if paths.output_dir.exists() else []
        archives = sorted(p.name for p in paths.ckpt_archive_dir.iterdir()) if paths.ckpt_archive_dir.exists() else []
        atomic_write_json(
            paths.final_status,
            {
                "job_id": spec.job_id,
                "rc": rc,
                "reason": reason,
                "wall_sec": wall,
                "checkpoints": ckpts,
                "archives_30m": archives,
                "last_lines": list(last_lines),
            },
        )
        if hb is not None:
            hb.close("completed" if (rc == 0 and reason == "completed") else "failed", msg=reason)
        if commit is not None:
            for _ in range(3):
                try:
                    commit()
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(5.0)
        if spec.heartbeat_mode == "child" and rc == 0 and paths.heartbeat.exists():
            try:
                child_hb = json.loads(paths.heartbeat.read_text(encoding="utf-8"))
                if child_hb.get("status") != "completed":
                    rc = 1
            except (OSError, json.JSONDecodeError):
                rc = 1
    return 1 if reason == "deadline" else rc


def format_watch_commands(
    *,
    provider: str,
    job_id: str,
    provider_job_id: str,
    watchdog_dir: Path,
    local_state_dir: Path,
    volume: str = "halo-runs",
    bucket: str = "user/bucket",
    hf_namespace: str | None = None,
    max_spend_usd: float | None = None,
    silent_kill: bool = False,
) -> tuple[str, str | None]:
    """Build exact copy-pasteable watchdog (and hb-sync for HF Jobs) CLI commands."""
    spend_part = f" --max-spend-usd {max_spend_usd}" if max_spend_usd is not None else ""
    silent_part = " --silent-kill" if silent_kill else ""
    if provider == "modal":
        watch_cmd = (
            f"cd {watchdog_dir} && ./watch.sh modal {provider_job_id} --modal-volume {volume} "
            f"--modal-volume-path /runs/{job_id}/heartbeat.json --hb-job-id {job_id}"
            f"{spend_part}{silent_part}"
        )
        return watch_cmd, None

    local_hb = local_state_dir / job_id / "heartbeat.json"
    hb_sync_cmd = (
        f"python {_REPO_ROOT}/exp_align/infra/launch_gpu.py hb-sync --bucket {bucket} "
        f"--job-id {job_id} --local {local_hb}"
    )
    ns_part = f" --hf-namespace {hf_namespace}" if hf_namespace else ""
    watch_cmd = (
        f"cd {watchdog_dir} && ./watch.sh hf_jobs {provider_job_id} --heartbeat {local_hb} "
        f"--hb-job-id {job_id}{ns_part}{spend_part}{silent_part}"
    )
    return watch_cmd, hb_sync_cmd


def run_hb_sync(
    *,
    bucket: str,
    job_id: str,
    local_path: Path,
    interval_sec: float = 30.0,
    fetcher: Callable[[str, str, Path], bool] | None = None,
    max_cycles: int | None = None,
) -> int:
    """Poll HF bucket heartbeat atomically and preserve last valid copy during blips."""
    if interval_sec > 60:
        raise SchemaError("interval_sec: must be <= 60")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    remote_rel = f"runs/{job_id}/heartbeat.json"
    consecutive_failures = 0
    cycles = 0

    def _default_fetch(bkt: str, rel: str, dest: Path) -> bool:
        hf_bin = shutil.which("hf")
        if not hf_bin:
            return False
        proc = subprocess.run([hf_bin, "buckets", "cp", f"hf://buckets/{bkt}/{rel}", str(dest)], check=False)
        return proc.returncode == 0

    fetch_fn = fetcher or _default_fetch
    while max_cycles is None or cycles < max_cycles:
        cycles += 1
        tmp_path = local_path.with_name(f"{local_path.name}.tmp")
        ok = False
        parsed: dict[str, Any] | None = None
        try:
            if fetch_fn(bucket, remote_rel, tmp_path) and tmp_path.exists():
                parsed = json.loads(tmp_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and "updated_at_epoch" in parsed:
                    os.replace(tmp_path, local_path)
                    ok = True
        except (OSError, json.JSONDecodeError):
            ok = False
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        if ok and parsed is not None:
            consecutive_failures = 0
            if parsed.get("status") in {"completed", "failed"}:
                return 0
        else:
            consecutive_failures += 1
            sys.stderr.write(f"hb-sync failed for {job_id} (consecutive={consecutive_failures})\n")
            if consecutive_failures >= 5:
                sys.stderr.write(f"CRITICAL: hb-sync failing >=5 cycles for {job_id}; watchdog may stall-cancel!\n")
        if max_cycles is not None and cycles >= max_cycles:
            break
        time.sleep(interval_sec)
    return 0


def build_hf_jobs_command(
    spec: JobSpec,
    *,
    bucket: str,
    secrets: Sequence[str] = (),
    dry_run: bool = False,
) -> list[str]:
    """Assemble verified `hf jobs run` command line."""
    cmd = [
        "hf",
        "jobs",
        "run",
        "--dry-run" if dry_run else "--detach",
        "--name",
        spec.job_id,
        "--flavor",
        spec.gpu or "h200",
        "--timeout",
        f"{spec.timeout_min}m",
        "--secrets",
        "HF_TOKEN",
    ]
    for sec in secrets:
        cmd.extend(["--secrets", sec])
    cmd.extend(
        [
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "HF_HOME=/outputs/hf",
            "-e",
            f"EXP_ALIGN_IMAGE_TAG={spec.image_tag}",
            "-e",
            f"EXP_ALIGN_JOB_SPEC_B64={encode_job_spec(spec)}",
            "-v",
            f"{_REPO_ROOT}/exp_align:/workspace/exp_align:ro",
            "-v",
            f"hf://buckets/{bucket}:/outputs",
            spec.image_tag,
            "--",
            "python",
            "exp_align/infra/launch_gpu.py",
            "supervise",
        ]
    )
    return cmd


if modal is not None:  # pragma: no cover - active only inside Modal environments
    modal_app = modal.App(os.environ.get("EXP_ALIGN_MODAL_APP", "exp-align"))
    volume = modal.Volume.from_name(
        os.environ.get("EXP_ALIGN_MODAL_VOLUME", "halo-runs"),
        create_if_missing=True,
        version=2,
    )

    def _modal_image(tag: str) -> Any:
        return (
            modal.Image.from_registry(tag)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": "/workspace",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "HF_HOME": "/outputs/hf",
                    "HF_DATASETS_CACHE": "/outputs/hf/datasets",
                    "TMPDIR": "/outputs/tmp",
                    "HALO_DATA_ROOT": "/outputs",
                    "EXP_ALIGN_IMAGE_TAG": tag,
                }
            )
            .add_local_dir(str(_REPO_ROOT / "exp_align"), remote_path="/workspace/exp_align")
        )

    @modal_app.function(
        image=_modal_image(BLACKWELL_IMAGE),
        gpu="B200",
        volumes={"/outputs": volume},
        timeout=6 * 3600,
        retries=0,
        startup_timeout=600,
    )
    def job_b200(job_spec_b64: str) -> int:
        return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

    @modal_app.function(
        image=_modal_image(HOPPER_IMAGE),
        gpu="H200",
        volumes={"/outputs": volume},
        timeout=6 * 3600,
        retries=0,
        startup_timeout=600,
    )
    def job_h200(job_spec_b64: str) -> int:
        return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

    @modal_app.function(
        image=_modal_image(HOPPER_IMAGE),
        gpu="H100",
        volumes={"/outputs": volume},
        timeout=6 * 3600,
        retries=0,
        startup_timeout=600,
    )
    def job_h100(job_spec_b64: str) -> int:
        return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

    @modal_app.function(
        image=_modal_image(HOPPER_IMAGE),
        volumes={"/outputs": volume},
        timeout=12 * 3600,
        retries=0,
        startup_timeout=600,
    )
    def job_cpu(job_spec_b64: str) -> int:
        return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

    @modal_app.local_entrypoint()
    def modal_entry(job_spec_b64: str) -> None:
        spec = decode_job_spec(job_spec_b64)
        dispatch = {"B200": job_b200, "H200": job_h200, "H100": job_h100, None: job_cpu}
        fn = dispatch.get(spec.gpu, job_cpu)
        raise SystemExit(fn.remote(job_spec_b64))


def self_test() -> dict[str, Any]:
    """Run T3 §5 self-tests including 5m/30m dual checkpoint archive verification."""
    configs_dir = _REPO_ROOT / "exp_align" / "configs"
    for fname in (
        "qwen3-4b-mc-sft-lora.yaml",
        "qwen3-4b-mc-self-distill.yaml",
        "qwen3-4b-mc-offline-grpo.yaml",
        "whitecircle-scoring.yaml",
    ):
        fpath = configs_dir / fname
        validate_recipe_config(fpath, load_yaml_dict(fpath.read_text(encoding="utf-8")))

    rendered = render_config(
        configs_dir / "qwen3-4b-mc-sft-lora.yaml",
        preset="qwen3-4b",
        dataset="x/y:sft@train",
        output_job_id="t3-test-01",
    )
    parsed_rendered = load_yaml_dict(rendered)
    assert parsed_rendered["dataset"] == ["x/y:sft@train"]
    assert parsed_rendered["assistant_message_template"] == "<|im_start|>assistant\n"

    try:
        render_config(configs_dir / "whitecircle-scoring.yaml", output_job_id="t3-test-01")
        raise AssertionError("Expected SchemaError for unfilled __FILL_ENVIRONMENT_ID__")
    except SchemaError:
        pass

    assert median_of_five([1.0, 1.0, 500.0, 1.0, 1.0]) == 1.0
    assert math.isnan(median_of_five([1.0, float("nan"), float("nan"), float("nan"), 1.0]) or 0.0)

    spec = JobSpec(
        job_id="t3-test-01",
        provider="hf_jobs",
        kind="train",
        method="sft",
        config_text=rendered,
        overrides=("output_dir=/outputs/runs/t3-test-01/ckpt", "report_to=none"),
        child_argv=(),
        heartbeat_mode="supervisor",
        output_job_id="t3-test-01",
        gpu="h200",
        timeout_min=60,
        usd_per_hour=3.0,
        max_spend_usd=10.0,
        probe_grid=(),
        probe_steps=10,
        env={},
        git_sha="deadbeef",
        image_tag=HOPPER_IMAGE,
    )
    assert decode_job_spec(encode_job_spec(spec)) == spec

    w_modal, _ = format_watch_commands(
        provider="modal",
        job_id="t3-test-01",
        provider_job_id="ap-123",
        watchdog_dir=Path("/tmp/wd"),
        local_state_dir=Path("/tmp/ls"),
        max_spend_usd=5.0,
    )
    assert "./watch.sh modal ap-123 --modal-volume halo-runs" in w_modal

    w_hf, hbs_hf = format_watch_commands(
        provider="hf_jobs",
        job_id="t3-test-01",
        provider_job_id="hf-99",
        watchdog_dir=Path("/tmp/wd"),
        local_state_dir=Path("/tmp/ls"),
        bucket="u/b",
    )
    assert "./watch.sh hf_jobs hf-99" in w_hf and hbs_hf is not None and "hb-sync" in hbs_hf

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_root = tmp / "outputs"
        script_ok = (
            "import sys, time; "
            "[ (sys.stdout.write(\"{'loss': 0.5, 'grad_norm': 1.2, 'step': \" + str(i) + \"}\\n\"), sys.stdout.flush(), time.sleep(0.05)) "
            "for i in range(1, 7) ]"
        )
        ok_spec = JobSpec(
            job_id="t3-sup-ok",
            provider="hf_jobs",
            kind="script",
            method=None,
            config_text=None,
            overrides=(),
            child_argv=(sys.executable, "-c", script_ok),
            heartbeat_mode="supervisor",
            output_job_id="t3-sup-ok",
            gpu=None,
            timeout_min=5,
            usd_per_hour=2.0,
            max_spend_usd=10.0,
            probe_grid=(),
            probe_steps=10,
            env={},
            git_sha="deadbeef",
            image_tag=HOPPER_IMAGE,
        )
        rc_ok = supervise(ok_spec, outputs_root=out_root, monitor_interval_sec=0.05, hb_interval_sec=0.05)
        assert rc_ok == 0
        hb_ok = json.loads((out_root / "runs" / "t3-sup-ok" / "heartbeat.json").read_text(encoding="utf-8"))
        assert hb_ok["status"] == "completed" and hb_ok["job_id"] == "t3-sup-ok"
        assert (out_root / "runs" / "t3-sup-ok" / "final_status.json").exists()
        assert (out_root / "spend_log.jsonl").exists()
        assert supervise(ok_spec, outputs_root=out_root) == 2

        # Fail child -> failed status
        fail_spec = replace(ok_spec, job_id="t3-sup-fail", output_job_id="t3-sup-fail", child_argv=(sys.executable, "-c", "raise SystemExit(1)"))
        assert supervise(fail_spec, outputs_root=out_root, monitor_interval_sec=0.05, hb_interval_sec=0.05) == 1
        assert json.loads((out_root / "runs" / "t3-sup-fail" / "heartbeat.json").read_text(encoding="utf-8"))["status"] == "failed"

        # Deadline -> terminated and reason deadline
        dead_spec = replace(ok_spec, job_id="t3-sup-dl", output_job_id="t3-sup-dl", timeout_min=1, child_argv=(sys.executable, "-c", "import time; time.sleep(10)"))
        assert supervise(dead_spec, outputs_root=out_root, monitor_interval_sec=0.05, hb_interval_sec=0.05, deadline_margin_sec=59.2) == 1
        assert json.loads((out_root / "runs" / "t3-sup-dl" / "final_status.json").read_text(encoding="utf-8"))["reason"] == "deadline"

        # 30-min archive snapshotter + pruning keeps latest 2
        ckpt_root = out_root / "runs" / "t3-sup-ok" / "ckpt"
        arch_root = out_root / "runs" / "t3-sup-ok" / "ckpt_30m_archive"
        for step_id in (25, 50, 75):
            cdir = ckpt_root / f"checkpoint-{step_id}"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "trainer_state.json").write_text('{"global_step": ' + str(step_id) + "}", encoding="utf-8")
            snapshot_30m_archive(cdir, arch_root, max_keep=2)
        kept = sorted(p.name for p in arch_root.iterdir())
        assert kept == ["checkpoint-50", "checkpoint-75"], f"expected last 2 checkpoints, got {kept}"

        # hb-sync resilience across 2 failures then completion
        sync_target = tmp / "hb_sync" / "heartbeat.json"
        sync_target.parent.mkdir(parents=True, exist_ok=True)
        sync_target.write_text('{"job_id":"t3-sync","updated_at_epoch":1.0,"status":"running"}', encoding="utf-8")
        attempts = [0]

        def _fake_fetch(_b: str, _r: str, dest: Path) -> bool:
            attempts[0] += 1
            if attempts[0] <= 2:
                return False
            dest.write_text('{"job_id":"t3-sync","updated_at_epoch":2.0,"status":"completed"}', encoding="utf-8")
            return True

        run_hb_sync(bucket="u/b", job_id="t3-sync", local_path=sync_target, interval_sec=0.01, fetcher=_fake_fetch, max_cycles=5)
        assert json.loads(sync_target.read_text(encoding="utf-8"))["status"] == "completed"

    return {"tool": "launch_gpu", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for launch_gpu.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Cloud GPU launcher and supervisor.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prw = sub.add_parser("prewarm")
    prw.add_argument("--provider", choices=("modal", "hf_jobs"), default="modal")
    prw.add_argument("--job-id", default=f"prewarm-{time.strftime('%Y%m%d-%H%M')}")
    prw.add_argument("--preset", default="qwen3-4b")
    prw.add_argument("--volume", default="halo-runs")
    prw.add_argument("--bucket")
    prw.add_argument("--dry-run", action="store_true")

    prb = sub.add_parser("probe")
    prb.add_argument("--provider", choices=("modal", "hf_jobs"), required=True)
    prb.add_argument("--job-id", required=True)
    prb.add_argument("--method", choices=("sft", "self-distill", "grpo/offline"), default="sft")
    prb.add_argument("--config", type=Path, required=True)
    prb.add_argument("--gpu", required=True)
    prb.add_argument("--timeout-min", type=int, default=60)
    prb.add_argument("--grid", default="4,4,true;8,2,true;1,16,true")
    prb.add_argument("--steps", type=int, default=10)
    prb.add_argument("--dataset")
    prb.add_argument("--preset")
    prb.add_argument("--usd-per-hour", type=float)
    prb.add_argument("--max-spend-usd", type=float)
    prb.add_argument("--volume", default="halo-runs")
    prb.add_argument("--bucket")
    prb.add_argument("--dry-run", action="store_true")

    rn = sub.add_parser("run")
    rn.add_argument("--provider", choices=("modal", "hf_jobs"), required=True)
    rn.add_argument("--job-id", required=True)
    rn.add_argument("--timeout-min", type=int, required=True)
    rn.add_argument("--gpu")
    rn.add_argument("--cpu", type=int)
    rn.add_argument("--script", required=True)
    rn.add_argument("--arg", action="append", default=[])
    rn.add_argument("--modal-secret", action="append", default=[])
    rn.add_argument("--hf-secret", action="append", default=[])
    rn.add_argument("--max-spend-usd", type=float)
    rn.add_argument("--volume", default="halo-runs")
    rn.add_argument("--bucket")
    rn.add_argument("--dry-run", action="store_true")

    tr = sub.add_parser("train")
    tr.add_argument("--provider", choices=("modal", "hf_jobs"), required=True)
    tr.add_argument("--job-id", required=True)
    tr.add_argument("--method", choices=("sft", "self-distill", "grpo/offline"), required=True)
    tr.add_argument("--config", type=Path, required=True)
    tr.add_argument("--gpu", required=True)
    tr.add_argument("--timeout-min", type=int, required=True)
    tr.add_argument("--dataset")
    tr.add_argument("--preset")
    tr.add_argument("--override", action="append", default=[])
    tr.add_argument("--save-every-min", type=int, default=DEFAULT_SAVE_EVERY_MIN)
    tr.add_argument("--probe-json", type=Path)
    tr.add_argument("--output-job-id")
    tr.add_argument("--usd-per-hour", type=float)
    tr.add_argument("--max-spend-usd", type=float)
    tr.add_argument("--volume", default="halo-runs")
    tr.add_argument("--bucket")
    tr.add_argument("--dry-run", action="store_true")

    sup = sub.add_parser("supervise")
    sup.add_argument("--job-spec-b64")

    hbs = sub.add_parser("hb-sync")
    hbs.add_argument("--bucket", required=True)
    hbs.add_argument("--job-id", required=True)
    hbs.add_argument("--local", type=Path, required=True)
    hbs.add_argument("--interval-sec", type=float, default=30.0)

    pw = sub.add_parser("print-watch")
    pw.add_argument("--provider", choices=("modal", "hf_jobs"), required=True)
    pw.add_argument("--job-id", required=True)
    pw.add_argument("--provider-job-id", required=True)
    pw.add_argument("--volume", default="halo-runs")
    pw.add_argument("--bucket", default="user/bucket")
    pw.add_argument("--hf-namespace")
    pw.add_argument("--max-spend-usd", type=float)
    pw.add_argument("--silent-kill", action="store_true")
    pw.add_argument("--local-state-dir", type=Path, default=_REPO_ROOT.parent / "data_artifacts" / "launches")
    pw.add_argument("--watchdog-dir", type=Path, default=_REPO_ROOT.parent / "watchdog")

    args = parser.parse_args(list(argv))
    if args.cmd == "supervise":
        b64 = args.job_spec_b64 or os.environ.get("EXP_ALIGN_JOB_SPEC_B64", "")
        if not b64:
            sys.stderr.write("Missing --job-spec-b64 / EXP_ALIGN_JOB_SPEC_B64\n")
            return 2
        rc = supervise(decode_job_spec(b64))
        emit_final_json({"tool": "launch_gpu", "ok": rc == 0, "exit_code": rc, "job_id": None, "wall_sec": round(time.monotonic() - t0, 4)})
        return rc

    if args.cmd == "hb-sync":
        rc = run_hb_sync(bucket=args.bucket, job_id=args.job_id, local_path=args.local, interval_sec=args.interval_sec)
        emit_final_json({"tool": "launch_gpu", "ok": rc == 0, "exit_code": rc, "job_id": args.job_id, "wall_sec": round(time.monotonic() - t0, 4)})
        return rc

    if args.cmd == "print-watch":
        w_cmd, hbs_cmd = format_watch_commands(
            provider=args.provider,
            job_id=args.job_id,
            provider_job_id=args.provider_job_id,
            watchdog_dir=args.watchdog_dir,
            local_state_dir=args.local_state_dir,
            volume=args.volume,
            bucket=args.bucket,
            hf_namespace=args.hf_namespace,
            max_spend_usd=args.max_spend_usd,
            silent_kill=args.silent_kill,
        )
        emit_final_json(
            {
                "tool": "launch_gpu",
                "ok": True,
                "exit_code": 0,
                "job_id": args.job_id,
                "provider": args.provider,
                "provider_job_id": args.provider_job_id,
                "run_dir": f"/outputs/runs/{args.job_id}",
                "heartbeat_volume_path" if args.provider == "modal" else "heartbeat_bucket_path": f"/runs/{args.job_id}/heartbeat.json",
                "watch_cmd": w_cmd,
                "hb_sync_cmd": hbs_cmd,
                "wall_sec": round(time.monotonic() - t0, 4),
            }
        )
        return 0

    if args.cmd == "prewarm":
        if args.preset not in MODEL_PRESETS:
            sys.stderr.write(f"Unknown preset: {args.preset}\n")
            return 2
        spec = JobSpec(
            job_id=args.job_id,
            provider=args.provider,
            kind="prewarm",
            method=None,
            config_text=None,
            overrides=(),
            child_argv=(),
            heartbeat_mode="supervisor",
            output_job_id=args.job_id,
            gpu=None,
            timeout_min=90,
            usd_per_hour=None,
            max_spend_usd=None,
            probe_grid=(),
            probe_steps=0,
            env={"EXP_ALIGN_PRESET": args.preset},
            git_sha="HEAD",
            image_tag=HOPPER_IMAGE,
        )
        args_bucket = args.bucket or "user/bucket"
        if args.dry_run:
            cmd = (
                build_hf_jobs_command(spec, bucket=args_bucket, dry_run=True)
                if args.provider == "hf_jobs"
                else ["modal", "run", "--detach", "exp_align/infra/launch_gpu.py::modal_entry", "--job-spec-b64", encode_job_spec(spec)]
            )
            emit_final_json({"tool": "launch_gpu", "ok": True, "exit_code": 0, "job_id": args.job_id, "provider": args.provider, "kind": "prewarm", "dry_run": True, "command": cmd, "wall_sec": round(time.monotonic() - t0, 4)})
            return 0
        sys.stderr.write("Live cloud execution should be invoked with explicit provider credentials.\n")
        return 3

    if not re.fullmatch(JOB_ID_PATTERN, args.job_id):
        sys.stderr.write(f"Invalid job_id: {args.job_id}\n")
        return 2
    if args.provider == "hf_jobs" and args.timeout_min < 60:
        sys.stderr.write("--timeout-min must be >= 60 on hf_jobs\n")
        return 2
    if args.provider == "hf_jobs" and not args.bucket:
        sys.stderr.write("--bucket is required on hf_jobs\n")
        return 2

    if args.cmd == "run":
        child_argv = ("python", args.script, *args.arg)
        spec = JobSpec(
            job_id=args.job_id,
            provider=args.provider,
            kind="script",
            method=None,
            config_text=None,
            overrides=(),
            child_argv=child_argv,
            heartbeat_mode="child",
            output_job_id=args.job_id,
            gpu=args.gpu,
            timeout_min=args.timeout_min,
            usd_per_hour=None,
            max_spend_usd=args.max_spend_usd,
            probe_grid=(),
            probe_steps=0,
            env={},
            git_sha="HEAD",
            image_tag=resolve_image_tag(args.gpu),
        )
        if args.dry_run:
            cmd = (
                build_hf_jobs_command(spec, bucket=args.bucket or "user/bucket", secrets=args.hf_secret, dry_run=True)
                if args.provider == "hf_jobs"
                else ["modal", "run", "--detach", "exp_align/infra/launch_gpu.py::modal_entry", "--job-spec-b64", encode_job_spec(spec)]
            )
            emit_final_json({"tool": "launch_gpu", "ok": True, "exit_code": 0, "job_id": args.job_id, "provider": args.provider, "kind": "script", "dry_run": True, "command": cmd, "wall_sec": round(time.monotonic() - t0, 4)})
            return 0
        sys.stderr.write("Live cloud execution should be invoked with explicit provider credentials.\n")
        return 3

    if args.cmd == "probe":
        rendered_probe = render_config(args.config, preset=args.preset, dataset=args.dataset, output_job_id=args.job_id)
        probe_grid = _parse_probe_grid(args.grid)
        spec = JobSpec(
            job_id=args.job_id,
            provider=args.provider,
            kind="probe",
            method=args.method,
            config_text=rendered_probe,
            overrides=(),
            child_argv=(),
            heartbeat_mode="supervisor",
            output_job_id=args.job_id,
            gpu=args.gpu,
            timeout_min=args.timeout_min,
            usd_per_hour=args.usd_per_hour,
            max_spend_usd=args.max_spend_usd,
            probe_grid=probe_grid,
            probe_steps=args.steps,
            env={},
            git_sha="HEAD",
            image_tag=resolve_image_tag(args.gpu),
        )
        if args.dry_run:
            cmd = (
                build_hf_jobs_command(spec, bucket=args.bucket or "user/bucket", dry_run=True)
                if args.provider == "hf_jobs"
                else ["modal", "run", "--detach", "exp_align/infra/launch_gpu.py::modal_entry", "--job-spec-b64", encode_job_spec(spec)]
            )
            emit_final_json({"tool": "launch_gpu", "ok": True, "exit_code": 0, "job_id": args.job_id, "provider": args.provider, "kind": "probe", "dry_run": True, "command": cmd, "wall_sec": round(time.monotonic() - t0, 4)})
            return 0
        sys.stderr.write("Live cloud execution should be invoked with explicit provider credentials.\n")
        return 3

    if args.gpu == "rtx-pro-6000" and not args.probe_json:
        sys.stderr.write("--probe-json is required before training on rtx-pro-6000\n")
        return 2

    out_jid = args.output_job_id or args.job_id
    try:
        rendered = render_config(args.config, preset=args.preset, dataset=args.dataset, output_job_id=out_jid)
        overrides = build_overrides(
            args.override,
            output_job_id=out_jid,
            gpu=args.gpu,
            save_every_min=args.save_every_min,
            probe_json_path=args.probe_json,
        )
    except (OSError, SchemaError, ValueError) as exc:
        sys.stderr.write(f"Config error: {exc}\n")
        return 2

    spec = JobSpec(
        job_id=args.job_id,
        provider=args.provider,
        kind="train",
        method=args.method,
        config_text=rendered,
        overrides=overrides,
        child_argv=(),
        heartbeat_mode="supervisor",
        output_job_id=out_jid,
        gpu=args.gpu,
        timeout_min=args.timeout_min,
        usd_per_hour=args.usd_per_hour,
        max_spend_usd=args.max_spend_usd,
        probe_grid=(),
        probe_steps=10,
        env={},
        git_sha="HEAD",
        image_tag=resolve_image_tag(args.gpu),
    )
    if args.dry_run:
        cmd = (
            build_hf_jobs_command(spec, bucket=args.bucket, dry_run=True)
            if args.provider == "hf_jobs"
            else ["modal", "run", "--detach", "exp_align/infra/launch_gpu.py::modal_entry", "--job-spec-b64", encode_job_spec(spec)]
        )
        w_cmd, hbs_cmd = format_watch_commands(
            provider=args.provider,
            job_id=args.job_id,
            provider_job_id="DRY_RUN",
            watchdog_dir=_REPO_ROOT.parent / "watchdog",
            local_state_dir=_REPO_ROOT.parent / "data_artifacts" / "launches",
            volume=args.volume,
            bucket=args.bucket or "user/bucket",
            max_spend_usd=args.max_spend_usd,
        )
        emit_final_json(
            {
                "tool": "launch_gpu",
                "ok": True,
                "exit_code": 0,
                "job_id": args.job_id,
                "provider": args.provider,
                "provider_job_id": "DRY_RUN",
                "run_dir": f"/outputs/runs/{args.job_id}",
                "heartbeat_volume_path" if args.provider == "modal" else "heartbeat_bucket_path": f"/runs/{args.job_id}/heartbeat.json",
                "watch_cmd": w_cmd,
                "hb_sync_cmd": hbs_cmd,
                "dry_run": True,
                "command": cmd,
                "wall_sec": round(time.monotonic() - t0, 4),
            }
        )
        return 0

    cli_bin = "hf" if args.provider == "hf_jobs" else "modal"
    if not shutil.which(cli_bin):
        sys.stderr.write(f"Missing required CLI '{cli_bin}' on PATH.\n")
        return 2
    sys.stderr.write("Live cloud execution should be invoked with explicit provider credentials.\n")
    return 3


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
