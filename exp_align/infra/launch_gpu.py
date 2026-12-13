"""Cloud GPU launcher, in-container supervisor, heartbeat sync, and sizing probe CLI."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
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

_RESOLVED_FILE = Path(__file__).resolve()
_REPO_ROOT = (
    _RESOLVED_FILE.parents[2]
    if len(_RESOLVED_FILE.parents) > 2 and (_RESOLVED_FILE.parents[2] / "exp_align").is_dir()
    else Path("/workspace")
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.infra._yaml_utils import (  # noqa: E402,F401
    _fallback_yaml_dump,
    _fallback_yaml_load,
    dump_yaml_dict,
    load_yaml_dict,
)
from exp_align.schemas import (  # noqa: E402
    JOB_ID_PATTERN,
    MODEL_PRESETS,
    PHASE_BUDGET_SEC,
    PRESET_TRAIN_OVERRIDES,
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

HF_JOBS_VALID_FLAVORS: Final = frozenset(
    {
        "cpu-basic",
        "cpu-upgrade",
        "cpu-performance",
        "cpu-xl",
        "t4-small",
        "t4-medium",
        "l4x1",
        "l4x4",
        "l40sx1",
        "l40sx4",
        "l40sx8",
        "a10g-small",
        "a10g-large",
        "a10g-largex2",
        "a10g-largex4",
        "a100-large",
        "a100x4",
        "a100x8",
        "h200",
        "h200x2",
        "h200x4",
        "h200x8",
        "rtx-pro-6000",
        "rtx-pro-6000x2",
        "rtx-pro-6000x4",
        "rtx-pro-6000x8",
    }
)
MODAL_GPU_MAP: Final[dict[str, str]] = {
    "h100": "H100",
    "h200": "H200",
    "b200": "B200",
}

_LOSS_RE: Final = re.compile(r"['\"]loss['\"]\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)", re.IGNORECASE)
_GRAD_NORM_RE: Final = re.compile(
    r"['\"]grad_norm['\"]\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)",
    re.IGNORECASE,
)
_STEP_RE: Final = re.compile(r"\b(?:step|global_step)['\"\s:=]+(\d+)\b", re.IGNORECASE)
_TRAIN_TOKENS_RE: Final = re.compile(r"['\"]?(?:total_tokens|train_tokens)['\"]?\s*[:=]\s*(\d+)", re.IGNORECASE)
_CKPT_DIR_RE: Final = re.compile(r"^checkpoint-(\d+)$")

_SELF_DISTILL_FORBIDDEN_KEYS: Final = frozenset(
    {"packing", "padding_free", "eval_packing", "generate_eval_examples", "num_eval_examples"}
)
_OFFLINE_GRPO_FORBIDDEN_KEYS: Final = frozenset(
    {"conversation_field", "rewards", "scale_rewards", "use_maxrl", "max_length"}
)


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


def normalize_gpu(gpu: str | None, *, provider: str) -> str | None:
    """Validate and normalize provider-specific GPU/flavor identifiers."""
    if gpu is None:
        return None
    raw = str(gpu).strip()
    if not raw:
        return None
    low = raw.lower()
    if provider == "modal":
        mapped = MODAL_GPU_MAP.get(low)
        if mapped is None:
            raise SchemaError(f"Unsupported Modal GPU {gpu!r}; allowed: {sorted(MODAL_GPU_MAP.values())}")
        return mapped
    if provider == "hf_jobs":
        if low not in HF_JOBS_VALID_FLAVORS:
            raise SchemaError(f"Unsupported hf_jobs flavor {gpu!r}; allowed: {sorted(HF_JOBS_VALID_FLAVORS)}")
        return low
    raise SchemaError(f"Unknown provider {provider!r} for GPU normalization")


def resolve_image_tag(gpu: str | None) -> str:
    """Map GPU family to pinned Halo 1.3.1 image."""
    if gpu and gpu.lower().startswith(("b200", "b300", "rtx-pro-6000")):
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
        for k, v in PRESET_TRAIN_OVERRIDES.get(preset, {}).items():
            if k == "lora_target_modules" and not data.get("use_peft"):
                continue
            if k == "packing" and "packing" not in data:
                continue
            data[k] = v
    if dataset is not None:
        data["dataset"] = [dataset]
    data["output_dir"] = f"/outputs/runs/{output_job_id}/ckpt"
    rendered = dump_yaml_dict(data)
    if "__FILL_" in rendered:
        raise SchemaError("Rendered config still contains __FILL_ placeholder")
    return rendered


def _fits_memory(row: Mapping[str, Any]) -> bool:
    peak, total = row.get("peak_vram_mib"), row.get("total_vram_mib")
    return peak is not None and total is not None and 0 < peak <= 0.9 * total


def build_overrides(
    user_overrides: Sequence[str],
    *,
    output_job_id: str,
    gpu: str | None,
    save_every_min: int | None = None,
    probe_json_path: Path | None = None,
    method: str | None = None,
) -> tuple[str, ...]:
    """Assemble deduplicated scalar Halo CLI overrides."""
    ordered: dict[str, str] = {}
    for item in user_overrides:
        if "=" not in item:
            raise SchemaError(f"Override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        ordered[k.strip()] = v
    ordered["output_dir"] = f"/outputs/runs/{output_job_id}/ckpt"
    ordered["report_to"] = "none"
    if gpu and gpu.lower().startswith("rtx-pro-6000"):
        ordered["attn_implementation"] = "sdpa"
    if save_every_min is not None and probe_json_path is not None:
        probe_data = json.loads(probe_json_path.read_text(encoding="utf-8"))
        rec = probe_data.get("recommended") or {}
        sps = float(rec.get("steps_per_sec") or 0.0)
        if (
            not rec.get("ok")
            or probe_data.get("gpu") != gpu
            or (method is not None and probe_data.get("method") != method)
            or not _fits_memory(rec)
            or not math.isfinite(sps)
            or sps <= 0
        ):
            raise SchemaError("Need a successful probe on the target GPU with measured VRAM and throughput")
        ordered.setdefault("per_device_train_batch_size", str(rec["batch_size"]))
        ordered.setdefault("gradient_accumulation_steps", str(rec["grad_accum"]))
        if probe_data.get("method") == "sft":
            ordered.setdefault("packing", str(rec["packing"]).lower())
        ordered.setdefault("save_steps", str(compute_save_steps(sps, save_every_min)))
    return tuple(f"{k}={v}" for k, v in ordered.items())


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
        if entry.name.startswith("heartbeat.json") or ".tmp." in entry.name:
            continue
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


def _require_budget(spec: JobSpec) -> None:
    if spec.timeout_min <= 0:
        raise SchemaError("--timeout-min must be positive")
    for name, value in (("--usd-per-hour", spec.usd_per_hour), ("--max-spend-usd", spec.max_spend_usd)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise SchemaError(f"{name} must be finite and positive")
    if spec.max_spend_usd is not None and spec.usd_per_hour is None:
        raise SchemaError("--max-spend-usd requires --usd-per-hour for the whole job")


def _runtime_limit(spec: JobSpec) -> tuple[float, str]:
    """Use one execution ceiling for the provider and the inner supervisor."""
    seconds = spec.timeout_min * 60
    if spec.provider == "modal":
        seconds = min(seconds, 86400)
    if spec.max_spend_usd is not None and spec.usd_per_hour is not None:
        priced = spec.max_spend_usd * 3600 / spec.usd_per_hour
        if priced <= seconds:
            return priced, "spend_cap"
    return seconds, "deadline"


def _script_mode(argv: Sequence[str]) -> tuple[str, bool]:
    """Return heartbeat owner and whether the script accepts a job ID."""
    script, args = Path(argv[1]).name, argv[2:]
    if "--help" in args or "-h" in args:
        return "supervisor", False
    if script == "run_eval.py":
        return ("supervisor", False) if "--dry-run" in args else ("child", True)
    if script != "collect.py" or list(args) == ["self-test"]:
        return "supervisor", False
    if not args or args[0] not in {"mine", "score"} or "--dry-run" in args:
        raise SchemaError("collect.py expects mine, score or self-test and does not accept a child --dry-run")
    if args[0] == "mine":
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        parser.add_argument("--mode", choices=("snapshot-branch", "live-mc"))
        parser.add_argument("--mc-episodes-log")
        try:
            opts, _ = parser.parse_known_args(args[1:])
        except argparse.ArgumentError as exc:
            raise SchemaError(str(exc)) from exc
        if opts.mode == "live-mc" and opts.mc_episodes_log is not None:
            return "supervisor", True
    return "child", True


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def _start_limit_timer(proc: subprocess.Popen[str], deadline: float) -> threading.Timer:
    """Stop the whole launcher process group, even if a busy supervisor is archiving or reading stdout."""
    timer = threading.Timer(max(0.0, deadline - time.monotonic()), _stop_process_group, args=(proc,))
    timer.daemon = True
    timer.start()
    return timer


def _poll_vram(stop: threading.Event, peak: list[int | None]) -> None:
    while not stop.is_set():
        used, total = _sample_peak_vram_mib()
        if not stop.is_set() and used is not None and total is not None and (peak[0] is None or used > peak[0]):
            peak[:] = [used, total]
        stop.wait(0.5)


def _run_probe(spec: JobSpec, paths: Any, hb: HeartbeatWriter | None, deadline: float) -> int:
    """Execute sizing probe grid rows with live VRAM sampling and steady-state throughput measurement."""
    rows: list[dict[str, Any]] = []
    cfg_data = load_yaml_dict(spec.config_text or "{}")
    max_len = int(cfg_data.get("max_length") or 2048)
    grid = spec.probe_grid or ((4, 4, True),)
    method = spec.method or "sft"
    needs_sdpa = (spec.gpu or "").lower().startswith("rtx-pro-6000") or cfg_data.get("attn_implementation") == "sdpa"
    probe_cwd = "/workspace" if Path("/workspace").exists() else str(_REPO_ROOT)
    child_env = {**os.environ, **{str(k): str(v) for k, v in spec.env.items()}}
    if hb is not None:
        hb.set_phase("train", budget_sec=PHASE_BUDGET_SEC["train"])
    for idx, (bsz, gacc, pack) in enumerate(grid):
        if time.monotonic() >= deadline:
            raise TimeoutError
        row_out = paths.run_dir / "probe" / str(idx) / "ckpt"
        row_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "halo",
            "launch",
            method,
            str(paths.resolved_config),
            f"--max_steps={spec.probe_steps}",
            f"--per_device_train_batch_size={bsz}",
            f"--gradient_accumulation_steps={gacc}",
        ]
        if method == "sft":
            cmd.append(f"--packing={'true' if pack else 'false'}")
        if needs_sdpa:
            cmd.append("--attn_implementation=sdpa")
        cmd.extend(
            [
                "--save_strategy=no",
                "--eval_strategy=no",
                f"--output_dir={row_out}",
                "--report_to=none",
            ]
        )

        step_times: list[tuple[int, float]] = []
        tail_lines: deque[str] = deque(maxlen=40)
        peak_vram: list[int | None] = [None, None]
        stop_vram = threading.Event()

        t_row = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=probe_cwd,
            start_new_session=True,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        vram_thread = threading.Thread(target=_poll_vram, args=(stop_vram, peak_vram), daemon=True)
        timer = _start_limit_timer(proc, deadline)
        vram_thread.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                tail_lines.append(line.rstrip("\n"))
                step, _, _ = scrape_log_metrics(line)
                if step is not None:
                    step_times.append((step, time.monotonic()))
            rc_row = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                _stop_process_group(proc)
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
            stop_vram.set()
            vram_thread.join(timeout=2.0)

        if time.monotonic() >= deadline:
            raise TimeoutError

        elapsed = max(1e-3, time.monotonic() - t_row)
        peak_mib, total_mib = peak_vram[0], peak_vram[1]

        if len(step_times) >= 2 and step_times[-1][0] > step_times[0][0]:
            step_span = step_times[-1][0] - step_times[0][0]
            time_span = max(1e-3, step_times[-1][1] - step_times[0][1])
            sec_per_step = time_span / step_span
        else:
            sec_per_step = elapsed / max(1, spec.probe_steps)

        toks_step = (bsz * gacc * max_len) if method == "sft" and pack else None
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
                "packing": method == "sft" and pack,
                "ok": rc_row == 0,
                "error": None if rc_row == 0 else "\n".join(list(tail_lines)[-20:]),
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
    ok_rows = [r for r in rows if r["ok"] and _fits_memory(r)]
    rec = (
        max(
            ok_rows,
            key=lambda r: (
                float(r["tokens_per_sec_est"] or 0.0),
                float(r["steps_per_sec"]) * int(r["batch_size"]) * int(r["grad_accum"]),
            ),
        )
        if ok_rows
        else None
    )
    atomic_write_json(
        paths.run_dir / "probe.json",
        {
            "job_id": spec.job_id,
            "gpu": spec.gpu,
            "image_tag": spec.image_tag,
            "method": spec.method,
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
    deadline_margin_sec: float | None = None,
    phase_budgets: Mapping[str, int] | None = None,
) -> int:
    """Run in-container training/eval supervisor with dual 5m/30m checkpoint redundancy."""
    budgets = dict(PHASE_BUDGET_SEC)
    _require_budget(spec)
    if phase_budgets:
        budgets.update(phase_budgets)
    paths = run_paths(outputs_root, spec.job_id)
    ckpt_paths = run_paths(outputs_root, spec.output_job_id or spec.job_id)
    if paths.heartbeat.exists():
        sys.stderr.write(f"Refusing existing heartbeat at {paths.heartbeat}\n")
        return 2
    try:
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        probe_write = paths.run_dir / ".write_check"
        probe_write.write_text("ok", encoding="utf-8")
        probe_write.unlink()
        (outputs_root / "tmp").mkdir(parents=True, exist_ok=True)
        (outputs_root / "hf").mkdir(parents=True, exist_ok=True)
        (outputs_root / "hf" / "datasets").mkdir(parents=True, exist_ok=True)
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
    limit, limit_reason = _runtime_limit(spec)
    # Leave room for status, logs and volume commits before the provider stops the process.
    if deadline_margin_sec is None:
        deadline_margin_sec = min(120.0, limit * 0.1)
    deadline = t_start + max(0.0, limit - deadline_margin_sec)
    timer = None
    proc = None
    last_lines: deque[str] = deque(maxlen=50)
    loss_hist: deque[float] = deque(maxlen=5)
    grad_hist: deque[float] = deque(maxlen=5)
    last_train_tokens: list[int | None] = [None]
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
            rc = _run_probe(spec, paths, hb, deadline)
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
            cmd = list(spec.child_argv)
            _, accepts_job = _script_mode(cmd)
            if accepts_job and not any(x == "--job-id" or x.startswith("--job-id=") for x in cmd):
                cmd.extend(["--job-id", spec.job_id])
            if spec.heartbeat_mode == "child" and not any(
                x == "--heartbeat-path" or x.startswith("--heartbeat-path=") for x in cmd
            ):
                cmd.extend(["--heartbeat-path", str(paths.heartbeat)])
        else:
            cmd = list(spec.child_argv)

        child_env = {**os.environ, **{str(k): str(v) for k, v in spec.env.items()}}
        child_env.setdefault("TMPDIR", str(outputs_root / "tmp"))
        child_env.setdefault("HF_HOME", str(outputs_root / "hf"))
        child_env.setdefault("HF_DATASETS_CACHE", str(outputs_root / "hf" / "datasets"))
        child_env.setdefault("HALO_DATA_ROOT", str(outputs_root))

        if time.monotonic() >= deadline:
            raise TimeoutError
        proc = subprocess.Popen(
            cmd,
            start_new_session=True,
            cwd="/workspace" if Path("/workspace").exists() else str(_REPO_ROOT),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        timer = _start_limit_timer(proc, deadline)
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
                    tok_m = _TRAIN_TOKENS_RE.search(line)
                    if tok_m:
                        last_train_tokens[0] = int(tok_m.group(1))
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
        hf_home = Path(child_env["HF_HOME"])
        prev_hf_sig = _dir_sig(hf_home)
        while proc.poll() is None:
            try:
                proc.wait(timeout=monitor_interval_sec)
                break
            except subprocess.TimeoutExpired:
                pass
            now_mono = time.monotonic()
            cur_sig = _dir_sig(paths.run_dir)
            cur_hf_sig = _dir_sig(hf_home)
            if cur_sig != prev_sig or cur_hf_sig != prev_hf_sig:
                prev_sig = cur_sig
                prev_hf_sig = cur_hf_sig
                if hb is not None:
                    hb.touch()

            latest_ckpt = find_latest_complete_checkpoint(ckpt_paths.output_dir)
            if latest_ckpt is not None:
                st_file = latest_ckpt / "trainer_state.json"
                if hb is not None:
                    hb.update(last_checkpoint_epoch=st_file.stat().st_mtime)
                if (
                    now_mono - last_archive_time >= spec.archive_interval_sec
                    and latest_ckpt.name != last_archived_name
                ):
                    archived = snapshot_30m_archive(latest_ckpt, ckpt_paths.ckpt_archive_dir)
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

        timer.cancel()
        reader_thread.join(timeout=5.0)
        if proc.returncode == -signal.SIGKILL and time.monotonic() >= deadline:
            raise TimeoutError
        rc = proc.returncode if proc.returncode is not None else 1
        reason = "completed" if rc == 0 else f"child_exit_{rc}"
        if spec.heartbeat_mode == "child" and rc == 0:
            try:
                child_hb = json.loads(paths.heartbeat.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                child_hb = None
            if not isinstance(child_hb, dict) or child_hb.get("job_id") != spec.job_id or child_hb.get("status") != "completed":
                rc, reason = 1, "incomplete_child_heartbeat"
        if hb is not None:
            hb.set_phase("finalize", budget_sec=budgets["finalize"])
    except TimeoutError:
        rc, reason = 1, limit_reason
    except Exception as exc:  # noqa: BLE001
        reason = f"exception: {exc}"
        rc = 1
    finally:
        if timer is not None:
            timer.cancel()
        if proc is not None:
            if proc.poll() is None:
                _stop_process_group(proc)
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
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

        ckpts = sorted(p.name for p in ckpt_paths.output_dir.iterdir()) if ckpt_paths.output_dir.exists() else []
        archives = (
            sorted(p.name for p in ckpt_paths.ckpt_archive_dir.iterdir())
            if ckpt_paths.ckpt_archive_dir.exists()
            else []
        )
        atomic_write_json(
            paths.final_status,
            {
                "job_id": spec.job_id,
                "output_job_id": ckpt_paths.output_dir.parent.name,
                "rc": rc,
                "reason": reason,
                "wall_sec": wall,
                "train_tokens": last_train_tokens[0],
                "checkpoints": ckpts,
                "archives_30m": archives,
                "last_lines": list(last_lines),
            },
        )
        if hb is not None:
            if spec.usd_per_hour is not None:
                hb.update(spend_usd=cost)
            hb.close("completed" if (rc == 0 and reason == "completed") else "failed", msg=reason)
        if commit is not None:
            for _ in range(3):
                try:
                    commit()
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(5.0)
    return rc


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
    watch = ["./watch.sh", provider, provider_job_id]
    hb_sync_cmd = None
    if provider == "modal":
        watch.extend(["--modal-volume", volume, "--modal-volume-path", f"/runs/{job_id}/heartbeat.json"])
    else:
        local_hb = str(local_state_dir / job_id / "heartbeat.json")
        watch.extend(["--heartbeat", local_hb])
        hb_sync_cmd = shlex.join(
            [
                sys.executable,
                str(_REPO_ROOT / "exp_align/infra/launch_gpu.py"),
                "hb-sync",
                "--bucket",
                bucket,
                "--job-id",
                job_id,
                "--local",
                local_hb,
            ]
        )
    watch.extend(["--hb-job-id", job_id])
    if provider == "hf_jobs" and hf_namespace:
        watch.extend(["--hf-namespace", hf_namespace])
    if max_spend_usd is not None:
        watch.extend(["--max-spend-usd", str(max_spend_usd)])
    if silent_kill:
        watch.append("--silent-kill")
    return f"cd {shlex.quote(str(watchdog_dir))} && {shlex.join(watch)}", hb_sync_cmd


def _hf_cli() -> list[str]:
    """Use the installed client when it supports Jobs scheduling, otherwise run a pinned isolated CLI."""
    if shutil.which("hf"):
        help_text = subprocess.run(
            ["hf", "jobs", "run", "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env={**os.environ, "NO_COLOR": "1", "COLUMNS": "200", "HF_HUB_OFFLINE": "1"},
        )
        if help_text.returncode == 0 and "--scheduling-timeout" in help_text.stdout:
            return ["hf"]
    if shutil.which("uvx"):
        return ["uvx", "--from", "huggingface-hub==2.7.0", "hf"]
    raise SchemaError("HF Jobs needs hf with --scheduling-timeout and local volumes or uvx for Hub 2.7.0")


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
    hf = _hf_cli() if fetcher is None else []

    def _default_fetch(bkt: str, rel: str, dest: Path) -> bool:
        proc = subprocess.run([*hf, "buckets", "cp", f"hf://buckets/{bkt}/{rel}", str(dest)], check=False)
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
                if isinstance(parsed, dict) and parsed.get("job_id") == job_id and "updated_at_epoch" in parsed:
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
    scheduling_timeout: str = "30m",
    detach: bool = True,
    cpu: int | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Assemble verified `hf jobs run` command line."""
    if spec.gpu is not None:
        flavor = normalize_gpu(spec.gpu, provider="hf_jobs") or "h200"
    elif cpu is not None and cpu < 4:
        flavor = "cpu-basic"
    else:
        flavor = "cpu-upgrade"

    cmd = [
        "hf",
        "jobs",
        "run",
    ]
    if dry_run:
        cmd.append("--dry-run")
    elif detach:
        cmd.append("--detach")
    cmd.extend(
        [
            "--name",
            spec.job_id,
            "--flavor",
            flavor,
            "--timeout",
            f"{int(_runtime_limit(spec)[0])}s",
            "--scheduling-timeout",
            scheduling_timeout,
            "--secrets",
            "HF_TOKEN",
        ]
    )
    seen_secrets = {"HF_TOKEN"}
    for sec in secrets:
        if sec and sec not in seen_secrets:
            seen_secrets.add(sec)
            cmd.extend(["--secrets", sec])
    cmd.extend(
        [
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "HF_HOME=/outputs/hf",
            "-e",
            "HF_DATASETS_CACHE=/outputs/hf/datasets",
            "-e",
            "TMPDIR=/outputs/tmp",
            "-e",
            "HALO_DATA_ROOT=/outputs",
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


def _parse_modal_secrets(raw: str | None) -> list[Any]:
    """Build Modal Secret handles from comma-separated secret names."""
    if modal is None:
        return []
    if raw is None:
        names = ["huggingface-secret"]
    else:
        names = [s.strip() for s in raw.split(",") if s.strip() and s.strip().lower() != "none"]
    return [modal.Secret.from_name(name) for name in names]


if modal is not None:  # pragma: no cover - active only inside Modal environments
    modal_app = modal.App(os.environ.get("EXP_ALIGN_MODAL_APP", "exp-align"))
    volume = modal.Volume.from_name(
        os.environ.get("EXP_ALIGN_MODAL_VOLUME", "halo-runs"),
        create_if_missing=True,
        version=2,
    )
    _MODAL_TARGET = os.environ.get("EXP_ALIGN_MODAL_TARGET", "hopper").strip().lower()
    _MODAL_TIMEOUT_SEC = max(1, min(86400, int(os.environ.get("EXP_ALIGN_MODAL_TIMEOUT_SEC", str(6 * 3600)))))
    _MODAL_SECRETS = _parse_modal_secrets(os.environ.get("EXP_ALIGN_MODAL_SECRETS"))
    _LOCAL_IGNORES = ["**/__pycache__", "**/*.pyc", "**/.DS_Store", "**/*.egg-info"]

    def _attach_local(img: Any, tag: str) -> Any:
        configured = img.env(
            {
                "PYTHONPATH": "/workspace",
                "HALO_IN_CONTAINER": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/outputs/hf",
                "HF_DATASETS_CACHE": "/outputs/hf/datasets",
                "TMPDIR": "/outputs/tmp",
                "HALO_DATA_ROOT": "/outputs",
                "EXP_ALIGN_IMAGE_TAG": tag,
            }
        )
        local_pkg = _REPO_ROOT / "exp_align"
        if local_pkg.is_dir():
            configured = configured.add_local_dir(str(local_pkg), remote_path="/workspace/exp_align", ignore=_LOCAL_IGNORES)
        return configured

    def _modal_image(tag: str) -> Any:
        return _attach_local(modal.Image.from_registry(tag).entrypoint([]), tag)

    _IMAGE_CPU = (
        _modal_image(HOPPER_IMAGE)
        if _MODAL_TARGET == "halo-cpu"
        else _attach_local(
            modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]", "hf_transfer"),
            "python:3.12-slim",
        )
    )

    _DISPATCH_FNS: dict[str | None, Any] = {}

    if _MODAL_TARGET in {"hopper", "all"}:
        _IMAGE_HOPPER = _modal_image(HOPPER_IMAGE)

        @modal_app.function(
            image=_IMAGE_HOPPER,
            gpu="H200",
            volumes={"/outputs": volume},
            secrets=_MODAL_SECRETS,
            timeout=_MODAL_TIMEOUT_SEC,
            retries=0,
            startup_timeout=min(_MODAL_TIMEOUT_SEC, 1200),
        )
        def job_h200(job_spec_b64: str) -> int:
            return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

        @modal_app.function(
            image=_IMAGE_HOPPER,
            gpu="H100",
            volumes={"/outputs": volume},
            secrets=_MODAL_SECRETS,
            timeout=_MODAL_TIMEOUT_SEC,
            retries=0,
            startup_timeout=min(_MODAL_TIMEOUT_SEC, 1200),
        )
        def job_h100(job_spec_b64: str) -> int:
            return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

        _DISPATCH_FNS["H200"] = job_h200
        _DISPATCH_FNS["H100"] = job_h100

    if _MODAL_TARGET in {"blackwell", "all"}:
        _IMAGE_BLACKWELL = _modal_image(BLACKWELL_IMAGE)

        @modal_app.function(
            image=_IMAGE_BLACKWELL,
            gpu="B200",
            volumes={"/outputs": volume},
            secrets=_MODAL_SECRETS,
            timeout=_MODAL_TIMEOUT_SEC,
            retries=0,
            startup_timeout=min(_MODAL_TIMEOUT_SEC, 1200),
        )
        def job_b200(job_spec_b64: str) -> int:
            return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

        _DISPATCH_FNS["B200"] = job_b200

    @modal_app.function(
        image=_IMAGE_CPU,
        cpu=float(os.environ.get("EXP_ALIGN_MODAL_CPU", "2")),
        volumes={"/outputs": volume},
        secrets=_MODAL_SECRETS,
        timeout=_MODAL_TIMEOUT_SEC,
        retries=0,
        startup_timeout=min(_MODAL_TIMEOUT_SEC, 600),
    )
    def job_cpu(job_spec_b64: str) -> int:
        return supervise(decode_job_spec(job_spec_b64), commit=volume.commit)

    _DISPATCH_FNS[None] = job_cpu

    @modal_app.local_entrypoint()
    def modal_entry(job_spec_b64: str, detach: bool = True) -> None:
        spec = decode_job_spec(job_spec_b64)
        gpu_key = normalize_gpu(spec.gpu, provider="modal")
        fn = _DISPATCH_FNS.get(gpu_key)
        if fn is None:
            raise ValueError(
                f"Modal function for gpu={gpu_key!r} is not registered under EXP_ALIGN_MODAL_TARGET={_MODAL_TARGET!r}"
            )
        if detach:
            call = fn.spawn(job_spec_b64)
            sys.stdout.write(
                json.dumps({"modal_app_id": modal_app.app_id, "modal_call_id": call.object_id, "job_id": spec.job_id})
                + "\n"
            )
            sys.stdout.flush()
            return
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
        render_config(
            configs_dir / "qwen3-4b-mc-sft-lora.yaml", dataset="__FILL_DATASET__", output_job_id="t3-test-01"
        )
        raise AssertionError("Expected rejection of an unfilled dataset")
    except SchemaError as exc:
        assert "__FILL_" in str(exc)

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

        # 5. GPU normalization & HF flavor validation
        assert normalize_gpu("h200", provider="modal") == "H200"
        assert normalize_gpu("B200", provider="modal") == "B200"
        assert normalize_gpu("H200", provider="hf_jobs") == "h200"
        assert resolve_image_tag("rtx-pro-6000x2") == BLACKWELL_IMAGE
        assert resolve_image_tag("b200") == BLACKWELL_IMAGE
        for bad_prov, bad_gpu in (("modal", "a10g"), ("hf_jobs", "H100"), ("hf_jobs", "B200")):
            try:
                normalize_gpu(bad_gpu, provider=bad_prov)
                raise AssertionError(f"Expected SchemaError for {bad_prov}/{bad_gpu}")
            except SchemaError:
                pass

        # 6. Deduplicated overrides (user report_to/output_dir overridden cleanly without duplicates)
        ov = build_overrides(
            ["report_to=wandb", "learning_rate=5e-5", "output_dir=/tmp/bad", "save_steps=999"],
            output_job_id="t3-dedup",
            gpu="rtx-pro-6000",
        )
        ov_keys = [x.split("=", 1)[0] for x in ov]
        assert len(ov_keys) == len(set(ov_keys)), f"Duplicate keys in overrides: {ov}"
        assert "report_to=none" in ov and "attn_implementation=sdpa" in ov

        # 7. Multi-model preset config overrides (Gemma 4 & Ministral 3)
        gemma_cfg = load_yaml_dict(
            render_config(configs_dir / "qwen3-4b-mc-sft-lora.yaml", preset="gemma4-26b-a4b", output_job_id="t3-g4")
        )
        assert gemma_cfg["attn_implementation"] == "sdpa" and gemma_cfg["moe_balancing"] == "none"
        min_cfg = load_yaml_dict(
            render_config(configs_dir / "qwen3-4b-mc-sft-lora.yaml", preset="ministral3-8b", output_job_id="t3-m3")
        )
        assert min_cfg["use_liger_kernel"] is False and "language_model" in str(min_cfg["lora_target_modules"])
        sd_min_cfg = load_yaml_dict(
            render_config(configs_dir / "qwen3-4b-mc-self-distill.yaml", preset="ministral3-8b", output_job_id="t3-sd-m3")
        )
        assert "packing" not in sd_min_cfg

        # 8. HF Jobs command defaults: prewarm uses cpu-upgrade, train normalizes H200 -> h200, includes scheduling-timeout
        prw_spec = replace(ok_spec, job_id="t3-prw", kind="prewarm", method=None, gpu=None, env={"EXP_ALIGN_PRESET": "qwen3-4b"})
        prw_cmd = build_hf_jobs_command(prw_spec, bucket="u/b", dry_run=True)
        assert "--dry-run" in prw_cmd and "--detach" not in prw_cmd
        assert prw_cmd[prw_cmd.index("--flavor") + 1] == "cpu-upgrade"
        assert "--scheduling-timeout" in prw_cmd
        tr_cmd = build_hf_jobs_command(replace(spec, gpu="H200"), bucket="u/b")
        assert tr_cmd[tr_cmd.index("--flavor") + 1] == "h200"

        # 9. supervise creates tmp/hf/hf_datasets, merges spec.env, and tracks resume output_job_id checkpoints
        env_script = (
            "import os, pathlib, sys; "
            "assert os.environ.get('EXP_ALIGN_TEST_ENV') == 'yes_42'; "
            "assert pathlib.Path(os.environ['TMPDIR']).is_dir(); "
            "assert pathlib.Path(os.environ['HF_DATASETS_CACHE']).is_dir(); "
            "ckpt = pathlib.Path('/tmp') if False else pathlib.Path(os.environ['HALO_DATA_ROOT']) / 'runs' / 't3-resume-base' / 'ckpt' / 'checkpoint-12'; "
            "ckpt.mkdir(parents=True, exist_ok=True); "
            "(ckpt / 'trainer_state.json').write_text('{\"global_step\": 12}', encoding='utf-8'); "
            "print(\"{'loss': 0.4, 'step': 12}\"); print('total_tokens=12345')"
        )
        res_spec = replace(
            ok_spec,
            job_id="t3-resume-run2",
            output_job_id="t3-resume-base",
            env={"EXP_ALIGN_TEST_ENV": "yes_42"},
            child_argv=(sys.executable, "-c", env_script),
        )
        assert supervise(res_spec, outputs_root=out_root, monitor_interval_sec=0.05, hb_interval_sec=0.05) == 0
        fstat = json.loads((out_root / "runs" / "t3-resume-run2" / "final_status.json").read_text(encoding="utf-8"))
        assert "checkpoint-12" in fstat["checkpoints"], fstat
        assert fstat.get("train_tokens") == 12345, fstat

    return {"tool": "launch_gpu", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _extract_provider_job_id(provider: str, text: str) -> str | None:
    """Extract Modal App ID or HF Job ID from CLI stdout/stderr."""
    if provider == "modal":
        explicit = re.search(r'"modal_app_id"\s*:\s*"(ap-[A-Za-z0-9]+)"', text)
        if explicit:
            return explicit.group(1)
        app_ids = set(re.findall(r"\bap-[A-Za-z0-9]+\b", text))
        return next(iter(app_ids)) if len(app_ids) == 1 else None
    m = re.search(r"\b([0-9a-f]{24})\b", text)
    return m.group(1) if m else None


def _execute_cloud_launch(
    spec: JobSpec,
    *,
    t0: float,
    volume: str = "halo-runs",
    bucket: str | None = None,
    modal_secrets: Sequence[str] = (),
    hf_secrets: Sequence[str] = (),
    scheduling_timeout: str = "30m",
    detach: bool = True,
    cpu: int | None = None,
    dry_run: bool = False,
) -> int:
    """Build and optionally execute a Modal or HF Jobs cloud launch command."""
    try:
        _require_budget(spec)
        timeout_sec = int(_runtime_limit(spec)[0])
        if timeout_sec < 1:
            raise SchemaError("Budget allows less than one second of provider execution")
    except SchemaError as exc:
        sys.stderr.write(f"Invalid job limits: {exc}\n")
        return 2
    b64 = encode_job_spec(spec)
    if spec.provider == "hf_jobs":
        cmd = build_hf_jobs_command(
            spec,
            bucket=bucket or "user/bucket",
            secrets=hf_secrets,
            scheduling_timeout=scheduling_timeout,
            detach=detach,
            cpu=cpu,
            dry_run=dry_run,
        )
        try:
            cmd[:1] = _hf_cli()
        except (SchemaError, OSError, subprocess.TimeoutExpired) as exc:
            sys.stderr.write(f"HF client unavailable: {exc}\n")
            return 2
        launch_env = dict(os.environ)
        env_meta: dict[str, str] = {}
    else:
        cmd = ["modal", "run"]
        if detach:
            cmd.append("--detach")
        cmd.extend(["exp_align/infra/launch_gpu.py::modal_entry", "--job-spec-b64", b64])
        if not detach:
            cmd.append("--no-detach")
        modal_target = (
            "cpu"
            if spec.gpu is None
            else ("blackwell" if spec.image_tag == BLACKWELL_IMAGE else "hopper")
        )
        if spec.gpu is None and len(spec.child_argv) >= 3:
            script = Path(spec.child_argv[1]).name
            if (script == "collect.py" and spec.child_argv[2] == "score") or (
                script == "export_and_validate.py" and "--tokenizer-check" in spec.child_argv
            ):
                modal_target = "halo-cpu"
        sec_str = ",".join(s.strip() for s in modal_secrets if s.strip()) if modal_secrets else "huggingface-secret"
        env_meta = {
            "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
            "EXP_ALIGN_MODAL_VOLUME": volume,
            "EXP_ALIGN_MODAL_TARGET": modal_target,
            "EXP_ALIGN_MODAL_TIMEOUT_SEC": str(timeout_sec),
            "EXP_ALIGN_MODAL_SECRETS": sec_str,
        }
        if cpu is not None and spec.gpu is None:
            env_meta["EXP_ALIGN_MODAL_CPU"] = str(max(1, int(cpu)))
        launch_env = {**os.environ, **env_meta}

    if dry_run:
        w_cmd, hbs_cmd = format_watch_commands(
            provider=spec.provider,
            job_id=spec.job_id,
            provider_job_id="DRY_RUN",
            watchdog_dir=_REPO_ROOT.parent / "watchdog",
            local_state_dir=_REPO_ROOT.parent / "data_artifacts" / "launches",
            volume=volume,
            bucket=bucket or "user/bucket",
            max_spend_usd=spec.max_spend_usd,
        )
        emit_final_json(
            {
                "tool": "launch_gpu",
                "ok": True,
                "exit_code": 0,
                "job_id": spec.job_id,
                "output_job_id": spec.output_job_id,
                "provider": spec.provider,
                "kind": spec.kind,
                "provider_job_id": "DRY_RUN",
                "run_dir": f"/outputs/runs/{spec.job_id}",
                "heartbeat_volume_path" if spec.provider == "modal" else "heartbeat_bucket_path": f"/runs/{spec.job_id}/heartbeat.json",
                "watch_cmd": w_cmd,
                "hb_sync_cmd": hbs_cmd,
                "dry_run": True,
                "env": env_meta,
                "command": cmd,
                "wall_sec": round(time.monotonic() - t0, 4),
            }
        )
        return 0

    if spec.provider == "modal" and not shutil.which("modal"):
        sys.stderr.write("Missing required CLI 'modal' on PATH.\n")
        return 2

    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=launch_env, capture_output=True, text=True, check=False)
    if proc.stdout:
        sys.stderr.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    combined = f"{proc.stdout}\n{proc.stderr}"
    provider_job_id = _extract_provider_job_id(spec.provider, combined)
    if not provider_job_id:
        code = proc.returncode or (2 if detach else 0)
        if detach:
            sys.stderr.write("Could not identify the remote job. Check the provider dashboard before retrying.\n")
        emit_final_json(
            {
                "tool": "launch_gpu",
                "ok": code == 0,
                "exit_code": code,
                "job_id": spec.job_id,
                "provider": spec.provider,
                "provider_job_id": None,
                "watch_cmd": None,
                "hb_sync_cmd": None,
                "wall_sec": round(time.monotonic() - t0, 4),
            }
        )
        return code
    w_cmd, hbs_cmd = format_watch_commands(
        provider=spec.provider,
        job_id=spec.job_id,
        provider_job_id=provider_job_id,
        watchdog_dir=_REPO_ROOT.parent / "watchdog",
        local_state_dir=_REPO_ROOT.parent / "data_artifacts" / "launches",
        volume=volume,
        bucket=bucket or "user/bucket",
        max_spend_usd=spec.max_spend_usd,
    )
    emit_final_json(
        {
            "tool": "launch_gpu",
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "job_id": spec.job_id,
            "output_job_id": spec.output_job_id,
            "provider": spec.provider,
            "kind": spec.kind,
            "provider_job_id": provider_job_id,
            "run_dir": f"/outputs/runs/{spec.job_id}",
            "heartbeat_volume_path" if spec.provider == "modal" else "heartbeat_bucket_path": f"/runs/{spec.job_id}/heartbeat.json",
            "watch_cmd": w_cmd,
            "hb_sync_cmd": hbs_cmd,
            "dry_run": False,
            "env": env_meta,
            "command": cmd,
            "wall_sec": round(time.monotonic() - t0, 4),
        }
    )
    return proc.returncode


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for launch_gpu.py."""
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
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
    prw.add_argument("--modal-secret", action="append", default=[])
    prw.add_argument("--hf-secret", action="append", default=[])
    prw.add_argument("--scheduling-timeout", default="30m")
    prw.add_argument("--no-detach", action="store_true")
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
    prb.add_argument("--modal-secret", action="append", default=[])
    prb.add_argument("--hf-secret", action="append", default=[])
    prb.add_argument("--scheduling-timeout", default="30m")
    prb.add_argument("--no-detach", action="store_true")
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
    rn.add_argument("--scheduling-timeout", default="30m")
    rn.add_argument("--no-detach", action="store_true")
    rn.add_argument("--max-spend-usd", type=float)
    rn.add_argument("--usd-per-hour", type=float)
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
    tr.add_argument("--modal-secret", action="append", default=[])
    tr.add_argument("--hf-secret", action="append", default=[])
    tr.add_argument("--scheduling-timeout", default="30m")
    tr.add_argument("--no-detach", action="store_true")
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

    if not re.fullmatch(JOB_ID_PATTERN, args.job_id):
        sys.stderr.write(f"Invalid job_id: {args.job_id}\n")
        return 2

    if args.cmd == "prewarm":
        if args.preset not in MODEL_PRESETS:
            sys.stderr.write(f"Unknown preset: {args.preset}\n")
            return 2
        if args.provider == "hf_jobs" and not args.bucket:
            sys.stderr.write("--bucket is required on hf_jobs\n")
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
        return _execute_cloud_launch(
            spec,
            t0=t0,
            volume=args.volume,
            bucket=args.bucket,
            modal_secrets=args.modal_secret,
            hf_secrets=args.hf_secret,
            scheduling_timeout=args.scheduling_timeout,
            detach=not args.no_detach,
            dry_run=args.dry_run,
        )

    if args.provider == "hf_jobs" and args.timeout_min < 60:
        sys.stderr.write("--timeout-min must be >= 60 on hf_jobs\n")
        return 2
    if args.provider == "hf_jobs" and not args.bucket:
        sys.stderr.write("--bucket is required on hf_jobs\n")
        return 2

    try:
        norm_gpu = normalize_gpu(args.gpu, provider=args.provider)
    except SchemaError as exc:
        sys.stderr.write(f"Invalid GPU/flavor: {exc}\n")
        return 2

    if args.cmd == "run":
        child_argv = ("python", args.script, *args.arg)
        try:
            heartbeat_mode, _ = _script_mode(child_argv)
        except SchemaError as exc:
            sys.stderr.write(f"Invalid script arguments: {exc}\n")
            return 2
        spec = JobSpec(
            job_id=args.job_id,
            provider=args.provider,
            kind="script",
            method=None,
            config_text=None,
            overrides=(),
            child_argv=child_argv,
            heartbeat_mode=heartbeat_mode,
            output_job_id=args.job_id,
            gpu=norm_gpu,
            timeout_min=args.timeout_min,
            usd_per_hour=args.usd_per_hour,
            max_spend_usd=args.max_spend_usd,
            probe_grid=(),
            probe_steps=0,
            env={},
            git_sha="HEAD",
            image_tag=resolve_image_tag(norm_gpu),
        )
        return _execute_cloud_launch(
            spec,
            t0=t0,
            volume=args.volume,
            bucket=args.bucket,
            modal_secrets=args.modal_secret,
            hf_secrets=args.hf_secret,
            scheduling_timeout=args.scheduling_timeout,
            detach=not args.no_detach,
            cpu=args.cpu,
            dry_run=args.dry_run,
        )

    if args.provider == "hf_jobs" and norm_gpu not in {"h200", "rtx-pro-6000"}:
        sys.stderr.write(
            "This single-device Halo launcher requires h200 or rtx-pro-6000 for HF Jobs training/probes.\n"
        )
        return 2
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
            gpu=norm_gpu,
            timeout_min=args.timeout_min,
            usd_per_hour=args.usd_per_hour,
            max_spend_usd=args.max_spend_usd,
            probe_grid=probe_grid,
            probe_steps=args.steps,
            env={},
            git_sha="HEAD",
            image_tag=resolve_image_tag(norm_gpu),
        )
        return _execute_cloud_launch(
            spec,
            t0=t0,
            volume=args.volume,
            bucket=args.bucket,
            modal_secrets=args.modal_secret,
            hf_secrets=args.hf_secret,
            scheduling_timeout=args.scheduling_timeout,
            detach=not args.no_detach,
            dry_run=args.dry_run,
        )

    if norm_gpu and norm_gpu.lower().startswith("rtx-pro-6000") and not args.probe_json:
        sys.stderr.write("--probe-json is required before training on rtx-pro-6000\n")
        return 2

    out_jid = args.output_job_id or args.job_id
    if not re.fullmatch(JOB_ID_PATTERN, out_jid):
        sys.stderr.write("Invalid --output-job-id\n")
        return 2
    try:
        rendered = render_config(args.config, preset=args.preset, dataset=args.dataset, output_job_id=out_jid)
        overrides = build_overrides(
            args.override,
            output_job_id=out_jid,
            gpu=norm_gpu,
            save_every_min=args.save_every_min,
            probe_json_path=args.probe_json,
            method=args.method,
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
        gpu=norm_gpu,
        timeout_min=args.timeout_min,
        usd_per_hour=args.usd_per_hour,
        max_spend_usd=args.max_spend_usd,
        probe_grid=(),
        probe_steps=10,
        env={},
        git_sha="HEAD",
        image_tag=resolve_image_tag(norm_gpu),
    )
    return _execute_cloud_launch(
        spec,
        t0=t0,
        volume=args.volume,
        bucket=args.bucket,
        modal_secrets=args.modal_secret,
        hf_secrets=args.hf_secret,
        scheduling_timeout=args.scheduling_timeout,
        detach=not args.no_detach,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
