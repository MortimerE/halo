"""Read-only context packer CLI reporting git, cloud, artifacts, heartbeats, spend, and Flight Strip."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.schemas import (  # noqa: E402
    AggregatedEvalReport,
    SpendLogRecord,
    emit_final_json,
    is_env_path,
    parse_flight_strip_markdown,
    parse_note,
)

_WORKSPACE_ROOT = _REPO_ROOT.parent


def _rel_path(path: Path) -> str:
    """Format path relative to workspace root so absolute local names never leak into logs."""
    try:
        return str(path.resolve().relative_to(_WORKSPACE_ROOT.resolve()))
    except ValueError:
        try:
            return str(path.resolve().relative_to(_REPO_ROOT.resolve()))
        except ValueError:
            return path.name


def _run_cmd(args: Sequence[str], *, cwd: Path, timeout_sec: float = 10.0) -> tuple[int, str, str]:
    """Run subprocess with GIT_OPTIONAL_LOCKS=0 and bounded timeout."""
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    proc = subprocess.run(
        list(args),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _collect_git() -> dict[str, Any]:
    """Collect read-only git branch, commit, status, and worktree state."""
    try:
        rc_b, out_b, _ = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=_REPO_ROOT)
        rc_h, out_h, _ = _run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT)
        rc_s, out_s, _ = _run_cmd(["git", "status", "--porcelain"], cwd=_REPO_ROOT)
        rc_w, out_w, _ = _run_cmd(["git", "worktree", "list", "--porcelain"], cwd=_REPO_ROOT)
        if any(rc != 0 for rc in (rc_b, rc_h, rc_s, rc_w)):
            return {"error": "git command returned non-zero status"}
        dirty_lines = [line for line in out_s.splitlines() if line.strip()]
        worktrees: list[dict[str, str]] = []
        current: dict[str, str] = {}
        for line in out_w.splitlines():
            if not line.strip():
                if current:
                    worktrees.append(current)
                    current = {}
                continue
            if line.startswith("worktree "):
                wt_p = Path(line.split(" ", 1)[1].strip())
                current["path"] = _rel_path(wt_p)
            elif line.startswith("branch "):
                current["branch"] = line.split(" ", 1)[1].strip()
            elif line.startswith("HEAD "):
                current["head"] = line.split(" ", 1)[1].strip()[:12]
        if current:
            worktrees.append(current)
        return {
            "branch": out_b.strip(),
            "head": out_h.strip(),
            "dirty_count": len(dirty_lines),
            "dirty_paths": dirty_lines[:20],
            "worktrees": worktrees,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc).splitlines()[0]}


def _collect_cloud(*, no_cloud: bool, timeout_sec: float) -> dict[str, Any]:
    """Collect running cloud jobs via hf jobs ls and modal app list when CLIs exist."""
    if no_cloud:
        return {"skipped": True}
    out: dict[str, Any] = {}
    hf_bin = shutil.which("hf")
    if hf_bin:
        try:
            rc, stdout, stderr = _run_cmd([hf_bin, "jobs", "ls"], cwd=_REPO_ROOT, timeout_sec=timeout_sec)
            if rc == 0:
                out["hf_jobs"] = stdout.splitlines()[:20]
            else:
                out["hf_jobs"] = {"error": (stderr or stdout or "hf jobs ls failed").splitlines()[0]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out["hf_jobs"] = {"error": str(exc).splitlines()[0]}
    else:
        out["hf_jobs"] = None

    modal_bin = shutil.which("modal")
    if modal_bin:
        try:
            rc, stdout, stderr = _run_cmd([modal_bin, "app", "list", "--json"], cwd=_REPO_ROOT, timeout_sec=timeout_sec)
            if rc == 0:
                parsed = json.loads(stdout)
                if isinstance(parsed, list):
                    out["modal"] = [
                        row
                        for row in parsed
                        if isinstance(row, dict) and row.get("state") not in {"stopped", "stopping...", "disabled"}
                    ]
                else:
                    out["modal"] = parsed
            else:
                out["modal"] = {"error": (stderr or stdout or "modal app list failed").splitlines()[0]}
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            out["modal"] = {"error": str(exc).splitlines()[0]}
    else:
        out["modal"] = None
    return out


def _count_lines(path: Path) -> int:
    """Count lines in a readable file safely."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return sum(1 for _ in handle)


def _collect_artifacts(roots: Sequence[Path]) -> dict[str, Any]:
    """Summarize dataset JSONL counts, score shards, and eval shards across artifact roots."""
    try:
        jsonl_counts: dict[str, int] = {}
        score_done = 0
        eval_shards: dict[str, int] = {}
        for root in roots:
            if not root.exists():
                continue
            for pat in ("raw_episodes*.jsonl", "sft*.jsonl", "self_distill*.jsonl", "offline_grpo*.jsonl"):
                for match in sorted(root.rglob(pat)):
                    if is_env_path(match) or not match.is_file():
                        continue
                    jsonl_counts[_rel_path(match)] = _count_lines(match)
            score_dir = root / "score_shards"
            if score_dir.exists():
                score_done += sum(1 for p in score_dir.rglob("*.done") if p.is_file() and not is_env_path(p))
            eval_dir = root / "eval_shards"
            if eval_dir.exists():
                for adapter_dir in sorted(eval_dir.iterdir()):
                    if not adapter_dir.is_dir():
                        continue
                    valid_cnt = 0
                    for shard_file in adapter_dir.glob("*.json"):
                        if is_env_path(shard_file) or not shard_file.is_file():
                            continue
                        try:
                            json.loads(shard_file.read_text(encoding="utf-8"))
                            valid_cnt += 1
                        except (OSError, json.JSONDecodeError):
                            pass
                    eval_shards[adapter_dir.name] = eval_shards.get(adapter_dir.name, 0) + valid_cnt
        return {"jsonl_lines": jsonl_counts, "score_shards_done": score_done, "eval_shards": eval_shards}
    except OSError as exc:
        return {"error": str(exc).splitlines()[0]}


def _collect_heartbeats(roots: Sequence[Path], extra_patterns: Sequence[str]) -> list[dict[str, Any]] | dict[str, Any]:
    """Read and summarize heartbeat files newest-first."""
    try:
        candidate_paths: set[Path] = set()
        for root in roots:
            if root.exists():
                for hb in root.rglob("heartbeat.json"):
                    if not is_env_path(hb) and hb.is_file():
                        candidate_paths.add(hb)
        for p_str in glob.glob("/tmp/watchdog_hb_*.json"):
            p = Path(p_str)
            if not is_env_path(p) and p.is_file():
                candidate_paths.add(p)
        for pat in extra_patterns:
            for p_str in glob.glob(pat, recursive=True):
                p = Path(p_str)
                if not is_env_path(p) and p.is_file():
                    candidate_paths.add(p)

        now = time.time()
        records: list[dict[str, Any]] = []
        for hb_path in candidate_paths:
            try:
                data = json.loads(hb_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or "updated_at_epoch" not in data:
                continue
            updated = float(data["updated_at_epoch"])
            records.append(
                {
                    "path": _rel_path(hb_path),
                    "job_id": data.get("job_id"),
                    "status": data.get("status"),
                    "age_sec": round(max(0.0, now - updated), 1),
                    "progress_count": data.get("progress_count"),
                    "note": parse_note(str(data.get("note", ""))),
                    "spend_usd": data.get("spend_usd"),
                }
            )
        records.sort(key=lambda r: r["age_sec"])
        return records
    except (OSError, ValueError) as exc:
        return {"error": str(exc).splitlines()[0]}


def _collect_spend(roots: Sequence[Path]) -> dict[str, Any]:
    """Aggregate spend_log.jsonl files by provider and job_id."""
    try:
        by_provider: dict[str, float] = {}
        by_job: dict[str, dict[str, Any]] = {}
        for root in roots:
            if not root.exists():
                continue
            for sl in sorted(root.rglob("spend_log.jsonl")):
                if is_env_path(sl) or not sl.is_file():
                    continue
                for line in sl.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = SpendLogRecord.from_dict(json.loads(line))
                    except (ValueError, json.JSONDecodeError):
                        continue
                    by_provider[rec.provider] = by_provider.get(rec.provider, 0.0) + rec.cost_usd
                    entry = by_job.setdefault(rec.job_id, {"cost_usd": 0.0, "last_cum_cost_usd": 0.0})
                    entry["cost_usd"] += rec.cost_usd
                    entry["last_cum_cost_usd"] = rec.cum_cost_usd
        return {
            "by_provider": {k: round(v, 4) for k, v in sorted(by_provider.items())},
            "by_job": {
                k: {"cost_usd": round(v["cost_usd"], 4), "last_cum_cost_usd": round(v["last_cum_cost_usd"], 4)}
                for k, v in sorted(by_job.items())
            },
        }
    except OSError as exc:
        return {"error": str(exc).splitlines()[0]}


def _collect_flight_strip(dispatch_path: Path) -> list[dict[str, Any]] | dict[str, Any]:
    """Extract IN_PROGRESS, WAITING_AUTO, and READY rows from SPRINT_DISPATCH.md."""
    if is_env_path(dispatch_path):
        return {"error": "refusing env path"}
    try:
        text = dispatch_path.read_text(encoding="utf-8")
        rows = parse_flight_strip_markdown(text)
        active = {"IN_PROGRESS", "WAITING_AUTO", "READY"}
        return [r for r in rows if "parse_error" in r or r.get("status") in active]
    except (OSError, ValueError) as exc:
        return {"error": str(exc).splitlines()[0]}


def _format_markdown(summary: Mapping[str, Any]) -> str:
    """Format compact Markdown summary of status sections."""
    git_sec = summary["git"]
    lines = ["## exp_align Status"]
    if "error" in git_sec:
        lines.append(f"- **Git:** error: {git_sec['error']}")
    else:
        lines.append(f"- **Git:** `{git_sec['branch']}` @ `{git_sec['head']}` (dirty: {git_sec['dirty_count']})")
    art = summary["artifacts"]
    if "error" in art:
        lines.append(f"- **Artifacts:** error: {art['error']}")
    else:
        lines.append(
            f"- **Artifacts:** {len(art['jsonl_lines'])} jsonl files, "
            f"{art['score_shards_done']} score shards, eval adapters={art['eval_shards']}"
        )
    hbs = summary["heartbeats"]
    if isinstance(hbs, list):
        lines.append(f"- **Heartbeats:** {len(hbs)} active/recent")
    spend = summary["spend"]
    if "by_provider" in spend:
        lines.append(f"- **Spend:** {spend['by_provider']}")
    fs = summary["flight_strip"]
    if isinstance(fs, list):
        ids = [r.get("id", "?") for r in fs]
        lines.append(f"- **Flight Strip (READY/ACTIVE):** {', '.join(ids) if ids else 'none'}")
    return "\n".join(lines) + "\n"


def self_test() -> dict[str, Any]:
    """Run status.py offline self-tests across normal, missing-dispatch, and artifact cases."""
    _ = AggregatedEvalReport
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        hb_dir = root / "runs" / "job-a-01"
        hb_dir.mkdir(parents=True, exist_ok=True)
        (hb_dir / "heartbeat.json").write_text(
            json.dumps(
                {
                    "job_id": "job-a-01",
                    "provider": "local_pid",
                    "status": "running",
                    "updated_at_epoch": time.time(),
                    "progress_count": 3,
                    "progress_unit": "ticks",
                    "note": "phase=train work=1/4 unit=steps msg=ok",
                }
            ),
            encoding="utf-8",
        )
        (root / "sft.jsonl").write_text("{}\n{}\n", encoding="utf-8")
        (root / "spend_log.jsonl").write_text(
            json.dumps(
                SpendLogRecord(
                    ts_epoch=time.time(),
                    job_id="job-a-01",
                    provider="mistral",
                    model="mistral-small",
                    kind="api",
                    tokens_in=10,
                    tokens_out=5,
                    cost_usd=0.05,
                    cum_cost_usd=0.05,
                    estimated=True,
                ).to_dict()
            )
            + "\n",
            encoding="utf-8",
        )
        art = _collect_artifacts([root])
        assert art["jsonl_lines"]
        hbs = _collect_heartbeats([root], [])
        assert isinstance(hbs, list) and len(hbs) >= 1
        sp = _collect_spend([root])
        assert sp["by_provider"]["mistral"] == 0.05
        missing_fs = _collect_flight_strip(root / "missing.md")
        assert isinstance(missing_fs, dict) and "error" in missing_fs
    return {"tool": "status", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for status.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Read-only exp_align context packer.")
    parser.add_argument("--json", action="store_true", help="Emit only the final JSON line.")
    parser.add_argument(
        "--dispatch",
        type=Path,
        default=_WORKSPACE_ROOT / "Instructions" / "SPRINT_DISPATCH.md",
        help="Path to SPRINT_DISPATCH.md.",
    )
    parser.add_argument("--artifacts-root", type=Path, action="append", default=[], help="Artifact root(s) to scan.")
    parser.add_argument("--heartbeat", action="append", default=[], help="Extra heartbeat file path or glob.")
    parser.add_argument("--no-cloud", action="store_true", help="Skip hf and modal CLI checks.")
    parser.add_argument("--cloud-timeout-sec", type=float, default=15.0, help="Cloud CLI timeout seconds.")
    args = parser.parse_args(list(argv))

    roots: list[Path] = list(args.artifacts_root)
    if not roots:
        for default_root in (_WORKSPACE_ROOT / "data_artifacts", Path("/outputs")):
            if default_root.exists():
                roots.append(default_root)

    for p in [*roots, args.dispatch, *(Path(pat) for pat in args.heartbeat)]:
        if is_env_path(p):
            sys.stderr.write(f"Refusing to read env path: {p.name}\n")
            return 2

    payload: dict[str, Any] = {
        "tool": "status",
        "ok": True,
        "exit_code": 0,
        "job_id": None,
        "wall_sec": 0.0,
        "git": _collect_git(),
        "cloud": _collect_cloud(no_cloud=bool(args.no_cloud), timeout_sec=float(args.cloud_timeout_sec)),
        "artifacts": _collect_artifacts(roots),
        "heartbeats": _collect_heartbeats(roots, args.heartbeat),
        "spend": _collect_spend(roots),
        "flight_strip": _collect_flight_strip(args.dispatch),
    }
    payload["wall_sec"] = round(time.monotonic() - t0, 4)
    if not args.json:
        sys.stdout.write(_format_markdown(payload))
    emit_final_json(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
