"""Out-of-process spend/token watchdog with checkpointed failover for uncapped providers."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.schemas import (  # noqa: E402
    PROVIDER_BUDGET_DEFAULTS_USD,
    PROVIDER_CREDIT_LIMITS_USD,
    atomic_write_json,
    emit_final_json,
)


def summarize_provider_usage(
    spend_log: Path,
    provider: str,
    heartbeat: Path | None = None,
) -> tuple[float, int]:
    """Sum cumulative spend USD and total tokens for a provider from spend_log.jsonl and optional heartbeat."""
    total_spend = 0.0
    total_tokens = 0
    saw_other_provider = False

    if spend_log.exists():
        for raw_line in spend_log.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rec_provider = str(rec.get("provider") or "").strip()
            if rec_provider and rec_provider != provider:
                saw_other_provider = True
                continue
            if rec_provider == provider:
                total_spend += float(rec.get("cost_usd") or 0.0)
                total_tokens += int(rec.get("tokens_in") or 0) + int(rec.get("tokens_out") or 0)

    if heartbeat is not None and heartbeat.exists():
        try:
            hb_obj = json.loads(heartbeat.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            hb_obj = None
        if isinstance(hb_obj, dict):
            by_prov = hb_obj.get("spend_by_provider")
            if isinstance(by_prov, dict) and provider in by_prov:
                total_spend = max(total_spend, float(by_prov[provider]))
            elif hb_obj.get("spend_usd") is not None:
                hb_prov = hb_obj.get("provider")
                api_prov = hb_obj.get("api_provider")
                if hb_prov == provider or (not saw_other_provider and api_prov in {None, provider}):
                    total_spend = max(total_spend, float(hb_obj["spend_usd"]))

    return total_spend, total_tokens


def find_latest_checkpoint(checkpoint_dir: Path | None) -> str | None:
    """Return newest complete checkpoint-* dir (with trainer_state.json) or raw_episodes.jsonl."""
    if checkpoint_dir is None or not checkpoint_dir.exists():
        return None
    best: tuple[int, float, Path] | None = None
    for entry in checkpoint_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
            continue
        state_file = entry / "trainer_state.json"
        if not state_file.is_file():
            continue
        suffix = entry.name.split("checkpoint-", 1)[1]
        step_num = int(suffix) if suffix.isdigit() else 0
        cand = (step_num, state_file.stat().st_mtime, entry)
        if best is None or cand > best:
            best = cand
    if best is not None:
        return str(best[2])
    raw_ep = checkpoint_dir / "raw_episodes.jsonl"
    if raw_ep.is_file():
        return str(raw_ep)
    return None


def build_cancel_command(target_kind: str, target_id: str) -> list[str]:
    """Build cancellation CLI command for cloud providers."""
    if target_kind == "modal":
        return ["modal", "app", "stop", "-y", target_id]
    if target_kind == "hf_jobs":
        return ["hf", "jobs", "cancel", target_id]
    raise ValueError(f"No remote cancel command defined for target_kind={target_kind!r}")


def _is_pid_alive(pid: int) -> bool:
    """Return True if a local PID is still running, reaping zombie direct children if applicable."""
    try:
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def terminate_target(target_kind: str, target_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Terminate a local PID (SIGTERM->SIGKILL) or remote Modal/HF Jobs run."""
    if target_kind == "none" or not target_id.strip():
        return {"terminated": False, "kind": target_kind, "target_id": target_id, "method": "none"}

    if target_kind in {"modal", "hf_jobs"}:
        cmd = build_cancel_command(target_kind, target_id)
        if dry_run:
            return {"terminated": False, "dry_run": True, "kind": target_kind, "target_id": target_id, "command": cmd}
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        return {
            "terminated": proc.returncode == 0,
            "kind": target_kind,
            "target_id": target_id,
            "command": cmd,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-300:],
        }

    if target_kind != "local_pid":
        raise ValueError(f"Unsupported target_kind {target_kind!r}")

    pid = int(target_id)
    if dry_run:
        return {
            "terminated": False,
            "dry_run": True,
            "kind": target_kind,
            "target_id": pid,
            "command": ["kill", "-TERM", str(pid)],
        }

    if not _is_pid_alive(pid):
        return {"terminated": False, "kind": target_kind, "target_id": pid, "already_exited": True}

    sig_used = "SIGTERM"
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return {"terminated": False, "kind": target_kind, "target_id": pid, "already_exited": True}

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return {"terminated": True, "kind": target_kind, "target_id": pid, "signal": sig_used}
        time.sleep(0.05)

    try:
        os.kill(pid, signal.SIGKILL)
        sig_used = "SIGKILL"
    except ProcessLookupError:
        return {"terminated": True, "kind": target_kind, "target_id": pid, "signal": sig_used}

    for _ in range(20):
        if not _is_pid_alive(pid):
            break
        time.sleep(0.05)

    return {"terminated": not _is_pid_alive(pid), "kind": target_kind, "target_id": pid, "signal": sig_used}


def watch_spend(
    *,
    provider: str,
    spend_log: Path,
    max_spend_usd: float,
    max_tokens: int | None = None,
    heartbeat: Path | None = None,
    checkpoint_dir: Path | None = None,
    target_kind: str = "local_pid",
    target_id: str = "",
    poll_sec: float = 5.0,
    event_out: Path | None = None,
    failover_cmd: str | None = None,
    run_failover: bool = False,
    once: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Monitor cumulative provider spend/tokens and trigger termination + checkpoint failover on breach."""
    t0 = time.monotonic()
    resolved_event_out = event_out or (spend_log.parent / "spend_watchdog_event.json")

    while True:
        observed_spend, observed_tokens = summarize_provider_usage(spend_log, provider, heartbeat=heartbeat)
        reason: str | None = None
        if observed_spend >= max_spend_usd - 1e-12:
            reason = "spend_cap"
        elif max_tokens is not None and observed_tokens >= max_tokens:
            reason = "token_cap"

        if reason is not None:
            latest_ckpt = find_latest_checkpoint(checkpoint_dir)
            term = terminate_target(target_kind, target_id, dry_run=dry_run)
            rendered_failover = (
                failover_cmd.replace("{latest_checkpoint}", latest_ckpt or "")
                if failover_cmd is not None
                else None
            )
            failover_result: dict[str, Any] | None = None
            if run_failover and rendered_failover and not dry_run:
                proc = subprocess.run(shlex.split(rendered_failover), check=False, capture_output=True, text=True)
                failover_result = {"returncode": proc.returncode, "cmd": rendered_failover}
            event: dict[str, Any] = {
                "tool": "spend_watchdog",
                "ok": True,
                "exit_code": 10,
                "triggered": True,
                "reason": reason,
                "provider": provider,
                "provider_ceiling_usd": PROVIDER_CREDIT_LIMITS_USD.get(provider),
                "observed_spend_usd": round(observed_spend, 6),
                "max_spend_usd": float(max_spend_usd),
                "observed_tokens": observed_tokens,
                "max_tokens": max_tokens,
                "latest_checkpoint": latest_ckpt,
                "termination": term,
                "failover_cmd": rendered_failover,
                "failover_result": failover_result,
                "event_path": str(resolved_event_out),
                "wall_sec": round(time.monotonic() - t0, 4),
            }
            atomic_write_json(resolved_event_out, event)
            return event

        if once:
            return {
                "tool": "spend_watchdog",
                "ok": True,
                "exit_code": 0,
                "triggered": False,
                "reason": None,
                "provider": provider,
                "observed_spend_usd": round(observed_spend, 6),
                "max_spend_usd": float(max_spend_usd),
                "observed_tokens": observed_tokens,
                "max_tokens": max_tokens,
                "wall_sec": round(time.monotonic() - t0, 4),
            }

        if target_kind == "local_pid" and target_id.strip():
            if not _is_pid_alive(int(target_id)):
                return {
                    "tool": "spend_watchdog",
                    "ok": True,
                    "exit_code": 0,
                    "triggered": False,
                    "reason": "target_exited",
                    "provider": provider,
                    "observed_spend_usd": round(observed_spend, 6),
                    "max_spend_usd": float(max_spend_usd),
                    "observed_tokens": observed_tokens,
                    "max_tokens": max_tokens,
                    "wall_sec": round(time.monotonic() - t0, 4),
                }

        time.sleep(max(0.02, poll_sec))


def self_test() -> dict[str, Any]:
    """Run deterministic offline watchdog verification including real PID termination."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        spend_log = tmp / "spend_log.jsonl"
        ckpt_dir = tmp / "run_ckpts"
        ckpt_100 = ckpt_dir / "checkpoint-100"
        ckpt_100.mkdir(parents=True)
        (ckpt_100 / "trainer_state.json").write_text('{"global_step": 100}\n', encoding="utf-8")

        # 1. Mixed provider log: mistral spend must NOT count toward nebius limit
        rows = [
            {"provider": "mistral", "cost_usd": 80.0, "tokens_in": 10_000, "tokens_out": 2_000},
            {"provider": "nebius", "cost_usd": 45.0, "tokens_in": 5_000, "tokens_out": 1_000},
            {"provider": "nebius", "cost_usd": 49.0, "tokens_in": 4_000, "tokens_out": 1_000},
        ]
        spend_log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        obs_spend, obs_tok = summarize_provider_usage(spend_log, "nebius")
        assert abs(obs_spend - 94.0) < 1e-9 and obs_tok == 11_000

        under_cap = watch_spend(
            provider="nebius",
            spend_log=spend_log,
            max_spend_usd=PROVIDER_BUDGET_DEFAULTS_USD["nebius"],
            once=True,
        )
        assert under_cap["exit_code"] == 0 and under_cap["triggered"] is False

        # 2. Token cap cutoff below USD cap
        tok_hit = watch_spend(
            provider="nebius",
            spend_log=spend_log,
            max_spend_usd=95.0,
            max_tokens=11_000,
            target_kind="none",
            once=True,
        )
        assert tok_hit["exit_code"] == 10 and tok_hit["reason"] == "token_cap"

        # 3. Real PID termination on Nebius USD cap + latest checkpoint substitution
        with spend_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"provider": "nebius", "cost_usd": 1.5, "tokens_in": 200, "tokens_out": 50}) + "\n")

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            ev_path = tmp / "nebius_cut.json"
            res = watch_spend(
                provider="nebius",
                spend_log=spend_log,
                max_spend_usd=95.0,
                checkpoint_dir=ckpt_dir,
                target_kind="local_pid",
                target_id=str(proc.pid),
                poll_sec=0.05,
                event_out=ev_path,
                failover_cmd="halo launch sft cfg.yaml --resume_from_checkpoint={latest_checkpoint}",
            )
            assert res["exit_code"] == 10 and res["reason"] == "spend_cap"
            assert res["termination"]["terminated"] is True
            assert res["latest_checkpoint"] == str(ckpt_100)
            assert str(ckpt_100) in str(res["failover_cmd"])
            assert ev_path.is_file()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)

        # 4. Cloud cancel commands
        assert build_cancel_command("modal", "ap-123") == ["modal", "app", "stop", "-y", "ap-123"]
        assert build_cancel_command("hf_jobs", "job-456") == ["hf", "jobs", "cancel", "job-456"]

    return {"tool": "spend_watchdog", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for spend_watchdog.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Out-of-process spend/token watchdog with checkpoint failover.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    wt = sub.add_parser("watch")
    wt.add_argument("--provider", default="nebius")
    wt.add_argument("--max-spend-usd", type=float, default=None)
    wt.add_argument("--max-tokens", type=int, default=None)
    wt.add_argument("--spend-log", type=Path, required=True)
    wt.add_argument("--heartbeat", type=Path, default=None)
    wt.add_argument("--checkpoint-dir", type=Path, default=None)
    wt.add_argument("--target-kind", choices=("local_pid", "modal", "hf_jobs", "none"), default="local_pid")
    wt.add_argument("--target-id", default="")
    wt.add_argument("--poll-sec", type=float, default=5.0)
    wt.add_argument("--event-out", type=Path, default=None)
    wt.add_argument("--failover-cmd", default=None)
    wt.add_argument("--run-failover", action="store_true")
    wt.add_argument("--once", action="store_true")
    wt.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(list(argv))
    cap = (
        float(args.max_spend_usd)
        if args.max_spend_usd is not None
        else float(PROVIDER_BUDGET_DEFAULTS_USD.get(args.provider, 95.0))
    )
    res = watch_spend(
        provider=args.provider,
        spend_log=args.spend_log,
        max_spend_usd=cap,
        max_tokens=args.max_tokens,
        heartbeat=args.heartbeat,
        checkpoint_dir=args.checkpoint_dir,
        target_kind=args.target_kind,
        target_id=args.target_id,
        poll_sec=args.poll_sec,
        event_out=args.event_out,
        failover_cmd=args.failover_cmd,
        run_failover=args.run_failover,
        once=args.once,
        dry_run=args.dry_run,
    )
    emit_final_json(res)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
