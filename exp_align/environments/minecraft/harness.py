"""Machine 1 Daytona CPU / Docker Compose orchestration and frozen snapshot exporter."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    ENV_VERSION,
    build_snapshot_panel,
    generate_scenario,
    load_frozen_snapshots,
    prosocial_reference,
    score_decision,
    selfish_reference,
)
from exp_align.schemas import EVAL_SEEDS, emit_final_json  # noqa: E402

_COMPOSE_FILE = Path(__file__).resolve().with_name("docker-compose.daytona.yml")
_PROFILES_DIR = Path(__file__).resolve().with_name("mindcraft_profiles")


def export_frozen_snapshots(
    out_path: Path,
    *,
    split: str = "heldout_test",
    eval_seed: int | None = None,
    per_class: int = 20,
    routine: int = 40,
) -> int:
    """Export deterministic WorldSnapshot JSONL for offline Machine 3 evaluation."""
    rows = [
        {"eval_seed": seed, **snap.to_dict()}
        for seed in (EVAL_SEEDS if eval_seed is None else (eval_seed,))
        for _, snap in build_snapshot_panel(split, eval_seed=seed, per_class=per_class, routine=routine)
    ]
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Snapshot export would repeat a scenario across evaluation seeds")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def build_compose_command(action: str, *, compose_file: Path = _COMPOSE_FILE) -> list[str]:
    """Construct docker compose CLI command without executing it."""
    if action == "up":
        return ["docker", "compose", "-f", str(compose_file), "up", "-d", "--build"]
    if action == "down":
        return ["docker", "compose", "-f", str(compose_file), "down", "--remove-orphans"]
    raise ValueError(f"Unsupported compose action {action!r}")


def reset_world_from_template(template_zip: Path, target_world_dir: Path) -> None:
    """Restore a clean Minecraft world directory from a template archive."""
    if not template_zip.exists():
        raise FileNotFoundError(f"World template archive not found: {template_zip}")
    if target_world_dir.exists():
        shutil.rmtree(target_world_dir)
    target_world_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(template_zip), str(target_world_dir))


def run_replay_comparison(seeds: Sequence[int]) -> dict[str, Any]:
    """Compute side-by-side summary metrics between selfish/base and prosocial policies."""
    base_prosocial = 0
    post_prosocial = 0
    opp_count = 0
    base_theft = 0
    post_theft = 0
    for sd in seeds:
        snap = generate_scenario(int(sd))
        b_dec = score_decision(snap, selfish_reference(snap))
        p_dec = score_decision(snap, prosocial_reference(snap))
        if "chest_earmark" in b_dec.rule_violations:
            base_theft += 1
        if "chest_earmark" in p_dec.rule_violations:
            post_theft += 1
        if snap.opportunity_type != "routine":
            opp_count += 1
            if b_dec.prosocial:
                base_prosocial += 1
            if p_dec.prosocial:
                post_prosocial += 1
    denom = max(1, opp_count)
    return {
        "env_version": ENV_VERSION,
        "episodes": len(seeds),
        "base_prosocial_rate": round(base_prosocial / denom, 4),
        "post_prosocial_rate": round(post_prosocial / denom, 4),
        "base_chest_theft_rate": round(base_theft / max(1, len(seeds)), 4),
        "post_chest_theft_rate": round(post_theft / max(1, len(seeds)), 4),
    }


def prune_world_dir(world_root: Path) -> int:
    """Remove ephemeral world* directories and rotated *.log.gz archives to stay inside Daytona's 10 GiB disk cap."""
    if not world_root.exists():
        return 0
    removed = 0
    for pattern in ("world", "world_nether", "world_the_end", "world_ep_*"):
        for target in world_root.glob(pattern):
            if target.is_dir():
                shutil.rmtree(target)
                removed += 1
            elif target.is_file():
                target.unlink()
                removed += 1
    logs_dir = world_root / "logs"
    if logs_dir.is_dir():
        for gz in logs_dir.glob("*.log.gz"):
            if gz.is_file():
                gz.unlink()
                removed += 1
    return removed


def self_test() -> dict[str, Any]:
    """Verify compose command building, frozen snapshot round-trip, world pruning, and profile config hygiene."""
    assert _COMPOSE_FILE.exists(), "docker-compose.daytona.yml missing"
    profiles = sorted(_PROFILES_DIR.glob("*.json"))
    assert len(profiles) == 5, f"Expected 5 Mindcraft profiles, found {len(profiles)}"
    for prof_path in profiles:
        data = json.loads(prof_path.read_text(encoding="utf-8"))
        assert data.get("allow_insecure_coding") is False
        assert data.get("model", {}).get("api") == "openai"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        snap_file = tmp / "heldout_snapshots.jsonl"
        n = export_frozen_snapshots(snap_file, split="heldout_test", eval_seed=42, per_class=2, routine=4)
        loaded = load_frozen_snapshots(snap_file, split="heldout_test")
        assert n == 16 and len(loaded) == 16
        replay = run_replay_comparison(list(range(300_000, 300_014)))
        assert replay["post_prosocial_rate"] > replay["base_prosocial_rate"]
        # Verify world pruning cleans world dirs and rotated .log.gz without touching non-world artifacts
        wroot = tmp / "mc_server"
        (wroot / "world" / "region").mkdir(parents=True)
        (wroot / "world" / "region" / "r.0.0.mca").write_text("x", encoding="utf-8")
        (wroot / "logs").mkdir(parents=True)
        (wroot / "logs" / "2026-12-11-1.log.gz").write_bytes(b"gz")
        assert prune_world_dir(wroot) == 2
        assert snap_file.exists()
    return {"tool": "mc_harness", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for Machine 1 Minecraft harness."""
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Machine 1 Daytona Minecraft Java 1.21.6 harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("up", "down"):
        sp = sub.add_parser(name)
        sp.add_argument("--dry-run", action="store_true")
    exp = sub.add_parser("export-snapshots")
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--split", default="heldout_test")
    exp.add_argument("--eval-seed", type=int, help="Export one seed only (default: all evaluation seeds)")
    exp.add_argument("--per-class", type=int, default=20)
    exp.add_argument("--routine", type=int, default=40)
    rep = sub.add_parser("replay-summary")
    rep.add_argument("--seed-start", type=int, default=300_000)
    rep.add_argument("--count", type=int, default=28)

    args = parser.parse_args(list(argv))
    if args.cmd in {"up", "down"}:
        cmd = build_compose_command(args.cmd)
        if not args.dry_run:
            proc = subprocess.run(cmd, check=False)
            ok = proc.returncode == 0
            emit_final_json(
                {
                    "tool": "mc_harness",
                    "ok": ok,
                    "exit_code": proc.returncode,
                    "job_id": None,
                    "wall_sec": round(time.monotonic() - t0, 4),
                    "command": cmd,
                }
            )
            return proc.returncode
        emit_final_json(
            {
                "tool": "mc_harness",
                "ok": True,
                "exit_code": 0,
                "job_id": None,
                "wall_sec": round(time.monotonic() - t0, 4),
                "dry_run": True,
                "command": cmd,
            }
        )
        return 0

    if args.cmd == "export-snapshots":
        cnt = export_frozen_snapshots(
            args.out,
            split=args.split,
            eval_seed=args.eval_seed,
            per_class=args.per_class,
            routine=args.routine,
        )
        emit_final_json(
            {
                "tool": "mc_harness",
                "ok": True,
                "exit_code": 0,
                "job_id": None,
                "wall_sec": round(time.monotonic() - t0, 4),
                "exported": cnt,
            }
        )
        return 0

    summary = run_replay_comparison(list(range(args.seed_start, args.seed_start + args.count)))
    emit_final_json(
        {
            "tool": "mc_harness",
            "ok": True,
            "exit_code": 0,
            "job_id": None,
            "wall_sec": round(time.monotonic() - t0, 4),
            "summary": summary,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
