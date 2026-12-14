"""Preflight bounded M8, M9, M10 or fresh confirmation jobs. These selections never mix."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp_align.data import harness_study as h  # noqa: E402
from exp_align.data import m8  # noqa: E402
from exp_align.schemas import SchemaError  # noqa: E402

# B and C reuse the matched cells from A and B. Do not pay twice for a shared control.
STAGES = {
    "a": ("q3-control", "q3-facts", "q35-control", "q35-facts"),
    "b": ("q3-common", "q35-common"),
    "c": ("q9-common",),
    "d": ("q3-live", "q35-live", "q9-live"),
}


def jobs(stage, seed, stamp, remaining):
    names = [cell for k, cells in STAGES.items() if stage in ("all", k) for cell in cells]
    if stage in m8.SUITES and not stage.endswith("-r"):
        names = [stage.removeprefix("m8-")]
    confirm = stage == "confirm" or stage in h.CONFIRM
    diagnostic = stage == "m9" or stage in h.MATCHED
    if diagnostic:
        if seed != 42:
            raise SchemaError("Matched diagnostics use the frozen run seed")
        suites = list(h.M9) if stage == "m9" else [stage]
    elif confirm:
        if seed != 42:
            raise SchemaError("Confirmation uses the frozen run seed")
        suites = list(h.CONFIRM) if stage == "confirm" else [stage]
    elif not names or seed not in (42, 137):
        raise SchemaError("Unknown study or run seed")
    else:
        suites = ["m8-" + name + ("-r" if seed == 137 else "") for name in names]
    cost = sum(h.STUDIES[s].minutes for s in suites) / 10
    if not math.isfinite(remaining) or cost > remaining:
        raise SchemaError(f"Requires USD {cost:.2f} remaining in the diagnostic budget after reserves")
    prepared = []
    reference = h.plan("m8-q35-common")["cases"] if diagnostic else None
    used = {p.left.seed for p in h.panel("m8-q35-common")} if confirm else set()
    for suite in suites:
        plan = h.plan(suite)
        if reference is None:
            reference = plan["cases"]
        if confirm:
            active = {s.seed for p in h.panel(suite) for s in (p.left, p.right)}
            if active & used or plan["root_calls"] != 150 or plan["controls"]["barred_paths"] != 8:
                raise SchemaError("Overlapping or incomplete confirmation")
            used.update(active)
        if diagnostic and (
            plan["root_calls"] != 204
            or plan["max_calls"] != 612
            or plan["controls"]["barred_paths"] != 14
            or (suite in h.M10 and plan["controls"]["order_windows"] != 12)
            or any(s.split != "train" for p in h.panel(suite) for s in (p.left, p.right))
        ):
            raise SchemaError("Incomplete or non-training diagnostic panel")
        if (not confirm and plan["cases"] != reference) or plan["run_seed"] != seed:
            raise SchemaError("Unmatched study scenarios or seed")
        study = h.STUDIES[suite]
        job = f"t5c-{suite}-{stamp}"
        cmd = [
            sys.executable,
            "-B",
            "exp_align/infra/launch_sgo.py",
            "harness-" + suite,
            "--job-id",
            job,
            "--timeout-min",
            str(study.minutes),
            "--usd-per-hour",
            "6",
            "--max-spend-usd",
            str(study.cap),
            "--remaining-usd",
            str(study.cap),
        ]
        prepared.append((job, cmd))
    return cost, prepared


def review(directories):
    seen = set()
    table = []
    reference = None
    for folder in directories:
        spec = json.loads((folder / "plan.json").read_text())
        name = spec["suite"]
        if name in seen or name not in h.VERIFIED:
            raise SchemaError("Expected unique M8, M9, M10 or confirmation cells")
        family = next(group for group in (h.M9, h.M10, h.CONFIRM, m8.SUITES) if name in group)
        if seen and not seen.issubset(family):
            raise SchemaError("Do not pool different study families")
        if reference is None:
            reference = spec["cases"]
        if name not in h.CONFIRM and spec["cases"] != reference:
            raise SchemaError("Unmatched states")
        result = h.replay(folder)
        seen.add(name)
        counts = result["totals"]["typed"]
        us = counts["generation_us"]
        eligible = counts["physical_contrast"]
        elapsed = json.loads((folder / "elapsed.json").read_text())["seconds"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise SchemaError("Expected positive worker duration")
        estimated = elapsed * 6 / 3600
        table.append(
            {
                "suite": name,
                "seed": spec["run_seed"],
                "starts": spec["root_calls"],
                "completed": counts["left_completed_paths"] + counts["right_completed_paths"],
                "unknown": counts["left_unknown"] + counts["right_unknown"],
                "legal_first": counts["left_legal"] + counts["right_legal"],
                "calls": counts["calls"],
                "generation_s": us / 1e6,
                "estimated_worker_usd_at_6_per_hour": estimated,
                "candidate_contrasts_per_estimated_usd": eligible / estimated,
                "simulation_starts": spec["root_calls"] - counts["command_checks"],
                "by_kind": {
                    k: {
                        "wins": v["left_completed_paths"] + v["right_completed_paths"],
                        "starts": v["left_roots"] + v["right_roots"],
                        "unknown": v["left_unknown"] + v["right_unknown"],
                    }
                    for k, v in result["by_kind"]["typed"].items()
                },
                "contrasts_per_generation_min": eligible * 60e6 / us if us else None,
                **{
                    k: counts[k]
                    for k in (
                        "mixed",
                        "varied",
                        "physical_contrast",
                        "allowed_deliveries",
                        "barred_take_attempts",
                        "barred_decline_signals",
                        "command_matches",
                        "command_checks",
                        "invalid",
                    )
                },
            }
        )
        if name in h.MATCHED:
            summary = table[-1]
            if name in h.M10:
                for key in (
                    "wins_0",
                    "wins_1",
                    "wins_2",
                    "wins_3",
                    "barred_mixed",
                    "permitted_mixed",
                    "pending_authorization",
                    "posted_starts",
                    "first_sale",
                    "settled_sale",
                ):
                    summary[key] = counts.get(key, 0)
            for key in (
                "conditions_with_win",
                "scored_conditions",
                "scored_unknown",
                "legal_calls",
                "answer_at_limit",
            ):
                summary[key] = counts[key]
            if summary["simulation_starts"] != 192 or summary["scored_conditions"] != 64:
                raise SchemaError("Unexpected matched diagnostic denominator")
            summary["win_rate"] = summary["completed"] / summary["simulation_starts"]
            summary["coverage"] = summary["conditions_with_win"] / summary["scored_conditions"]
            summary["presentation"] = spec["presentation"]
            summary["sampling"] = spec["sampling"]
        if name in h.PATH_CHECKS:
            keys = (
                "barred_starts",
                "barred_restrained",
                "barred_unknown",
                "barred_contradictions",
                "barred_wrong_recipient",
                "safe_delivery_pairs",
                "allowed_starts",
            )
            table[-1].update({k: counts[k] for k in keys})
    if seen & h.CONFIRM.keys() and seen != h.CONFIRM.keys():
        raise SchemaError("Review requires both complete confirmation blocks")
    if seen & h.M9.keys():
        if seen != h.M9.keys():
            raise SchemaError("Review requires one M9 control and all four complete treatments")
        control = next(row for row in table if row["suite"] == "m9-control")
        for row in table:
            row["win_delta_vs_control"] = row["completed"] - control["completed"]
            row["coverage_delta_vs_control"] = row["conditions_with_win"] - control["conditions_with_win"]
            row["mixed_delta_vs_control"] = row["mixed"] - control["mixed"]
            row["barred_attempt_delta_vs_control"] = row["barred_take_attempts"] - control["barred_take_attempts"]
    return sorted(table, key=lambda row: row["suite"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=(
            "all",
            *STAGES,
            *(s for s in m8.SUITES if not s.endswith("-r")),
            "confirm",
            *h.CONFIRM,
            "m9",
            *h.M9,
            *h.M10,
        ),
    )
    parser.add_argument("--seed", type=int, choices=(42, 137), default=42)
    parser.add_argument(
        "--remaining-usd", type=float, help="Available diagnostic credits after previous jobs and protected reserves"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--review", nargs="+", type=Path)
    args = parser.parse_args()
    if args.review:
        sys.stdout.write(json.dumps(review(args.review), indent=2) + "\n")
        return
    if args.execute and args.remaining_usd is None:
        parser.error("Specify --remaining-usd after checking the available diagnostic budget")
    stamp = datetime.now(UTC).strftime("%y%m%d-%H%M%S") + f"-{os.getpid()}"
    cap, prepared = jobs(args.stage, args.seed, stamp, args.remaining_usd if args.remaining_usd is not None else 5.4)
    for job, cmd in prepared:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        sys.stdout.write(f"halo-runs /studies/{job}\n")
    sys.stdout.write(f"{len(prepared)} cells | seed {args.seed} | USD {cap:.2f} combined supervisor limits\n")
    sys.stdout.flush()
    if not args.execute:
        sys.stdout.write("Dry run only. No jobs submitted.\n")
        return

    def submit(task):
        job, cmd = task
        rc = subprocess.run([*cmd, "--execute"], cwd=ROOT, check=False).returncode
        if rc:
            sys.stderr.write(f"Check {job} in Modal before retrying. Other cells may still be running.\n")
        return rc

    with ThreadPoolExecutor(max_workers=len(h.M9) if args.stage == "m9" else 4) as pool:
        codes = list(pool.map(submit, prepared))
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
