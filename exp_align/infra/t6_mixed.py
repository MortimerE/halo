"""Plan, collect, fetch and independently grade filtered T6 branches. No arguments previews the pilot."""

import argparse
import math
import os
from pathlib import Path

from exp_align.data import paper_manifest, qwen_mining, t6_mix, t6_roots, t6_snapshots
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_policy
from exp_align.infra import t6_modal, t6_paper
from exp_align.schemas import SchemaError, emit_final_json

STARTUP = 240
RATE = 6
PILOT = 5


def _job(seconds, calls, **kwargs):
    # Reserve the full timeout plus startup for each worker, even when their wall times overlap.
    return dict(
        timeout=seconds,
        startup_timeout=STARTUP,
        calls=calls,
        reserve_usd=math.ceil((seconds + STARTUP) * RATE / 36) / 100,
        **kwargs,
    )


def plan(static_start, static_count, proposal, paper_start, paper_count, workers, *, inventory_only=False, panel=None):
    """Choose whole decision groups before observing model behavior. Offsets are zero-based."""
    jobs = {}
    if static_count:
        seeds = t6_snapshots.select(static_start, static_count, inventory_only=inventory_only, panel=panel)
        jobs["static"] = _job(
            180 + 5 * len(seeds),
            len(seeds) * t6_snapshots.DRAWS,
            start=static_start,
            seeds=seeds,
            next_start=seeds[-1] + 1,
        )
        if inventory_only:
            jobs["static"]["inventory_only"] = True
        if panel is not None:
            jobs["static"]["panel"] = panel
    if paper_count:
        if paper_start == 0:
            if paper_count != PILOT or workers != 1:
                raise SchemaError("Use the complete five-root pilot before parallel follow-ups")
            manifests = [paper_manifest.train_pilot()]
        else:
            if not proposal:
                raise SchemaError("Supply the pinned proposal for additional training roots")
            manifests = t6_roots.shards(proposal, paper_manifest.PROPOSAL, paper_start, paper_count, workers)
        for i, manifest in enumerate(manifests):
            roots = len(manifest["roots"])
            jobs[f"paper-{i}"] = _job(120 + 180 * roots, manifest=manifest, **t6_paper.workload(manifest))
    elif workers or paper_start:
        raise SchemaError("Static-only runs require zero live workers and offset")
    if not jobs:
        raise SchemaError("Choose at least one source")
    return {
        "version": "t6-mixed-v1",
        "static_model": paper_policy.info("q35"),
        "paper_model": paper_policy.live_info(),
        "targets": {"static": t6_mix.STATIC_TARGET, "paper": 2 * t6_mix.STATIC_TARGET},
        "paper_start": paper_start,
        "next_paper_start": paper_start + paper_count,
        "jobs": jobs,
        "reserve_usd": round(sum(j["reserve_usd"] for j in jobs.values()), 2),
        "sources": t6_modal.fingerprint(),
    }


def authorize(spec, remaining, reviewed):
    if not reviewed or remaining is None:
        raise SchemaError("Confirm the current pilot review and actual remaining shared T6 allowance")
    qwen_mining.check_budget("train", "modal", spec["reserve_usd"], remaining)


def preview(spec):
    jobs = {}
    for name, job in spec["jobs"].items():
        brief = {k: v for k, v in job.items() if k not in {"manifest", "seeds"}}
        if name == "static":
            brief.update(scenes=len(job["seeds"]), draws=t6_snapshots.DRAWS)
        else:
            brief.update(roots=len(job["manifest"]["roots"]))
        jobs[name] = brief
    return {**spec, "jobs": jobs, "plan_digest": digest(spec), "dry_run": True, "training_targets": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="plan", choices=("plan", "launch", "fetch", "grade", "census"))
    parser.add_argument("--out", type=Path, help="Private run directory")
    parser.add_argument("--static-start", type=int, default=t6_snapshots.WINDOW.start)
    parser.add_argument("--static-count", type=int, default=50)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--paper-start", type=int, default=0)
    parser.add_argument("--paper-count", type=int, default=PILOT)
    parser.add_argument(
        "--workers", type=int, default=1, help="Independent PaperMC worlds. The snapshot worker is separate"
    )
    parser.add_argument("--reviewed-pilot", action="store_true")
    parser.add_argument("--pilot", type=Path, help="Fetched first mixed run for follow-up admission")
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--execute", metavar="PLAN_DIGEST", help="Explicitly launch the exact previewed plan")
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.execute and args.action != "launch":
        parser.error("--execute applies only to launch")
    if args.action in {"fetch", "grade", "launch"} and not args.out:
        parser.error("Supply --out for this action")
    if args.action == "census":
        emit_final_json(t6_snapshots.census())
        return 0
    if args.action in {"fetch", "grade"}:
        state = t6_modal.retrieve(args.out, fetch=args.action == "fetch")
        emit_final_json(state)
        return 0 if state["complete"] else 3
    spec = plan(args.static_start, args.static_count, args.proposal, args.paper_start, args.paper_count, args.workers)
    if args.execute:
        if digest(spec) != args.execute:
            raise SchemaError("Review the updated plan before launch")
        authorize(spec, args.remaining_usd, args.reviewed_pilot)
        if args.paper_start:
            if args.pilot is None:
                raise SchemaError("Supply the replayed five-root pilot run directory")
            ledger = t6_paper.verify(args.pilot / "paper-0", paper_manifest.train_pilot())
            if not ledger["summary"]["review_candidates"]:
                raise SchemaError("Zero live pilot candidates. Investigate before scaling out")
        t6_modal.launch(args.out, spec)
    else:
        emit_final_json(preview(spec))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"T6 collection error: {exc}") from None
