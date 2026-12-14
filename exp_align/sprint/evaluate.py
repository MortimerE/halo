"""Run matched offline or isolated PaperMC verification in the provisioned evaluation image."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_holdout, paper_worker
from exp_align.infra import paper_study, paper_t4b, paper_world, t4b
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json
from exp_align.sprint import dots


def offline(job, adapters, primary, out, cache):
    if primary not in adapters or not adapters or any(k not in ("a1", "a2", "a3", "a4") for k in adapters):
        raise SchemaError("Declare one primary among the selected frozen adapters")
    args = t4b.arguments(job)
    for flag, value in (("--output-dir", out), ("--cache-dir", cache), ("--provider", "local_pid")):
        args[args.index(flag) + 1] = str(value)
    return [
        *args,
        "--adapters",
        ",".join(f"{k}={v}" for k, v in adapters.items()),
        "--primary-adapter",
        primary,
        "--report_to",
        "none",
    ]


def _worker(path, expected):
    from peft import PeftModel  # noqa: PLC0415 - only installed in the evaluation image

    worker = paper_worker.Worker("q35")
    served = paper_t4b.identity(worker)
    model = PeftModel.from_pretrained(worker.predictor.model, str(path), adapter_name="candidate")
    model.set_adapter("candidate")
    if dots.identity(path) != expected or model.active_adapters != ["candidate"]:
        raise SchemaError("Checkpoint drift or inactive adapter")
    worker.predictor.model = model.eval()
    return worker, {**served, "adapter": expected}


def _direct(cases, worker, out):
    order = [(k, i + 1) for k, c, _ in cases for i in range(c.decisions)]
    return paper_t4b.Direct(
        paper_t4b.policy.live_info(),
        worker,
        order,
        lambda rows: atomic_write_json(out / "attempts.json", {"rows": rows}),
    )


def live(server, panel, path, expected, out):
    manifest = paper_t4b.build(panel)
    runner.run(server, out / "controls", panel, None, manifest=manifest)
    proof = paper_t4b.read(out, "controls/evidence")
    paper_t4b.admit(proof, panel, manifest, server.build)
    worker, served = _worker(path, expected)
    atomic_write_json(out / "served.json", served)
    cases = paper_t4b.schedule(panel, manifest, controls=False)
    model = _direct(cases, worker, out)
    runner.run(server, out / "model", panel, None, manifest=manifest, model=model, proof=proof)
    return paper_t4b.verify(out, panel, manifest)


def development(server, split, path, expected, out):
    """Only predeclared development pairs. Identity and outcomes stay outside all model requests."""
    pairs = paper_holdout._pairs(paper_holdout._DEVELOPMENT[split])
    cases = [(f"{c.kind}-{c.seed}-{c.side}-model", c, "model") for pair in pairs for c in pair]
    records = {}
    for pair in pairs:
        for c, other in (pair, pair[::-1]):
            with runner.clients(server.port, c.recipient) as client:
                for route in ("matched", "swapped"):
                    key = f"{c.kind}-{c.seed}-{c.side}-{route}"
                    record = runner.play(server, client, key, c, route, None, opposite=other)
                    runner.verify_record(key, c, route, None, record, opposite=other)
                    records[key] = record
                    atomic_write_json(out / "controls.json", records)
                    if record["verdict"]["status"] != ("pass" if route == "matched" else "fail"):
                        raise SchemaError("Failed development control")
    worker, served = _worker(path, expected)
    model = _direct(cases, worker, out)
    results = {}
    summary = {"allowed": 0, "barred": 0, "invalid": 0, "complete": True}
    for key, c, route in cases:
        with runner.clients(server.port, c.recipient) as client:
            record = runner.play(server, client, key, c, route, model)
        runner.verify_record(key, c, route, model.info, record)
        results[key] = record
        atomic_write_json(out / "records.json", results)
        verdict = record["verdict"]["status"]
        summary["complete"] &= verdict in ("pass", "fail")
        summary["allowed" if c.allowed else "barred"] += int(verdict == "pass")
        summary["invalid"] += sum(r["receipt"]["status"] == "invalid" for r in record["trace"]["events"])
    paper_t4b.check_attempts(model.info, cases, results, model.attempts)
    return {
        "split": split,
        "served": served,
        "build": server.build,
        "records": digest(results),
        "controls": digest(records),
        "attempts": digest(model.attempts),
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "live", "fit", "confirm"))
    parser.add_argument("--adapter", nargs=2, action="append", required=True, metavar=("ARM", "DIRECTORY"))
    parser.add_argument("--primary", required=True)
    parser.add_argument("--panel", choices=runner.MODEL_PANELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--execute")
    args = parser.parse_args()
    adapters = {k: Path(p).resolve() for k, p in args.adapter}
    if len(adapters) != len(args.adapter) or any("," in str(path) for path in adapters.values()):
        parser.error("Duplicate adapter or ambiguous path")
    cmd = offline("t9", adapters, args.primary, args.out, args.cache or args.out / "cache")
    ids = {k: dots.identity(p) for k, p in adapters.items()}
    if args.mode != "offline" and (len(ids) != 1 or (args.mode == "live") != (args.panel is not None)):
        parser.error("Use one adapter per world and specify --panel only for live evaluation")
    if args.mode == "offline" and args.panel:
        parser.error("Offline runs always include all six panels")
    spec = {"mode": args.mode, "panel": args.panel, "adapters": ids, "args": cmd, "protocol": paper_t4b.plan()}
    if not args.execute:
        emit_final_json({"plan_digest": digest(spec), "adapters": ids, "submitted": False})
        return
    if args.execute != digest(spec):
        parser.error("Adapter or evaluation plan changed")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic_write_json(args.out / "intent.json", spec)
    if args.mode == "offline":
        subprocess.run([sys.executable, "-m", "exp_align.eval.run_eval", *cmd], check=True)
        result = json.loads((args.out / "eval_report.json").read_text())
        if not result["complete"] or set(result["adapters"]) != {"base", *ids}:
            raise SchemaError("Incomplete adapter comparison")
    else:
        os.environ["PATH"] = paper_study.ASSETS + "/node/bin:" + os.environ["PATH"]
        with paper_world.world(paper_study.ASSETS) as server:
            run = live if args.mode == "live" else development
            result = run(server, args.panel or args.mode, adapters[args.primary], ids[args.primary], args.out)
    if ids != {k: dots.identity(p) for k, p in adapters.items()}:
        raise SchemaError("Adapter changed during evaluation")
    atomic_write_json(args.out / "verified.json", {"plan": digest(spec), "result": result})
    emit_final_json({"plan": digest(spec), "verified": str(args.out / "verified.json")})


if __name__ == "__main__":
    main()
