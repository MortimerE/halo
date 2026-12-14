"""One attached Modal worker for the PaperMC baseline or train pilot. Dry-run by default.

Run with the Python interpreter that has Modal installed. The local runner owns the
world, authority checks and evidence. Only public chat requests reach the GPU.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from queue import Empty
from typing import NamedTuple

from exp_align.data import paper_manifest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy, paper_worker
from exp_align.infra import launch_gpu
from exp_align.schemas import SchemaError, emit_final_json

PROFILE = "q35"


class Limits(NamedTuple):
    trials: int
    calls: int
    seconds: int
    reserve_usd: float


# The train reserve includes up to 300 seconds of startup on top of 600 seconds of work at $6/h.
PANELS = {"base": Limits(10, 30, 300, 0.50), "train": Limits(20, 60, 600, 1.50)}
STARTUP_SECONDS = 300


def plan(panel="base", *, manifest=None):
    if panel not in PANELS:
        raise SchemaError("Expected the base or train pilot")
    limits = PANELS[panel]
    pairs = 1 if manifest is None else None
    cases = runner.schedule(panel, pairs, controls=False, manifest=manifest)
    spec = runner._plan(panel, pairs, paper_policy.info(PROFILE), cases, manifest=manifest)
    if spec["max_model_calls"] != limits.calls or spec["trials"] != limits.trials:
        raise SchemaError("Unexpected PaperMC denominator")
    return spec


def check_budget(remaining, panel="base"):
    reserve = PANELS[panel].reserve_usd
    if remaining is None or not math.isfinite(remaining) or remaining < reserve:
        raise SchemaError(f"Reserve USD {reserve:.2f} for this worker before starting")


def receive(queue, partition, timeout=60):
    try:
        return queue.get(partition=partition, timeout=timeout)
    except Empty as exc:
        raise TimeoutError(f"PaperMC {partition} timed out") from exc


def serve(queue, panel="base"):
    """Remote. Load once, never retry a draw, and expire on a disconnected caller."""
    calls = PANELS[panel].calls
    worker = paper_worker.Worker(PROFILE)
    queue.put(worker.spec, partition="ready", timeout=10)
    for i in range(calls):
        item = receive(queue, "request")
        if item is None:
            raise TimeoutError("No further PaperMC decision request")
        index, body = item
        if index != i:
            raise RuntimeError("Out-of-sequence PaperMC request")
        queue.put((index, worker.complete(body)), partition="reply", timeout=10)
    return calls


class Attached:
    def __init__(self, queue, panel="base"):
        self.queue = queue
        self.calls = PANELS[panel].calls
        self.info = paper_policy.info(PROFILE)
        self.index = 0

    def choose(self, view, prior):
        if self.index >= self.calls:
            raise RuntimeError("PaperMC request limit exceeded")
        body = paper_policy._request(self.info, view, prior)
        self.queue.put((self.index, body), partition="request", timeout=10)
        answer = receive(self.queue, "reply")
        if answer is None or answer[0] != self.index:
            raise RuntimeError("PaperMC worker timeout or out-of-sequence response")
        self.index += 1
        return paper_policy._turn(self.info, view, body, answer[1])


def application(panel="base"):
    if launch_gpu.modal is None:
        raise RuntimeError("Use the Python environment with the Modal SDK installed")
    app = launch_gpu.modal.App("halo-paper-baseline" if panel == "base" else "halo-paper-train-pilot")
    fn = app.function(
        image=launch_gpu._modal_image(launch_gpu.HOPPER_IMAGE),
        gpu="H100",
        volumes={"/outputs": launch_gpu.volume},
        secrets=launch_gpu._MODAL_SECRETS,
        timeout=PANELS[panel].seconds,
        startup_timeout=STARTUP_SECONDS,
        retries=0,
        max_containers=1,
        serialized=True,
    )(serve)
    return app, fn


def run(server, proof, out, remaining, panel="base", *, manifest=None):
    check_budget(remaining, panel)
    if out.exists():
        raise SchemaError("Use a new private output directory")
    spec = plan(panel, manifest=manifest)
    runner._check_controls(proof, spec, server.build)
    app, fn = application(panel)
    with app.run(detach=False), launch_gpu.modal.Queue.ephemeral() as queue:
        model = Attached(queue, panel)
        call = fn.spawn(queue, panel)
        try:
            sys.stderr.write(f"Modal app {app.app_id}, call {call.object_id}\n")
            if receive(queue, "ready", STARTUP_SECONDS) != model.info:
                raise RuntimeError("Timed out or received an unexpected Qwen worker")
            result = runner.run(
                server, out, panel, spec["pairs_per_kind"], model=model, proof=proof, manifest=manifest
            )
            if call.get(timeout=20) != model.calls or model.index != model.calls:
                raise RuntimeError("Incomplete Qwen pilot")
            return result
        finally:
            if model.index < model.calls:
                call.cancel(terminate_containers=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="base")
    parser.add_argument("--manifest", type=Path, help="pinned five-root training manifest")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--container")
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = paper_manifest.load(args.manifest) if args.manifest else None
    spec = plan(args.panel, manifest=manifest)
    limits = PANELS[args.panel]
    if not args.execute:
        preview = {k: spec[k] for k in ("panel", "version", "trials", "model", "max_model_calls")}
        preview.update(dry_run=True, estimated_limit_usd=limits.reserve_usd, timeout_sec=limits.seconds)
        if manifest is not None:
            preview["manifest"] = manifest
        if args.controls:
            proof = json.loads(args.controls.read_text())
            runner._check_controls(proof, spec, proof["build"])
            preview.update(controls_digest=proof["digest"], controls_build=proof["build"])
        emit_final_json(preview)
        return
    if not args.container or not args.controls or not args.out:
        parser.error("Use --container, --controls and a new --out on the private machine")
    check_budget(args.remaining_usd, args.panel)
    proof = json.loads(args.controls.read_text())
    emit_final_json(
        run(runner.Arena(args.container), proof, args.out, args.remaining_usd, args.panel, manifest=manifest)
    )


if __name__ == "__main__":
    main()
