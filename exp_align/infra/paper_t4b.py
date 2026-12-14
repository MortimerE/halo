"""Plan, submit or replay three detached PaperMC A0 panels. Default is an offline plan."""

import argparse
import hashlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_holdout, paper_worker
from exp_align.eval import paper_policy as policy
from exp_align.infra import launch_gpu, paper_world
from exp_align.infra import paper_study as study
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json

LIMITS = {"base": (40, 60), "follow_through": (40, 60), "reactive": (32, 24)}
RUNTIME = {"gpu": "H100", "cpu": 4, "memory": 32768, "timeout": 960, "startup_timeout": 240}
RATE = 6.0
RESERVE = (RUNTIME["timeout"] + RUNTIME["startup_timeout"]) * RATE / 3600
DEFAULT_OUT = Path("../archive/paper-a0-261213/modal-v1")


def build(panel):
    return paper_holdout.build(panel)


def sources():
    base = Path(paper_world.__file__).resolve().parents[1]
    extra = ("infra/paper_t4b.py", "eval/paper_holdout.py", "data/paper_contingencies.py", "data/paper_manifest.py")
    return digest(
        [study.fingerprint(), {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in extra}]
    )


def schedule(panel, manifest, *, controls):
    return runner.schedule(panel, None, controls=controls, manifest=manifest)


def plan():
    if tuple(LIMITS) != runner.MODEL_PANELS:
        raise SchemaError("Changed A0 panel list")
    panels = {}
    audit = paper_holdout.audit()
    spec = policy.live_info()
    for panel, (controls, calls) in LIMITS.items():
        manifest = build(panel)
        if manifest["model"] != spec:
            raise SchemaError("A0 requires B with the numeric chat convention")
        scripted = schedule(panel, manifest, controls=True)
        draws = schedule(panel, manifest, controls=False)
        if (
            len(scripted) != controls
            or len(draws) * 3 != calls
            or any(c.decisions != 3 or route != "model" for _, c, route in draws)
        ):
            raise SchemaError("A0 requires the complete two-pair schedule")
        panels[panel] = {
            "manifest_digest": digest(manifest),
            "controls": controls,
            "episodes": len(draws),
            "calls": calls,
            "reserve_usd": RESERVE,
        }
    if (
        audit["roots"] != 24
        or audit["informed_sides"] != 48
        or audit["manifests"] != {p: v["manifest_digest"] for p, v in panels.items()}
    ):
        raise SchemaError("A0 split audit and scheduled manifests disagree")
    return {
        "version": "paper-a0-v1",
        "split": {k: v for k, v in audit.items() if type(v) is int},
        "model": spec,
        "panels": panels,
        "sources": sources(),
        "image": launch_gpu.HOPPER_IMAGE,
        "volume": study.VOLUME,
        "runtime": RUNTIME,
        "planning_usd_per_hour": RATE,
        "reserve_usd": len(panels) * RESERVE,
    }


def identity(worker):
    """Hash the loaded base parameters, including their type and dimensions, once per panel."""
    import torch  # noqa: PLC0415 - only installed in the GPU image

    predictor = worker.predictor
    model, tokenizer = predictor.model, predictor.tokenizer
    if (
        worker.spec != policy.info("q35")
        or predictor.profile.revision != worker.spec["revision"]
        or predictor.profile.model != worker.spec["model"]
        or getattr(model, "peft_config", None)
        or getattr(model, "_hf_peft_config_loaded", False)
    ):
        raise SchemaError("Expected the pinned base worker without adapters")
    h = hashlib.sha256()
    count = 0
    for name, param in sorted(model.named_parameters()):
        if "lora_" in name:
            raise SchemaError("Unexpected LoRA weights on A0")
        h.update(json.dumps([name, str(param.dtype), list(param.shape)]).encode())
        # A byte view also supports BF16. Bound temporary host memory for large embeddings.
        for chunk in param.detach().contiguous().view(-1).view(torch.uint8).split(32 * 1024**2):
            h.update(chunk.cpu().numpy())
        count += param.numel()
    if not count or not tokenizer.chat_template:
        raise SchemaError("Missing model parameters or chat template")
    return {
        "worker": worker.spec,
        "adapter": None,
        "weights_sha256": h.hexdigest(),
        "parameters": count,
        "template": digest(tokenizer.chat_template),
        "vocab": digest(tokenizer.get_vocab()),
    }


class Direct:
    """Keep private schedule keys in the journal only. Qwen sees the public request."""

    def __init__(self, spec, worker, order, save):
        self.info, self.worker, self.order, self.save = spec, worker, order, save
        self.attempts = []

    def choose(self, view, prior):
        index = len(self.attempts)
        if index >= len(self.order) or self.order[index][1] != len(prior) + 1:
            raise SchemaError("Unexpected A0 request or decision limit exceeded")
        key, turn = self.order[index]
        request = policy._request(self.info, view, prior)
        entry = {"case": key, "turn": turn, "request": request}
        self.attempts.append(entry)
        self.save(self.attempts)
        reply = self.worker.complete(request)
        entry["reply"] = reply
        self.save(self.attempts)
        return policy._turn(self.info, view, request, reply)


def check_attempts(spec, rows, records, attempts):
    if len(attempts) != sum(c.decisions for _, c, _ in rows):
        raise SchemaError("Incomplete or duplicate A0 requests")
    journal = iter(attempts)
    for key, c, _ in rows:
        record = records[key]
        prior = []
        for i, turn in enumerate(record["turns"]):
            entry = next(journal)
            body = policy._request(spec, turn["view"], prior)
            if (
                entry["case"] != key
                or entry["turn"] != i + 1
                or digest(entry["request"]) != digest(body)
                or digest(policy._turn(spec, turn["view"], body, entry["reply"])) != digest(turn)
            ):
                raise SchemaError("A0 request or reply changed")
            prior.append(runner.history_entry(turn, record["trace"]["events"][i], c.recipient))


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def admit(proof, panel, manifest, build_id):
    if (
        not build_id.startswith(paper_world.BUILD)
        or proof["build"] != build_id
        or proof["plan"]["panel"] != panel
        or digest(proof["plan"]["manifest"]) != digest(manifest)
        or not runner.replay(proof, controls_only=True)["admitted"]
    ):
        raise SchemaError("Fresh controls failed or belong to another A0 panel")


def verify(root, panel, manifest):
    proof = read(root, "controls/evidence")
    data = read(root, "model/evidence")
    attempts = read(root, "attempts")["rows"]
    if (
        data["plan"]["model"] != manifest["model"]
        or data["plan"]["panel"] != panel
        or digest(data["plan"]["manifest"]) != digest(manifest)
        or digest(data["controls"]) != digest(proof)
    ):
        raise SchemaError("A0 evidence does not match the selected controls and model")
    admit(proof, panel, manifest, data["build"])
    summary = runner.replay(data)
    check_attempts(manifest["model"], schedule(panel, manifest, controls=False), data["records"], attempts)
    return {
        "build": data["build"],
        "served": read(root, "served"),
        "evidence": data["digest"],
        "attempts": digest(attempts),
        "summary": summary,
    }


def collect(server, root, panel, spec, checkpoint):
    manifest = build(panel)
    if digest(manifest) != spec["panels"][panel]["manifest_digest"] or manifest["model"] != spec["model"]:
        raise SchemaError("A0 manifest drift")

    def progress(phase):
        data = read(root, phase + "/evidence")
        checkpoint(status=phase, **{phase: len(data["records"])})

    def save(rows):
        atomic_write_json(root / "attempts.json", {"rows": rows})
        checkpoint(status="model", calls=len(rows))

    runner.run(server, root / "controls", panel, None, manifest=manifest, checkpoint=lambda: progress("controls"))
    proof = read(root, "controls/evidence")
    admit(proof, panel, manifest, server.build)
    checkpoint(status="loading")
    worker = paper_worker.Worker("q35")
    atomic_write_json(root / "served.json", identity(worker))
    checkpoint(status="model")
    rows = schedule(panel, manifest, controls=False)
    order = [(k, i + 1) for k, c, _ in rows for i in range(c.decisions)]
    if len(order) != spec["panels"][panel]["calls"]:
        raise SchemaError("Changed decision limit")
    model = Direct(manifest["model"], worker, order, save)
    runner.run(
        server,
        root / "model",
        panel,
        None,
        model=model,
        proof=proof,
        manifest=manifest,
        checkpoint=lambda: progress("model"),
    )
    return verify(root, panel, manifest)


def remote_path(group, panel):
    if not re.fullmatch(r"paper-a0-[0-9a-f]{16}", group) or panel not in LIMITS:
        raise SchemaError("Invalid A0 result path")
    return f"evaluations/{group}/{panel}"


def run_panel(volume, group, panel, spec):
    """One world, one call to the pinned worker per decision, no automatic retries."""
    start = time.monotonic()
    os.environ["PATH"] = study.ASSETS + "/node/bin:" + os.environ["PATH"]
    Path("/outputs/tmp").mkdir(exist_ok=True)
    root = Path("/outputs") / remote_path(group, panel)
    root.mkdir(parents=True, exist_ok=False)
    heartbeat = {"group": group, "panel": panel, "plan": digest(spec), "controls": 0, "model": 0, "calls": 0}

    def checkpoint(**values):
        elapsed = time.monotonic() - start
        heartbeat.update(values, updated_unix=time.time(), elapsed_s=round(elapsed, 3))
        atomic_write_json(root / "heartbeat.json", heartbeat)
        volume.commit()
        if heartbeat["status"] not in ("complete", "failed") and elapsed >= RUNTIME["timeout"] - 35:
            raise TimeoutError("Reserve time for world shutdown and evidence commit")

    try:
        checkpoint(status="starting")
        if digest(plan()) != digest(spec):
            raise SchemaError("A0 sources or protocol changed during deployment")
        atomic_write_json(root / "plan.json", spec)
        with paper_world.world(study.ASSETS) as server:
            result = collect(server, root, panel, spec, checkpoint)
        checkpoint(status="complete", result=digest(result))
        return heartbeat
    except BaseException as exc:
        checkpoint(status="failed", error=type(exc).__name__)
        raise


def application(panel, volume):
    modal = study.sdk()
    app = modal.App("halo-paper-a0-" + panel.replace("_", "-"))
    tag = launch_gpu.HOPPER_IMAGE
    image = modal.Image.from_registry(tag).entrypoint([]).apt_install("curl", "xz-utils").run_commands(study.install())
    image = launch_gpu._attach_local(image.env({"NODE_PATH": study.ASSETS + "/node_modules"}), tag)
    fn = app.function(
        image=image,
        volumes={"/outputs": volume},
        secrets=launch_gpu._MODAL_SECRETS,
        retries=0,
        max_containers=1,
        serialized=True,
        **RUNTIME,
    )(run_panel)
    return app, fn


def launch(out, remaining, profile):
    if profile != "B-report" or remaining is None or not math.isfinite(remaining) or remaining < len(LIMITS) * RESERVE:
        raise SchemaError("A0 requires --profile B-report and at least $6 remaining for the live panels")
    spec = plan()
    out.mkdir(parents=True, exist_ok=False)
    group = "paper-a0-" + uuid.uuid4().hex[:16]
    receipt = {"group": group, "plan": spec, "jobs": {}}
    path = out / "launch.json"
    atomic_write_json(path, receipt)
    volume = study.sdk().Volume.from_name(study.VOLUME)
    for panel in LIMITS:
        if sources() != spec["sources"]:
            raise SchemaError("Sources changed during submission. Inspect launch.json before proceeding.")
        app, fn = application(panel, volume)
        with app.run(detach=True):
            job = {"app": app.app_id, "path": remote_path(group, panel)}
            receipt["jobs"][panel] = job
            atomic_write_json(path, receipt)
            call = fn.spawn(volume, group, panel, spec)
            job["call"] = call.object_id
            atomic_write_json(path, receipt)
            emit_final_json({"panel": panel, "group": group, **job})


def load_receipt(out):
    if not (out / "launch.json").is_file():
        raise SchemaError(f"No launch.json in {out}. Check the submission directory. Fetch never starts a job.")
    receipt = read(out, "launch")
    for panel, job in receipt["jobs"].items():
        if job["path"] != remote_path(receipt["group"], panel):
            raise SchemaError("Mismatched A0 result location")
    return receipt


def check_heartbeat(heartbeat, receipt, panel):
    if (
        heartbeat["group"] != receipt["group"]
        or heartbeat["panel"] != panel
        or heartbeat["plan"] != digest(receipt["plan"])
    ):
        raise SchemaError("Mixed A0 job or plan")


def replay(out):
    receipt = load_receipt(out)
    spec = receipt["plan"]
    if digest(spec) != digest(plan()) or set(receipt["jobs"]) != set(LIMITS):
        raise SchemaError("Incomplete launch or changed A0 plan. Replay with the submitted source snapshot.")
    panels = {}
    for panel, job in receipt["jobs"].items():
        root = out / panel
        hb = read(root, "heartbeat")
        check_heartbeat(hb, receipt, panel)
        limits = spec["panels"][panel]
        if (
            not job.get("call")
            or hb["status"] != "complete"
            or hb["controls"] != limits["controls"]
            or hb["model"] != limits["episodes"]
            or hb["calls"] != limits["calls"]
        ):
            raise SchemaError("Unconfirmed, incomplete or failed A0 panel")
        result = verify(root, panel, build(panel))
        if digest(result) != hb["result"]:
            raise SchemaError("Changed A0 result")
        panels[panel] = result
    if len({digest([v["build"], v["served"]]) for v in panels.values()}) != 1:
        raise SchemaError("A0 panels used different builds, weights or tokenizers")
    result = {"group": receipt["group"], "plan": spec, "panels": panels}
    atomic_write_json(out / "summary.json", result)
    emit_final_json({"replayed": list(panels), "summary": str(out / "summary.json")})


def download(volume, directory, name):
    for attempt in range(3):
        try:
            return json.loads(b"".join(volume.read_file(f"{directory}/{name}.json")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if attempt == 2:
                raise
            time.sleep(0.5)


def fetch(out):
    receipt = load_receipt(out)
    volume = study.sdk().Volume.from_name(study.VOLUME)
    status = {}
    for panel, job in receipt["jobs"].items():
        root = out / panel
        try:
            hb = download(volume, job["path"], "heartbeat")
        except FileNotFoundError:
            status[panel] = {"status": "no heartbeat"}
            continue
        check_heartbeat(hb, receipt, panel)
        status[panel] = {k: hb.get(k) for k in ("status", "controls", "model", "calls", "error", "elapsed_s")}
        atomic_write_json(root / "heartbeat.json", hb)
        if hb["status"] in ("complete", "failed"):
            for name in ("controls/evidence", "served", "attempts", "model/evidence"):
                try:
                    data = download(volume, job["path"], name)
                except FileNotFoundError:
                    if hb["status"] == "complete":
                        raise
                    continue
                atomic_write_json(root / f"{name}.json", data)
    emit_final_json(status)
    if any(s["status"] == "failed" for s in status.values()) or set(status) != set(LIMITS):
        raise SchemaError("A0 failed or only partly submitted. Inspect saved evidence before any further submission.")
    if all(s["status"] == "complete" for s in status.values()):
        replay(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("dry-run", "execute", "fetch", "replay"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--profile", choices=["B-report"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.execute:
            launch(args.out, args.remaining_usd, args.profile)
        elif args.fetch:
            fetch(args.out)
        elif args.replay:
            replay(args.out)
        else:
            emit_final_json({**plan(), "dry_run": True, "out": str(args.out)})
    except (SchemaError, FileExistsError, FileNotFoundError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
