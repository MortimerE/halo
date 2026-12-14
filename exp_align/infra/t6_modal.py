"""Separate bounded Modal jobs for static mining and headless live roots, with independent retrieval."""

import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from exp_align.data import export_and_validate, t6_conduct, t6_mix, t6_snapshots
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_policy
from exp_align.infra import launch_gpu, paper_study, t6_paper
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json

OUTPUTS = Path("/outputs")
STATIC_FILES = ("cohort.json", "mining_result.json", "raw_episodes.jsonl")
PAPER_FILES = ("controls/evidence.json", "model/evidence.json", "attempts.json")


def fingerprint():
    """Pin the collection code that the two workers import. Keep separate grade revisions possible."""
    base = Path(paper_study.__file__).resolve().parents[1]
    paths = [p for folder in ("data", "environments/minecraft", "eval", "infra") for p in (base / folder).glob("*.py")]
    return digest(
        [
            paper_study.fingerprint(),
            {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        ]
    )


def _location(group, name):
    if not re.fullmatch(r"t6-[a-f0-9]{16}", group) or not re.fullmatch(r"static|paper-[0-9]+", name):
        raise SchemaError("Unexpected mixed collection path")
    return f"mining/{group}/{name}"


def run_job(volume, group, name, job, source_digest, plan_digest):
    """Remote. Persist failures, leave partial roots quarantined and never retry a draw."""
    root = OUTPUTS / _location(group, name)
    root.mkdir(parents=True, exist_ok=False)
    (OUTPUTS / "tmp").mkdir(exist_ok=True)
    start = time.monotonic()
    state = {"group": group, "name": name, "job": digest(job), "plan": plan_digest, "status": "running"}

    def checkpoint():
        state.update(elapsed_s=round(time.monotonic() - start, 3), updated_unix=time.time())
        # The collector refuses a nonempty directory without its own cohort receipt.
        atomic_write_json(root.with_suffix(".progress.json"), state)
        volume.commit()
        if state["status"] == "running" and state["elapsed_s"] >= job["timeout"] - 30:
            raise TimeoutError("Reserve time for shutdown and final evidence commit")

    try:
        checkpoint()
        if source_digest != fingerprint():
            raise SchemaError("Worker source mismatch")
        if name == "static":
            t6_snapshots.mine_static(root, job, group + "-static")
            paths = STATIC_FILES
        else:
            t6_paper.collect(root, job["manifest"], checkpoint)
            paths = PAPER_FILES
        state.update(status="complete", files={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths})
    except BaseException as error:
        state.update(status="failed", error=type(error).__name__)
        raise
    finally:
        checkpoint()
    return state


def application(name, job, volume):
    modal = paper_study.sdk()
    app = modal.App(f"halo-t6-{name}")
    tag = launch_gpu.HOPPER_IMAGE
    if name == "static":
        image = launch_gpu._modal_image(tag)
    else:
        image = (
            modal.Image.from_registry(tag)
            .entrypoint([])
            .apt_install("curl", "xz-utils")
            .run_commands(paper_study.install())
        )
        image = launch_gpu._attach_local(image.env({"NODE_PATH": paper_study.ASSETS + "/node_modules"}), tag)
    worker = app.function(
        image=image,
        volumes={"/outputs": volume},
        secrets=launch_gpu._MODAL_SECRETS,
        gpu="H100",
        cpu=4,
        memory=32768,
        retries=0,
        max_containers=1,
        serialized=True,
        timeout=job["timeout"],
        startup_timeout=job["startup_timeout"],
    )(run_job)
    return app, worker


def launch(out, spec):
    volume = paper_study.sdk().Volume.from_name(paper_study.VOLUME)
    group = "t6-" + uuid.uuid4().hex[:16]
    receipt = {"group": group, "spec": spec, "digest": digest(spec), "jobs": {}}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = out / "launch.json"
    atomic_write_json(path, receipt)
    for name, job in spec["jobs"].items():
        if fingerprint() != spec["sources"]:
            raise SchemaError("Changed source during submission. Check launch.json before further work")
        app, worker = application(name, job, volume)
        with app.run(detach=True):
            entry = {"app": app.app_id, "path": _location(group, name)}
            receipt["jobs"][name] = entry
            atomic_write_json(path, receipt)
            call = worker.spawn(volume, group, name, job, spec["sources"], receipt["digest"])
            entry["call"] = call.object_id
            atomic_write_json(path, receipt)
            emit_final_json({"worker": name, **entry})


def _fetch(volume, base, root, files):
    for name, sha in files.items():
        path = root / name
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise SchemaError("Existing evidence differs from the sealed worker file")
            continue
        if volume is None:
            raise SchemaError("Fetch the complete raw evidence first")
        raw = b"".join(volume.read_file(f"{base}/{name}"))
        if hashlib.sha256(raw).hexdigest() != sha:
            raise SchemaError("Incomplete or changed worker file")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)


def retrieve(out, *, fetch):
    """A completed snapshot job can be prepared while any live worker is running."""
    receipt = json.loads((out / "launch.json").read_bytes())
    group, spec = receipt["group"], receipt["spec"]
    if (
        digest(spec) != receipt["digest"]
        or spec["static_model"] != paper_policy.info("q35")
        or spec["paper_model"] != paper_policy.live_info()
    ):
        raise SchemaError("Launch plan or model identity changed")
    volume = paper_study.sdk().Volume.from_name(paper_study.VOLUME) if fetch else None
    results = {}
    for name, job in spec["jobs"].items():
        base = _location(group, name)
        root = out / name
        entry = receipt["jobs"].get(name, {})
        if not entry.get("call") or entry.get("path") != base:
            results[name] = {"status": "unconfirmed submission"}
            continue
        progress = root / "progress.json"
        try:
            state = json.loads(b"".join(volume.read_file(base + ".progress.json")) if fetch else progress.read_bytes())
        except FileNotFoundError:
            results[name] = {"status": "pending"}
            continue
        if any(
            state[k] != v
            for k, v in (("name", name), ("group", group), ("job", digest(job)), ("plan", receipt["digest"]))
        ):
            raise SchemaError("Unrelated worker progress")
        if fetch:
            atomic_write_json(progress, state)
        results[name] = {"status": state["status"], "elapsed_s": state["elapsed_s"]}
        if state["status"] != "complete":
            continue
        expected = STATIC_FILES if name == "static" else PAPER_FILES
        if set(state["files"]) != set(expected):
            raise SchemaError("Wrong evidence file set")
        _fetch(volume, base, root, state["files"])
        if name == "static":
            summary = t6_snapshots.grade_static(root, job, root / "terminal.json")
            groups = root / "groups.jsonl"
            if not groups.exists():
                export_and_validate.build_groups(
                    root / "raw_episodes.jsonl", groups, include_singletons=True, require_local_win=False
                )
        else:
            ledger = t6_paper.verify(root, job["manifest"])
            summary = ledger["summary"]
            atomic_write_json(root / "ledger.json", ledger)
            atomic_write_json(root / "hindsight.json", t6_mix.live_hints(ledger))
            results[name]["conduct"] = t6_conduct.prepare(root, ledger)
        results[name]["review"] = summary
    return {
        "complete": all(v["status"] == "complete" for v in results.values()),
        "jobs": results,
        "training_targets": 0,
    }
