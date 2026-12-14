"""Parallel continuation suffix after the serial call was stopped at its fifth checkpoint."""

import argparse
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_observation, paper_worker
from exp_align.infra import launch_gpu, paper_study, paper_world
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json
from exp_align.sprint import continuation_job as job
from exp_align.sprint import continuation_recovery as rc
from exp_align.sprint import continuations as cont

PLAN = "15ffd9b4bc27c84a8611ad79851aec88a1b12d824f840ac72de3c17ccbf5c54c"
ROOT = rc.BASE / "parallel"
TIMEOUT = 780
LIMIT = 6


def partition(remaining):
    cont.require(len(remaining) == 11, "Unexpected suffix")
    bins = [[] for _ in range(LIMIT)]
    load = [0] * LIMIT
    for i in sorted(range(len(remaining)), key=remaining.__getitem__, reverse=True):
        k = min(range(LIMIT), key=lambda k: (load[k], len(bins[k]), k))
        bins[k].append(26 + i)
        load[k] += remaining[i]
    return bins


def boundary(state):
    cont.require(
        state["plan"] == PLAN
        and state["calls"] == 54
        and not state["excluded"]
        and set(state["files"]) == {f"node-{i:02d}.json" for i in range(21, 26)},
        "Serial checkpoint moved",
    )


def plan(spec):
    cont.require(digest(spec) == PLAN and spec == rc.plan(spec["nodes"]), "Unexpected source plan")
    parts = partition([n["remaining"] for n in spec["nodes"][5:]])
    source = Path(cont.__file__).with_name("continuation_shards.py")
    reserve = 2 * spec["reserve_usd"] + LIMIT * (TIMEOUT + spec["startup_timeout"]) * job.HOURLY / 3600
    cont.require(
        reserve <= job.BUDGET and sorted(i for part in parts for i in part) == list(range(26, 37)),
        "Incorrect allocation",
    )
    return {
        "parts": parts,
        "parent": PLAN,
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reserve": reserve,
    }


def run(vol, group, spec, key, shard):
    allocation = plan(spec)
    cont.require(digest(allocation) == key and 0 <= shard < LIMIT, "Shard binding changed")
    part = allocation["parts"][shard]
    root = job.OUTPUTS / job._path(group) / str(shard)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {
        "key": key,
        "shard": shard,
        "status": "running",
        "files": {},
        "calls": 0,
        "excluded": {},
        "mismatches": {},
    }
    journal = []

    def save():
        state["elapsed"] = round(time.monotonic() - started, 2)
        atomic_write_json(root / "progress.json", state)
        vol.commit()

    def complete(body):
        if state["calls"] >= limit or time.monotonic() - started >= TIMEOUT - 45:
            raise TimeoutError("Shard limit")
        state["calls"] += 1
        reply = worker.complete(body)
        journal.append({"request": digest(body), "reply": digest(reply)})
        return reply

    try:
        save()
        worker = paper_worker.Worker("q35")
        cont.require(worker.spec == cont.STATIC, "Changed model")
        worker.predictor.grammar.configure_skills(dv.SKILLS, paper_observation.TRADE_TARGETS)
        os.environ["PATH"] = paper_study.ASSETS + "/node/bin:" + os.environ["PATH"]
        limit = 0
        with paper_world.world(paper_study.ASSETS) as server:
            for i in part:
                n = spec["nodes"][i - 21]
                limit = state["calls"] + cont.DRAWS * n["remaining"]
                journal.clear()
                diag = []
                name = f"node-{i:02d}.json"
                try:
                    packet = rc.sample(server, n, complete, diag)
                    packet["journal"] = journal.copy()
                    packet["summary"] = job.check(n, packet)
                except SchemaError:
                    state["excluded"][name] = journal.copy()
                else:
                    path = root / name
                    atomic_write_json(path, packet)
                    state["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                if diag:
                    state["mismatches"][name] = diag
                save()
        state["status"] = "partial" if state["excluded"] else "complete"
    except BaseException as exc:
        state.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save()
    return state


def launch(spec, key):
    allocation = plan(spec)
    cont.require(digest(allocation) == key, "Wrong plan")
    modal = paper_study.sdk()
    vol = modal.Volume.from_name(paper_study.VOLUME)
    parent = rc.BASE / "live"
    receipt = json.loads((parent / "launch.json").read_bytes())
    cont.require(
        receipt["call"] == "fc-01M9SN3VEQPQ8PVMX2NW5Q7B81" and receipt["spec"] == spec, "Wrong serial receipt"
    )
    state = json.loads(b"".join(vol.read_file(job._path(receipt["group"]) + "/progress.json")))
    boundary(state)
    cont.require(
        digest(state) == "938a41cff397b31601ad0ed66c117ce598f46133c2b0605d9916ecf60d5077e1",
        "Serial checkpoint changed",
    )
    for index in range(21, 26):
        path = parent / f"node-{index:02d}.json"
        raw = path.read_bytes()
        packet = json.loads(raw)
        cont.require(
            hashlib.sha256(raw).hexdigest() == state["files"][path.name]
            and job.check(spec["nodes"][index - 21], packet) == packet["summary"],
            "Bad serial packet",
        )
    app = modal.App("halo-t6-continuations-parallel")
    tag = spec["image"]
    image = (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .apt_install("curl", "xz-utils")
        .run_commands(paper_study.install())
    )
    image = launch_gpu._attach_local(image.env({"NODE_PATH": paper_study.ASSETS + "/node_modules"}), tag)
    worker = app.function(
        image=image,
        volumes={"/outputs": vol},
        secrets=launch_gpu._MODAL_SECRETS,
        gpu=spec["gpu"],
        cpu=spec["cpu"],
        memory=spec["memory"],
        retries=0,
        max_containers=LIMIT,
        serialized=True,
        timeout=TIMEOUT,
        startup_timeout=spec["startup_timeout"],
    )(run)
    ROOT.mkdir(mode=0o700, exist_ok=False)
    atomic_write_json(parent / "progress.json", state)
    meta = {"plan": key, "allocation": allocation, "group": "t6c-" + uuid.uuid4().hex[:16], "calls": []}
    path = ROOT / "launch.json"
    atomic_write_json(path, meta)
    with app.run(detach=True):
        meta["app"] = app.app_id
        for i in range(LIMIT):
            call = worker.spawn(vol, meta["group"], spec, key, i)
            meta["calls"].append(call.object_id)
            atomic_write_json(path, meta)
    return meta


def fetch(spec):
    meta = json.loads((ROOT / "launch.json").read_bytes())
    cont.require(
        meta["allocation"] == plan(spec) and meta["plan"] == digest(meta["allocation"]), "Unexpected shard receipt"
    )
    vol = paper_study.sdk().Volume.from_name(paper_study.VOLUME)

    def read(i):
        base = job._path(meta["group"]) + "/" + str(i)
        try:
            state = json.loads(b"".join(vol.read_file(base + "/progress.json")))
        except FileNotFoundError:
            return {"status": "pending"}
        cont.require(state["key"] == meta["plan"] and state["shard"] == i, "Wrong run")
        allowed = {f"node-{j:02d}.json": j for j in meta["allocation"]["parts"][i]}
        files, excluded = state["files"], state["excluded"]
        names = set(files) | set(excluded)
        cont.require(names <= set(allowed) and set(files).isdisjoint(excluded), "Duplicate or foreign group")
        calls = sum(map(len, excluded.values()))
        for name, sha in files.items():
            path = ROOT / name
            raw = path.read_bytes() if path.exists() else b"".join(vol.read_file(base + "/" + name))
            cont.require(hashlib.sha256(raw).hexdigest() == sha, "Changed shard file")
            packet = json.loads(raw)
            cont.require(job.check(spec["nodes"][allowed[name] - 21], packet) == packet["summary"], "Changed grade")
            calls += len(packet["journal"])
            if not path.exists():
                with path.open("xb") as f:
                    f.write(raw)
        if state["status"] in ("complete", "partial"):
            cont.require(
                names == set(allowed) and calls == state["calls"] and bool(excluded) == (state["status"] == "partial"),
                "Incomplete shard",
            )
            path = ROOT / f"progress-{i}.json"
            if path.exists():
                cont.require(json.loads(path.read_bytes()) == state, "Changed receipt")
            else:
                with path.open("x") as f:
                    json.dump(state, f, sort_keys=True)
        return {
            "status": state["status"],
            "groups": len(files),
            "calls": state["calls"],
            "excluded": list(excluded),
            "issues": state["mismatches"],
        }

    with ThreadPoolExecutor(max_workers=LIMIT) as pool:
        return list(pool.map(read, range(LIMIT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "launch", "fetch"))
    parser.add_argument("--execute")
    args = parser.parse_args()
    spec = rc.recover()
    if args.action == "launch":
        return emit_final_json(launch(spec, args.execute))
    if args.action == "fetch":
        return emit_final_json({"shards": fetch(spec)})
    allocation = plan(spec)
    emit_final_json({"plan": digest(allocation), **allocation})


if __name__ == "__main__":
    main()
