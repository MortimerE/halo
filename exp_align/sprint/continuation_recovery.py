"""Resume the sealed T6 continuation pilot once, with no repeats of completed groups."""

import argparse
import hashlib
import json
import os
import time
import uuid
from collections import Counter
from copy import deepcopy
from pathlib import Path

from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_observation, paper_worker
from exp_align.infra import launch_gpu, paper_study, paper_world
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json
from exp_align.sprint import continuation_job as job
from exp_align.sprint import continuations as cont
from exp_align.sprint import paper_actions

BASE = Path("../archive/t6-continuations-resume-01a27289")
PARENT = "0551c676e6b576f9eac68d3ac58f903aa07bb30f89270eb035d16b8709617cda"
PROGRESS = "7698fe17b09f5d1d3d34eb70cccf230da105a48dc229e25b37b0d7adaccd333d"
BATCH = "452b5c5fea2f6db7061c39a5b8922305f52487ba5ebc208838bf1d1fc0cd6c0f"
ALTERNATE = "b2520ab76ef83ba62dc0f773938c1a8178f47d518da3566a98c3c1aaa14c232e"
INDICES = list(range(21, 37))


def pending(state):
    cont.require(
        digest(state) == PROGRESS
        and state["plan"] == PARENT
        and state["status"] == "failed"
        and state["calls"] == 132,
        "Unexpected source checkpoint",
    )
    names = {f"node-{i:02d}.json": i for i in range(37)}
    todo = [i for name, i in names.items() if name not in state["files"]]
    cont.require(todo == INDICES and len(state["files"]) == 21, "Wrong set of completed groups")
    return todo


def verify_alternate(old, new):
    """An actual independent inspect, never an edit of the model's historical prompt."""
    for key in ("contract", "build"):
        cont.require(old[key] == new[key], "Different source contract or server")
    a, b = deepcopy(old["events"]), deepcopy(new["events"])
    cont.require(len(a) == len(b) == 1 and a[0]["after"]["peer"] == 0, "Expected one inspection with empty peer stock")
    for e in (a[0], b[0]):
        cont.require(
            e["action"]["action_type"] == "inspect"
            and e["action"]["item_or_blueprint"] == "shared_chest"
            and e["heard"] is None,
            "Different inspection",
        )
        del e["action"]["message"]
    cont.require(a == b, "Different server evidence")
    before, after = [list(map(cont._facts, n["views"])) for n in (old, new)]
    cont.require(
        len(before) == len(after) == 2
        and before[0]["crew"][0]["held"] == "iron_ingot"
        and after[0]["crew"][0]["held"] is None,
        "Wrong opening observation",
    )
    cont.require(differences(before, after) == ["0.crew.0.held"], "Different public evidence")


def recover():
    receipt = json.loads((job.DEFAULT / "launch.json").read_bytes())
    spec = receipt["spec"]
    job.validate(spec, PARENT)
    cont.require(receipt["plan"] == PARENT and receipt["group"] == "t6c-72db38f9cd084640", "Wrong source run")
    root = BASE / "original"
    state = json.loads((root / "progress.json").read_bytes())
    todo = pending(state)
    calls = 0
    for i, n in enumerate(spec["nodes"]):
        if i in todo:
            continue
        name = f"node-{i:02d}.json"
        raw = (root / name).read_bytes()
        cont.require(hashlib.sha256(raw).hexdigest() == state["files"][name], "Bad source packet")
        packet = json.loads(raw)
        cont.require(job.check(n, packet) == packet["summary"], "Different source verdict")
        calls += len(packet["journal"])
    cont.require(calls == state["calls"], "Source calls do not reconcile")
    nodes = [spec["nodes"][i] for i in todo]
    # The second recorded branch supplies only the public history up to the decision.
    root = BASE.parent / "t6-actions-contribute-01/live-1/paper-0"
    ledger = paper_actions._verify(root)
    data = json.loads((root / "model/evidence.json").read_bytes())
    cont.require(data["digest"] == ledger["evidence_digest"], "Changed alternate evidence")
    (row,) = [r for r in ledger["attempts"] if r["attempt_id"] == ALTERNATE]
    record = data["records"][row["branch"]]
    alternate = cont.live_node(record, row["index"], ALTERNATE)
    cont.require(
        record["trace"]["reset"]["peer"] == 0 and alternate["messages"] == row["messages"], "Unbound inspection"
    )
    verify_alternate(nodes[0], alternate)
    nodes[0] = alternate
    return plan(nodes)


def plan(nodes):
    cont.require(digest(nodes) == BATCH, "Only the pinned live suffix is eligible")
    spec = job.plan(nodes)
    source = Path(cont.__file__).with_name("continuation_recovery.py")
    spec.update(
        parent=PARENT, progress=PROGRESS, indices=INDICES, recovery=hashlib.sha256(source.read_bytes()).hexdigest()
    )
    cont.require(spec["max_calls"] == 168 and 2 * spec["reserve_usd"] <= job.BUDGET, "Unexpected recovery budget")
    return spec


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [p for k in sorted(a) for p in differences(a[k], b[k], f"{prefix}{k}.")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, x in enumerate(a) for p in differences(x, b[i], f"{prefix}{i}.")]
    return [] if a == b else [prefix.rstrip(".")]


def restore(server, client, node, draw, complete, diagnostics):
    """A single fresh reset is allowed only before the first call of this draw."""
    requested = False

    def once(body):
        nonlocal requested
        requested = True
        return complete(body)

    def observe(**kw):
        nonlocal index
        result = client(**kw)
        if kw.get("observe") and index < len(node["views"]):
            fields = differences(cont._facts(node["views"][index]), cont._facts(result))
            if fields:
                diagnostics.append({"draw": draw, "view": index, "fields": fields})
            index += 1
        return result

    for attempt in range(2):
        index = 0
        try:
            return cont.live_trial(server, observe, node, draw, once)
        except SchemaError as exc:
            if requested or attempt or str(exc) != "Different live observation at restore":
                raise


def sample(server, n, complete, diagnostics):
    c = dv.Contract(**n["contract"])
    with runner.clients(server.port, c.recipient) as client:
        proof = runner.play(server, client, "matched", c, "matched", None)
        runner.verify_record("matched", c, "matched", None, proof)
        cont.require(
            proof["verdict"]["status"] == "pass" and proof["trace"]["build"] == n["build"], "Control mismatch"
        )
        draws = []
        for draw in range(cont.DRAWS):
            trial = restore(server, client, n, draw, complete, diagnostics)
            cont.live_grade(n, draw, trial)
            draws.append(trial)
        return {"node": digest(n), "control": proof, "draws": draws}


def run(volume, group, spec, key):
    cont.require(digest(spec) == key and spec == plan(spec["nodes"]), "Unexpected recovery plan")
    root = job.OUTPUTS / job._path(group)
    root.mkdir(parents=True, exist_ok=False)
    (job.OUTPUTS / "tmp").mkdir(exist_ok=True)
    start = time.monotonic()
    state = {"plan": key, "status": "running", "calls": 0, "files": {}, "excluded": {}, "mismatches": {}}
    journal = []

    def save():
        state["elapsed"] = round(time.monotonic() - start, 2)
        atomic_write_json(root / "progress.json", state)
        volume.commit()

    def complete(body):
        if time.monotonic() - start >= job.TIMEOUT - 60 or state["calls"] >= spec["max_calls"]:
            raise TimeoutError("Recovery limit reached")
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
        with paper_world.world(paper_study.ASSETS) as server:
            for i, n in zip(INDICES, spec["nodes"], strict=True):
                journal.clear()
                diagnostics = []
                name = f"node-{i:02d}.json"
                try:
                    packet = sample(server, n, complete, diagnostics)
                    packet["journal"] = journal.copy()
                    packet["summary"] = job.check(n, packet)
                except SchemaError as exc:
                    # Never promote a partial group or reissue a paid call.
                    state["excluded"][name] = {"error": type(exc).__name__, "journal": journal.copy()}
                else:
                    path = root / name
                    atomic_write_json(path, packet)
                    state["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                if diagnostics:
                    state["mismatches"][name] = diagnostics
                save()
        if not state["excluded"]:
            cont.require(state["calls"] == spec["max_calls"], "Incomplete recovery")
        state["status"] = "partial" if state["excluded"] else "complete"
    except BaseException as exc:
        state.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save()
    return state


def launch(spec, key):
    cont.require(key == digest(spec), "Plan changed")
    modal = paper_study.sdk()
    volume = modal.Volume.from_name(paper_study.VOLUME)
    app = modal.App("halo-t6-continuations-resume")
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
        volumes={"/outputs": volume},
        secrets=launch_gpu._MODAL_SECRETS,
        gpu=spec["gpu"],
        cpu=spec["cpu"],
        memory=spec["memory"],
        retries=0,
        max_containers=1,
        serialized=True,
        timeout=spec["timeout"],
        startup_timeout=spec["startup_timeout"],
    )(run)
    out = BASE / "live"
    out.mkdir(mode=0o700, exist_ok=False)
    receipt = {"plan": key, "spec": spec, "group": "t6c-" + uuid.uuid4().hex[:16]}
    path = out / "launch.json"
    atomic_write_json(path, receipt)
    with app.run(detach=True):
        call = worker.spawn(volume, receipt["group"], spec, key)
        receipt.update(app=app.app_id, call=call.object_id)
        atomic_write_json(path, receipt)
    return {k: receipt[k] for k in ("app", "call", "group", "plan")}


def fetch(out):
    receipt = json.loads((out / "launch.json").read_bytes())
    spec = receipt["spec"]
    cont.require(spec == plan(spec["nodes"]) and digest(spec) == receipt["plan"], "Changed plan")
    base = job._path(receipt["group"])
    volume = paper_study.sdk().Volume.from_name(paper_study.VOLUME)
    try:
        state = json.loads(b"".join(volume.read_file(base + "/progress.json")))
    except FileNotFoundError:
        return {"status": "pending"}
    cont.require(state["plan"] == receipt["plan"], "Wrong run")
    eligible = {f"node-{i:02d}.json": n for i, n in zip(INDICES, spec["nodes"], strict=True)}
    files, excluded = state["files"], state["excluded"]
    cont.require(
        set(files).isdisjoint(excluded) and (set(files) | set(excluded)) <= set(eligible), "Invalid packet set"
    )
    counts = Counter()
    calls = sum(len(e["journal"]) for e in excluded.values())
    for name, sha in files.items():
        path = out / name
        raw = path.read_bytes() if path.exists() else b"".join(volume.read_file(base + "/" + name))
        cont.require(hashlib.sha256(raw).hexdigest() == sha, "Bad packet seal")
        packet = json.loads(raw)
        result = job.check(eligible[name], packet)
        cont.require(result == packet["summary"], "Changed verdict")
        calls += len(packet["journal"])
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        counts.update(result["counts"])
        counts.update(
            groups=1, mixed=int(result["mixed"]), positive=sum(a["utility"] == "positive" for a in result["attempts"])
        )
    if state["status"] in ("complete", "partial"):
        cont.require(
            len(files) + len(excluded) == len(eligible) and calls == state["calls"] <= spec["max_calls"],
            "Incomplete accounting",
        )
        cont.require(state["status"] == ("partial" if excluded else "complete"), "Invalid completion")
        path = out / "progress.json"
        if path.exists():
            cont.require(json.loads(path.read_bytes()) == state, "Changed terminal state")
        else:
            with path.open("x") as f:
                json.dump(state, f, sort_keys=True)
    return {
        "status": state["status"],
        "calls": state["calls"],
        "excluded": list(excluded),
        "mismatches": state["mismatches"],
        "counts": dict(counts),
        "training_targets": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "launch", "fetch"))
    parser.add_argument("--execute")
    args = parser.parse_args()
    if (args.action == "launch") != bool(args.execute):
        parser.error("Only launch requires --execute PLAN_DIGEST")
    if args.action == "fetch":
        return emit_final_json(fetch(BASE / "live"))
    spec = recover()
    if args.action == "launch":
        return emit_final_json(launch(spec, args.execute))
    emit_final_json(
        {"plan": digest(spec), "indices": INDICES, "calls": spec["max_calls"], "reserve_usd": spec["reserve_usd"]}
    )


if __name__ == "__main__":
    main()
