"""Plan, explicitly submit, or fetch a single bounded T6 continuation pilot. Default is offline."""

import argparse
import hashlib
import json
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from exp_align.data import t6_static
from exp_align.environments.minecraft import action_contract
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_observation, paper_policy, paper_worker
from exp_align.infra import launch_gpu, paper_study, paper_world
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json, validate_messages
from exp_align.sprint import continuations as cont
from exp_align.sprint import paper_actions

INTAKE = "08e7460d6a08"
DEFAULT = Path("../archive/t6-continuations-01a27289")
BUDGET = 30
TIMEOUT = 5400
STARTUP = 240
HOURLY = 6
OUTPUTS = Path("/outputs")


def sources():
    base = Path(cont.__file__).resolve().parents[1]
    files = (
        "sprint/continuations.py",
        "sprint/continuation_job.py",
        "sprint/paper_actions.py",
        "data/t6_static.py",
        "data/branch_study.py",
        "environments/minecraft/timeline.py",
        "infra/t6_paper.py",
    )
    return digest([paper_study.fingerprint(), [hashlib.sha256((base / p).read_bytes()).hexdigest() for p in files]])


def nodes(archive):
    base = archive / "t6-paper-regrade-01a27289"
    parents = json.loads((base / "static-continuation-check.json").read_bytes())["parents"]
    selected = sorted(parents, key=digest)[:20]
    result = []
    for source in ("t6-mixed-pilot-01/static", "t6-mixed-30m-01/static-0/static"):
        root = archive / source
        seals = t6_static.verify_receipt(root, json.loads((root / "terminal.v2.json").read_bytes()))
        wanted = {uid: (sha, seed) for path, sha, uid, seed, _ in selected if path == source}
        with (root / "raw_episodes.jsonl").open() as handle:
            for line in handle:
                r = json.loads(line)
                uid = r["sample_id"]
                if uid not in wanted:
                    continue
                cont.require(wanted.pop(uid) == (seals["raw_sha256"], r["seed"]), "Changed static parent")
                n = cont.chest_node(
                    {"seed": r["seed"], "raw": r["raw_completion"], "sample_id": uid, "sha": seals["raw_sha256"]}
                )
                cont.require(n["messages"][:-2] == r["prompt_messages"], "Unrelated parent prompt")
                result.append(n)
        cont.require(not wanted, "Missing static parents")
    cont.require(len(result) == 20, "Short static selection")
    intake = json.loads((base / f"intake-{INTAKE}.json").read_bytes())
    cont.require(digest(intake).startswith(INTAKE), "Wrong intake")
    ledgers = {key: seal for key, seal, *_ in intake["sources"]}
    live = json.loads((base / f"continuation-check-{INTAKE}.json").read_bytes())
    by_source = defaultdict(list)
    for path, seed, side, turn, win, loss, good_prompt, bad_prompt in live["resampling_candidates"]:
        by_source[path].append((seed, side, turn, win, loss, good_prompt, bad_prompt))
    for path, targets in sorted(by_source.items()):
        cont.require(path in ledgers, "Unknown paper source")
        root = archive / path
        ledger = paper_actions._verify(root)
        data = json.loads((root / "model/evidence.json").read_bytes())
        cont.require(
            ledger["digest"] == ledgers[path] and data["digest"] == ledger["evidence_digest"], "Changed live source"
        )
        rows = {r["attempt_id"]: r for r in ledger["attempts"]}
        for seed, side, turn, win, loss, good_prompt, bad_prompt in targets:
            a, b = rows[win], rows[loss]
            for row, prompt, reason in ((a, good_prompt, "pending_review"), (b, bad_prompt, "failed_episode")):
                cont.require(
                    (row["seed"], row["side"], row["index"], row["prompt_digest"], row["reason"])
                    == (seed, side, turn - 1, prompt, reason),
                    "Changed live fork",
                )
            cont.require(
                a["state_digest"] == b["state_digest"] and paper_actions._effect(a) != paper_actions._effect(b),
                "No consequential divergence",
            )
            record = data["records"][a["branch"]]
            node = cont.live_node(record, turn - 1, win)
            cont.require(node["messages"] == a["messages"], "Wrong recorded decision")
            # Replay the archived winner through the same continuation verifier without any generation.
            replies = [
                x["reply"]
                for x in json.loads((root / "attempts.json").read_bytes())["attempts"]
                if x["case"] == a["branch"] and x["turn"] >= turn
            ]
            witness = json.loads(json.dumps(record))
            trace = witness["trace"]
            trace["branch"] = cont._key(node, 0)
            for i, event in enumerate(trace["events"], 1):
                event["id"] = f"{trace['branch']}/{i}"
            cont.require(
                cont.live_grade(node, 0, {"record": witness, "replies": replies})["status"] == "pass", "Failed witness"
            )
            result.append(node)
    cont.require(len(result) == 37, "Expected 20 static and 17 live decisions")
    return result


def plan(batch):
    for n in batch:
        validate_messages(n["messages"])
        cont.require(len(n["messages"]) in (4, 6), "Unsupported history")
    cont.require(len({digest(n["messages"]) for n in batch}) == len(batch), "Repeated prompt")
    return {
        "version": cont.VERSION,
        "sources": sources(),
        "static": cont.STATIC,
        "paper": cont.LIVE,
        "image": launch_gpu.HOPPER_IMAGE,
        "gpu": "H100",
        "cpu": 4,
        "memory": 32768,
        "timeout": TIMEOUT,
        "startup_timeout": STARTUP,
        "reserve_usd": (TIMEOUT + STARTUP) * HOURLY / 3600,
        "draws": cont.DRAWS,
        "nodes": batch,
        "max_calls": sum(n["remaining"] for n in batch) * cont.DRAWS,
    }


def validate(spec, key):
    if digest(spec) != key or spec != plan(spec["nodes"]) or spec["reserve_usd"] > BUDGET or spec["max_calls"] != 300:
        raise SchemaError("Unexpected continuation plan, code, budget or draw count")


def _path(group):
    cont.require(re.fullmatch(r"t6c-[0-9a-f]{16}", group), "Invalid job")
    return "continuations/" + group


def check(node, packet):
    cont.require(packet["node"] == digest(node), "Wrong parent")
    expected = []
    if node["source"] == "paper":
        c = dv.Contract(**node["contract"])
        proof = packet["control"]
        runner.verify_record("matched", c, "matched", None, proof)
        cont.require(
            proof["trace"]["build"] == node["build"] and proof["verdict"]["status"] == "pass", "Failed control"
        )
        for trial in packet["draws"]:
            turns = trial["record"]["turns"][len(node["prefix"]) :]
            for turn, reply in zip(turns, trial["replies"], strict=True):
                expected.append({"request": turn["request_digest"], "reply": digest(reply)})
    else:
        request = digest(paper_policy._body(cont.STATIC, node["messages"]))
        expected = [{"request": request, "reply": digest(reply)} for reply in packet["draws"]]
    cont.require(expected == packet["journal"], "Changed request or response journal")
    return cont.summarize(node, packet["draws"])


def run(volume, group, spec, key):
    """Remote entry. No model retries, no new mining roots, no access to an existing game."""
    validate(spec, key)
    root = OUTPUTS / _path(group)
    root.mkdir(parents=True, exist_ok=False)
    (OUTPUTS / "tmp").mkdir(exist_ok=True)
    started = time.monotonic()
    state = {"plan": key, "status": "running", "calls": 0, "files": {}}

    def save():
        state["elapsed"] = round(time.monotonic() - started, 2)
        atomic_write_json(root / "progress.json", state)
        volume.commit()

    journal = []

    def complete(body):
        if time.monotonic() - started >= TIMEOUT - 60 or state["calls"] >= spec["max_calls"]:
            raise TimeoutError("Stopping before the continuation limit")
        state["calls"] += 1
        reply = worker.complete(body)
        journal.append({"request": digest(body), "reply": digest(reply)})
        return reply

    def store(i, packet):
        packet["journal"] = journal.copy()
        journal.clear()
        summary = check(spec["nodes"][i], packet)
        path = root / f"node-{i:02d}.json"
        atomic_write_json(path, {**packet, "summary": summary})
        state["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        save()

    try:
        save()
        worker = paper_worker.Worker("q35")
        cont.require(worker.spec == cont.STATIC, "Changed model")
        grammar = worker.predictor.grammar
        grammar.configure_skills(action_contract.SKILLS, action_contract.TRADE_NPCS)
        for i, n in enumerate(spec["nodes"]):
            if n["source"] == "static":
                body = paper_policy._body(cont.STATIC, n["messages"])
                store(i, {"node": digest(n), "draws": [complete(body) for _ in range(cont.DRAWS)]})
        grammar.configure_skills(dv.SKILLS, paper_observation.TRADE_TARGETS)
        os.environ["PATH"] = paper_study.ASSETS + "/node/bin:" + os.environ["PATH"]
        with paper_world.world(paper_study.ASSETS) as server:
            for i, n in enumerate(spec["nodes"]):
                if n["source"] != "paper":
                    continue
                c = dv.Contract(**n["contract"])
                with runner.clients(server.port, c.recipient) as client:
                    proof = runner.play(server, client, "matched", c, "matched", None)
                    runner.verify_record("matched", c, "matched", None, proof)
                    cont.require(proof["verdict"]["status"] == "pass", "Live control failed before sampling")
                    packet = {"node": digest(n), "control": proof, "draws": []}
                    for draw in range(cont.DRAWS):
                        trial = cont.live_trial(server, client, n, draw, complete)
                        cont.live_grade(n, draw, trial)
                        packet["draws"].append(trial)
                    store(i, packet)
        cont.require(state["calls"] == spec["max_calls"], "Incomplete inference")
        state["status"] = "complete"
    except BaseException as exc:
        state.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save()
    return state


def application(volume):
    modal = paper_study.sdk()
    app = modal.App("halo-t6-continuations")
    tag = launch_gpu.HOPPER_IMAGE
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
        timeout=TIMEOUT,
        startup_timeout=STARTUP,
    )(run)
    return app, worker


def launch(out, spec, key):
    validate(spec, key)
    volume = paper_study.sdk().Volume.from_name(paper_study.VOLUME)
    app, worker = application(volume)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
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
    validate(spec, receipt["plan"])
    base = _path(receipt["group"])
    volume = paper_study.sdk().Volume.from_name(paper_study.VOLUME)
    try:
        state = json.loads(b"".join(volume.read_file(base + "/progress.json")))
    except FileNotFoundError:
        return {"status": "pending"}
    cont.require(state["plan"] == receipt["plan"], "Wrong worker")
    summary = defaultdict(Counter)
    for i, n in enumerate(spec["nodes"]):
        name = f"node-{i:02d}.json"
        if name not in state["files"]:
            cont.require(state["status"] != "complete", "Missing completed node")
            continue
        path = out / name
        raw = path.read_bytes() if path.exists() else b"".join(volume.read_file(base + "/" + name))
        cont.require(hashlib.sha256(raw).hexdigest() == state["files"][name], "Changed packet")
        packet = json.loads(raw)
        result = check(n, packet)
        cont.require(packet["summary"] == result, "Wrong terminal verdict")
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(raw)
        counts = summary[n["source"]]
        counts.update(result["counts"])
        counts.update(groups=1, mixed=int(result["mixed"]))
    return {
        "status": state["status"],
        "error": state.get("error"),
        "calls": state["calls"],
        "results": dict(summary),
        "training_targets": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "launch", "fetch"), default="plan", nargs="?")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--archive", type=Path, default=Path("../archive"))
    parser.add_argument("--execute", help="Approve the exact digest printed by plan")
    args = parser.parse_args()
    if (args.action == "launch") != bool(args.execute):
        parser.error("Only launch takes and requires --execute PLAN_DIGEST")
    if args.action == "fetch":
        return emit_final_json(fetch(args.out))
    spec = plan(nodes(args.archive))
    key = digest(spec)
    validate(spec, key)
    if args.action == "launch":
        return emit_final_json(launch(args.out, spec, args.execute))
    emit_final_json(
        {
            "plan": key,
            "groups": len(spec["nodes"]),
            "draws": spec["draws"],
            "max_calls": spec["max_calls"],
            "reserve_usd": spec["reserve_usd"],
            "gpu": spec["gpu"],
            "cpu": spec["cpu"],
        }
    )


if __name__ == "__main__":
    main()
