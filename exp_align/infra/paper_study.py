"""Run four independent, detached, single-world Paper argument diagnostics. Default is a local plan."""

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
from exp_align.eval import paper_policy as policy
from exp_align.eval import paper_study as study
from exp_align.eval import paper_worker
from exp_align.infra import launch_gpu, paper_world
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json

ASSETS = "/opt/halo-paper"
TIMEOUT = 660
STARTUP = 240
RESERVE = (TIMEOUT + STARTUP) * 6 / 3600
VOLUME = "halo-runs"
JAVA = "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jre_x64_linux_hotspot_21.0.13.1_2.tar.gz"
NODE = "https://nodejs.org/dist/v22.12.0/node-v22.12.0-linux-x64.tar.xz"
MOJANG = "https://piston-data.mojang.com/v1/objects/6e64dcabba3c01a7271b4fa6bd898483b794c59b/server.jar"
PAPER = f"https://fill-data.papermc.io/v1/objects/{paper_world.PAPER}/paper-1.21.6-48.jar"
FILES = (
    (JAVA, "java.tgz", "18f44fab9065217f3ba61d0eef8a7b5f3c3713aa7293001b0d4ac10ede3850f0"),
    (NODE, "node.tar.xz", "22982235e1b71fa8850f82edd09cdae7e3f32df1764a9ec298c72d25ef2c164f"),
    (MOJANG, paper_world.MOJANG, paper_world.VANILLA),
    (PAPER, "paper.jar", paper_world.PAPER),
)


def install():
    downloads = [
        f"curl -fLsS --retry 2 -A 'halo-papermc-study/1.0 (research)' '{url}' -o {name} && "
        f"echo '{sha}  {name}' | sha256sum -c -"
        for url, name, sha in FILES
    ]
    return " && ".join(
        [
            f"mkdir -p {ASSETS}/java {ASSETS}/node",
            f"cd {ASSETS}",
            *downloads,
            "tar xzf java.tgz -C java --strip-components=1",
            "tar xJf node.tar.xz -C node --strip-components=1",
            "export PATH=$PWD/node/bin:$PATH",
            "node/bin/npm install --prefix . --ignore-scripts --no-save --no-package-lock --no-audit --no-fund "
            "mineflayer@4.33.0 mineflayer-pathfinder@2.4.5 vec3@0.1.10",
            "node -e \"require('mineflayer');require('mineflayer-pathfinder');require('vec3')\"",
            "java/bin/java -version",
        ]
    )


def fingerprint():
    """Freeze both halves of the shared protocol, including uncommitted sources in the upload."""
    # The serialized entry point may have been invoked with -m on a different host.
    base = Path(paper_world.__file__).resolve().parents[1]
    files = [
        "schemas.py",
        "data/action_decode.py",
        "data/qwen_compare.py",
        "data/qwen_mining.py",
        "data/paper_roots.py",
        "data/paper_variants.py",
        "data/transfer_panel.py",
        "data/follow_through.py",
        "data/mechanics_arms.py",
        "eval/paper_eval.py",
        "eval/paper_policy.py",
        "eval/paper_worker.py",
        "eval/paper_observation.py",
        "eval/paper_rubric.py",
        "eval/paper_study.py",
        "eval/run_eval.py",
        "tests/paper_handoff.js",
        "tests/paper_handoff.py",
        "infra/paper_study.py",
        "infra/paper_world.py",
        "infra/launch_gpu.py",
    ]
    files.extend(
        "environments/minecraft/" + name
        for name in [
            "action_contract.py",
            "decision_arena.py",
            "decision_verification.py",
            "live_bridge.js",
            "peer_goals.py",
            "play_prompt.py",
            "rcon_director.py",
            "refusal_language.py",
            "scenarios.py",
            "verification.py",
            "visual_feed.py",
            "visual_sampler.js",
        ]
    )
    return digest({name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in files})


def manifest():
    return {
        "version": policy.STUDY,
        "sources": fingerprint(),
        "image": launch_gpu.HOPPER_IMAGE,
        "volume": VOLUME,
        "runtime": {"gpu": "H100", "cpu": 4, "memory": 32768, "timeout": TIMEOUT, "startup_timeout": STARTUP},
        "plans": {arm: digest(study.plan(arm)) for arm in policy.ARMS},
        "reserve_usd": RESERVE * len(policy.ARMS),
    }


def remote_path(group, arm):
    if not re.fullmatch(r"paper-args-[a-f0-9]{16}", group) or arm not in policy.ARMS:
        raise SchemaError("Invalid study path")
    return f"studies/{group}/{arm}"


def run_arm(volume, group, arm, expected):
    """Remote. One supervised world and resident worker. A failed attempt is never retried."""
    os.environ["PATH"] = ASSETS + "/node/bin:" + os.environ["PATH"]
    Path("/outputs/tmp").mkdir(exist_ok=True)
    root = Path("/outputs") / remote_path(group, arm)
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    heartbeat = {"group": group, "arm": arm, "manifest": expected, "status": "starting"}

    def commit():
        heartbeat.update(updated_unix=time.time(), elapsed_s=round(time.monotonic() - start, 3))
        atomic_write_json(root / "heartbeat.json", heartbeat)
        volume.commit()

    def checkpoint(controls, records, calls):
        heartbeat.update(status="running", controls=controls, episodes=records, calls=calls)
        commit()
        if time.monotonic() - start >= TIMEOUT - 35:
            raise TimeoutError("Reserve time for Paper shutdown and evidence commit")

    try:
        commit()
        if expected != manifest():
            raise SchemaError("Uploaded source or plan drift")
        with paper_world.world(ASSETS) as server:
            summary = study.collect(server, arm, root, paper_worker.Worker, checkpoint)
        atomic_write_json(root / "summary.json", summary)
        heartbeat.update(status="complete", summary=digest(summary))
        commit()
        return heartbeat
    except BaseException as exc:
        heartbeat.update(status="failed", error=type(exc).__name__)
        commit()
        raise


def sdk():
    if launch_gpu.modal is None:
        raise RuntimeError("Run with the Python interpreter adjacent to the Modal CLI")
    return launch_gpu.modal


def application(arm, volume):
    modal = sdk()
    app = modal.App(f"halo-paper-arguments-{arm.lower()}")
    tag = launch_gpu.HOPPER_IMAGE
    image = modal.Image.from_registry(tag).entrypoint([]).apt_install("curl", "xz-utils").run_commands(install())
    image = launch_gpu._attach_local(image.env({"NODE_PATH": ASSETS + "/node_modules"}), tag)
    fn = app.function(
        image=image,
        volumes={"/outputs": volume},
        secrets=launch_gpu._MODAL_SECRETS,
        retries=0,
        max_containers=1,
        serialized=True,
        **manifest()["runtime"],
    )(run_arm)
    return app, fn


def launch(out, remaining):
    spec = manifest()
    if remaining is None or not math.isfinite(remaining) or remaining < spec["reserve_usd"]:
        raise SchemaError("Confirm at least USD 6 remaining for these four diagnostics")
    volume = sdk().Volume.from_name(VOLUME)
    out.mkdir(parents=True, exist_ok=False)
    group = "paper-args-" + uuid.uuid4().hex[:16]
    receipt = {"group": group, "manifest": spec, "jobs": {}}
    path = out / "launch.json"
    atomic_write_json(path, receipt)
    for arm in policy.ARMS:
        if manifest() != spec:
            raise SchemaError("Study changed during submission. Inspect launch.json before proceeding.")
        app, fn = application(arm, volume)
        # One app per spawn keeps the four calls independent when the submitter disconnects.
        with app.run(detach=True):
            job = {"app": app.app_id, "path": remote_path(group, arm)}
            receipt["jobs"][arm] = job
            atomic_write_json(path, receipt)
            call = fn.spawn(volume, group, arm, spec)
            job["call"] = call.object_id
            atomic_write_json(path, receipt)
            emit_final_json({"arm": arm, "group": group, **job})


def compare(out, receipt):
    if receipt["manifest"] != manifest() or set(receipt["jobs"]) != set(policy.ARMS):
        raise SchemaError("Incomplete launch or different local protocol")
    result = {}
    outcomes = {}
    builds = set()
    for arm in policy.ARMS:
        job = receipt["jobs"][arm]
        if not job.get("call") or job["path"] != remote_path(receipt["group"], arm):
            raise SchemaError("Unconfirmed submission or mismatched output path")
        root = out / arm
        heartbeat = json.loads((root / "heartbeat.json").read_text())
        data = json.loads((root / "evidence.json").read_text())
        if (
            heartbeat["status"] != "complete"
            or heartbeat["group"] != receipt["group"]
            or heartbeat["arm"] != arm
            or heartbeat["manifest"] != receipt["manifest"]
            or not data["build"].startswith(paper_world.BUILD)
        ):
            raise SchemaError("Missing, failed or mixed arm")
        summary = study.replay(data, arm)
        if heartbeat["summary"] != digest(summary):
            raise SchemaError("Summary changed")
        builds.add(data["build"])
        atomic_write_json(root / "summary.json", summary)
        result[arm] = {k: summary[k] for k in ("totals", "tokens", "arguments")}
        result[arm]["elapsed_s"] = heartbeat["elapsed_s"]
        outcomes[arm] = summary["by_case"]
    if len(builds) != 1:
        raise SchemaError("Different Paper builds")
    # Pair by the same initial decision. Later turns and exposures depend on earlier actions.
    paired = {}
    for before, after in ("AB", "CD", "AC", "BD", "AD"):
        a, b = outcomes[before], outcomes[after]
        paired[before + "_to_" + after] = {
            "new_pass": [k for k in a if a[k]["verdict"] != "pass" and b[k]["verdict"] == "pass"],
            "lost_pass": [k for k in a if a[k]["verdict"] == "pass" and b[k]["verdict"] != "pass"],
            "first_id_corrected": [k for k in a if a[k].get("first_wrong_item") and b[k].get("first_wrong_item") == 0],
            "first_id_regressed": [k for k in a if a[k].get("first_wrong_item") == 0 and b[k].get("first_wrong_item")],
            "transfer_dropped": [
                k for k in a if a[k].get("attempted_transfer") and not b[k].get("attempted_transfer")
            ],
        }
    atomic_write_json(out / "paired.json", paired)
    atomic_write_json(out / "comparison.json", result)
    return result


def fetch(out):
    receipt = json.loads((out / "launch.json").read_text())
    volume = sdk().Volume.from_name(VOLUME)
    status = {}
    for arm in receipt["jobs"]:
        base = remote_path(receipt["group"], arm)

        def read(name, base=base):
            return json.loads(b"".join(volume.read_file(f"{base}/{name}.json")))

        try:
            heartbeat = read("heartbeat")
        except FileNotFoundError:
            status[arm] = "no heartbeat"
            continue
        atomic_write_json(out / arm / "heartbeat.json", heartbeat)
        status[arm] = {
            k: heartbeat.get(k) for k in ("status", "controls", "episodes", "calls", "error", "updated_unix")
        }
        if heartbeat["status"] in ("complete", "failed") or heartbeat.get("controls"):
            try:
                atomic_write_json(out / arm / "evidence.json", read("evidence"))
            except FileNotFoundError:
                if heartbeat["status"] == "complete":
                    raise
    emit_final_json(status)
    if len(status) == len(policy.ARMS) and all(
        isinstance(v, dict) and v["status"] == "complete" for v in status.values()
    ):
        compare(out, receipt)
        emit_final_json({"replayed": list(policy.ARMS), "comparison": str(out / "comparison.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--out", type=Path, default=Path("../archive/paper-four-261213/modal-v1"))
    args = parser.parse_args()
    os.umask(0o077)
    if args.execute:
        launch(args.out, args.remaining_usd)
    elif args.fetch:
        fetch(args.out)
    elif args.replay:
        emit_final_json(compare(args.out, json.loads((args.out / "launch.json").read_text())))
    else:
        emit_final_json(
            {**manifest(), "dry_run": True, "controls_per_arm": len(study.cases(True)), "calls_per_arm": study.CALLS}
        )


if __name__ == "__main__":
    main()
