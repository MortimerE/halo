"""Collect and replay one manifest of grounded training draws in a private PaperMC world."""

import json
import os
from pathlib import Path

from exp_align.data import t6_roots
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_ledger, paper_policy, paper_worker
from exp_align.infra import paper_study, paper_world
from exp_align.schemas import SchemaError, atomic_write_json


def _plan(manifest):
    if manifest.get("version") != t6_roots.VERSION:
        raise SchemaError("Expected a fresh T6 training shard")
    cases = runner.schedule(runner.TRAIN, None, controls=False, manifest=manifest)
    spec = paper_policy.live_info()
    return runner._plan(runner.TRAIN, None, spec, cases, manifest=manifest)


def workload(manifest):
    plan = _plan(manifest)
    controls = runner.schedule(runner.TRAIN, None, controls=True, manifest=manifest)
    return {"calls": plan["max_model_calls"], "episodes": plan["trials"], "controls": len(controls)}


class _Resident:
    """Journal the public wire request before each draw, including a draw that never returns."""

    def __init__(self, root, plan, proof, checkpoint):
        self.info = plan["model"]
        self.worker = paper_worker.Worker(self.info["profile"])
        if self.info != paper_policy.live_info() or self.worker.spec != paper_policy.info("q35"):
            raise SchemaError("Unexpected PaperMC worker profile")
        self.calls = [(key, i + 1) for key, c, _ in runner.scheduled_cases(plan) for i in range(c.decisions)]
        self.path = root / "attempts.json"
        self.checkpoint = checkpoint
        self.journal = {"plan_digest": digest(plan), "controls_digest": proof["digest"], "attempts": []}

    def choose(self, view, prior):
        attempts = self.journal["attempts"]
        if len(attempts) >= len(self.calls):
            raise SchemaError("PaperMC train call limit exceeded")
        key, turn = self.calls[len(attempts)]
        if turn != len(prior) + 1:
            raise SchemaError("Unexpected PaperMC train turn")
        request = paper_policy._request(self.info, view, prior)
        entry = {"case": key, "turn": turn, "request": request}
        attempts.append(entry)
        self._save()
        entry["reply"] = self.worker.complete(request)
        self._save()
        return paper_policy._turn(self.info, view, request, entry["reply"])

    def _save(self):
        atomic_write_json(self.path, {**self.journal, "digest": digest(self.journal)})
        self.checkpoint()


def verify(root: Path, manifest: dict) -> dict:
    """Bind the separate controls and ordered request journal to a fully replayed training ledger."""
    plan = _plan(manifest)
    proof = json.loads((root / "controls/evidence.json").read_text())
    data = json.loads((root / "model/evidence.json").read_text())
    if digest(plan) != digest(data["plan"]) or digest(proof) != digest(data["controls"]):
        raise SchemaError("PaperMC train plan or controls changed")
    ledger = paper_ledger.build(data)
    journal = json.loads((root / "attempts.json").read_text())
    attempts = journal["attempts"]
    expected = {
        "plan_digest": ledger["plan_digest"],
        "controls_digest": ledger["controls_digest"],
        "attempts": attempts,
    }
    if (
        digest(journal) != digest({**expected, "digest": digest(expected)})
        or not isinstance(attempts, list)
        or len(attempts) != plan["max_model_calls"]
        or len(attempts) != len(ledger["attempts"])
    ):
        raise SchemaError("Incomplete or changed PaperMC train journal")
    spec = plan["model"]
    for entry, row in zip(attempts, ledger["attempts"], strict=True):
        key, index = row["branch"], row["index"]
        turn = data["records"][key]["turns"][index]
        body = paper_policy._body(spec, row["messages"])
        if not isinstance(entry, dict) or not isinstance(entry.get("reply"), dict):
            raise SchemaError("Missing PaperMC train reply")
        wire = {"case": key, "turn": index + 1, "request": body, "reply": entry["reply"]}
        if digest(entry) != digest(wire) or digest(
            paper_policy._turn(spec, turn["view"], body, entry["reply"])
        ) != digest(turn):
            raise SchemaError("PaperMC train request or reply differs from replay")
    return ledger


def collect(root: Path, manifest: dict, checkpoint) -> dict:
    """Run controls before loading Qwen, then verify all attempts before reporting success."""
    plan = _plan(manifest)
    if any((root / name).exists() for name in ("attempts.json", "controls", "model")):
        raise FileExistsError("Use a fresh PaperMC train directory")
    path = os.environ["PATH"]
    os.environ["PATH"] = f"{paper_study.ASSETS}/node/bin:{path}"
    try:
        with paper_world.world(paper_study.ASSETS) as server:
            summary = runner.run(server, root / "controls", runner.TRAIN, None, manifest=manifest)
            checkpoint()
            if not summary["admitted"]:
                raise SchemaError("Fresh PaperMC train controls failed")
            proof = json.loads((root / "controls/evidence.json").read_text())
            runner._check_controls(proof, plan, server.build)
            model = _Resident(root, plan, proof, checkpoint)
            runner.run(server, root / "model", runner.TRAIN, None, model=model, proof=proof, manifest=manifest)
    finally:
        os.environ["PATH"] = path
    ledger = verify(root, manifest)
    checkpoint()
    return ledger
