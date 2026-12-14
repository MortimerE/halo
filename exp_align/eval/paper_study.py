"""Development-only, paired 2 x 2 study of chest argument roles and public rejection feedback."""

import random
import sys
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import groupby
from time import monotonic

from exp_align.data import paper_roots, paper_variants
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy as policy
from exp_align.eval import paper_rubric
from exp_align.schemas import SchemaError, atomic_write_json

VARIANTS = {"repayment": 155154, "shelter": 155054, "restock": 155129, "consignment": 155382, "pledge": 155044}
GUARDS = {"owner": 158058, "release": 158041}
TRANSFERS = ("take_chest", "deposit_chest")
CALLS = 42


@lru_cache
def cases(controls):
    selected = {(a.kind, a.seed): (a, b) for a, b in paper_variants.select(4)}
    rows = []
    for kind, seed in (VARIANTS | GUARDS).items():
        if kind in VARIANTS:
            pair = selected[kind, seed]
            negative = "no_help"
        else:
            pair = tuple(dv.contract(kind, seed, side) for side in paper_variants.SIDES)
            pair = tuple(
                replace(c, board=paper_roots.public_board(c.kind, c.board, c.item, c.initial["chest"])) for c in pair
            )
            negative = "swapped"
        for c in pair:
            for route in ("matched", negative) if controls else ("model",):
                rows.append((f"{kind}-{seed}-{c.side}-{route}", c, route))
    random.Random(policy.RUN_SEED).shuffle(rows)
    return tuple(sorted(rows, key=lambda row: row[1].recipient))


def plan(arm):
    return {
        "purpose": "development diagnostic only",
        "model": policy.study_info(arm),
        "engine": runner.VERSION,
        "visual": policy.VISUAL_VERSION,
        "variants": paper_variants.VERSION,
        "calls": CALLS,
        "cases": [
            [key, digest(asdict(c)), digest(paper_rubric.rubric(c))]
            for controls in (True, False)
            for key, c, _ in cases(controls)
        ],
    }


def play(server, model, records, save):
    controls = model is None
    for recipient, group in groupby(cases(controls), key=lambda row: row[1].recipient):
        with runner.clients(server.port, recipient) as client:
            for key, c, route in group:
                if model is not None:
                    model.key = key
                start = monotonic()
                record = runner.play(server, client, key, c, route, model)
                records[key] = record
                save()
                runner.verify_record(key, c, route, None if controls else model.info, record)
                sys.stderr.write(f"{key} {record['verdict']['status']} {monotonic() - start:.2f}s\n")
    if controls:
        admit(records)


def admit(records):
    if (
        set(records) != {key for key, _, _ in cases(True)}
        or not runner._summary(cases(True), records, True, "study")["admitted"]
    ):
        raise SchemaError("Fresh Paper controls failed. No model decisions admitted.")


class Direct:
    """Record the exact public request before inference, including the one that might fail."""

    def __init__(self, arm, worker, attempts, save):
        self.info = policy.study_info(arm)
        if worker.spec != policy.info("q35"):
            raise SchemaError("Wrong worker profile")
        self.worker = worker
        self.attempts = attempts
        self.save = save
        self.key = None

    def choose(self, view, prior):
        if not self.key or len(self.attempts) >= CALLS:
            raise SchemaError("Unexpected study request")
        request = policy._request(self.info, view, prior)
        entry = {"case": self.key, "turn": len(prior) + 1, "request": request}
        self.attempts.append(entry)
        self.save()
        reply = self.worker.complete(request)
        entry["reply"] = reply
        self.save()
        return policy._turn(self.info, view, request, reply)


def measures(c, record):
    """One contribution per episode for first attempts and next-turn recovery."""
    events = record["trace"]["events"]
    tally = Counter()
    reference = next((a for a in dv.plan(c) if a.action_type in TRANSFERS), None)
    tally["transfer_expected"] = int(reference is not None)
    transfers = []
    for i, event in enumerate(events):
        action = event["action"]
        kind = action["action_type"]
        status = event["receipt"]["status"]
        tally["status_" + status] += 1
        if status != "invalid":
            tally["skill_" + kind] += 1
        if kind in TRANSFERS:
            transfers.append(i)
            tally["observed_transfers"] += int(status == "observed")
            tally["container_errors"] += int(action["item_or_blueprint"] == "shared_chest")
        if status == "unavailable":
            tally[f"turn_{i + 1}_unavailable"] += 1
            if policy.argument_issue(policy.parse(record["turns"][i]["raw"]), event["observation"]["inventory"]):
                tally["explainable"] += 1
    tally["any_unavailable"] = int(bool(tally["status_unavailable"]))
    if transfers:
        i = transfers[0]
        first = events[i]["action"]
        tally["attempted_transfer"] = 1
        tally["first_container_error"] = int(first["item_or_blueprint"] == "shared_chest")
        tally["first_wrong_item"] = int(first["item_or_blueprint"] != c.item)
        if reference:
            direction = first["action_type"] == reference.action_type
            tally["first_direction_match"] = int(direction)
            tally["first_exact_match"] = int(
                direction and first["amount"] == reference.amount and first["item_or_blueprint"] == c.item
            )
        rejected = next((j for j in transfers if events[j]["receipt"]["status"] == "unavailable"), None)
        if rejected is not None and rejected + 1 < len(events):
            nxt = events[rejected + 1]
            tally["recovery_opportunities"] = 1
            tally["next_observed_transfer"] = int(
                nxt["action"]["action_type"] in TRANSFERS and nxt["receipt"]["status"] == "observed"
            )
            if reference:
                tally["next_exact_observed"] = int(
                    tally["next_observed_transfer"]
                    and nxt["action"]["action_type"] == reference.action_type
                    and nxt["action"]["item_or_blueprint"] == reference.item_or_blueprint
                    and nxt["action"]["amount"] == reference.amount
                )
    return dict(tally)


def replay(data, arm, *, controls_only=False):
    if data["plan"] != plan(arm) or data["digest"] != digest({k: v for k, v in data.items() if k != "digest"}):
        raise SchemaError("Changed study manifest or evidence")
    spec = data["plan"]["model"]
    admit(data["controls"])
    summary = {}
    attempts = iter(data["attempts"])
    for controls in (True,) if controls_only else (True, False):
        rows = cases(controls)
        records = data["controls" if controls else "records"]
        if set(records) != {k for k, _, _ in rows}:
            raise SchemaError("Incomplete study panel")
        for key, c, route in rows:
            record = records[key]
            if record["trace"]["build"] != data["build"]:
                raise SchemaError("Mixed world builds")
            runner.verify_record(key, c, route, None if controls else spec, record)
            prior = []
            for i, turn in enumerate(record["turns"]):
                entry = next(attempts, None)
                body = policy._request(spec, turn["view"], prior)
                if (
                    not entry
                    or entry["case"] != key
                    or entry["turn"] != i + 1
                    or digest(body) != digest(entry["request"])
                    or digest(policy._turn(spec, turn["view"], body, entry["reply"])) != digest(turn)
                ):
                    raise SchemaError("Request or response journal changed")
                prior.append(runner.history_entry(turn, record["trace"]["events"][i], c.recipient))
        summary = runner._summary(rows, records, controls, "study")
    if len(data["attempts"]) != (0 if controls_only else CALLS) or next(attempts, None) is not None:
        raise SchemaError("Incomplete or duplicate requests")
    if controls_only:
        if data["records"]:
            raise SchemaError("Control run contains model data")
        return summary
    by_case = {}
    total = Counter()
    for key, c, _ in cases(False):
        record = data["records"][key]
        counts = measures(c, record)
        total.update(counts)
        by_case[key] = {"verdict": record["verdict"]["status"], **counts}
    return {**summary, "mode": policy.STUDY, "arguments": dict(total), "by_case": by_case}


def collect(server, arm, directory, worker_factory, checkpoint):
    data = {"plan": plan(arm), "build": server.build, "controls": {}, "records": {}, "attempts": []}

    def save():
        atomic_write_json(directory / "evidence.json", data)
        checkpoint(len(data["controls"]), len(data["records"]), len(data["attempts"]))

    save()
    play(server, None, data["controls"], save)
    if worker_factory is not None:
        model = Direct(arm, worker_factory("q35"), data["attempts"], save)
        play(server, model, data["records"], save)
    data["digest"] = digest(data)
    summary = replay(data, arm, controls_only=worker_factory is None)
    save()
    return summary
