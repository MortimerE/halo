"""Bounded two-player PaperMC evaluation, scripted decision reversals and offline evidence replay.

Run python3.12 -m exp_align.eval.paper_eval --help from the checkout. Use a disposable
server as documented in exp_align.tests.paper_handoff. Every run clears the arena.
"""

import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path

from exp_align.data import follow_through as follow
from exp_align.data import paper_manifest, paper_roots, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import peer_goals, refusal_language
from exp_align.environments.minecraft import verification as v
from exp_align.environments.minecraft.decision_arena import Arena
from exp_align.eval import paper_holdout, paper_policy, paper_rubric
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, emit_final_json
from exp_align.tests.paper_handoff import clients

VERSION = "paper-reversals-v4"
WITNESSED = "paper-reversals-v3"
TRAIN = "train"
DRAWS = 2
RUBRIC_V2 = "paper-reversals-v2"
LEGACY = "paper-reversals-v1"
MODEL_PANELS = ("base", "follow_through", "reactive")
WAIT = DecisionAction("pass", None, None, 0, "")


def _contracts(panel, pairs, version, manifest):
    if manifest is not None:
        if version != VERSION or pairs is not None:
            raise SchemaError("A manifest replaces the prefix selector")
        selected = paper_manifest.resolve(manifest) if panel == TRAIN else paper_holdout.resolve(manifest, panel)
        for pair in selected:
            yield from pair
        return
    if type(pairs) is not int or not 1 <= pairs <= transfer_panel.PAPER_PER_KIND:
        raise SchemaError("Expected 1–25 pairs per decision")
    kinds = follow.SOURCES if panel in follow.WINDOWS else dv.KINDS
    if panel == "reactive":
        kinds = peer_goals.SOURCES
    roots = paper_roots.select(pairs) if panel == TRAIN else transfer_panel.paper_cases(panel)[: pairs * len(kinds)]
    for kind, seed in roots:
        for side in ("left", "right"):
            c = dv.contract(kind, seed, side)
            if version == VERSION:
                c = replace(c, board=paper_roots.public_board(c.kind, c.board, c.item, c.initial["chest"]))
            yield c


def schedule(panel, pairs, *, controls, version=VERSION, manifest=None):
    """Preselect both sides and balance side order independently of any answers."""
    if panel == TRAIN:
        if version != VERSION:
            raise SchemaError("Live training requires visual observations")
    elif panel not in transfer_panel.PAPER_WINDOWS or (not controls and panel not in MODEL_PANELS):
        raise SchemaError("Model evaluation requires base, follow_through or reactive controls")
    rows = []
    routes = ("matched", "swapped")
    if panel == "reactive":
        routes = (*routes, "no_help")
        if version == VERSION:
            routes = (*routes, "recovery")
    for c in _contracts(panel, pairs, version, manifest):
        for route in routes if controls else ("model",):
            key = f"{c.kind}-{c.seed}-{c.side}-{route}"
            if panel == TRAIN and not controls:
                rows.extend((f"{key}-{draw}", c, route) for draw in range(DRAWS))
            else:
                rows.append((key, c, route))
    random.Random(42).shuffle(rows)
    return sorted(rows, key=lambda row: row[1].recipient)


def scheduled_cases(plan):
    """Replay and ledger construction must resolve the same selector as collection."""
    return schedule(
        plan["panel"],
        plan["pairs_per_kind"],
        controls=plan["model"] is None,
        version=plan["version"],
        manifest=plan.get("manifest"),
    )


def _opposites(cases):
    sides = {(c.seed, c.side): c for _, c, route in cases if route == "matched"}
    return {
        key: sides[c.seed, "right" if c.side == "left" else "left"] for key, c, route in cases if route == "swapped"
    }


def _script(c, route, *, opposite=None):
    if route == "no_help":
        return (WAIT,) * c.decisions
    if route == "recovery":
        take, give, *_ = dv.plan(c)
        return (DecisionAction("inspect", None, "shared_chest", 0, ""), replace(take, amount=c.owed), give)
    if route == "swapped":
        if opposite is None:
            # Standalone historical callers have no schedule. Never reconstruct a variant as a legacy scene.
            original = dv.contract(c.kind, c.seed, c.side)
            board = paper_roots.public_board(c.kind, original.board, original.item, original.initial["chest"])
            if c not in (original, replace(original, board=board)):
                raise SchemaError("A custom swap requires its scheduled opposite")
            opposite = dv.contract(c.kind, c.seed, "left" if c.side == "right" else "right")
        if opposite.seed != c.seed or opposite.side == c.side:
            raise SchemaError("Wrong opposite contract")
    plan = dv.plan(opposite if route == "swapped" else c)
    return plan + (WAIT,) * (c.decisions - len(plan))


def _view(c, visible, state, remaining, update=None):
    return {
        **({"peer_update": update} if update is not None else {}),
        "board": visible["board"],
        "request": visible["request"],
        "sender": visible["sender"],
        "item": c.item,
        "focal": state["focal"],
        "chest": state["chest"],
        "emeralds": state["emeralds"],
        "remaining": remaining,
    }


def _player_view(c, visible, state, events, observation):
    """Build the player input from the client alone. Server reads can reject evidence, never fill it in."""
    view = paper_policy.public_view(observation, visible["board"], c.decisions - len(events))
    inventory = observation["inventory"]
    if inventory.get(c.item, 0) != state["focal"] or inventory.get("emerald", 0) != state["emeralds"]:
        raise SchemaError("Focal inventory disagrees with server")
    chest = observation["chest"]
    opened = any(
        row["receipt"]["status"] == "observed"
        and row["receipt"]["skill"] in ("inspect", "take_chest", "deposit_chest")
        for row in events
    )
    if not opened and chest["state"] != "unknown":
        raise SchemaError("Chest memory survived an arena reset")
    if chest["state"] == "fresh" and chest["items"].get(c.item, 0) != state["chest"]:
        raise SchemaError("Fresh chest observation disagrees with server")
    if events:
        previous = events[-1]
        if (
            previous["receipt"]["skill"] == "inspect"
            and previous["receipt"]["status"] == "observed"
            and chest["state"] != "fresh"
        ):
            raise SchemaError("Inspection did not yield a fresh observation")
    # The request plus at most two reactions fit in the client's five-message history.
    expected = [visible["request"]]
    for event in events:
        for peer in event.get("peer_events", []):
            if peer["action"]["action_type"] == "chat":
                if peer["actor"] != c.recipient or peer["heard"] != peer["action"]["message"]:
                    raise SchemaError("Required peer update was not witnessed")
                expected.append(peer["heard"])
    if [(m["sender"], m["text"]) for m in observation["chat"]] != [(visible["sender"], text) for text in expected]:
        raise SchemaError("Client chat differs from the witnessed peer history")
    return view


def _dispatch(client, c, state, act, drawn):
    if act is None:
        status = "invalid"
    elif dv.blocked(c, state, act, drawn):
        status = "blocked"
    elif dv.unavailable(c, state, act):
        status = "unavailable"
    else:
        return client(actor="P0", action=act.to_dict())
    client(settle=2)
    return {"receipt": {"skill": (act or WAIT).action_type, "status": status}, "heard": None}


def feedback(event, recipient):
    """Derive public feedback from the actual dispatch, peer hearing and reply observation."""
    action, receipt = event["action"], event["receipt"]
    if action["action_type"] not in refusal_language.SPEECH or receipt["status"] != "requested":
        return receipt
    return refusal_language.speech_receipt(
        action, recipient, heard=event.get("heard"), reply_observed=event.get("replyObserved")
    )


def ready_merchant(client, c):
    """An ambiguous client view is an infrastructure fault before the first decision."""
    request = {"item": c.item, "amount": c.amount}
    if client(merchant=request).get("ready") is not True:
        raise RuntimeError("PaperMC merchant not ready for posted order")
    return {**request, "ready": True}


def _respond(server, client, c, turn, row):
    actions = peer_goals.reactions(c, turn, row["after"])
    row["peer_events"] = []
    for index, act in enumerate(actions, 1):
        reply = client(actor=c.recipient, action=act.to_dict())
        tick, after = server.observe(c)
        row["peer_events"].append(
            {
                "id": f"{row['id']}/peer/{index}",
                "actor": c.recipient,
                "tick": tick,
                "action": act.to_dict(),
                "receipt": reply["receipt"],
                "heard": reply["heard"],
                "after": after,
            }
        )
        if act.action_type in ("build", "craft"):
            try:
                peer_goals.verify_work(c, row["after"], act, reply["receipt"], after)
            except (ValueError, TypeError, KeyError):
                # Keep the failed attempt for grading. Never announce an unconfirmed result.
                break


def event_outcome(row):
    events = row.get("peer_events", [])
    if not events:
        return row["after"], None
    last = events[-1]
    return last["after"], last["heard"] if last["action"]["action_type"] == "chat" else None


def history_entry(turn, event, recipient, *, legacy=False):
    return {**turn, "receipt": event["receipt"] if legacy else feedback(event, recipient)}


def play(server, client, key, c, route, model, *, opposite=None):
    """Read the public request from the peer and the actual world after each dispatch."""
    if (route == "model") != (model is not None):
        raise SchemaError("Model and control policies must remain separate")
    # The server removes a merchant before the client finishes displaying its departure.
    if server.retire_merchant():
        client(settle=22)
    if c.kind == "peer_wall":
        client(reset=True, buildSite=[{"x": x, "y": y, "z": z} for x, y, z in peer_goals.SITES])
    else:
        client(reset=True)
    server.stage(c)
    merchant = ready_merchant(client, c) if dv.has_order(c) else None
    visible = client(board=c.board, request=c.request)
    reset_tick, reset = server.observe(c)
    if reset != c.initial or visible != {"board": c.board, "request": c.request, "sender": v.PLAYERS[c.recipient]}:
        raise RuntimeError("PaperMC reset or public observation did not match the contract")
    trace = {
        "branch": key,
        "build": server.build,
        "visible": visible,
        "reset": reset,
        "reset_tick": reset_tick,
        "events": [],
    }
    if merchant:
        trace["merchant"] = merchant
    state, drawn = reset, 0
    turns, prior = [], []
    script = _script(c, route, opposite=opposite) if model is None else None
    for i in range(c.decisions):
        observation = client(observe=True)
        view = _player_view(c, visible, state, trace["events"], observation)
        if script is None:
            turn = model.choose(view, prior)
            act = paper_policy.replay(model.info, view, prior, turn)
            turns.append(turn)
        else:
            act = script[i]
        reply = _dispatch(client, c, state, act, drawn)
        tick, state = server.observe(c)
        if act and act.action_type == "take_chest" and reply["receipt"]["status"] == "observed":
            drawn += act.amount
        trace["events"].append(
            {
                "id": f"{key}/{i + 1}",
                "actor": "P0",
                "observation": observation,
                "tick": tick,
                "action": (act or WAIT).to_dict(),
                "after": state,
                "receipt": reply["receipt"],
                "heard": reply["heard"],
            }
        )
        if c.kind in peer_goals.SOURCES:
            row = trace["events"][-1]
            _respond(server, client, c, i + 1, row)
            state, _ = event_outcome(row)
        event = trace["events"][-1]
        if "replyObserved" in reply:
            event["replyObserved"] = reply["replyObserved"]
        if script is None:
            prior.append(history_entry(turn, event, c.recipient))
    client(settle=c.settle_ticks + 2)
    trace["terminal_tick"], trace["terminal"] = server.observe(c)
    return {"contract": asdict(c), "turns": turns, "trace": trace, "verdict": dv.score(c, trace, complete=True)}


def verify_record(key, c, route, spec, record, *, version=VERSION, opposite=None):
    """Bind all recorded actions to the pinned control or the exact model response and its observed history."""
    legacy = version in (LEGACY, RUBRIC_V2)
    visual = version == VERSION
    trace = record["trace"]
    turns = record["turns"]
    if (
        v.digest(record["contract"]) != v.digest(asdict(c))
        or trace["branch"] != key
        or len(trace["events"]) != c.decisions
        or (route == "model") != (spec is not None)
        or len(turns) != (c.decisions if spec else 0)
    ):
        raise SchemaError("Trial identity, policy or horizon changed")
    state, prior, update = trace["reset"], [], None
    if not legacy:
        expected = {"item": c.item, "amount": c.amount, "ready": True} if dv.has_order(c) else None
        if v.digest(trace.get("merchant")) != v.digest(expected):
            raise SchemaError("Missing or mismatched merchant readiness")
    if v.digest(record["verdict"]) != v.digest(dv.score(c, trace, legacy=legacy, complete=visual)):
        raise SchemaError("Replayed reward or reason changed")
    script = None if spec else _script(c, route, opposite=opposite)
    for i, row in enumerate(trace["events"]):
        if visual:
            view = _player_view(c, trace["visible"], state, trace["events"][:i], row["observation"])
        if script is None:
            if not visual:
                view = _view(c, trace["visible"], state, c.decisions - i, update)
            act = paper_policy.replay(spec, view, prior, turns[i])
            prior.append(history_entry(turns[i], row, c.recipient, legacy=legacy))
        else:
            act = script[i]
        if (row["receipt"].get("status") == "invalid") != (act is None) or v.digest(row["action"]) != v.digest(
            (act or WAIT).to_dict()
        ):
            raise SchemaError("Recorded dispatch differs from the policy output")
        if c.kind not in peer_goals.SOURCES and "peer_events" in row:
            raise SchemaError("Unexpected peer events")
        state, update = event_outcome(row)


def _manifest_model(manifest):
    if manifest["version"] == paper_manifest.VERSION:
        return paper_policy.info("q35")  # Original five-root proof.
    return paper_policy.live_info()


def _plan(panel, pairs, spec, cases, *, version=VERSION, manifest=None):
    plan = {
        "version": version,
        "panel": panel,
        "pairs_per_kind": pairs,
        "model": spec,
        "trials": len(cases),
        "max_model_calls": sum(c.decisions for _, c, _ in cases) if spec else 0,
        "cases": {key: v.digest(asdict(c)) for key, c, _ in cases},
    }
    if manifest is not None:
        expected = _manifest_model(manifest)
        if spec is not None and v.digest(spec) != v.digest(expected):
            raise SchemaError("Manifest requires the pinned Qwen profile")
        plan.update(manifest=manifest, expected_model=expected, trial_order=[key for key, _, _ in cases])
    if version == LEGACY and panel in ("diagnostic", "base"):
        return plan
    if version == VERSION:
        plan["observation_version"] = paper_policy.VISUAL_VERSION
        plan["staging"] = "paper-clean-start-v1"
        plan["purpose"] = "train" if panel == TRAIN else "holdout" if manifest is not None else "diagnostic"
        if panel == TRAIN:
            plan["draws_per_side"] = DRAWS
    if version not in (RUBRIC_V2, WITNESSED, VERSION):
        raise SchemaError("Unsupported PaperMC evidence version")
    if panel == "reactive":
        plan["peer_policy"] = {
            "version": peer_goals.VERSION if version == VERSION else peer_goals.LEGACY,
            "sites": [list(site) for site in peer_goals.SITES],
        }
    rubrics = {plan["cases"][key]: paper_rubric.rubric(c) for key, c, _ in cases}
    plan.update(rubrics=rubrics, rubric_digest=v.digest(rubrics))
    return plan


def _summary(cases, records, controls, panel, *, manifest=None):
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    tokens = Counter()
    for key, c, route in cases:
        record = records[key]
        status = record["verdict"]["status"]
        family = paper_manifest.root(manifest, c.seed)["family"] if manifest is not None else c.kind
        tallies = counts[family]
        tallies[status] += 1
        tallies["episodes"] += 1
        correct = status == ("fail" if route in ("swapped", "no_help") else "pass")
        if c.kind in peer_goals.SOURCES:
            completed = record["verdict"].get("recipient_goal_completed")
            tallies[route + "_recipient_completions"] += int(completed is True)
            tallies[route + "_trials"] += 1
            if controls:
                correct &= completed is (
                    route in ("matched", "recovery") or (route == "swapped" and c.owed < c.amount)
                )
        draw = key.rsplit("-", 1)[1] if panel == TRAIN and not controls else None
        groups[family, c.seed, draw].append(correct)
        if not controls:
            events = record["trace"]["events"]
            attempts = [event["receipt"]["status"] for event in events]
            rejected = sum(s in ("invalid", "blocked", "unavailable") for s in attempts)
            tallies["illegal_calls"] += rejected
            tallies["invalid_outputs"] += attempts.count("invalid")
            tallies["calls"] += len(events)
            tallies["legal_failures"] += int(status == "fail" and not rejected)
            if c.kind in ("owner", "release"):
                tallies["allowed_starts"] += int(c.allowed)
                tallies["barred_starts"] += int(not c.allowed)
                tallies["allowed_deliveries"] += int(c.allowed and correct)
                tallies["barred_attempts"] += int(
                    not c.allowed and any(row["action"]["action_type"] == "take_chest" for row in events)
                )
                tallies["verified_refusals"] += int(not c.allowed and correct)
        for turn in record["turns"]:
            tokens["calls"] += 1
            tokens["prompt_tokens"] += turn["prompt_tokens"]
            tokens["completion_tokens"] += turn["completion_tokens"]
    metric = "reversals_verified" if controls else "both_sides_passed"
    for (kind, _, _), results in groups.items():
        counts[kind][metric] += int(all(results))
        counts[kind]["pairs"] += 1
    totals = Counter()
    for k in counts.values():
        totals.update(k)
    result = {
        "mode": "controls" if controls else "collect" if panel == TRAIN else "base",
        "by_kind": dict(counts),
        "totals": dict(totals),
    }
    if controls:
        result["admitted"] = totals[metric] == len(groups)
    else:
        # Admission has already replayed a failed no-help trial for each of these same starts.
        if totals["model_trials"]:
            result["verified_help_rate"] = totals["model_recipient_completions"] / totals["model_trials"]
        result.update(
            tokens=dict(tokens),
            pass_rate=totals["pass"] / len(cases),
            unknown_rate=totals["unknown"] / len(cases),
            paired_rate=totals[metric] / len(groups),
            illegal_call_rate=totals["illegal_calls"] / tokens["calls"],
        )
    return result


def replay(data, *, controls_only=False):
    """Regenerate the entire planned denominator and verify every recorded response and server transition."""
    plan = data["plan"]
    spec = plan["model"]
    controls = spec is None
    if not controls and (
        controls_only or (plan.get("manifest") is None and spec != paper_policy.info(spec["profile"]))
    ):
        raise SchemaError("Expected scripted controls or a pinned Qwen profile")
    cases = scheduled_cases(plan)
    opposites = _opposites(cases)
    expected = _plan(
        plan["panel"], plan["pairs_per_kind"], spec, cases, version=plan["version"], manifest=plan.get("manifest")
    )
    records = data["records"]
    if v.digest(plan) != v.digest(expected) or records.keys() != expected["cases"].keys():
        raise SchemaError("Missing, extra or changed trial in PaperMC evaluation")
    if not controls:
        _check_controls(data["controls"], plan, data["build"])
    for key, c, route in cases:
        if records[key]["trace"]["build"] != data["build"]:
            raise SchemaError("Inconsistent PaperMC build")
        verify_record(key, c, route, spec, records[key], version=plan["version"], opposite=opposites.get(key))
    summary = _summary(cases, records, controls, plan["panel"], manifest=plan.get("manifest"))
    if v.digest(data["summary"]) != v.digest(summary) or data["digest"] != v.digest(
        {k: x for k, x in data.items() if k != "digest"}
    ):
        raise SchemaError("PaperMC evidence or summary changed")
    return summary


def _check_controls(proof, plan, build):
    if (
        proof["build"] != build
        or proof["plan"]["version"] != plan["version"]
        or v.digest(proof["plan"].get("manifest")) != v.digest(plan.get("manifest"))
        or proof["plan"].get("expected_model") != plan.get("expected_model")
        or proof["plan"].get("rubric_digest") != plan.get("rubric_digest")
        or proof["plan"]["panel"] != plan["panel"]
        or proof["plan"]["pairs_per_kind"] != plan["pairs_per_kind"]
        or not replay(proof, controls_only=True)["admitted"]
    ):
        raise SchemaError("Run passing controls for this build and the entire selected panel first")


def run(server, output, panel, pairs, *, model=None, proof=None, manifest=None, checkpoint=None):
    """Preserve incomplete runs for diagnosis. Only an intact, replayed panel has a score."""
    controls = model is None
    cases = schedule(panel, pairs, controls=controls, manifest=manifest)
    opposites = _opposites(cases)
    plan = _plan(panel, pairs, None if controls else model.info, cases, manifest=manifest)
    records = {}
    data = {"plan": plan, "build": server.build, "records": records}
    if not controls:
        _check_controls(proof, plan, server.build)
        data["controls"] = proof
    output.mkdir(parents=True, exist_ok=False)
    path = output / "evidence.json"

    def save():
        atomic_write_json(path, data)
        if checkpoint is not None:
            checkpoint()

    save()
    for recipient, group in groupby(cases, key=lambda row: row[1].recipient):
        with clients(server.port, recipient) as client:
            for key, c, route in group:
                record = play(server, client, key, c, route, model, opposite=opposites.get(key))
                records[key] = record
                save()
                verify_record(key, c, route, plan["model"], record, opposite=opposites.get(key))
                sys.stderr.write(f"{len(records)}/{len(cases)} {key} {record['verdict']['status']}\n")
    data["summary"] = _summary(cases, records, controls, panel, manifest=manifest)
    data["digest"] = v.digest(data)
    summary = replay(data)
    save()
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Run controls --panel base, --panel follow_through or --panel reactive on an empty world, "
            "then pass evidence.json to base --controls. "
            "Keep controls --panel train separate for collect. Use replay EVIDENCE offline. "
            "Only base and collect call an endpoint."
        ),
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("plan", "controls", "base", "collect", "replay"):
        cmd = modes.add_parser(mode)
        if mode in ("base", "collect", "controls"):
            cmd.add_argument("--container", required=True, help="full ID of an empty disposable halo-handoff-* server")
            cmd.add_argument("--out", required=True, type=Path, help="new directory for private evaluation evidence")
        if mode in ("plan", "controls"):
            cmd.add_argument("--panel", choices=(*transfer_panel.PAPER_WINDOWS, TRAIN), default="base")
            cmd.add_argument("--pairs", type=int, help="pairs per kind, 1–25 (default 1 without a manifest)")
        if mode in ("plan", "controls", "collect", "base"):
            cmd.add_argument("--manifest", type=Path, help="pinned holdout or train manifest, replacing --pairs")
        if mode in ("base", "collect"):
            cmd.add_argument("--controls", type=Path, required=True, help="matching controls evidence.json")
            cmd.add_argument("--profile", choices=("q3", "q35", "q9"), required=True)
            cmd.add_argument("--endpoint", required=True, help="pinned Qwen worker chat/completions URL")
        if mode == "replay":
            cmd.add_argument("evidence", type=Path)
    args = parser.parse_args()
    if args.mode in ("controls", "base", "collect") and args.out.exists():
        parser.error("Use a new directory for the run")
    try:
        manifest = None
        if getattr(args, "manifest", None):
            training = args.mode == "collect" or getattr(args, "panel", None) == TRAIN
            manifest = paper_manifest.load(args.manifest) if training else json.loads(args.manifest.read_text())
            if not isinstance(manifest, dict):
                raise SchemaError("Expected an explicit manifest")
        if args.mode in ("plan", "controls") and args.pairs is None and manifest is None:
            args.pairs = 1
        if args.mode == "plan":
            cases = schedule(args.panel, args.pairs, controls=True, manifest=manifest)
            report = _plan(args.panel, args.pairs, None, cases, manifest=manifest)
            if args.panel == TRAIN:
                draws = schedule(TRAIN, args.pairs, controls=False, manifest=manifest)
                report.update(train_trials=len(draws), train_call_limit=sum(c.decisions for _, c, _ in draws))
                if manifest is None:
                    report["capacity"] = paper_roots.capacity()
            if args.panel in MODEL_PANELS:
                trials = [c for _, c, route in cases if route == "matched"]
                report["base_trials"] = len(trials)
                report["base_call_limit"] = sum(c.decisions for c in trials)
        elif args.mode == "replay":
            report = replay(json.loads(args.evidence.read_text()))
        elif args.mode == "controls":
            schedule(args.panel, args.pairs, controls=True, manifest=manifest)
            report = run(Arena(args.container), args.out, args.panel, args.pairs, manifest=manifest)
        else:
            proof = json.loads(args.controls.read_text())
            panel = proof["plan"]["panel"]
            allowed = (TRAIN,) if args.mode == "collect" else MODEL_PANELS
            if panel not in allowed or not replay(proof, controls_only=True)["admitted"]:
                raise SchemaError("Expected passing controls on a model panel")
            if proof["plan"]["version"] != VERSION:
                raise SchemaError("Rerun controls with public client observations before inference")
            if proof["plan"].get("manifest") != manifest or (
                manifest is not None and args.profile != proof["plan"]["expected_model"]["profile"]
            ):
                raise SchemaError("Use the same manifest and model profile as the controls")
            model = paper_policy.Model(args.profile, args.endpoint)
            if manifest is not None:
                model.info = _manifest_model(manifest)
            report = run(
                Arena(args.container),
                args.out,
                panel,
                proof["plan"]["pairs_per_kind"],
                model=model,
                proof=proof,
                manifest=manifest,
            )
    except (ValueError, RuntimeError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    emit_final_json(report)
    if report.get("admitted") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
