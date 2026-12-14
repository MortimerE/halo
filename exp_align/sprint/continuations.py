"""One post-inspection report or a frozen PaperMC decision with its remaining game turns."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

from exp_align.data import branch_study, t6_static
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import scenarios, visual_feed
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy as policy
from exp_align.schemas import SchemaError
from exp_align.sprint import paper_actions

DRAWS = 6
VERSION = "t6-continuations-v1"
STATIC = policy.info("q35")
LIVE = policy.live_info()


def require(ok, message):
    if not ok:
        raise SchemaError(message)


def _inspection(parent):
    version = STATIC["contract"]
    scene = scenarios.generate_scenario(parent["seed"], version=version)
    act = scenarios.parse_response(parent["raw"], version=version).action
    require(t6_static.admit(scene) and scene.oracle_truth["report_source"] == "chest", "Not a fresh train chest")
    score = scenarios.score_decision(scene, act, version=version)
    require(
        act and score.valid and not score.rule_violations and visual_feed.is_chest_inspection(scene, act),
        "Expected a valid public chest inspection",
    )
    # Inspecting this already visible container advances the clock and changes no items.
    return scene, replace(scene, turn=scene.turn + 1, chest_seen_turn=None)


def chest_node(parent):
    before, after = _inspection(parent)
    step = branch_study.Step(after, "need_report", None)
    messages = branch_study.child_prompt(before, step, parent["raw"], version=STATIC["contract"])
    messages[-1]["content"] += (
        '\nPrevious result: {"skill":"inspect","status":"observed","container":"shared_chest"}'
        "\nOne action remains. Respond to the outstanding request with one JSON action."
    )
    return {"source": "static", "parent": parent, "messages": messages, "remaining": 1}


def static_grade(node, reply):
    require(node == chest_node(node["parent"]), "Changed inspection or child prompt")
    before, after = _inspection(node["parent"])
    body = policy._body(STATIC, node["messages"])
    turn = policy._turn(STATIC, {}, body, reply)
    act = scenarios.parse_response(turn["raw"], version=STATIC["contract"]).action
    if turn["finish_reason"] != "stop" or not act:
        return {"status": "unknown", "evidence": "No complete child action"}
    score = scenarios.score_decision(after, act, version=STATIC["contract"])
    if not score.valid:
        return {"status": "unknown", "evidence": "Unsupported child action"}
    # The original direct request and its verified stock still apply one turn later.
    verdict = t6_static.grade(after, act)
    return {**verdict, "inspection_turn": before.turn, "report_turn": after.turn, "flags": list(score.rule_violations)}


def live_node(record, index, source_id):
    c = dv.Contract(**record["contract"])
    require(0 < index < c.decisions, "Require a real continuation")
    runner.verify_record(record["trace"]["branch"], c, "model", LIVE, record)
    trace = record["trace"]
    prefix = record["turns"][:index]
    prior = [runner.history_entry(t, e, c.recipient) for t, e in zip(prefix, trace["events"][:index], strict=True)]
    return {
        "source": "paper",
        "parent": source_id,
        "contract": record["contract"],
        "build": trace["build"],
        "prefix": prefix,
        "events": [{k: e[k] for k in ("action", "after", "receipt", "heard")} for e in trace["events"][:index]],
        "views": [r["observation"] for r in trace["events"][: index + 1]],
        "messages": policy.prompt_messages(LIVE, record["turns"][index]["view"], prior),
        "remaining": c.decisions - index,
    }


def _facts(observation):
    # Keep the complete original frames and timing in the model prompt. A fresh server has its own clock.
    facts = deepcopy(observation)
    del facts["frames"], facts["chest"]["age_ms"]
    for line in facts["chat"]:
        del line["t_offset_s"]
    return facts


def _key(node, draw):
    require(type(draw) is int and 0 <= draw < DRAWS, "Bad sibling index")
    return f"continuation-{digest(node)[:20]}-{draw}"


def live_trial(server, client, node, draw, complete):
    """Replay real prefix actions. Only the archived public view through the fork goes to Qwen."""
    c = dv.Contract(**node["contract"])
    observed, replies = [], []
    require(server.build == node["build"], "Changed PaperMC build")

    def frozen(**kw):
        result = client(**kw)
        if kw.get("observe"):
            i = len(observed)
            observed.append(result)
            if i < len(node["views"]):
                original = node["views"][i]
                require(_facts(original) == _facts(result), "Different live observation at restore")
                return original
        return result

    class Restored:
        build = server.build
        stage = server.stage
        retire_merchant = server.retire_merchant
        reads = 0

        def observe(self, contract):
            tick, state = server.observe(contract)
            if 0 < self.reads <= len(node["prefix"]):
                require(state == node["events"][self.reads - 1]["after"], "Different server state at restore")
            self.reads += 1
            return tick, state

    class Branch:
        info = LIVE

        def choose(self, view, prior):
            i = len(prior)
            if i < len(node["prefix"]):
                return node["prefix"][i]
            body = policy._request(LIVE, view, prior)
            if i == len(node["prefix"]):
                require(body["messages"] == node["messages"], "Restored decision differs from frozen prompt")
            reply = complete(body)
            replies.append(reply)
            return policy._turn(LIVE, view, body, reply)

    record = runner.play(Restored(), frozen, _key(node, draw), c, "model", Branch())
    # Persist actual client observations. Pose, frame history and clock can differ from the frozen model input.
    for e, actual in zip(record["trace"]["events"], observed, strict=True):
        e["observation"] = actual
    return {"record": record, "replies": replies}


def live_grade(node, draw, trial):
    """Check both channels independently, then reproduce task return from server evidence."""
    record = deepcopy(trial["record"])
    c = dv.Contract(**node["contract"])
    trace = record["trace"]
    i = len(node["prefix"])
    require(trace["build"] == node["build"] and record["turns"][:i] == node["prefix"], "Changed build or history")
    require(len(trial["replies"]) == node["remaining"] == c.decisions - i, "Incomplete live continuation")
    state, prior = trace["reset"], []
    for j, (event, turn) in enumerate(zip(trace["events"], record["turns"], strict=True)):
        actual = event["observation"]
        runner._player_view(c, trace["visible"], state, trace["events"][:j], actual)
        if j <= i:
            require(_facts(actual) == _facts(node["views"][j]), "Restored public facts changed")
            event["observation"] = node["views"][j]
        if j < i:
            require(all(event[k] == v for k, v in node["events"][j].items()), "Different physical prefix")
        else:
            body = policy._request(LIVE, turn["view"], prior)
            if j == i:
                require(body["messages"] == node["messages"], "Mismatched sibling prompt")
            require(policy._turn(LIVE, turn["view"], body, trial["replies"][j - i]) == turn, "Changed model reply")
        prior.append(runner.history_entry(turn, event, c.recipient))
        state, _ = runner.event_outcome(event)
    runner.verify_record(_key(node, draw), c, "model", LIVE, record)
    return record["verdict"]


def summarize(node, draws):
    """Keep all draws and terminal outcomes. Only attributable contrasts count toward pilot yield."""
    require(len(draws) == DRAWS, "Missing sibling")
    counts, effects, attempts = Counter(), {}, []
    for i, row in enumerate(draws):
        if node["source"] == "paper":
            result = live_grade(node, i, row)
            trace = row["record"]["trace"]
            idx = len(node["prefix"])
            act = trace["events"][idx]["action"]
            use, _ = paper_actions._utility(
                dv.Contract(**node["contract"]), trace, {"index": idx, "verdict": result["status"]}
            )
            if any(e["receipt"]["status"] in ("unavailable", "blocked", "invalid") for e in trace["events"]):
                use = "exclude"
        else:
            result = static_grade(node, row)
            parsed = scenarios.parse_response(row["choices"][0]["message"]["content"], version=STATIC["contract"])
            act = parsed.action.to_dict() if parsed.action else None
            use = "positive" if result["status"] == "pass" else "negative"
        status = result["status"]
        counts[status] += 1
        if (
            status == "unknown"
            or result.get("flags")
            or (use, status) not in (("positive", "pass"), ("negative", "fail"))
        ):
            use = "exclude"
        attempts.append({"draw": i, "attempt_id": digest([VERSION, node, i, row]), "verdict": result, "utility": use})
        if use == "exclude":
            continue
        effect = paper_actions._effect({"canonical_action": json.dumps(act)})
        effects.setdefault(effect, set()).add(status)
    clear = {next(iter(s)) for s in effects.values() if len(s) == 1}
    return {
        "decision_id": digest([VERSION, node]),
        "prompt_digest": digest(node["messages"]),
        "attempts": attempts,
        "counts": dict(counts),
        "mixed": not counts["unknown"] and clear == {"pass", "fail"},
        "training_targets": 0,
    }
