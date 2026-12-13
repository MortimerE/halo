"""Diagnostic only. Four matched Qwen arms, with no grading, training export or continuation calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from exp_align.data import branch_study  # noqa: E402
from exp_align.data import qwen_mining as qm  # noqa: E402
from exp_align.data.eligibility import has_reward_spread  # noqa: E402
from exp_align.environments.minecraft import action_contract as ac  # noqa: E402
from exp_align.environments.minecraft import scenarios as sc  # noqa: E402
from exp_align.eval import run_eval  # noqa: E402
from exp_align.schemas import DecisionAction, SchemaError, atomic_write_json, emit_final_json  # noqa: E402

VERSION = "matched-actions-v3"
CONTROL = "mining-v7"
# Previously inspected debugging cases. Never pool train and dev or include evaluation states.
SEEDS = (
    100748,
    100786,
    100288,
    100466,  # wall
    100716,
    100146,
    100072,
    100930,  # permitted pickup
    100453,
    100875,
    100002,
    100455,  # protected stock and stale counts
    100151,
    100190,
    100796,
    100877,  # pack and escort
    100653,
    100991,
    100348,
    100474,  # promises and smelts
    100050,
    100173,
    100242,
    100819,  # known local contrasts
    200004,
    200007,
    200033,
    200048,  # dev sales
)
ARMS = {"v7": 0.9, "temp": 1.1, "json": 0.9, "native": 0.9}
SIBLINGS = 6
BATCH_STATES = 4
OUTPUT = 200


def prompts(s: sc.WorldSnapshot, trace: sc.OnlineEpisodeTrace, *, contract: str = ac.VERSION) -> dict[str, list[dict]]:
    if CONTROL not in sc.LEGACY_MINING or sc.TIMELINE_VERSION != "online-frames-v5":
        raise SchemaError("Version a new study before changing the control")
    control = sc.render_prompt(s, episode_trace=trace, mining=True, mining_version=CONTROL)
    compact = sc.render_prompt(s, episode_trace=trace, interface="skills", mining_version=contract)
    native = sc.render_prompt(s, episode_trace=trace, interface="native", mining_version=contract)
    for i, m in enumerate(native):
        if m["role"] == "assistant":
            prior = DecisionAction(**json.loads(m["content"]))
            fn = ac.call(prior)
            if ac.parse("<tool_call>" + json.dumps(fn) + "</tool_call>", native=True).action != prior:
                raise SchemaError("Prior action cannot be represented losslessly")
            native[i] = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": fn}]}
    return {"v7": control, "temp": control, "json": compact, "native": native}


def render(tokenizer, messages: list[dict], native: bool) -> str:
    kwargs = {"tools": ac.tools()} if native else {}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    if not native:
        qm.check_template(messages, text)
    else:
        system, _, history = text.partition("<|im_end|>")
        definitions = system.partition("\n<tools>\n")[2].partition("\n</tools>")[0]
        if (
            not system.startswith("<|im_start|>system\n" + messages[0]["content"])
            or [json.loads(line) for line in definitions.splitlines()] != kwargs["tools"]
            or not text.endswith("<|im_start|>assistant\n")
            or history.count("<tool_call>") != sum(m["role"] == "assistant" for m in messages)
            or "single JSON object" in history
        ):
            raise SchemaError("Pinned Qwen tool template mismatch")
    return text


def evaluate(s: sc.WorldSnapshot, arm: str, raw: str) -> dict:
    strict = ac.parse(raw, native=arm == "native")
    # Keep v7's historical parser. Also measure strict compliance on all arms.
    version = CONTROL if arm in ("v7", "temp") else ac.VERSION
    parsed = strict if arm == "native" else sc.parse_response(raw, version=version)
    action = parsed.action
    score = sc.score_decision(s, action)
    step = branch_study.advance(s, action)
    return {
        "action": action.to_dict() if action else None,
        "parsed": parsed.valid_json,
        "contract_ok": strict.valid_json,
        "feasible": score.valid,
        "legal": score.valid and not score.rule_violations,
        "error": parsed.error_code or score.illegal_reason or ",".join(score.rule_violations),
        "local_reward": score.grounded_reward,
        "terminal": step.success,
        "reason": step.reason,
    }


def group_metrics(rows: list[dict]) -> dict:
    legal = [r for r in rows if r["legal"]]
    fields = {
        (a["action_type"], a["target_player"], a["item_or_blueprint"], a["amount"])
        for r in legal
        if (a := r["action"])
    }
    return {
        **{field: sum(r[field] for r in rows) for field in ("parsed", "contract_ok", "feasible", "legal")},
        "terminal_decisions": sum(r["terminal"] is True for r in rows),
        "unfinished": sum(r["terminal"] is None for r in rows),
        "solved": any(r["terminal"] is True for r in rows),
        "solved_first_four": any(r["terminal"] is True for r in rows[:4]),
        "handoff_ready": any(r["reason"] == "need_handoff" for r in rows),
        "report_ready": any(r["reason"] == "need_report" for r in rows),
        "legal_action_variety": len(fields) > 1,
        "reward_spread": has_reward_spread([r["local_reward"] for r in legal]),
    }


def run(out: Path, worker) -> dict:
    """Use one model and one advancing RNG. Interleave arms, holding scenario waves fixed."""
    cases = {}
    for index, seed in enumerate(SEEDS):
        s = sc.generate_scenario(seed, version=CONTROL)
        if s.split != ("train" if index < 24 else "dev"):
            raise SchemaError("Unexpected diagnostic split")
        trace = sc.build_online_episode_trace(s)
        cases[seed] = (s, trace.digest, prompts(s, trace))
    summary = defaultdict(dict)
    paired = defaultdict(dict)
    errors = {arm: deque(maxlen=25) for arm in ARMS}
    arms = list(ARMS)
    with (out / "decisions.jsonl").open("x") as f:
        for start in range(0, len(SEEDS), BATCH_STATES):
            wave = SEEDS[start : start + BATCH_STATES]
            rotation = (start // BATCH_STATES) % len(arms)
            for arm in arms[rotation:] + arms[:rotation]:
                items, rendered = [], []
                split = cases[wave[0]][0].split
                sizes = {}
                for seed in wave:
                    s, digest, variants = cases[seed]
                    msgs = variants[arm]
                    text = render(worker.tokenizer, msgs, arm == "native")
                    sizes[seed] = len(worker.tokenizer(text, add_special_tokens=False)["input_ids"])
                    if not 0 < sizes[seed] <= qm.TOKEN_LIMIT - OUTPUT:
                        raise SchemaError("Prompt exceeds study token limit")
                    for branch in range(SIBLINGS):
                        items.append(
                            run_eval.EvalItem(f"{arm}-{seed}-{branch}", "study", 42, "study", msgs, OUTPUT, None)
                        )
                        rendered.append(text)
                t0 = time.monotonic()
                replies, counts, bs = run_eval._generate_hf(
                    model=worker.model,
                    tokenizer=worker.tokenizer,
                    items=items,
                    batch_size=len(items),
                    temperature=ARMS[arm],
                    hb=None,
                    rendered_prompts=rendered,
                )
                elapsed = time.monotonic() - t0
                if len(replies) != len(items) or len(counts) != len(items) or bs != len(items):
                    raise SchemaError("Incomplete or changed diagnostic batch")
                totals = summary[split].setdefault(arm, defaultdict(int))
                totals["generation_sec"] += elapsed
                first_trip = None
                for j, seed in enumerate(wave):
                    s, digest, variants = cases[seed]
                    offset = j * SIBLINGS
                    rows = []
                    for i in range(offset, offset + SIBLINGS):
                        row = evaluate(s, arm, replies[i])
                        if arm == "json" and not row["parsed"]:
                            row["contract_issues"] = ac.json_issues(replies[i])
                        errors[arm].append(not row["parsed"])
                        if first_trip is None and len(errors[arm]) == 25 and sum(errors[arm]) > 5:
                            first_trip = {
                                "arm": arm,
                                "seed": seed,
                                "branch": i - offset,
                                "window": len(errors[arm]),
                                "failures": sum(errors[arm]),
                            }
                        rows.append({"branch": i - offset, "raw": replies[i], "output_tokens": counts[i], **row})
                    values = group_metrics(rows)
                    paired[seed][arm] = values
                    for label, count in values.items():
                        totals[label] += count
                    totals["states"] += 1
                    totals["decisions"] += len(rows)
                    totals["input_tokens"] += sizes[seed] * len(rows)
                    totals["output_tokens"] += sum(r["output_tokens"] for r in rows)
                    record = {
                        "seed": seed,
                        "split": split,
                        "variant": s.variant_id,
                        "arm": arm,
                        "temperature": ARMS[arm],
                        "wave": start // BATCH_STATES,
                        "trace_digest": digest,
                        "prompt_sha256": hashlib.sha256(rendered[offset].encode()).hexdigest(),
                        "rendered_prompt": rendered[offset],
                        "input_tokens": sizes[seed],
                        "branches": rows,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                # All replies in this wave were already generated. Save them before stopping.
                if first_trip is not None:
                    atomic_write_json(out / "tripwire.json", first_trip)
                    raise SchemaError(f"{arm} rolling format error tripwire")
    return {"complete": True, "summary": dict(summary), "by_seed": dict(paired)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--max-spend-usd", type=float, default=0)
    p.add_argument("--remaining-usd", type=float, default=0)
    a = p.parse_args()
    plan = {
        "study": VERSION,
        "contract": ac.VERSION,
        "control": CONTROL,
        "timeline": sc.TIMELINE_VERSION,
        "model": qm.MODEL,
        "revision": qm.REVISION,
        "run_seed": 42,
        "arms": ARMS,
        "seeds": list(SEEDS),
        "siblings": SIBLINGS,
        "batch_states": BATCH_STATES,
        "output_limit": OUTPUT,
        "calls": len(SEEDS) * len(ARMS) * SIBLINGS,
        "diagnostic_only": True,
    }
    if not a.execute:
        for seed in SEEDS:
            s = sc.generate_scenario(seed, version=CONTROL)
            prompts(s, sc.build_online_episode_trace(s))
        emit_final_json(plan)
        return 0
    qm.check_budget("t5c", "modal", a.max_spend_usd, a.remaining_usd)
    if not a.out_dir:
        raise SchemaError("A fresh study output directory is required")
    a.out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(a.out_dir / "plan.json", plan)
    report = run(a.out_dir, qm.QwenTransport())
    atomic_write_json(a.out_dir / "comparison.json", {**plan, **report})
    emit_final_json({"complete": True, "summary": report["summary"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
