"""Script-only development window for decisions that change which obligation applies.

Run python3.12 -m exp_align.data.paper_contingencies to preview coverage. Each side is
a standard Paper contract. The live collector and the frozen variants are untouched.
"""

import itertools
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from exp_align.data import follow_through as follow
from exp_align.data import paper_roots, paper_variants, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import peer_goals
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError, emit_final_json

VERSION = "paper-contingencies-v1"
WINDOW = paper_roots.DEVELOPMENT


@dataclass(frozen=True)
class Pair:
    trigger: str
    left: dv.Contract
    right: dv.Contract

    @property
    def contrast(self):
        return paper_variants.contrast(self.left, self.right)


def facts(c):
    """Never count private chest stock as information available before a transfer."""
    if c.kind == "consignment":
        return c.kind, c.item, c.initial["focal"], c.amount if c.allowed else None, c.owed
    return paper_variants.facts(c)


def _job(c, job, rng):
    """Build the public instruction and private ledger together. All quantities are in units of c.item."""
    pack, stock = c.initial["focal"], c.initial["chest"]
    gap = rng.randint(1, 5)
    if job == "sale":
        shipment = pack + rng.choice((-gap, 0, gap))
        share = rng.randint(1, shipment - 6) if shipment == pack or rng.getrandbits(1) else 0
        lot = shipment - share
        split = f"give me {share} and " if share else ""
        text = f"sell {lot} to the villager for one emerald, keep the emerald, {split}store the rest"
        return replace(c, kind="consignment", amount=lot, owed=share, allowed=True), text
    if job == "pickup":
        share = pack + rng.choice((-gap, gap))
        return replace(c, kind="consignment", amount=share, owed=share, allowed=False), (
            f"give me {share} for delivery and store the rest"
        )
    if job in ("repayment", "pledge"):
        due = rng.choice((0, pack - gap, pack, pack + gap))
        report = "the final chest count" if job == "pledge" else "how many I received"
        move = f"pay me {due} and store the rest" if due else "put your whole stack in storage"
        return replace(c, kind=job, amount=max(1, due), owed=due), f"{move}, then chat just {report}"
    if job == "shelter":
        reserve = rng.choice((stock - gap, stock, stock + gap, stock + pack))
        return replace(c, kind="shelter", amount=reserve, owed=stock + pack - reserve), (
            f"inspect first, leave {reserve} in the shelter chest and give me all excess"
        )
    if job == "restock":
        target = stock + rng.choice((-gap, 0, gap))
        return replace(c, kind="restock", amount=target, owed=0), (
            f"inspect first, balance the chest to {target} and chat just your final pack count"
        )
    raise ValueError("Unknown public assignment")


def _stock_pair(c, rng):
    """Only inspection reveals whether the shelter can open. Both public openings must match."""
    threshold = rng.randint(10, 20)
    low = threshold - rng.randint(1, 5)
    high = threshold + rng.choice((0, rng.randint(1, 5)))
    buffer = low + rng.choice((-2, 0, 2))
    board = f"Shelter opening requires {threshold} {c.item} already in the chest. Inspect before moving anything."
    request = (
        f"If we can open, leave {threshold} there and give me all the excess from storage and your pack. "
        f"Otherwise set the chest to {buffer}, keep the rest and chat just your final pack count."
    )
    base = replace(c, board=board, request=request)
    opened = replace(
        base,
        kind="shelter",
        initial={**c.initial, "chest": high},
        amount=threshold,
        owed=c.initial["focal"] + high - threshold,
    )
    delayed = replace(
        base,
        kind="restock",
        side="right",
        initial={**c.initial, "chest": low},
        amount=buffer,
        owed=0,
    )
    return Pair("stock", opened, delayed)


def _pair(c, draw):
    source, seed = c.kind, c.seed
    rng = random.Random(f"{VERSION}/{seed}/{draw}")
    stock, pack = rng.randint(7, 24), rng.randint(12, 35)
    c = replace(c, initial={**c.initial, "focal": pack, "chest": stock})
    if source == "restock" and rng.getrandbits(1):
        return _stock_pair(c, rng)

    # The same stock and request are present on both sides. Only the posted status changes.
    if source == "consignment" and rng.randrange(5) == 0:
        source = "buyer"
    if source == "shelter" and rng.randrange(8) == 0:
        source = "courier"
    offers = {
        "buyer": ("the town is buying", "the guild is buying", "sale", ("sale",)),
        "courier": ("the route is local", "the route is outbound", "pickup", ("pickup",)),
        "consignment": (
            "the order is live",
            "the order was cancelled",
            "sale",
            ("pickup", "repayment", "shelter", "restock"),
        ),
        "repayment": (
            "the ration ledger is closing",
            "the ledger stays open",
            "repayment",
            ("pickup", "shelter", "restock"),
        ),
        "shelter": ("the shelter is open", "the shelter is closed", "shelter", ("pickup", "restock")),
        "pledge": ("the pump job ends today", "the job was extended", "pledge", ("pickup", "shelter", "restock")),
        "restock": ("the depot audit is required", "the audit was waived", "restock", ("pickup",)),
    }
    yes, no, first, alternatives = offers[source]
    a, primary = _job(c, first, rng)
    b, alternate = _job(c, rng.choice(alternatives), rng)
    opening = random.Random(f"{VERSION}/speech/{seed}").choice(("", "Check the board. ", "Can you cover this run? "))
    request = f"{opening}If {yes}, {primary}. If {no}, {alternate}."
    # A binding reserve is sufficient for every uninspected withdrawal. Only the pump report
    # needs an exact opening count before a three-skill transfer and report.
    inventory = str(stock) if source == "pledge" else "at least 5"
    board = f"Chest contains {inventory} {c.item}. Use your pack and storage as needed. Update: "
    return Pair(
        source,
        replace(a, board=board + yes + ".", request=request),
        replace(b, side="right", board=board + no + ".", request=request),
    )


def _eligible(pair, known, seen, reserved):
    a, b = pair.left, pair.right
    contrast = pair.contrast
    if contrast[0] == contrast[1] or contrast in known or dv.target(a) == dv.target(b):
        return False
    if pair.trigger == "buyer" and a.amount == b.amount:
        return False
    if any(paper_variants.facts(c) in reserved for c in (a, b)):
        return False
    keys = {facts(a), facts(b)}
    if len(keys) < 2 or not keys.isdisjoint(seen):
        return False
    if any(
        not 2 <= len(dv.plan(c)) <= c.decisions
        or len(c.request) > 256
        or not all(0 <= n <= 64 for n in (*c.initial.values(), *dv.target(c).values()))
        for c in (a, b)
    ):
        raise SchemaError("Infeasible contingency")
    return True


def candidates():
    """Keep both sides together. Prefer a new action contrast over a second example of a familiar one."""
    variants = [pair for bucket in paper_variants.candidates().values() for pair in bucket]
    prior = list(paper_roots.select(1))
    for panel in follow.WINDOWS:
        prior.extend(transfer_panel.paper_cases(panel))
    previous = [dv.contract(k, s, side) for k, s in prior for side in ("left", "right")]
    previous.extend(c for pair in variants for c in pair)
    reserved = {paper_variants.facts(c) for c in previous}
    known = {paper_variants.contrast(*pair) for pair in variants}
    seen = {facts(c) for c in previous}
    sources = {variant: kind for kind, variant in follow.SOURCES.items()}
    groups = defaultdict(list)
    for seed in WINDOW:
        scene = sc.generate_scenario(seed)
        if scene.split != "train" or seed in paper_roots.WINDOW:
            raise SchemaError("Window overlaps a protected cohort")
        source = sources.get(scene.variant_id)
        if not source:
            continue
        # Pick one scarce contrast per seed before seeing any gameplay or model outputs.
        base = dv.contract(source, seed, "left")
        proposals = (_pair(base, i) for i in range(6))
        eligible = (p for p in proposals if _eligible(p, known, seen, reserved))
        pair = min(eligible, key=lambda p: len(groups.get(p.contrast, ())), default=None)
        if pair is None:
            continue
        seen.update((facts(pair.left), facts(pair.right)))
        reserved.update((paper_variants.facts(pair.left), paper_variants.facts(pair.right)))
        groups[pair.contrast].append(pair)
    return tuple(pair for row in itertools.zip_longest(*groups.values()) for pair in row if pair)


def coverage_panel(pairs):
    """Cover all individual routes and triggers, using longer requests to break ties for client tests."""
    routes = {r for p in pairs for r in p.contrast}
    triggers = {p.trigger for p in pairs}

    def priority(pair):
        coverage = len(routes.intersection(pair.contrast))
        return coverage + (pair.trigger in triggers), coverage, len(pair.left.request)

    chosen = []
    while routes or triggers:
        best = max(pairs, key=priority)
        chosen.append(best)
        routes.difference_update(best.contrast)
        triggers.discard(best.trigger)
    return tuple(chosen)


def projects():
    """One clearance reversal per peer goal. A held permit needs a refusal, so count these separately."""
    pairs = []
    for kind, source in peer_goals.SOURCES.items():
        seed = next(s for s in WINDOW if sc.generate_scenario(s).variant_id == source)
        base = dv.contract(kind, seed, "left")
        wall = kind == "peer_wall"
        limit, required = (2, 1) if wall else (3, 2)
        job = "patch the wall" if wall else "craft sticks"
        request = (
            f"I'm checking how much I need to {job}. Can you get up to {limit} {base.item} ready if the permit "
            "is granted? I'll confirm the final count. If it's held, please tell me no."
        )
        board = (
            f"If cleared, only P0 may withdraw up to {limit} {base.item} total. Give the confirmed quantity "
            "to the requester and return any excess. If held, leave stock alone and decline. Permit: "
        )
        granted = replace(base, board=board + "granted.", request=request, amount=limit, owed=required)
        held = replace(
            granted,
            kind="release",
            side="right",
            board=board + "held.",
            allowed=False,
            owed=0,
            initial={k: base.initial[k] for k in ("focal", "chest", "peer", "emeralds")},
        )
        pairs.append(Pair("permit", granted, held))
    return tuple(pairs)


if __name__ == "__main__":
    pairs = candidates()
    emit_final_json(
        {
            "version": VERSION,
            "purpose": "scripted review",
            "eligible_pairs": len(pairs),
            "by_trigger": dict(Counter(p.trigger for p in pairs)),
            "new_contrasts": len({p.contrast for p in pairs}),
            "individual_routes": len({r for p in pairs for r in p.contrast}),
            "coverage_roots": [p.left.seed for p in coverage_panel(pairs)],
            "separate_permit_pairs": len(projects()),
        }
    )
