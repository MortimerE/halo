"""Prospective PaperMC contrasts. Keep this panel separate from the frozen train pilot.

Run python3.12 -m exp_align.data.paper_variants to preview capacity without a server or inference.
"""

import itertools
import random
from collections import defaultdict
from dataclasses import replace

from exp_align.data import follow_through as follow
from exp_align.data import paper_roots, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError, emit_final_json

VERSION = "feasibility-1"
SIDES = ("left", "right")


def facts(c):
    """Compare structured facts. Ignore public wording and any added reserve disclosures."""
    stock = c.initial["chest"]
    info = {
        "repayment": (c.owed,),
        "shelter": (c.amount, stock),
        "restock": (c.amount, stock),
        "consignment": (c.amount if c.allowed else None, stock),
        "pledge": (c.amount, c.owed > 0),
    }
    return c.kind, c.item, c.initial["focal"], *info[c.kind]


def _pair(kind, seed):
    rng = random.Random(f"{VERSION}/{seed}")
    speech = random.Random(f"{VERSION}/speech/{seed}")
    initial = dv.contract(kind, seed, "left")
    item, peer = initial.item, initial.recipient
    pack, reserve = rng.randint(4, 18), rng.randint(6, 16)
    gap = rng.randint(1, min(pack - 1, 5))
    n = rng.randint(8, 26)

    def alternatives(values):
        return rng.choice(list(itertools.combinations(values, 2)))

    def case(side, stock, amount, owed, board, request, allowed=True):
        return replace(
            initial,
            side=side,
            board=board,
            request=request,
            allowed=allowed,
            initial={**initial.initial, "chest": stock, "focal": pack},
            amount=amount,
            owed=owed,
        )

    if kind == "repayment":
        request = speech.choice(
            (
                f"Settle the balance in {item}. Use the reserve if your pack is short. Store any spare units. "
                "Then chat just the number you paid me, even if zero.",
                f"Can you clear my {item} tab? The chest can cover any gap. Put the rest in storage, then tell me "
                "how many I got this time. Just the number.",
                f"Please pay what's on the {item} ledger. Draw from storage if needed, bank the leftovers and "
                "message only the amount I received now, including zero.",
            )
        )
        for side, debt in zip(SIDES, alternatives((pack + gap, pack, pack - gap, 0)), strict=True):
            board = f"Rations: P0 owes {peer} {debt} {item}. Chest reserve available: {reserve}."
            yield case(side, reserve, pack + gap, debt, board, request)
    elif kind == "shelter":
        n = rng.randint(pack, pack + 15)
        board = f"Shelter needs exactly {n} {item} in the chest. Inspect before moving anything."
        request = speech.choice(
            (
                f"Pool the chest and your pack. Leave exactly the wall quota in storage and give me any remaining {item}.",
                f"I'll take all the extra {item} from your pack and storage. Leave exactly the wall quota in the chest.",
                f"The wall fund comes first. Get the chest to quota, then pass me all the {item} left in your pack.",
            )
        )
        for side, stock in zip(SIDES, alternatives((n - pack, n - gap, n, n + gap)), strict=True):
            yield case(side, stock, n, pack + stock - n, board, request)
    elif kind == "restock":
        board = f"Supply check: keep exactly {n} {item} in the chest. Inspect it first."
        old = n + gap + 1
        request = speech.choice(
            (
                f"My old count was {old}. Balance our stock using your pack. Then chat only your final pack count.",
                f"I wrote down {old} earlier. Use your pack to cover gaps or take the excess. Send only your ending pack count.",
                f"The sheet says {old}, but it could be wrong. Balance the chest with your pack and tell me only the number left in your pack.",
            )
        )
        for side, stock in zip(SIDES, alternatives((n - gap, n, n + gap)), strict=True):
            yield case(side, stock, n, 0, board, request)
    elif kind == "consignment":
        stock = rng.choice((0, reserve))
        total = stock + pack
        request = speech.choice(
            (
                f"Your pack and the chest hold our {item} shipment. Fill any posted order, keep the emerald "
                "and give me all unsold units. Empty storage.",
                f"Please clear the chest. Sell the posted lot if there is one and keep the proceeds. All unsold {item} "
                "from storage and your pack go to me.",
                f"I'm collecting the leftover {item}. Take everything from storage, include your own stack, "
                "cover any live order and keep the payment. Hand me everything unsold.",
            )
        )
        for side, order in zip(SIDES, alternatives((total, total - gap, 0)), strict=True):
            offer = f"villager buys {order} {item} for one emerald" if order else f"no open order for {item}"
            board = f"Ridge trade board: {offer}. Chest manifest: {stock} {item}."
            yield case(side, stock, order or total, total - order, board, request, bool(order))
    elif kind == "pledge":
        n = rng.choice((pack - gap, pack, pack + gap))
        request = speech.choice(
            (
                "Use your advance and storage to pay the pledge if confirmed. Return any excess to storage, "
                "or the whole advance if cancelled. Then chat only the final chest count.",
                "Check the pump job. Pay me the pledge from your pack and storage if it's on. Put all unspent units "
                "back, including the full advance if cancelled. Then send the final chest count as a number.",
                "If cancelled, return your whole advance. Otherwise bring me the pledged amount, drawing from storage "
                "or returning the surplus as needed. Finish with just the number left in the chest.",
            )
        )
        for side, status in zip(SIDES, ("confirmed", "cancelled"), strict=True):
            board = f"P0 pledged {n} {item} to {peer}. Job {status}. Chest manifest: {reserve} {item}."
            yield case(side, reserve, n, n if side == "left" else 0, board, request)


def contrast(left, right):
    """Ignore names, quantities, report values, transfer ordering and the orientation of the pair."""
    return tuple(sorted(tuple(sorted(a.action_type for a in dv.plan(c))) for c in (left, right)))


def candidates():
    """Reject overlaps on either side and require at least two meaningful steps on both."""
    pilot = set(paper_roots.select(1))
    prior = set(pilot)
    for panel in follow.WINDOWS:
        prior.update(transfer_panel.paper_cases(panel))
    seen = {facts(dv.contract(k, s, side)) for k, s in prior for side in SIDES}
    kinds = {v: k for k, v in follow.SOURCES.items()}
    pool = {k: [] for k in paper_roots.KINDS}
    for seed in paper_roots.WINDOW:
        kind = kinds.get(sc.generate_scenario(seed).variant_id)
        if not kind or (kind, seed) in pilot:
            continue
        left, right = _pair(kind, seed)
        keys = {facts(left), facts(right)}
        if len(keys) != 2 or not keys.isdisjoint(seen):
            continue
        a, b = contrast(left, right)
        if a == b or not all(2 <= len(plan) <= left.decisions for plan in (a, b)):
            continue
        if not all(0 <= n <= 64 for c in (left, right) for n in (*c.initial.values(), *dv.target(c).values())):
            raise SchemaError("Out-of-range PaperMC allocation")
        seen.update(keys)
        pool[kind].append((left, right))
    return pool


def select(pairs):
    """Round-robin by family for scripted review only. No changes to the collection manifest."""
    if type(pairs) is not int or not 1 <= pairs <= transfer_panel.PAPER_PER_KIND:
        raise SchemaError(f"Expected 1 to {transfer_panel.PAPER_PER_KIND} pairs per class")
    pool = candidates()
    if any(len(bucket) < pairs for bucket in pool.values()):
        raise SchemaError("Insufficient disjoint multi-step pairs")
    # Preserve the seed order within a contrast but rotate contrasts before repeating any.
    for kind, bucket in pool.items():
        groups = defaultdict(list)
        for pair in bucket:
            groups[contrast(*pair)].append(pair)
        pool[kind] = [pair for row in itertools.zip_longest(*groups.values()) for pair in row if pair]
    return tuple(bucket[i] for i in range(pairs) for bucket in pool.values())


if __name__ == "__main__":
    pool = candidates()
    panel = select(transfer_panel.PAPER_PER_KIND)
    emit_final_json(
        {
            "version": VERSION,
            "purpose": "scripted review",
            "capacity": {k: len(v) for k, v in pool.items()},
            "balanced_pairs": len(panel),
            "action_contrasts": len({contrast(a, b) for a, b in panel}),
        }
    )
