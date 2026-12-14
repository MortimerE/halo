"""Resolve disjoint train shards of the reviewed PaperMC proposal without embedding the private catalog."""

import json
from dataclasses import asdict, replace
from functools import cache

from exp_align.data import paper_roots, paper_variants
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_rubric
from exp_align.schemas import SchemaError

VERSION = "paper-train-shard-v1"
# digest([digest(row) for row in proposal["roots"]]) in original order. Each shard
# carries these hashes so replay needs neither the archive nor unselected contracts.
INVENTORY = "99a3da03dc5b84b4b49852648548758de05fe2fa1a49016c18836e993b6c126d"


@cache
def _variants():
    return {a.seed: (a, b) for bucket in paper_variants.candidates().values() for a, b in bucket}


def subset(rows, witness):
    return {"version": VERSION, "roots": rows, "witness": witness}


def resolve(manifest):
    """Authenticate membership, then reconstruct both sides from the same source used to plan them."""
    rows, witness = manifest["roots"], manifest["witness"]
    if (
        manifest != subset(rows, witness)
        or digest(witness) != INVENTORY
        or not rows
        or len({r["seed"] for r in rows}) != len(rows)
    ):
        raise SchemaError("Invalid PaperMC selection or repeated root")
    pairs = []
    for row in rows:
        seed = row["seed"]
        if (
            digest(row) not in witness
            or seed not in paper_roots.WINDOW
            or seed in paper_roots.STUDY | paper_roots.SCRIPTED
        ):
            raise SchemaError("Unreviewed or reserved training root")
        if row["source"] == paper_variants.VERSION:
            pair = _variants()[seed]
        elif row["source"] == "paper-reversals-v4":
            original = [dv.contract(row["family"], seed, side) for side in paper_variants.SIDES]
            pair = tuple(
                replace(c, board=paper_roots.public_board(c.kind, c.board, c.item, c.initial["chest"]))
                for c in original
            )
        else:
            raise SchemaError("Unsupported training source")
        for c in pair:
            if (
                c.kind != row["family"]
                or digest(asdict(c)) != row["contracts"][c.side]
                or digest(paper_rubric.rubric(c)) != row["rubrics"][c.side]
                or digest(paper_variants.facts(c)) != row["facts"][c.side]
            ):
                raise SchemaError("Training contracts, rubrics or decision facts changed")
        pairs.append(pair)
    return tuple(pairs)


def shards(path, proposal_digest, start, count, workers):
    """Keep the 21 selected roots first. Scatter remaining families by a fixed outcome-blind draw."""
    proposal = json.loads(path.read_bytes())
    if proposal.pop("digest") != proposal_digest or digest(proposal) != proposal_digest:
        raise SchemaError("Changed PaperMC proposal")
    rows = proposal["roots"]
    witness = [digest(row) for row in rows]
    if digest(witness) != INVENTORY or not 5 <= start < start + count <= len(rows) or not 1 <= workers <= count:
        raise SchemaError("Use a nonempty disjoint range after the five-root pilot")
    ordered = sorted(rows, key=lambda r: (r["order"] or len(rows), digest([42, r["seed"]])))
    if [r["seed"] for r in ordered[:5]] != [seed for seed, _ in paper_roots.PILOT]:
        raise SchemaError("Unexpected pilot prefix")
    selected = ordered[start : start + count]
    result = [subset(selected[i::workers], witness) for i in range(workers)]
    for manifest in result:
        resolve(manifest)
    return result
