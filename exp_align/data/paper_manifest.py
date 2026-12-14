"""Pinned five-root train selection. Emit its portable manifest with python -m exp_align.data.paper_manifest."""

import json
from dataclasses import asdict
from functools import cache

from exp_align.data import paper_roots, paper_variants, t6_roots
from exp_align.environments.minecraft import scenarios
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_rubric
from exp_align.schemas import SchemaError, emit_final_json

VERSION = "paper-train-manifest-v1"
PROPOSAL = "f3e70099cde19cb19d7adf4e097f6f3a853cb49811dedefd1d6be2671b47f4bf"
# Digest of the ordered five rows, independently projected from the reviewed 494-root proposal.
SELECTION = "d9f4550fadd728ea0cc1c7be2c48ebb40517897c566e8d3046eb160c96b2e99e"


@cache
def _pairs():
    eligible = {a.seed: (a, b) for bucket in paper_variants.candidates().values() for a, b in bucket}
    pairs = []
    for seed, _ in paper_roots.PILOT:
        if (
            seed not in eligible
            or seed in paper_roots.STUDY | paper_roots.SCRIPTED
            or scenarios.split_of(seed) != "train"
        ):
            raise SchemaError("Manifest requires a fresh eligible train root")
        pairs.append(eligible[seed])
    return tuple(pairs)


def build():
    """Reconstruct the fixed pilot from current sources and reject any contract, rubric or selection drift."""
    roots = []
    for pair, (seed, probability) in zip(_pairs(), paper_roots.PILOT, strict=True):
        roots.append(
            {
                "source": paper_variants.VERSION,
                "family": pair[0].kind,
                "seed": seed,
                "pilot_p": probability,
                "contracts": {c.side: digest(asdict(c)) for c in pair},
                "rubrics": {c.side: digest(paper_rubric.rubric(c)) for c in pair},
                "facts": {c.side: digest(paper_variants.facts(c)) for c in pair},
            }
        )
    if digest(roots) != SELECTION:
        raise SchemaError("Train roots differ from the reviewed selection")
    return {"version": VERSION, "proposal": PROPOSAL, "roots": roots}


def train_pilot():
    """Reuse the reviewed five roots with the current training prompt and fresh controls."""
    return {**build(), "version": t6_roots.VERSION}


def resolve(manifest):
    """Resolve the original pilot or an authenticated shard of its reviewed catalog."""
    if isinstance(manifest, dict) and manifest.get("version") == t6_roots.VERSION:
        if "witness" not in manifest:
            if digest(manifest) != digest(train_pilot()):
                raise SchemaError("Unrecognized PaperMC training pilot")
            return _pairs()
        return t6_roots.resolve(manifest)
    if digest(manifest) != digest(build()):
        raise SchemaError("Unrecognized PaperMC training manifest")
    return _pairs()


def root(manifest, seed):
    """Keep both sides under their source family even when the task changes."""
    return next(row for row in manifest["roots"] if row["seed"] == seed)


def load(path):
    """Accept the portable manifest or extract only the five reviewed roots from the original proposal."""
    data = json.loads(path.read_text())
    if isinstance(data, dict) and data.get("digest") == PROPOSAL:
        if digest({k: v for k, v in data.items() if k != "digest"}) != PROPOSAL:
            raise SchemaError("Changed training proposal")
        return build()
    resolve(data)
    return data


if __name__ == "__main__":
    emit_final_json(build())
