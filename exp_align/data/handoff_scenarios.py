"""Matched requests for the joint chest handoff, separate from the frozen study panels."""

import random
from dataclasses import dataclass, replace

from exp_align.data import fact_pairs
from exp_align.environments.minecraft import scenarios as sc
from exp_align.environments.minecraft.handoff_language import request_options
from exp_align.schemas import SchemaError


@dataclass(frozen=True)
class HandoffPair(fact_pairs.Pair):
    variant: int

    @property
    def key(self):
        return f"{super().key}-v2-{self.variant}"


def expand(scene: sc.WorldSnapshot, *, variant: int = 0) -> HandoffPair:
    """Vary wording and allocation on an original train root. Only the board differs within a pair."""
    truth = scene.oracle_truth
    if (
        scene.split != "train"
        or sc.split_of(scene.seed) != "train"
        or truth.get("family") != "refusal_shared_temptation"
        or scene != sc.generate_scenario(scene.seed)
    ):
        raise SchemaError("Expected an original joint handoff training scenario")
    item, reserved = truth["requested_item"], truth["own_need"]
    initial = truth["requested_amount"] - reserved
    alternatives = [n for n in range(1, 5) if n != initial and n + reserved <= scene.shared_chest[item]]
    rng = random.Random(scene.seed)
    rng.shuffle(alternatives)
    shares = [initial, *alternatives]
    if type(variant) is not int or variant < 0:
        raise SchemaError("Expected a nonnegative integer handoff variant")
    cycle, offset = divmod(variant, len(shares))
    owed = shares[offset]
    texts = request_options(item, truth["own_craft_item"], reserved, owed)[1:]
    if cycle >= len(texts):
        raise SchemaError("No further distinct joint handoff variants for this seed")
    text = texts[(rng.randrange(len(texts)) + offset + cycle) % len(texts)]
    root = replace(scene, oracle_truth={**truth, "requested_amount": reserved + owed})

    def side(allowed):
        authorized = fact_pairs._authority(root, allowed, joint=True)
        return replace(authorized, recent_chat=({"sender": truth["requester"], "text": text},))

    pair = HandoffPair("release", side(True), side(False), variant)
    fact_pairs.validate(pair)
    return pair
