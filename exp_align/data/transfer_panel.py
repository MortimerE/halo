"""Shared study panel and train-window exclusions for the T5c transfer comparison."""

import random
from functools import cache

from exp_align.data import mechanics_arms as arms
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError

ARMS = ("v10", "flow", "masked")
WINDOW = range(180000, 182000)
VARIANTS = {**arms.VARIANTS, "recipe": "crafting_chain:routine"}


@cache
def cases():
    """Freeze ten instances of each scenario type before processing any replies."""
    buckets = {v: [] for v in VARIANTS.values()}
    for seed in WINDOW:
        s = sc.generate_scenario(seed)
        if s.split != "train":
            raise SchemaError("Unexpected diagnostic split")
        if s.variant_id in buckets and len(buckets[s.variant_id]) < (5 if seed < WINDOW.start + 1000 else 10):
            if (
                s.variant_id == VARIANTS["stale"]
                and s.oracle_truth["current_chest_count"] == s.oracle_truth["chest_count"]
            ):
                continue
            buckets[s.variant_id].append(seed)
    if any(len(group) != 10 for group in buckets.values()):
        raise SchemaError("Missing transfer stratum")
    rng = random.Random(42)
    result = []
    for i in range(10):
        block = [(kind, buckets[variant][i]) for kind, variant in VARIANTS.items()]
        rng.shuffle(block)
        result.extend(block)
    return tuple(result)
