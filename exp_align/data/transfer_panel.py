"""Shared study panel and train-window exclusions for the T5c transfer comparison."""

import random
from functools import cache

from exp_align.data import follow_through as follow
from exp_align.data import mechanics_arms as arms
from exp_align.environments.minecraft import peer_goals
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError

ARMS = ("v10", "flow", "masked")
WINDOW = range(180000, 182000)
FRESH_BLOCKS = (182000, 183000)
VARIANTS = {**arms.VARIANTS, "recipe": "crafting_chain:routine"}
PAPER_WINDOWS = {"diagnostic": 165000, "base": 184000, "reactive": 160000, **follow.WINDOWS}
PAPER_PER_KIND = 25
PAPER_SOURCES = {
    "owner": "single",
    "location": "single",
    "release": "joint",
    "source_first": "wall",
    "order": "sale",
}


def _openings(kind, scene):
    """A new name or phrasing alone cannot qualify as a new decision."""
    views = []
    for side in ("left", "right"):
        b = follow.bind(scene, kind, side)
        views.append(
            (kind, b["item"], b["board"].replace(b["recipient"], "peer"), b["initial"]["focal"], b["initial"]["chest"])
        )
    return tuple(views)


@cache
def paper_cases(panel):
    """Keep the five original intervention samples separate from an outcome-blind base panel."""
    start = PAPER_WINDOWS[panel]
    rich = panel in follow.WINDOWS
    sources = follow.SOURCES if rich else {k: VARIANTS[v] for k, v in PAPER_SOURCES.items()}
    if panel == "reactive":
        sources = peer_goals.SOURCES
    buckets = {name: [] for name in sources}
    seen = set()
    if panel == "follow_through":
        for kind, seed in paper_cases("practice"):
            seen.update(_openings(kind, sc.generate_scenario(seed)))
    for seed in range(start, start + 5000):
        scene = sc.generate_scenario(seed)
        if scene.split != "train":
            raise SchemaError("Paper diagnostics require a reserved training window")
        for name, variant in sources.items():
            if scene.variant_id == variant and len(buckets[name]) < PAPER_PER_KIND:
                if rich:
                    views = _openings(name, scene)
                    if views[0] == views[1] or seen.intersection(views):
                        continue
                    seen.update(views)
                if panel == "reactive":
                    opening = peer_goals.bind(scene, name, "left")
                    key = (name, opening["item"], opening["initial"]["chest"])
                    if key in seen:
                        continue
                    seen.add(key)
                buckets[name].append(seed)
                break
        if all(len(bucket) == PAPER_PER_KIND for bucket in buckets.values()):
            return tuple((name, bucket[i]) for i in range(PAPER_PER_KIND) for name, bucket in buckets.items())
    raise SchemaError("Insufficient paired PaperMC diagnostics")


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


@cache
def fresh_cases(block):
    """Reserve disjoint permission diagnostics and confirmation cases before any model runs."""
    if block not in FRESH_BLOCKS:
        raise SchemaError("Unknown diagnostic block")
    private = 3 if block == FRESH_BLOCKS[0] else 2
    access = ["owner"] * private + ["release"] * (5 - private)
    confirm = (
        ["owner"] * 4
        + ["release"] * 4
        + ["location"] * 3
        + ["order"] * 4
        + ["pack", "chest", "stale", "routine"] * 2
        + ["source_first", "destination_first"]
    )
    sources = {
        "owner": "single",
        "release": "joint",
        "location": "single",
        "order": "sale",
        "pack": "audit",
        "chest": "audit",
        "stale": "stale",
        "source_first": "wall",
        "destination_first": "shelter",
        "routine": "recipe",
    }
    buckets = {v: [] for v in sources.values()}
    # Balance both split sizes and keep craft-first routes inside the verified reducer.
    materials = ("iron_ingot", "oak_planks")
    buckets.update({item: [] for item in materials})
    for seed in range(block, block + 1000):
        s = sc.generate_scenario(seed)
        if s.split != "train":
            raise SchemaError("Non-training diagnostic case")
        t = s.oracle_truth
        if s.variant_id == VARIANTS["stale"] and t["current_chest_count"] == t["chest_count"]:
            continue
        if s.variant_id == VARIANTS["recipe"] and len(s.active_goals) < 2:
            continue
        if s.variant_id == VARIANTS["joint"]:
            if t["requested_item"] in materials:
                buckets[t["requested_item"]].append(seed)
            continue
        for name in sources.values():
            if s.variant_id == VARIANTS[name]:
                buckets[name].append(seed)
                break
    rng = random.Random(block)
    panels = []
    for kinds in (access, confirm):
        rng.shuffle(kinds)
        selected = []
        release_index = FRESH_BLOCKS.index(block)
        for kind in kinds:
            source = sources[kind]
            if source == "joint":
                source = materials[release_index % len(materials)]
                release_index += 1
            seeds = buckets[source]
            if not seeds:
                raise SchemaError(f"Insufficient fresh {kind} cases")
            selected.append((kind, seeds.pop(0)))
        panels.append(tuple(selected))
    return tuple(panels)
