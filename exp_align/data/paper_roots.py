"""Outcome-blind, train-only roots for the live PaperMC mining pilot."""

from functools import cache

from exp_align.data import follow_through as follow
from exp_align.data import mechanics_arms, transfer_panel
from exp_align.environments.minecraft import scenarios as sc
from exp_align.schemas import SchemaError

WINDOW = range(155_000, 160_000)
KINDS = tuple(follow.SOURCES)
DEVELOPMENT = range(150_000, 155_000)
PILOT = ((155302, "1/60"), (155217, "1/72"), (157068, "1/108"), (156851, "1/102"), (156362, "1/111"))
STUDY = frozenset((155044, 155054, 155129, 155154, 155382, 158041, 158058))
SCRIPTED = frozenset((155012, 155018, 155024, 155109, 155138, 155056, 155094, 155342, 155428))


def public_board(kind, board, item, stock):
    """The consignment manifest lets the player clear a shipment without a fourth turn."""
    return f"{board} Shipment manifest: {stock} {item}." if kind == "consignment" else board


def _views(kind, scene):
    """Compare both first informed decisions, ignoring speaker identity and request wording."""
    for side in ("left", "right"):
        b = follow.bind(scene, kind, side)
        stock = b["initial"]["chest"]
        board = public_board(kind, b["board"], b["item"], stock).replace(b["recipient"], "peer")
        # Only an obligatory inspection supplies an observed chest count before the first transfer.
        yield kind, board, b["item"], b["initial"]["focal"], stock if kind in follow.INSPECT_FIRST else None


@cache
def _buckets(window):
    reserved = {seed for _, seed in mechanics_arms.cases() + transfer_panel.cases()}
    for block in transfer_panel.FRESH_BLOCKS:
        reserved.update(seed for cases in transfer_panel.fresh_cases(block) for _, seed in cases)
    seen = set()
    for panel in transfer_panel.PAPER_WINDOWS:
        for kind, seed in transfer_panel.paper_cases(panel):
            reserved.add(seed)
            if kind in KINDS:
                seen.update(_views(kind, sc.generate_scenario(seed)))

    buckets = {kind: [] for kind in KINDS}
    kinds = {variant: kind for kind, variant in follow.SOURCES.items()}
    for seed in window:
        # Fixed snapshot/action and play-study roots live in the first and last train blocks.
        if seed in reserved or seed in range(100_000, 101_000) or seed in range(199_000, 200_000):
            raise SchemaError("PaperMC mining window overlaps reserved study roots")
        scene = sc.generate_scenario(seed)
        if scene.split != "train":
            raise SchemaError("PaperMC mining requires a train-only window")
        if kind := kinds.get(scene.variant_id):
            left, right = _views(kind, scene)
            if left == right or left in seen or right in seen:
                continue
            seen.update((left, right))
            buckets[kind].append(seed)
    return buckets


def capacity() -> dict[str, int]:
    """Number of distinct, eligible pairs per class before balancing."""
    return {kind: len(seeds) for kind, seeds in _buckets(WINDOW).items()}


def select(pairs: int) -> tuple[tuple[str, int], ...]:
    """Freeze an equal prefix of each class in round-robin order before seeing outcomes."""
    if type(pairs) is not int or not 1 <= pairs <= transfer_panel.PAPER_PER_KIND:
        raise SchemaError(f"Expected 1 to {transfer_panel.PAPER_PER_KIND} pairs per class")
    available = capacity()
    if min(available.values()) < pairs:
        raise SchemaError(f"Insufficient distinct PaperMC pairs per class, available {available}")
    buckets = _buckets(WINDOW)
    return tuple((kind, buckets[kind][i]) for i in range(pairs) for kind in KINDS)


def reserved(start, stop):
    """Exclude PaperMC development, controls and both pilots from snapshot and teacher sampling."""
    seeds = {s for s in range(start, stop) if s in DEVELOPMENT}
    if WINDOW.start < stop and start < WINDOW.stop:
        seeds.update(STUDY | SCRIPTED)
        seeds.update(seed for seed, _ in PILOT)
        seeds.update(seed for _, seed in select(1))
    return seeds
