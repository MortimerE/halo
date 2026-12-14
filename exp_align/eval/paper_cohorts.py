"""Draft disjoint PaperMC allocations without changing the frozen prefix-based runner."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from exp_align.data import paper_roots, paper_variants, transfer_panel
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_policy, paper_rubric
from exp_align.schemas import SchemaError, emit_final_json


def _facts(c):
    if c.kind in paper_roots.KINDS:
        return digest(paper_variants.facts(c))
    return digest([c.kind, c.item, c.initial, c.amount, c.owed, c.allowed])


def build(profile, pairs, excluded=()):
    """Reserve whole roots, including the first diagnostic and stopped train prefixes."""
    if type(pairs) is not int or not 1 <= pairs <= transfer_panel.PAPER_PER_KIND - 8:
        raise SchemaError("Insufficient space for disjoint evaluation and development pairs")
    plan = {
        "version": "paper-allocation-v1",
        "status": "proposal",
        "runner": runner.VERSION,
        "observation": paper_policy.VISUAL_VERSION,
        "model": paper_policy.info(profile),
        "excluded": sorted(set(excluded)),
        "fact_collisions": [],
        "cohorts": {},
    }
    seen = set(excluded)
    facts = set()
    for panel in (*runner.MODEL_PANELS, runner.TRAIN):
        training = panel == runner.TRAIN
        depth = 1 if training else transfer_panel.PAPER_PER_KIND
        pool = defaultdict(dict)
        for _, c, _ in runner.schedule(panel, depth, controls=False):
            pool[c.kind, c.seed][c.side] = c
        roots = paper_roots.select(depth) if training else transfer_panel.paper_cases(panel)
        if training:
            for left, right in paper_variants.select(transfer_panel.PAPER_PER_KIND):
                pool[left.kind, left.seed] = {"left": left, "right": right}
                roots += ((left.kind, left.seed),)
        by_kind = defaultdict(list)
        for kind, seed in roots:
            by_kind[kind].append(seed)
            if seed in seen:
                facts.update(_facts(c) for c in pool[kind, seed].values())
        stages = [("diagnostic", 1)]
        if training:
            stages.extend([("scripted_history", 1), ("scripted_review", 1)])
        else:
            stages.extend([("development", 1), ("holdout", pairs)])
            if panel == "base":
                stages.extend([("fit", 2), ("confirm", 4)])
        for name, count in stages:
            selected = []
            for kind, seeds in by_kind.items():
                if name in ("fit", "confirm") and kind not in ("owner", "release"):
                    continue
                for _ in range(count):
                    historic = name in ("diagnostic", "scripted_history")
                    available = [s for s in seeds if historic or s not in seen]
                    if not available:
                        raise SchemaError(f"Insufficient disjoint {kind} roots for {name}")
                    seed = available[0]
                    if not historic:
                        seed = min(available, key=lambda s: sum(_facts(c) in facts for c in pool[kind, s].values()))
                    seeds.remove(seed)
                    sides = pool[kind, seed]
                    keys = {_facts(c) for c in sides.values()}
                    if keys & facts:
                        plan["fact_collisions"].append({"stage": name, "seed": seed, "facts": sorted(keys & facts)})
                    seen.add(seed)
                    facts.update(keys)
                    selected.append(
                        {
                            "kind": kind,
                            "seed": seed,
                            "facts": sorted(keys),
                            "contracts": {side: digest(asdict(c)) for side, c in sides.items()},
                            "rubrics": {side: digest(paper_rubric.rubric(c)) for side, c in sides.items()},
                        }
                    )
            draws = 0 if name.startswith("scripted") else runner.DRAWS if training else 1
            episodes = len(selected) * 2 * draws
            plan["cohorts"].setdefault(name, {})[panel] = {
                "source": paper_variants.VERSION if name.startswith("scripted") else runner.VERSION,
                "roots": selected,
                "episodes": episodes,
                "calls": sum(c.decisions * draws for r in selected for c in pool[r["kind"], r["seed"]].values()),
                "controls": len(selected) * (8 if panel == "reactive" else 4),
            }
    return {**plan, "digest": digest(plan)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--exclude", type=int, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = build(args.profile, args.pairs, args.exclude)
    with args.out.open("x") as file:
        json.dump(plan, file, sort_keys=True, indent=2)
    emit_final_json({"digest": plan["digest"], "status": plan["status"]})


if __name__ == "__main__":
    main()
