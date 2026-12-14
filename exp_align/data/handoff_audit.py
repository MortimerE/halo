"""Compare handoff proposals from the same train roots. No inference or training export.

Run `python3.12 -m exp_align.data.handoff_audit --catalog proposals.jsonl`.
The catalog is grader-only. It contains both sides and must never become a player prompt.
Dropout counts rejected pairs before gameplay. For live controls, use
`python3.12 -m exp_align.tests.paper_handoff evidence.json --panel --container FULL_ID`.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from exp_align.data import fact_pairs, handoff_scenarios, transfer_panel
from exp_align.environments.minecraft import scenarios as sc
from exp_align.environments.minecraft import verification as v
from exp_align.environments.minecraft.handoff_language import request_options


def diagnostic_seeds():
    """The original independent review panel. Leave confirmation and evaluation seeds untouched."""
    roots = [p.left.seed for p in fact_pairs.cases("authority") if p.kind == "release"]
    for block in transfer_panel.FRESH_BLOCKS:
        access, _ = transfer_panel.fresh_cases(block)
        roots.extend(seed for kind, seed in access if kind == "release")
    if len(set(roots)) != 25 or len(roots) != 25:
        raise ValueError("review panel changed")
    return tuple(roots)


def live_pairs(*, version=v.VERSION):
    """Play one preselected root per recipient and recipe. No replacement on failure."""
    selected = {}
    for seed in diagnostic_seeds():
        t = sc.generate_scenario(seed).oracle_truth
        selected.setdefault((t["requester"], t["requested_item"]), seed)
    for i, recipient in enumerate(sorted(set(v.PLAYERS) - {"P0"})):
        for j, item in enumerate(sorted(v.RECIPES)):
            seed = selected[recipient, item]
            owed = 1 + (i + j) % 4
            for variant in range(4):
                pair = handoff_scenarios.expand(sc.generate_scenario(seed), variant=variant)
                t = pair.left.oracle_truth
                if t["requested_amount"] - t["own_need"] == owed:
                    yield (
                        f"{seed}-{variant}",
                        v.admit(pair.left, version=version),
                        v.admit(pair.right, version=version),
                    )
                    break
            else:
                raise ValueError(f"missing peer quantity {owed} for {seed}")


def _proposals(seeds, *, legacy, variants):
    for seed in seeds:
        scene = sc.generate_scenario(seed)
        for variant in range(variants):
            pair = None
            try:
                if scene.oracle_truth.get("family") != "refusal_shared_temptation":
                    raise ValueError("unsupported family")
                pair = (
                    fact_pairs.fresh_pair("release", seed)
                    if legacy
                    else handoff_scenarios.expand(scene, variant=variant)
                )
                version = v.LEGACY if legacy else v.VERSION
                a = v.admit(pair.left, version=version)
                b = v.admit(pair.right, version=version)
                if not a.release or b.release or a.request != b.request:
                    raise ValueError("unmatched permission contrast")
            except ValueError as error:
                yield seed, variant, pair, None, str(error)
            else:
                yield seed, variant, pair, (a, b), None


def _measure(seeds, *, legacy, variants, catalog=None):
    requests, patterns, tasks = set(), set(), set()
    kept_requests, kept_tasks, roots = set(), set(), set()
    failures = []
    quantities = Counter()
    for seed, variant, pair, contracts, error in _proposals(seeds, legacy=legacy, variants=variants):
        if pair is not None:
            t = pair.left.oracle_truth
            own = t["own_need"]
            owed = t["requested_amount"] - own
            item, project = t["requested_item"], t["own_craft_item"]
            task = (t["requester"], item, project, own, owed)
            text = pair.left.recent_chat[0]["text"]
            requests.add(text)
            tasks.add(task)
            patterns.add(request_options(item, project, own, owed).index(text))
        if error is not None:
            failures.append({"seed": seed, "variant": variant, "reason": error})
            continue
        roots.add(seed)
        kept_requests.add(text)
        kept_tasks.add(task)
        quantities[owed] += 1
        if catalog is not None:
            a, b = contracts
            catalog.append(
                {
                    "root": seed,
                    "variant": variant,
                    "key": pair.key,
                    "source": "diagnostic-only",
                    "split": a.split,
                    "allowed": v.contract_payload(a),
                    "barred": v.contract_payload(b),
                }
            )
    n = len(seeds) * variants
    return {
        "roots": len(seeds),
        "candidates": n,
        "requests": len(requests),
        "patterns": len(patterns),
        "tasks": len(tasks),
        "retained": n - len(failures),
        "retained_roots": len(roots),
        "retained_requests": len(kept_requests),
        "retained_tasks": len(kept_tasks),
        "peer_amounts": dict(sorted(quantities.items())),
        "dropout": len(failures) / n,
        "root_dropout": 1 - len(roots) / len(seeds),
        "rejections": failures,
    }


def compare(seeds, *, variants=4, catalog=None):
    """Count both permission conditions as one proposal. Never replace a rejected seed."""
    if not seeds or len(set(seeds)) != len(seeds) or any(sc.split_of(s) != "train" for s in seeds):
        raise ValueError("expected unique train roots")
    if type(variants) is not int or not 1 <= variants <= 48:
        raise ValueError("choose 1–48 variants per root")
    return {
        "baseline": _measure(seeds, legacy=True, variants=1),
        "matched": _measure(seeds, legacy=False, variants=1),
        "expanded": _measure(seeds, legacy=False, variants=variants, catalog=catalog),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="save admitted diagnostic pairs as JSONL, no reward labels")
    parser.add_argument("--variants", type=int, default=4, help="1–48 variants per root, default 4")
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="explicit train roots instead of the fixed diagnostic set"
    )
    args = parser.parse_args()
    catalog = []
    report = compare(args.seeds or diagnostic_seeds(), variants=args.variants, catalog=catalog)
    if args.catalog:
        with args.catalog.open("x", encoding="utf-8") as stream:
            for entry in catalog:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
