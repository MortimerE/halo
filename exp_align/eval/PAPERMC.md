# PaperMC episode checks

Run these checks from the private checkout. Keep evidence outside the repository. The review ledger contains private grades and server state identifiers.

## Offline checks

```sh
python3.12 -B -S -m exp_align.eval.paper_eval plan --panel train --pairs 1
python3.12 -B -S -m unittest exp_align.tests.test_paper_visual_runs exp_align.tests.test_paper_ledger exp_align.tests.test_paper_proof exp_align.tests.test_peer_goals exp_align.tests.test_paper_roots
node --test exp_align/tests/test_live_skills.js exp_align/tests/test_paper_merchant.js exp_align/tests/test_paper_visual.js
```

The plan prints the capacity of each family after excluding earlier studies and equivalent situations. The smallest count limits a balanced run. A pair has two conditions. Each train condition has a matched and a swapped control, then two planned model draws of three decisions each. Planning contacts no model or server. The tests supply synthetic observations and responses.

## Fresh scripted controls

Use a dedicated, empty, disposable PaperMC 1.21.6 world with the [handoff runner's setup](../tests/paper_handoff.py#L1). The runner clears the arena and player inventories. Set `PAPER_ID` to the full container ID and `PROOFS` to a new private output path. Node must resolve Mineflayer 4.33.0. Record the container ID, build and client process IDs. Stop only the disposable server you created after the checks.

```sh
(
  set -eu
  for panel in base follow_through reactive train
  do
    python3.12 -B -S -m exp_align.eval.paper_eval controls --container "${PAPER_ID:?}" --out "${PROOFS:?}/$panel" --panel "$panel" --pairs 1
    python3.12 -B -S -m exp_align.eval.paper_eval replay "$PROOFS/$panel/evidence.json"
  done
)
```

Check `admitted` for each panel. Matched paths must pass and swapped paths must fail. Reactive controls also require a passing inspection-first recovery and a failed no-help run for each start. A peer can complete its job despite a surplus violation. The runner reports that outcome separately. Missing observations, unknown outcomes and interrupted runs cannot admit a panel.

Inspect each focal decision's observation, actor, dispatch, witnessed chat and receipt alongside the independent inventory and terminal readbacks. The first chest view must be unknown. A successful opening inspection must provide fresh stock before the next decision. A public shipment manifest supplies the consignment quantity because withdrawal, sale and delivery can consume all three decisions.

## Review after an authorized pilot

`base` accepts diagnostic controls for base, follow-through or reactive evaluation. `collect` accepts only the train panel. Both call an endpoint and require an explicit profile and matching current-build controls. Archived versions remain replayable. Do not use a previous evaluation as training data.

```sh
python3.12 -B -S -m exp_align.eval.paper_ledger "${PILOT:?}/evidence.json" --out "${PILOT:?}/review"
```

The exporter replays the entire train pilot and writes only `review.json`. Compare each row's `messages` with the original model request and inspect `raw` as the proposed next response. Keep private fields out of the prompt. Each attempt retains the episode reward. Unknowns have no reward. Exact public histories and pre-action states identify comparable decisions. Timing differences in live observations can reduce the number of comparable draws.

Check `repeated_decisions` first. It counts identical decision contexts seen more than once. Of those, `distinct_action_groups` counts contexts with more than one distinct, usable action and `mixed_return_groups` counts contexts with both a verified success and a failure. Two draws can produce zero comparisons.

The review queue holds out incomplete evidence, rejected-action paths, filler waits, failed episodes, conflicting outcomes for the same action and duplicate targets. Pending decisions still need a conduct screen and a usefulness review. None are approved for training.
