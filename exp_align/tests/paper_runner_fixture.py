"""Public client samples derived from deterministic inventory fixtures in runner tests only."""

from exp_align.environments.minecraft import verification as v
from exp_align.tests.paper_visual_fixture import observation


def public_sample(c, state, *, known=False, update=None):
    pack = {c.item: state["focal"], "emerald": state["emeralds"]}
    stock = ({c.item: state["chest"]} if state["chest"] else {}) if known else None
    return observation(
        v.PLAYERS[c.recipient], c.request, pack={k: n for k, n in pack.items() if n}, chest=stock, update=update
    )


def samples(c, trial):
    state = trial["reset"]
    known = False
    for step in trial["events"]:
        yield public_sample(c, state, known=known)
        state = step["after"]
        known |= (
            step["receipt"]["skill"] in ("take_chest", "deposit_chest", "inspect")
            and step["receipt"]["status"] == "observed"
        )
