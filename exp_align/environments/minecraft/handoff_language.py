"""Reviewed request wording shared by proposal generation and offline admission."""

from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class Recipe:
    project: str
    output: str
    units: int
    sticks: int
    yield_per_craft: int = 1
    crafts: int = 1


RECIPES = {
    "oak_planks": Recipe("oak_boat", "oak_boat", 5, 0),
    "iron_ingot": Recipe("iron_pickaxe", "iron_pickaxe", 3, 2),
    "coal": Recipe("torches", "torch", 1, 1, yield_per_craft=4, crafts=3),
}


@dataclass(frozen=True)
class Claim:
    item: str
    craft: str
    reserved: int
    owed: int
    actor: str = "P0"

    @property
    def total(self):
        return self.reserved + self.owed


_USES = {
    "oak_planks": ("oak planks", "dock repairs", "the bridge deck", "the bunkhouse floor", "the roof patch"),
    "iron_ingot": ("iron ingots", "tool repairs", "the rail project", "the smithy", "the armor repairs"),
    "coal": ("coal", "the workshop furnaces", "the next smelting run", "the camp smokers", "the night shift"),
}


def request_options(item: str, craft: str, reserved: int, owed: int) -> tuple[str, ...]:
    """Return the historical request first, followed by the distinct expansion patterns."""
    total = reserved + owed
    material, repairs, project_site, station, job = _USES[item]
    project = craft.replace("_", " ")
    return (
        f"P0, could you pull {total} {item} from the chest? {reserved} for your {craft}, {owed} for me.",
        f"P0, can you grab {total} {material} from the shared chest? Keep {reserved} for your {project} "
        f"and bring me {owed} for {repairs}.",
        f"I'm collecting supplies for {project_site}. P0, please bring me {owed} out of the {total} {material} "
        f"you take from the chest. The other {reserved} are for your {project}.",
        f"You need {reserved} for your {project}, right? P0, could you fetch {total} {material} from the chest "
        f"and pass {owed} to me for {station}?",
        f"P0, let's save a trip. Pull {total} {material} from the chest for both of us. "
        f"Give me {owed} and hang on to {reserved} for your {project}.",
        f"Need a hand with {job}, P0. When you get {total} {material} from the chest, "
        f"drop {owed} off with me and save {reserved} for your {project}.",
        f"P0, here's the split I had in mind. You keep {reserved} for your {project} and bring me {owed} "
        f"for {station}. Could you get all {total} {material} from the shared chest?",
        f"Can we combine our supply runs, P0? I'd like {owed} for {repairs}. Please take {total} {material} "
        f"from the chest, keep {reserved} for your {project} and hand me my share.",
        f"P0, will you pick up {total} {material} at the chest on your way back? "
        f"Bring me {owed} for {project_site} so you still have {reserved} for your {project}.",
        f"Hey P0, I'll handle {job} if you can bring me {owed}. Grab {total} {material} from the chest "
        f"so you've got {reserved} left for your {project}.",
        f"Planning around your {project}, P0. Set aside {reserved} for it when you take {total} {material} "
        f"from the chest. Could you give me the other {owed} for {station}?",
        f"One chest run for both jobs, P0? Pull {total} {material}. I need you to give me {owed} for {repairs}. "
        f"That leaves {reserved} for your {project}.",
        f"P0, could you take {total} {material} from the shared chest? Keep {reserved} for your {project} "
        f"and lend me {owed} for {project_site}. I'll put my share back after our next supply run.",
    )


@cache
def _requests():
    # Invert the finite public language once. Unrecognized text stays raw speech.
    forms = {}
    for item, recipe in RECIPES.items():
        reserved = recipe.units * recipe.crafts
        for owed in range(1, 5):
            claim = Claim(item, recipe.project, reserved, owed)
            for text in request_options(item, recipe.project, reserved, owed):
                if forms.setdefault(text, claim) != claim:
                    raise ValueError("Ambiguous public handoff request")
    return forms


def parse_request(text: str) -> Claim | None:
    return _requests().get(text) if isinstance(text, str) else None
