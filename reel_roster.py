"""Seeded palette and three-part names for an Ant Arena episode."""

from colorsys import rgb_to_hsv
from dataclasses import dataclass
from itertools import combinations
from random import Random

TEAM_COUNT = 4

# Bright, saturated choices remain readable against the dark blue cave.
PALETTE = (
    (255, 94, 110), (255, 142, 69), (252, 201, 74), (248, 237, 91),
    (184, 240, 75), (111, 238, 113), (83, 237, 177), (77, 232, 231),
    (61, 183, 255), (117, 157, 255), (174, 138, 255), (218, 132, 255),
    (252, 111, 225), (255, 146, 188),
)

REGULAR_PREFIXES = ("Flint", "Reed", "Vale", "Wren", "Ash", "Ferris", "Arden", "Moss")
GOOFY_PREFIXES = ("Crumb", "Beans", "Tater", "Pickle", "Noodle", "Nugget", "Wobble", "Spud")

# Each ending specifies the middle slot and postfix together, so the
# capitalization and spacing of compounds and standalone names stay natural.
REGULAR_ENDINGS = (
    ("", ""), ("", "wick"), ("", "wood"), ("", "well"), ("", "ridge"),
    (" ", "Stone"), (" ", "Wells"), (" ", "North"), (" ", "Brooks"), (" ", "Gray"),
)
GOOFY_ENDINGS = (
    ("", ""), ("", "sworth"), ("", "boots"), ("", "snout"), ("", "pants"),
    (" ", "McSnack"), (" ", "Jr."), (" ", "III"), (" ", "No-Socks"), (" ", "the Bold"),
)


@dataclass(frozen=True)
class Team:
    parts: tuple[str, str, str]
    color: tuple[int, int, int]
    goofy: bool

    @property
    def name(self):
        return "".join(self.parts).rstrip()

    @property
    def callsign(self):
        return self.parts[0]


def hue_distance(a, b):
    difference = abs(rgb_to_hsv(*a)[0] - rgb_to_hsv(*b)[0])
    return min(difference, 1 - difference)


PALETTE_COMBOS = tuple(
    batch for batch in combinations(PALETTE, TEAM_COUNT)
    if all(hue_distance(a, b) >= 0.115 for a, b in combinations(batch, 2))
)


def make_roster(seed):
    # Keep the cosmetic draws separate from map generation and match physics.
    rng = Random(f"ant-arena/roster/v1/{seed}")
    colors = list(rng.choice(PALETTE_COMBOS))
    rng.shuffle(colors)
    styles = set(rng.sample(range(TEAM_COUNT), rng.randrange(1, TEAM_COUNT)))
    regular_calls = iter(rng.sample(REGULAR_PREFIXES, TEAM_COUNT))
    goofy_calls = iter(rng.sample(GOOFY_PREFIXES, TEAM_COUNT))
    roster = []
    for i, color in enumerate(colors):
        goofy = i in styles
        prefix = next(goofy_calls if goofy else regular_calls)
        middle, postfix = rng.choice(GOOFY_ENDINGS if goofy else REGULAR_ENDINGS)
        roster.append(Team((prefix, middle, postfix), color, goofy))
    return tuple(roster)
