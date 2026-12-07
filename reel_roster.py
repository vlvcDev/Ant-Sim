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

REGULAR = (
    ("Ada", "Mira", "Rowan", "Iris", "Jules", "Nora", "Quinn", "Theo"),
    ("Flint", "Reed", "Vale", "Wren", "Ash", "Ferris", "Arden", "Moss"),
    ("Stone", "Wells", "North", "Banks", "Gray", "Lane", "Brooks", "Pike"),
)
GOOFY = (
    ("Sir", "Doctor", "Captain", "Auntie", "Baron", "Major", "Tiny", "Chief"),
    ("Crumb", "Beans", "Tater", "Pickle", "Noodle", "Nugget", "Wobble", "Spud"),
    ("McSnack", "Boots", "Zooms", "Jr.", "III", "Pants", "Wiggles", "No-Socks"),
)


@dataclass(frozen=True)
class Team:
    parts: tuple[str, str, str]
    color: tuple[int, int, int]
    goofy: bool

    @property
    def name(self):
        return " ".join(self.parts)

    @property
    def callsign(self):
        return self.parts[1]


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
    regular_calls = iter(rng.sample(REGULAR[1], TEAM_COUNT))
    goofy_calls = iter(rng.sample(GOOFY[1], TEAM_COUNT))
    roster = []
    for i, color in enumerate(colors):
        goofy = i in styles
        parts = GOOFY if goofy else REGULAR
        callsign = next(goofy_calls if goofy else regular_calls)
        roster.append(Team((rng.choice(parts[0]), callsign, rng.choice(parts[2])), color, goofy))
    return tuple(roster)
