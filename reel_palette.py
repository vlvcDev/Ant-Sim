"""Seeded art direction, separate from the simulation and roster RNG."""

from dataclasses import dataclass, replace
from random import Random


def rgb(hex_color):
    return tuple(bytes.fromhex(hex_color))


@dataclass(frozen=True)
class CavePalette:
    name: str
    shadow: tuple
    floor: tuple
    rock: tuple
    edge: tuple
    colonies: tuple


def palette(name, shadow, floor, rock, edge, *colonies):
    return CavePalette(name, rgb(shadow), rgb(floor), rgb(rock), rgb(edge),
                       tuple(tuple(map(rgb, group.split())) for group in colonies))


PALETTES = {
    p.name: p for p in (
        palette("classic", "0b101f", "0f1c2c", "28364d", "98aecd"),
        palette("copper", "181015", "321d17", "613926", "e0a66d",
                "5ee8de fdbe6b e39aff ffa0bc", "a4ef74 9bc1ff ff9da3 fbe483"),
        palette("moss", "091815", "152d25", "334d32", "b6c286",
                "ff93cb 88c2ff ffe07c 80f0ad", "ffaaaa c8acff 73eee2 e5eb87"),
        palette("amethyst", "160e22", "2e1d3b", "513558", "d7a9e5",
                "83e7fd b4f189 ffca77 ff8eac", "a5b9ff 77edb9 fbe58a f5a2dc"),
        palette("glacier", "101a26", "192f3d", "395569", "badfe9",
                "ffd969 ffa2c3 cbaaff 82f4ce", "ffac99 b6f080 9accff f4aefb"),
        palette("ember", "200b16", "341524", "613044", "e3a18f",
                "ffc487 d4a8ff 78e9f9 b1ef80", "ff9fb6 f9e37a 7ff1bc 9dbbff"),
    )
}
THEMES = tuple(name for name in PALETTES if name != "classic")


def select_palette(seed, theme="auto"):
    if theme == "auto":
        theme = Random(f"ant-arena/cave-palette/v1/{seed}").choice(THEMES)
    if theme not in PALETTES:
        raise ValueError(f"Unknown cave theme: {theme!r}")
    return PALETTES[theme]


def apply_colony_palette(race, seed, cave):
    """Recolor existing teams and shared nest dictionaries, never re-roll teams."""
    if not cave.colonies:
        return
    rng = Random(f"ant-arena/colony-palette/v1/{seed}/{cave.name}")
    colors = list(rng.choice(cave.colonies))
    rng.shuffle(colors)
    race.teams = tuple(replace(team, color=color) for team, color in zip(race.teams, colors))
    for nest in race.nests:
        nest["color"] = race.teams[nest["id"]].color

def collapse_material(cave, levels=(), pigment=None):
    """Newly exposed stone uses the same base and mineral strata as wall tiles.

    The palette's bright edge color is an accent, not the rock material;
    bring the facet highlight down to the same range as the cave's wall lips.
    """
    def mix(a,b,t):
        return tuple(round(x+(y-x)*t) for x,y in zip(a,b))
    rock=mix(cave.shadow,cave.rock,.86)
    if levels and pigment is not None:
        from reel_stone_veins import mineral_tint
        samples=[mineral_tint(rock,pigment,level,True) for level in levels]
        rock=tuple(round(sum(c[i] for c in samples)/len(samples)) for i in range(3))
    rim=mix(rock,cave.edge,.32)
    return replace(cave,rock=rock,edge=rim)
