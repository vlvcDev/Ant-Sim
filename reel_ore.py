"""Seeded, purely visual pixel-art mineral deposits for Ant Arena."""

from functools import lru_cache
from random import Random

import pygame as pg


# Each mineral has its own silhouette, mineral tones and shard layout.
# Shards are ordered from the core out so a deposit keeps its main crystal
# until it is almost exhausted, then disappears with the harvest zone.
MINERALS = (
    ("quartz", (30, 74, 98), (96, 219, 238), (217, 253, 255),
     ((12, 19, 6, 14), (7, 20, 4, 8), (17, 21, 4, 10),
      (20, 19, 3, 6), (4, 19, 2, 4), (14, 23, 3, 4))),
    ("amber", (111, 56, 26), (251, 170, 59), (255, 236, 158),
     ((12, 20, 9, 10), (6, 21, 5, 6), (18, 21, 5, 8),
      (21, 17, 3, 5), (4, 17, 3, 4), (10, 23, 5, 4))),
    ("rose", (91, 35, 80), (243, 120, 174), (255, 222, 227),
     ((12, 20, 6, 11), (17, 20, 5, 13), (7, 21, 4, 9),
      (4, 18, 3, 6), (20, 21, 4, 5), (10, 23, 3, 5))),
    ("jade", (27, 82, 60), (103, 220, 149), (223, 254, 191),
     ((12, 21, 8, 11), (18, 18, 5, 9), (6, 20, 5, 8),
      (20, 22, 4, 5), (3, 17, 3, 5), (10, 23, 3, 4))),
)

SHADOW = (7, 15, 24)


def site_styles(seed, deposits):
    """Give the cave all mineral styles without touching the match RNG."""
    rng = Random(f"ant-arena/ore/v1/{seed}")
    deck = []
    styles = {}
    for deposit in deposits:
        if not deck:
            deck = list(range(len(MINERALS)))
            rng.shuffle(deck)
        styles[deposit["position"]] = (deck.pop(), rng.randrange(4))
    return styles


def shard_count(value, initial):
    if value <= 0 or initial <= 0:
        return 0
    return min(6, (6 * value + initial - 1) // initial)


def _shade(rgb):
    return tuple(round(value * .58) for value in rgb)


def _crystal(surface, kind, x, y, width, height, seam, mineral, shine):
    left, right, top = x-width//2, x+(width+1)//2, y-height
    if kind == "quartz":
        shape = [(left, y-1), (left, top+3), (x, top), (right, top+4), (right, y-2), (x, y)]
        face = [(left, top+3), (x, top), (x+1, top+5), (x, y), (left, y-1)]
    elif kind == "amber":
        shape = [(left-1, y-2), (left, top+3), (x-1, top), (right-1, top+1),
                 (right+1, y-4), (right-1, y), (x-2, y+1)]
        face = [(left, top+3), (x-1, top), (right-1, top+1), (x+1, top+5), (left, y-2)]
    elif kind == "rose":
        shape = [(left-1, y-3), (left, top+4), (x+2, top), (right+1, top+4), (right, y-1), (x, y)]
        face = [(left, top+4), (x+2, top), (x+2, top+5), (x, y), (left-1, y-3)]
    else:
        shape = [(left-1, y-4), (left, top+2), (x+1, top), (right+1, top+3),
                 (right, y-2), (x, y+1)]
        face = [(left, top+2), (x+1, top), (right+1, top+3), (x, top+6), (left-1, y-4)]
    pg.draw.polygon(surface, SHADOW, shape, 3)
    pg.draw.polygon(surface, seam, shape)
    pg.draw.polygon(surface, mineral, face)
    pg.draw.line(surface, shine, shape[1], shape[2], 1)


@lru_cache(maxsize=192)
def _deposit_sprite(mineral_index, variant, count, footprint):
    style, seam, mineral, shine, layout = MINERALS[mineral_index]
    surface = pg.Surface((26, 26), pg.SRCALPHA)
    if not count:
        return surface
    # Rough bedrock rather than a UI frame: sparse edge pixels and broken seams.
    bedrock = [(1,20),(3,16),(8,15),(10,12),(17,13),(21,16),(24,17),
               (25,21),(22,24),(15,25),(10,23),(5,24)]
    pg.draw.polygon(surface, SHADOW, bedrock)
    pg.draw.polygon(surface, _shade(seam), [(3,20),(7,17),(10,18),(16,16),
                                           (22,18),(24,21),(20,23),(15,24),(8,22)])
    pg.draw.lines(surface, seam, False, [(4,20),(8,20),(10,22),(15,22)], 1)
    pg.draw.line(surface, seam, (18,19), (22,19), 1)
    # Outer crystals disappear first; drawing back to front preserves overlap.
    for j in sorted(range(count), key=lambda i: layout[i][1]):
        x,y,w,h = layout[j]
        h += ((variant + j) % 3) - 1
        _crystal(surface, style, x, y, w, h, seam, mineral, shine)
    if variant % 2:
        surface = pg.transform.flip(surface, True, False)
    return pg.transform.scale(surface, (footprint, footprint))


def draw_site(canvas, deposit, center, cell, style, tick):
    count = shard_count(deposit["value"], deposit["initial"])
    if not count:
        return
    index, variant = style
    footprint = deposit["size"] * cell + (12 if deposit["size"] <= 2 else 10)
    sprite = _deposit_sprite(index, variant, count, footprint)
    cx, cy = center
    # Align the cluster's base with the deposit and let the crystals rise above it.
    x, y = cx-footprint//2, cy-footprint*5//8
    canvas.blit(sprite, (x, y))
    phase = (tick+13*variant+cx+cy) % 89
    if count > 2 and phase < 5:
        shine = MINERALS[index][3]
        px, py = cx+(-5 if variant % 2 else 5), y+footprint//3
        pg.draw.line(canvas, shine, (px-3,py), (px+3,py), 1)
        pg.draw.line(canvas, shine, (px,py-3), (px,py+3), 1)
