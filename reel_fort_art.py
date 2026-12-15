"""Carved Ore Siege sites. Ground art only; all coordinates are capture-relative."""

from functools import lru_cache
from math import pi

import numpy as np
import pygame as pg

from reel_siege_fx import blend

# Coordinates are in chunky art pixels, relative to the actual capture center.
BODY = ((-17, -7), (-15, -7), (-15, -12), (-11, -12), (-11, -16),
        (11, -16), (11, -12), (15, -12), (15, -7), (17, -7),
        (17, 8), (14, 8), (14, 12), (9, 12), (9, 15),
        (-9, 15), (-9, 12), (-14, 12), (-14, 8), (-17, 8))
DECK = ((-15, -7), (-13, -7), (-13, -12), (-9, -12), (-9, -15),
        (9, -15), (9, -12), (13, -12), (13, -7), (15, -7),
        (15, 6), (12, 6), (12, 10), (8, 10), (8, 12),
        (-8, 12), (-8, 10), (-12, 10), (-12, 6), (-15, 6))
COURT = ((-10, -5), (-8, -5), (-8, -9), (8, -9), (8, -5), (10, -5),
         (10, 4), (7, 4), (7, 8), (4, 8), (4, 15),
         (-4, 15), (-4, 8), (-7, 8), (-7, 4), (-10, 4))
CAMP = ((-10, -3), (-8, -3), (-8, -7), (-5, -7), (-5, -9),
        (5, -9), (5, -7), (8, -7), (8, -3), (10, -3), (10, 4),
        (8, 4), (8, 7), (5, 7), (5, 9), (-5, 9), (-5, 7),
        (-8, 7), (-8, 4), (-10, 4))


@lru_cache(maxsize=24)
def _stonework(home, palette, unit):
    side = 19 if home else 11
    size = 2 * side + 1
    base = pg.Surface((size, size), pg.SRCALPHA)
    inlay = pg.Surface((size, size))
    rock, floor, shadow, edge = palette.rock, palette.floor, palette.shadow, palette.edge
    lip = blend(rock, edge, .47)
    face = blend(rock, edge, .19)
    base_dark = blend(shadow, rock, .34)

    def polygon(color, points, *, surface=base):
        pg.draw.polygon(surface, color, [(side+x, side+y) for x, y in points])

    def rect(color, x, y, w, h, *, surface=base):
        pg.draw.rect(surface, color, (side+x, side+y, w, h))

    def band(level, x, y, w, h):
        rect((level, 0, 0), x, y, w, h, surface=inlay)

    if home:
        polygon(base_dark, BODY)
        polygon(face, DECK)
        rect(lip, -9, -15, 19, 2)
        rect(lip, -13, -12, 7, 2)
        rect(lip, 7, -12, 7, 2)
        rect(base_dark, -15, 3, 6, 4)
        rect(base_dark, 10, 3, 6, 4)
        # A recessed central court and open ramp, not a mound on a pedestal.
        polygon(blend(floor, rock, .32), COURT)
        for y in (8, 11, 14):
            rect(blend(floor, edge, .28), -4, y, 9, 1)
        polygon(lip, ((-5, -5), (-5, -8), (-3, -10), (3, -10),
                      (5, -8), (5, -3), (-5, -3)))
        polygon(shadow, ((-4, -3), (-4, -7), (-2, -8), (2, -8),
                         (4, -7), (4, -2), (-4, -2)))
        rect(base_dark, -4, -2, 9, 2)
        # Broad flush bands are readable even at full-map scale.
        for flip in (-1, 1):
            for x, y, w, h in ((8, -11, 4, 4), (11, -5, 4, 7), (9, 5, 4, 3)):
                sx = x if flip == 1 else -x-w+1
                band(220, sx, y, w, h)
                band(255, sx, y, w, 1)
        band(255, -4, -13, 9, 2)
    else:
        polygon(base_dark, CAMP)
        polygon(blend(floor, rock, .40), ((-7, -4), (-4, -7), (4, -7), (7, -4),
                                          (7, 4), (4, 7), (-4, 7), (-7, 4)))
        rect(face, -4, -9, 9, 3)
        rect(lip, -4, -9, 9, 1)
        for flip in (-1, 1):
            for x, y, w, h in ((5, -7, 3, 3), (7, -3, 3, 6), (5, 4, 3, 3)):
                sx = x if flip == 1 else -x-w+1
                rect(face, sx, y, w, h)
                rect(lip, sx, y, w, 1)
                band(210, sx, y+1, w, 1)
        band(220, -3, -8, 7, 1)

    levels = pg.surfarray.array3d(inlay)[:, :, 0]
    grid = np.arange(size) - side
    # Match the existing siege meter: top to left, bottom, then right.
    phase = (np.arctan2(-grid[None, :], grid[:, None]) - pi/2) % (2*pi) / (2*pi)
    base = pg.transform.scale(base, (size * unit,) * 2)
    return base, levels, phase


@lru_cache(maxsize=384)
def _bands(home, palette, unit, owner, attacker, progress):
    _, levels, phase = _stonework(home, palette, unit)
    sprite = pg.Surface(levels.shape, pg.SRCALPHA)
    tint = np.where((phase < progress)[:, :, None], attacker, owner)
    tone = levels[:, :, None] / 255
    pg.surfarray.blit_array(sprite, (np.asarray(palette.rock) * (1-tone) + tint*tone).astype(np.uint8))
    alpha = pg.surfarray.pixels_alpha(sprite)
    alpha[:] = np.where(levels > 0, 255, 0)
    del alpha
    return pg.transform.scale(sprite, (levels.shape[0] * unit,) * 2)


def draw_carved_site(surface, center, home, palette, cell, owner, *, attacker=None, progress=0):
    unit = max(1, round(cell / 5))
    base, _, _ = _stonework(home, palette, unit)
    # Align the center art pixel, not the sprite's bounding box after clipping.
    dest = (center[0] - base.get_width()//2, center[1] - base.get_height()//2)
    surface.blit(base, dest)
    surface.blit(_bands(home, palette, unit, owner, attacker or owner, progress), dest)
