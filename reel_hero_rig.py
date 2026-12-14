"""Opt-in layered cutout for the Ore Siege hero. Never updates match state."""

from functools import lru_cache
from math import cos, hypot, pi, sin

import pygame as pg

from reel_ant_sprites import HERO_GLINT, HERO_GOLD, HERO_SHADE, INK, blend

RADIUS = 20
FACINGS = 16
STEPS = 8
STRIKES = 4
# Hulls are oriented toward positive x, with the three leg pairs on the thorax.
ABDOMEN = ((-13.2, 0), (-11, -3.4), (-7.4, -3.6), (-4.8, -1.6),
           (-4.8, 1.6), (-7.4, 3.6), (-11, 3.4))
THORAX = ((-4, 0), (-2.6, -2.6), (2.2, -2.9), (4.2, -1.5),
          (4.2, 1.5), (2.2, 2.9), (-2.6, 2.6))
HEAD = ((3.9, 0), (5.9, -2.6), (9, -2.7), (10.7, -1.1),
        (10.7, 1.1), (9, 2.7), (5.9, 2.6))


def leg_paths(phase, strike):
    """Two alternating tripods: three feet support the body while three swing."""
    swing = 0 if phase < 0 else sin(2 * pi * phase / STEPS)
    lift = 0 if phase < 0 else cos(2 * pi * phase / STEPS)
    for side in (-1, 1):
        for j, anchor in enumerate((-2.4, 0, 2.5)):
            tripod = -1 if (j + (side == 1)) % 2 else 1
            reach = swing * tripod * (1.85 - .28 * strike)
            raised = max(0, lift * tripod) * (1.25 if strike == 0 else .28)
            spread = (5.6, 6.4, 5.4)[j] + .15 * strike
            yield ((anchor, side * 1.8, 2.15),
                   (anchor + (-1.7, 0, 1.8)[j] + reach * .35, side * 4.15, 2.0 + raised * .7),
                   ((-6, 0, 6.7)[j] + reach, side * spread, raised))


@lru_cache(maxsize=640)
def hero_cutout(color, facing, phase, strike):
    """Project hand-authored layers onto the existing pixel canvas."""
    tile = pg.Surface((2 * RADIUS + 1,) * 2, pg.SRCALPHA)
    angle = facing * 2 * pi / FACINGS
    co, si = cos(angle), sin(angle)
    kick = (0, .65, 1.3, 2.15)[strike]

    def project(u, v, h, flex=1.):
        # Fixed camera elevation; height always rises up the screen.
        return RADIUS + (u - kick * flex) * co - v * si, RADIUS + (u - kick * flex) * si + v * co - .8 * h

    def pixels(u, v, h, flex=1.):
        return tuple(round(a) for a in project(u, v, h, flex))

    def stroke(path, coat, outline=2, flex=None):
        coords = [pixels(*p, 1. if flex is None else flex[i]) for i, p in enumerate(path)]
        pg.draw.lines(tile, INK, False, coords, outline)
        pg.draw.lines(tile, coat, False, coords)

    def plate(hull, lower, upper, coat, broad=1):
        low = [pixels(u, v, lower) for u, v in hull]
        high = [pixels(u, v, upper) for u, v in hull]
        pg.draw.polygon(tile, INK, low)
        seams = [(low[i], low[i-1], high[i-1], high[i]) for i in range(len(hull))]
        for edge in sorted(seams, key=lambda q: sum(p[1] for p in q)):
            pg.draw.polygon(tile, INK, edge)
            if broad:
                pg.draw.line(tile, blend(INK, coat, .64), edge[2], edge[3])
        pg.draw.polygon(tile, coat, high)
        pg.draw.polygon(tile, INK, high, 1)
        # A single consistent highlight on the upper-left edge, not a gradient.
        rim = sorted(range(len(hull)), key=lambda i: high[i][0] + high[i][1])
        a = rim[0]
        b = min(((a-1) % len(hull), (a+1) % len(hull)), key=lambda i: high[i][0] + high[i][1])
        pg.draw.line(tile, blend(coat, HERO_GLINT, .51), high[a], high[b])

    # Feet farther from the viewer get a darker material. All six connect to
    # the same thorax and are painted beneath it, including the raised tripod.
    legs = sorted(leg_paths(phase, strike), key=lambda p: project(*p[-1], 0.)[1])
    for i, path in enumerate(legs):
        metal = blend(blend(INK, color, .67), HERO_GOLD, .24 if i < 3 else .58)
        stroke(path, metal, flex=(1., .42, 0.))

    for side in (-1, 1):
        antenna_height = 3.6 + (.6 if phase in (1, 2, 3, 4) else 0)
        stroke(((8.6, side * 1.4, 3.0), (11.0, side * 3.5, 3.6),
                (13.6, side * 3.15, antenna_height)), blend(color, HERO_GOLD, .7))
        jaw_spread = .7 + strike * .26
        stroke(((9.7, side * 1.12, 2.65), (11.7, side * 1.8, 2.5),
                (12.6, side * jaw_spread, 2.4)), HERO_GLINT)

    # The connector is deliberately much narrower than any armor plate.
    stroke(((-7.2, 0, 1.6), (-2.2, 0, 2.2), (6.0, 0, 2.3)), HERO_SHADE, 3)
    sections = (
        (ABDOMEN, 1.25, 3.5, blend(color, INK, .11)),
        (THORAX, 1.0, 4.3 - .2 * strike, HERO_GOLD),
        (HEAD, 1.25, 3.3 - .24 * strike, blend(color, HERO_GOLD, .29)),
    )
    for hull, low, high, coat in sorted(
            sections, key=lambda p: sum(project(u, v, p[2])[1] for u, v in p[0])/len(p[0])):
        plate(hull, low, high, coat)
    for side in (-1, 1):
        pg.draw.circle(tile, INK, pixels(8.1, side * 1.6, 3.3 - .24 * strike), 1)
    return tile


class HeroGait:
    """Display-only path length. Running the renderer cannot affect the match."""

    def __init__(self):
        self.last = None
        self.distance = 0.

    def draw(self, surface, x, y, hero, tick, strike_tick):
        step = 0. if self.last is None else hypot(x - self.last[0], y - self.last[1])
        self.last = x, y
        if step < 12:
            self.distance += step
        phase = int(self.distance * STEPS / 21) % STEPS if .1 < step < 12 else -1
        age = tick - strike_tick if strike_tick is not None else 100
        strike = max(0, STRIKES-1 - int(age / 2.2)) if 0 <= age < 7 else 0
        if strike == STRIKES - 1:
            phase = -1  # Plant the feet at impact, then let the stride resume.
        facing = round(hero.angle * FACINGS / (2 * pi)) % FACINGS
        surface.blit(hero_cutout(tuple(hero.colony["color"]), facing, phase, strike),
                     (x - RADIUS, y - RADIUS))
