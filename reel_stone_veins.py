"""Seeded secondary stone strata, sampled in world tiles rather than screen space."""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, floor, sin
from random import Random


# Muted companion minerals, independent of colony colors.
PIGMENTS = {
    "classic": ((117, 97, 103), (121, 105, 84), (81, 111, 116)),
    "copper": ((118, 123, 111), (134, 101, 118), (102, 120, 140)),
    "moss": ((130, 91, 78), (116, 96, 132), (106, 126, 148)),
    "amethyst": ((137, 98, 90), (109, 130, 119), (110, 116, 152)),
    "glacier": ((126, 114, 143), (144, 112, 87), (107, 139, 123)),
    "ember": ((117, 129, 118), (132, 112, 151), (149, 114, 82)),
}
PATTERNS = ("banded", "ridged", "fractured")
COVERAGE = (.085, .135, .185)


@dataclass(frozen=True)
class StoneLook:
    pattern: str
    coverage: float
    pigment: tuple[int, int, int]


def stone_look(seed, theme):
    rng = Random(f"ore-siege/stone-look/v1/{seed}")
    pigments = PIGMENTS.get(theme, PIGMENTS["classic"])
    return StoneLook(rng.choice(PATTERNS), rng.choice(COVERAGE), rng.choice(pigments))


def _smooth(t):
    return t*t*(3-2*t)


def _noise(key):
    @lru_cache(maxsize=1024)
    def corner(x, y):
        return Random(f"{key}/{x}/{y}").random()

    def value(x, y):
        u, v = floor(x), floor(y)
        fx, fy = _smooth(x-u), _smooth(y-v)
        l = corner(u,v)*(1-fx) + corner(u+1,v)*fx
        r = corner(u,v+1)*(1-fx) + corner(u+1,v+1)*fx
        return l*(1-fy) + r*fy
    return value


def _cell_edges(key):
    @lru_cache(maxsize=1024)
    def point(x, y):
        rng = Random(f"{key}/{x}/{y}")
        return x+.17+.66*rng.random(), y+.17+.66*rng.random()

    def edge(x, y):
        u, v = floor(x), floor(y)
        first = second = float("inf")
        for i in range(u-1, u+2):
            for j in range(v-1, v+2):
                px, py = point(i, j)
                d = (px-x)**2 + (py-y)**2
                if d < first:
                    first, second = d, first
                elif d < second:
                    second = d
        return -(second - first)
    return edge


def stone_layers(width, height, seed, look=None):
    """Rotate and stretch noise, then select coverage by strength percentile."""
    look = look or stone_look(seed, "classic")
    if width < 1 or height < 1:
        return ()
    key = f"ore-siege/stone-strata/v1/{seed}"
    rng = Random(key)
    angle = rng.uniform(.40, .76)*rng.choice((-1, 1))
    ux, uy = cos(angle), sin(angle)
    bands, warp, breaks = (_noise(key+suffix) for suffix in ("/bands", "/warp", "/breaks"))
    cells = _cell_edges(key+"/cells")
    length, narrow = rng.uniform(11, 17), rng.uniform(1.8, 2.9)

    def field(x, y):
        along, across = x*ux+y*uy, -x*uy+y*ux
        bend = warp(along/9.5, across/10.0)-.5
        grit = breaks(along/7.0, across/4.5)
        if look.pattern == "ridged":
            n = bands(along/(length*.95), (across+4.8*bend)/(narrow*1.6))
            return 1.0 - 2.0*abs(n-.57) + .24*grit
        if look.pattern == "fractured":
            return cells(along/(length*.77), (across+2.8*bend)/(narrow*1.8)) + .42*grit
        return .82*bands(along/length, (across+2.6*bend)/narrow) + .18*grit

    values = tuple(tuple(field(x,y) for x in range(width)) for y in range(height))
    ordered = sorted(v for row in values for v in row)
    count = len(ordered)
    thresholds = [ordered[max(0, min(count-1, round(count*(1-look.coverage*f))-1))]
                  for f in (1., .63, .32)]
    return tuple(tuple(sum(v > cut for cut in thresholds) for v in row) for row in values)


def mineral_tint(base, pigment, level, wall):
    if not level:
        return base
    strength = ((0., .28, .43, .55) if wall else (0., .19, .29, .38))[level]
    return tuple(round(a+(b-a)*strength) for a,b in zip(base,pigment))
