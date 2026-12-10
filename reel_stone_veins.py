"""Seeded secondary stone strata, sampled in world tiles rather than screen space."""
from functools import lru_cache
from math import cos, floor, sin
from random import Random


# Secondary stone complements the cave palette, never its colony colors.
PIGMENTS = {
    "classic": (117, 97, 103),
    "copper": (118, 123, 111),
    "moss": (130, 91, 78),
    "amethyst": (137, 98, 90),
    "glacier": (126, 114, 143),
    "ember": (117, 129, 118),
}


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


def stone_layers(width, height, seed):
    """Stretch noise along a diagonal, bend it, then step it into pixels."""
    key = f"ore-siege/stone-strata/v1/{seed}"
    rng = Random(key)
    angle = rng.uniform(.40, .76)*rng.choice((-1, 1))
    ux, uy = cos(angle), sin(angle)
    bands, warp, breaks = (_noise(key+suffix) for suffix in ("/bands", "/warp", "/breaks"))
    length, narrow = rng.uniform(11, 17), rng.uniform(1.8, 2.9)

    def level(x, y):
        along, across = x*ux+y*uy, -x*uy+y*ux
        shift = 2.6*(warp(along/9.5, across/10.0)-.5)
        strength = .82*bands(along/length, (across+shift)/narrow)
        strength += .18*breaks(along/7.0, across/4.5)
        # Uneven fringes, a denser center, and plenty of bare stone.
        return (int(strength > .595) + int(strength > .675) + int(strength > .755))

    return tuple(tuple(level(x,y) for x in range(width)) for y in range(height))


def mineral_tint(base, theme, level, wall):
    if not level:
        return base
    pigment = PIGMENTS.get(theme, PIGMENTS["classic"])
    strength = ((0., .28, .43, .55) if wall else (0., .19, .29, .38))[level]
    # Same stratum carries through the cave geometry; floor stays quieter.
    return tuple(round(a+(b-a)*strength) for a,b in zip(base,pigment))
