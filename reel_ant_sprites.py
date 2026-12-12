"""Segmented sprites for Ore Siege ants and the Hero. Purely renderer-side."""
from functools import lru_cache
from math import cos, pi, sin

import pygame as pg

INK = (11, 16, 31)
WHITE = (243, 246, 255)
RADIUS = 10


def blend(a, b, f):
    return tuple(round(x + (y-x)*f) for x, y in zip(a, b))


def thorax_legs(stride):
    """Three bent legs per side, all rooted in the middle body segment."""
    for side in (-1, 1):
        # Front + back on one side move with the middle on the other.
        for index, root in enumerate((-2, 0, 2)):
            swing = 1 if (index + (side > 0) + stride) % 2 else -1
            knee = root+(-1, 0, 1)[index]
            foot = (-5, 0, 5)[index] + swing
            yield ((root, side*2), (knee, side*4),
                   (foot, side*(6 if index == 1 else 5)))


def orient(facing, u, v):
    angle = facing*pi/4
    co, si = cos(angle), sin(angle)
    return round(RADIUS+u*co-v*si), round(RADIUS+u*si+v*co)


@lru_cache(maxsize=2048)
def segmented_sprite(color, warrior, facing, stride):
    tile = pg.Surface((2*RADIUS+1, 2*RADIUS+1), pg.SRCALPHA)
    c = (RADIUS, RADIUS)

    def rotate(u, v):
        return orient(facing, u, v)

    legs = [tuple(rotate(*point) for point in leg) for leg in thorax_legs(stride)]
    # Draw all outlines first so one leg can't paint over the next leg's toe.
    for leg in legs:
        pg.draw.lines(tile, INK, False, leg, 2)
    for leg in legs:
        pg.draw.lines(tile, blend(INK, color, .83), False, leg)

    # Three narrow body sections, with a visibly pinched waist before the abdomen.
    def poly(points, tint):
        pg.draw.polygon(tile, tint, [rotate(*point) for point in points])

    for side in (-1, 1):
        antenna = [(5, side), (8, side*3), (10, side*3)]
        pg.draw.lines(tile, INK, False, [rotate(*pt) for pt in antenna], 2)
        pg.draw.lines(tile, blend(INK, color, .83), False, [rotate(*pt) for pt in antenna])
    pg.draw.line(tile, INK, rotate(-7, 0), rotate(5, 0), 3)
    pg.draw.line(tile, blend(INK, color, .61), rotate(-6, 0), rotate(4, 0))
    poly(((-9, 0), (-7, -3), (-4, -3), (-2, 0), (-4, 3), (-7, 3)), INK)
    poly(((-8, 0), (-6, -2), (-4, -2), (-3, 0), (-4, 2), (-6, 2)), color)
    pg.draw.circle(tile, INK, rotate(0, 0), 3)
    pg.draw.circle(tile, color, rotate(0, 0), 2)
    if warrior:
        poly(((2, 0), (4, -3), (7, -3), (8, 0), (7, 3), (4, 3)), INK)
        poly(((3, 0), (5, -2), (7, -2), (7, 2), (5, 2)), blend(color, WHITE, .24))
    else:
        pg.draw.circle(tile, INK, rotate(5, 0), 3)
        pg.draw.circle(tile, color, rotate(5, 0), 2)
    return tile


def draw_segmented_ant(surface, x, y, ant, tick):
    facing = round(4*ant.angle/pi) % 8
    stride = (tick//4 + (ant.ready & 1)) % 2
    surface.blit(segmented_sprite(ant.colony["color"], not ant.worker, facing, stride),
                 (x-RADIUS, y-RADIUS))

HERO_RADIUS = 15
HERO_GOLD = (255, 216, 132)
HERO_SHADE = (124, 66, 34)
HERO_GLINT = (255, 245, 200)


def hero_legs(stride):
    """Alternating tripods anchored to the armored thorax."""
    for side in (-1, 1):
        for index, root in enumerate((-3, 0, 3)):
            swing = 1 if (index + (side > 0) + stride) % 2 else -1
            yield ((root, side*2), ((-5, 0, 5)[index], side*6),
                   ((-8, 0, 8)[index]+swing, side*(9 if index == 1 else 8)))


def hero_orient(facing, u, v):
    x, y = orient(facing, u, v)
    return x + HERO_RADIUS-RADIUS, y + HERO_RADIUS-RADIUS


@lru_cache(maxsize=512)
def hero_sprite(color, facing, stride):
    """A broad-headed soldier with a gold carapace and colony-colored body."""
    tile = pg.Surface((2*HERO_RADIUS+1, 2*HERO_RADIUS+1), pg.SRCALPHA)

    def pt(u, v):
        return hero_orient(facing, u, v)

    def lines(points, tint, width=1):
        pg.draw.lines(tile, tint, False, [pt(*p) for p in points], width)

    def poly(points, tint):
        pg.draw.polygon(tile, tint, [pt(*p) for p in points])

    legs = tuple(hero_legs(stride))
    leg_tint = blend(color, HERO_GOLD, .32)
    for leg in legs:
        lines(leg, INK, 3)
    for leg in legs:
        lines(leg, leg_tint)

    # Antennae point forward; the short jaws are separate from the legs.
    for side in (-1, 1):
        antenna = ((7, 3*side), (10, 6*side), (13, 5*side))
        jaw = ((9, 2*side), (11, 2*side), (12, side))
        lines(antenna, INK, 2)
        lines(antenna, HERO_GOLD)
        lines(jaw, INK, 3)
        lines(jaw, HERO_GLINT)

    lines(((-9, 0), (8, 0)), INK, 5)
    lines(((-9, 0), (8, 0)), blend(INK, color, .70))
    # Leave a one-pixel waist between the abdomen and the armored thorax.
    poly(((-14, 0), (-11, -5), (-7, -5), (-4, -2), (-4, 2), (-7, 5), (-11, 5)), INK)
    poly(((-13, 0), (-10, -4), (-7, -4), (-5, -1), (-5, 1), (-7, 4), (-10, 4)), color)
    lines(((-11, -1), (-9, -3), (-7, -3)), blend(color, WHITE, .65))
    poly(((-4, -2), (-2, -4), (2, -4), (4, -2), (4, 2), (2, 4), (-2, 4), (-4, 2)), INK)
    poly(((-3, -2), (-1, -3), (2, -3), (3, -2), (3, 2), (1, 3), (-2, 3), (-3, 2)), HERO_SHADE)
    poly(((-3, -2), (-1, -3), (2, -3), (3, -2), (1, 1), (-2, 1)), HERO_GOLD)
    lines(((-1, -2), (1, -2)), HERO_GLINT)
    poly(((3, 0), (5, -4), (8, -4), (10, -2), (10, 2), (8, 4), (5, 4)), INK)
    poly(((4, 0), (6, -3), (8, -3), (9, -2), (9, 2), (8, 3), (6, 3)), blend(color, WHITE, .22))
    for side in (-1, 1):
        tile.set_at(pt(8, 2*side), INK)
    return tile


def hero_recoil(age):
    """A planted hit pose: a quick kick back, then settle without overshooting."""
    if not 0 <= age < 9:
        return 0.
    return 4.0*(1-age/9)**2


def draw_hero_ant(surface, x, y, ant, tick, *, pose_tick=None, strike=None):
    facing = round(4*ant.angle/pi) % 8
    stride = (tick//4 + (ant.ready & 1)) % 2
    if strike is not None:
        age = max(0, (tick if pose_tick is None else pose_tick)-strike)
        recoil = hero_recoil(age)
        if recoil:
            stride = (strike//4 + (ant.ready & 1)) % 2
            x -= round(cos(facing*pi/4)*recoil)
            y -= round(sin(facing*pi/4)*recoil)
    surface.blit(hero_sprite(ant.colony["color"], facing, stride),
                 (x-HERO_RADIUS, y-HERO_RADIUS))
