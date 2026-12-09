"""Segmented sprites for Ore Siege close-ups. Purely renderer-side."""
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
