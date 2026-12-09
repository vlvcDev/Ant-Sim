"""Segmented sprites for Ore Siege close-ups. Purely renderer-side."""
from functools import lru_cache
from math import cos, pi, sin

import pygame as pg

INK = (11, 16, 31)
WHITE = (243, 246, 255)
RADIUS = 10


def blend(a, b, f):
    return tuple(round(x + (y-x)*f) for x, y in zip(a, b))


@lru_cache(maxsize=2048)
def segmented_sprite(color, warrior, facing, stride):
    tile = pg.Surface((2*RADIUS+1, 2*RADIUS+1), pg.SRCALPHA)
    c = (RADIUS, RADIUS)
    theta = facing*pi/4
    co, si = cos(theta), sin(theta)

    def rotate(u, v):
        return round(c[0]+u*co-v*si), round(c[1]+u*si+v*co)

    leg_color = blend(INK, color, .83)
    for side in (-1, 1):
        for index, base in enumerate((-3, 0, 3)):
            # Alternating tripods, short enough not to tangle into the next ant.
            swing = 1 if (index + (side > 0) + stride) % 2 else -1
            foot = base + index - 1 + swing
            length = (6 if index == 1 else 5) + int(warrior)
            start = rotate(base, side*2)
            end = rotate(foot, side*length)
            pg.draw.line(tile, INK, start, end, 2)
            pg.draw.line(tile, leg_color, start, end)

    # Rounded abdomen and compact head; the warrior has a wedge-shaped front.
    pg.draw.line(tile, INK, rotate(-4,0), rotate(4,0), 6)
    pg.draw.circle(tile, INK, rotate(-4,0), 5 if warrior else 4)
    pg.draw.circle(tile, color, rotate(-4,0), 4 if warrior else 3)
    pg.draw.circle(tile, color, c, 2)
    if warrior:
        def wedge(tip, shoulder, half):
            return [rotate(u,v) for u,v in ((tip,0),(shoulder,half),(0,0),(shoulder,-half))]
        pg.draw.polygon(tile, INK, wedge(8, 3, 4))
        pg.draw.polygon(tile, blend(color, WHITE, .24), wedge(7, 3, 2))
    else:
        pg.draw.circle(tile, INK, rotate(3,0), 3)
        pg.draw.circle(tile, color, rotate(3,0), 2)
    return tile


def draw_segmented_ant(surface, x, y, ant, tick):
    facing = round(4*ant.angle/pi) % 8
    stride = (tick//4 + (ant.ready & 1)) % 2
    surface.blit(segmented_sprite(ant.colony["color"], not ant.worker, facing, stride),
                 (x-RADIUS, y-RADIUS))
