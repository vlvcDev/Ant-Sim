"""Small-scale, entirely fictional pixel-art blast and permanent nest ruin."""
from functools import lru_cache
from math import cos, pi, sin
from random import Random

import pygame as pg

INK = (20, 17, 27)
EMBER = (238, 110, 49)
GOLD = (255, 181, 83)
FLASH = (255, 234, 170)
BLAST_FRAMES = 35


def ruin(surface, center, radius, palette):
    x, y = center
    r = round(radius * .79)
    footprint = ((-1, .12), (-.76, -.52), (-.19, -.79), (.37, -.75),
                 (.84, -.36), (.95, .23), (.46, .66), (-.24, .73), (-.72, .51))
    points = [(x+round(r*a), y+round(r*b)) for a, b in footprint]
    pg.draw.polygon(surface, palette.shadow, points)
    pg.draw.polygon(surface, palette.rock, points, 2)
    pg.draw.lines(surface, palette.edge, False, points[1:5], 2)
    hole = [(x+round(r*a*.56), y+round(r*b*.57)+2) for a, b in footprint]
    pg.draw.polygon(surface, INK, hole)
    for a,b in ((-.61,-.05),(.53,.34),(-.34,.40),(.24,-.46),(-.67,-.37)):
        px,py=x+round(r*a),y+round(r*b)
        side=max(2,round(r*.18))
        pg.draw.rect(surface, palette.rock, (px, py, side+2, side))
        pg.draw.line(surface, palette.edge, (px,py), (px+side,py))


@lru_cache(maxsize=32)
def fragments(site, tick):
    rng = Random(f"ore-siege/trapped-nest-art/v1/{site}/{tick}")
    return tuple((i * 2*pi/28 + rng.uniform(-.09,.09),
                  rng.uniform(.70, 1.55), rng.randrange(2, 6), rng.randrange(15, 36))
                 for i in range(28))


def blast(surface, center, radius, age, site, tick):
    if not 0 <= age < BLAST_FRAMES:
        return
    x,y=center
    reach = radius * (.40 + 1.47 * (1-(1-age/BLAST_FRAMES)**2))
    if age < 9:
        # One localized flash, not a full-screen flicker. Uneven lobes
        # collapse into the crater, with debris flying in separate arcs.
        swell = radius * (0.34 + .1 * min(age, 5))
        points = [(x+round(cos(a*pi/8)*swell*(1 if a%2 else .73)),
                   y+round(sin(a*pi/8)*swell*(1 if a%2 else .66)))
                  for a in range(16)]
        pg.draw.polygon(surface, GOLD if age < 5 else EMBER, points)
        if age < 4:
            core = [(x+round((a-x)*.55), y+round((b-y)*.59)) for a,b in points]
            pg.draw.polygon(surface, FLASH, core)
    if age < 19:
        half = max(3, round(reach))
        ring = pg.Rect(x-half, y-round(half*.73), 2*half, round(half*1.46))
        pg.draw.ellipse(surface, GOLD if age < 8 else EMBER, ring, 2 if age < 12 else 1)
    for angle, speed, size, life in fragments(site,tick):
        if age >= life:
            continue
        u = age / life
        travel = radius * (.21 + speed*(1-(1-u)**1.65))
        lift = -13*4*u*(1-u) * speed
        px,py=x+round(cos(angle)*travel),y+round(.78*sin(angle)*travel+lift)
        px_size=max(1,round(size*(1-u*.70)))
        pg.draw.rect(surface, INK, (px-1, py-1, px_size+2, px_size+2))
        pg.draw.rect(surface, FLASH if u < .23 else GOLD if u < .49 else EMBER,
                     (px, py, px_size, px_size))
