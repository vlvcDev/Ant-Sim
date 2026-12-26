"""Palette-lit pixel props for close-up sets, separate from match terrain."""

from math import cos, sin
from random import Random

import pygame as pg


def _mix(a, b, amount):
    return tuple(round(x+(y-x)*amount) for x,y in zip(a,b))


def dress(surface, placements, stone, edge, shade, seed):
    """Paint props into a set plate in depth order, before actors and effects.

    Each placement is (kind, x, ground_y, scale). Sizes and silhouettes are
    authored per camera; seeded slant and color keep repeated props distinct.
    """
    rng = Random(seed)
    for kind, x, y, size in sorted(placements, key=lambda prop: prop[2]):
        flip = rng.choice((-1,1))
        base = surface.get_at((x,y))
        # Alpha plates can be sparse (e.g. the spillway banks). Nothing
        # should be anchored in a hole, and we don't paint a bounding box.
        if not base.a:
            raise ValueError(f"Unanchored {kind} prop at {(x, y)}")
        base = base[:3]
        dark = _mix(base,shade,.60)
        rock = _mix(base,stone,.67)
        rim = _mix(rock,edge,.42)

        def point(p):
            return round(x+p[0]*size*flip),round(y+p[1]*size)

        def poly(color, *points):
            pg.draw.polygon(surface,color,[point(p) for p in points])

        def line(color, points, width=1):
            pg.draw.lines(surface,color,False,[point(p) for p in points],
                          max(1, round(width*size)))

        def oval(color, cx, cy, rx, ry):
            xx, yy = point((cx,cy))
            dx, dy = max(1,round(rx*size)),max(1,round(ry*size))
            pg.draw.ellipse(surface,color,(xx-dx,yy-dy,dx*2+1,dy*2+1))

        if kind == "scree":
            for dx, dy, width, height in ((-9,-2,6,5),(2,0,11,14),(12,4,6,6)):
                height *= rng.uniform(.77,1.16)
                poly(dark,(dx-width-2,dy+2),(dx+width+3,dy),(dx+width,dy+4),(dx-3,dy+5))
                poly(rock,(dx-width,dy),(dx-width*.58,dy-height*.74),
                     (dx+width*.25,dy-height),(dx+width,dy-2),(dx+width*.32,dy+2))
                poly(rim,(dx-width,dy),(dx-width*.58,dy-height*.74),
                     (dx+width*.25,dy-height),(dx+width*.19,dy-height*.55),(dx-2,dy-2))
        elif kind in ("fern","reeds"):
            stem = _mix(base,(107,137,82),.60 if kind=="fern" else .52)
            leaf = _mix(stem,edge,.28)
            oval(dark,0,1,9,3)
            for j,(dx,h) in enumerate(((-12,13),(-6,21),(0,27),(8,23),(13,15))):
                h *= rng.uniform(.85,1.12)
                if kind == "reeds":
                    h *= 1.22
                line(dark,((0,1),(dx*.45+1,-h*.56+1),(dx+1,-h+1)),2)
                line(stem,((0,0),(dx*.45,-h*.56),(dx,-h)))
                if kind == "fern":
                    for off in (.43,.63,.82):
                        lx, ly = dx*off**1.3,-h*off
                        for side in (-1,1):
                            poly(leaf if (j+side)%3 else stem,(lx,ly+2),
                                 (lx+side*(7-4*off),ly-5),(lx+side*2,ly-1),(lx,ly))
                elif j in (1,2,4):
                    oval(leaf,dx,-h,1,3)
        elif kind == "bones":
            bone = _mix(base,(183,167,132),.60)
            chalk = _mix(bone,edge,.34)
            oval(dark,0,3,14,4)
            # A short spine and a fan of partly buried insect-sized fragments.
            line(bone,((-13,0),(-8,-3),(0,-2),(9,0)),2)
            for i in range(4):
                dx = -10+i*5
                h = (5,9,10,7)[i]
                line(bone,((dx,0),(dx-2,-h*.55),(dx+1,-h),(dx+5,-h+1)))
            line(chalk,((7,4),(15,0)),2)
            oval(bone,15,0,2,2)
            oval(bone,7,4,2,1)
        elif kind == "caps":
            cap = _mix(base,(156,114,89),.59)
            gills = _mix(cap,edge,.28)
            oval(dark,1,2,11,3)
            for dx, height, width in ((-7,8,4),(1,15,7),(10,7,4)):
                line(gills,((dx+1,0),(dx,-height)),2)
                poly(cap,(dx-width,-height),(dx-width*.57,-height-4),
                     (dx+width*.39,-height-6),(dx+width,-height-1),
                     (dx+width*.64,-height+2),(dx-width*.7,-height+2))
                line(gills,((dx-width*.57,-height-4),(dx+width*.39,-height-6)))
        elif kind == "fossil":
            shell = _mix(base,edge,.34)
            spiral = tuple(((10-i*.38)*cos(i*.44),(7-i*.25)*sin(i*.44))
                           for i in range(23))
            line(dark,tuple((u,v+2) for u,v in spiral),3)
            line(shell,spiral,2)
        else:
            raise ValueError(f"Unknown cutscene prop: {kind}")
