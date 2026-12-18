"""Small inscriptions in the 270×480 cutaway sets, before the camera pass."""
from functools import lru_cache

import pygame as pg


def reveal(t, start, end):
    def ease(x):
        x = max(0.,min(1.,x))
        return x*x*(3-2*x)
    return ease((t-start)/.18)*ease((end-t)/.16)


@lru_cache(maxsize=16)
def _dots(words, step, tilt):
    from reel_ui import ATLAS
    extra = {"'": (12,8,0,0,0,0,0), "!": (4,4,4,4,4,0,4),
             "-": (0,0,0,31,0,0,0)}
    return tuple((i*step+col*2+row//3, row*2+round(i*tilt), i)
                 for i,ch in enumerate(words)
                 for row,bits in enumerate(extra.get(ch,ATLAS.get(ch,())))
                 for col in range(5) if bits & (16>>col))


def inscribe(surface, words, origin, tint, amount, *, step=11, tilt=0.,
            sweep=None, wet=False):
    """Sample the material under each cut. Wet marks have no engraved shadow."""
    if amount <= 0:
        return
    ox,oy = origin
    for dx,dy,i in _dots(words,step,tilt):
        x,y = ox+dx,oy+dy
        if not (0 <= x < surface.get_width() and 0 <= y < surface.get_height()):
            continue
        base = surface.get_at((x,y))[:3]
        light = amount if sweep is None else min(1.,amount*sweep(i))
        edge = tuple(round(v+(c-v)*light) for v,c in zip(base,tint))
        if not wet:
            surface.fill(tuple(round(v*(1-.62*light)) for v in base),(x,y+1,2,2))
        surface.fill(edge,(x,y,2,2))
