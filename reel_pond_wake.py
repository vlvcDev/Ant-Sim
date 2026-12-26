"""Small, soft circular water ripples shared by ponds and flash floods."""
from functools import lru_cache
from math import ceil, floor

import numpy as np
import pygame as pg

WAKE_TICKS = 20
STEP_TICKS = 10
LOCAL_WAKE_SPACING = 5
MAX_PER_TICK = 6
MAX_WAKES = 36
RIPPLE_ALPHA = 78


@lru_cache(maxsize=128)
def _ring_stamp(age, cell):
    """A hollow ring that expands continuously and fades without a hard edge."""
    t = age / WAKE_TICKS
    # Real-world pixel scale: start small at the footfall, then expand.
    radius = cell * (.27 + .92*t)
    width = max(.65, cell*.145)
    extent = ceil(radius+width)+1
    axis = np.arange(-extent,extent+1,dtype=np.float32)
    rr = np.sqrt(axis[:,None]**2 + axis[None,:]**2)
    weight = np.clip(1-((rr-radius)/width)**2,0.,1.)
    feather = weight*weight*(3-2*weight)
    alpha = np.rint(RIPPLE_ALPHA*(1-t)**1.25*feather).astype(np.uint8)
    stamp = pg.Surface((2*extent+1,2*extent+1),pg.SRCALPHA)
    stamp.fill((180,229,227,0))
    pixels = pg.surfarray.pixels_alpha(stamp)
    pixels[:] = alpha
    del pixels
    return stamp, extent


def ripple_stamp(age, cell=10):
    if not 0 <= age < WAKE_TICKS:
        return None
    return _ring_stamp(floor(age*2)*.5,cell)


def draw_ripple(surface,x,y,age,cell=10):
    result = ripple_stamp(age,cell)
    if result is not None:
        stamp, extent = result
        surface.blit(stamp,(round(x)-extent,round(y)-extent))
