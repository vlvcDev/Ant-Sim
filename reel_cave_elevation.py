"""Deterministic physical floor elevations independent of layout/game RNG."""
from random import Random

import numpy as np


def cave_elevation(cave, seed):
    """Low-frequency rock shelves, recessed chambers and narrow high banks.

    Values are continuous floor heights in water-depth units. Solid wall
    cells are retained at high elevation but remain impermeable via the
    actual cave mask. This is independent of render palette and zoom.
    """
    wall=np.asarray(cave,dtype=bool)
    h,w=wall.shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    rng=Random(f"ant-arena/physical-elevation/v1/{seed}")
    clearance=np.zeros((h,w),np.float32)
    inside=~wall
    for _ in range(8):
        clearance+=inside
        padded=np.pad(inside,1)
        inside=(inside&padded[:-2,1:-1]&padded[2:,1:-1]&
                padded[1:-1,:-2]&padded[1:-1,2:])
    # Sloping shelves and broad geologic variations, with no tilewise noise.
    a=rng.uniform(0,6.283185307)
    bed=.85*np.sin((xx*np.cos(a)+yy*np.sin(a))*.105+rng.uniform(0,6.28))
    bed+=.55*np.cos((xx*np.sin(a)-yy*np.cos(a))*.16+rng.uniform(0,6.28))
    bed+=.30*np.sin(xx*.22+yy*.19+rng.uniform(0,6.28))
    bed-=.24*clearance
    # Choose genuine open chamber interiors as locally lower basins.
    basins=[]
    candidates=list(zip(*np.where(clearance>=3)))
    rng.shuffle(candidates)
    for cy,cx in candidates:
        if any((cy-y)**2+(cx-x)**2<13**2 for y,x in basins):continue
        basins.append((cy,cx))
        radius=rng.uniform(4.5,8.5)
        bed-=rng.uniform(1.25,2.3)*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*radius**2))
        if len(basins)>=7:break
    if np.any(~wall):
        bed-=float(bed[~wall].min())
    bed=np.asarray(bed,np.float32)
    bed[wall]=float(bed[~wall].max()+1.0) if np.any(~wall) else 0.
    bed.setflags(write=False)
    return bed


def floor_elevation_levels(elevation, cave):
    """Robust, continuous -1..1 visual grade from the *same* physics bed."""
    wall=np.asarray(cave,dtype=bool)
    bed=np.asarray(elevation,dtype=np.float32)
    floor=bed[~wall]
    if not floor.size:return np.zeros(bed.shape,np.float32)
    low,middle,high=np.percentile(floor,(8,50,92))
    span=max(float(middle-low),float(high-middle),.01)
    return np.clip((bed-middle)/span,-1.,1.)


def tint_elevation(color, level):
    """A whisper of cool lowland shadow and warmer upper shelf lighting.

    This is a bounded palette grading, not a new rock noise or contour map.
    """
    level=float(np.clip(level,-1.,1.))
    low=max(0.,-level)
    high=max(0.,level)
    factor=1.-.055*low+.045*high
    shift=(-1.5*low+1.5*high,0.,1.4*low-.3*high)
    return tuple(max(0,min(255,round(c*factor+d))) for c,d in zip(color,shift))
