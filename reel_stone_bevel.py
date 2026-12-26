"""Pixel-scale directional lips for loose rock, matching the cave wall art."""
import numpy as np
import pygame as pg


def _mix(a,b,t):
    return tuple(round(x+(y-x)*t) for x,y in zip(a,b))


def stone_bevel(surface,material,width=2):
    """Paint a wall-like inset lip on the silhouette, without adding pixels.

    Cave wall tiles have a two-pixel rim, .18 of the accent on most
    sides and .34 on the downward-facing lip. Collapse materials store
    a restrained .32 accent as their edge, so use that same ratio here.
    The edge follows the actual cut-out (including any clipped corners).
    """
    mask=pg.surfarray.array_alpha(surface)>0
    if not np.any(mask):return
    w,h=mask.shape
    rim=np.zeros_like(mask)
    south=np.zeros_like(mask)
    # Inspect neighbors at native pixel resolution, from inside the rock.
    padded=np.pad(mask,width,constant_values=False)
    for d in range(1,width+1):
        center=(slice(width,width+w),slice(width,width+h))
        below=padded[center[0],width+d:width+d+h]
        above=padded[center[0],width-d:width-d+h]
        left=padded[width-d:width-d+w,center[1]]
        right=padded[width+d:width+d+w,center[1]]
        rim|=mask&(~below|~above|~left|~right)
        south|=mask&~below
    # Bright edge band is local rock, not an ink stroke; bottom gets the
    # more pronounced wall lip. All interior facets stay unchanged.
    ordinary=_mix(material.rock,material.edge,.18/.32)
    bottom=material.edge
    rgb=pg.surfarray.pixels3d(surface)
    rgb[rim]=ordinary
    rgb[south]=bottom
    del rgb
