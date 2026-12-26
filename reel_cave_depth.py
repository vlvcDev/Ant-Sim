"""A small, pixel-aligned depth pass. Artwork only; cave geometry is unchanged."""
from functools import lru_cache

import pygame as pg

# The room light comes from the upper left. A ledge throws a four-pixel
# shadow onto the floor; the first step reads as a little contact crease.
NORTH_SHADE = (136, 174, 209, 231)
WEST_SHADE = (153, 194, 227)


@lru_cache(maxsize=16)
def floor_shade(cell, north, west):
    shade = pg.Surface((cell, cell))
    for y in range(cell):
        sy = NORTH_SHADE[y] if north and y < len(NORTH_SHADE) else 255
        for x in range(cell):
            sx = WEST_SHADE[x] if west and x < len(WEST_SHADE) else 255
            # An inside corner should not double-darken.
            tone = min(sx, sy)
            shade.set_at((x,y), (tone,)*3)
    return shade


def paint_depth_tile(surface, cave, x, y, cell, rim):
    """Bake opposite-facing highlights and shadows into the existing grain."""
    north = y > 0 and bool(cave[y-1][x])
    west = x > 0 and bool(cave[y][x-1])
    px, py = x*cell, y*cell
    if not cave[y][x]:
        if north or west:
            surface.blit(floor_shade(cell, north, west), (px,py),
                         special_flags=pg.BLEND_RGB_MULT)
        return

    # Preserve the stone palette and the existing directional event light.
    # These one-pixel catches are only on the source-facing rock lips.
    highlight = tuple(round(v*.19) for v in rim)
    if y and not north:
        surface.fill(highlight, (px,py,cell,1), special_flags=pg.BLEND_RGB_ADD)
    if x and not west:
        # Skip the shared corner if the north highlight already painted it.
        trim = int(bool(y) and not north)
        surface.fill(highlight, (px,py+trim,1,cell-trim), special_flags=pg.BLEND_RGB_ADD)


@lru_cache(maxsize=4)
def contact_stamp(hero, subtle=False):
    """A stepped silhouette mask, offset a few pixels down from the ant."""
    size = ((16, 7) if hero else (12, 5)) if subtle else ((20, 9) if hero else (11, 5))
    shadow = pg.Surface(size)
    shadow.fill((255,)*3)
    pg.draw.ellipse(shadow, (221 if subtle else 192,)*3, shadow.get_rect())
    pg.draw.ellipse(shadow, (176 if subtle else 145,)*3, shadow.get_rect().inflate(-4,-2))
    return shadow


def paint_contacts(surface, mask, cave, positions, cell, *, visible=None, subtle=False):
    """Draw one multiply layer beneath the whole swarm, clipped to open ground."""
    mask.fill((255,)*3)
    width, height = len(cave[0]), len(cave)
    bounds = mask.get_rect()
    for x,y,hero in positions:
        stamp = contact_stamp(hero, subtle)
        center = (x+1, y+(3 if hero else 2)) if subtle else (x+2, y+(7 if hero else 4))
        box = stamp.get_rect(center=center)
        region = box.clip(bounds)
        if not region:
            continue
        for ty in range(region.top//cell, min(height, (region.bottom-1)//cell+1)):
            for tx in range(region.left//cell, min(width, (region.right-1)//cell+1)):
                if cave[ty][tx] or (visible is not None and not visible(tx,ty)):
                    continue
                dst = pg.Rect(tx*cell,ty*cell,cell,cell).clip(region)
                mask.blit(stamp, dst, dst.move(-box.x,-box.y),
                          special_flags=pg.BLEND_RGB_MIN)
    surface.blit(mask, (0,0), special_flags=pg.BLEND_RGB_MULT)
