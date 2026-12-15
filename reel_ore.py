"""Editable SVG mineral deposits for the Ant Arena Reel."""

from copy import deepcopy
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from random import Random
from xml.etree import ElementTree as ET

import pygame as pg

from reel_atmosphere import GLINT_FRAMES, GLINT_LEVELS

MINERALS = ("quartz", "amber", "rose", "jade")
ORE_DIR = Path(__file__).resolve().parent / "assets" / "ore"
SHARD_STAGES = 6
# Coordinates on the main shard's lit facet in each 80×80 SVG.
_FACETS = ((42, 22), (43, 32), (45, 19), (53, 26))
ET.register_namespace("", "http://www.w3.org/2000/svg")


def site_styles(seed, deposits):
    """Give the cave all mineral styles without touching the match RNG."""
    rng = Random(f"ant-arena/ore/v1/{seed}")
    deck = []
    styles = {}
    for deposit in deposits:
        if not deck:
            deck = list(range(len(MINERALS)))
            rng.shuffle(deck)
        styles[deposit["position"]] = (deck.pop(), rng.randrange(4))
    return styles


def shard_count(value, initial):
    if value <= 0 or initial <= 0:
        return 0
    return min(SHARD_STAGES, (SHARD_STAGES * value + initial - 1) // initial)


@lru_cache(maxsize=len(MINERALS))
def _source(mineral_index):
    return ET.parse(ORE_DIR / f"{MINERALS[mineral_index]}.svg").getroot()


@lru_cache(maxsize=192)
def _deposit_sprite(mineral_index, variant, count, footprint):
    if not count:
        return pg.Surface((footprint, footprint), pg.SRCALPHA)
    svg = deepcopy(_source(mineral_index))
    svg.set("width", str(footprint))
    svg.set("height", str(footprint))
    # Root-level shard groups can be edited in any SVG editor. Hidden groups
    # come from the outer edge first, while the main shard and stone bed stay.
    for layer in list(svg):
        name = layer.get("id", "")
        if name.startswith("shard-") and int(name.removeprefix("shard-")) > count:
            svg.remove(layer)
    image = pg.image.load(BytesIO(ET.tostring(svg, encoding="utf-8")), "ore.svg")
    return pg.transform.flip(image, True, False) if variant % 2 else image


@lru_cache(maxsize=128)
def _chip_local(index, variant, previous, remaining, footprint):
    if remaining < previous:
        # Use a real disappearing outer shard when the SVG advances a stage.
        lost = pg.mask.from_surface(_deposit_sprite(index,variant,previous,footprint))
        lost.erase(pg.mask.from_surface(_deposit_sprite(index,variant,remaining,footprint)), (0,0))
        patches = lost.get_bounding_rects()
        if patches:
            patch = max(patches,key=lambda rect:rect.width*rect.height)
            return patch.center
    fx,fy = _FACETS[index]
    x,y = fx*footprint//80,fy*footprint//80
    return (footprint-1-x if variant%2 else x),y


def chip_origin(deposit, previous_value, cell, style):
    """World-pixel position of the surface that just shed a piece."""
    size = deposit["size"]
    footprint = size*cell+(12 if size <= 2 else 10)
    before = shard_count(previous_value,deposit["initial"])
    after = shard_count(deposit["value"],deposit["initial"])
    x,y = _chip_local(*style,before,after,footprint)
    sx,sy = deposit["position"]
    return (sx*cell+size*cell//2-footprint//2+x,
            sy*cell+size*cell//2-footprint*5//8+y)


@lru_cache(maxsize=256)
def _facet_sparkle(color, age):
    """A small pixel-art star with a readable peak, even in the wide view."""
    strength = GLINT_LEVELS[age]
    radius = 7
    star = pg.Surface((2*radius+1, 2*radius+1), pg.SRCALPHA)
    x, y = radius, radius
    height = 3+round(3*strength)
    width = 2+round(2*strength)
    arms = tuple(round(v+(255-v)*.58) for v in color)
    core = tuple(round(v+(255-v)*.94) for v in color)
    pg.draw.polygon(star, (*arms, round(strength*225)),
                    ((x,y-height), (x+1,y-2), (x+width,y), (x+1,y+1),
                     (x,y+height-1), (x-1,y+1), (x-width,y), (x-1,y-2)))
    pg.draw.rect(star, (*core, round(strength*255)), (x-1,y-1,3,3))
    return star


def draw_site(canvas, deposit, center, cell, style, *, glint_age=None):
    count = shard_count(deposit["value"], deposit["initial"])
    if not count:
        return
    index, variant = style
    footprint = deposit["size"] * cell + (12 if deposit["size"] <= 2 else 10)
    sprite = _deposit_sprite(index, variant, count, footprint)
    cx, cy = center
    # Align the cluster's base with the deposit and let the crystals rise above it.
    left, top = cx - footprint // 2, cy - footprint * 5 // 8
    canvas.blit(sprite, (left, top))
    if glint_age is None or not 0 <= glint_age < GLINT_FRAMES:
        return
    fx, fy = _FACETS[index]
    sx, sy = int(fx*footprint/80), int(fy*footprint/80)
    if variant % 2:
        sx = footprint-1-sx
    facet = sprite.get_at((sx, sy))
    if facet.a >= 240:
        art = _facet_sparkle(facet[:3], glint_age)
        canvas.blit(art, art.get_rect(center=(left+sx,top+sy)))
