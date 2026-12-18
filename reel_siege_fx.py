"""Small, deterministic arena effects for Ore Siege."""
from functools import cache
from itertools import chain
from math import pi

import pygame as pg

from reel_timing import FPS

SPLAT_FRAMES = 25*FPS
SPLAT_OPACITY = .67
SPLAT_HOLD = FPS//3
DEFEAT_BURST_FRAMES = FPS//3
ORE_STREAK_FRAMES = 7
ORE_FLASH_FRAMES = 13
FORT_RIPPLE_FRAMES = 20
HANDOFF_FRAMES = 16
TRUCE_PULSE_FRAMES = FPS + 4
# Off-center shapes in native art pixels. A seeded rotation gives each
# mark a different outline without advancing the match's random stream.
_SPLAT = ((0, 0, 8, 5), (-4, 1, 5, 3), (3, -2, 4, 3),
          (-1, -3, 3, 2), (6, 2, 2, 2), (-7, -2, 2, 2))
_DEBRIS = ((3, -1, 4), (-2, -3, 3), (-3, 2, 3), (2, 3, 2),
           (0, -4, 2), (4, 2, 2), (-4, 0, 1))


def _splat_orientation(layout, dx, dy, w, h):
    flip, turn = (-1 if layout & 1 else 1), (-1 if layout & 4 else 1)
    if layout & 2:
        return flip*dy, turn*dx, h, w
    return flip*dx, turn*dy, w, h


@cache
def _stain_pixels(layout):
    # Longer-lived stains can overlap for most of a battle. Resolve all
    # self-overlap once for each of the eight unchanged floor silhouettes.
    points = set()
    for blob in _SPLAT:
        bx, by, w, h = _splat_orientation(layout, *blob)
        left, top = bx-w//2, by-h//2
        points.update((x,y) for x in range(left,left+w) for y in range(top,top+h))
    return tuple(sorted(points))


class DefeatHistory:
    """Keep paint alive independently of the simulation's event buffers."""
    def __init__(self):
        self.marks = {}

    def update(self, deaths, tick):
        for mark in deaths:
            if 0 <= tick-mark[0] < SPLAT_FRAMES:
                self.marks[mark] = None
        self.marks = {m: None for m in self.marks if 0 <= tick-m[0] < SPLAT_FRAMES}
        return self.marks


def blend(a, b, weight):
    return tuple(round(x+(y-x)*weight) for x, y in zip(a, b))


def ground_splats(surface, deaths, tick, teams, cell, *, visible=None):
    """Color a quick burst and a longer floor stain, never stacking opacity."""
    clip = surface.get_clip()
    pixels, tiles = {}, {}

    def dab(cx, cy, w, h, strength, tint):
        left, top = cx-w//2, cy-h//2
        for px in range(left, left+w):
            for py in range(top, top+h):
                point = (px, py)
                if clip.collidepoint(point) and strength > pixels.get(point, (0,))[0]:
                    pixels[point] = (strength, tint)

    for when, x, y, team in deaths:
        age = tick-when
        if not 0 <= age < SPLAT_FRAMES:
            continue
        color = teams[team].color
        cx, cy = round(x*cell), round(y*cell)
        layout = ((cx*73) ^ (cy*53) ^ (when*31) ^ team) % 8
        # Let the mark register for a beat before it dries into the cave floor.
        dry = max(0, (age-SPLAT_HOLD)/(SPLAT_FRAMES-SPLAT_HOLD))
        body = SPLAT_OPACITY * (1-dry)**1.45
        if body >= .5/255:  # Below half a channel step, every blend rounds to the floor.
            stain = (body, color)
            for dx, dy in _stain_pixels(layout):
                point = cx+dx, cy+dy
                if clip.collidepoint(point) and body > pixels.get(point, (0,))[0]:
                    pixels[point] = stain
        if age < DEFEAT_BURST_FRAMES:
            p = age/DEFEAT_BURST_FRAMES
            spread = 1.2+2.2*(1-(1-p)**2)
            glint = blend(color, (244,248,237), .18)
            for dx, dy, size in _DEBRIS:
                width = max(1, round(size*(1-p*.6)))
                dx,dy,w,h = _splat_orientation(layout,dx,dy,width,max(1,width-1))
                dab(cx+round(dx*spread),cy+round(dy*spread),w,h,.97*(1-p)**1.3,glint)

    for point, (strength, tint) in pixels.items():
        if visible is not None:
            tile = point[0]//cell, point[1]//cell
            if tile not in tiles:
                tiles[tile] = visible(*tile)
            if not tiles[tile]:
                continue
        surface.set_at(point, blend(surface.get_at(point)[:3], tint, strength))


def ore_flash(surface, source, center, age, color, cell):
    """A little shard streaks from the carrier to the fort, then winks out."""
    if not 0 <= age < ORE_FLASH_FRAMES:
        return
    start = tuple(round(n*cell) for n in source)
    end = tuple(round(n*cell) for n in center)
    pale = blend(color, (247, 255, 209), .75)
    if age < ORE_STREAK_FRAMES:
        progress = (age+1)/ORE_STREAK_FRAMES
        tail = max(0, progress-.34)
        head = blend(start, end, progress)
        pg.draw.line(surface, color, blend(start, end, tail), head, 2)
        pg.draw.rect(surface, pale, (*head, 3, 3))
    else:
        progress = (age-ORE_STREAK_FRAMES)/(ORE_FLASH_FRAMES-ORE_STREAK_FRAMES)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            px = end[0]+dx*round(4+3*progress)
            py = end[1]+dy*round(4+3*progress)
            if surface.get_clip().collidepoint(px, py):
                fill = blend(surface.get_at((px, py))[:3], pale, 1-progress)
                pg.draw.rect(surface, fill, (px, py, 2, 2))


def fort_ripple(surface, fort, age, color, cell):
    if not 0 <= age < FORT_RIPPLE_FRAMES:
        return
    progress = age/FORT_RIPPLE_FRAMES
    center = tuple(round(n*cell) for n in fort.center)
    radius = round(fort.radius*cell+2+9*progress)
    ring = pg.Surface((2*radius+1, 2*radius+1), pg.SRCALPHA)
    alpha = round(195*(1-progress)**1.25)
    pg.draw.circle(ring, (*color, alpha), (radius, radius), radius, 2 if age < 8 else 1)
    surface.blit(ring, (center[0]-radius, center[1]-radius))


def recent_stolen_forts(taken, tick):
    """One latest handoff per fort, including previously claimed camps."""
    latest = {}
    for when, owner, former, index in reversed(taken):
        if tick-when >= max(HANDOFF_FRAMES, FORT_RIPPLE_FRAMES):
            break
        if when <= tick:
            latest.setdefault(index, (when, owner, former))
    return latest


def lock_strength(age):
    """The ownership change has happened. Only the brightness settles now."""
    return max(0, min(1, 1-age/HANDOFF_FRAMES))


def handoff_floor(age):
    return .21 + .26*lock_strength(age)


def capture_sweep(surface, circle, defender, attacker, rim, progress):
    """Paint the actual siege progress on the ownership perimeter."""
    start = pi/2
    end = start+2*pi
    split = start+(end-start)*max(0, min(1, progress))
    if split < end:
        pg.draw.arc(surface, blend(rim, defender, .78), circle, split, end, 4)
    if split > start:
        pg.draw.arc(surface, attacker, circle, start, split, 5)


def capture_lock(surface, circle, owner, rim, age):
    """A completed ring only: no second angular animation after the capture."""
    strength = lock_strength(age)
    steady = blend(rim, owner, .65)
    pg.draw.ellipse(surface, blend(steady, owner, strength), circle, 2+round(3*strength))


def truce_rim_pulse(surface, fort, age, ally_color, cell):
    """Echo the partner tint around the rim without painting over its owner."""
    if not 0 <= age < TRUCE_PULSE_FRAMES:
        return
    # One quick swell, a short hold, then a softer falloff.
    fade = min(1, (age+1)/5, (TRUCE_PULSE_FRAMES-age)/22)
    radius = round(fort.radius*cell) + 5
    size = radius*2+1
    ring = pg.Surface((size, size), pg.SRCALPHA)
    bounds = ring.get_rect()
    for start in (pi/5, 6*pi/5):
        pg.draw.arc(ring, (*ally_color, round(245*fade**1.25)),
                    bounds, start, start+3*pi/5, 4 if fade > .55 else 2)
    x, y = (round(n*cell) for n in fort.center)
    surface.blit(ring, (x-radius, y-radius))


def truce_forts(forts, truce, ended, tick, *, presentation=None):
    """Return allied forts and their partner IDs for the opening pulse only."""
    if truce is None or ended is not None:
        return ()
    start = truce.tick if presentation is None else presentation.start
    if start is None or not 0 <= tick-start < TRUCE_PULSE_FRAMES:
        return ()
    a, b = truce.allies
    partner = {a: b, b: a}
    return tuple((fort, partner[fort.owner]) for fort in forts if fort.owner in partner)


def recent_transfers(taken, recruited, tick):
    """Camps taken from another team occur in both lists, not twice on screen."""
    records = chain(((when, i, team) for when, team, _, i in reversed(taken)
                     if 0 <= tick-when < FORT_RIPPLE_FRAMES),
                    ((when, i, team) for when, team, i, old in reversed(recruited)
                     if old is None and 0 <= tick-when < FORT_RIPPLE_FRAMES))
    latest = {}
    for when, index, team in records:
        if index not in latest or when > latest[index][0]:
            latest[index] = (when, team)
    return latest
