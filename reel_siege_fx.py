"""Small, deterministic arena effects for Ore Siege."""
from itertools import chain
from math import pi

import pygame as pg

from reel_timing import FPS

SPLAT_FRAMES = FPS
DEFEAT_X_FRAMES = 14
DEFEAT_BURST_FRAMES = 3*FPS//4
ORE_STREAK_FRAMES = 7
ORE_FLASH_FRAMES = 13
FORT_RIPPLE_FRAMES = 20
HANDOFF_SWEEP = 14
HANDOFF_FRAMES = 24
TRUCE_PULSE_FRAMES = FPS + 4
# Four little marks are left behind after the initial burst.
_SPLAT = ((0, 0, 3, 2), (-3, -1, 2, 2), (3, 1, 2, 1), (1, -3, 1, 2))
# The same chunky four-way scatter used for cave-in casualties.
_DEBRIS = ((-2, -1), (2, 0), (0, 2), (1, -2))


def blend(a, b, weight):
    return tuple(round(x+(y-x)*weight) for x, y in zip(a, b))


def ground_splats(surface, deaths, tick, teams, cell):
    """Take the strongest mark at each pixel, then tint the ground just once."""
    clip = surface.get_clip()
    pixels = {}
    def dab(left, top, w, h, strength, tint):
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
        strength = .60 * (1-age/SPLAT_FRAMES)**1.2
        cx, cy = round(x*cell), round(y*cell)
        # Stable per death with no simulation RNG or video-frame history.
        side = -1 if (cx+cy+when) % 2 else 1
        for dx, dy, w, h in _SPLAT:
            dab(cx+side*dx, cy+dy, w, h, strength, color)
        if age < DEFEAT_BURST_FRAMES:
            fade = 1-age/DEFEAT_BURST_FRAMES
            w, h = max(1, round(5*fade)), max(1, round(4*fade))
            for dx, dy in _DEBRIS:
                left = cx+round(side*dx*(2+.62*age))-w//2
                top = cy+round(dy*(2+.52*age))-h//2
                dab(left, top, w, h, .96*fade, color)
    for point, (strength, tint) in pixels.items():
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
        if tick-when >= HANDOFF_FRAMES:
            break
        if when <= tick:
            latest.setdefault(index, (when, owner, former))
    return latest


def handoff_floor(age):
    """A short wash across the existing fort disc, peaking at the lock-in."""
    if not 0 <= age < HANDOFF_FRAMES:
        return .21
    return .21 + .26*min((age+1)/HANDOFF_SWEEP,
                         (HANDOFF_FRAMES-age)/(HANDOFF_FRAMES-HANDOFF_SWEEP))


def handoff_ring(surface, circle, former, owner, rim, age):
    """Replace the ownership perimeter in place, not with an expanding ripple."""
    # Leave the full ring readable after the wipe, then settle to the usual rim.
    locked = age >= HANDOFF_SWEEP
    if locked:
        lock = max(0, (HANDOFF_FRAMES-age)/(HANDOFF_FRAMES-HANDOFF_SWEEP))
        steady = blend(rim, owner, .65)
        pg.draw.ellipse(surface, blend(steady, owner, lock), circle, 2+round(3*lock))
        return
    start = pi/2
    split = start+2*pi*max(0, min(1,(age+1)/HANDOFF_SWEEP))
    pg.draw.arc(surface, blend(rim, former, .78), circle, split, start+2*pi, 4)
    pg.draw.arc(surface, owner, circle, start, split, 5)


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
