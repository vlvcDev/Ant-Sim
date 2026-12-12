"""Acid-spitting wood ants: a comic neutral tunnel hazard."""
from collections import deque
from dataclasses import dataclass, field
from math import atan2, cos, pi, sin

import pygame as pg

from reel_ant_sprites import RADIUS, segmented_sprite
from reel_timing import FPS

SLOW_FACTOR = .52
WINDUP = 7 * FPS // 5
SOAK = 4 * FPS
DRY = FPS
CARDINAL = ((1, 0), (0, 1), (-1, 0), (0, -1))
FOAM = (255, 233, 153)
HIGHLIGHT = (255, 247, 208)
WOOD = (218, 154, 69)


@dataclass
class AcidEvent:
    start: int
    impact: int
    end: int
    center: tuple[float, float]
    vent: tuple[int, int]
    direction: tuple[int, int]
    cells: tuple[tuple[int, int], ...]
    slow_tiles: frozenset = field(default_factory=frozenset)


def _open(match, x, y):
    return match.map.open(x + .5, y + .5)


def _strip(match, vent, direction):
    """Keep a cross-tunnel patch connected to its spray source."""
    vx, vy = vent
    dx, dy = direction
    allowed = {(vx + dx*d - dy*w, vy + dy*d + dx*w)
               for d in range(1, 7) for w in (-1, 0, 1)
               if _open(match, vx + dx*d - dy*w, vy + dy*d + dx*w)}
    origin = vx+dx, vy+dy
    if origin not in allowed:
        return ()
    pending, seen = deque((origin,)), {origin}
    while pending:
        x, y = pending.popleft()
        for u, v in CARDINAL:
            pt = x+u, y+v
            if pt in allowed and pt not in seen:
                seen.add(pt)
                pending.append(pt)
    return tuple(sorted(seen))


def create(match, center, tick):
    cx, cy = map(int, center)
    ants = [(int(a.x), int(a.y)) for a in match.ants
            if abs(a.x-cx) < 10 and abs(a.y-cy) < 10]
    choices = []
    for y in range(cy-3, cy+4):
        for x in range(cx-3, cx+4):
            if not _open(match, x, y):
                continue
            for d in CARDINAL:
                patch = _strip(match, (x, y), d)
                if not patch:
                    continue
                members = set(patch)
                downstream = sum(pt in members for pt in ants)
                hosted = (cx, cy) in members
                backed = not _open(match, x-d[0], y-d[1])
                score = (downstream*5 + len(patch)*.7 + hosted*4 + backed*4
                         - .6*(abs(x-cx)+abs(y-cy)))
                choices.append((score, (x,y), d, patch))
    _, vent, direction, cells = max(choices, default=(0,(cx,cy),CARDINAL[0],()))
    mid = tuple((sum(tile[i] for tile in cells)/len(cells) + vent[i])/2 + .5
                for i in (0,1)) if cells else center
    impact = tick+WINDUP
    return AcidEvent(tick, impact, impact+SOAK+DRY, mid, vent, direction, cells)


def step(match, event, sting):
    """Publish the affected floor to the movement hook; no HP changes."""
    if event.impact <= match.tick < event.impact+SOAK:
        event.slow_tiles = frozenset(p for p in event.cells if _open(match, *p))
    elif event.slow_tiles:
        event.slow_tiles = frozenset()


def _pixel(x, y, cell):
    return round(x*cell), round(y*cell)


def _ant(surface, x, y, cell, direction, age, curl, index):
    # The gaster is behind the head, so the defenders face away from their spray.
    dx, dy = direction
    stride = int(age//4+index) % 2
    facing = round(atan2(-dy,-dx)*4/pi) % 8
    ant = segmented_sprite(WOOD, False, facing, stride)
    bx, by = _pixel(x, y, cell)
    surface.blit(ant, (bx-RADIUS, by-RADIUS))
    if curl:
        tail = bx+dx*5, by+dy*5
        # A light band visibly flips up on the abdomen at the wind-up.
        pg.draw.line(surface, (100, 56, 46), (bx,by), tail, 7)
        pg.draw.circle(surface, (254, 200, 109), tail, 3)
        pg.draw.rect(surface, FOAM, (tail[0]-1, tail[1]-2, 3, 2))


def draw(surface, match, event, cell, visual_tick, *, layer="all"):
    if not event.start <= visual_tick < event.end:
        return
    vx, vy = event.vent
    dx, dy = event.direction
    age = visual_tick - event.start
    since = visual_tick - event.impact
    ox, oy = vx+.5, vy+.5
    # The dark gold border and pale pinprick bubbles distinguish this from water.
    if layer != "actors" and since >= 0:
        floor = pg.Surface((cell, cell), pg.SRCALPHA)
        dryness = max(0., (since-SOAK)/DRY)
        floor.fill((197, 145, 23, round(144*(1-dryness))))
        for x,y in event.cells:
            if not _open(match,x,y):
                continue
            depth = (x-vx)*dx + (y-vy)*dy
            if since < depth*2-2:
                continue
            left, top = x*cell,y*cell
            surface.blit(floor, (left, top))
            phase = (int(since)//3 + x*7 + y*3) % 11
            if phase < 6 and dryness < .8:
                px = left+1+(x*11+y*3)%max(1,cell-2)
                py = top+cell-2-phase//2
                pg.draw.circle(surface, FOAM if phase > 1 else HIGHLIGHT,
                               (px,py), 2 if phase > 3 else 1, 1)
    if layer == "floor":
        return
    edge_age = min(age/8,1.)
    for idx, side in enumerate((-.34, 0., .34)):
        retreat = max(0., (since-SOAK)/DRY)
        x, y = ox-dy*side-dx*retreat*.36, oy+dx*side-dy*retreat*.36
        if _open(match, int(x), int(y)) and edge_age > abs(side):
            _ant(surface,x,y,cell,event.direction,age,
                 WINDUP*.38 < age < WINDUP+FPS*.55,idx)
    if 0 <= since < FPS*.62:
        live = frozenset(event.cells)
        for i in range(66):
            t = (since + (i%11)*1.1)*.43
            d = (t*.81 + (i*29%15)*.08)
            if not .25 < d < 6.1:
                continue
            side = sin(i*2.4)*min(1.23, d*.27)
            x, y = ox+dx*d-dy*side, oy+dy*d+dx*side
            if (int(x),int(y)) in live and _open(match,int(x),int(y)):
                px,py = _pixel(x,y,cell)
                pg.draw.rect(surface, HIGHLIGHT if i%3 else FOAM, (px,py,2+i%2,2))
