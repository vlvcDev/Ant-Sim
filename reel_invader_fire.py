"""A short, neutral fire-ant incursion. Its RNG never touches the match."""
from dataclasses import dataclass, field
from math import cos, hypot, pi, sin

import pygame as pg

from reel_timing import FPS

WARNING = FPS
DURATION = 6 * FPS
SWARM = 22
STING_RADIUS = .95
INTERVAL = 5
MAX_STINGS = 20
STING_COOLDOWN = 24

EMBER = (255, 104, 40)
HOT = (255, 197, 70)
LIGHT = (255, 235, 156)
CHAR = (46, 19, 28)


@dataclass(frozen=True)
class FireScout:
    angle: float
    reach: float
    delay: int
    tempo: int


@dataclass
class FireAnts:
    center: tuple[float, float]
    start: int
    impact: int
    end: int
    scouts: tuple[FireScout, ...]
    affected: int = 0
    hit_ticks: list[int] = field(default_factory=list)
    last_hit: dict = field(default_factory=dict)
    sparks: list[tuple[int, float, float]] = field(default_factory=list)


def create(match, center, tick):
    x, y = center
    scouts = []
    for i in range(SWARM):
        angle = i * 2 * pi / SWARM
        dx, dy = cos(angle), sin(angle)
        # Distances are clamped against the actual cave; no trajectories
        # pass straight through a wall to reach a seemingly nearby fight.
        limit = 2.7 + ((i * 11) % 13) * .16
        reach = 0.
        for n in range(1, int(limit * 8) + 1):
            distance = n / 8
            if not match.map.clear(x, y, x + dx * distance, y + dy * distance):
                break
            reach = distance
        if reach >= .55:
            scouts.append(FireScout(angle, reach, (i * 7) % 18, 25 + (i * 11) % 24))
    return FireAnts(center, tick, tick + WARNING, tick + DURATION, tuple(scouts))


def poses(match, event, tick):
    """Movement and drawing share the same deterministic trajectories."""
    cx, cy = event.center
    for scout in event.scouts:
        age = tick - event.impact - scout.delay
        remaining = event.end - tick
        if age < 0 or remaining <= 0:
            continue
        advance = min(1., age / scout.tempo)
        retreat = min(1., remaining / (FPS + scout.delay))
        # Slight radial motion while milling around at the front.
        breathing = .89 + .10 * cos(age * .23 + scout.angle * 2)
        radius = scout.reach * min(advance, retreat) * breathing
        dx, dy = cos(scout.angle), sin(scout.angle)
        x, y = cx + radius * dx, cy + radius * dy
        # A cave-in during the incursion can close a previously clear path.
        if match.map.clear(cx, cy, x, y):
            heading = scout.angle if retreat >= advance else scout.angle + pi
            yield x, y, heading


def step(match, event, sting):
    tick = match.tick
    if not event.impact + 8 <= tick < event.end or (tick-event.impact) % INTERVAL:
        return
    if event.affected >= MAX_STINGS:
        return
    ants = tuple(poses(match, event, tick))
    x0, y0 = event.center
    # Event contacts are neutral, with no RNG or priority by colony color.
    for victim in tuple(match.ants):
        if victim.hp <= 0 or abs(victim.x-x0) > 6 or abs(victim.y-y0) > 6:
            continue
        if tick - event.last_hit.get(victim, tick-STING_COOLDOWN) < STING_COOLDOWN:
            continue
        closest = None
        best = STING_RADIUS
        for x, y, _ in ants:
            dist = hypot(victim.x-x, victim.y-y)
            if dist < best and match.map.clear(x, y, victim.x, victim.y):
                closest, best = (x, y), dist
        if closest is None:
            continue
        event.last_hit[victim] = tick
        event.sparks.append((tick, victim.x, victim.y))
        sting(victim, 1, .52, closest)
        event.affected += 1
        if tick not in event.hit_ticks:
            event.hit_ticks.append(tick)
        if event.affected >= MAX_STINGS:
            return


def _fire_scout(surface, x, y, angle, cell, phase):
    # Tiny six-legged silhouettes, each with a hot rim and red abdomen.
    ux, uy = cos(angle), sin(angle)
    vx, vy = -uy, ux
    px, py = x*cell, y*cell
    size = max(1., cell / 8)
    def at(a, b):
        return round(px + size*(a*ux+b*vx)), round(py + size*(a*uy+b*vy))
    for side in (-1, 1):
        for i in (-1, 0, 1):
            gait = (i+phase) % 2
            pg.draw.line(surface, EMBER, at(i, side), at(i + gait - .5, 3*side))
    wide = max(2, round(size*2))
    pg.draw.circle(surface, CHAR, at(-2.1, 0), wide + 1)
    pg.draw.circle(surface, EMBER, at(-2.1, 0), wide)
    pg.draw.circle(surface, CHAR, at(.12, 0), max(1, wide-1))
    pg.draw.circle(surface, HOT, at(1.65, 0), max(1, wide-1))
    pg.draw.line(surface, HOT, at(2.2, 0), at(3.2, 1.6))
    pg.draw.line(surface, HOT, at(2.2, 0), at(3.2, -1.6))


def draw(surface, match, event, cell, visual_tick):
    if not event.start <= visual_tick < event.end:
        return
    cx, cy = event.center
    age = visual_tick-event.start
    center = round(cx*cell), round(cy*cell)
    slit = ((-.83, .28), (-.38, -.11), (-.13, .19), (.27, -.24), (.81, -.36))
    points = [(round((cx+x)*cell), round((cy+y)*cell)) for x,y in slit]
    strength = min(1., (event.end-visual_tick)/FPS)
    hot = tuple(round(low+(high-low)*strength) for low,high in zip(CHAR,EMBER))
    if match.map.open(cx, cy):
        pg.draw.lines(surface, CHAR, False, points, max(3, cell//2))
        pg.draw.lines(surface, hot, False, points, max(2, cell//4))
        for n in range(8):
            angle = n*pi/4 + age*.12
            spread = .22 + ((age+n*7) % 22)*.048
            x, y = cx+cos(angle)*spread, cy+sin(angle)*spread
            if match.map.open(x, y):
                pg.draw.rect(surface, HOT if n%3 else LIGHT,
                             (round(x*cell), round(y*cell), max(1,cell//5), max(1,cell//5)))
        if abs(visual_tick-event.impact) < 4:
            pg.draw.circle(surface, LIGHT, center, max(1,cell//3))
    for x, y, heading in poses(match,event,visual_tick):
        _fire_scout(surface,x,y,heading,cell,int(visual_tick//3))
    for tick,x,y in event.sparks:
        elapsed = visual_tick-tick
        if not 0 <= elapsed < 9:
            continue
        for n in range(6):
            angle = n*pi/3 + tick*.1
            pace = .16 + elapsed*.085
            tip = x+cos(angle)*pace, y+sin(angle)*pace
            if match.map.open(*tip):
                px, py = map(round, (tip[0]*cell,tip[1]*cell))
                pg.draw.rect(surface, HOT if n%2 else LIGHT, (px,py,2,2))
