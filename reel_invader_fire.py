"""Three short-lived colony reinforcements with arcade fire jets."""
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin

import pygame as pg

from reel_ant_sprites import paint_layered
from reel_timing import FPS

WARNING = FPS
DURATION = 7 * FPS
RANGE = 4.0
SPEED = .17
MAX_HITS = 18

EMBER = (255, 86, 35)
HOT = (255, 166, 47)
LIGHT = (255, 232, 142)
CHAR = (44, 28, 34)


@dataclass
class FireAnt:
    x: float
    y: float
    heading: float
    ready: int


@dataclass(frozen=True)
class FlameCast:
    tick: int
    x: float
    y: float
    heading: float
    reach: float


@dataclass
class FireAnts:
    center: tuple[float, float]
    start: int
    impact: int
    end: int
    team: int
    units: tuple[FireAnt, ...]
    affected: int = 0
    shots: list[int] = field(default_factory=list)
    hit_ticks: list[int] = field(default_factory=list)
    flames: list[FlameCast] = field(default_factory=list)


def create(match, center, tick, *, team):
    x, y = center
    nearby = [a for a in match.ants if a.colony["id"] != team]
    nearest = min(nearby, key=lambda a: (a.x-x)**2+(a.y-y)**2, default=None)
    heading = atan2(nearest.y-y, nearest.x-x) if nearest is not None else -pi/2
    units = []
    for i, side in enumerate((-1, 0, 1)):
        for space in (1.12, .76, .40, 0.):
            ox, oy = x - sin(heading)*side*space, y + cos(heading)*side*space
            if match.map.clear(x, y, ox, oy):
                break
        units.append(FireAnt(ox, oy, heading, tick + WARNING + i*4))
    return FireAnts(center, tick, tick+WARNING, tick+DURATION, team, tuple(units))


def _move(match, ant, tx, ty):
    dx, dy = tx-ant.x, ty-ant.y
    distance = hypot(dx,dy)
    if distance:
        ant.heading = atan2(dy,dx)
        pace = min(SPEED, distance)/distance
        ant.x, ant.y = match.map.slide(ant.x, ant.y, ant.x+dx*pace, ant.y+dy*pace)


def step(match, event, sting):
    tick = match.tick
    if not event.impact <= tick < event.end:
        return
    ally = getattr(match, "_ally", lambda _: None)(event.team)
    enemies = [a for a in match.ants if a.hp > 0 and a.colony["id"] not in (event.team, ally)]
    if not enemies:
        return
    for ant in event.units:
        # Do not aim all three ants at exactly the same location when the
        # formation is already close. A clear shot takes priority over travel.
        options = sorted(enemies, key=lambda a: (a.x-ant.x)**2+(a.y-ant.y)**2)
        shot = None
        for target in options:
            distance = hypot(target.x-ant.x,target.y-ant.y)
            if distance > RANGE:
                break
            if target.hp > 0 and match.map.clear(ant.x, ant.y, target.x, target.y):
                shot = target, distance
                break
        if shot is None:
            target = options[0]
            nav = getattr(match.map, "waypoint", None)
            tx,ty = nav(ant.x,ant.y,target.x,target.y) if nav else (target.x,target.y)
            _move(match,ant,tx,ty)
            continue
        target, distance = shot
        theta = atan2(target.y-ant.y,target.x-ant.x)
        ant.heading = theta
        if tick < ant.ready or event.affected >= MAX_HITS:
            continue
        reach = min(RANGE, distance+.6)
        event.shots.append(tick)
        event.flames.append(FlameCast(tick,ant.x,ant.y,theta,reach))
        ant.ready = tick+22
        ux,uy = cos(theta), sin(theta)
        affected = 0
        # A short cartoon fan can catch the target and one nearby enemy.
        # Every contact checks current health, team, contact angle and walls.
        for victim in options:
            if victim.hp <= 0:
                continue
            dx,dy = victim.x-ant.x,victim.y-ant.y
            ahead, side = dx*ux+dy*uy, abs(ux*dy-uy*dx)
            if (victim is not target and
                    (ahead < 0. or ahead > reach or side > .25+.21*ahead)):
                continue
            if not match.map.clear(ant.x,ant.y,victim.x,victim.y):
                continue
            sting(victim, 1, .55, (ant.x,ant.y))
            affected += 1
            event.affected += 1
            event.hit_ticks.append(tick)
            if affected == 2 or event.affected >= MAX_HITS:
                break


def _paint_ant(surface, ant, color, cell, tick, motion=None):
    angle, moving = motion if motion is not None else (ant.heading, True)
    ux, uy = cos(angle), sin(angle)
    vx, vy = -uy, ux
    px, py = ant.x*cell, ant.y*cell
    size = max(1., cell / 6)
    def at(a, b):
        return round(px + size*(a*ux+b*vx)), round(py + size*(a*uy+b*vy))
    if motion is not None:
        paint_layered(surface, round(px), round(py), color, "warrior", angle, tick, moving=moving)
    else:
        for side in (-1, 1):
            for i in (-1, 0, 1):
                gait = (i+int(tick//4))%2
                pg.draw.lines(surface, CHAR, False, (at(i,side),at(i,2*side),at(i+gait-.5,3*side)), 2)
                pg.draw.line(surface, color, at(i,2*side), at(i+gait-.5,3*side))
        for a,b,rad in ((-2,0,2),(.1,0,1.4),(2,0,1.4)):
            r=max(1,round(rad*size))
            pg.draw.circle(surface, CHAR, at(a,b), r+1)
            pg.draw.circle(surface, color, at(a,b), r)
    pg.draw.line(surface, HOT, at(-1.2,1.3), at(2.9,1.3), max(2,round(size*1.4)))
    pg.draw.line(surface, EMBER, at(-1.5,1.4), at(-.6,1.4), max(2,round(size*2)))
    pg.draw.circle(surface, LIGHT, at(3.2,1.3), max(1,round(size*.6)))
    if motion is None:
        for side in (-1,1):
            pg.draw.line(surface, color, at(2.6,side*.7),at(3.5,side*1.5))


def _paint_flame(surface, match, cast, age, cell):
    dx,dy = cos(cast.heading),sin(cast.heading)
    travel = min(1., (age+2)/5.)
    strength = min(1.,(13-age)/7.)
    for i in range(23):
        placement = (i+1)/23
        reach = cast.reach*placement*travel
        sway = sin(i*5.321+cast.tick*.34+age*.48)*(.10+reach*.16)
        x,y = cast.x+dx*reach-dy*sway, cast.y+dy*reach+dx*sway
        if not match.map.open(x,y) or not match.map.clear(cast.x,cast.y,x,y):
            continue
        shade = LIGHT if i < 7 else HOT if i < 17 else EMBER
        dot = max(1,round(cell*(.17+.23*placement)*strength))
        pg.draw.rect(surface,shade,(round(x*cell)-dot//2,round(y*cell)-dot//2,dot,dot))
    # A brief safety-orange muzzle flash ties the fan to the weapon.
    if age < 4:
        muzzle = round((cast.x+dx*.42)*cell),round((cast.y+dy*.42)*cell)
        pg.draw.circle(surface,HOT,muzzle,max(1,round(cell*.28)))
        pg.draw.circle(surface,LIGHT,muzzle,max(1,round(cell*.14)))


def draw(surface, match, event, cell, visual_tick, *, facings=None):
    if not event.start <= visual_tick < event.end:
        return
    color = match.teams[event.team].color
    if visual_tick < event.impact:
        # Three orange beacons telegraph the exact reinforcement positions.
        for ant in event.units:
            center = round(ant.x*cell),round(ant.y*cell)
            radius=max(2,round(cell*(.33+.21*(visual_tick-event.start)/WARNING)))
            pg.draw.circle(surface,EMBER,center,radius,1)
            pg.draw.circle(surface,LIGHT,center,max(1,cell//6))
        return
    for flame in event.flames:
        age = visual_tick-flame.tick
        if 0 <= age < 13:
            _paint_flame(surface,match,flame,age,cell)
    for ant in event.units:
        motion = None if facings is None else facings.get(id(ant), (ant.heading, False))
        _paint_ant(surface,ant,color,cell,visual_tick,motion)
