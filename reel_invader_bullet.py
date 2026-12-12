"""A lone neutral bullet ant: approach, telegraphed sting, and retreat."""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin

import pygame as pg

from reel_ant_sprites import segmented_sprite
from reel_timing import FPS

APPROACH = FPS
WINDUP = 2 * FPS // 3
RECOVER = FPS // 2
EXIT = 2 * FPS
RANGE = 2.3
DAMAGE = 3
PUSH = 2.1
CARAPACE = (174, 111, 214)
INK = (22, 11, 36)
RIM = (236, 198, 255)
FLASH = (255, 231, 157)
DIRECTIONS = ((1,0), (0,1), (-1,0), (0,-1), (1,1), (-1,1), (-1,-1), (1,-1))


@dataclass
class BulletAnt:
    start: int
    impact: int
    end: int
    center: tuple[float, float]
    entrance: tuple[float, float]
    position: tuple[float, float]
    previous: tuple[float, float]
    angle: float = 0.
    aim: tuple[float, float] | None = None
    hit: tuple[float, float] | None = None
    hit_team: int | None = None
    resolved: bool = False
    affected: int = 0


def distance(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


def create(match, center, tick):
    center = tuple(center)
    x, y = center
    for span in (3, 2, 1):
        candidates = [
            (x+dx*span/hypot(dx,dy), y+dy*span/hypot(dx,dy))
            for dx,dy in DIRECTIONS
        ]
        entrance = next((p for p in candidates
                         if match.map.open(*p) and match.map.clear(*center, *p)
                         and match.map.clear(*p, *center)), None)
        if entrance:
            break
    else:
        entrance = center
    impact = tick + APPROACH + WINDUP
    angle = atan2(y-entrance[1], x-entrance[0])
    return BulletAnt(tick, impact, impact+RECOVER+EXIT, center, entrance,
                     entrance, entrance, angle)


def walk(match, event, goal, speed):
    x, y = event.position
    dx, dy = goal[0]-x, goal[1]-y
    length = hypot(dx,dy)
    if length == 0:
        return
    new = match.map.slide(x, y, x+dx*min(1., speed/length), y+dy*min(1., speed/length))
    if new != event.position:
        event.angle = atan2(new[1]-y,new[0]-x)
        event.position = new


def target(match, origin):
    # Stable list order breaks ties. Keep this bruiser focused on warriors:
    # workers can run through without randomly losing their colony's ore.
    points = [(ant, (ant.x, ant.y)) for ant in match.ants if not ant.worker]
    eligible = [(ant, p) for ant,p in points if distance(p,origin) <= RANGE
                and match.map.clear(*origin, *p)]
    return min(eligible, key=lambda item: distance(item[1], origin), default=(None, None))


def step(match, event, sting):
    tick = match.tick
    if not event.start <= tick < event.end:
        return
    event.previous = event.position
    if tick < event.start+APPROACH:
        walk(match, event, event.center, .18)
        return
    if tick <= event.impact:
        _, aimed_at = target(match,event.position)
        event.aim = aimed_at
        if aimed_at:
            event.angle = atan2(aimed_at[1]-event.position[1], aimed_at[0]-event.position[0])
    if tick == event.impact and not event.resolved:
        event.resolved = True
        ant, point = target(match,event.position)
        if ant is not None:
            walk(match, event, point, .85)
            event.hit = point
            event.hit_team = ant.colony["id"]
            event.affected = 1
            sting(ant, DAMAGE, PUSH, event.position)
    elif tick >= event.impact+RECOVER:
        walk(match, event, event.entrance, .11)


@lru_cache(maxsize=48)
def ant_sprite(facing, stride, hot):
    source = segmented_sprite((209,149,247) if hot else CARAPACE,True,facing,stride)
    sprite = pg.transform.scale(source,(42,42))
    pixels = pg.mask.from_surface(sprite)
    outlined = pg.Surface((46,46),pg.SRCALPHA)
    fill = pixels.to_surface(setcolor=INK,unsetcolor=(0,0,0,0))
    for dx,dy in ((0,2), (4,2), (2,0), (2,4)):
        outlined.blit(fill,(dx,dy))
    outlined.blit(sprite,(2,2))
    return outlined


def draw(surface, match, event, cell, visual_tick):
    if not event.start <= visual_tick < event.end:
        return
    alpha = max(0., min(1., 1+visual_tick-match.tick))
    xy = tuple(a+(b-a)*alpha for a,b in zip(event.previous,event.position))
    x,y = (round(p*cell) for p in xy)
    wind = event.start+APPROACH <= visual_tick < event.impact
    stride = 0 if wind else int(visual_tick//4)%2
    sprite = ant_sprite(round(4*event.angle/pi)%8,stride,wind)
    age = visual_tick-event.impact
    fade = min(1., (event.end-visual_tick)/12)
    if fade < 1:
        sprite = sprite.copy()
        sprite.set_alpha(round(fade*255))
    if wind:
        # A planted stance and pulse read even from the wide camera.
        for side in (-1,1):
            xx=x+side*(13+round(2*sin(visual_tick*.5)))
            pg.draw.line(surface,INK,(xx-3,y+7),(xx+3,y+7),3)
            pg.draw.line(surface,RIM,(xx-3,y+7),(xx+3,y+7))
        if event.aim and (event.impact-visual_tick < 12):
            tx,ty=(round(p*cell) for p in event.aim)
            for dx,dy in DIRECTIONS[:4]:
                pg.draw.line(surface,FLASH,(tx+dx*7,ty+dy*7),(tx+dx*11,ty+dy*11),2)
    surface.blit(sprite,sprite.get_rect(center=(x,y)))
    if event.hit is not None and 0 <= age < 16:
        tx,ty=(round(p*cell) for p in event.hit)
        ink = tuple(round(c*(1-age/27)) for c in FLASH)
        for n in range(8):
            angle=n*pi/4
            near=4+age*.6
            far=near+(9 if n%2==0 else 5)*(1-age/23)
            segment=[(round(tx+r*cos(angle)),round(ty+r*sin(angle))) for r in (near,far)]
            pg.draw.line(surface,INK,*segment,3)
            pg.draw.line(surface,ink,*segment)
        if age < 3:
            pg.draw.circle(surface,FLASH,(tx,ty),3)
