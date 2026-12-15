"""A single oversized allied ant with one conspicuous cartoon cannon shot."""
from dataclasses import dataclass, field
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin

import pygame as pg

from reel_ant_sprites import direction_frame, layered_sprite, segmented_sprite
from reel_timing import FPS

APPROACH = FPS
WINDUP = 3 * FPS // 4
FLIGHT = FPS // 3
RECOVER = FPS // 2
EXIT = 2 * FPS
RANGE = 8.5
DAMAGE = 3
PUSH = 1.85
BLAST_RADIUS = 1.65
CARAPACE = (100, 75, 125)
INK = (19, 12, 31)
RIM = (209, 186, 229)
FLASH = (255, 228, 148)
EMBER = (235, 113, 64)
DIRECTIONS = ((1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1))


@dataclass
class BulletAnt:
    start: int
    impact: int
    end: int
    center: tuple[float,float]
    team: int
    entrance: tuple[float,float]
    position: tuple[float,float]
    previous: tuple[float,float]
    angle: float = 0.
    aim: tuple[float,float] | None = None
    hit: tuple[float,float] | None = None
    muzzle: tuple[float,float] | None = None
    shots: list[int] = field(default_factory=list)
    resolved: bool = False
    affected: int = 0


def distance(a, b):
    return hypot(a[0]-b[0],a[1]-b[1])


def create(match, center, tick, *, team):
    x,y = center = tuple(center)
    home = next((tuple(f.center) for f in match.forts if f.owner == team), center)
    origin = center
    for reach in (2.6,1.8,1.):
        candidates = [(x+dx*reach/hypot(dx,dy), y+dy*reach/hypot(dx,dy)) for dx,dy in DIRECTIONS]
        nearby = [p for p in candidates if match.map.open(*p) and match.map.clear(*center,*p)
                  and match.map.clear(*p,*center)]
        if nearby:
            origin = min(nearby,key=lambda p:distance(p,home))
            break
    impact = tick+APPROACH+WINDUP+FLIGHT
    return BulletAnt(tick,impact,impact+RECOVER+EXIT,center,team,origin,origin,origin,
                     atan2(y-origin[1],x-origin[0]))


def walk(match, event, goal, speed):
    x,y = event.position
    dx,dy = goal[0]-x,goal[1]-y
    length = hypot(dx,dy)
    if length:
        scale = min(1.,speed/length)
        new = match.map.slide(x,y,x+dx*scale,y+dy*scale)
        if new != event.position:
            event.angle = atan2(new[1]-y,new[0]-x)
            event.position = new


def is_enemy(match, team, ant):
    ally = getattr(match,"_ally",lambda _:None)(team)
    return ant.colony["id"] not in (team,ally)


def target(match, event):
    origin = event.position
    candidates = []
    for ant in match.ants:
        if not is_enemy(match,event.team,ant):
            continue
        point = ant.x,ant.y
        gap = distance(point,origin)
        if 1.9 <= gap <= RANGE and match.map.clear(*origin,*point):
            candidates.append(((bool(ant.worker),gap),point))
    return min(candidates,key=lambda item:item[0])[1] if candidates else None


def step(match, event, sting):
    tick = match.tick
    if not event.start <= tick < event.end:
        return
    event.previous = event.position
    launch = event.impact-FLIGHT
    if tick < event.start+APPROACH:
        walk(match,event,event.center,.087)
    elif tick <= launch:
        event.aim = target(match,event)
        if event.aim is not None:
            x,y = event.position
            event.angle = atan2(event.aim[1]-y,event.aim[0]-x)
            if tick == launch:
                event.shots.append(tick)
                event.muzzle = (x+1.65*cos(event.angle),y+1.65*sin(event.angle))
                if not match.map.clear(x,y,*event.muzzle):
                    event.muzzle = event.position
                event.hit = event.aim
    if tick == event.impact and not event.resolved:
        event.resolved = True
        if event.hit is not None and match.map.clear(*event.position,*event.hit):
            candidates = sorted((distance((ant.x,ant.y),event.hit),index,ant)
                                for index,ant in enumerate(match.ants)
                                if is_enemy(match,event.team,ant)
                                and distance((ant.x,ant.y),event.hit) <= BLAST_RADIUS
                                and match.map.clear(*event.hit,ant.x,ant.y))
            for _,_,ant in candidates[:4]:
                sting(ant,DAMAGE,PUSH,event.hit)
                event.affected += 1
    elif tick >= event.impact+RECOVER:
        walk(match,event,event.entrance,.062)


@lru_cache(maxsize=144)
def body_sprite(facing, stride, layered=False):
    if layered:
        source = layered_sprite(CARAPACE,"warrior",facing,stride)
        sprite = pg.transform.scale(source.subsurface((8,8,23,23)), (52,52))
    else:
        source = segmented_sprite(CARAPACE,True,facing,stride)
        sprite = pg.transform.scale(source,(52,52))
    mask = pg.mask.from_surface(sprite)
    outlined = pg.Surface((56,56),pg.SRCALPHA)
    fill = mask.to_surface(setcolor=INK,unsetcolor=(0,0,0,0))
    for dx,dy in ((0,2),(4,2),(2,0),(2,4)):
        outlined.blit(fill,(dx,dy))
    outlined.blit(sprite,(2,2))
    return outlined


def draw(surface, match, event, cell, visual_tick, *, facings=None):
    if not event.start <= visual_tick < event.end:
        return
    alpha = max(0.,min(1.,1+visual_tick-match.tick))
    x,y = (round((a+(b-a)*alpha)*cell) for a,b in zip(event.previous,event.position))
    age = visual_tick-event.impact
    launch_age = age+FLIGHT
    wind = event.start+APPROACH <= visual_tick < event.impact-FLIGHT
    direction = event.angle
    tint = match.teams[event.team].color
    facing = round(4*direction/pi)%8
    stride = 0 if wind else int(visual_tick//5)%2
    if facings is None:
        sprite = body_sprite(facing,stride)
    else:
        angle, moving = facings.get(id(event), (event.angle, False))
        sprite = body_sprite(direction_frame(angle), int(visual_tick*.5)%4 if moving else -1, True)
        if moving:
            direction = angle
    fade = min(1.,(event.end-visual_tick)/12)
    if fade < 1.:
        sprite=sprite.copy()
        sprite.set_alpha(round(fade*255))
    surface.blit(sprite,sprite.get_rect(center=(x,y)))

    ux,uy=cos(direction),sin(direction)
    jolt = max(0., 5-1.1*launch_age) if 0 <= launch_age < 5 else 0.
    xx,yy = x-jolt*ux,y-jolt*uy
    if fade >= .4:
        # Deliberately oversized arcade prop with a team-colored band.
        def p(a,b): return round(xx+a*ux-b*uy),round(yy+a*uy+b*ux)
        pg.draw.line(surface,INK,p(-7,0),p(19,0),13)
        pg.draw.line(surface,RIM,p(-6,0),p(18,0),9)
        pg.draw.line(surface,tint,p(0,0),p(5,0),9)
        pg.draw.line(surface,INK,p(16,-5),p(16,5),4)
        pg.draw.line(surface,tint,p(-9,-6),p(-9,6),3)
    if wind and event.aim:
        tx,ty=(round(p*cell) for p in event.aim)
        pulse=3+round((1+cos(visual_tick*.8))*2)
        for dx,dy in DIRECTIONS[:4]:
            pg.draw.line(surface,FLASH,(tx+dx*pulse,ty+dy*pulse),
                         (tx+dx*(pulse+3),ty+dy*(pulse+3)),2)
        pg.draw.circle(surface,EMBER,(round(x+17*ux),round(y+17*uy)),pulse//2)
    if event.muzzle is not None and event.hit is not None:
        sx,sy=(p*cell for p in event.muzzle)
        tx,ty=(p*cell for p in event.hit)
        if 0 <= launch_age < FLIGHT:
            travel=launch_age/FLIGHT
            for j in range(4,-1,-1):
                f=max(0.,travel-j*.07)
                center=(round(sx+(tx-sx)*f),round(sy+(ty-sy)*f))
                pg.draw.circle(surface,INK if j==0 else EMBER,center,7-j)
                if j==0:
                    pg.draw.circle(surface,FLASH,center,4)
            if launch_age < 3:
                pg.draw.circle(surface,FLASH,(round(sx),round(sy)),6)
        if 0 <= age < 18:
            point=(round(tx),round(ty))
            radius=round(min(1.,age/11)*BLAST_RADIUS*cell)+2
            pg.draw.circle(surface,EMBER if age>9 else FLASH,point,radius,2)
            for k in range(8):
                angle=k*pi/4
                a=(round(tx+cos(angle)*radius),round(ty+sin(angle)*radius))
                b=(round(tx+cos(angle)*(radius+4)),round(ty+sin(angle)*(radius+4)))
                pg.draw.line(surface,FLASH if age<7 else EMBER,a,b)
