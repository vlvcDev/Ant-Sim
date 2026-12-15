"""Colony-owned wood ant support: five mobile, non-damaging acid sprayers."""
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin

import pygame as pg

from reel_ant_sprites import RADIUS, paint_layered, segmented_sprite
from reel_timing import FPS

SLOW_FACTOR = .52
WINDUP = FPS
SOAK = 2 * FPS
ACTIVE = 9 * FPS
DRY = FPS
SPRAY_RANGE = 4.4
PACE = .145
WOOD = (197, 137, 63)
FOAM = (238, 255, 154)
HIGHLIGHT = (249, 255, 205)


@dataclass
class SupportAnt:
    x: float
    y: float
    angle: float = 0.
    ready: int = 0
    sprayed: int = -999


@dataclass(frozen=True)
class Spray:
    tick: int
    x: float
    y: float
    dx: float
    dy: float
    reach: float


@dataclass
class AcidEvent:
    start: int
    impact: int
    end: int
    center: tuple[float, float]
    team: int
    units: tuple[SupportAnt, ...]
    affected: int = 0
    slow_tiles: frozenset = field(default_factory=frozenset)
    patches: dict = field(default_factory=dict)
    shots: list = field(default_factory=list)
    traces: list = field(default_factory=list)
    exposed: set = field(default_factory=set, repr=False)


def create(match, center, tick, *, team):
    """Deploy a tight formation on connected floor near the lead ants."""
    cx, cy = center
    spawn = sorted((dx*dx+dy*dy, dy, dx)
                   for dy in range(-2,3) for dx in range(-2,3)
                   if match.map.open(cx+dx, cy+dy)
                   and match.map.clear(cx,cy,cx+dx,cy+dy))
    sites = [(cx+dx,cy+dy) for _,dy,dx in spawn[:5]]
    # Even in a one-tile cul-de-sac keep the roster at five; movement fans out.
    sites += [(cx,cy)]*(5-len(sites))
    units = tuple(SupportAnt(x,y,angle=i*2*pi/5,
                             ready=tick+WINDUP+(i%3)*5)
                  for i,(x,y) in enumerate(sites))
    return AcidEvent(tick,tick+WINDUP,tick+WINDUP+ACTIVE+SOAK+DRY,center,team,units)


def _target_tile(match, unit, point):
    if not match.map.open(*point):
        return unit.x, unit.y
    return match.map.waypoint(unit.x,unit.y,*point)


def _paint_patch(match, event, unit, target, index, tick):
    dx,dy = target.x-unit.x,target.y-unit.y
    distance = hypot(dx,dy)
    if distance < .001:
        dx,dy,distance = cos(unit.angle),sin(unit.angle),1.
    dx,dy = dx/distance,dy/distance
    reach = min(SPRAY_RANGE, max(1.65, distance+.7))
    cells = set()
    for i in range(1, int(reach*3)+1):
        d = i/3
        for side in (0., -.48, .48, -.8, .8):
            x = unit.x + dx*d - dy*side
            y = unit.y + dy*d + dx*side
            tile = int(x),int(y)
            if match.map.open(x,y) and match.map.clear(unit.x,unit.y,*[k+.5 for k in tile]):
                cells.add(tile)
    if not cells:
        return
    unit.sprayed = tick
    unit.ready = tick + 2*FPS + index*3
    if not event.shots or tick != event.shots[-1]:
        event.shots.append(tick)
    event.traces.append(Spray(tick,unit.x,unit.y,dx,dy,reach))
    for tile in cells:
        event.patches[tile] = tick+SOAK


def step(match, event, sting):
    """Move five support units and publish wall-limited floor; never do damage."""
    tick = match.tick
    if tick >= event.end:
        event.slow_tiles = frozenset()
        return
    ally_method = getattr(match, "_ally", None)
    ally = ally_method(event.team) if ally_method else None
    enemies = [a for a in match.ants if a.colony["id"] not in (event.team,ally)]
    own_warriors = [a for a in match.ants if a.colony["id"] == event.team and not a.worker]
    active = event.impact <= tick < event.impact+ACTIVE
    hold = event.start + WINDUP//2

    for i, unit in enumerate(event.units):
        if tick < hold:
            continue
        # Different units favor different lanes; ties retain the original live-list order.
        local = [a for a in enemies if abs(a.x-unit.x) < 12 and abs(a.y-unit.y) < 12]
        nearest = min(local,key=lambda a: (a.x-unit.x)**2+(a.y-unit.y)**2,default=None)
        if nearest is not None:
            aim = nearest.x,nearest.y
        elif own_warriors:
            friendly = min(own_warriors,key=lambda a: (a.x-unit.x)**2+(a.y-unit.y)**2)
            aim = friendly.x,friendly.y
        else:
            aim = event.center
        ux,uy = aim[0]-unit.x,aim[1]-unit.y
        dist = hypot(ux,uy)
        if dist > .01:
            unit.angle = atan2(uy,ux)
        in_range = nearest is not None and dist <= SPRAY_RANGE and match.map.clear(unit.x,unit.y,*aim)
        if active and in_range and tick >= unit.ready:
            _paint_patch(match,event,unit,nearest,i,tick)
        if tick-unit.sprayed < 8:
            continue
        if not in_range or dist > 2.6:
            tx,ty = _target_tile(match,unit,aim)
            wx,wy = tx-unit.x,ty-unit.y
            pace = min(1., PACE/max(.001,hypot(wx,wy)))
        elif dist < 1.35:
            wx,wy = -ux,-uy
            pace = min(1., .09/max(.001,dist))
        else:
            # Tiny staggered flank steps so the support ants don't stack.
            side = -1 if i%2 else 1
            wx,wy = -uy*side,ux*side
            pace = min(1., .045/max(.001,dist))
        unit.x,unit.y = match.map.slide(unit.x,unit.y,unit.x+wx*pace,unit.y+wy*pace)

    event.traces[:] = [shot for shot in event.traces if tick-shot.tick < FPS]
    for p, until in tuple(event.patches.items()):
        if tick >= until+DRY or not match.map.open(p[0]+.5,p[1]+.5):
            del event.patches[p]
    event.slow_tiles = frozenset(p for p,until in event.patches.items() if tick < until)
    event.exposed.update(a for a in enemies if (int(a.x),int(a.y)) in event.slow_tiles)
    event.affected = len(event.exposed)


def _pixel(x, y, cell):
    return round(x*cell),round(y*cell)


def _ant(surface, unit, color, cell, tick, index, motion=None):
    phase = int(tick//4+index)%2
    curl = (0 <= tick-unit.sprayed < 9 or 0 <= unit.ready-tick <= 7)
    # Wood ants curl the abdomen toward the spray; the head faces away briefly.
    angle = unit.angle+pi if curl else unit.angle
    facing = round(angle*4/pi)%8
    x,y = _pixel(unit.x,unit.y,cell)
    # Colony trim remains readable in the overhead view and in smoke.
    pg.draw.circle(surface,(28,26,25),(x,y),7,1)
    pg.draw.circle(surface,color,(x,y),6,1)
    if motion is None:
        sprite = segmented_sprite(WOOD, False, facing,phase)
        surface.blit(sprite,(x-RADIUS,y-RADIUS))
    else:
        travel_angle, moving = motion
        paint_layered(surface, x, y, WOOD, "worker", travel_angle if moving else angle,
                      tick, moving=moving, offset=index)
    pg.draw.rect(surface,color,(x-1,y-1,3,3))
    if curl:
        tail = x+round(cos(unit.angle)*5),y+round(sin(unit.angle)*5)
        pg.draw.circle(surface,FOAM,tail,3)
        pg.draw.rect(surface,HIGHLIGHT,(tail[0]-1,tail[1]-2,3,2))


def draw(surface, match, event, cell, visual_tick, *, layer="all", facings=None):
    if not event.start <= visual_tick < event.end:
        return
    if layer in ("all","floor"):
        floor = pg.Surface((cell,cell),pg.SRCALPHA)
        for (x,y),until in event.patches.items():
            if not match.map.open(x+.5,y+.5):
                continue
            dryness = max(0., (visual_tick-until)/DRY)
            floor.fill((153,203,32,max(0,round(146*(1-dryness)))))
            left,top = x*cell,y*cell
            surface.blit(floor,(left,top))
            phase = (int(visual_tick)//3+x*7+y*3)%11
            if phase<7 and dryness<.85:
                px = left+1+(x*11+y*3)%max(1,cell-2)
                py = top+cell-2-phase//2
                pg.draw.circle(surface,FOAM if phase>1 else HIGHLIGHT,
                               (px,py),2 if phase>3 else 1,1)
    if layer in ("all","actors"):
        color = match.teams[event.team].color
        for i,unit in enumerate(event.units):
            motion = None if facings is None else facings.get(id(unit), (unit.angle, False))
            _ant(surface,unit,color,cell,visual_tick,i,motion)
        for shot in event.traces:
            age = visual_tick-shot.tick
            if not 0 <= age < FPS*.65:
                continue
            for i in range(34):
                d = (age+(i%9)*1.05)*.48 + (i*29%15)*.045
                if not .3 < d < shot.reach:
                    continue
                w = sin(i*2.4)*min(.86,d*.25)
                sx,sy = shot.x+shot.dx*d-shot.dy*w,shot.y+shot.dy*d+shot.dx*w
                if match.map.open(sx,sy) and match.map.clear(shot.x,shot.y,sx,sy):
                    px,py = _pixel(sx,sy,cell)
                    pg.draw.rect(surface,HIGHLIGHT if i%3 else FOAM,
                                 (px,py,2+i%2,2))
