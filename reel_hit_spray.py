"""Deterministic, render-only droplets driven by actual damage contacts."""
from collections import deque
from dataclasses import dataclass
from math import atan2, cos, floor, hypot, sin
from random import Random

from reel_siege_fx import blend

# Age in source frames, not output frames: slow-mo interpolates, speedups
# don't invent/double-emit a strike. Splash lifetimes do not affect combat.
SPRAY_TICKS = 23
GRAVITY = .52
AIR_DRAG = .875
FLOOR_DRAG = .50
WALL_BOUNCE = .36


@dataclass(frozen=True)
class Drop:
    # One tiny, pre-integrated trajectory. Coordinates are native art pixels.
    path: tuple
    radius: float
    rest: int

    def at(self, age):
        index = int(age)
        left = self.path[min(index, len(self.path)-1)]
        right = self.path[min(index+1, len(self.path)-1)]
        frac = age-index
        return tuple(a+(b-a)*frac for a, b in zip(left, right))


def _open(cave, cell, x, y):
    tx, ty = floor(x/cell), floor(y/cell)
    return 0 <= ty < len(cave) and 0 <= tx < len(cave[ty]) and not cave[ty][tx]


def _trajectory(cave, cell, x, y, vx, vy, vz, radius):
    z = 2.4
    path = [(x, y, z)]
    bounced = False
    rest = SPRAY_TICKS
    for tick in range(1, SPRAY_TICKS):
        # Test separate axes so a side impact reflects only its normal.
        if _open(cave, cell, x+vx, y):
            x += vx
        else:
            vx *= -WALL_BOUNCE
        if _open(cave, cell, x, y+vy):
            y += vy
        else:
            vy *= -WALL_BOUNCE
        vz -= GRAVITY
        z += vz
        if z <= 0:
            z = 0.
            vx, vy = vx*FLOOR_DRAG, vy*FLOOR_DRAG
            if not bounced:
                bounced = True
                vz = -vz*.24
            else:
                vz = 0.
            if hypot(vx, vy) < .24 and vz == 0.:
                rest = tick
                path.append((x,y,z))
                break
        else:
            vx, vy = vx*AIR_DRAG, vy*AIR_DRAG
        path.append((x,y,z))
    return Drop(tuple(path), radius, rest)


def droplets(cave, cell, seed, tick, origin, direction, damage=1, fatal=False):
    """Launch a coherent fan, with smaller droplets thrown slightly farther."""
    x,y = (v*cell for v in origin)
    if not _open(cave,cell,x,y):
        return ()
    rng = Random(f"hit-spray/{seed}/{tick}/{round(x*100)}/{round(y*100)}")
    dx,dy = direction
    bearing = atan2(dy,dx) if dx or dy else rng.uniform(0,6.2831853)
    count = 5 if damage >= 3 or fatal else 4
    force = 1.+.06*min(4,max(0,damage-1))
    drops = []
    for i in range(count):
        lane = 2*i/(count-1)-1
        angle = bearing+lane*.64+rng.uniform(-.11,.11)
        radius = rng.uniform(.70,1.38)
        speed = force*(4.0-radius*.95-.42*abs(lane)+rng.uniform(-.38,.38))
        lift = rng.uniform(1.2,2.55)+.12*force
        # Start together; size, impulse and lift separate the droplets quickly.
        drops.append(_trajectory(cave,cell,x,y,cos(angle)*speed,sin(angle)*speed,lift,radius))
    return tuple(drops)


class HitSpray:
    def __init__(self, seed, cell):
        self.seed, self.cell = seed, cell
        self.observed = -1
        self.active = deque()

    def observe(self, race):
        """Consume real hits once, even when one render frame advances several steps."""
        if race.tick <= self.observed:
            return
        while self.active and race.tick-self.active[0][0] > SPRAY_TICKS:
            self.active.popleft()
        contacts = []
        fire=getattr(race,"fire_trio",None)
        fire_contacts=({(hit.x,hit.y,hit.team) for hit in getattr(fire,"burns",())}
                       if fire is not None and fire.fired_at==race.tick else set())
        for external,hits in enumerate((race.hit_marks, getattr(race,"external_hits", ()))):
            for hit in reversed(hits):
                if hit.tick <= self.observed:
                    break
                if external and (hit.contact[0],hit.contact[1],hit.team) in fire_contacts:
                    continue
                direction = hit.direction or tuple(b-a for a,b in zip(hit.contact,hit.displaced))
                contacts.append((hit.tick,hit.contact,direction,hit.team,hit.damage,hit.fatal))
        for hit in reversed(race.capture_marks):
            if hit.tick <= self.observed:
                break
            direction = tuple(b-a for a,b in zip(hit.striker,hit.victim))
            contacts.append((hit.tick,hit.victim,direction,hit.victim_team,1,True))
        for tick, point, direction, team, damage, fatal in sorted(contacts, key=lambda hit: hit[0]):
            if race.tick-tick < SPRAY_TICKS:
                drops = droplets(race.cave,self.cell,self.seed,tick,point,direction,damage,fatal)
                if drops:
                    self.active.append((tick,point,race.teams[team].color,drops))
        self.observed = race.tick

    def draw(self, surface, cave, tick, *, visible=None, view=None):
        clip = surface.get_clip()
        if view is not None:
            clip = clip.clip(view)
        source_clip = clip.inflate(60,60)
        cell = self.cell
        visibility = {}

        def open_visible(x,y):
            tile = x//cell, y//cell
            if tile not in visibility:
                visibility[tile] = (_open(cave,cell,x,y)
                                    and (visible is None or visible(*tile)))
            return visibility[tile]

        def dab(x,y,color,alpha,thick):
            px,py = round(x),round(y)
            for xx,yy in ((px,py),(px+1,py)) if thick else ((px,py),):
                if clip.collidepoint(xx,yy) and open_visible(xx,yy):
                    surface.set_at((xx,yy),blend(surface.get_at((xx,yy))[:3],color,alpha))

        for emitted,origin,color,drops in self.active:
            age = tick-emitted
            if not 0 <= age < SPRAY_TICKS:
                continue
            ox,oy = (floor(v*cell) for v in origin)
            if not source_clip.collidepoint(ox,oy) or not open_visible(ox,oy):
                continue
            dark = blend(color,(23,17,31),.53)
            gleam = blend(color,(223,228,234),.19)
            for drop in drops:
                x,y,z = drop.at(age)
                if not open_visible(floor(x),floor(y)):
                    continue
                fade = max(0.,1.-max(0.,age-drop.rest)/(SPRAY_TICKS-drop.rest+1))
                if age >= drop.rest:
                    # Only the dark bead remains. No permanent marks from ordinary hits.
                    dab(x,y,dark,.68*fade**1.5,drop.radius>1.05)
                    continue
                if z>1.75:
                    dab(x,y,(13,12,22),.21,False)
                # Screen y is projected altitude; length comes from the actual
                # previous pose, so streaks contract as the drop loses speed.
                if age < 7:
                    tx,ty,tz = drop.at(max(0.,age-.73))
                    dab(tx,ty-tz,dark,.79,False)
                    dab((x+tx)/2,(y-z+ty-tz)/2,color,.87,False)
                dab(x,y-z,dark,.92,drop.radius>1.12)
                dab(x,y-z-1,gleam,.89 if z>1.0 else .69,False)
