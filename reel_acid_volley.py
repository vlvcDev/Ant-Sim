"""One synchronized Acid Spitter volley and its temporary slow pools."""

from collections import Counter
from dataclasses import dataclass, field
from math import cos, floor, pi, radians, sin
from random import Random

from reel_timing import FPS

FIRST_TICK = 16 * FPS
LAST_TICK = 44 * FPS
CHECK_TICKS = FPS // 2
EMERGE_TICKS = 30
CHARGE_TICKS = 39
FLIGHT_TICKS = 19
FIRE_HOLD_TICKS = 22
RETREAT_TICKS = 28
SLOW_TICKS = 30 * FPS
SLOW_FACTOR = .52
EVENT_CHANCE = .25
POOL_RADIUS = 3.65
FAN_STEP_DEGREES = 25
# Rotation from the center line, one per ant: -50° through +50°.
_FAN = tuple((cos(radians(i*FAN_STEP_DEGREES)),sin(radians(i*FAN_STEP_DEGREES)))
             for i in range(-2,3))
_POOL_EXTENT = floor(POOL_RADIUS)
RANGES = (6.5, 9.5, 12.5)
_AIM = tuple((cos(i*pi/16),sin(i*pi/16)) for i in range(32))


def opening_tick(seed, enabled, force=False):
    """Keep the event roll separate from the match RNG."""
    if force:
        return FIRST_TICK
    if not enabled:
        return None
    roll = Random(f"ant-arena/ore-siege/acid-volley/v1/{seed}")
    if roll.random() >= EVENT_CHANCE:
        return None
    return FIRST_TICK + roll.randrange(3*FPS,9*FPS,CHECK_TICKS)


def _ease(t):
    return t*t*(3.-2.*t)


@dataclass
class AcidVolleyEvent:
    tick: int
    team: int
    site: int
    base: tuple[float,float]
    perches: tuple[tuple[float,float],...]
    lanes: tuple[tuple[tuple[float,float],tuple[float,float]],...]
    fired_at: int | None = None
    cancelled_at: int | None = None
    slow_tiles: frozenset[tuple[int,int]] = frozenset()
    slowed_units: set = field(default_factory=set,repr=False,compare=False)
    slowed_ticks: int = 0
    _attack_half_steps: set = field(default_factory=set,init=False,repr=False,compare=False)

    def slow_attack_recovery(self, ant, tick):
        """Lose one cooldown tick per two exposed ticks, without extra RNG."""
        if ant.worker:
            return
        half_steps = self._attack_half_steps
        if ant.ready < tick:
            half_steps.discard(ant)
        elif ant in half_steps:
            half_steps.remove(ant)
        else:
            # Apply before strike selection, including a cooldown due now.
            ant.ready += 1
            half_steps.add(ant)

    @property
    def fire_tick(self):
        return self.tick + EMERGE_TICKS + CHARGE_TICKS

    @property
    def impact_tick(self):
        return self.fire_tick + FLIGHT_TICKS

    @property
    def retreat_tick(self):
        return self.fire_tick + FIRE_HOLD_TICKS

    @property
    def hidden_tick(self):
        return self.retreat_tick + RETREAT_TICKS

    @property
    def slow_until(self):
        return self.impact_tick + SLOW_TICKS

    def positions(self, tick):
        if (not self.tick <= tick < self.hidden_tick or
                (self.cancelled_at is not None and tick >= self.cancelled_at)):
            return ()
        if tick < self.tick + EMERGE_TICKS:
            p = _ease((tick-self.tick)/EMERGE_TICKS)
        elif tick >= self.retreat_tick:
            p = _ease((self.hidden_tick-tick)/RETREAT_TICKS)
        else:
            return self.perches
        bx,by = self.base
        return tuple((bx+(x-bx)*p,by+(y-by)*p) for x,y in self.perches)

    def charge(self, tick):
        if tick >= self.fire_tick or (self.cancelled_at is not None and tick >= self.cancelled_at):
            return 0.
        return _ease(max(0.,(tick-self.tick-EMERGE_TICKS)/CHARGE_TICKS))


def _perches(cave,base,ux,uy):
    bx,by = base
    result = []
    for side in range(-2,3):
        # Keep the staggered five-ant lineup, but aim each mouth down its
        # own spoke. This also keeps the animated droplet attached at launch.
        forward = 1.7 - .26*abs(side)
        px = bx+forward*ux-side*.92*uy
        py = by+forward*uy+side*.92*ux
        co,si = _FAN[side+2]
        dx,dy = ux*co-uy*si, uy*co+ux*si
        mouth = (px+.57*dx,py+.57*dy)
        if not cave.clear(bx,by,*mouth):
            return ()
        result.append(((px,py),mouth,dx,dy))
    return tuple(result)


def _landing(cave,mouth,dx,dy,reach):
    mx,my = mouth
    # Nearby rock truncates this spoke, never rotates it into another lane.
    # Test points on the tile grid so play and render use the same endpoint.
    distance = reach
    while distance >= 1.5:
        x = floor(mx+distance*dx)+.5
        y = floor(my+distance*dy)+.5
        if cave.open(x,y) and cave.clear(mx,my,x,y):
            return x,y
        distance -= .85
    return None


def _in_pool(cave,cell,land):
    x,y = cell[0]+.5,cell[1]+.5
    return ((x-land[0])**2+(y-land[1])**2 <= POOL_RADIUS**2 and
            cave.open(x,y) and cave.clear(*land,x,y))


def _pool_tiles(cave,lanes):
    cells = set()
    for mouth,land in lanes:
        # A collapse during flight can swallow a projectile's splash.
        if not cave.clear(*mouth,*land):
            continue
        x,y = floor(land[0]),floor(land[1])
        for a in range(x-_POOL_EXTENT,x+_POOL_EXTENT+1):
            for b in range(y-_POOL_EXTENT,y+_POOL_EXTENT+1):
                if _in_pool(cave,(a,b),land):
                    cells.add((a,b))
    return frozenset(cells)


def _select_venue(match, minimum):
    if len(match.leaders()) < 2:
        return None
    forts = Counter(f.owner for f in match.forts if not f.ruined)
    warriors = Counter(a.colony["id"] for a in match.ants if a.hp > 0 and not a.worker)
    cave = match.map
    best, result = None, None
    for site,fort in enumerate(match.forts):
        team = fort.owner
        if not fort.home or team is None or fort.ruined:
            continue
        ally = match._ally(team)
        bx,by = fort.center
        nearby = Counter((floor(a.x),floor(a.y),not a.worker) for a in match.ants
                         if a.hp > 0 and a.colony["id"] not in (team,ally) and
                         (a.x-bx)**2+(a.y-by)**2 < (max(RANGES)+POOL_RADIUS+3)**2)
        if sum(nearby.values()) < minimum:
            continue
        for ux,uy in _AIM:
            # Geometry work is more expensive than spotting a live front.
            front = [(x,y,armed,count) for (x,y,armed),count in nearby.items()
                     if -POOL_RADIUS < (x+.5-bx)*ux+(y+.5-by)*uy < max(RANGES)+POOL_RADIUS+3
                     and abs((y+.5-by)*ux-(x+.5-bx)*uy) < max(RANGES)*_FAN[-1][1]+POOL_RADIUS+3]
            if sum(row[3] for row in front) < minimum:
                continue
            bases = _perches(cave,fort.center,ux,uy)
            if not bases:
                continue
            for reach in RANGES:
                lanes = tuple((mouth,_landing(cave,mouth,dx,dy,reach))
                              for _,mouth,dx,dy in bases)
                if any(land is None for _,land in lanes):
                    continue
                ends = set(land for _,land in lanes)
                if len(ends) < 3:
                    continue
                total, armed = 0, 0
                for x,y,is_warrior,count in front:
                    if any(_in_pool(cave,(x,y),land) for land in ends):
                        total += count
                        armed += count*is_warrior
                if total < minimum:
                    continue
                # When traffic is equivalent, prefer an opener that
                # actually reaches across the cave rather than a clipped fan.
                (lx,ly),(rx,ry) = lanes[0][1],lanes[-1][1]
                spread = (rx-lx)**2+(ry-ly)**2
                rank = (armed,total,-forts[team],-warriors[team],spread,len(ends))
                if best is None or rank > best:
                    best = rank
                    result = AcidVolleyEvent(match.tick,team,site,fort.center,
                                             tuple(p for p,_,_,_ in bases),lanes)
    return result


def advance_acid_volley(match):
    """Run before movement. Firing and landing change no HP or terrain."""
    if match._acid_volley_opening is None:
        return
    event = match.acid_volley
    if event is None:
        if match.tick > LAST_TICK:
            match._acid_volley_opening = None
        elif match.tick >= match._acid_volley_opening and match.tick % CHECK_TICKS == 0:
            minimum = 4 if not match._acid_volley_force else 2
            if match._acid_volley_force and match.tick >= 26*FPS:
                minimum = 1
            match.acid_volley = _select_venue(match,minimum)
        return
    if event.fired_at is None:
        fort = match.forts[event.site]
        if fort.owner != event.team or fort.ruined:
            event.cancelled_at = match.tick
            match._acid_volley_opening = None
        elif match.tick == event.fire_tick:
            event.fired_at = match.tick
    elif match.tick == event.impact_tick:
        event.slow_tiles = _pool_tiles(match.map,event.lanes)
        match._acid_volley_opening = None
