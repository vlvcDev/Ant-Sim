"""One-shot Fire Ant Trio defense for the Ore Siege game."""

from collections import Counter
from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin
from random import Random

from reel_timing import FPS

FIRST_TICK = 16 * FPS
LAST_TICK = 44 * FPS
CHECK_TICKS = FPS // 2
EMERGE_TICKS = 24
CHARGE_TICKS = 45
FLAME_TICKS = 21
RETREAT_TICKS = 29
EVENT_CHANCE = .25
DAMAGE = 6
REACH = 25.
MOUTH_HALF_WIDTH = .45
HALF_WIDTH = 2.45
_AIM = tuple(i * pi / 24. for i in range(48))


def fire_trio_enabled(enabled=None, *, hybrid=True, other_species=False, force=False):
    """Regular Ore Siege rolls for Fire Trio, except for explicit species showcases."""
    if enabled is None:
        enabled=hybrid and not other_species
    return bool(enabled or force)


def opening_tick(seed, enabled, force=False):
    """A private roll does not perturb the existing game RNG streams."""
    if not enabled and not force:
        return None
    if force:
        return FIRST_TICK
    roll = Random(f"ant-arena/ore-siege/fire-trio/v1/{seed}")
    if roll.random() >= EVENT_CHANCE:
        return None
    return FIRST_TICK + roll.randrange(3*FPS, 9*FPS, CHECK_TICKS)


def _ease(t):
    return t*t*(3.-2.*t)


@dataclass(frozen=True)
class BurnImpact:
    x: float
    y: float
    team: int
    worker: bool
    hero: bool
    angle: float
    direction: tuple[float, float]
    fatal: bool


@dataclass
class FireTrioEvent:
    tick: int
    team: int
    site: int
    base: tuple[float, float]
    perches: tuple[tuple[float, float], ...]
    lanes: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    half_width: float = HALF_WIDTH
    mouth_half_width: float = MOUTH_HALF_WIDTH
    fired_at: int | None = None
    cancelled_at: int | None = None
    affected: int = 0
    losses: tuple[tuple[float, float, int, bool], ...] = ()
    burns: tuple[BurnImpact, ...] = ()

    @property
    def fire_tick(self):
        return self.tick + EMERGE_TICKS + CHARGE_TICKS

    @property
    def retreat_tick(self):
        return self.fire_tick + FLAME_TICKS

    @property
    def hidden_tick(self):
        return self.retreat_tick + RETREAT_TICKS

    def positions(self, tick):
        if (not self.tick <= tick < self.hidden_tick or
                (self.cancelled_at is not None and tick >= self.cancelled_at)):
            return ()
        if tick < self.tick + EMERGE_TICKS:
            progress = (tick-self.tick) / EMERGE_TICKS
        elif tick >= self.retreat_tick:
            progress = (self.hidden_tick-tick) / RETREAT_TICKS
        else:
            progress = 1.
        p = _ease(progress)
        bx, by = self.base
        return tuple((bx+(x-bx)*p, by+(y-by)*p) for x,y in self.perches)

    def charge(self, tick):
        if (self.cancelled_at is not None and tick >= self.cancelled_at) or tick >= self.fire_tick:
            return 0.
        return _ease(max(0., (tick-self.tick-EMERGE_TICKS)/CHARGE_TICKS))


def _lane_vector(lane):
    (ox,oy),(ex,ey) = lane
    length = hypot(ex-ox,ey-oy)
    return ox,oy,(ex-ox)/length,(ey-oy)/length,length


def _contains(x, y, geometry, half_width, mouth_half_width):
    ox,oy,dx,dy,length = geometry
    px,py = x-ox,y-oy
    along = px*dx+py*dy
    across = abs(py*dx-px*dy)
    return (-1e-9 <= along <= length+1e-9 and
            across <= mouth_half_width+(half_width-mouth_half_width)*along/length+1e-9)


def fan_contains(x, y, lane, half_width=HALF_WIDTH, mouth_half_width=MOUTH_HALF_WIDTH):
    """Shared trapezoid for the visual fan and instantaneous game effect."""
    return _contains(x,y,_lane_vector(lane),half_width,mouth_half_width)


def fan_ground(cave, x, y, lane, half_width=HALF_WIDTH, mouth_half_width=MOUTH_HALF_WIDTH):
    """Fire cannot wrap around walls. Floor marks can use the same test."""
    return fan_contains(x,y,lane,half_width,mouth_half_width) and cave.clear(*lane[0],x,y)


def _formation(cave, base, angle):
    bx,by = base
    ux,uy = cos(angle),sin(angle)
    perches,lanes = [],[]
    # Hold three fixed positions. Outer ants fan away from the center
    # just enough to widen the far end without opening holes between lanes.
    for side in (-1,0,1):
        dx,dy = cos(angle + side*.125),sin(angle + side*.125)
        lead = 2.05 - .42*abs(side)
        x = bx+lead*ux-side*1.55*uy
        y = by+lead*uy+side*1.55*ux
        origin = (x+dx*.7,y+dy*.7)
        if not cave.clear(bx,by,*origin) or not cave.clear(*origin,origin[0]+dx*2.,origin[1]+dy*2.):
            return None
        perches.append((x,y))
        lanes.append((origin,(origin[0]+REACH*dx,origin[1]+REACH*dy)))
    return tuple(perches),tuple(lanes)


def _covering_lane(cave, x, y, lanes, half_width, mouth_half_width):
    for lane in lanes:
        if _contains(x,y,lane,half_width,mouth_half_width) and cave.clear(lane[0],lane[1],x,y):
            return lane
    return None


def _select_venue(match, minimum):
    if len(match.leaders()) < 2:
        return None
    best, result = None, None
    fort_counts = Counter(fort.owner for fort in match.forts if not fort.ruined)
    troops = Counter(a.colony["id"] for a in match.ants if a.hp > 0 and not a.worker)
    for site, fort in enumerate(match.forts):
        team = fort.owner
        if not fort.home or team is None or fort.ruined:
            continue
        bx,by = fort.center
        ally = match._ally(team)
        nearby = tuple(a for a in match.ants
                       if a.hp > 0 and a.colony["id"] not in (team,ally)
                       and (a.x-bx)**2+(a.y-by)**2 <= (REACH+4.)**2)
        if len(nearby) < minimum:
            continue
        for angle in _AIM:
            formation = _formation(match.map,fort.center,angle)
            if formation is None:
                continue
            perches,lanes = formation
            geometry = tuple(map(_lane_vector,lanes))
            caught = tuple(a for a in nearby if _covering_lane(
                match.map,a.x,a.y,geometry,HALF_WIDTH,MOUTH_HALF_WIDTH) is not None)
            if len(caught) < minimum:
                continue
            # Prefer a meaningful defense, then a side with fewer forts
            # and warriors. Position/aim stay locked through the charge.
            rank = (sum(not a.worker for a in caught),len(caught),-fort_counts[team],-troops[team])
            if best is None or rank > best:
                best,result = rank,FireTrioEvent(match.tick,team,site,fort.center,perches,lanes)
    return result


def _fire(match, event):
    geometry = tuple(map(_lane_vector,event.lanes))
    ally = match._ally(event.team)
    survivors,losses,burns = [],[],[]
    for ant in match.ants:
        team = ant.colony["id"]
        lane = (_covering_lane(match.map,ant.x,ant.y,geometry,
                               event.half_width,event.mouth_half_width)
                if ant.hp > 0 and team not in (event.team,ally) else None)
        if lane is None:
            survivors.append(ant)
            continue
        damage = min(ant.hp,DAMAGE)
        ant.hp -= damage
        ant.hit_at = match.tick
        match.note_external_damage(ant,damage,(lane[2],lane[3]))
        event.affected += 1
        burns.append(BurnImpact(ant.x,ant.y,team,bool(ant.worker),bool(getattr(ant,"is_hero",False)),
                                getattr(ant,"angle",atan2(lane[3],lane[2])),
                                (lane[2],lane[3]),ant.hp<=0))
        if ant.hp > 0:
            survivors.append(ant)
        else:
            match.last_loss[team] = match.tick
            match.noncombat_defeats.append((match.tick,ant.x,ant.y,team))
            losses.append((ant.x,ant.y,team,bool(ant.worker)))
    if losses:
        match.ants[:] = survivors
    event.losses = tuple(losses)
    event.burns = tuple(burns)
    event.fired_at = match.tick


def advance_fire_trio(match):
    """Check for a formation, or discharge it once using the pre-move state."""
    if match._fire_trio_opening is None:
        return
    event = match.fire_trio
    if event is None:
        if match.tick > LAST_TICK:
            match._fire_trio_opening = None
        elif match.tick >= match._fire_trio_opening and match.tick % CHECK_TICKS == 0:
            minimum = 4
            if match._fire_trio_force:
                minimum = 1 if match.tick >= 26*FPS else 2
            match.fire_trio = _select_venue(match,minimum)
        return
    fort = match.forts[event.site]
    if fort.owner != event.team or fort.ruined:
        event.cancelled_at = match.tick
        match._fire_trio_opening = None
    elif match.tick == event.fire_tick:
        _fire(match,event)
        match._fire_trio_opening = None
