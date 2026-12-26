"""One-off, colony-owned Bullet Ant event for the Ore Siege reel."""

from collections import Counter
from dataclasses import dataclass
from math import cos, pi, sin
from random import Random

from reel_timing import FPS
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

EMERGE_TICKS = 24
CHARGE_TICKS = 48
BEAM_FLASH_TICKS = 18
RETREAT_TICKS = 30
HALF_WIDTH = 2.5
PERCH_DISTANCE = 2.2
MUZZLE_DISTANCE = 1.0
FIRST_TICK = 18 * FPS
LAST_TICK = 38 * FPS
CHECK_TICKS = FPS // 2
EVENT_CHANCE = .25
_AIM = tuple((cos(i*pi/48), sin(i*pi/48)) for i in range(96))


def opening_tick(seed, enabled, force=False):
    """A private draw never changes the match's world, combat, or economy RNG."""
    if not enabled and not force:
        return None
    roll = Random(f"ant-arena/ore-siege/bullet-ant/v1/{seed}")
    if force:
        return FIRST_TICK
    if roll.random() >= EVENT_CHANCE:
        return None
    return FIRST_TICK + roll.randrange(0, 8*FPS, CHECK_TICKS)


def _ease(progress):
    return progress*progress*(3-2*progress)


@dataclass
class BulletAntEvent:
    tick: int
    team: int
    site: int
    base: tuple[float, float]
    perch: tuple[float, float]
    origin: tuple[float, float]
    end: tuple[float, float]
    half_width: float = HALF_WIDTH
    fired_at: int | None = None
    cancelled_at: int | None = None
    losses: tuple[tuple[float, float, int, bool], ...] = ()

    target_team: int | None = None

    @property
    def fire_tick(self):
        return self.tick+EMERGE_TICKS+CHARGE_TICKS

    @property
    def retreat_tick(self):
        return self.fire_tick+BEAM_FLASH_TICKS

    @property
    def hidden_tick(self):
        return self.retreat_tick+RETREAT_TICKS

    def position(self, tick):
        if (tick < self.tick or tick >= self.hidden_tick or
                (self.cancelled_at is not None and tick >= self.cancelled_at)):
            return None
        if tick < self.tick+EMERGE_TICKS:
            progress = (tick-self.tick)/EMERGE_TICKS
        elif tick >= self.retreat_tick:
            progress = (self.hidden_tick-tick)/RETREAT_TICKS
        else:
            progress = 1.
        amount = _ease(progress)
        return tuple(a+(b-a)*amount for a,b in zip(self.base,self.perch))

    def charge(self, tick):
        if (self.cancelled_at is not None and tick >= self.cancelled_at) or tick >= self.fire_tick:
            return 0.
        return _ease(max(0., (tick-self.tick-EMERGE_TICKS)/CHARGE_TICKS))


def _length_to_edge(x, y, dx, dy):
    # End on the arena edge, not the HUD or outside the cave. The arcade beam
    # crosses the entire field along this line; only floor gets marked in art.
    limits = []
    if abs(dx) > 1e-10:
        limits.append(((RIGHT+1 if dx > 0 else LEFT)-x)/dx)
    if abs(dy) > 1e-10:
        limits.append(((BOTTOM+1 if dy > 0 else TOP)-y)/dy)
    return min(limits)


def _in_beam(x, y, origin, dx, dy, length, half_width):
    ox, oy = x-origin[0], y-origin[1]
    along = ox*dx+oy*dy
    across = ox*dy-oy*dx
    # Include both boundaries; allow for normalizing an angled line.
    return -1e-9 <= along <= length+1e-9 and abs(across) <= half_width+1e-9


def _select_venue(match, minimum):
    live = match.leaders()
    if len(live) < 2:
        return None
    positions = tuple((a.x, a.y, a.colony["id"], a.worker) for a in match.ants)
    population = Counter(team for _,_,team,_ in positions)
    largest = max(population[team] for team in live)
    leaders = {team for team in live if population[team] == largest}
    fort_counts = Counter(fort.owner for fort in match.forts)
    warriors = Counter(team for _,_,team,worker in positions if not worker)
    best, choice = None, None
    for site, fort in enumerate(match.forts):
        team = fort.owner
        if not fort.home or team is None or fort.ruined:
            continue
        ally = match._ally(team)
        eligible = leaders - {team, ally}
        if not eligible:
            continue
        targets = tuple((x,y,owner,worker) for x,y,owner,worker in positions
                        if owner != team and owner != ally)
        if len(targets) < minimum:
            continue
        bx, by = fort.center
        for dx, dy in _AIM:
            perch = (bx+dx*PERCH_DISTANCE, by+dy*PERCH_DISTANCE)
            origin = (perch[0]+dx*MUZZLE_DISTANCE, perch[1]+dy*MUZZLE_DISTANCE)
            if not match.map.clear(bx, by, *origin):
                continue
            length = _length_to_edge(*origin, dx, dy)
            if length < 14:
                continue
            enemies = tuple((owner,worker) for x,y,owner,worker in targets
                            if _in_beam(x,y,origin,dx,dy,length,HALF_WIDTH))
            if len(enemies) < minimum:
                continue
            # The largest colony is the target, even when a smaller colony
            # offers a denser group. Other hostile ants can still be hit.
            leader_hits = Counter(owner for owner,_ in enemies if owner in eligible)
            if not leader_hits:
                continue
            target = max(leader_hits, key=lambda owner: (leader_hits[owner], -owner))
            # Keep the underdog preference for the firing colony.
            rank = (-fort_counts[team], -warriors[team], leader_hits[target],
                    sum(not worker for _,worker in enemies), len(enemies), length)
            if best is None or rank > best:
                end = (origin[0]+dx*length, origin[1]+dy*length)
                best, choice = rank, BulletAntEvent(match.tick,team,site,fort.center,
                                                     perch,origin,end,target_team=target)
    return choice


def _fire(match, event):
    vx, vy = event.end[0]-event.origin[0], event.end[1]-event.origin[1]
    length = (vx*vx+vy*vy)**.5
    dx, dy = vx/length, vy/length
    ally = match._ally(event.team)
    survivors, losses = [], []
    for ant in match.ants:
        team = ant.colony["id"]
        if (team == event.team or team == ally or
                not _in_beam(ant.x,ant.y,event.origin,dx,dy,length,event.half_width)):
            survivors.append(ant)
            continue
        damage = ant.hp
        ant.hp = 0
        ant.hit_at = match.tick
        match.note_external_damage(ant,damage,(dx,dy))
        match.last_loss[team] = match.tick
        match.noncombat_defeats.append((match.tick,ant.x,ant.y,team))
        losses.append((ant.x,ant.y,team,bool(ant.worker)))
    if losses:
        match.ants[:] = survivors
    event.losses = tuple(losses)
    event.fired_at = match.tick


def advance_bullet_ant(match):
    """Run before per-tick movement: victims reflect the same state as impact FX."""
    event = match.bullet_ant
    if event is None:
        if match.tick > LAST_TICK:
            match._bullet_ant_opening = None
        elif match.tick >= match._bullet_ant_opening and match.tick % CHECK_TICKS == 0:
            # Preview only lowers the qualification bar; it cannot fabricate
            # targets, deaths, open ground, or a past event.
            minimum = 3 if match._bullet_ant_force else 6
            if match.tick >= 30*FPS and match._bullet_ant_force:
                minimum = 1
            match.bullet_ant = _select_venue(match,minimum)
        return

    fort = match.forts[event.site]
    if fort.owner != event.team or fort.ruined:
        event.cancelled_at = match.tick
        match._bullet_ant_opening = None
        return
    if match.tick == event.fire_tick:
        _fire(match,event)
        # Retreat timing is a function of the shot. Keep the event and its
        # geometry for the renderer, but never let it spawn or fire again.
        match._bullet_ant_opening = None
