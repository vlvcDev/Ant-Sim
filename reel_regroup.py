"""Ore Siege experiment: break off a losing local fight, regroup, return."""

from collections import deque
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin

from reel_timing import FPS

RANGE = 4.2
LOSS_WINDOW = 2*FPS
LIMIT = 3*FPS
COOLDOWN = 8*FPS
MAX_FORT_PATH = 9
MIN_REST = 12
REST_LIMIT = 24
CHECKS = (3*FPS,6*FPS)


@dataclass
class Rally:
    tick: int
    team: int
    fort: int
    contact: tuple[float,float]
    squad: tuple
    enemy: int
    starting_births: int
    arrived: dict = field(default_factory=dict)
    released: dict = field(default_factory=dict)
    survived: dict = field(default_factory=dict)
    departures: int | None = None


class Regroup:
    def __init__(self, enabled):
        self.enabled = enabled
        self.losses = [deque() for _ in range(4)]
        self.fresh = set()
        self.next_try = [0]*4
        self.orders = {}
        self.events = []

    def note_loss(self, race, victim):
        if not self.eligible(race,victim):
            return
        team = victim.colony["id"]
        if race.tick < self.next_try[team]:
            return
        self.losses[team].append((race.tick,victim.x,victim.y))
        self.fresh.add(team)

    @staticmethod
    def eligible(race,ant):
        return (not ant.worker and not ant.hero_until and not ant.guard
                and ant.garrison is None and not (0 < ant.surge_until and race.tick <= ant.surge_until)
                and ant not in race.hero_fear_routes)

    def _muster(self,race,team):
        now = race.tick
        losses = self.losses[team]
        while losses and now-losses[0][0] > LOSS_WINDOW:
            losses.popleft()
        if len(losses) < 2:
            return
        _,x,y = losses[-1]
        if not any(hypot(x-xx,y-yy) <= RANGE and race.map.clear(x,y,xx,yy)
                   for _,xx,yy in list(losses)[:-1]):
            return

        # Use local surviving troops, not the whole colony's army. Walls block
        # the trigger; the order cannot pull a fort's own guards off their post.
        ally = race._ally(team)
        nearby = [a for a in race.ants if not a.worker and hypot(x-a.x,y-a.y) <= RANGE
                  and race.map.clear(x,y,a.x,a.y)]
        squad = tuple(a for a in nearby if a.colony["id"] == team
                      and a not in self.orders and self.eligible(race,a))
        foes = sum(a.colony["id"] not in (team,ally) for a in nearby)
        allies = sum(a.colony["id"] in (team,ally) for a in nearby)
        if not 2 <= len(squad) <= 7 or foes < 2*allies:
            return
        candidates = []
        for site,fort in enumerate(race.forts):
            if fort.owner != team or fort.ruined or fort.siege.owner is not None:
                continue
            if hypot(x-fort.center[0],y-fort.center[1]) <= fort.radius+1.:
                continue
            if any(not a.worker and a.colony["id"] not in (team,ally)
                   and hypot(a.x-fort.center[0],a.y-fort.center[1]) <= fort.radius+.65
                   for a in race.ants):
                continue
            distance = max(race.map.path_length((int(a.x),int(a.y)),fort.center) for a in squad)
            if distance <= MAX_FORT_PATH:
                candidates.append((distance,site))
        if not candidates:
            return
        _,site = min(candidates)
        order = Rally(now,team,site,(x,y),squad,foes,race.ore_delivered[team])
        self.events.append(order)
        self.next_try[team] = now+COOLDOWN
        losses.clear()
        if self.enabled:
            self.orders.update((ant,order) for ant in squad)

    def observe(self,race):
        now = race.tick
        if self.orders or any(now-order.tick in CHECKS for order in self.events):
            alive = set(race.ants)
            for ant,order in tuple(self.orders.items()):
                fort = race.forts[order.fort]
                if ant not in alive or ant.colony["id"] != order.team:
                    del self.orders[ant]
                    continue
                if (fort.owner != order.team or fort.ruined or fort.siege.owner is not None
                        or not self.eligible(race,ant)):
                    order.released[ant] = "interrupted"
                elif now >= order.tick+LIMIT:
                    order.released[ant] = "deadline"
                elif ant in order.arrived:
                    rest = now-order.arrived[ant]
                    reinforced = race.ore_delivered[order.team] > order.starting_births
                    if rest >= MIN_REST and reinforced:
                        order.released[ant] = "reinforced"
                    elif rest >= REST_LIMIT:
                        order.released[ant] = "rested"
                if ant in order.released:
                    del self.orders[ant]
            for order in self.events:
                age = now-order.tick
                if age in CHECKS:
                    order.survived[age] = sum(a in alive and a.colony["id"]==order.team
                                              for a in order.squad)
                    if age == CHECKS[-1]:
                        fort = race.forts[order.fort]
                        order.departures = sum(a in alive and a in order.arrived
                                               and hypot(a.x-fort.center[0],a.y-fort.center[1])>fort.radius+1.5
                                               for a in order.squad)
        if not race.finished:
            for team in sorted(self.fresh):
                if now >= self.next_try[team]:
                    self._muster(race,team)
        self.fresh.clear()

    def move(self,race,ant,x,y):
        order = self.orders[ant]
        fort = race.forts[order.fort]
        cx,cy = fort.center
        member = order.squad.index(ant)
        angle = member*2*pi/len(order.squad)
        px,py = cx+.60*cos(angle),cy+.60*sin(angle)
        if hypot(x-cx,y-cy) <= min(2.,fort.radius-.6):
            order.arrived.setdefault(ant,race.tick)
        tx,ty = race.map.waypoint(x,y,px,py)
        dx,dy = tx-x,ty-y
        scale = ant.speed/max(.55,hypot(dx,dy))
        point = race.map.slide(x,y,x+dx*scale+ant.recoil_x,y+dy*scale+ant.recoil_y)
        if point != (x,y):
            ant.angle = atan2(point[1]-y,point[0]-x)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return point

    def in_transit(self):
        return {ant for ant,order in self.orders.items() if ant not in order.arrived}
