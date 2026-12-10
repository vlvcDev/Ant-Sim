"""A temporary, single-file shortcut built by Ore Siege workers."""
from dataclasses import dataclass, field
from math import atan2, hypot, isfinite

from reel_timing import FPS
from reel_war_map import LEFT, RIGHT, TOP, BOTTOM

CREW_SIZE = 3
OPENING = 5 * FPS
LAST_POLL = 30 * FPS
WINDOW = 10 * FPS
ASSEMBLY = FPS
MIN_SAVING = 5


def cell_at(x, y):
    return int(x), int(y)


def center(cell):
    return cell[0] + .5, cell[1] + .5


def open_cell(world, cell):
    return world.open(*center(cell))


@dataclass(frozen=True)
class Gap:
    near: tuple[int, int]
    far: tuple[int, int]
    cells: tuple[tuple[int, int], ...]

    @property
    def center(self):
        return ((self.near[0]+self.far[0]+1)/2, (self.near[1]+self.far[1]+1)/2)

    @property
    def length(self):
        return len(self.cells)+1

    @property
    def direction(self):
        return atan2(self.far[1]-self.near[1], self.far[0]-self.near[0])

    @property
    def footprint(self):
        return frozenset((*self.cells, self.near, self.far))


@dataclass
class LivingBridge:
    gap: Gap
    team: int
    crew: tuple
    called_at: int
    old_distance: int
    new_distance: int
    opened_at: int | None = None
    closed_at: int | None = None
    entries: dict = field(default_factory=dict)
    worker_crossings: int = 0
    warrior_crossings: int = 0
    cargo_crossings: int = 0
    cargo_to_deliver: set = field(default_factory=set)
    bridged_deliveries: list = field(default_factory=list)
    used_by: set = field(default_factory=set)

    @property
    def active(self):
        return self.opened_at is not None and self.closed_at is None

    def track(self, ant, start, end):
        if not self.active or ant in self.crew or start == end:
            return
        inside = self.gap.cells
        if start in (self.gap.near, self.gap.far) and end in inside:
            self.entries[ant] = start
        elif start in inside and end not in inside:
            entry = self.entries.pop(ant, None)
            if entry is None or entry == end or end not in (self.gap.near, self.gap.far):
                return
            self.used_by.add(ant.colony["id"])
            if ant.worker:
                self.worker_crossings += 1
                if ant.cargo:
                    self.cargo_crossings += 1
                    self.cargo_to_deliver.add(ant)
            else:
                self.warrior_crossings += 1


def bridge_gaps(world, forts):
    """Look for narrow fissures, not wide solid barriers or fortified tiles."""
    for y in range(TOP+4, BOTTOM-3):
        for x in range(LEFT+4, RIGHT-3):
            a = x,y
            if not open_cell(world,a):
                continue
            for dx,dy in ((1,0),(0,1)):
                for n in (2,1):
                    wall = tuple((x+i*dx,y+i*dy) for i in range(1,n+1))
                    b = x+(n+1)*dx,y+(n+1)*dy
                    if not open_cell(world,b) or any(open_cell(world,p) for p in wall):
                        continue
                    if any(open_cell(world,(u+v*dy,w+v*dx))
                           for u,w in wall for v in (-1,1)):
                        continue
                    if any(hypot(u-f.center[0],v-f.center[1]) <= f.radius+1.5
                           for u,v in (a,b,*wall) for f in forts):
                        continue
                    yield Gap(a,b,wall)


def choose_bridge(match, gaps, forbidden=()):
    """A carrying route must save real distance and have workers nearby to build it."""
    world = match.map
    candidates = []
    for ant in match.ants:
        if not ant.worker or not ant.cargo:
            continue
        origin = cell_at(ant.x, ant.y)
        goal = match.forts[match._home(ant)].center
        team = ant.colony["id"]
        for gap in gaps:
            if gap.footprint.intersection(forbidden):
                continue
            for g in (gap, Gap(gap.far, gap.near, gap.cells[::-1])):
                if (hypot(origin[0]-g.near[0], origin[1]-g.near[1]) > 4
                        or hypot(goal[0]-g.far[0], goal[1]-g.far[1]) > 14):
                    continue
                crew = sorted((u for u in match.ants if u.worker and not u.cargo
                               and u.colony["id"] == team
                               and hypot(u.x-center(g.near)[0],u.y-center(g.near)[1]) <= 4.1),
                              key=lambda u: hypot(u.x-center(g.near)[0],u.y-center(g.near)[1]))
                if len(crew) < CREW_SIZE or any(not open_cell(world,p) for p in (g.near,g.far)):
                    continue
                old = world.path_length(origin,goal)
                access = world.path_length(origin,g.near)
                via = access + g.length + world.path_length(g.far,goal)
                detour = world.path_length(g.near,g.far)
                if (not isfinite(old) or not isfinite(detour) or detour < g.length+6
                        or access > 5 or old-via < MIN_SAVING):
                    continue
                crew = [u for u in crew if world.path_length(cell_at(u.x,u.y),g.near) <= 5]
                if len(crew) < CREW_SIZE:
                    continue
                score = old-via - .65*access + .4*len(g.cells)
                candidates.append((score,LivingBridge(g,team,tuple(crew[:CREW_SIZE]),match.tick,old,via)))
    return max(candidates,key=lambda item:item[0])[1] if candidates else None


def bridge_step(match):
    event = match.living_bridge
    if event is None:
        if OPENING <= match.tick <= LAST_POLL and match.tick % FPS == 0:
            fall = match.cave_in
            match.living_bridge = choose_bridge(match, match.bridge_gaps, fall.cells if fall else ())
        return
    if event.closed_at is not None:
        return

    g, world = event.gap, match.map
    alive = all(a in match.ants and a.colony["id"] == event.team for a in event.crew)
    if not event.active:
        if not alive or match.tick >= event.called_at+2*FPS:
            event.closed_at = match.tick
        elif match.tick >= event.called_at+ASSEMBLY and all(
                hypot(a.x-center(g.near)[0],a.y-center(g.near)[1]) <= 1.15 for a in event.crew):
            world.open_tunnel(g.cells)
            event.opened_at = match.tick
            start, end = center(g.near), center(g.far)
            for k,a in enumerate(event.crew):
                f = (.55+len(g.cells)*(k+.5)/CREW_SIZE)/g.length
                a.x, a.y = tuple(s+(e-s)*f for s,e in zip(start,end))
                a.angle = g.direction
                a.recoil_x = a.recoil_y = 0.
            match.targets.clear()
            match._choose_targets()
        return

    if not alive or match.tick >= event.opened_at+WINDOW:
        banks = (g.near,g.far)
        for ant in match.ants:
            if cell_at(ant.x,ant.y) in g.cells:
                p = min(banks,key=lambda mouth: hypot(ant.x-center(mouth)[0],
                                                      ant.y-center(mouth)[1]))
                ant.x, ant.y = center(p)
                ant.recoil_x = ant.recoil_y = 0.
        world.close_tunnel(g.cells)
        for x,y in g.cells:
            for grid in match.maps:
                grid[y,x] = 0
        event.closed_at = match.tick
        event.entries.clear()
        match.targets.clear()
        match._choose_targets()
