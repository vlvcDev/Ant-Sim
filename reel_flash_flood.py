"""A fast spill from a placed Ore Siege pond, dangerous in the main current."""

from collections import Counter
from dataclasses import dataclass, field
from math import hypot
from functools import cached_property
from random import Random

from reel_timing import FPS
from reel_flood_tumble import Tumble
from reel_flood_deaths import WallCrush, wall_contact, sinking_snapshot

CARDINAL = ((1, 0), (0, 1), (-1, 0), (0, -1))
FLOOD_ROLL_CHANCE = .30
OPENING_TRAFFIC_SECONDS = 18
MIN_TICK = OPENING_TRAFFIC_SECONDS * FPS + 1
LAST_TICK = 57 * FPS
POLL_TICKS = FPS // 2
WARNING = 26
FRONT_TICKS = 4  # Per-layer time budget only; fluid depth determines arrival.
HOLD = 52
DRAIN = 57
PUSH_TICKS = 22
SUBMERSION_DAMAGE = {1:3, 2:2, 5:3, 9:4, 14:4, 19:4}
MIN_FOOTPRINT = 100
MAX_FOOTPRINT = 240
MAX_REACH = 24


def flood_roll(seed):
    """An independent seed roll; geometry and a fight can still veto it."""
    return Random(f"ant-arena/ore-siege/flash-flood/v1/{seed}").random() < FLOOD_ROLL_CHANCE


def cell(x, y):
    return int(x), int(y)


@dataclass(frozen=True)
class Spillway:
    source: tuple[int, int]
    flow: tuple[int, int]
    layers: tuple[tuple[tuple[int, int], ...], ...]

    @cached_property
    def cells(self):
        return frozenset(tile for layer in self.layers for tile in layer)

    @cached_property
    def center(self):
        xs, ys = zip(self.source, *self.cells)
        return (min(xs)+max(xs)+1)/2, (min(ys)+max(ys)+1)/2


@dataclass
class FlashFlood:
    lane: Spillway
    warned_at: int
    arrivals: dict = field(init=False)
    current: dict = field(init=False)
    carried: dict = field(default_factory=dict)
    submerged: dict = field(default_factory=dict)
    tumbles: dict = field(default_factory=dict,repr=False,compare=False)
    drowned: list = field(default_factory=list)
    sinking: list = field(default_factory=list,repr=False)
    crushed: list = field(default_factory=list)
    deep: frozenset = field(init=False)
    displacement: dict = field(default_factory=dict)
    crossed: dict = field(default_factory=dict)
    burst_at: int | None = None
    elevation: object = field(default=None,repr=False,compare=False)
    fluid: object = field(default=None,init=False,repr=False,compare=False)
    hold_ticks = HOLD
    drain_ticks = DRAIN

    def __post_init__(self):
        self.arrivals = {p: d for d, row in enumerate(self.lane.layers) for p in row}
        self.current = {}
        self.deep = frozenset((x,y) for x,y in self.arrivals
                              if sum((x+dx,y+dy) in self.arrivals for dx,dy in CARDINAL) >= 3)
        dx,dy = self.lane.flow
        previous = {self.lane.source}
        for row in self.lane.layers:
            for x,y in row:
                parents = [(u,v) for u,v in CARDINAL if (x-u,y-v) in previous]
                self.current[x,y] = max(parents,key=lambda p:p[0]*dx+p[1]*dy,default=(dx,dy))
            previous = set(row)

    def prune_carried(self, ants, tick=None):
        """Combat, cave-ins and elimination can remove a carried ant outside flood_step."""
        if self.carried or self.submerged or self.tumbles:
            live = set(ants)
            for ant in self.carried.keys() - live:
                del self.carried[ant]
            for ant in self.submerged.keys() - live:
                del self.submerged[ant]
            for ant,state in tuple(self.tumbles.items()):
                if ant not in live or (tick is not None and state.expired(tick)):
                    del self.tumbles[ant]

    @property
    def crest(self):
        return (len(self.lane.layers)-1)*FRONT_TICKS

    @property
    def duration(self):
        return WARNING + self.crest + HOLD + DRAIN


def spillways(world, ponds):
    """Fan out across connected cave floor from a single pond outlet."""
    wet = frozenset(p for pond in ponds for p in pond.cells)
    dry = set()
    # Cache the geometry once per match; many neighboring pond outlets overlap.
    for x,y in wet:
        for dx,dy in CARDINAL:
            p = x+dx,y+dy
            if p not in wet and world.open(p[0]+.5,p[1]+.5):
                dry.add(p)
    for x,y in sorted(wet):
        for dx,dy in CARDINAL:
            mouth = x+dx,y+dy
            if mouth not in dry:
                continue
            seen,front = set(),(mouth,)
            layers = []
            for _ in range(MAX_REACH):
                if not front:
                    break
                front = front[:MAX_FOOTPRINT-len(seen)]
                layers.append(front)
                seen.update(front)
                if len(seen) >= MAX_FOOTPRINT:
                    break
                following = set()
                for u,v in front:
                    for du,dv in CARDINAL:
                        p = u+du,v+dv
                        along = (p[0]-x)*dx+(p[1]-y)*dy
                        side = abs(-(p[0]-x)*dy+(p[1]-y)*dx)
                        if (1 <= along <= 22 and side <= min(10,3+along//2)
                                and p not in seen and p not in wet and world.open(p[0]+.5,p[1]+.5)):
                            following.add(p)
                front = tuple(sorted(following,key=lambda p:(abs(-(p[0]-x)*dy+(p[1]-y)*dx),p)))
            if len(seen) >= MIN_FOOTPRINT:
                yield Spillway((x,y),(dx,dy),tuple(layers))


def choose_spill(match):
    at = Counter()
    warriors = Counter()
    for ant in match.ants:
        point = cell(ant.x,ant.y), ant.colony["id"]
        at[point] += 1
        if not ant.worker:
            warriors[point] += 1
    collapse = match.cave_in
    forbidden = set(collapse.cells) if collapse and collapse.fell_at is None else set()
    best = None
    best_score = -1
    teams = match.leaders()
    for lane in match._spillways:
        cells = lane.cells
        if forbidden & cells or any(not match.map.open(x+.5,y+.5) for x,y in cells):
            continue
        count = [sum(at[p,team] for p in cells) for team in teams]
        fighters = [sum(warriors[p,team] for p in cells) for team in teams]
        if sum(count) < 6 or sum(v > 0 for v in fighters) < 2:
            continue
        # Prefer fights to a column of ants from just one team.
        score = min(sum(count),28) + 2.1*min(sum(fighters),18)
        score += 4*min(sum(fighters)-max(fighters),7) + .16*len(cells)
        if score > best_score:
            best, best_score = lane, score
    return best


def dangerous_water(depth, speed):
    """Submersion risk follows actual water depth and current, not route shape."""
    return depth>=.26 or (depth>=.18 and speed>=.055)


def flood_step(match):
    event = match.flash_flood
    if event is None:
        if MIN_TICK <= match.tick <= LAST_TICK and match.tick % POLL_TICKS == 0:
            lane = choose_spill(match)
            if lane is not None:
                match.flash_flood = FlashFlood(lane,match.tick,elevation=getattr(match.map,"floor_elevation",None))
        return
    age = match.tick-event.warned_at-WARNING
    if age<0:return
    if match.tick-event.warned_at>=event.duration:
        for ant in event.carried:
            tumble=event.tumbles.get(ant)
            if tumble is not None:tumble.release_at(match.tick)
        event.carried.clear()
        event.submerged.clear()
        return
    if event.burst_at is None:
        event.burst_at = match.tick
    from reel_flood_fluid import flow_for
    flow=flow_for(event,age,lambda x,y:match.map.open(x+.5,y+.5))
    bx,by = event.lane.source
    dead = set()
    for ant in match.ants:
        point = cell(ant.x,ant.y)
        front = event.fluid.arrival_at(point,flow) if point in event.arrivals else None
        present=front is not None and event.fluid.water_at(point,flow)
        if (present and 0 <= age-front <= 8
                and ant not in event.crossed):
            dx,dy = event.current[point]
            sx,sy = -dy,dx
            lateral = (ant.x-bx-.5)*sx+(ant.y-by-.5)*sy
            turn = 1 if lateral >= 0 else -1
            event.crossed[ant] = (ant.colony["id"], not ant.worker)
            event.carried[ant] = (PUSH_TICKS, turn, dx, dy)
            event.tumbles[ant]=Tumble.catch(ant,match.tick,turn)
        motion = event.carried.get(ant)
        if motion is None:
            continue
        left,turn,dx,dy = motion
        if not present or not match.map.open(ant.x, ant.y):
            # Once washed onto a bank the ant can move under its own power.
            event.carried.pop(ant, None)
            event.submerged.pop(ant, None)
            tumble=event.tumbles.get(ant)
            if tumble is not None:tumble.release_at(match.tick)
            continue
        j,i=point[1]-event.fluid.top,point[0]-event.fluid.left
        depth=float(flow.depth[j,i])
        current=hypot(float(flow.u[j,i]),float(flow.v[j,i]))
        if dangerous_water(depth,current):
            exposure = event.submerged.get(ant, 0)+1
            event.submerged[ant] = exposure
            damage = SUBMERSION_DAMAGE.get(exposure, 0)
            # A high head or fast arrival can overcome a normal soldier on
            # contact; only briefly swept / shallow units get a chance out.
            if exposure==1 and (depth>=.48 or current>=.17):
                damage=4
            if damage:
                ant.hp -= damage
                ant.hit_at = match.tick
                match.note_external_damage(ant, damage, event.fluid.direction(point,flow,event.current[point]))
                if ant.hp <= 0:
                    team = ant.colony["id"]
                    loss = (match.tick, ant.x, ant.y, team)
                    event.drowned.append(loss)
                    event.sinking.append(sinking_snapshot(
                        ant,event.tumbles.get(ant),match.tick,
                        event.fluid.direction(point,flow,event.current[point])))
                    match.noncombat_defeats.append(loss)
                    match.last_loss[team] = match.tick
                    dead.add(ant)
                    event.carried.pop(ant, None)
                    event.submerged.pop(ant, None)
                    event.tumbles.pop(ant,None)
                    continue
        # Shallow patches pause exposure; leaving the flood clears it.
        # Follow the current as it bends, including at the edges of the lane.
        # slide() still prevents movement through rock.
        dx,dy = event.fluid.direction(point,flow,event.current[point])
        sx,sy = -dy,dx
        strength=event.fluid.carry_strength(point,flow)
        speed = (.19 + .52*left/PUSH_TICKS)*strength
        x,y = ant.x,ant.y
        tx,ty=x+speed*(dx+.18*turn*sx),y+speed*(dy+.18*turn*sy)
        xx,yy = match.map.slide(x,y,tx,ty)
        collision=wall_contact(match.map,x,y,tx,ty,xx,yy)
        if collision is not None:
            (cx,cy),normal,rock=collision
            # A substantial rush straight into a solid bank is lethal.
            # Gentle glancing movement is still handled by ordinary slide.
            team=ant.colony["id"]
            event.crushed.append(WallCrush(match.tick,cx,cy,team,normal,rock))
            damage=ant.hp
            ant.x,ant.y=cx-.03*normal[0],cy-.03*normal[1]
            ant.hp=0
            ant.hit_at=match.tick
            match.note_external_damage(ant,damage,normal)
            match.noncombat_defeats.append((match.tick,ant.x,ant.y,team))
            match.last_loss[team]=match.tick
            dead.add(ant)
            event.carried.pop(ant,None)
            event.submerged.pop(ant,None)
            event.tumbles.pop(ant,None)
            continue
        ant.x,ant.y = xx,yy
        traveled=hypot(xx-x,yy-y)
        event.displacement[ant] = event.displacement.get(ant,0.)+traveled
        tumble=event.tumbles.get(ant)
        if tumble is not None:
            blocked=max(0.,min(1.,1.-traveled/max(speed,.001)))
            tumble.advance(match.tick,(strength-1.)/.45,blocked)
        if left == 1:
            del event.carried[ant]
            event.submerged.pop(ant, None)
            if tumble is not None:tumble.release_at(match.tick)
        else:
            event.carried[ant] = (left-1,turn,dx,dy)
    if dead:
        match.ants[:] = [ant for ant in match.ants if ant not in dead]
