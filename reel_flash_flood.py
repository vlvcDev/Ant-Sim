"""One short, nonlethal burst from a placed Ore Siege pond."""

from collections import Counter
from dataclasses import dataclass, field
from math import hypot

from reel_timing import FPS

CARDINAL = ((1, 0), (0, 1), (-1, 0), (0, -1))
OPENING_TRAFFIC_SECONDS = 18
MIN_TICK = OPENING_TRAFFIC_SECONDS * FPS + 1
LAST_TICK = 57 * FPS
POLL_TICKS = FPS // 2
WARNING = 26
FRONT_TICKS = 4
HOLD = 35
DRAIN = 41
PUSH_TICKS = 11


def cell(x, y):
    return int(x), int(y)


@dataclass(frozen=True)
class Spillway:
    source: tuple[int, int]
    flow: tuple[int, int]
    layers: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def center(self):
        x, y = self.source
        dx, dy = self.flow
        return x + .5 + dx*len(self.layers)/2, y + .5 + dy*len(self.layers)/2


@dataclass
class FlashFlood:
    lane: Spillway
    warned_at: int
    arrivals: dict = field(init=False)
    carried: dict = field(default_factory=dict)
    displacement: dict = field(default_factory=dict)
    crossed: dict = field(default_factory=dict)
    burst_at: int | None = None

    def __post_init__(self):
        self.arrivals = {p: d for d, row in enumerate(self.lane.layers) for p in row}

    @property
    def crest(self):
        return (len(self.lane.layers)-1)*FRONT_TICKS

    @property
    def duration(self):
        return WARNING + self.crest + HOLD + DRAIN


def spillways(world, ponds):
    """Connected, one-to-three-tile runs outward from actual pond edges."""
    wet = frozenset(p for pond in ponds for p in pond.cells)
    for x, y in sorted(wet):
        for dx, dy in CARDINAL:
            sx, sy = -dy, dx
            layers = []
            prev = {0}
            for run in range(1, 10):
                def at(side):
                    return x+run*dx+side*sx, y+run*dy+side*sy

                # Make each row feed from its upstream neighbor. Do not jump
                # a wall or paint across a diagonal-only connection.
                allowed = {side for side in (-1, 0, 1) if at(side) not in wet
                           and world.open(at(side)[0]+.5,at(side)[1]+.5)}
                if not layers:
                    allowed &= {0}
                fed = allowed & prev
                if not fed:
                    break
                grown = fed | {side for side in allowed if any(abs(side-p)==1 for p in fed)}
                layers.append(tuple(at(side) for side in sorted(grown)))
                prev = grown
            if len(layers) >= 5:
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
        cells = frozenset(p for row in lane.layers for p in row)
        if forbidden & cells or any(not match.map.open(x+.5,y+.5) for x,y in cells):
            continue
        count = [sum(at[p,team] for p in cells) for team in teams]
        fighters = [sum(warriors[p,team] for p in cells) for team in teams]
        if sum(count) < 6 or sum(v > 0 for v in fighters) < 2:
            continue
        # Prefer fights to a column of ants from just one team.
        score = min(sum(count),28) + 2.1*min(sum(fighters),18)
        score += 4*min(sum(fighters)-max(fighters),7)
        if score > best_score:
            best, best_score = lane, score
    return best


def flood_step(match):
    event = match.flash_flood
    if event is None:
        if MIN_TICK <= match.tick <= LAST_TICK and match.tick % POLL_TICKS == 0:
            lane = choose_spill(match)
            if lane is not None:
                match.flash_flood = FlashFlood(lane,match.tick)
        return
    age = match.tick-event.warned_at-WARNING
    if age < 0 or match.tick-event.warned_at >= event.duration:
        return
    if event.burst_at is None:
        event.burst_at = match.tick
    dx,dy = event.lane.flow
    sx,sy = -dy,dx
    bx,by = event.lane.source
    for ant in match.ants:
        point = cell(ant.x,ant.y)
        front = event.arrivals.get(point)
        if (front is not None and 0 <= age-front*FRONT_TICKS <= 8
                and ant not in event.crossed):
            lateral = (ant.x-bx-.5)*sx+(ant.y-by-.5)*sy
            turn = 1 if lateral >= 0 else -1
            event.crossed[ant] = (ant.colony["id"], not ant.worker)
            event.carried[ant] = (PUSH_TICKS, turn)
        motion = event.carried.get(ant)
        if motion is None:
            continue
        left,turn = motion
        # Apply the current in small steps over several frames so it reads
        # as a shove, and walls still stop it as with ordinary movement.
        speed = .12 + .32*left/PUSH_TICKS
        x,y = ant.x,ant.y
        xx,yy = match.map.slide(x,y,x+speed*(dx+.32*turn*sx),y+speed*(dy+.32*turn*sy))
        ant.x,ant.y = xx,yy
        event.displacement[ant] = event.displacement.get(ant,0.)+hypot(xx-x,yy-y)
        if left == 1:
            del event.carried[ant]
        else:
            event.carried[ant] = (left-1,turn)
