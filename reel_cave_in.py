"""A traffic-triggered collapse that preserves the cave's connected floor."""

from collections import Counter, deque
from dataclasses import dataclass
from random import Random

from reel_timing import FPS
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

OPENING = 16 * FPS
WARNING = 2 * FPS // 3
DUST = FPS
MIN_TRAFFIC = 6
LARGE_MIN_TRAFFIC = 12
LARGE_ROLL_CHANCE = .25
LARGE_GRACE = 8 * FPS
POLL = 6
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class CaveIn:
    cells: tuple
    warned_at: int
    fell_at: int | None = None
    losses: tuple = ()
    boulder: bool = False


def large_roll(seed):
    """Independent of the RNG used for spawning, maps, and combat."""
    return Random(f"ant-arena/ore-siege/large-cave-in/v1/{seed}").random() < LARGE_ROLL_CHANCE


def _terrain(cave, forts, veins):
    protected = set()
    for fort in forts:
        fx, fy = fort.center
        r = int(fort.radius) + 2
        protected.update((x, y) for x in range(fx-r, fx+r+1)
                         for y in range(fy-r, fy+r+1))
    for vein in veins:
        vx, vy = vein["position"]
        protected.update((x, y) for x in range(vx-1, vx+vein["size"]+1)
                         for y in range(vy-1, vy+vein["size"]+1))
    floor = {(x, y) for y in range(TOP, BOTTOM+1) for x in range(LEFT, RIGHT+1)
             if cave.open(x+.5, y+.5)}
    return floor, protected


def spans(cave, forts, veins):
    """Find short cross-sections with rock on both sides, away from sites."""
    floor, protected = _terrain(cave, forts, veins)
    candidates = set()
    for along, across in (((1, 0), (0, 1)), ((0, 1), (1, 0))):
        ax, ay = along
        bx, by = across
        for x, y in sorted(floor):
            if (x-bx, y-by) in floor or (x+ax-bx, y+ay-by) in floor:
                continue
            for width in range(1, 5):
                cells = tuple((x+ax*i+bx*j, y+ay*i+by*j)
                              for i in range(2) for j in range(width))
                if not all(cell in floor for cell in cells):
                    break
                if (x+bx*width, y+by*width) in floor or (x+ax+bx*width, y+ay+by*width) in floor:
                    continue
                if (all(cell not in protected for cell in cells)
                        and any((x-ax+bx*j, y-ay+by*j) in floor for j in range(width))
                        and any((x+2*ax+bx*j, y+2*ay+by*j) in floor for j in range(width))):
                    candidates.add(tuple(sorted(cells)))
                break
    return tuple(sorted(candidates))


def junctions(cave, forts, veins):
    """Find 15-tile footprints where at least three lanes meet beside rock."""
    floor, protected = _terrain(cave, forts, veins)
    eligible = floor - protected
    candidates = set()
    for x, y in eligible:
        for w, h in ((3, 5), (5, 3)):
            corners = ((x+w-1, y), (x, y+h-1), (x+w-1, y+h-1))
            if any(pt not in eligible for pt in corners):
                continue
            cells = tuple((x+i, y+j) for i in range(w) for j in range(h))
            if not all(pt in eligible for pt in cells):
                continue
            entrances = (
                sum((x+i, y-1) in floor for i in range(w)),
                sum((x+i, y+h) in floor for i in range(w)),
                sum((x-1, y+j) in floor for j in range(h)),
                sum((x+w, y+j) in floor for j in range(h)),
            )
            # Skip open-room rectangles and require at least three distinct approaches.
            if sum(n > 0 for n in entrances) >= 3 and sum(entrances) <= 2*(w+h)-4:
                candidates.add(cells)
    return tuple(sorted(candidates))


BOULDER_MASK = tuple((x,y) for y in range(-2,3) for x in range(-2,3)
                     if abs(x)+abs(y) < 4)
BOULDER_MIN_TRAFFIC = 9


def boulder_sites(cave, forts, veins):
    """A compact 21-tile landing zone, away from forts and resource veins."""
    floor, protected = _terrain(cave, forts, veins)
    eligible = floor - protected
    sites = []
    for x,y in sorted(eligible):
        footprint = tuple((x+dx,y+dy) for dx,dy in BOULDER_MASK)
        if all(cell in eligible for cell in footprint):
            sites.append(footprint)
    return tuple(sites)


def safe_to_close(cave, cells):
    """Every open tile touching the new rubble must still be reachable."""
    closed = set(cells)
    if not closed or any(not cave.open(x+.5, y+.5) for x, y in closed):
        return False
    boundary = {(x+dx, y+dy) for x, y in closed for dx, dy in NEIGHBORS
                if (x+dx, y+dy) not in closed and cave.open(x+dx+.5, y+dy+.5)}
    if len(boundary) < 2:
        return False
    start = min(boundary)
    remaining = boundary - {start}
    visited, queue = closed | {start}, deque([start])
    while queue and remaining:
        x, y = queue.popleft()
        for dx, dy in NEIGHBORS:
            point = x+dx, y+dy
            if point not in visited and cave.open(point[0]+.5, point[1]+.5):
                remaining.discard(point)
                visited.add(point)
                queue.append(point)
    return not remaining


def busy_span(cave, candidates, ants, *, minimum=MIN_TRAFFIC):
    traffic = Counter((int(ant.x), int(ant.y)) for ant in ants)
    ranked = sorted(((-sum(traffic[cell] for cell in cells), cells) for cells in candidates))
    return next((cells for count, cells in ranked
                 if count <= -minimum and safe_to_close(cave, cells)), None)
