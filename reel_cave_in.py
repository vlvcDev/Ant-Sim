"""A traffic-triggered collapse that preserves the cave's connected floor."""

from collections import Counter, deque
from dataclasses import dataclass

from reel_timing import FPS
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

OPENING = 16 * FPS
WARNING = 2 * FPS // 3
DUST = FPS
MIN_TRAFFIC = 6
POLL = 6
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class CaveIn:
    cells: tuple
    warned_at: int
    fell_at: int | None = None
    losses: tuple = ()


def spans(cave, forts, veins):
    """Find short cross-sections with rock on both sides, away from sites."""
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


def busy_span(cave, candidates, ants):
    traffic = Counter((int(ant.x), int(ant.y)) for ant in ants)
    ranked = sorted(((-sum(traffic[cell] for cell in cells), cells) for cells in candidates))
    return next((cells for count, cells in ranked
                 if count <= -MIN_TRAFFIC and safe_to_close(cave, cells)), None)
