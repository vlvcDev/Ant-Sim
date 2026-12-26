"""A traffic-triggered collapse that preserves the cave's connected floor."""

from collections import Counter, deque
from dataclasses import dataclass

from reel_timing import FPS
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

OPENING = 16 * FPS
WARNING = 2 * FPS // 3
POLL = 6
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class CaveIn:
    cells: tuple
    warned_at: int
    fell_at: int | None = None
    losses: tuple = ()
    boulder: bool = True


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


BOULDER_MASK = tuple((x,y) for y in range(-2,3) for x in range(-2,3)
                     if abs(x)+abs(y) < 4)
BOULDER_MIN_TRAFFIC = 6


def boulder_sites(cave, forts, veins):
    """One large rock footprint, full in a chamber or wedged in a tunnel.

    Old rock may intersect the nominal footprint, but only a connected
    component of currently open cells is blocked. Keep forts/ore untouched.
    """
    floor,protected=_terrain(cave,forts,veins)
    eligible=floor-protected
    sites=set()
    for x,y in sorted(eligible):
        body={(x+dx,y+dy) for dx,dy in BOULDER_MASK}
        if body&protected&floor:continue
        footprint=body&floor
        if len(footprint)<7:continue
        reached={(x,y)};pending=[(x,y)]
        while pending:
            px,py=pending.pop()
            for dx,dy in NEIGHBORS:
                p=(px+dx,py+dy)
                if p in footprint and p not in reached:
                    reached.add(p);pending.append(p)
        # Require a substantial single footprint, never a few unrelated
        # stones on opposite sides of a wall.
        if reached!=footprint:continue
        xs,ys=zip(*footprint)
        if max(max(xs)-min(xs)+1,max(ys)-min(ys)+1)<4:continue
        if min(max(xs)-min(xs)+1,max(ys)-min(ys)+1)<2:continue
        sites.add(tuple(sorted(footprint,key=lambda p:(p[1],p[0]))))
    return tuple(sorted(sites))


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


def busy_span(cave, candidates, ants, *, minimum=BOULDER_MIN_TRAFFIC):
    traffic = Counter((int(ant.x), int(ant.y)) for ant in ants)
    ranked=[]
    for cells in candidates:
        count=sum(traffic[cell] for cell in cells)
        if count>=minimum:ranked.append((-count,-len(cells),cells))
    return next((cells for _,_,cells in sorted(ranked) if safe_to_close(cave,cells)),None)
