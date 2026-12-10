"""Optional terrain feature: a short shelf and roomier bend around a rock spine."""
from collections import deque
from dataclasses import dataclass
from math import hypot
from random import Random

NBR = ((-1,0),(1,0),(0,-1),(0,1))


@dataclass(frozen=True)
class ShelfChamber:
    camp: tuple[int,int]
    entrance: tuple[int,int]
    narrow: frozenset
    broad: frozenset
    banks: frozenset
    length: int


def connected(cells, start):
    reached, pending = {start}, deque([start])
    while pending:
        x,y = pending.popleft()
        for dx,dy in NBR:
            point = x+dx,y+dy
            if point in cells and point not in reached:
                reached.add(point)
                pending.append(point)
    return reached


def _arch(t, crest):
    """Round into and out of an off-center bend rather than turning at a kink."""
    fraction = t / crest if t <= crest else (1 - t) / (1 - crest)
    return fraction * fraction * (3 - 2 * fraction)


def motif(camp, dx, dy, flip, length, *, depth, crest, rim):
    cx, cy = camp
    sx, sy = -dy * flip, dx * flip

    def at(u, v):
        return cx + u * dx + v * sx, cy + u * dy + v * sy

    narrow, broad, banks = set(), set(), set()
    for i in range(length + 1):
        u = i - length
        t = i / length
        # Round the centerline, not just its edges. Adjacent rows overlap,
        # giving a two-tile channel with no diagonal-only connections.
        shelf = -round(depth * _arch(t, crest))
        narrow.update(at(u, v) for v in (shelf, shelf + 1))

        # The chamber swells on the other side of the rock, with a rounded
        # shoulder at each end leading back to the same entrance and camp.
        bend = _arch(t, 1 - crest)
        inner = round(5 * bend ** .35)
        outer = inner + 4 + round(3 * bend) + rim[i % len(rim)]
        if i <= 2 or i >= length - 3:
            inner = min(inner, shelf)
        broad.update(at(u, v) for v in range(inner, outer + 1))
        if 2 < i < length - 3:
            lip = 2 + (rim[i % len(rim)] == 1)
            banks.update(at(u, v) for v in range(shelf - lip, shelf))
            banks.update(at(u, v) for v in range(shelf + 2, inner))

    return ShelfChamber(camp, at(-length, 0), frozenset(narrow),
                        frozenset(broad), frozenset(banks), length)


def add_shelf_chamber(world, seed, bounds, protected):
    """Install one motif in otherwise normal cave terrain, or leave it alone."""
    left,right,top,bottom = bounds
    rng = Random(f"ore-siege/shelf-chamber/v1/{seed}")
    shape = Random(f"ore-siege/shelf-shape/v1/{seed}")
    depth = shape.randint(3, 4)
    crest = min(.60, max(.40, shape.uniform(.37, .63)))
    rim = tuple(shape.choices((-1, 0, 1), weights=(2, 4, 2), k=18))
    candidates = []
    for camp in world.camp_centers:
        distances = sorted(hypot(camp[0]-x,camp[1]-y) for x,y in world.starts)
        for dx,dy in NBR:
            for flip in (-1,1):
                for length in (17,15):
                    s = motif(camp, dx, dy, flip, length, depth=depth, crest=crest, rim=rim)
                    all_cells = s.narrow | s.broad | s.banks
                    if any(not (left+1<=x<=right-1 and top+1<=y<=bottom-1) for x,y in all_cells):
                        continue
                    if any(protected.get((x,y),set()) - {camp}
                           for x,y in all_cells):
                        continue
                    if any(camp in protected.get(p,()) for p in s.banks):
                        continue
                    open_area = s.narrow | s.broad
                    modified = (sum(world.tiles[y][x] for x,y in open_area)
                                + sum(not world.tiles[y][x] for x,y in s.banks))
                    # Favor center camps and existing cave pockets, with varied orientation.
                    score = modified + abs(distances[1]-distances[0])*2 + distances[1] + rng.random()*4
                    candidates.append((score,s))
    old_floor = {(x,y) for y in range(top,bottom+1) for x in range(left,right+1)
                 if not world.tiles[y][x]}
    for _,shot in sorted(candidates,key=lambda item:item[0]):
        floor = (old_floor | shot.narrow | shot.broad) - shot.banks
        if connected(floor,shot.camp) != floor:
            continue
        for x,y in shot.narrow | shot.broad:
            world.tiles[y][x] = 0
        for x,y in shot.banks:
            world.tiles[y][x] = 1
        world.routes.clear()
        return shot
    return None
