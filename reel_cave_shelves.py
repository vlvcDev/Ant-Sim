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


def motif(camp, dx, dy, flip, length):
    cx,cy = camp
    sx,sy = -dy*flip,dx*flip
    def at(u,v):
        return cx+u*dx+v*sx,cy+u*dy+v*sy
    def rect(ua,ub,va,vb):
        return {at(u,v) for u in range(ua,ub+1) for v in range(va,vb+1)}
    narrow = rect(-length,0,0,1)
    broad = (rect(-length,0,5,9) | rect(-length-1,-length+2,0,7)
             | rect(-3,1,0,7))
    # A slightly irregular outer rim, with the middle still walkable five abreast.
    broad |= {at(u,10) for u in range(-length+2,-2) if (u+length)//3 % 2}
    banks = rect(-length+3,-4,-1,-1) | rect(-length+3,-4,2,3)
    for u in range(-length+3,-3):
        # Keep the shortcut thickness fixed, but let both outer rock lips
        # step in and out rather than reading as a pair of built rails.
        if (u+length)//2 % 3 != 1:
            banks.add(at(u,4))
        else:
            broad.add(at(u,4))
        if (u+length+2)//3 % 3 == 1:
            banks.add(at(u,-2))
    return ShelfChamber(camp,at(-length,0),frozenset(narrow),frozenset(broad),
                        frozenset(banks),length)


def add_shelf_chamber(world, seed, bounds, protected):
    """Install one motif in otherwise normal cave terrain, or leave it alone."""
    left,right,top,bottom = bounds
    rng = Random(f"ore-siege/shelf-chamber/v1/{seed}")
    candidates = []
    for camp in world.camp_centers:
        distances = sorted(hypot(camp[0]-x,camp[1]-y) for x,y in world.starts)
        for dx,dy in NBR:
            for flip in (-1,1):
                for length in (17,15):
                    s = motif(camp,dx,dy,flip,length)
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
