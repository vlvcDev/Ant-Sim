"""One optional decorative mineral pool. No map or simulation mutations."""
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from math import atan2, hypot
from random import Random

import pygame as pg

from reel_event_light import clear_path, HERO_RADIUS
from reel_timing import FPS
from reel_pond_wake import (LOCAL_WAKE_SPACING, MAX_PER_TICK, MAX_WAKES, STEP_TICKS,
                            WAKE_TICKS, draw_wake, draw_wake_head)

RIPPLE_TICKS = 4*FPS//5
RIPPLE_SPACING = FPS//6
MAX_RIPPLES = 7
POOL_TILE_TARGET = 52
MAX_POOL_REACH = 11
MIN_RANDOM_POOL_TILES = 50
MAX_POOL_TILES = 264
MAX_POOLS = 4
NEIGHBORS = ((0,-1), (1,0), (0,1), (-1,0))


def mix(a, b, f):
    return tuple(round(x+(y-x)*f) for x,y in zip(a,b))


@dataclass(frozen=True)
class PoolSite:
    x: int
    y: int
    w: int
    h: int
    wet: tuple[tuple[int, int], ...] | None = None

    @property
    def center(self):
        return (self.x+self.w/2, self.y+self.h/2)

    @property
    def cells(self):
        if self.wet is not None:
            return self.wet
        return tuple((x,y) for y in range(self.y,self.y+self.h)
                     for x in range(self.x,self.x+self.w))


def dry_bank(cave, x, y):
    """The water tile and its whole one-tile border must be open."""
    if not (1 <= y < len(cave)-1 and 1 <= x < len(cave[0])-1):
        return False
    return not (any(cave[y-1][x-1:x+2]) or any(cave[y][x-1:x+2])
                or any(cave[y+1][x-1:x+2]))


def allowed_water(cave, x, y, forts, food):
    return (y >= 18 and dry_bank(cave,x,y)
            and not any(hypot(x+.5-f.center[0],y+.5-f.center[1]) < f.radius+1 for f in forts)
            and not any(v["position"][0]-1 <= x < v["position"][0]+v["size"]+1
                        and v["position"][1]-1 <= y < v["position"][1]+v["size"]+1
                        for v in food))


def basin_cells(cave, left, top, width, height):
    """Pick a connected floor patch with a stepped, wall-clipped shoreline."""
    cx, cy = left+(width-1)/2, top+(height-1)/2
    floor = {(x,y) for y in range(top,top+height) for x in range(left,left+width)
             if dry_bank(cave,x,y)
             and (abs(x-cx)/(width*.67) + abs(y-cy)/(height*.70)
                  <= 1.03+.08*((x*11+y*7)%4))}
    if not floor:
        return ()
    return tuple(sorted(connected_cells(floor, (cx, cy))))


def connected_cells(floor, center):
    cx,cy = center
    start = min(floor,key=lambda xy:((xy[0]-cx)**2+(xy[1]-cy)**2,xy))
    region, queue = {start}, deque([start])
    while queue:
        x,y = queue.popleft()
        for dx,dy in NEIGHBORS:
            tile = x+dx,y+dy
            if tile in floor and tile not in region:
                region.add(tile)
                queue.append(tile)
    return region


def expand_basin(cave, site, forts, food, limit=POOL_TILE_TARGET, *, floor=None):
    """Flood outward along connected floor; the surrounding rock shapes the bank."""
    wet = {(x,y) for x,y in site.cells if ((x,y) in floor if floor is not None
                                            else allowed_water(cave,x,y,forts,food))}
    if not wet:
        return None
    cx,cy = site.center
    wet = connected_cells(wet, (cx-.5, cy-.5))
    best = dict.fromkeys(wet,0.)
    queue = [(0.,x,y) for x,y in sorted(wet)]

    def allowed(x,y):
        if floor is not None:
            return (x,y) in floor
        return (allowed_water(cave,x,y,forts,food)
                and (limit > POOL_TILE_TARGET or hypot(x+.5-cx,y+.5-cy) <= MAX_POOL_REACH))

    while queue and len(wet) < limit:
        cost,x,y = heappop(queue)
        if cost != best[(x,y)]:
            continue
        wet.add((x,y))
        for dx,dy in NEIGHBORS:
            nx,ny = x+dx,y+dy
            if (nx,ny) in wet or not allowed(nx,ny):
                continue
            bank = sum(not dry_bank(cave,nx+vx,ny+vy) for vx,vy in NEIGHBORS)
            # Follow the banks first without letting a thin passage consume
            # the whole budget. Further tiles always cost more.
            step = 1.12 - .18*min(2,bank)
            next_cost = cost+step
            if next_cost < best.get((nx,ny),float("inf")):
                best[(nx,ny)] = next_cost
                heappush(queue,(next_cost,nx,ny))

    left,right = min(x for x,_ in wet),max(x for x,_ in wet)
    top,bottom = min(y for _,y in wet),max(y for _,y in wet)
    return PoolSite(left,top,right-left+1,bottom-top+1,tuple(sorted(wet)))


def available_floor(cave, forts, food):
    return {(x,y) for y in range(18,len(cave)-1) for x in range(1,len(cave[0])-1)
            if allowed_water(cave,x,y,forts,food)}


def _traffic_interest(cave, traffic):
    """Exact 5×5 traffic totals, reused across every pond in this cave."""
    h, w = len(cave), len(cave[0])
    padded = [[0]*(w+5) for _ in range(h+5)]
    for (x, y), value in traffic.items():
        if -2 <= x < w+2 and -2 <= y < h+2:
            padded[y+2][x+2] = value
    # Write the box sums in two passes. Traffic consists of integer counts.
    horizontal = []
    for row in padded:
        total = sum(row[:5])
        line = [total]
        for x in range(1, w):
            total += row[x+4] - row[x-1]
            line.append(total)
        horizontal.append(line)
    totals = [list(map(sum, zip(*horizontal[:5])))]
    for y in range(1, h):
        totals.append([v+a-b for v, a, b in zip(totals[-1], horizontal[y+4], horizontal[y-1])])
    return totals


def wide_pool(cave, forts, food, traffic, limit, *, floor=None, require_fit=False,
              interest_grid=None):
    """Pick a connected chamber, preferring one that fits the whole pond."""
    free = available_floor(cave,forts,food) if floor is None else set(floor)
    regions = []
    while free:
        start = min(free)
        free.remove(start)
        queue,region = deque([start]), [start]
        while queue:
            x,y = queue.popleft()
            for dx,dy in NEIGHBORS:
                point = x+dx,y+dy
                if point in free:
                    free.remove(point)
                    queue.append(point)
                    region.append(point)
        if not require_fit or len(region) >= limit:
            regions.append(region)
    if not regions:
        return None
    region = max(regions,key=lambda cells:(min(len(cells),limit),
                                           sum(traffic.get(p,0) for p in cells)))
    def interest(p):
        x,y = p
        if interest_grid is not None:
            return interest_grid[y][x]
        return sum(traffic.get((x+dx,y+dy),0) for dx in range(-2,3) for dy in range(-2,3))
    x,y = max(region,key=interest)
    return expand_basin(cave,PoolSite(x,y,1,1),forts,food,limit,floor=set(region))


def roll_pool_sizes(seed):
    rng = Random(f"ore-siege/multiple-pools/v1/{seed}")
    return tuple(rng.randint(MIN_RANDOM_POOL_TILES, MAX_POOL_TILES)
                 for _ in range(rng.randint(0, MAX_POOLS)))


def choose_random_pools(cave, forts, food, traffic, seed):
    """Place the seeded rolls largest first, with a dry bank between ponds."""
    sizes = roll_pool_sizes(seed)
    if not sizes:
        return ()
    floor = available_floor(cave,forts,food)
    pools = []
    # Retain the direct summation for callers using non-integer weights.
    grid = (_traffic_interest(cave, traffic)
            if floor and all(type(x) is int and type(y) is int and type(value) is int
                             for (x,y), value in traffic.items()) else None)
    for limit in sorted(sizes,reverse=True):
        site = wide_pool(cave,forts,food,traffic,limit,floor=floor,require_fit=True,
                         interest_grid=grid)
        if site is None:
            continue
        pools.append(site)
        floor.difference_update((x+dx,y+dy) for x,y in site.cells
                                for dy in (-1,0,1) for dx in (-1,0,1))
    return tuple(pools)


def choose_pool(cave, forts, food, traffic, seed, hero=None, *, limit=POOL_TILE_TARGET):
    if limit != POOL_TILE_TARGET:
        return wide_pool(cave,forts,food,traffic,limit)
    height, width = len(cave), len(cave[0])
    rng = Random(f"ore-siege/pool/v1/{seed}")
    sites = []
    for w,h in ((7,4),(6,4),(5,3)):
        for y in range(18, height-h-2):
            for x in range(2,width-w-2):
                # Cheap rejection before tracing the basin.
                if sum(row[x:x+w].count(0) for row in cave[y:y+h]) < .72*w*h:
                    continue
                cx,cy = x+w/2,y+h/2
                # Keep the bank well clear of fort circles and mining sprites.
                if any(hypot(cx-f.center[0],cy-f.center[1]) < f.radius+w/2+1 for f in forts):
                    continue
                if any(x < v["position"][0]+v["size"]+1 and x+w > v["position"][0]-1
                       and y < v["position"][1]+v["size"]+1 and y+h > v["position"][1]-1
                       for v in food):
                    continue
                wet = basin_cells(cave,x,y,w,h)
                if len(wet) < 10:
                    continue
                site = PoolSite(x,y,w,h,wet)
                visits = sum(traffic.get(tile,0) for tile in wet)
                bank = sum(not dry_bank(cave,u+dx,v+dy) for u,v in wet for dx,dy in NEIGHBORS)
                lit = (hero is not None and not cave[int(cy)][int(cx)]
                       and hypot(cx-hero[0],cy-hero[1]) < HERO_RADIUS*.8
                       and clear_path(cave,hero,site.center))
                score = visits*(1.25 if lit else 1.) + 1.4*len(wet) + 2.2*bank + rng.random()
                sites.append((score,site))
    if not sites:
        return wide_pool(cave,forts,food,traffic,limit)
    return expand_basin(cave,max(sites,key=lambda item:item[0])[1],forts,food)


def tint_pool_floor(surface, rect=None):
    """Recolor the real cave floor in place, retaining its pixel grain."""
    surface.fill((162,210,210),rect,special_flags=pg.BLEND_RGB_MULT)
    surface.fill((2,16,17),rect,special_flags=pg.BLEND_RGB_ADD)


class MineralPool:
    def __init__(self, site, palette, cell, *, terrain=None, cave=None, directional_wakes=False):
        self.site, self.cell = site, cell
        self.origin = site.x*cell, site.y*cell
        self.size = w,h = site.w*cell,site.h*cell
        self.base = pg.Surface(self.size,pg.SRCALPHA)
        self.mask = pg.Surface(self.size,pg.SRCALPHA)
        self.motion = pg.Surface(self.size,pg.SRCALPHA)
        self.cells = site.cells
        self.ripples = deque(maxlen=MAX_RIPPLES)
        self.directional_wakes = directional_wakes
        self.wakes = deque(maxlen=MAX_WAKES) if directional_wakes else None
        self.waders = {}
        self.wake_heads = ()
        self.wake_bins = {}
        self.inside = set()
        self.tick = -1
        self.last_ripple = -RIPPLE_SPACING
        wet = set(self.cells)
        # Tint the existing floor, including its variation and little grain
        # pixels. Do not lay a separately shaded oval on top of the tiles.
        for x,y in self.cells:
            px,py = (x-site.x)*cell,(y-site.y)*cell
            rect = pg.Rect(px,py,cell,cell)
            if terrain is None:
                self.base.fill(palette.floor,rect)
            else:
                self.base.blit(terrain,(px,py),(x*cell,y*cell,cell,cell))
            tint_pool_floor(self.base,rect)
            self.mask.fill((255,255,255,255),rect)
            sample = self.base.get_at(rect.center)[:3]
            strips = ((px,py,cell,2),(px+cell-2,py,2,cell),
                      (px,py+cell-2,cell,2),(px,py,2,cell))
            for (dx,dy),strip in zip(NEIGHBORS,strips):
                nx,ny = x+dx,y+dy
                if (nx,ny) in wet:
                    continue
                rock = (cave is not None and 0 <= ny < len(cave)
                        and 0 <= nx < len(cave[0]) and cave[ny][nx])
                shore = mix(sample,palette.floor,.44 if not rock else .20)
                self.base.fill(shore,strip)

    def observe(self,race):
        if self.tick == race.tick:
            return
        self.tick = race.tick
        ox,oy = self.origin
        w,h = self.size
        inside = set()
        waders = {} if self.directional_wakes else None
        emitted = 0
        heads = []
        if self.wakes is not None:
            while self.wakes and race.tick-self.wakes[0][0]>WAKE_TICKS:
                self.wakes.popleft()
        for ant in race.ants:
            x,y = int(ant.x*self.cell)-ox,int(ant.y*self.cell)-oy
            if (not (0 <= x < w and 0 <= y < h and self.mask.get_at((x,y)).a)
                    or not dry_bank(race.cave,self.site.x+x//self.cell,self.site.y+y//self.cell)):
                continue
            inside.add(ant)
            if waders is not None:
                ax,ay=ant.x*self.cell-ox,ant.y*self.cell-oy
                prior=self.waders.get(ant)
                if prior is None:
                    facing,last,moving = getattr(ant,"angle",0.), -STEP_TICKS, ant not in self.inside
                else:
                    px,py,last=prior
                    dx,dy=ax-px,ay-py
                    moving=hypot(dx,dy)>=self.cell*.055
                    facing=atan2(dy,dx) if moving else 0.
                # Only ants sharing a small patch compete for a ripple; ants
                # crossing different parts of the pond can emit together.
                patch = (int(ax/(self.cell*.85)),int(ay/(self.cell*.85)))
                prior_patch = self.wake_bins.get(patch,-LOCAL_WAKE_SPACING)
                if (moving and race.tick-last>=STEP_TICKS and emitted<MAX_PER_TICK
                        and race.tick-prior_patch>=LOCAL_WAKE_SPACING):
                    self.wakes.append((race.tick,ax,ay,facing))
                    self.wake_bins[patch] = last = race.tick
                    emitted += 1
                if moving and 0 <= race.tick-last < 9 and len(heads)<MAX_PER_TICK:
                    heads.append((last,ax,ay,facing))
                waders[ant]=(ax,ay,last)
            elif ant not in self.inside and race.tick-self.last_ripple >= RIPPLE_SPACING:
                self.ripples.append((race.tick,x,y))
                self.last_ripple = race.tick
        self.inside = inside
        if waders is not None:
            self.waders = waders
            self.wake_heads = tuple(heads)

    def draw(self,surface,race,visual_tick,*,animate=True,event_lighting=False,visible=None,reflections=()):
        covered = {(x,y) for x,y in self.cells if not dry_bank(race.cave,x,y)}
        if len(covered) == len(self.cells):
            return
        self.motion.fill((0,0,0,0))
        w,h = self.size
        if animate:
            def visible_source(x,y):
                return visible is None or visible(self.site.x+int(x)//self.cell,
                                                  self.site.y+int(y)//self.cell)
            if reflections:
                from reel_pond_reflection import draw_reflection
                for px,py,sprite in reflections:
                    x,y=px-self.origin[0],py-self.origin[1]
                    if not (0 <= x < w and 0 <= y < h and self.mask.get_at((int(x),int(y))).a):
                        continue
                    cell=(self.site.x+int(x)//self.cell,self.site.y+int(y)//self.cell)
                    if cell in covered or not visible_source(x,y):
                        continue
                    draw_reflection(self.motion,sprite,x,y)
            if self.wakes is not None:
                for then,x,y,heading in self.wakes:
                    if not visible_source(x,y):
                        continue
                    draw_wake(self.motion,x,y,heading,visual_tick-then)
                for then,x,y,heading in self.wake_heads:
                    if visible_source(x,y):
                        draw_wake_head(self.motion,x,y,heading,visual_tick-then)
            for then,x,y in self.ripples:
                age = max(0,visual_tick-then)
                if age >= RIPPLE_TICKS:
                    continue
                width = 4+round(age*1.34)
                height = 3+round(age*.60)
                alpha = round(202*(1-age/RIPPLE_TICKS)**1.2)
                rx,ry = width//2,height//2
                ring = ((x-rx,y),(x-rx//2,y-ry),(x+rx//2,y-ry),(x+rx,y),
                        (x+rx//2,y+ry),(x-rx//2,y+ry))
                pg.draw.lines(self.motion,(159,226,226,alpha),True,ring)
            arrival = getattr(race,"hero_arrival",None)
            if event_lighting and arrival:
                when,_,fort,*_ = arrival
                origin = race.forts[fort].center
                distance = hypot(origin[0]-self.site.center[0],origin[1]-self.site.center[1])
                start = max(0,distance*.65)
                age = visual_tick-when-start
                if (0 <= age < 29 and distance < HERO_RADIUS and
                        clear_path(race.cave,origin,self.site.center)):
                    flash = min(1,(age+1)/5)*(1-age/29)*(1-.60*distance/HERO_RADIUS)
                    x = round(w*(.32+age/160))
                    for span,depth,strength in ((.47,.22,45),(.29,.13,62),(.16,.07,86)):
                        rw,rh = max(1,round(w*span)),max(1,round(h*depth))
                        pg.draw.ellipse(self.motion,(255,214,143,round(strength*flash)),
                                        (x-rw//2,(h-rh)//2,rw,rh))
        self.motion.blit(self.mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
        if visible is None and not covered:
            surface.blit(self.base,self.origin)
            surface.blit(self.motion,self.origin)
        else:
            for x,y in self.cells:
                if (x,y) in covered or (visible is not None and not visible(x,y)):
                    continue
                px,py = x*self.cell,y*self.cell
                sub = (px-self.origin[0],py-self.origin[1],self.cell,self.cell)
                surface.blit(self.base,(px,py),sub)
                surface.blit(self.motion,(px,py),sub)
