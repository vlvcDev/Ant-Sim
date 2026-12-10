"""One optional decorative mineral pool. No map or simulation mutations."""
from collections import deque
from dataclasses import dataclass
from math import hypot
from random import Random

import pygame as pg

from reel_event_light import clear_path, HERO_RADIUS
from reel_timing import FPS

RIPPLE_TICKS = 4*FPS//5
RIPPLE_SPACING = FPS//6
MAX_RIPPLES = 7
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


def basin_cells(cave, left, top, width, height):
    """Pick a connected floor patch with a stepped, wall-clipped shoreline."""
    cx, cy = left+(width-1)/2, top+(height-1)/2
    floor = {(x,y) for y in range(top,top+height) for x in range(left,left+width)
             if not cave[y][x]
             and (abs(x-cx)/(width*.67) + abs(y-cy)/(height*.70)
                  <= 1.03+.08*((x*11+y*7)%4))}
    if not floor:
        return ()
    start = min(floor,key=lambda xy:((xy[0]-cx)**2+(xy[1]-cy)**2,xy))
    region, queue = {start}, deque([start])
    while queue:
        x,y = queue.popleft()
        for dx,dy in NEIGHBORS:
            tile = x+dx,y+dy
            if tile in floor and tile not in region:
                region.add(tile)
                queue.append(tile)
    return tuple(sorted(region))


def choose_pool(cave, forts, food, traffic, seed, hero=None):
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
                bank = sum(cave[v+dy][u+dx] for u,v in wet for dx,dy in NEIGHBORS)
                lit = (hero is not None and not cave[int(cy)][int(cx)]
                       and hypot(cx-hero[0],cy-hero[1]) < HERO_RADIUS*.8
                       and clear_path(cave,hero,site.center))
                score = visits*(1.25 if lit else 1.) + 1.4*len(wet) + 2.2*bank + rng.random()
                sites.append((score,site))
    return max(sites,key=lambda item:item[0])[1] if sites else None


class MineralPool:
    def __init__(self, site, palette, cell, *, terrain=None, cave=None):
        self.site, self.cell = site, cell
        self.origin = site.x*cell, site.y*cell
        self.size = w,h = site.w*cell,site.h*cell
        self.base = pg.Surface(self.size,pg.SRCALPHA)
        self.mask = pg.Surface(self.size,pg.SRCALPHA)
        self.motion = pg.Surface(self.size,pg.SRCALPHA)
        self.cells = site.cells
        self.ripples = deque(maxlen=MAX_RIPPLES)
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
            self.base.fill((162,210,210),rect,special_flags=pg.BLEND_RGB_MULT)
            self.base.fill((2,16,17),rect,special_flags=pg.BLEND_RGB_ADD)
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
                if (x*7+y*5+dx-dy)%4 == 1:
                    sx,sy,_,_ = strip
                    shine = mix(sample,(124,194,201),.28)
                    if dy:
                        pg.draw.line(self.base,shine,(sx+2,sy),(sx+cell-4,sy))
                    else:
                        pg.draw.line(self.base,shine,(sx,sy+2),(sx,sy+cell-4))
            if (x*5+y*11)%7 in (0,1):
                xx,yy = px+2,py+cell//2
                pg.draw.line(self.base,mix(sample,(114,179,180),.25),(xx,yy),(xx+cell//2,yy))

    def observe(self,race):
        if self.tick == race.tick:
            return
        self.tick = race.tick
        ox,oy = self.origin
        w,h = self.size
        inside = set()
        for ant in race.ants:
            x,y = int(ant.x*self.cell)-ox,int(ant.y*self.cell)-oy
            if not (0 <= x < w and 0 <= y < h and self.mask.get_at((x,y)).a):
                continue
            inside.add(ant)
            if ant not in self.inside and race.tick-self.last_ripple >= RIPPLE_SPACING:
                self.ripples.append((race.tick,x,y))
                self.last_ripple = race.tick
        self.inside = inside

    def draw(self,surface,race,visual_tick,*,animate=True,event_lighting=False,visible=None):
        if any(race.cave[y][x] for x,y in self.cells):
            return  # A later collapse can bury the decorative pool.
        self.motion.fill((0,0,0,0))
        w,h = self.size
        if animate:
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
                    for i,width in enumerate((.46,.32,.18)):
                        x = round(w*(.25+.07*i+age/160))
                        y = h//2+i*3
                        pg.draw.line(self.motion,(255,214,143,round((195-28*i)*flash)),
                                     (x,y),(x+round(width*w),y),2 if i==0 else 1)
        self.motion.blit(self.mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
        if visible is None:
            surface.blit(self.base,self.origin)
            surface.blit(self.motion,self.origin)
        else:
            for x,y in self.cells:
                if not visible(x,y):
                    continue
                px,py = x*self.cell,y*self.cell
                sub = (px-self.origin[0],py-self.origin[1],self.cell,self.cell)
                surface.blit(self.base,(px,py),sub)
                surface.blit(self.motion,(px,py),sub)
