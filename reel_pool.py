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
OUTLINE = ((.07,.38),(.19,.20),(.36,.11),(.69,.13),(.89,.32),(.96,.54),
           (.88,.72),(.64,.90),(.34,.89),(.14,.73),(.04,.55))


def mix(a, b, f):
    return tuple(round(x+(y-x)*f) for x,y in zip(a,b))


@dataclass(frozen=True)
class PoolSite:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self):
        return (self.x+self.w/2, self.y+self.h/2)

    @property
    def cells(self):
        return tuple((x,y) for y in range(self.y,self.y+self.h)
                     for x in range(self.x,self.x+self.w))


def choose_pool(cave, forts, food, traffic, seed, hero=None):
    height, width = len(cave), len(cave[0])
    rng = Random(f"ore-siege/pool/v1/{seed}")
    sites = []
    for w,h in ((7,4),(6,4),(5,3)):
        for y in range(18, height-h-2):
            for x in range(2,width-w-2):
                if any(any(cave[yy][x:x+w]) for yy in range(y,y+h)):
                    continue
                site = PoolSite(x,y,w,h)
                cx,cy = site.center
                # Keep the bank well clear of fort circles and mining sprites.
                if any(hypot(cx-f.center[0],cy-f.center[1]) < f.radius+w/2+1 for f in forts):
                    continue
                if any(x < v["position"][0]+v["size"]+1 and x+w > v["position"][0]-1
                       and y < v["position"][1]+v["size"]+1 and y+h > v["position"][1]-1
                       for v in food):
                    continue
                visits = sum(traffic.get((u,v),0) for u,v in site.cells
                             if ((u+.5-cx)/(w*.46))**2+((v+.5-cy)/(h*.43))**2 <= 1)
                lit = (hero is not None and hypot(cx-hero[0],cy-hero[1]) < HERO_RADIUS*.8
                       and clear_path(cave,hero,site.center))
                score = visits*(1.45 if lit else 1.) + 1.6*w*h + rng.random()
                sites.append((score,site))
    return max(sites,key=lambda item:item[0])[1] if sites else None


class MineralPool:
    def __init__(self, site, palette, cell):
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
        body = mix(palette.shadow,(24,68,76),.77)
        deep = mix(body,(11,23,43),.57)
        rim = mix(palette.edge,(92,163,166),.56)
        outline = [(round(x*w/2)*2,round(y*h/2)*2) for x,y in OUTLINE]
        scooped = [(round(w/2+(x-w/2)*.85),round(h/2+(y-h/2)*.80)) for x,y in outline]
        pg.draw.polygon(self.base,mix(rim,palette.rock,.45),outline)
        pg.draw.polygon(self.base,body,scooped)
        pg.draw.polygon(self.mask,(255,255,255,255),scooped)
        pg.draw.lines(self.base,rim,False,outline[:6],1)
        pg.draw.lines(self.base,deep,False,scooped[5:]+scooped[:1],2)
        for y,x,span in ((.31,.27,.18),(.45,.55,.23),(.64,.19,.13),(.73,.48,.25)):
            pg.draw.line(self.base,mix(body,rim,.35),(round(x*w),round(y*h)),
                         (round((x+span)*w),round(y*h)),1)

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
                pg.draw.ellipse(self.motion,(159,226,226,alpha),
                                (x-width//2,y-height//2,width,height),1)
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
