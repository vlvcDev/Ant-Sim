"""Close-up visuals for real Ore Siege extractions, independent of match state."""
from collections import OrderedDict, deque
from dataclasses import dataclass
from math import cos, pi, sin
from random import Random

import pygame as pg

from reel_ore import chip_origin

CHIP_LIFE = 17
CARRY_MEMORY = 180
MAX_BURSTS = 3
SITE_GAP = 7
# Body and lit facets from the four existing mineral SVGs.
GEMS = (
    ((118,205,221), (230,251,248)),  # Quartz
    ((231,154,87), (255,229,169)),   # Amber
    ((215,125,146), (255,227,230)),  # Rose
    ((117,186,145), (231,243,187)),  # Jade
)
OUTLINE = (16,22,37)


@dataclass(frozen=True)
class OreChip:
    tick: int
    mineral: int
    position: tuple


class OrePickups:
    def __init__(self, race, styles, cell):
        self.race, self.styles, self.cell = race, styles, cell
        self.carriers = OrderedDict()
        self.bursts = deque(maxlen=48)
        self.last_site = {}
        self.original_extract = race._extract_ore
        race._extract_ore = self.extract

    def extract(self, ant, vein):
        previous = vein["value"]
        result = self.original_extract(ant, vein)
        if not ant.cargo or vein["value"] >= previous:
            return result
        tick = self.race.tick
        site = vein["position"]
        style = self.styles[site]
        self.carriers[ant] = tick, style[0]
        self.carriers.move_to_end(ant)
        while tick-next(iter(self.carriers.values()))[0] > CARRY_MEMORY:
            self.carriers.popitem(last=False)
        # A busy cluster shouldn't spray on every pickup in the same burst.
        if tick-self.last_site.get(site,-SITE_GAP) >= SITE_GAP:
            origin = chip_origin(vein, previous, self.cell, style)
            self.bursts.append(OreChip(tick,style[0],origin))
            self.last_site[site] = tick
        return result

    def _open(self, x, y, visible):
        cave = self.race.cave
        i, j = x//self.cell, y//self.cell
        return (0 <= j < len(cave) and 0 <= i < len(cave[j]) and not cave[j][i]
                and (visible is None or visible(i,j)))

    def draw(self, surface, visual_tick, view, visible=None):
        drawn = 0
        for burst in reversed(self.bursts):
            age = visual_tick-burst.tick
            if age >= CHIP_LIFE or drawn == MAX_BURSTS:
                break
            x, y = burst.position
            if age < 0 or not view.inflate(30,30).collidepoint(x,y) or not self._open(x,y,visible):
                continue
            self._burst(surface,burst,age,visible)
            drawn += 1

    def _burst(self, surface, burst, age, visible):
        x, y = burst.position
        body, light = GEMS[burst.mineral]
        rng = Random(f"ore-chip/{burst.tick}/{x}/{y}")
        stage = age/CHIP_LIFE
        fade = round(238*(1-stage)**.9)
        for i in range(4):
            side = -1 if i % 2 else 1
            pace = rng.uniform(.86,1.4)
            drop = rng.uniform(5.,9.)
            px = x+round(side*(2+pace*age*(1-.31*stage)))
            # An arc off the crystal face, then a small skip along the floor.
            flight = min(1.,age/10)
            py = y+round(drop*flight-sin(flight*pi)*(5-i))
            fragment = ((0,0),(0,1),(1,1))
            if i == 0 and age < 11:
                fragment += ((1,0),(1,2))
            pigment = light if i % 2 else body
            # Clip pixels, not just particle centers, at walls and undiscovered tiles.
            for dx,dy in fragment:
                if self._open(px+dx,py+dy,visible):
                    tile = pg.Rect(px+dx,py+dy,1,1)
                    if not surface.get_clip().collidepoint(tile.topleft):
                        continue
                    base = surface.get_at(tile.topleft)
                    surface.fill(tuple(round(a+(b-a)*fade/255)
                                       for a,b in zip(base,pigment)),tile)

    def draw_carried(self, surface, ant, x, y, heading, visual_tick, visible=None):
        record = self.carriers.get(ant)
        if record is None or not ant.cargo:
            return False
        tick, mineral = record
        age = visual_tick-tick
        if not 0 <= age <= CARRY_MEMORY or not self._open(x,y,visible):
            return False
        body, light = GEMS[mineral]
        fx,fy = cos(heading),sin(heading)
        ox,oy = x+round(9*fx),y+round(9*fy)-2
        pg.draw.polygon(surface,OUTLINE,((ox-5,oy+1),(ox,oy-5),(ox+5,oy-1),(ox+3,oy+4),(ox-3,oy+4)))
        pg.draw.polygon(surface,body,((ox-4,oy+1),(ox,oy-4),(ox+4,oy-1),(ox+2,oy+3),(ox-2,oy+3)))
        pg.draw.polygon(surface,light,((ox-2,oy),(ox,oy-3),(ox+2,oy),(ox,oy+1)))
        # Catch the light once as the loaded worker turns to head home.
        gleam = max(0.,1-abs(age-8)/6) * (.72+.28*abs(fx))
        if gleam > 0:
            shine = tuple(round(v+(255-v)*gleam) for v in light)
            pg.draw.line(surface,shine,(ox-1,oy-1),(ox+1,oy-2),1)
            if gleam > .62:
                pg.draw.line(surface,shine,(ox,oy-3),(ox,oy),1)
        return True
