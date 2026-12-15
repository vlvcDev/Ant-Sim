"""Seeded skylight on cave floors, composited before the spectator fog."""
from dataclasses import dataclass
from math import ceil, floor
from random import Random

import numpy as np
import pygame as pg


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


@dataclass(frozen=True)
class Shaft:
    x: float
    y: float
    slope: float
    reach: float
    mouth: float
    spill: float
    power: float


def _rock_lips(cave, homes):
    height, width = len(cave), len(cave[0])
    targets = []
    for y in range(4,height-11):
        for x in range(4,width-4):
            if cave[y][x] or not cave[y-1][x]:
                continue
            if cave[y][x-1] or cave[y][x+1] or not (cave[y-1][x-1] or cave[y-1][x+1]):
                continue
            # Favor ledges near starting rooms so fog doesn't hide every beam.
            near = min((abs(x+.5-a)+abs(y-b) for a,b in homes), default=10.)
            if near >= 3.:
                targets.append((x,y,near))
    return targets


def choose_shafts(cave, seed, homes=()):
    """Find a small number of distinct rock lips with room to cast light."""
    rng = Random(f"ant-arena/light-shafts/v1/{seed}")
    height, width = len(cave), len(cave[0])
    targets = _rock_lips(cave,homes)
    rng.shuffle(targets)
    targets.sort(key=lambda point: not 4. <= point[2] <= 13.)
    chosen = []
    count = rng.choice((1,2,2,3))
    for x,y,_ in targets:
        if any((x+.5-s.x)**2+(y-s.y)**2 < 14**2 for s in chosen):
            continue
        slopes = [rng.uniform(.31,.55),-rng.uniform(.31,.55)]
        rng.shuffle(slopes)
        for slope in slopes:
            reach = rng.uniform(9.,13.)
            # Test a corridor of light, not just a pixel-thin diagonal lane.
            for step in range(1,ceil(reach*2)):
                d = step*.5
                tx,ty = int(x+.5+slope*d),int(y+d)
                if (not 1 <= tx < width-1 or ty >= height-1 or cave[ty][tx]
                        or (d > 3 and cave[ty][tx-1] and cave[ty][tx+1])):
                    reach = d-.5
                    break
            if reach >= 7.:
                chosen.append(Shaft(x+.5,y-.015,slope,reach,rng.uniform(.70,1.2),
                                    rng.uniform(1.9,2.9),rng.uniform(.88,1.)))
                break
        if len(chosen) == count:
            break
    return tuple(chosen)


class _Cast:
    def __init__(self, shaft, cave, cell, tint):
        h,w = len(cave),len(cave[0])
        end = shaft.x + shaft.reach*shaft.slope
        left = max(0,floor(min(shaft.x-shaft.mouth,end-shaft.spill)))
        right = min(w,ceil(max(shaft.x+shaft.mouth,end+shaft.spill)))
        top = max(0,floor(shaft.y))
        bottom = min(h,ceil(shaft.y+shaft.reach))
        self.tiles = left,top,right,bottom
        self.origin = left*cell,top*cell
        self.cell = cell
        self.size = (right-left)*cell,(bottom-top)*cell
        px,py = np.ogrid[left*cell:right*cell,top*cell:bottom*cell]
        world_x,world_y = (px+.5)/cell,(py+.5)/cell
        depth = world_y-shaft.y
        along = np.clip(depth/shaft.reach,0.,1.)
        center = shaft.x+shaft.slope*depth
        radius = shaft.mouth+(shaft.spill-shaft.mouth)*along
        side = (world_x-center)/radius
        edge = _ease((1.-np.abs(side))/.52)
        fade = _ease(depth/.85) * _ease((1.-along)/.64)
        # Broad colored light with a brighter, offset core; no opaque overlay
        # and no straight strokes crossing the floor texture.
        core = _ease((.63-np.abs(side+.12))/.54)
        power = (edge*.135+core*.12)*fade*shaft.power
        tint = tuple(round(c*.75+240*.25) for c in tint)
        self.rgb = np.rint(power[:,:,None]*tint).astype(np.uint8)
        # Ray samples begin under the ledge. The shaft can terminate on a new
        # collapse wall, but cannot project across it onto a hidden chamber.
        sx = shaft.x+np.clip(side,-1.,1.)*(shaft.mouth*.7)
        sy = floor(shaft.y)+1.10
        # The bounding box contains penumbra pixels outside the beam. Their
        # coordinates are clipped for the gather; they carry no light.
        x,y = np.broadcast_arrays(world_x,world_y)
        self.rays = tuple((np.clip(((sx+(x-sx)*u)).astype(np.int16)-left,0,right-left-1),
                           np.clip(((sy+(y-sy)*u)).astype(np.int16)-top,0,bottom-top-1))
                          for u in np.linspace(0,1,ceil(shaft.reach*3)+1))
        self.signature = None
        self.visibility = None
        self.surface = pg.Surface(self.size)
        self.floor = None

    def _update_floor(self, cave):
        x0,y0,x1,y1 = self.tiles
        signature = tuple(tuple(row[x0:x1]) for row in cave[y0:y1])
        if signature != self.signature:
            self.signature = signature
            walls = np.asarray(signature,dtype=bool).T
            open_pixels = np.ones(self.size,dtype=bool)
            for x,y in self.rays:
                open_pixels &= ~walls[x,y]
            self.floor = self.rgb*open_pixels[:,:,None]
            lit = np.any(self.floor,axis=2).reshape(x1-x0,self.cell,y1-y0,self.cell)
            xs,ys = np.where(np.any(lit,axis=(1,3)))
            self.lit_tiles = tuple(zip(map(int,xs),map(int,ys)))
            self.visibility = None
    def floor_area(self, cave, threshold=12):
        """Count floor tiles whose mean added channel reaches the given level."""
        self._update_floor(cave)
        x0,y0,x1,y1 = self.tiles
        grid = self.floor.max(axis=2).reshape(x1-x0,self.cell,y1-y0,self.cell)
        return int(np.count_nonzero(grid.mean(axis=(1,3)) >= threshold))

    def draw(self, destination, cave, visible):
        self._update_floor(cave)
        x0,y0,_,_ = self.tiles
        # Rebuild the composited patch only when the local fog has changed.
        shown = tuple((x,y) for x,y in self.lit_tiles
                      if visible is None or visible(x0+x,y0+y))
        if shown != self.visibility:
            self.visibility = shown
            if shown == self.lit_tiles:
                pg.surfarray.blit_array(self.surface,self.floor)
            else:
                self.surface.fill((0,0,0))
                pixels = pg.surfarray.pixels3d(self.surface)
                for x,y in shown:
                    a,b = x*self.cell,y*self.cell
                    area = np.s_[a:a+self.cell,b:b+self.cell]
                    pixels[area] = self.floor[area]
                del pixels
        if shown:
            destination.blit(self.surface,self.origin,special_flags=pg.BLEND_RGB_ADD)


BROAD_TARGET = 50
BROAD_MIN = 38
BROAD_MAX = 62


def choose_broad_shafts(cave, seed, tint, homes=()):
    """Find one or two soft, roughly 50-tile beams after occlusion.

    Score a small raster per candidate against the same ray mask used to draw
    it; raw geometric area would count wall and blocked pixels. Prefer a lip
    used by the narrow profile for an easy comparison when it has room.
    """
    rng = Random(f"ant-arena/broad-light-shafts/v1/{seed}")
    narrow = choose_shafts(cave,seed,homes)
    lips = _rock_lips(cave,homes)
    rng.shuffle(lips)
    lips.sort(key=lambda point: not 4. <= point[2] <= 17.)
    choices = [(s.x,s.y,s.slope) for s in narrow]
    choices += [(x+.5,y-.015,rng.uniform(.26,.55)*rng.choice((-1,1)))
                for x,y,_ in lips[:56]]
    chosen = []
    count = rng.choice((1,2,2))
    for x,y,slope in choices:
        if any((x-other.x)**2+(y-other.y)**2 < 20**2 for other in chosen):
            continue
        best, error = None, float("inf")
        for scale in (.90,1.,1.12,1.24):
            broad = Shaft(x,y,slope,17.8*scale,2.65*scale,5.8*scale,.94)
            area = _Cast(broad,cave,3,tint).floor_area(cave)
            delta = abs(area-BROAD_TARGET)
            if BROAD_MIN <= area <= BROAD_MAX and delta < error:
                best, error = broad, delta
            if delta <= 3 or area > BROAD_MAX:
                break
        if best is not None:
            chosen.append(best)
        if len(chosen) == count:
            break
    return tuple(chosen)


class LightShafts:
    def __init__(self, cave, seed, cell, tint, homes=(), *, broad=False):
        self.shafts = (choose_broad_shafts(cave,seed,tint,homes) if broad
                       else choose_shafts(cave,seed,homes))
        self.casts = tuple(_Cast(shaft,cave,cell,tint) for shaft in self.shafts)

    def draw(self, destination, cave, visible=None):
        for cast in self.casts:
            cast.draw(destination,cave,visible)
