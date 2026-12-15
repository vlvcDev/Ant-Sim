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


def choose_shafts(cave, seed, homes=()):
    """Find a small number of distinct rock lips with room to cast light."""
    rng = Random(f"ant-arena/light-shafts/v1/{seed}")
    height, width = len(cave), len(cave[0])
    targets = []
    for y in range(4,height-11):
        for x in range(4,width-4):
            if cave[y][x] or not cave[y-1][x]:
                continue
            if cave[y][x-1] or cave[y][x+1] or not (cave[y-1][x-1] or cave[y-1][x+1]):
                continue
            # Keep some light near a starting room, not all of it offscreen
            # and under undiscovered fog for the duration of a match.
            near = min((abs(x+.5-a)+abs(y-b) for a,b in homes), default=10.)
            if near < 3.:
                continue
            targets.append((x,y,near))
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

    def draw(self, destination, cave, visible):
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


class LightShafts:
    def __init__(self, cave, seed, cell, tint, homes=()):
        self.shafts = choose_shafts(cave,seed,homes)
        self.casts = tuple(_Cast(shaft,cave,cell,tint) for shaft in self.shafts)

    def draw(self, destination, cave, visible=None):
        for cast in self.casts:
            cast.draw(destination,cave,visible)
