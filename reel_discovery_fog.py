"""Spectator-only, pixel-stepped discovery mask for Ore Siege."""
from math import ceil, hypot

import numpy as np
import pygame as pg

SCAN_TICKS = 4
FADE_TICKS = 12
HIDDEN_ALPHA = 232
FOG_STEPS_PER_TILE = 4
VISION = 4
UNSEEN = -10000

# Precompute the tiles a center-to-center ray crosses. Live terrain can close
# tunnels, so check these coordinates against the current map on first visit.
def _offset_rays():
    for dy in range(-VISION, VISION+1):
        for dx in range(-VISION, VISION+1):
            if dx*dx+dy*dy > VISION*VISION:
                continue
            steps = max(1, ceil(3*hypot(dx,dy)))
            path = tuple(dict.fromkeys((int(.5+i*dx/steps+VISION)-VISION,
                                        int(.5+i*dy/steps+VISION)-VISION)
                                       for i in range(1,steps+1)))
            yield dx, dy, path


_RAYS = tuple(_offset_rays())


class DiscoveryFog:
    def __init__(self, cave, tint, field_size):
        height, width = len(cave), len(cave[0])
        self.dimensions = width, height
        self.tiles = pg.Surface(self.dimensions, pg.SRCALPHA)
        self.tiles.fill((*(round(channel*.52) for channel in tint), HIDDEN_ALPHA))
        self.contour = pg.Surface((width*FOG_STEPS_PER_TILE, height*FOG_STEPS_PER_TILE),
                                  pg.SRCALPHA)
        self.mask = pg.Surface(field_size, pg.SRCALPHA)
        self.visited = set()
        self.revealed_at = np.full(self.dimensions,UNSEEN,dtype=np.int32)
        self.discovered_ore = set()
        self.gate = None
        self.mask_revision = 0
        self._fading = False

    def _visit(self, x, y, cave, tick):
        if (x,y) in self.visited or cave[y][x]:
            return
        self.visited.add((x,y))
        width, height = self.dimensions
        for dx, dy, path in _RAYS:
            u, v = x+dx, y+dy
            if not (1 <= u < width-1 and 1 <= v < height-1):
                continue
            if cave[v][u] or self.revealed_at[u,v] != UNSEEN:
                continue
            if any(cave[y+j][x+i] for i,j in path):
                continue
            self.revealed_at[u,v] = tick
            self._fading = True
            # A revealed passage also lights the rock faces that bound it.
            for a,b in ((u-1,v),(u+1,v),(u,v-1),(u,v+1)):
                if cave[b][a] and self.revealed_at[a,b] == UNSEEN:
                    self.revealed_at[a,b] = tick

    def update(self, race):
        prior, gate = self.gate, race.tick//SCAN_TICKS
        if prior == gate:
            return
        self.gate = gate
        w,h = self.dimensions
        if prior is None:
            for fort in race.forts:
                if fort.home:
                    x,y = map(int,fort.center)
                    self._visit(x,y,race.cave,0)
        for ant in race.ants:
            x,y = int(ant.x),int(ant.y)
            if 1 <= x < w-1 and 1 <= y < h-1:
                self._visit(x,y,race.cave,0 if prior is None else race.tick)
            if ant.worker and ant.site is not None:
                self.discovered_ore.add(ant.site)
        if prior is not None and not self._fading:
            return
        found = self.revealed_at != UNSEEN
        age = np.maximum(0, race.tick-self.revealed_at)
        if prior is None:
            # Starting fort districts are already visible at GO.
            age[found] = FADE_TICKS
            self.revealed_at[found] = -FADE_TICKS
        self._fading = bool(np.any(found & (age < FADE_TICKS)))
        base_alpha = np.where(found, np.maximum(0, FADE_TICKS-age)*HIDDEN_ALPHA//FADE_TICKS,
                              HIDDEN_ALPHA).astype(np.uint8)
        alpha = pg.surfarray.pixels_alpha(self.tiles)
        alpha[:, :] = base_alpha
        del alpha
        # Feather the reveal on a coarse grid, then enlarge without blur so
        # the edge stays in the cave's pixel style. The feather stays on the
        # explored side: unread passages never inherit their neighbor's light.
        pg.transform.smoothscale(self.tiles, self.contour.get_size(), self.contour)
        step = FOG_STEPS_PER_TILE
        alpha = pg.surfarray.pixels_alpha(self.contour)
        np.maximum(alpha, base_alpha.repeat(step, axis=0).repeat(step, axis=1), out=alpha)
        del alpha
        pg.transform.scale(self.contour, self.mask.get_size(), self.mask)
        self.mask_revision += 1

    def tile_visible(self, x, y):
        width, height = self.dimensions
        return 0 <= x < width and 0 <= y < height and self.revealed_at[x, y] != UNSEEN

    def fort_visible(self, fort, tick):
        if fort.home:
            return True
        x, y = map(int, fort.center)
        seen = self.revealed_at[x, y]
        # Let the fog lift around the center before its icon comes in.
        return seen != UNSEEN and tick-seen >= SCAN_TICKS

    def draw(self, surface, origin, race):
        self.update(race)
        surface.blit(self.mask,origin)
