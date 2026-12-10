"""Pond-colored floodwater, with foam only between wet and advancing tiles."""
import pygame as pg

from reel_flash_flood import CARDINAL, WARNING, FRONT_TICKS, HOLD, DRAIN
from reel_pool import tint_pool_floor

FOAM = (179, 232, 226)


def foam_edges(arrivals, layers_wet):
    """Edges of water still advancing, not shoreline or interior streaks."""
    for (x,y),depth in arrivals.items():
        if depth > layers_wet:
            continue
        for dx,dy in CARDINAL:
            later = arrivals.get((x+dx,y+dy))
            if later is not None and later > layers_wet:
                yield (x,y,dx,dy)


def edge_line(x,y,dx,dy,size):
    left,top = x*size,y*size
    if dx:
        tx = left+(size-1 if dx > 0 else 0)
        return (tx,top),(tx,top+size-1)
    ty = top+(size-1 if dy > 0 else 0)
    return (left,ty),(left+size-1,ty)


class FloodPainter:
    def __init__(self):
        self.event = None
        self.tiles = {}

    def draw(self,s,event,visual_tick,cell,terrain,cave,visible=None):
        age = visual_tick-event.warned_at
        if not 0 <= age < event.duration:
            return

        def open_tile(x,y):
            return not cave[y][x] and (visible is None or visible(x,y))

        if age < WARNING:
            x,y = event.lane.source
            if open_tile(x,y):
                dx,dy = event.lane.flow
                pg.draw.line(s,(112,177,177),*edge_line(x,y,dx,dy,cell))
            return

        if self.event is not event:
            self.event = event
            self.tiles.clear()
        wave = age-WARNING
        layers_wet = int(wave//FRONT_TICKS)
        drain = max(0.,(wave-event.crest-HOLD)/DRAIN)
        alpha = max(0,round(225*(1-drain)**1.3))
        if not alpha:
            return
        for (x,y),depth in event.arrivals.items():
            if depth > layers_wet or not open_tile(x,y):
                continue
            tile = self.tiles.get((x,y))
            if tile is None:
                tile = terrain.subsurface((x*cell,y*cell,cell,cell)).copy()
                tint_pool_floor(tile)
                self.tiles[x,y] = tile
            tile.set_alpha(alpha)
            s.blit(tile,(x*cell,y*cell))
        for x,y,dx,dy in foam_edges(event.arrivals,layers_wet):
            if open_tile(x,y) and not cave[y+dy][x+dx]:
                pg.draw.line(s,FOAM,*edge_line(x,y,dx,dy,cell),1)
