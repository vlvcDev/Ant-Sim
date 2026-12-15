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


def bend_side(edge, current, cave):
    """Return the end of a turning crest that meets the inside wall."""
    x, y, dx, dy = edge
    ux, uy = current
    if ux*dx + uy*dy:
        return 0  # This front is still moving straight.
    wx, wy = x+ux, y+uy
    if (0 <= wy < len(cave) and 0 <= wx < len(cave[wy]) and cave[wy][wx]):
        return (uy if dx else ux)
    return 0


def draw_crest(surface, edge, size, bend, phase):
    """Widen the attached foam only at the wall, never across the water."""
    x, y, dx, dy = edge
    start, end = edge_line(x, y, dx, dy, size)
    pg.draw.line(surface, FOAM, start, end)
    if not bend or size < 2:
        return
    # Hold a compact, stepped wedge on the moving edge. As the front leaves
    # this tile the wedge goes with it, so it never becomes a shoreline or wake.
    tip = end if bend > 0 else start
    tx, ty = (0, -bend) if dx else (-bend, 0)
    depth = min(size, 2+round(3*(1-abs(2*phase-1))))
    length = min(size, 2*depth)
    for i in range(length):
        width = max(1, depth-i//2)
        px, py = tip[0]+tx*i, tip[1]+ty*i
        pg.draw.line(surface, FOAM, (px,py),
                     (px-dx*(width-1),py-dy*(width-1)))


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
        phase = (wave % FRONT_TICKS)/FRONT_TICKS
        # Small foam rings mark where an ant went under. They fade into the
        # water, with no persistent marks or extra HUD elements.
        for tick,x,y,_ in reversed(event.drowned):
            loss_age = visual_tick-tick
            if loss_age >= 12:
                break
            if loss_age < 0 or not open_tile(int(x),int(y)):
                continue
            radius = max(2, round(cell*(.20+loss_age*.062)))
            at = round(x*cell),round(y*cell)
            foam = pg.Surface((2*radius+3,2*radius+3),pg.SRCALPHA)
            pg.draw.circle(foam,(*FOAM,round(205*(1-loss_age/12))),
                           (radius+1,radius+1),radius,max(1,3-round(loss_age/5)))
            s.blit(foam,(at[0]-radius-1,at[1]-radius-1))
        for edge in foam_edges(event.arrivals,layers_wet):
            x,y,dx,dy = edge
            if open_tile(x,y) and open_tile(x+dx,y+dy):
                bend = bend_side(edge,event.current[x,y],cave)
                draw_crest(s,edge,cell,bend,phase)
