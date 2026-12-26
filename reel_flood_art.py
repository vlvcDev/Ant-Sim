"""Pond-colored floodwater, with foam only between wet and advancing tiles."""
from collections import deque
from random import Random
from math import sin

import pygame as pg
import numpy as np

from reel_flash_flood import CARDINAL, WARNING
from reel_pool import tint_pool_floor
from reel_flood_fluid import flow_for
from reel_flood_surface import FloodSurface
from reel_pond_wake import (LOCAL_WAKE_SPACING, MAX_PER_TICK, MAX_WAKES,
                            STEP_TICKS, WAKE_TICKS, ripple_stamp)

FOAM = (179, 232, 226)
SPRAY_LIFE = 15
SPRAY_LIMIT = 18


def foam_edges(wet, legal):
    """Trace the physical wet/dry interface, not the scripted route."""
    for x,y in sorted(wet):
        for dx,dy in CARDINAL:
            nxt=x+dx,y+dy
            if nxt in legal and nxt not in wet:
                yield x,y,dx,dy


def wet_points(event, frame):
    field=event.fluid
    return {p for p in event.arrivals if field.water_at(p,frame)}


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


def spray_packets(event, cell, frame, tick):
    """Droplets emitted from the physical advancing front on this solver tick."""
    wet=wet_points(event,frame)
    field=event.fluid
    edges=[edge for edge in foam_edges(wet,event.arrivals)
           if (first:=field.arrival_at(edge[:2],frame)) is not None
           and 0<=tick-first<4]
    rng=Random(f"ore-flood-spray/v2/{event.warned_at}/{tick}")
    rng.shuffle(edges)
    packets=[]
    for x,y,dx,dy in edges[:min(SPRAY_LIMIT, (len(edges)+2)//3)]:
        start,end=edge_line(x,y,dx,dy,cell)
        for _ in range(2):
            along=rng.uniform(.16,.86)
            px,py=(a+(b-a)*along for a,b in zip(start,end))
            packets.append((tick,x,y,dx,dy,px,py,rng.uniform(.35,1.15),
                            rng.uniform(-.85,.85),rng.uniform(1.7,3.3),rng.randrange(1,4)))
    # Actual incoming wall flux drives reflected spray away from the
    # rock, not a decorative particle at every boundary pixel.
    if frame.impacts is not None:
        hits=[]
        for x,y in wet:
            j,i=y-field.top,x-field.left
            for n,(dx,dy) in enumerate(((-1,0),(1,0),(0,-1),(0,1))):
                force=float(frame.impacts[n,j,i])
                if force>.05:
                    hits.append((force,x,y,dx,dy))
        for force,x,y,dx,dy in sorted(hits,reverse=True)[:9]:
            start,end=edge_line(x,y,dx,dy,cell)
            for _ in range(min(5,2+int(force*8))):
                along=rng.uniform(.08,.92)
                px,py=(a+(b-a)*along for a,b in zip(start,end))
                packets.append((tick,x,y,-dx,-dy,px-dx,py-dy,
                                rng.uniform(.8,1.55)+min(.8,force*.5),
                                rng.uniform(-1.1,1.1),rng.uniform(2.1,4.2),
                                rng.randrange(1,4)))
    return tuple(packets)


def draw_spray(s, packets, wave, cell, open_tile):
    for when,x,y,dx,dy,px,py,forward,side,lift,size in packets:
        age=wave-when
        if age<0:
            break
        if age>=SPRAY_LIFE or not (open_tile(x,y) and open_tile(x+dx,y+dy)):
            continue
        travel=age*(1-age*.028)
        xx=round(px+(forward*dx-side*dy)*travel)
        yy=round(py+(forward*dy+side*dx)*travel-max(0,age*(lift-.23*age)))
        tx,ty=xx//cell,yy//cell
        if not open_tile(tx,ty):
            continue
        if any(not open_tile(int(px+(xx-px)*f)//cell,int(py+(yy-py)*f)//cell)
               for f in (.25,.5,.75)):
            continue
        white = tuple(round(a+(b-a)*(1-age/SPRAY_LIFE))
                      for a,b in zip((139,200,202),(249,255,252)))
        # Never write across a bank or into a fogged tile at the edge of a pixel dash.
        wide = min(size,(tx+1)*cell-xx)
        pg.draw.rect(s,white,(xx,yy,wide,1))


class FloodPainter:
    def __init__(self, *, spray=False):
        self.event = None
        self.tiles = {}
        self.spray = spray
        self.packets = []
        self.spray_tick = -1
        self.skin = None
        self.ripples = deque(maxlen=MAX_WAKES)
        self.ripple_last = {}
        self.ripple_bins = {}

    def draw(self,s,event,visual_tick,cell,terrain,cave,visible=None,*,ants=(),ant_poses=None):
        age = visual_tick-event.warned_at
        if not 0 <= age < event.duration:
            return

        def open_tile(x,y):
            return (0 <= y < len(cave) and 0 <= x < len(cave[y]) and not cave[y][x]
                    and (visible is None or visible(x,y)))

        if age < WARNING:
            x,y = event.lane.source
            if open_tile(x,y):
                dx,dy = event.lane.flow
                pg.draw.line(s,(112,177,177),*edge_line(x,y,dx,dy,cell))
            return

        if self.event is not event:
            self.event = event
            self.tiles.clear()
            self.packets = []
            self.spray_tick=-1
            self.skin = None
            self.ripples.clear()
            self.ripple_last.clear()
            self.ripple_bins.clear()
        wave = age-WARNING
        # Actual depth and recession replace the old synchronized fade.
        fade=1.
        flow=flow_for(event,wave,lambda x,y:0<=y<len(cave) and 0<=x<len(cave[y]) and not cave[y][x])
        if self.skin is None:self.skin=FloodSurface(event.fluid,cell,terrain)
        field=event.fluid
        wet=wet_points(event,flow)
        filtered=self.skin.filtered_fields(flow,wave)
        smooth_depth,smooth_u,smooth_v=filtered
        shading=self.skin.surface(flow,wave,fade,filtered)
        for x,y in sorted(wet):
            if not open_tile(x,y):
                continue
            tile = self.tiles.get((x,y))
            if tile is None:
                tile = terrain.subsurface((x*cell,y*cell,cell,cell)).copy()
                tint_pool_floor(tile)
                self.tiles[x,y] = tile
            # A stable tint keeps the whole surge visually connected.
            # The first film settles rapidly; the solver never pumps opacity.
            first=field.arrival_at((x,y),flow)
            j,i=y-field.top,x-field.left
            settled=min(1.,max(0.,(wave-first)/5.))
            depth_gain=min(1.,max(0.,(float(flow.depth[j,i])-.065)/.38))
            # Fresh advancing film is slightly more visible than retreating
            # thin water; fully flooded ground exactly matches the pond tint.
            if wave<field.source_end and wave-first<3:
                depth_gain=max(.44,depth_gain)
            alpha=round((220+35*settled)*depth_gain)
            tile.set_alpha(alpha)
            s.blit(tile,(x*cell,y*cell))
            area=pg.Rect(x*cell,y*cell,cell,cell)
            s.blit(shading,area,area.move(-self.skin.box.x,-self.skin.box.y))
        for edge in foam_edges(wet,event.arrivals):
            x,y,dx,dy = edge
            if open_tile(x,y) and open_tile(x+dx,y+dy):
                first=field.arrival_at((x,y),flow)
                if wave-first>12:continue
                bend = bend_side(edge,event.current[x,y],cave)
                j,i=y-field.top,x-field.left
                pressure=float(smooth_depth[j,i])
                impulse=abs(float(smooth_u[j,i])*dx+float(smooth_v[j,i])*dy)
                # Foam has a narrow white edge and a rough pressure-driven
                # shoulder. Strong, fast cells kick up thicker froth.
                lay=pg.Surface((cell,cell),pg.SRCALPHA)
                max_depth=max(2,min(cell-1,round(3+pressure*.58+impulse*5)))
                for k in range(cell):
                    jitter=.50+.50*sin(k*.53+x*.8+y*.73)
                    w=max(1,round(max_depth*(.42+.58*jitter)))
                    for n in range(1,w):
                        if dx:px,py=(cell-1-n if dx>0 else n),k
                        else:px,py=k,(cell-1-n if dy>0 else n)
                        alpha=round((1-n/(w+.1))*212*fade)
                        lay.set_at((px,py),(*FOAM,alpha))
                s.blit(lay,(x*cell,y*cell))
                draw_crest(s,edge,cell,bend,min(1.,(wave-first)/4.))
        # Bank splash uses measured normal momentum, and leaves an
        # attached pale shoulder behind while the surface tracer rebounds.
        if flow.impacts is not None:
            for x,y in sorted(wet):
                if not open_tile(x,y):continue
                j,i=y-field.top,x-field.left
                hits=flow.impacts[:,j,i].copy()
                for tick in range(max(0,int(wave)-4),int(wave)):
                    if tick<len(field.frames):
                        hits=np.maximum(hits,field.frames[tick].impacts[:,j,i]*(.78**(wave-tick)))
                lay=pg.Surface((cell,cell),pg.SRCALPHA)
                for n,(dx,dy) in enumerate(((-1,0),(1,0),(0,-1),(0,1))):
                    force=float(hits[n])
                    if force<.035:continue
                    tx,ty=x+dx,y+dy
                    if not (0<=ty<len(cave) and 0<=tx<len(cave[ty]) and cave[ty][tx]):continue
                    width=min(cell-1,max(2,round(2+force*14)))
                    for k in range(cell):
                        shape=.70+.30*sin(k*.53+x*.73+y*.41)
                        length=max(1,round(width*shape))
                        for d in range(length):
                            px,py=((cell-1-d if dx>0 else d),k) if dx else (k,(cell-1-d if dy>0 else d))
                            alpha=round(min(220,force*950)*(1-d/(length+.5))*fade)
                            lay.set_at((px,py),(*FOAM,alpha))
                s.blit(lay,(x*cell,y*cell))
        if self.spray:
            # Each solver tick produces a deterministic set, independent
            # of video frame rate and whether the camera is slowed down.
            for tick in range(self.spray_tick+1,min(int(wave)+1,len(field.frames))):
                self.packets.extend(spray_packets(event,cell,field.frames[tick],tick))
                self.spray_tick=tick
            draw_spray(s,self.packets,wave,cell,open_tile)
        # Footfall-like circular pulses originate at actual living, carried
        # ants. A pulse stays at its water position rather than following its
        # ant; old pulses fade even if the ant dies or moves away.
        tick=int(wave)
        while self.ripples and wave-self.ripples[0][0]>=WAKE_TICKS:
            self.ripples.popleft()
        carried=event.carried
        live=set(ants) if carried else ()
        self.ripple_last={a:t for a,t in self.ripple_last.items()
                          if a in live and a in carried}
        self.ripple_bins={p:t for p,t in self.ripple_bins.items()
                          if tick-t<LOCAL_WAKE_SPACING}
        emitted=sum(when==tick for when,_,_ in self.ripples)
        for ant in carried:
            if emitted>=MAX_PER_TICK:break
            if ant not in live or tick-self.ripple_last.get(ant,-STEP_TICKS)<STEP_TICKS:
                continue
            ax,ay=ant_poses.get(ant,(ant.x,ant.y)) if ant_poses is not None else (ant.x,ant.y)
            x,y=int(ax),int(ay)
            if (x,y) in self.ripple_bins or (x,y) not in wet or not open_tile(x,y):
                continue
            j,i=y-field.top,x-field.left
            if flow.depth[j,i]<.25:continue
            self.ripples.append((tick,ax*cell,ay*cell))
            self.ripple_last[ant]=tick
            self.ripple_bins[x,y]=tick
            emitted+=1
        for when,px,py in self.ripples:
            if (int(px//cell),int(py//cell)) not in wet or not open_tile(int(px//cell),int(py//cell)):
                continue
            result=ripple_stamp(wave-when,cell)
            if result is None:continue
            stamp,extent=result
            rect=stamp.get_rect(topleft=(round(px)-extent,round(py)-extent))
            for ty in range(rect.top//cell,(rect.bottom-1)//cell+1):
                for tx in range(rect.left//cell,(rect.right-1)//cell+1):
                    if (tx,ty) not in wet or not open_tile(tx,ty):continue
                    area=rect.clip(pg.Rect(tx*cell,ty*cell,cell,cell))
                    s.blit(stamp,area,area.move(-rect.x,-rect.y))
