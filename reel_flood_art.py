"""Pixel water, bank bubbles, and a moving crest for Ore Siege spillways."""
from functools import lru_cache

import pygame as pg

from reel_flash_flood import WARNING, FRONT_TICKS, HOLD, DRAIN

WATER = (35, 135, 174)
DEEP = (17, 74, 102)
FOAM = (188, 246, 241)


@lru_cache(maxsize=512)
def water_tile(size, alpha, phase, crest, flow):
    layer = pg.Surface((size,size),pg.SRCALPHA)
    layer.fill((*WATER,alpha))
    for k in range(2):
        x,y = (phase+3*k)%size, (2+4*k+phase//2)%size
        pg.draw.line(layer, (*DEEP,alpha), (x,y), (min(x+2,size-1),y), 1)
        if (phase+k)%3 == 0:
            layer.set_at((x,y),(*FOAM,min(210,alpha+30)))
    if crest:
        dx,dy = flow
        line = ((size-1 if dx>0 else 0,0),(size-1 if dx>0 else 0,size-1)) if dx else (
            (0,size-1 if dy>0 else 0),(size-1,size-1 if dy>0 else 0))
        pg.draw.line(layer,(*FOAM,238),*line,2)
        if dx:
            layer.set_at((size-2 if dx>0 else 1,phase%size),(*FOAM,160))
        else:
            layer.set_at((phase%size,size-2 if dy>0 else 1),(*FOAM,160))
    return layer


def draw_flash_flood(s,event,visual_tick,cell,cave,visible=None):
    age = visual_tick-event.warned_at
    if not 0 <= age < event.duration:
        return

    def open_tile(x,y):
        return not cave[y][x] and (visible is None or visible(x,y))

    if age < WARNING:
        # Plucked pixels rise from the bank before it spills. No giant HUD overlay.
        x,y = event.lane.source
        dx,dy = event.lane.flow
        if open_tile(x,y):
            for k in range(5):
                flick = (int(age)*2+k*4)%cell
                a,b = (x*cell+cell//2+(flick-cell//2)*dx,
                       y*cell+cell//2+(flick-cell//2)*dy)
                pg.draw.rect(s,FOAM if k%2 else WATER,(a-dy*(k-2),b+dx*(k-2),2,2))
        for x,y in event.lane.layers[0]:
            if open_tile(x,y):
                s.blit(water_tile(cell,65,int(age)//3%cell,False,event.lane.flow),(x*cell,y*cell))
        return

    wave = age-WARNING
    drain = max(0.,(wave-event.crest-HOLD)/DRAIN)
    alpha = max(0,round(221*(1-drain)**1.35/16)*16)
    if not alpha:
        return
    for depth,row in enumerate(event.lane.layers):
        incoming = wave-depth*FRONT_TICKS
        if incoming < 0:
            break
        for x,y in row:
            if open_tile(x,y):
                phase = (int(wave)//3+x*5+y*3)%cell
                foam = incoming < FRONT_TICKS+2 and wave<=event.crest+4
                s.blit(water_tile(cell,alpha,phase,foam,event.current[x,y]),(x*cell,y*cell))
