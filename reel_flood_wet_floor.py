"""A render-only wet patch on floor the flash flood actually reached."""
from random import Random

import pygame as pg

from reel_flash_flood import WARNING


def wet_floor_alpha(event, point, visual_tick):
    if event.burst_at is None:
        return 0
    if event.fluid is None or point not in event.arrivals:
        return 0
    field=event.fluid
    wave_age=visual_tick-event.burst_at
    if wave_age<0 or not field.frames:return 0
    frame=field.frames[min(int(wave_age),len(field.frames)-1)]
    x,y=point
    j,i=y-field.top,x-field.left
    if not (0<=j<field.height and 0<=i<field.width):return 0
    if frame.last_wet is None or frame.last_wet[j,i]<0:return 0
    if frame.wet[j,i] and visual_tick<event.warned_at+event.duration:return 0
    # Dark rock is revealed as each *individual* tile drains. The film
    # remains for a while, then dries rather than fading the whole wave.
    draw_from=event.burst_at+int(frame.last_wet[j,i])+1
    age=visual_tick-draw_from
    dry_for=113+((x//3)*29+(y//3)*43+x*y)%71+(23 if point in event.deep else 0)
    if not 0 <= age < dry_for:
        return 0
    return round(211*min(1.,age/12.)*(1-age/dry_for)**.72)


class WetFloor:
    def __init__(self):
        self.event = None
        self.tiles = {}

    def draw(self,s,event,visual_tick,cell,terrain,cave,visible=None):
        # This draws directly on the terrain plane, before discovery fog and actors.
        if event.burst_at is None or visual_tick>=event.warned_at+event.duration+207:
            return
        if self.event is not event:
            self.event=event
            self.tiles.clear()
        for x,y in event.arrivals:
            if cave[y][x] or (visible is not None and not visible(x,y)):
                continue
            alpha=wet_floor_alpha(event,(x,y),visual_tick)
            if not alpha:
                continue
            tile=self.tiles.get((x,y))
            if tile is None:
                tile=terrain.subsurface((x*cell,y*cell,cell,cell)).copy()
                # Darkened rock with a cool, broken sheen, not a second blue wave.
                tile.fill((112,155,180),special_flags=pg.BLEND_RGB_MULT)
                rng=Random(f"wet-floor/{x}/{y}")
                if rng.randrange(4)!=0:
                    for _ in range(2):
                        px,py=rng.randrange(1,cell-2),rng.randrange(1,cell-2)
                        tile.fill((8,18,19),(px,py,rng.randrange(1,3),1),
                                  special_flags=pg.BLEND_RGB_ADD)
                self.tiles[x,y]=tile
            tile.set_alpha(alpha)
            s.blit(tile,(x*cell,y*cell))
