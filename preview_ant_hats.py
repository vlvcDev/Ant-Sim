"""Render the hat options on the real Ore Siege rig without changing defaults."""
from dataclasses import replace
from pathlib import Path
import pygame as pg
from reel_ant_gen import ant_look
from reel_ant_hats import HATS
from reel_ant_sprites import layered_sprite

def render():
    pg.init()
    screen = pg.Surface((900,176+306*((len(HATS)+1)//2)))
    screen.fill((19,25,32))
    font_path = pg.font.match_font("dejavusans")
    title = pg.font.Font(font_path,48)
    label = pg.font.Font(font_path,28)
    meta = pg.font.Font(font_path,20)
    def caption(t, pos, font, col=(235,229,209)):
        screen.blit(font.render(t,True,col),pos)
    caption("ORE SIEGE / HAT LAB",(30,24),title)
    caption(f"{len(HATS)} headwear prototypes • existing stacked ant rig",(32,89),meta,(160,173,177))
    names=tuple(hat.replace("-"," ").title() for hat in HATS)
    coat=(123,218,171)
    for i,hat in enumerate(HATS):
        x,y=28+i%2*430,144+i//2*306
        pg.draw.rect(screen,(29,39,44),(x,y,414,288),border_radius=8)
        pg.draw.rect(screen,(67,78,79),(x,y,414,288),1,border_radius=8)
        caption(f"{i+1:02d}   {names[i]}",(x+15,y+12),label)
        look=replace(ant_look("Gorp",hats=False),hat=hat)
        for j,(facing,pose) in enumerate(((3,-1),(18,1))):
            # Pixel corners retained; same rig, different angles.
            sprite=layered_sprite(coat,"warrior",facing,pose,density=6,look=look)
            bounds=sprite.get_bounding_rect()
            surface=sprite.subsurface(bounds)
            screen.blit(surface,surface.get_rect(center=(x+109+j*195,y+141)))
        caption("Zoomed-in rig",(x+15,y+234),meta,(154,168,172))
        # Direct native sprites demonstrate how much reads at gameplay size.
        for j,facing in enumerate((0,4,8,12,16,20)):
            sprite=layered_sprite(coat,"warrior",facing,1,look=look)
            screen.blit(sprite,sprite.get_rect(center=(x+204+j*31,y+249)))
    return screen

if __name__=="__main__":
    import sys
    pg.image.save(render(),Path(sys.argv[1]))
