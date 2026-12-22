"""One contact sheet of all 24 actual hat materials on the existing rig."""
from dataclasses import replace
from pathlib import Path
import pygame as pg
from reel_ant_gen import ant_look
from reel_ant_hats import HATS, HAT_PALETTES
from reel_ant_sprites import layered_sprite

def render():
    pg.init()
    canvas=pg.Surface((900,1764))
    canvas.fill((19,25,32))
    font_path=pg.font.match_font("dejavusans")
    title=pg.font.Font(font_path,42)
    note=pg.font.Font(font_path,20)
    def text(s,loc,font,c=(235,229,209)):
        canvas.blit(font.render(s,True,c),loc)
    text("HAT LAB / 24 COLORWAYS",(28,23),title)
    text("Same colony, same rig, three material palettes per hat",(29,79),note,(160,173,177))
    for row,hat in enumerate(HATS):
        y=126+row*202
        pg.draw.rect(canvas,(29,39,44),(20,y,860,192),border_radius=8)
        pg.draw.rect(canvas,(67,78,79),(20,y,860,192),1,border_radius=8)
        text(hat.replace("-"," ").title(),(35,y+6),note)
        for v,(name,_) in enumerate(HAT_PALETTES[hat]):
            x=45+v*282
            look=replace(ant_look("Gorp"),hat=hat,hat_variant=v)
            # Identical geometry and heading make material changes unambiguous.
            spr=layered_sprite((123,218,171),"warrior",3,-1,density=6,look=look)
            canvas.blit(spr,spr.get_rect(center=(x+134,y+108)))
            native=layered_sprite((123,218,171),"warrior",3,-1,look=look)
            canvas.blit(native,native.get_rect(center=(x+224,y+113)))
            name_s=note.render(name,True,(235,229,209))
            canvas.blit(name_s,name_s.get_rect(center=(x+134,y+171)))
    return canvas

if __name__=="__main__":
    import sys
    pg.image.save(render(),Path(sys.argv[1]))
