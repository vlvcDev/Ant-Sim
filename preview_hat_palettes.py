"""Contact sheet of hat materials on the existing rig."""
from dataclasses import replace
from pathlib import Path
import pygame as pg
from reel_ant_gen import ant_look
from reel_ant_hats import HATS, HAT_PALETTES
from reel_ant_sprites import layered_sprite

def render(hats=HATS):
    pg.init()
    canvas=pg.Surface((900,148+220*len(hats)))
    canvas.fill((19,25,32))
    font_path=pg.font.match_font("dejavusans")
    title=pg.font.Font(font_path,42)
    note=pg.font.Font(font_path,20)
    def text(s,loc,font,c=(235,229,209)):
        canvas.blit(font.render(s,True,c),loc)
    text(f"HAT LAB / {3*len(hats)} COLORWAYS",(28,23),title)
    text("Same colony, same rig, three material palettes per hat",(29,79),note,(160,173,177))
    for row,hat in enumerate(hats):
        y=126+row*220
        pg.draw.rect(canvas,(29,39,44),(20,y,860,210),border_radius=8)
        pg.draw.rect(canvas,(67,78,79),(20,y,860,210),1,border_radius=8)
        text(hat.replace("-"," ").title(),(35,y+6),note)
        for v,(name,_) in enumerate(HAT_PALETTES[hat]):
            x=45+v*282
            look=replace(ant_look("Gorp",hats=False),hat=hat,hat_variant=v)
            # Identical geometry and heading make material changes unambiguous.
            spr=layered_sprite((123,218,171),"warrior",(6 if hat in ("viking","pirate") else 3),-1,density=(5 if hat=="viking" else 6),look=look)
            spr=spr.subsurface(spr.get_bounding_rect())
            canvas.blit(spr,spr.get_rect(center=(x+134,y+107)))
            native=layered_sprite((123,218,171),"warrior",3,-1,look=look)
            canvas.blit(native,native.get_rect(center=(x+224,y+113)))
            name_s=note.render(name,True,(235,229,209))
            canvas.blit(name_s,name_s.get_rect(center=(x+134,y+190)))
    return canvas

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--new",action="store_true",help="show the second eight hats only")
    args=parser.parse_args()
    pg.image.save(render(HATS[8:] if args.new else HATS),args.output)
