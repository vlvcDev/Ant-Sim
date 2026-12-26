"""Four-second Ore Siege finale, staged on the winning match's last fort."""

from math import atan2, cos, hypot, sin
from random import Random

import pygame as pg

from reel_cinematic import ShotLens

from reel_ant_gen import ant_look
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker, walker_shadow
from reel_timing import FPS, REVEAL
from reel_cutscene_props import dress
from reel_ui import PAPER, bitmap, txt


def final_victory_site(match):
    """Use the finale's actual capture, never a ruined or rival-owned site."""
    owner, = match.leaders()
    for tick, captor, _, index in reversed(match.taken):
        if tick != match.tick:
            break
        if captor == owner and match.forts[index].owner == owner and not match.forts[index].ruined:
            return owner, index
    # A trapped nest can remove the final rival without a successful capture.
    # Raise the banner at a won fort that still exists, or at the home fort.
    for _, captor, _, index in reversed(match.taken):
        if captor == owner and match.forts[index].owner == owner and not match.forts[index].ruined:
            return owner, index
    held = [i for i,f in enumerate(match.forts) if f.owner == owner and not f.ruined]
    return owner, max(held, key=lambda i: match.forts[i].home)


def pole_at(t):
    lift = smoothstep(clamped((t-.14)/1.91))
    age = max(0.,t-2.05)
    angle = 1.23*(1-lift) - .10*sin(age*13)*max(0.,1-age/.52)
    foot = (128, 325)
    tip = (foot[0]+147*sin(angle), foot[1]-147*cos(angle))
    return foot, tip, lift


class FortVictory:
    def __init__(self, palette, name, color, *, main_fort, look=None):
        self.name = name
        self.look = ant_look(name) if look is None else look
        self.color = color
        self.dark = mix(palette.shadow, INK, .63)
        self.stone = mix(palette.rock, self.dark, .18)
        self.floor = mix(palette.floor, self.dark, .36)
        self.edge = mix(palette.edge, PAPER, .24)
        self.lens = ShotLens("victory")
        self.canvas = pg.Surface((W,H)).convert()
        self.fort = self._build_fort(main_fort)
        rng = Random(4864)
        self.motes = tuple((rng.randrange(51,220), rng.randrange(176,420),
                            rng.random()*6.28, rng.randrange(1,3)) for _ in range(22))

    def _build_fort(self, main):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        # A low view of the same recessed doorway and stepped stone rim.
        poly(s,mix(self.dark,self.edge,.12),((20,257),(64,172),(105,153),(178,153),
                                            (218,167),(252,251),(240,392),(16,397)))
        poly(s,self.floor,((0,348),(66,289),(145,276),(210,296),(270,335),(270,480),(0,480)))
        glow(s,(134,253),86,self.color,.68)
        for ledge in (((0,143),(38,153),(51,198),(32,248),(45,276),(24,320),(0,356)),
                      ((270,130),(237,158),(222,204),(247,249),(226,276),(244,307),(270,337))):
            poly(s,self.stone,ledge)
            pg.draw.lines(s,mix(self.stone,self.edge,.27),False,ledge[1:6],2)

        base = ((27,379),(46,325),(75,309),(93,290),(175,287),(196,302),(231,321),
                (245,360),(225,393),(100,416),(55,407))
        poly(s,self.dark,[(x+5,y+7) for x,y in base])
        poly(s,mix(self.stone,self.floor,.38),base)
        top = ((55,339),(69,310),(98,303),(109,282),(160,270),(193,284),
               (212,312),(202,327),(181,342),(80,360))
        if not main:
            top = tuple((round(134+(x-134)*.87),round(341+(y-341)*.82)) for x,y in top)
        poly(s,mix(self.stone,self.dark,.55),[(x,y+13) for x,y in top])
        poly(s,mix(self.stone,self.edge,.28),top)
        pg.draw.lines(s,mix(self.stone,self.edge,.56),False,top[1:6],2)
        for slab in (
            ((59,343),(85,336),(91,350),(78,365),(57,366)),
            ((85,308),(104,301),(119,305),(116,317),(97,330),(83,325)),
            ((149,277),(177,276),(189,285),(173,297),(147,293)),
            ((191,300),(206,306),(213,320),(198,331),(179,328)),
        ):
            poly(s,mix(self.stone,self.edge,.35),slab)
        entry=((94,365),(99,339),(115,325),(143,318),(168,324),(176,345),(166,358),(107,374))
        poly(s,mix(self.stone,self.edge,.42),entry)
        poly(s,self.dark,((102,365),(108,343),(123,332),(144,329),(162,335),(166,346),(157,355)))
        pg.draw.lines(s,mix(self.color,self.stone,.53),False,
                      ((100,338),(115,325),(143,318),(166,323)),2)
        for seam in (
            ((8,408),(56,389),(87,396),(120,392)),
            ((67,435),(111,428),(144,436),(213,420),(265,426)),
            ((153,386),(191,371),(223,378),(248,364)),
        ):
            pg.draw.lines(s,mix(self.floor,self.dark,.68),False,seam,2)
        rng = Random(3718)
        for _ in range(206):
            x,y=rng.randrange(W),rng.randrange(150,H)
            s.fill(mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.035,.16)),
                   (x,y,rng.randrange(2,8),rng.randrange(1,3)))
        dress(s, (
            ('fern', 28, 321, 1.12), ('caps', 242, 343, 1.04),
            ('scree', 25, 392, 1.14), ('scree', 245, 397, 1.02),
            ('bones', 48, 443, 1.17), ('fern', 227, 443, 1.42),
            ('caps', 202, 451, 0.83),
        ), self.stone, self.edge, self.dark, 3719)
        return s

    def _flag(self, s, foot, tip, t, lift):
        fx,fy=foot
        tx,ty=tip
        length=hypot(tx-fx,ty-fy)
        ux,uy=(tx-fx)/length,(ty-fy)/length
        # Cloth is anchored to the pole, not the camera; weighted free edge.
        mast=(tx-ux*7,ty-uy*7)
        nx,ny=-uy,ux
        extent=27+57*lift
        def corner(u,v):
            wave=u*(4*sin(t*8-u*7)+1.4*sin(t*15-u*11))
            return (mast[0]+nx*extent*u-ux*(34*v+wave),
                    mast[1]+ny*extent*u-uy*(34*v+wave))
        grid=(0.,.20,.43,.66,.84,1.)
        upper=[corner(u,0) for u in grid]
        lower=[corner(u,1) for u in grid]
        poly(s,INK,(*upper,*reversed(lower)))
        for i,u in enumerate(grid[:-1]):
            far=grid[i+1]
            band=(.18,.08,.31,.12,.22)[i]
            poly(s,mix(self.color,self.dark,band),
                 (corner(u,.06),corner(far,.06),corner(far,.94),corner(u,.94)))
        pg.draw.lines(s,mix(self.color,PAPER,.54),False,upper,2)
        if lift>.42:
            # Ant-colony banner, not a real flag. One small stitched diamond.
            corners=(corner(.49,.25),corner(.60,.5),corner(.49,.75),corner(.38,.5))
            poly(s,mix(self.color,PAPER,.66),corners)
            poly(s,mix(self.color,self.dark,.28),(corner(.49,.39),corner(.54,.5),
                                                 corner(.49,.62),corner(.45,.5)))
        a,b = tuple(map(round,foot)),tuple(map(round,tip))
        pg.draw.line(s,INK,a,b,6)
        pg.draw.line(s,mix(self.edge,PAPER,.11),(a[0]-1,a[1]),(b[0]-1,b[1]),3)
        pg.draw.circle(s,mix(self.edge,PAPER,.31),b,3)

    def draw(self, target, frame):
        t=max(0,min(REVEAL*FPS-1,frame))/FPS
        s=self.canvas
        s.blit(self.fort,(0,0))
        for x,y,phase,sz in self.motes:
            xx,yy=round(x+5*sin(t*.72+phase)),round(y-t*3+2*sin(t+phase))
            s.fill(mix(s.get_at((xx,yy))[:3],self.edge,.23),(xx,yy,sz,1))
        foot,tip,lift=pole_at(t)
        reach=tuple((foot[0]+(tip[0]-foot[0])*part,foot[1]+(tip[1]-foot[1])*part)
                    for part in (.13,.26,.35))
        # The cast shadows are laid down before the three ants and flag.
        helpers = []
        for i,(gx,gy) in enumerate(reach[1:]):
            x=gx+(12 if i == 0 else 22)
            y=gy+17+i*4
            helpers.append(((x,y),1.60+i*.10,atan2((gy-y)/.68,gx-x)))
        gx,gy=reach[0]
        x,y=gx-21,gy+14
        heading=atan2((gy-y)/.68,gx-x)
        for center,size,_ in (*helpers,((x,y),2.22,heading)):
            walker_shadow(s,center,size)
        for i,(center,size,bearing) in enumerate(helpers):
            walker(s,center,size,bearing,23*lift+i,
                   mix(self.color,self.stone,.27+i*.08),planted=t>2.10,look=self.look,shadow=False)
        self._flag(s,foot,tip,t,lift)
        walker(s,(x,y),2.22,heading,24*lift,self.color,planted=t>2.10,look=self.look,shadow=False)
        for i,(gx,gy) in enumerate(reach):
            side=-1 if i==0 else 1
            pg.draw.line(s,INK,(round(gx+side*8),round(gy+7)),(round(gx),round(gy)),4)
            pg.draw.line(s,mix(self.color,self.stone,.22),
                         (round(gx+side*6),round(gy+5)),(round(gx),round(gy)),2)
        # Keep lettering on the glass, not on the shaking stage.
        def title(frame):
            pg.draw.line(frame,self.color,(35,83),(235,83),2)
            bitmap(frame,"VICTORY",53,96,4,PAPER)
            txt(frame,self.name,135,132,24,self.color,align="center",max_width=202)
        self.lens.present(s,target,t,overlay=title)
