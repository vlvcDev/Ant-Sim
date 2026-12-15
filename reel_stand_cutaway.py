"""Hold the Line: a low, continuous shot before the Ore Siege shockwave."""

from math import atan2, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_cutscene_props import dress
from reel_timing import FPS

PAPER = (247, 240, 210)


def path_phase(t, start, duration):
    phase = clamped((t-start)/duration)
    return smoothstep(phase), phase in (0.,1.)


class LastStandCutaway:
    """Frame the real sides at their last held site; the match owns the impact."""

    def __init__(self, palette, defender, attacker, *, defenders, main_fort):
        self.defender = defender
        self.attacker = attacker
        self.dark = mix(palette.shadow, INK, .58)
        self.floor = mix(palette.floor, self.dark, .21)
        self.stone = mix(palette.rock, self.dark, .14)
        self.edge = mix(palette.edge, PAPER, .23)
        self.defenders = max(1,min(3,defenders))
        self.canvas = pg.Surface((W,H)).convert()
        self.set = self._fort(main_fort)
        self.light = pg.Surface((W,H),pg.SRCALPHA)
        rng = Random(11301)
        self.grit = tuple((rng.randrange(24,247),rng.randrange(180,407),
                           rng.uniform(0.,6.28),rng.randrange(1,3)) for _ in range(33))

    def _fort(self, main_fort):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        # Tunnel silhouette and stepped rock frame, not a separate backdrop decal.
        poly(s,mix(self.dark,self.stone,.44),
             ((6,254),(25,149),(75,105),(185,91),(240,133),(269,246),(269,360),(0,355)))
        poly(s,mix(self.dark,self.edge,.20),
             ((54,224),(57,167),(101,129),(170,119),(213,163),(225,254),(44,258)))
        poly(s,self.floor,((0,334),(52,289),(93,260),(164,258),(220,285),
                           (269,316),(269,480),(0,480)))
        glow(s,(134,252),101,self.defender,.52)
        walls = (
            ((0,14),(49,14),(78,68),(58,122),(55,163),(31,187),(42,222),(21,258),(0,278)),
            ((270,14),(215,14),(197,46),(224,99),(217,145),(243,171),(235,213),(254,254),(270,269)),
        )
        for points in walls:
            poly(s,self.stone,points)
            pg.draw.lines(s,mix(self.stone,self.edge,.44),False,points[2:-1],2)
        for points in (
            ((0,46),(32,41),(51,71),(28,100),(0,105)),
            ((0,139),(29,127),(42,160),(21,185),(0,176)),
            ((234,48),(270,50),(270,117),(250,108)),
            ((252,177),(270,157),(270,226),(252,214)),
        ):
            poly(s,mix(self.stone,self.edge,.16),points)

        lip_y = 0 if main_fort else 18
        opening = ((61,247),(60,183+lip_y),(73,153+lip_y),(110,140+lip_y),
                   (164,144+lip_y),(193,159+lip_y),(211,183+lip_y),(211,252),
                   (189,266),(81,267))
        poly(s,self.dark,((37,278),(53,249),(89,228),(171,221),(207,240),
                          (237,267),(214,294),(89,305)))
        poly(s,mix(self.floor,self.edge,.28),
             ((38,272),(66,244),(106,226),(173,226),(213,242),(227,266),
              (211,276),(87,291)))
        poly(s,mix(self.stone,self.edge,.35),opening)
        pg.draw.lines(s,mix(self.edge,self.stone,.35),False,opening[1:7],3)
        poly(s,INK,((92,249),(90,194+lip_y),(104,176+lip_y),(130,165+lip_y),
                     (162,172+lip_y),(178,191+lip_y),(180,240),(163,252),(112,254)))
        for a,b in (((67,205),(89,201)),((111,157+lip_y),(115,171+lip_y)),
                    ((189,193),(207,200)),((186,231),(212,224))):
            pg.draw.line(s,self.dark,a,b,2)
        pg.draw.lines(s,mix(self.defender,self.stone,.65),False,
                      ((103,185+lip_y),(130,168+lip_y),(159,174+lip_y)),2)
        for seam in (((8,357),(44,338),(69,341),(84,316)),
                     ((42,388),(70,382),(100,384),(128,363),(155,362)),
                     ((143,440),(179,406),(222,404),(267,378)),
                     ((224,292),(225,321),(251,362),(267,369))):
            pg.draw.lines(s,mix(self.floor,self.dark,.61),False,seam,2)
        rng = Random(11303)
        for _ in range(186):
            x,y=rng.randrange(270),rng.randrange(44,470)
            shade=mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.06,.20))
            s.fill(shade,(x,y,rng.randrange(1,6),rng.randrange(1,3)))
        dress(s,(("caps",43,285,1.0),("scree",220,285,1.12),("fern",26,371,1.32),
                 ("scree",234,343,1.2),("bones",205,445,1.31),("fern",247,458,1.39),
                 ("scree",38,436,1.44)),self.stone,self.edge,self.dark,11307)
        return s

    def draw(self, target, frame):
        t = max(0,min(FRAMES-1,frame))/FPS
        s = self.canvas
        s.blit(self.set,(0,0))
        gather = smoothstep(clamped((t-1.58)/2.39))
        pulse = gather*(.87+.13*sin(t*8))
        self.light.fill((0,0,0,0))
        tint = mix(self.defender,PAPER,.53)
        # Two stone seams light inward; the actual expanding ring is saved
        # for the next live frame, so the audience sees the push only once.
        for seam in (((25,352),(59,334),(82,309),(119,294),(132,277)),
                     ((239,352),(210,335),(190,317),(158,304),(136,278))):
            points = seam[-max(2,round(1+4*gather)):]
            if gather > .07:
                pg.draw.lines(self.light,(*self.defender,round(138*pulse)),False,points,4)
                pg.draw.lines(self.light,(*tint,round(228*pulse)),False,points,1)
        s.blit(self.light,(0,0))
        if pulse > .12:
            glow(s,(135,280),round(36+37*gather),tint,pulse*1.58)

        actors = []
        # Defenders step out of the recess and visibly plant; attackers close
        # from foreground lanes, stopping just short of the fortified step.
        spots = ((134,274),(99,282),(168,280))[:self.defenders]
        for i,(tx,ty) in enumerate(spots):
            start = (132+(i%2)*5,230+8*i)
            u,planted = path_phase(t,.40+i*.18,1.26)
            actors.append((start[0]+(tx-start[0])*u,start[1]+(ty-start[1])*u,
                           1.60 if i == 0 else 1.44,atan2((ty-start[1])/.68,tx-start[0]),
                           u*24+i, mix(self.defender,PAPER,.25*pulse),planted))
        for i,(x0,y0,x1,y1,size) in enumerate(
                ((28,494,66,343,1.88),(238,486,204,341,1.79),
                 (94,525,104,380,2.00),(187,533,171,382,2.05),
                 (145,550,139,417,2.34))):
            u,planted = path_phase(t,.12+i*.13,2.04+i*.05)
            actors.append((x0+(x1-x0)*u,y0+(y1-y0)*u,size,
                           atan2((y1-y0)/.68,x1-x0),u*33+i,
                           mix(self.attacker,self.dark,.08+i*.045),planted))
        for x,y,size,heading,phase,color,planted in sorted(actors,key=lambda pose:pose[1]):
            walker(s,(x,y),size,heading,phase,color,planted=planted)
        for x,y,phase,width in self.grit:
            dy = round(t*(2+gather*5)+2*sin(t+phase))
            dx = round(3*sin(t*1.1+phase))
            alpha = .14+gather*.18
            p = (x+dx,y-dy)
            s.fill(mix(s.get_at(p)[:3],self.edge,alpha),(*p,width,1))
        # One pale glint meets the existing live shockwave at the cut.
        if t > 3.76:
            approach = smoothstep(clamped((t-3.76)/.23))
            glow(s,(134,281),round(14+23*approach),tint,approach*2.8)
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
