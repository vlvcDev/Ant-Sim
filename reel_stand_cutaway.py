"""Hold the Line: a low, continuous shot before the Ore Siege shockwave."""

from math import atan2, cos, sin, tau
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_cutscene_props import dress
from reel_motion import turn_toward
from reel_timing import FPS

PAPER = (247, 240, 210)

# Front rank gets the dangerous ground first. The remaining slots secure
# the two sides and door, so a short-handed colony still looks intentional.
# start x/y, post x/y, arrival delay, size
POSTS = (
    (132,234,135,348,.20,1.50), (119,237,98,341,.12,1.49),
    (150,238,171,342,.24,1.49), (100,240,62,329,.03,1.38),
    (169,242,210,329,.10,1.38), (112,223,81,288,.66,1.35),
    (161,224,191,289,.77,1.34), (101,217,109,308,.88,1.28),
    (158,219,154,310,.91,1.29), (132,214,135,269,.64,1.21),
)
CONTACTS = ((65,349),(100,360),(135,369),(173,361),(208,350))


def path_phase(t, start, duration):
    phase = clamped((t-start)/duration)
    return smoothstep(phase), phase in (0.,1.)


class LastStandCutaway:
    """Frame the real sides at their last held site; the match owns the impact."""

    def __init__(self, palette, defender, attacker, *, defenders, main_fort, workers=0):
        self.defender = defender
        self.attacker = attacker
        self.dark = mix(palette.shadow, INK, .58)
        self.floor = mix(palette.floor, self.dark, .21)
        self.stone = mix(palette.rock, self.dark, .14)
        self.edge = mix(palette.edge, PAPER, .23)
        self.warriors = min(len(POSTS),defenders)
        self.defenders = min(len(POSTS),self.warriors+workers)
        self.canvas = pg.Surface((W,H)).convert()
        self.set = self._fort(main_fort)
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
        glow(s,(134,252),101,self.edge,.26)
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

    def _brace_stones(self,s,t):
        """Floor-level props that are physically nudged by the two flank ants."""
        for i, (x,y,end_x,end_y) in enumerate(((42,289,43,319),(227,291,230,322))):
            if self.defenders <= i+3:
                break
            u,_ = path_phase(t,1.18+i*.14,.98)
            px,py = x+(end_x-x)*u,y+(end_y-y)*u
            poly(s,self.dark,((px-12,py+2),(px-7,py+7),(px+13,py+7),(px+15,py+1)))
            poly(s,self.stone,((px-12,py),(px-7,py-10),(px+5,py-11),
                               (px+13,py-4),(px+10,py+3),(px-7,py+4)))
            pg.draw.lines(s,mix(self.stone,self.edge,.47),False,
                          ((round(px-10),round(py-1)),(round(px-7),round(py-9)),
                           (round(px+5),round(py-10))),2)
            if 0 < u < 1:
                for lag in (4,7,10):
                    s.fill(mix(self.floor,self.edge,.29),
                           (round(px-lag*.72),round(py-9-lag*u),2,1))

    def _defenders(self,t):
        for i,(sx,sy,tx,ty,delay,size) in enumerate(POSTS[:self.defenders]):
            u,planted = path_phase(t,delay,1.18-i*.022)
            x = sx+(tx-sx)*u
            y = sy+(ty-sy)*u
            start_heading = atan2((ty-sy)/.68,tx-sx)
            end_heading = atan2(1.,(135-tx)*.008)
            bearing = turn_toward(start_heading,end_heading,
                                  smoothstep(clamped((t-delay-1.18)/.34)))
            if i in (3,4):
                # The outer two lean into loose stones, then step back into
                # line. Don't add an empty prop lane on short-handed casts.
                side = -1 if i==3 else 1
                move,_ = path_phase(t,1.15+(i-3)*.14,.52)
                settle,_ = path_phase(t,1.90+(i-3)*.12,.42)
                x += side*20*(move-settle)
                y -= 26*move-20*settle
                u += .25*move+.25*settle
                if 0 < move < 1:
                    bearing = atan2(-26/.68,side*20.)
                    planted = False
                elif 0 < settle < 1:
                    bearing = atan2(20/.68,-side*20.)
                    planted = False
                elif move and not settle:
                    bearing = end_heading
            if i < 5:
                # A row of ants ducks back on contact, then leans in as one.
                meet,_ = path_phase(t,2.76+abs(2-i)*.065,.31)
                hold,_ = path_phase(t,3.18,.23)
                shove,_ = path_phase(t,3.56,.40)
                x += (135-tx)*.035*shove
                y += 5*meet-9*hold+11*shove
                u += meet*.10+shove*.14
                planted = planted and shove in (0.,1.)
            # Workers are smaller; they can carry a stone or stand guard
            # in the vignette without adding any fighters to the simulation.
            if i >= self.warriors:
                size *= .86
            yield x,y,size,bearing,u*25+i,self.defender,planted

    def _attackers(self,t):
        for i,(sx,sy,tx,ty,size) in enumerate(
                ((26,485,66,371,1.64),(240,501,206,370,1.65),(92,506,102,381,1.76),
                 (181,516,171,382,1.77),(138,530,136,394,1.91),
                 (11,566,48,410,1.72),(262,568,226,411,1.71))):
            u,planted = path_phase(t,.09+i*.13,2.53-i*.03)
            x,y = sx+(tx-sx)*u,sy+(ty-sy)*u
            # Small local jostles; the big push is only in the match.
            if i < 5:
                beat,_ = path_phase(t,2.86+i*.055,.19)
                settle,_ = path_phase(t,3.20+i*.02,.36)
                yield (x,y-5*beat+7*settle,size,atan2((ty-sy)/.68,tx-sx),
                       u*33+i+2*beat,mix(self.attacker,self.dark,.05+i*.027),planted)
            else:
                yield (x,y,size,atan2((ty-sy)/.68,tx-sx),u*33+i,
                       mix(self.attacker,self.dark,.10+i*.023),planted)

    def _scrape(self,s,t):
        for i,(x,y) in enumerate(CONTACTS[:self.warriors]):
            age=t-(2.93+abs(2-i)*.062)
            if not 0. < age < .56:
                continue
            for j in range(5):
                a=i*1.4+j*tau/5
                drift=66*age
                px,py=round(x+cos(a)*drift),round(y+sin(a)*drift*.40-age*10)
                shade=mix(self.floor,self.edge,.60*(1-age/.56))
                s.fill(shade,(px,py,max(1,3-j//2),1))

    def draw(self, target, frame):
        t = max(0,min(FRAMES-1,frame))/FPS
        s = self.canvas
        s.blit(self.set,(0,0))
        self._brace_stones(s,t)
        actors = (*self._defenders(t),*self._attackers(t))
        for x,y,size,heading,phase,color,planted in sorted(actors,key=lambda pose:pose[1]):
            walker(s,(x,y),size,heading,phase,color,planted=planted)
        self._scrape(s,t)
        for x,y,phase,width in self.grit:
            p = x+round(2*sin(t+phase)),y-round(t*3+2*sin(t+phase))
            s.fill(mix(s.get_at(p)[:3],self.edge,.16),(*p,width,1))
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
