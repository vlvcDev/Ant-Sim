"""The Fire Ant Trio's authored entrance; the arena owns the actual burst."""

from dataclasses import replace
from math import cos, pi, sin
from random import Random

import pygame as pg

from reel_ant_gen import ant_look
from reel_bullet_cutaway import _rig, _star
from reel_cinematic import ShotLens, contact_shadow, diffuse_stamp
from reel_cutscene import FRAMES
from reel_cutscene_art import H, W, clamped, mix, poly, smoothstep
from reel_cutscene_props import dress
from reel_timing import FPS


INK = (17, 11, 19)
COAL = (49, 23, 27)
EMBER = (255, 112, 47)
GOLD = (255, 183, 90)
WHITE = (255, 236, 189)
ARRIVALS = (.23, .58, .92)
# Left and right brace at their own firing angle, middle comes off the stairs.
FORMATION = ((57, 282, .78), (211, 290, 2.31), (134, 347, pi/2))


def _ease(t, start, duration):
    return smoothstep(clamped((t-start)/duration))


def _point(center, theta, distance):
    return (round(center[0]+cos(theta)*distance),
            round(center[1]+sin(theta)*distance))


class FireTrioCutaway:
    """Three silhouettes emerge, a three-panel insert, then a full formation."""

    def __init__(self, palette, coat, *, look=None, direction=(1.,0.)):
        self.coat = coat
        self.look = look if look is not None else ant_look("Fire Ant Trio")
        self.flip = direction[0] < 0.
        self.dark = mix(palette.shadow, INK, .66)
        self.stone = mix(palette.rock, COAL, .34)
        self.grit = mix(palette.edge, GOLD, .21)
        self.floor = mix(palette.floor, COAL, .43)
        self.paint = pg.Surface((W,H)).convert()
        self.effects = pg.Surface((W,H), pg.SRCALPHA)
        self.lens = ShotLens("hero")
        self.lens.spec = replace(self.lens.spec, push=3., focus=(135, 267),
                                 moments=((.34,.17,1.5,3.0),(.68,.16,1.9,3.3),
                                          (1.03,.17,1.3,4.2),(2.12,.23,3.5,5.7),
                                          (2.91,.18,2.4,3.2)))
        self.fort, self.masonry = self._set()
        seed = Random(21998)
        self.cinders = tuple((seed.uniform(0.,1.),seed.uniform(-1.,1.),
                              seed.uniform(.2,1.),seed.choice((1,1,2,2,3)))
                             for _ in range(84))
        self.smoke = tuple((seed.uniform(-1.,1.),seed.uniform(.2,1.),
                            seed.uniform(0.,1.)) for _ in range(22))
        from reel_ui import ATLAS
        self.inscription = tuple((i*15+x*2,y*2)
                                 for i,c in enumerate("FIRE ANTS")
                                 for y,row in enumerate(ATLAS.get(c,()))
                                 for x in range(5) if row & (16>>x))

    def _set(self):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        poly(s, self.stone, ((0,0),(W,0),(W,268),(203,233),(75,233),(0,251)))
        poly(s, self.floor, ((0,242),(85,211),(180,211),(W,259),(W,H),(0,H)))
        for i in range(7):
            depth = (i/7)**1.6
            y = round(237+depth*234)
            pg.draw.lines(s,mix(self.floor,self.dark,.63-i*.028),False,
                          ((0,y+7),(65,y-2),(134,y+3),(208,y-3),(W,y+5)),1+i//3)
        lamp = diffuse_stamp(222,212,(*EMBER,100))
        s.blit(lamp,lamp.get_rect(center=(135,222)))
        arch = ((74,245),(72,162),(88,126),(110,104),(159,103),
                (183,119),(198,155),(200,236),(176,258),(90,266))
        poly(s,mix(self.stone,self.dark,.46),arch)
        inner = ((91,241),(88,167),(103,136),(121,118),(153,118),
                 (173,131),(183,163),(185,234),(169,248),(103,254))
        poly(s,INK,inner)
        pg.draw.lines(s,mix(self.stone,EMBER,.43),False,inner[:7],2)
        for i in range(4):
            y=218+i*10
            poly(s,mix(self.stone,self.dark,.68-i*.09),
                 ((92-9*i,y),(180+8*i,y-3),(184+10*i,y+3),(87-9*i,y+8)))
            pg.draw.line(s,mix(self.stone,GOLD,.23),(89-9*i,y+6),(181+9*i,y+3),1)
        rng = Random(912)
        for _ in range(710):
            x,y = rng.randrange(W),rng.randrange(63,H)
            if 95<x<180 and 120<y<215:
                continue
            tone = mix(s.get_at((x,y))[:3],self.grit if rng.random()<.27 else INK,
                       rng.uniform(.06,.27))
            s.fill(tone,(x,y,rng.randrange(1,7),rng.randrange(1,3)))
        dress(s,(("scree",28,267,1.15),("bones",231,344,1.1),
                 ("scree",50,424,1.24),("caps",242,399,.9)),
              self.stone,self.grit,self.dark,194)
        mask = pg.Surface((W,H),pg.SRCALPHA)
        # Near arch blocks hide the actors' bodies as they step onto the stair.
        for face,crest in (
            (((0,98),(64,106),(84,145),(79,196),(59,220),(0,227)),((0,99),(64,107),(83,144))),
            (((196,106),(W,87),(W,237),(220,221),(193,181)),((197,107),(W,88))),
            (((63,65),(96,42),(167,44),(206,79),(195,120),(158,103),(110,106),(88,125)),((63,65),(96,43),(168,44),(206,79))),
        ):
            poly(mask,mix(self.stone,INK,.26),face)
            pg.draw.lines(mask,mix(self.stone,self.grit,.29),False,crest,3)
        return s,mask

    def _haze(self,s,t,*,front=False,power=1.):
        for i,(spread,pace,phase) in enumerate(self.smoke):
            if (i%3==0) != front:
                continue
            q = (phase + t*(.20+.17*pace))%1
            x = 135+spread*(33+93*q)+sin(t*.9+i)*9*q
            y = 237-(39+112*pace)*q+13*abs(spread)
            width = max(8,round(22+q*(23+67*pace)))
            height = max(5,round(width*(.38+.17*pace)))
            # Color follows the embers in the smoke, not the ants' carapace.
            tone = mix(self.dark,EMBER,.11+.20*(1-q))
            alpha = round(105*power*sin(pi*q))
            if alpha:
                fog = diffuse_stamp(width,height,(*tone,alpha))
                s.blit(fog,fog.get_rect(center=(round(x),round(y))))

    def _embers(self,s,t,centers,power):
        for i,(phase,spread,pace,size) in enumerate(self.cinders):
            x0,y0=centers[i%len(centers)]
            q = (phase+t*(.20+.63*pace))%1.
            alpha = sin(pi*q)*power
            x = x0 + spread*(17+83*q) + sin(t*3.2+i)*q*8
            y = y0-q*(33+100*pace)
            tone=mix(self.dark,WHITE if size==3 else EMBER,min(.97,alpha))
            s.fill(tone,(round(x),round(y),size,1 if size<3 else 2))
            if size==3 and alpha>.50:
                pg.draw.line(s,mix(self.dark,EMBER,alpha*.7),
                             (round(x+2*spread),round(y+5*q)),(round(x),round(y)),1)

    def _walk(self,s,t):
        s.blit(self.fort,(0,0))
        self._haze(s,t)
        for i,(xx,yy,heading) in enumerate(FORMATION):
            q=_ease(t,ARRIVALS[i],.70)
            if q <= 0.:
                continue
            p=(135+(xx-135)*q,180+(yy-180)*q)
            contact_shadow(s,(p[0],p[1]+7),2.4+q,(17,11,19,171))
            _rig(s,self.look,mix(self.coat,INK,.56*(1-q)),p,2.+q*(1.28+.65*(i==2)),
                 heading,t=t+.12*i,pitch=.58,moving=q<.98,jaw=.12,
                 light=round(2*q))
        s.blit(self.masonry,(0,0))
        self._haze(s,t,front=True,power=1.09)
        self._embers(s,t,((106,250),(164,251)),.68)

    def _triptych(self,s,t):
        s.fill(INK)
        for i in range(3):
            q=_ease(t,1.56+i*.09,.19)
            if not q:
                continue
            center_y = 103+139*i
            clip = pg.Rect(0,center_y-53,W,106)
            s.set_clip(clip)
            s.fill(mix(COAL,EMBER,.09+.45*q),clip)
            for j in range(8):
                v = (t*210+j*58+i*17)%540-125
                pg.draw.line(s,mix(COAL,GOLD,.47*q),(round(v),center_y+61),
                             (round(v+130),center_y-56),1+j%3)
            facing = .025 if i!=1 else pi
            p = ((52-17*q) if i!=1 else (218+17*q),center_y+37)
            mouth=_rig(s,self.look,self.coat,p,10.4+q*.9,facing,t=t,
                       pitch=.74,jaw=.18+.28*q,light=3)
            # Single scratch of glint, never an outward jet.
            _star(s,mouth,round(9+12*q),round(5+3*q),mix(EMBER,WHITE,.71),-.60)
            s.set_clip(None)
            pg.draw.line(s,mix(EMBER,GOLD,.33),(0,clip.top),(W,clip.top),2)
            pg.draw.line(s,mix(COAL,EMBER,.64),(0,clip.bottom),(W,clip.bottom),2)

    def _pressure(self,s,t,at,power,i):
        lamp=diffuse_stamp(81,89,(*EMBER,round(176*power)))
        s.blit(lamp,lamp.get_rect(center=at))
        # Heat wraps in towards the jaws. The only flame fans are in gameplay.
        for k in range(3):
            q=(t*.9+k*.32+i*.18)%1.
            a=t*(2.2 if i%2==0 else -2.2)+k*2.094
            r=(16+26*(1-q))*(.72+.28*power)
            pts=[_point(at,a+j*.22,r*(1+.48*(j/6)**2)) for j in range(7)]
            color=mix(self.dark,GOLD,sin(pi*q)*power)
            pg.draw.lines(s,color,False,pts,1+k%2)
        w=round(5+20*power)
        _star(s,at,w,round(w*.60),EMBER,-.48)
        _star(s,at,max(3,round(w*.55)),max(2,round(w*.30)),WHITE,-.48)

    def _group(self,s,t):
        s.blit(self.fort,(0,0))
        s.blit(self.masonry,(0,0))
        q = _ease(t,2.12,.33)
        locked = t >= 3.53
        pulse = _ease(t,2.58,.60)
        focus=(135,257)
        lamp=diffuse_stamp(263,298,(*EMBER,round(83+78*pulse)))
        s.blit(lamp,lamp.get_rect(center=focus))
        self._haze(s,t,power=1.32)
        for j in range(31):
            a=j*pi/16 + .03*sin(j)
            p0=_point(focus,a,238.+23*sin(j))
            p1=_point(focus,a,83.+34*sin(j*1.44)-13*q)
            p2=_point(p0,a+.5,7+j%8)
            poly(s,mix(self.dark,EMBER,.16+.22*(j%5==0)),(p0,p1,p2))
        mouth_centers = []
        for i,(xx,yy,heading) in enumerate(((54,271,.86),(216,270,2.24),(135,330,pi/2))):
            kick = _ease(t,2.92,.08)*(1.-_ease(t,3.02,.17))
            p=(xx+(xx-135)*.045*q,yy+10*q-4*kick)
            contact_shadow(s,(p[0],p[1]+14),3.7+(i==2)*.7,(17,11,19,212))
            coat=mix(self.coat,INK,.74 if locked else .09)
            if locked:
                _rig(s,self.look,mix(EMBER,GOLD,.44),(p[0]-2,p[1]-2),4.3+(i==2)*.72,
                     heading,t=t,pitch=.72,jaw=.90,light=6)
            mouth = _rig(s,self.look,coat,p,4.3+(i==2)*.72,heading,t=t,pitch=.72,
                         jaw=.12+pulse*.78,light=2 if locked else round(3+4*pulse))
            mouth_centers.append(mouth)
        for i,p in enumerate(mouth_centers):
            if pulse > .025:
                self._pressure(s,t if not locked else 3.53,p,pulse,i)
        self._embers(s,t if not locked else 3.53,mouth_centers,.65+.31*pulse)

    def _title(self,s,t):
        q=_ease(t,3.05,.29)
        if not q:
            return
        self.effects.fill((0,0,0,0))
        poly(self.effects,(*INK,round(235*q)),
             ((53,425),(62,406),(205,408),(218,418),(211,438),(64,437)))
        pg.draw.lines(self.effects,(*self.grit,round(185*q)),False,
                      ((53,425),(62,406),(205,408),(218,418)),2)
        for dx,dy in self.inscription:
            x,y = 72+dx,416+dy
            self.effects.fill((*INK,round(245*q)),(x+1,y+1,3,2))
            self.effects.fill((*mix(GOLD,WHITE,.70),round(255*q)),(x,y,2,2))
        s.blit(self.effects,(0,0))

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        if t<1.56:
            self._walk(self.paint,t)
            reset=0.
        elif t<2.12:
            self._triptych(self.paint,t)
            reset=1.56
        else:
            self._group(self.paint,t)
            reset=2.12
        scene=pg.transform.flip(self.paint,True,False) if self.flip else self.paint
        self._title(scene,t)
        self.lens.present(scene,target,t,push_t=reset)
