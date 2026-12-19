"""A one-volley Ore Siege cutaway. No droplet leaves the jaws here."""

from dataclasses import replace
from math import atan2, cos, pi, sin
from random import Random

import pygame as pg

from reel_ant_gen import ant_look
from reel_bullet_cutaway import _rig, _star
from reel_cinematic import ShotLens, contact_shadow, diffuse_stamp
from reel_cutscene import FRAMES
from reel_cutscene_art import H, W, clamped, mix, poly, smoothstep
from reel_cutscene_props import dress
from reel_scene_lettering import inscribe
from reel_timing import FPS


INK = (11, 13, 24)
VIOLET = (48, 36, 69)
PHOSPHOR = (165, 232, 71)
LIME = (214, 255, 122)
PALE = (242, 255, 190)
ACID_DARK = (55, 100, 35)
PIVOT = 1.58
MACRO = 2.73
HOLD = 3.56
FACING = .24
# 2–1–2 stagger: five separate profiles, with room to lift each jaw and
# glow independently. Anchors stay fixed once the feet plant.
RANK = (
    ((-40,253), (11,194), (65,211), .16, 1.12, 2.88),
    ((126,164), (117,219), (133,266), .05, 1.23, 3.12),
    ((318,196), (266,181), (188,207), .23, 1.07, 2.92),
    ((-51,370), (20,324), (65,321), .25, 1.15, 3.35),
    ((322,363), (249,306), (187,323), .08, 1.29, 3.35),
)


def _ease(t, at, duration):
    return smoothstep(clamped((t-at)/duration))


def _route(t, entry):
    source, curve, end, at, duration, _ = entry
    p = _ease(t, at, duration)
    position = tuple((1-p)**2*a+2*p*(1-p)*b+p*p*c
                     for a,b,c in zip(source,curve,end))
    dx,dy = ((1-p)*(b-a)+p*(c-b) for a,b,c in zip(source,curve,end))
    aim = atan2(dy,dx)
    k = _ease(t, PIVOT-.13, .28)
    if k >= 1.:
        aim = FACING
    else:
        aim += ((FACING-aim+pi)%(2*pi)-pi)*k
    return position, aim, p


def _glow(surface, center, size, color, opacity):
    w,h = size
    halo = diffuse_stamp(max(3,round(w)),max(3,round(h)),(*color,round(opacity)))
    surface.blit(halo,halo.get_rect(center=(round(center[0]),round(center[1]))))


def _bead(surface, center, radius, time):
    """A suspended liquid bead with a stretched tail, fascia and dark meniscus."""
    x,y = center
    r = max(2,radius)
    squeeze = 1.+.07*sin(time*25)
    _glow(surface,(x,y),(r*5.2,r*4.8),PHOSPHOR,134)
    silhouette = ((x-r*1.46,y-r*.46),(x-r*.77,y-r*.31),(x-r*.56,y-r*.61),
                  (x+r*.07,y-r*.82*squeeze),(x+r*.64,y-r*.61),
                  (x+r*.93,y-r*.14),(x+r*.76,y+r*.46),(x+r*.40,y+r*.73*squeeze),
                  (x-r*.26,y+r*.77),(x-r*.69,y+r*.50),(x-r*.78,y+r*.16))
    poly(surface,INK,silhouette)
    poly(surface,PHOSPHOR,tuple((x+(a-x)*.86,y+(b-y)*.86) for a,b in silhouette))
    poly(surface,ACID_DARK,((x-r*.56,y+r*.27),(x+r*.05,y+r*.35),
                            (x+r*.66,y+r*.04),(x+r*.49,y+r*.49),
                            (x+r*.15,y+r*.59),(x-r*.31,y+r*.57)))
    poly(surface,LIME,((x-r*.52,y-r*.25),(x-r*.30,y-r*.52),(x+r*.14,y-r*.57),
                       (x+r*.38,y-r*.39),(x+r*.21,y-r*.13),(x-r*.31,y-r*.08)))
    if r > 7:
        pg.draw.line(surface,PALE,(round(x-r*.27),round(y-r*.39)),
                    (round(x+r*.09),round(y-r*.47)),max(1,round(r*.11)))
        for fx,fy,fr in ((.19,.09,.08),(-.23,.30,.10),(.45,-.17,.065)):
            at = (round(x+r*fx),round(y+r*(fy+.032*sin(time*8+fx*13))))
            pg.draw.circle(surface,ACID_DARK,at,max(1,round(r*fr)),1)


class AcidVolleyCutaway:
    """Five meet on a cave shelf, turn together, then hold on one acid bead."""

    def __init__(self, palette, coat, *, look=None, direction=(1.,0.)):
        self.coat = coat
        self.look = ant_look("Acid Spitters") if look is None else look
        self.flip = direction[0] < 0.
        self.rock = mix(palette.rock,VIOLET,.68)
        self.floor = mix(palette.floor,(42,44,61),.67)
        self.dark = mix(palette.shadow,INK,.73)
        self.rim = mix(self.rock,(114,109,163),.55)
        self.paint = pg.Surface((W,H)).convert()
        self.lens = ShotLens("last-stand")
        self.lens.spec = replace(self.lens.spec, push=3., focus=(137,258),
                                 moments=((1.04,.15,1.2,2.),(PIVOT,.19,2.8,2.3),
                                          (MACRO,.16,1.1,1.8)))
        self.shelf = self._stage()
        rng = Random(9390)
        self.motes = tuple((rng.random(),rng.random(),rng.random(),rng.choice((1,1,2)))
                           for _ in range(63))

    def _stage(self):
        s = pg.Surface((W,H)).convert()
        for y in range(H):
            t = min(1.,y/355)
            s.fill(mix(self.dark,self.floor,t*t),(0,y,W,1))
        # A pale seam cuts across the upper chamber. The craggy lip below it
        # gives the five ants a stage, with a darker face beneath their feet.
        for edge,color in (
            (((0,57),(32,81),(55,103),(74,104),(94,159),(79,195),(54,209),(0,214)),self.rock),
            (((183,34),(205,77),(229,87),(W,61),(W,231),(239,212),(214,153)),self.rock),
            (((0,158),(68,124),(90,128),(119,163),(161,153),(199,171),(W,135),
              (W,209),(189,218),(94,195),(0,224)),mix(self.rock,self.dark,.61)),
        ):
            poly(s,color,edge)
        pg.draw.lines(s,mix(self.rim,self.dark,.39),False,((0,122),(54,106),(73,107),(100,143),
                      (145,151),(199,130),(224,102),(W,91)),2)
        _glow(s,(132,184),(163,123),(116,118,178),116)
        lip=((0,344),(27,343),(49,359),(78,352),(115,368),(164,354),(207,354),(242,324),(W,331))
        poly(s,self.floor,((0,223),(76,213),(107,197),(150,201),(207,224),(W,218),*reversed(lip)))
        face=(*lip,(W,H),(0,H))
        poly(s,mix(self.rock,self.dark,.26),face)
        pg.draw.lines(s,self.rim,False,lip,3)
        for i,(x,y) in enumerate(lip[1:-1]):
            xx = x-11 if i%2 else x+12
            poly(s,mix(self.rock,self.dark,.33+.04*i),
                 ((x,y+3),(xx,y+58),(x+30,y+86),(min(W,x+43),y+16)))
        rng = Random(980)
        for _ in range(800):
            x,y = rng.randrange(W),rng.randrange(65,H)
            base = s.get_at((x,y))[:3]
            tone = mix(base,self.rim if rng.randrange(3)==0 else self.dark,rng.uniform(.15,.39))
            s.fill(tone,(x,y,rng.randrange(1,8),rng.choice((1,1,1,2))))
        dress(s,(("scree",22,302,.82),("bones",226,311,.78),("caps",38,403,.9),
                 ("scree",247,365,.85)),self.rock,self.rim,self.dark,178)
        return s

    def _streaks(self,s,center,t,power):
        if power <= 0:
            return
        x,y = center
        for i,(seed,spread,pacing,width) in enumerate(self.motes):
            q = (seed+t*(.23+.59*pacing))%1.
            alpha = sin(pi*q)*power
            a = spread*2*pi
            r = (1-q)*(21+41*pacing)+5
            px,py = x+cos(a)*r,y+sin(a)*r*.68
            color = mix(self.dark,PALE if i%7==0 else PHOSPHOR,.22+.73*alpha)
            s.fill(color,(round(px),round(py),width,1))
            if width==2 and alpha>.70:
                pg.draw.line(s,mix(self.dark,PHOSPHOR,.40),(round(px),round(py)),
                            (round(px+5*cos(a)),round(py+3*sin(a))),1)

    def _wide(self,t):
        s=self.paint
        s.blit(self.shelf,(0,0))
        crowd = []
        phase = _ease(t,1.68,.90)
        for i,entry in enumerate(RANK):
            if t<entry[3] and i!=1:
                continue
            at,angle,p = _route(t,entry)
            size = entry[-1]*(.70+.30*p)
            gait = t-entry[3] < entry[4]-.06
            crowd.append((at[1],i,at,angle,size,gait,p))
            contact_shadow(s,(at[0],at[1]+8),size,(9,12,23,178))
        mouths = []
        for _,i,at,angle,size,gait,p in sorted(crowd):
            strength=_ease(t,1.73+i*.034,.68)
            # A staggered load bends the body back around planted feet,
            # while head pitch lifts the mandibles above the body line.
            windup=_ease(t,1.70+i*.028,.75)
            tint = mix(self.coat,INK,(1.-p)*.52)
            jaw = _rig(s,self.look,tint,at,size,angle,t=t+i*.074,pitch=.69,moving=gait,
                       jaw=.1+.72*strength,light=round(2+2*strength),
                       action=-.72*windup,look_up=1.08*windup)
            if strength>.04:
                mouths.append((jaw,strength,i))
        for jaw,amount,i in mouths:
            _bead(s,(jaw[0]+2,jaw[1]+1),2+3.6*amount,t+.18*i)
            if phase>.25:
                self._streaks(s,jaw,t+i*.43,.32*phase)
        # As the ant silhouettes lock on beat, a clean band of green rim
        # travels from the front rank toward the rear. No projectile is drawn.
        arc=_ease(t,1.62,.20)*(1-_ease(t,1.88,.35))
        if arc:
            _glow(s,(132,278),(257,181),PHOSPHOR,round(70*arc))

    def _macro(self,t):
        s=self.paint
        s.fill(self.dark)
        focus = (166,252)
        _glow(s,focus,(264,266),PHOSPHOR,104)
        q = _ease(t,MACRO,.62)
        held = min(t,HOLD)
        for i in range(32):
            a = i*pi/16+.04*sin(i*12.31)
            px,py = focus[0]+185*cos(a),focus[1]+211*sin(a)
            xx,yy = focus[0]+(42+24*sin(i*6+held))*cos(a), focus[1]+(47+21*cos(i*6))*sin(a)
            poly(s,mix(self.dark,VIOLET,.46+.30*(i%3==0)),((px,py),(xx,yy),(px+7,py-5)))
        # Keep the loaded posture through the insert. The bead is pinned
        # to the lifted jaw; it does not travel until the live volley.
        jaw = _rig(s,self.look,mix(self.coat,INK,.37),(49-13*q,291+5*q),
                   11.2+.65*q,.03,t=held,pitch=.69,jaw=.78+.14*q,light=4,
                   action=-.70-.08*q,look_up=1.03+.13*q)
        center = (jaw[0]+21+13*q,jaw[1]-4-2*q)
        r = 13+17*q
        self._streaks(s,center,held,.69+.24*q)
        _bead(s,center,r,held)
        if t < HOLD:
            _star(s,(center[0]+round(r*.59),center[1]-round(r*.51)),
                  round(10+8*q),round(6+7*q),PALE,-.49)

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        if t<MACRO:
            self._wide(t)
        else:
            self._macro(t)
        scene=pg.transform.flip(self.paint,True,False) if self.flip else self.paint
        q = _ease(t,3.13,.23)
        if q:
            # The reveal has a caption, but the drawing stays in the scene.
            poly(scene,mix(self.dark,INK,q),
                 ((38,412),(224,410),(236,421),(227,439),(42,438),(32,426)))
            inscribe(scene,"ACID SPITTERS",(50,419),LIME,q,step=14)
        self.lens.present(scene,target,t,push_t=0. if t<MACRO else MACRO)
