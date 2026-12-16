"""A three-shot pixel vignette for the fictional Ore Siege Trapped Nest."""

from math import atan2, cos, pi, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_timing import FPS
from reel_event_camera import smoothstep

W, H = 270, 480
INK = (12, 15, 22)
AMBER = (244, 157, 66)
GLOW = (255, 226, 151)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def poly(s, shade, points):
    pg.draw.polygon(s, shade, [(round(x), round(y)) for x, y in points])


def clamped(t):
    return max(0., min(1., t))


def glow(s, at, r, color, strength):
    """Three hard-edged pixel bands, so light stays in the cave's art style."""
    if r <= 0:
        return
    stamp = pg.Surface((r*2+2, r*2+2), pg.SRCALPHA)
    for band, alpha in ((1., 16), (.76, 21), (.48, 29), (.26, 38)):
        pg.draw.circle(stamp, (*color, round(alpha * strength)), (r+1, r+1), round(r*band))
    s.blit(stamp, (round(at[0])-r-1, round(at[1])-r-1), special_flags=pg.BLEND_ALPHA_SDL2)


def walker_shadow(s, center, size, color=(11,22,24)):
    x,y = center
    pg.draw.ellipse(s,color,(round(x-14*size),round(y-4*size),
                             round(28*size),round(10*size)))


def walker(s, center, size, bearing, phase, coat, *, planted=False, gait=1., look_up=0., shadow=True):
    """Three cutout shells; front/rear and middle legs form two tripods."""
    x, y = center
    c, q = cos(bearing), sin(bearing)
    dark = mix(INK, coat, .4)
    shine = mix(coat, (251, 230, 185), .55)
    if shadow:
        walker_shadow(s,center,size)

    def project(u, v, z=0):
        return round(x+(c*u-q*v)*size), round(y+(q*u+c*v)*size*.68-z*size)

    def raised(u, v, z):
        # Lift and draw back only the face, leaving all six feet planted.
        return (u-(u-5.)*.22*look_up, v, z+(u-5.)*.80*look_up)

    def limb(path, shade, width):
        coords = [project(*point) for point in path]
        pg.draw.lines(s, INK, False, coords, max(2, round(width*size)))
        pg.draw.lines(s, shade, False, coords, max(1, round(size*.72)))

    legs = []
    for side in (-1, 1):
        for i, root in enumerate((-3., 0., 3.)):
            tripod = -1 if (i+(side<0)) % 2 else 1
            stroke = 0 if planted else sin(phase) * tripod * gait
            lift = 0 if planted else max(0, cos(phase)*tripod) * gait
            legs.append(((root, side*1.8, 2), (root+stroke, side*5.3, 2.6+lift),
                         (root*1.9+stroke*2.25, side*(7.8 if i==1 else 7.), lift)))
    for i, path in enumerate(sorted(legs, key=lambda l: project(*l[-1])[1])):
        limb(path, mix(dark, shine, .23 if i < 3 else .56), 2)
    for side in (-1, 1):
        curl = .8*sin(phase*.44 + side)
        limb(tuple(raised(*point) for point in
                   ((10,side*1.8,3.),(14.4,side*4.5,4.2),(18,side*(4+curl),3.5))),
             shine, 1.5)
    limb(((-10,0,2.),(-4,0,2.5),(8,0,2.5)), dark, 4)

    def shell(points, low, high, color, *, head=False):
        place = (lambda a,b,z: project(*raised(a,b,z))) if head else project
        bottom = [place(a,b,low) for a,b in points]
        top = [place(a,b,high) for a,b in points]
        for j in range(len(points)):
            poly(s, dark, (bottom[j-1], bottom[j], top[j], top[j-1]))
        poly(s, INK, top)
        lx = sum(a for a, _ in top)/len(top)
        ly = sum(b for _, b in top)/len(top)
        inset = [(lx+(a-lx)*.85, ly+(b-ly)*.81) for a,b in top]
        poly(s, color, inset)
        pg.draw.line(s, mix(color, shine, .70), inset[1], inset[2], max(1, round(size*.6)))

    shell(((-16,0),(-13,-3.4),(-8,-3.7),(-5,-1.4),(-5,1.4),(-8,3.7),(-13,3.4)),
          1.5,4.,coat)
    shell(((-4,0),(-2,-2.7),(3,-2.8),(5,0),(3,2.8),(-2,2.7)), 1.5,4.5,coat)
    shell(((5,0),(7,-3.1),(11,-2.8),(13,-1.1),(13,1.1),(11,2.8),(7,3.1)),
          1.6,3.9,mix(coat,shine,.3),head=True)
    for side in (-1,1):
        pg.draw.circle(s, INK, project(*raised(10.5,side*1.8,4.)), max(1,round(size*.55)))


class TrappedNestCutaway:
    def __init__(self, palette, attacker, defender):
        self.floor = mix(palette.floor, (24, 46, 42), .47)
        self.stone = mix(palette.rock, (28, 37, 37), .54)
        self.light = mix(palette.edge, (147, 169, 125), .55)
        self.dark = mix(palette.shadow, INK, .50)
        self.attacker = attacker
        self.defender = defender
        self.canvas = pg.Surface((W,H)).convert()
        rng=Random(439)
        self.dust=tuple((rng.randrange(10,260),rng.randrange(58,453),rng.randrange(2,10))
                        for _ in range(22))
        self.approach=self._approach_set(Random(6317))
        self.macro=self._macro_set(Random(217))
        self.under=self._under_set(Random(483))

    def _set(self, rng, light_at):
        s=pg.Surface((W,H)).convert()
        s.fill(self.floor)
        for _ in range(270):
            x,y=rng.randrange(W),rng.randrange(H)
            shade=mix(self.floor,self.stone if rng.random()<.55 else self.light,rng.uniform(.04,.27))
            s.fill(shade,(x,y,rng.randrange(2,14),rng.randrange(1,4)))
        glow(s, light_at, 90, self.light, .67)
        return s

    def _approach_set(self,rng):
        s=self._set(rng,(135,171))
        for points in [
            ((0,0),(270,0),(270,119),(219,115),(196,96),(154,112),(110,104),(72,123),(40,115),(0,148)),
            ((0,0),(42,52),(26,98),(48,140),(29,203),(46,250),(27,295),(42,367),(24,432),(35,480),(0,480)),
            ((270,0),(243,83),(252,139),(232,186),(253,247),(237,299),(252,331),(237,401),(248,480),(270,480)),
        ]:
            poly(s,self.dark,points)
            pg.draw.lines(s,self.stone,False,points[1:-1],4)
        for block in (
            ((0,161),(22,138),(13,188),(0,210)),
            ((0,287),(23,269),(18,337),(0,357)),
            ((270,180),(245,162),(245,208),(270,247)),
            ((270,345),(250,329),(254,368),(270,400)),
            ((43,87),(79,72),(84,84),(57,95)),
            ((185,71),(233,64),(256,88),(231,86)),
        ):
            poly(s,self.stone,block)
        # A carved silk-dark doorway built from uneven blocks, not a floating decal.
        poly(s,self.dark,((78,206),(70,189),(71,160),(85,137),(112,128),(155,126),
                          (185,136),(200,157),(200,183),(191,203),(163,218),(108,218)))
        for pts in [
            ((79,184),(81,158),(98,141),(116,138),(106,153),(99,178),(96,194)),
            ((116,137),(141,132),(161,136),(169,151),(118,151)),
            ((167,139),(188,153),(194,172),(188,193),(172,192),(174,167)),
            ((93,194),(109,179),(163,179),(180,193),(168,203),(108,203)),
        ]:
            poly(s,self.stone,pts)
            pg.draw.lines(s,mix(self.stone,self.light,.44),False,pts[:3],2)
        poly(s,INK,((107,187),(108,163),(117,152),(150,151),(165,162),(168,182),(159,188)))
        pg.draw.line(s,mix(self.defender,self.stone,.52),(118,144),(146,144),3)
        pg.draw.line(s,mix(self.light,self.dark,.50),(99,204),(173,204),2)
        for x,y in [(37,281),(229,216),(214,355)]:
            poly(s,self.stone,((x-7,y),(x-4,y-11),(x+2,y-13),(x+4,y-4),(x+8,y+1)))
            pg.draw.line(s,mix(self.light,self.stone,.54),(x-4,y-8),(x+2,y-12))
        dress(s, (
            ('fern', 46, 227, 0.92), ('caps', 219, 246, 0.83),
            ('scree', 70, 307, 0.95), ('bones', 211, 347, 1.0),
            ('fern', 22, 420, 1.36), ('scree', 242, 442, 1.34),
            ('caps', 47, 450, 0.92),
        ), self.stone, self.light, self.dark, 630)
        return s

    def _macro_set(self,rng):
        s=self._set(rng,(152,298))
        poly(s,self.dark,((0,0),(270,0),(270,130),(231,127),(211,145),(172,141),
                          (135,162),(96,152),(70,171),(0,156)))
        poly(s,self.stone,((0,161),(33,166),(62,158),(84,170),(103,163),(75,184),(38,179),(0,192)))
        poly(s,self.dark,((0,405),(42,400),(62,416),(128,408),(161,426),(192,416),
                          (225,425),(270,410),(270,480),(0,480)))
        for pts in [((37,297),(61,265),(98,258),(127,279),(120,320),(69,345),(18,347)),
                    ((202,208),(245,204),(270,185),(270,247),(249,253),(219,245))]:
            poly(s,self.stone,pts)
        dress(s, (
            ('caps', 231, 263, 1.14), ('scree', 40, 374, 1.2),
            ('bones', 75, 381, 1.32), ('fern', 245, 403, 1.55),
        ), self.stone, self.light, self.dark, 218)
        return s

    def _under_set(self,rng):
        s=pg.Surface((W,H)).convert()
        s.fill(self.dark)
        for i in range(22):
            y=round(i*23+rng.randrange(-10,10))
            x=rng.randrange(-32,215)
            w=rng.randrange(44,140)
            p=((x,y),(x+36,y-16),(x+w,y-8),(x+w+12,y+18),(x+26,y+24))
            poly(s,mix(self.dark,self.stone,rng.uniform(.22,.79)),p)
            if i%2==0:
                pg.draw.lines(s,mix(self.dark,self.light,.23),False,p[:3],2)
        dress(s, (
            ('fossil', 46, 139, 1.18), ('fossil', 219, 208, 0.77),
            ('fossil', 64, 348, 1.45), ('scree', 31, 435, 0.94),
        ), self.stone, self.light, self.dark, 484)
        return s

    def _paint_approach(self,s,t):
        s.blit(self.approach,(0,0))
        path=clamped(t/1.57)
        amount=smoothstep(path)
        for i, (x0,y0,x1,y1,scale) in enumerate(((67,380,137,221,2.28),(182,421,161,269,1.84))):
            u=clamped(amount-i*.13)
            xa=x0+(x1-x0)*u
            ya=y0+(y1-y0)*u
            walker(s,(xa,ya),scale*(1-.2*u),atan2(y1-y0,(x1-x0)*.68),
                   t*25+i*1.6,mix(self.attacker,self.floor,.08*i),planted=path>.975)
        for x,y,p in self.dust:
            y=round(y-t*p)
            s.fill(mix(self.floor,self.light,.30),(x,y,1 if p<6 else 2,1))

    def _paint_macro(self,s,t):
        s.blit(self.macro,(0,0))
        # Crawl closer; the forward feet stop as the stone sinks a few pixels.
        pressed=smoothstep(clamped((t-.57)/.15))
        near=[(111,310),(135,284),(177,281),(195,301),(187,332),(145,341),(114,330)]
        near=[(x,y+round(pressed*4)) for x,y in near]
        poly(s,self.dark,[(x-3,y+6) for x,y in near])
        poly(s,self.stone,near)
        pg.draw.lines(s,self.light,False,near[:4],2)
        drift=smoothstep(clamped(t/.66))
        walker(s,(42+72*drift,250+31*drift),4.1,atan2(31/.68,72),t*21,self.attacker,planted=t>.60)
        if t >= .57:
            crack=[(147,310),(162,317),(174,315),(190,330),(205,332),(224,348)]
            pg.draw.lines(s,INK,False,crack,3)
            pg.draw.lines(s,mix(AMBER,GLOW,pressed*.54),False,crack[:round(2+pressed*4)],1)
            glow(s,crack[0],round(12+pressed*16),AMBER,pressed)
            for j in range(5):
                s.fill(mix(self.light,AMBER,.25),(142+j*3,309-round(pressed*j*2),2,1))

    def _paint_under(self,s,t):
        s.blit(self.under,(0,0))
        crack=((115,-10),(123,49),(96,69),(110,105),(152,139),(136,170),
               (174,206),(163,245),(204,276),(191,318),(218,362),(206,417),(238,465))
        pg.draw.lines(s,INK,False,crack,7)
        phase=clamped(t/1.30)*(len(crack)-1)
        at=min(len(crack)-2,int(phase))
        f=phase-at
        x=round(crack[at][0]+(crack[at+1][0]-crack[at][0])*f)
        y=round(crack[at][1]+(crack[at+1][1]-crack[at][1])*f)
        if at>=1:
            pg.draw.lines(s,(119,65,44),False,crack[:at+1],3)
        pg.draw.line(s,AMBER,crack[at],(x,y),3)
        glow(s,(x,y),45,AMBER,.94)
        pg.draw.line(s,GLOW,crack[at],(x,y),1)
        pg.draw.rect(s,GLOW,(x-2,y-2,5,5))
        branch=((136,170),(122,191),(94,202),(92,223))
        pg.draw.lines(s,INK,False,branch,3)
        if phase>5.1:
            pg.draw.lines(s,mix(AMBER,self.dark,.64),False,branch,1)
        if t>1.27:
            fade=round(235*smoothstep(clamped((t-1.27)/.18)))
            veil=pg.Surface((W,H),pg.SRCALPHA)
            veil.fill((*INK,fade))
            s.blit(veil,(0,0))

    def draw(self, target, frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        if t<1.56:
            self._paint_approach(s,t)
        elif t<2.64:
            self._paint_macro(s,t-1.56)
        else:
            self._paint_under(s,t-2.64)
        # Edge framing only; the battle HUD is not drawn over the cutaway.
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)


