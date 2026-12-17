"""The Last Guard: a four-second tease for the Ore Siege Hero arrival."""

from math import floor, pi, sin
from random import Random

import pygame as pg

from reel_cinematic import ShotLens, contact_shadow

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_cutscene_crowd import Route, stage_crowd
from reel_timing import FPS
from reel_scene_lettering import inscribe, reveal

BLACK = (8, 12, 17)
COLD = (111, 150, 145)


STRIDE = 12.
STANCE = .60


# One lead dares the tunnel mouth; the rest react in waves, not formation.
# Their exits wrap round the Hero's center lane instead of running through him.
HERO_ATTACKERS = (
    Route(0,"warrior",2.12,(0.,.94,1.63,2.89),((31,440),(74,382),(105,323)),((105,323),(71,357),(-54,427)),.51),
    Route(0,"warrior",1.79,(.04,1.17,1.97,3.26),((244,426),(212,368),(169,323)),((169,323),(220,343),(324,422)),.33),
    Route(0,"warrior",1.58,(.25,1.45,2.02,3.46),((16,491),(44,410),(78,358)),((78,358),(46,385),(-50,470)),.20),
    Route(0,"worker",1.64,(.36,1.55,2.44,3.77),((220,510),(208,421),(197,361)),((197,361),(224,399),(329,476)),.30),
    Route(0,"warrior",1.58,(.53,1.87,2.39,3.57),((99,516),(99,436),(110,378)),((110,378),(80,411),(47,535)),.20),
    Route(0,"warrior",1.69,(.62,1.86,2.70,3.82),((150,529),(156,446),(161,382)),((161,382),(186,423),(224,536)),.24),
    Route(0,"warrior",1.47,(.76,2.00,2.85,3.92),((274,504),(242,471),(237,410)),((237,410),(276,413),(323,460)),.10),
    Route(0,"worker",1.56,(.83,2.16,3.24,3.95),((11,506),(33,464),(48,410)),((48,410),(16,431),(-53,471)),.38),
    Route(0,"warrior",1.59,(1.02,2.34,3.28,3.92),((118,534),(118,466),(136,423)),((136,423),(119,452),(89,533)),.51),
)


def entrance_legs(cycle):
    """Thorax-local joints, with fixed world contacts during each stance."""
    for side in (-1, 1):
        for pair, root in enumerate((-5., 0., 5.)):
            group = .5 if (pair + (side > 0)) % 2 else 0.
            index = floor(cycle + group)
            phase = cycle + group - index
            step = clamped((phase - STANCE) / (1 - STANCE))
            planted = phase <= STANCE
            # Pose is body-relative, so subtract the body's accumulated travel.
            travel = STRIDE * (index - group + .30 + smoothstep(step) - cycle)
            lift = 0. if planted else 4.9 * sin(step*pi)
            knee_u = (-12., -1., 13.)[pair] + travel * .37
            foot_u = (-22., -2., 19.)[pair] + travel
            toe_v = (17., 23., 17.5)[pair]
            yield (side, pair, (root, side*4., 13.5),
                   (knee_u, side*(toe_v*.68), 11.+.65*lift),
                   (foot_u, side*toe_v, lift), planted, phase)


def mandible_flare(t):
    """Brief open, quick shut, then hold; no constant chomping."""
    return smoothstep(clamped((t-3.26)/.20)) * (1.-smoothstep(clamped((t-3.47)/.10)))


class HeroEntrance:
    def __init__(self, palette, coat, attacker, *, hero_look=None, attacker_look=None):
        self.coat = coat
        self.hero_look = hero_look
        self.attacker_look = attacker_look
        self.attacker = attacker
        self.dark = mix(palette.shadow, INK, .58)
        self.rock = mix(palette.rock, (34, 45, 48), .52)
        self.floor = mix(palette.floor, (29, 50, 46), .46)
        self.edge = mix(palette.edge, (151, 155, 119), .55)
        self.lens = ShotLens("hero")
        self.canvas = pg.Surface((W, H)).convert()
        self.shadows = pg.Surface((W,H),pg.SRCALPHA)
        self.den = self._den(Random(7465))
        self.overhang = self._overhang()
        rng = Random(51901)
        self.dust = tuple((rng.uniform(-25, 25), rng.uniform(3, 30), rng.uniform(-5, 4), rng.randint(1, 3))
                          for _ in range(14))

    def _den(self, rng):
        s = pg.Surface((W, H)).convert()
        s.fill(self.dark)
        # A low, cool shaft from behind the tunnel leaves the front in silhouette.
        poly(s, mix(self.dark, COLD, .27),
             ((80, 74), (179, 66), (204, 108), (184, 285),
              (83, 285), (61, 120)))
        poly(s, mix(self.dark, COLD, .15),
             ((88, 85), (171, 80), (186, 116), (175, 258), (94, 264), (78, 122)))
        poly(s, self.floor, ((0, 326), (61, 284), (148, 274), (227, 295),
                             (270, 326), (270, 480), (0, 480)))
        poly(s, self.rock, ((226, 0), (261, 0), (255, 100), (244, 128),
                             (254, 212), (237, 302), (218, 315), (224, 222),
                             (213, 126)))
        poly(s, self.dark, ((0, 0), (72, 0), (49, 151), (64, 225), (57, 299),
                            (9, 337), (0, 315)))
        poly(s, mix(self.floor, self.edge, .16),
             ((130, 296), (164, 295), (201, 334), (235, 404), (193, 428),
              (73, 395), (104, 339)))
        glow(s, (133, 331), 78, COLD, .67)
        pg.draw.lines(s, mix(self.rock, self.edge, .38), False,
                      [(227, 75), (222, 129), (234, 210), (219, 288)], 3)
        seams = [((64,360),(109,373),(139,364),(183,378),(254,369)),
                 ((16,423),(79,410),(133,429),(205,424),(270,450)),
                 ((137,336),(134,362),(151,386),(148,427))]
        for seam in seams:
            pg.draw.lines(s,mix(self.floor,self.dark,.56),False,seam,2)
        for _ in range(110):
            x,y=rng.randrange(W),rng.randrange(95,H)
            if y < 290 and not 53 < x < 230:
                continue
            tone=mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.05,.18))
            s.fill(tone,(x,y,rng.randrange(2,9),rng.randrange(1,3)))
        dress(s, (
            ('caps', 58, 307, 0.82), ('scree', 217, 320, 0.78),
            ('bones', 32, 385, 1.14), ('scree', 226, 375, 0.96),
            ('fern', 245, 445, 1.56), ('fern', 25, 458, 1.38),
            ('bones', 179, 448, 0.89),
        ), self.rock, self.edge, self.dark, 7466)
        return s

    def _overhang(self):
        """Opaque front edge of the nest mouth; this never moves with the ant."""
        layer = pg.Surface((W,H),pg.SRCALPHA)
        edge = ((0,168),(24,183),(40,210),(64,218),(78,242),(99,251),
                (111,263),(130,258),(148,266),(165,253),(186,253),(203,230),
                (225,221),(241,200),(270,185))
        top = ((0,0),(270,0))
        poly(layer,BLACK,(*top,*reversed(edge)))
        face = tuple((x,y-(4 if i%3 else 7)) for i,(x,y) in enumerate(edge))
        roof = mix(self.dark,self.rock,.52)
        poly(layer,roof,(*top,*reversed(face)))
        for shape, shade in (
            (((0,67),(48,51),(110,68),(126,107),(68,132),(23,126),(0,144)), .24),
            (((132,42),(207,56),(270,38),(270,105),(233,129),(164,111)), .17),
            (((22,163),(63,147),(96,168),(109,216),(96,244),(71,230),(58,212),(36,203)), .13),
            (((106,182),(148,158),(190,168),(207,198),(185,243),(146,255),(114,251)), .19),
            (((219,152),(270,131),(270,177),(236,194),(222,213),(207,215)), .16),
        ):
            poly(layer,mix(roof,self.edge,shade),shape)
        pg.draw.lines(layer,mix(roof,COLD,.26),False,face[4:12],2)
        pg.draw.lines(layer,mix(roof,BLACK,.55),False,
                      ((79,141),(95,168),(110,179),(117,223)),2)
        pg.draw.lines(layer,mix(roof,BLACK,.53),False,
                      ((212,120),(185,143),(190,166),(207,198)),2)
        rng = Random(371)
        for _ in range(72):
            x,y=rng.randrange(W),rng.randrange(30,246)
            pixel=layer.get_at((x,y))
            if pixel.a:
                layer.fill(mix(pixel[:3],self.edge,rng.uniform(.05,.15)),
                           (x,y,min(5,W-x),1))
        return layer

    def _loom(self,s,t):
        s.blit(self.den,(0,0))
        stage_crowd(s,self.shadows,HERO_ATTACKERS,t,(135,285),(self.attacker,),(self.attacker_look,),
                    centerpiece=lambda: self._paint_hero(s,t))

    def _paint_hero(self,s,t):
        cycle=4.5*smoothstep(clamped((t-.80)/2.92))
        travel=cycle*STRIDE-36.
        y=274+travel*1.97
        size=4.32
        scale=size*1.48*1.31

        # Keep the original planted-foot approach, translated from cinema
        # units into the shared rig's thorax space.
        legs=tuple(entrance_legs(cycle))
        pose=tuple(tuple((u/3.45,v/4.12,z/5.9) for u,v,z in (root,knee,foot))
                   for _,_,root,knee,foot,_,_ in legs)
        shade=mix(self.coat,BLACK,.19)
        for _,_,_,_,foot,planted,phase in legs:
            if planted and phase<.10 and cycle>.18:
                x,fy=135-foot[1]*scale/4.12,y+foot[0]*scale*.78/3.45
                for dx,dy,drift,w in self.dust[:4]:
                    q=phase/.10
                    px=x+dx*.28*(.3+q)
                    py=fy+dy*.2*q+drift*q
                    s.fill(mix(self.edge,self.floor,q),(round(px),round(py),w,1))
        contact_shadow(s,(135,y),size,(4,8,12,204))
        walker(s,(135,y),size,pi/2,cycle*2*pi,shade,role="hero",shadow=False,
               look=self.hero_look,jaw_open=mandible_flare(t),leg_pose=pose)
        # The original roof masks the abdomen as the Hero emerges.
        s.blit(self.overhang,(0,0))
        # The first step lights an inscription above the nest mouth.
        lamp = mix(self.coat,(248,225,182),.63)
        inscribe(s,"HERO RISES",(79,183),lamp,.77*reveal(t,2.14,3.80),
                 tilt=-.26,sweep=lambda i: .85+.15*sin(t*6+i*.43))

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        self._loom(s,t)
        self.lens.present(s,target,t)
