"""The Last Guard: a four-second tease for the Ore Siege Hero arrival."""

from math import atan2, hypot, pi, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_timing import FPS

BLACK = (8, 12, 17)
IRON = (42, 44, 46)
BRONZE = (105, 78, 55)
RIM = (151, 139, 99)
COLD = (111, 150, 145)


class HeroEntrance:
    def __init__(self, palette, coat):
        self.coat = coat
        self.dark = mix(palette.shadow, INK, .58)
        self.rock = mix(palette.rock, (34, 45, 48), .52)
        self.floor = mix(palette.floor, (29, 50, 46), .46)
        self.edge = mix(palette.edge, (151, 155, 119), .55)
        self.canvas = pg.Surface((W, H)).convert()
        self.wide = self._den(Random(3036), close=False)
        self.detail = self._den(Random(7465), close=True)
        rng = Random(51901)
        self.dust = tuple((rng.uniform(-25, 25), rng.uniform(3, 30), rng.uniform(-5, 4), rng.randint(1, 3))
                          for _ in range(14))

    def _den(self, rng, *, close):
        s = pg.Surface((W, H)).convert()
        s.fill(self.dark)
        if close:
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
        else:
            poly(s, self.floor, ((0, 322), (75, 178), (108, 143), (166, 141), (207, 177),
                                 (270, 323), (270, 480), (0, 480)))
            for p in [
                ((0, 0), (270, 0), (270, 72), (238, 117), (206, 141), (189, 109),
                 (80, 107), (60, 143), (21, 111), (0, 67)),
                ((0, 0), (54, 90), (58, 171), (31, 220), (24, 282), (0, 315)),
                ((270, 0), (219, 94), (212, 185), (240, 217), (246, 274), (270, 320)),
            ]:
                poly(s, self.rock, p)
            poly(s, INK, ((81, 182), (82, 128), (105, 103), (164, 100), (185, 124),
                          (190, 179), (175, 194), (94, 197)))
            for p in [
                ((0,45),(41,29),(83,41),(80,61),(36,60),(0,73)),
                ((168,28),(235,21),(270,36),(270,58),(212,60),(177,51)),
                ((22,115),(53,98),(72,112),(54,137),(29,130)),
                ((201,111),(224,95),(255,113),(256,132),(215,139)),
            ]:
                poly(s,mix(self.rock,self.dark,.48),p)
            stones = [
                ((74, 180), (76, 124), (96, 105), (109, 107), (99, 125), (98, 181)),
                ((98, 103), (118, 94), (155, 94), (179, 105), (168, 120), (106, 120)),
                ((170, 104), (192, 122), (201, 180), (175, 187), (174, 135)),
                ((88, 184), (107, 178), (169, 178), (185, 185), (176, 198), (94, 199)),
            ]
            for i, p in enumerate(stones):
                poly(s, mix(self.rock, self.edge, .20 if i % 2 else .11), p)
                pg.draw.lines(s, mix(self.rock, self.edge, .49), False, p[:3], 2)
            for x in (113, 150):
                s.fill(mix(self.coat, self.rock, .44), (x, 102, 10, 4))
            glow(s, (137, 190), 58, self.edge, .66)
            seams = [((59,243),(98,244),(157,231),(218,244)),
                     ((22,344),(102,333),(155,345),(227,332)),
                     ((0,430),(65,438),(104,420),(177,430),(269,402))]
        for seam in seams:
            pg.draw.lines(s,mix(self.floor,self.dark,.56),False,seam,2)
        for _ in range(110):
            x,y=rng.randrange(W),rng.randrange(95 if close else 210,H)
            if y < (290 if close else 305) and not 53 < x < 230:
                continue
            tone=mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.05,.18))
            s.fill(tone,(x,y,rng.randrange(2,9),rng.randrange(1,3)))
        return s

    def _retreat(self, s, t):
        s.blit(self.wide, (0, 0))
        for n, (start, stop, flee, delay, size) in enumerate((
                ((59,365),(118,239),(76,264),.02,2.22),
                ((199,390),(157,250),(199,280),.12,2.0))):
            u=smoothstep(clamped((t-delay)/.96))
            braced=smoothstep(clamped((t-1.07-delay)/.32))
            xa=start[0]+(stop[0]-start[0])*u+(flee[0]-stop[0])*braced
            ya=start[1]+(stop[1]-start[1])*u+(flee[1]-stop[1])*braced
            heading=atan2((stop[1]-start[1])/0.68,stop[0]-start[0])
            if braced:
                heading=atan2((flee[1]-stop[1])/0.68,flee[0]-stop[0])
            walker(s,(xa,ya),size*(1-.13*u),heading,t*31+n*pi,
                   mix(self.coat,self.floor,.20),planted=u>.98 and braced==0)
        # The entrance itself blocks off the last bit of reflected light.
        if t>.97:
            opacity=smoothstep(clamped((t-.97)/.45))
            cave_glass=pg.Surface((W,H),pg.SRCALPHA)
            pg.draw.polygon(cave_glass,(*BLACK,round(172*opacity)),
                            ((104,184),(110,149),(123,135),(150,135),(166,148),(171,182)))
            s.blit(cave_glass,(0,0))

    def _segment(self, s, a, b, wa, wb, shade):
        dx,dy=b[0]-a[0],b[1]-a[1]
        length=max(1,hypot(dx,dy))
        nx,ny=-dy/length,dx/length
        outline=((a[0]+nx*wa,a[1]+ny*wa),(b[0]+nx*wb,b[1]+ny*wb),
                 (b[0]-nx*wb,b[1]-ny*wb),(a[0]-nx*wa,a[1]-ny*wa))
        poly(s, BLACK, outline)
        inner=tuple((x*.77+anchor[0]*.23,y*.77+anchor[1]*.23)
                    for (x,y),anchor in zip(outline,(a,b,b,a)))
        poly(s, shade, inner)
        # A very thin edge where the backlight catches the armor, no flash.
        pg.draw.line(s, mix(COLD, shade, .34), inner[0], inner[1], 2)

    def _loom(self,s,t):
        s.blit(self.detail,(0,0))
        push=smoothstep(clamped((t-1.40)/1.97))
        size=.61+.52*push
        cy=169+48*push
        # Only head, antennae and front limbs emerge; the body is still behind the doorway.
        def pt(a,b):
            return round(135+a*size), round(cy+b*size)

        shadow=pg.Surface((W,H),pg.SRCALPHA)
        pg.draw.ellipse(shadow,(4,8,12,183),
                       (round(28-9*push),round(332-6*push),round(215+21*push),round(73+26*push)))
        s.blit(shadow,(0,0))
        for side,at in ((-1,2.13),(1,2.99)):
            plant=smoothstep(clamped((t-at+.32)/.32))
            elbow=pt(side*(65+7*plant),34+10*plant)
            ankle=pt(side*(54+18*plant),92+29*plant)
            toe=pt(side*(45+18*plant),102+30*plant)
            self._segment(s,pt(side*37,4),elbow,13*size,11*size,IRON)
            self._segment(s,elbow,ankle,11*size,5.9*size,mix(IRON,BRONZE,.21))
            pg.draw.circle(s,BLACK,elbow,max(2,round(9*size)))
            self._segment(s,ankle,toe,5*size,2.6*size,mix(IRON,BRONZE,.28))
            pg.draw.line(s,BRONZE,pt(side*(49+18*plant),100+30*plant),toe,2)
            age=t-at
            if 0<=age<.43:
                for x,y,drift,width in self.dust[:10]:
                    u=age/.43
                    px=toe[0]+x*(.15+.56*u)
                    py=toe[1]-y*2*u*(1-u)+drift*u
                    s.fill(mix(self.edge,self.floor,u),(round(px),round(py),width,1))

        # Both antennae bend out of the silhouette. The tapered jaws read as
        # an ant in profile rather than a helmet with a glowing face.
        for side in (-1,1):
            sway=sin(t*3.1+side)*2
            points=[pt(side*22,-22),pt(side*39,-62),pt(side*(63+sway),-69)]
            pg.draw.lines(s,BLACK,False,points,max(3,round(5*size)))
            pg.draw.lines(s,mix(COLD,IRON,.41),False,points,max(1,round(1.5*size)))
            outline=[pt(side*a,b) for a,b in ((10,25),(37,20),(44,40),(29,63),(14,58),(27,40),(13,40))]
            poly(s,BLACK,outline)
            pg.draw.lines(s,mix(BRONZE,RIM,.26),False,outline[1:4],2)
        head=[pt(a,b) for a,b in ((-47,8),(-44,-22),(-30,-38),(0,-40),(33,-36),
                                  (48,-20),(47,8),(30,27),(0,34),(-31,27))]
        poly(s,BLACK,head)
        crown=[pt(a,b) for a,b in ((-39,-19),(-27,-33),(0,-36),(28,-32),(39,-19),
                                   (27,-14),(-23,-14))]
        poly(s,mix(IRON,self.coat,.12),crown)
        pg.draw.lines(s,mix(COLD,IRON,.49),False,head[1:6],2)
        visor=[pt(a,b) for a,b in ((-41,-9),(-20,-15),(0,-11),(20,-15),(40,-8),
                                   (22,-4),(0,-7),(-22,-4))]
        poly(s,mix(IRON,BRONZE,.36),visor)
        # Tiny late glints, positioned at the sides of the head, not a sparkle.
        if t>3.36:
            for sign in (-1,1):
                pg.draw.line(s,mix(IRON,RIM,.57),pt(sign*27,2),pt(sign*33,0),2)
        for n,(x,y,theta) in enumerate(((49,402,-1.02),(222,417,-2.01))):
            creep=smoothstep(clamped((t-2.12-n*.20)/.42))
            walker(s,(x+(-1 if n==0 else 1)*17*creep,y+7*creep),1.89-n*.23,
                   theta,n*pi,mix(self.coat,self.floor,.28),planted=True)

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        if t<1.40:
            self._retreat(s,t)
        else:
            self._loom(s,t)
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
