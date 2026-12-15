"""The Last Guard: a four-second tease for the Ore Siege Hero arrival."""

from math import atan2, hypot, pi, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_timing import FPS

GOLD = (238, 184, 99)
EDGE = (255, 233, 162)
BRONZE = (131, 79, 50)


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
            glow(s, (155, 363), 90, self.edge, .71)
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
        # They race inward in our fictional insert, without moving the real units.
        for n, (start, goal, delay, size) in enumerate((
                ((49,382),(112,207),.03,2.25), ((211,423),(157,224),.14,2.0))):
            u=clamped((t-delay)/1.53)
            p=smoothstep(u)
            x=start[0]+(goal[0]-start[0])*p
            y=start[1]+(goal[1]-start[1])*p
            turn=atan2(goal[1]-start[1],(goal[0]-start[0])*.68)
            walker(s,(x,y),size*(1-.21*p),turn,t*33+n*pi,self.coat)
            for j in range(4):
                age=((t*7-j*.2) % 1)
                s.fill(mix(self.floor,self.edge,.34*(1-age)),
                       (round(x+(j-2)*4),round(y+9+age*16),2,1))

    def _joint(self,s,a,b,wa,wb,coat):
        dx,dy=b[0]-a[0],b[1]-a[1]
        mag=max(1,hypot(dx,dy))
        x,y=-dy/mag,dx/mag
        outline=((a[0]+x*wa,a[1]+y*wa),(b[0]+x*wb,b[1]+y*wb),
                 (b[0]-x*wb,b[1]-y*wb),(a[0]-x*wa,a[1]-y*wa))
        poly(s,INK,outline)
        poly(s,coat,((a[0]+x*wa*.66,a[1]+y*wa*.66),(b[0]+x*wb*.58,b[1]+y*wb*.58),
                     (b[0]-x*wb*.70,b[1]-y*wb*.70),(a[0]-x*wa*.70,a[1]-y*wa*.70)))
        pg.draw.line(s,mix(coat,EDGE,.58),
                     (round(a[0]+x*wa*.33),round(a[1]+y*wa*.33)),
                     (round(b[0]+x*wb*.38),round(b[1]+y*wb*.38)),2)

    def _plant(self,s,t):
        s.blit(self.detail,(0,0))
        # A Hero leg uncoils from the unlit tunnel. Never draw the head or body.
        reach=smoothstep(clamped((t-1.72)/.98))
        settle=max(0.,1-(t-2.70)/.22) if t>=2.70 else 0.
        knee=(193-32*reach,257+17*reach)
        foot=(188-60*reach,305+54*reach+3*settle)
        ankle=(foot[0]+10, foot[1]-10*reach)
        if reach>.05:
            glow(s,(145,346),round(18+53*reach),GOLD,reach*.77)
            pg.draw.ellipse(s,self.dark,(round(foot[0]-28),round(foot[1]+1),
                                        round(24+28*reach),max(3,round(13*reach))))
            self._joint(s,(219,234),knee,19,11,mix(BRONZE,INK,.10))
            self._joint(s,knee,ankle,12,5,mix(BRONZE,GOLD,.60))
            self._joint(s,ankle,foot,6,3,mix(BRONZE,GOLD,.46))
            # Two plate seams and a hooked toe break the silhouette into an insect limb.
            for u in (.29,.53):
                sx=knee[0]+(ankle[0]-knee[0])*u
                sy=knee[1]+(ankle[1]-knee[1])*u
                pg.draw.line(s,BRONZE,(round(sx-7),round(sy-4)),(round(sx+7),round(sy+3)),2)
            poly(s,INK,((foot[0]-1,foot[1]-5),(foot[0]+5,foot[1]+1),
                        (foot[0]-7,foot[1]+4),(foot[0]-8,foot[1]+1)))
            pg.draw.line(s,GOLD,(round(foot[0]-2),round(foot[1])),
                         (round(foot[0]-6),round(foot[1]+2)),2)
            pg.draw.circle(s,INK,(round(knee[0]),round(knee[1])),10)
            pg.draw.circle(s,BRONZE,(round(knee[0]),round(knee[1])),7)
            pg.draw.line(s,EDGE,(round(knee[0]-5),round(knee[1]-2)),
                         (round(knee[0]),round(knee[1]-5)),2)
            if t>3.08:
                a=smoothstep(clamped((t-3.08)/.50))
                px=knee[0]+(foot[0]-knee[0])*a
                py=knee[1]+(foot[1]-knee[1])*a
                s.fill(EDGE,(round(px-3),round(py-1),5,2))
        age=t-2.70
        if 0<=age<.52:
            for x,y,dy,width in self.dust:
                u=age/.52
                px=128+x*(.33+u)
                py=359-y*4*u*(1-u)+dy*u
                c=mix(self.edge,self.floor,u)
                s.fill(c,(round(px),round(py),width,1))
        # The defenders turn to look up, then hold; the cut doesn't reveal their fate.
        for index,(x,y,bearing) in enumerate(((56,399,-1.1),(210,414,-2.4))):
            turn=smoothstep(clamped((t-2.62-index*.09)/.24))
            walker(s,(x,y),2.22-index*.26,bearing+.32*(1-turn),index*pi,self.coat,planted=True)
        poly(s,self.dark,((194,0),(270,0),(270,251),(247,240),(220,247),(201,226),(204,158)))

    def draw(self,target,frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        if t<1.64:
            self._retreat(s,t)
        else:
            self._plant(s,t)
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
