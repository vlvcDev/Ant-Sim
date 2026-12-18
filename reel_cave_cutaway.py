"""A low-angle four-second view from under an unstable cave ceiling."""

from math import atan2, sin
from random import Random

import pygame as pg

from reel_cinematic import ShotLens

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker, walker_shadow
from reel_timing import FPS
from reel_scene_lettering import inscribe, reveal


def visible_line(points, progress):
    """A partial seam, interpolated so the crack grows between vertices."""
    phase = clamped(progress) * (len(points)-1)
    index = min(int(phase), len(points)-2)
    (x,y), (tx,ty) = points[index:index+2]
    u = phase-index
    return [*points[:index+1], (round(x+(tx-x)*u), round(y+(ty-y)*u))]


def spotter_pose(t):
    """Position, head lift and foot plant for the one ant who notices."""
    run = clamped((t-.34)/1.30)
    # Most of the approach is a rush; brake only on the last few strides.
    run = 1.-(1.-run)**1.38
    look = smoothstep(clamped((t-1.63)/.27))
    recoil = smoothstep(clamped((t-3.49)/.27))
    return (-30+166*run-11*recoil,382-57*run+6*recoil,look,run,1.49 <= t < 3.49)


class CaveInCutaway:
    """Rushing ants and cracking rock, with the fall reserved for gameplay."""

    # The first hairline opens directly above the spotter. Later branches
    # fan outward across the ceiling without outlining a detachable rock.
    seams = (
        (1.18, 2.06, ((123,61),(132,84),(126,107),(143,127),(136,148),
                      (151,169),(145,191),(163,210),(160,247))),
        (1.96, 1.10, ((126,107),(105,114),(94,132),(70,135),(49,157),(22,159))),
        (2.43, .90, ((143,127),(166,120),(182,139),(205,138),(238,157))),
        (2.96, .76, ((151,169),(128,176),(111,193),(90,194),(73,214))),
        (3.39, .54, ((163,210),(182,202),(199,217),(217,218),(229,233))),
    )

    def __init__(self, palette, colors, *, looks=()):
        self.colors = colors
        self.looks = looks
        self.dark = mix(palette.shadow, INK, .55)
        self.floor = mix(palette.floor, self.dark, .36)
        self.rock = mix(palette.rock, self.dark, .26)
        self.edge = mix(palette.edge, palette.floor, .43)
        self.backlight = mix(palette.edge, (213,197,141), .48)
        self.lens = ShotLens("cave-in")
        self.canvas = pg.Surface((W,H)).convert()
        self.back = self._wall()
        self.slab = self._slab()
        self.pebbles = ((1.47,130,239,-13,2), (1.74,155,245,18,2),
                        (2.13,98,237,-23,3), (2.45,146,246,9,4),
                        (2.78,192,227,26,3), (2.97,114,235,-28,3),
                        (3.27,160,246,12,4), (3.47,145,244,-20,4),
                        (3.55,180,243,17,5), (3.66,131,246,-14,3))
        self.coats = colors or ((152,202,183),(186,152,207))
        self.shadows = pg.Surface((W,H),pg.SRCALPHA)
        # Keep the rushing lanes physically behind the spotter's foreground
        # lane, including when their wide rear legs reach back.
        self.runners = ((.00,286,1.45),(.18,303,1.50),(.41,281,1.25),
                        (.63,297,1.66),(.82,287,1.55),(1.07,300,1.21),
                        (1.36,284,1.45),(1.64,303,1.41),(1.97,281,1.62),
                        (2.15,298,1.52),(2.51,283,1.32),(2.74,295,1.43))

    def _wall(self):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        poly(s,mix(self.floor,self.backlight,.24),
             ((0,275),(55,234),(108,214),(203,231),(270,279),(270,415),(0,415)))
        poly(s,mix(self.dark,self.rock,.72),
             ((0,206),(39,194),(47,229),(32,253),(48,272),(31,297),(0,305)))
        poly(s,self.rock,
             ((270,186),(235,185),(228,223),(241,250),(226,271),(243,298),(270,312)))
        poly(s,self.floor,
             ((0,326),(49,305),(101,291),(175,289),(235,304),(270,330),(270,480),(0,480)))
        poly(s,mix(self.floor,self.backlight,.21),
             ((46,338),(101,300),(172,298),(221,321),(241,383),(121,399),(50,370)))
        glow(s,(137,288),89,self.backlight,.77)
        for seam in (((17,393),(65,373),(123,379),(172,367),(243,374)),
                     ((27,440),(88,433),(147,445),(241,422)),
                     ((100,332),(82,351),(78,372),(58,393)),
                     ((183,328),(200,357),(233,366),(243,403))):
            pg.draw.lines(s,mix(self.floor,self.dark,.57),False,seam,2)
        rng = Random(25022)
        for _ in range(175):
            x,y = rng.randrange(W),rng.randrange(298,H)
            s.fill(mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.08,.21)),
                   (x,y,rng.randrange(2,7),rng.randrange(1,3)))
        dress(s, (
            ('scree', 55, 308, 0.88), ('caps', 239, 320, 1.02),
            ('fern', 15, 360, 1.16), ('scree', 231, 393, 1.16),
            ('bones', 186, 433, 1.26), ('scree', 52, 442, 1.48),
        ), self.rock, self.edge, self.dark, 25023)
        return s

    def _slab(self):
        s = pg.Surface((W,H),pg.SRCALPHA)
        lip = ((0,195),(31,203),(47,230),(71,239),(87,257),(111,253),
               (134,271),(160,261),(182,250),(204,256),(221,240),(246,230),(270,207))
        top = ((0,-12),(270,-12))
        poly(s,self.dark,(*top,*reversed(lip)))
        rim = tuple((x,y-7-(i%3)*2) for i,(x,y) in enumerate(lip))
        poly(s,self.rock,(*top,*reversed(rim)))
        for points,tone in (
            (((0,28),(49,38),(87,77),(75,111),(32,99),(0,113)),.12),
            (((78,21),(128,15),(178,38),(195,67),(147,111),(100,91)),.17),
            (((192,27),(239,18),(270,37),(270,134),(224,112),(199,93)),.09),
            (((0,142),(38,125),(71,159),(68,196),(35,200),(0,183)),.10),
            (((79,166),(117,143),(165,162),(177,206),(156,242),(136,258),
               (115,243),(96,248),(75,224)),.14),
            (((178,182),(221,149),(270,154),(270,198),(244,221),(218,227),
               (203,243),(183,234)),.18),
        ):
            poly(s,mix(self.rock,self.edge,tone),points)
        pg.draw.lines(s,mix(self.rock,self.backlight,.26),False,rim[2:11],2)
        pg.draw.lines(s,mix(self.rock,self.dark,.65),False,((123,38),(106,68),(117,93)),2)
        rng = Random(1480)
        for _ in range(118):
            x,y=rng.randrange(W),rng.randrange(15,242)
            p=s.get_at((x,y))
            if p.a:
                s.fill(mix(p[:3],self.edge,rng.uniform(.06,.13)),(x,y,min(5,W-x),1))
        return s

    def _falling(self, s, t, wobble, drop):
        for when,x,y,drift,size in self.pebbles:
            age=t-when
            if not 0 <= age < .75:
                continue
            px=x+wobble+drift*age
            py=y+drop+235*age*age
            if py > 346:
                py=346-25*sin(clamped((py-346)/42)*3.14)
            poly(s,self.dark,((px-size,py),(px,py-size),(px+size,py-1),
                              (px+size*.6,py+size),(px-size*.5,py+size*.5)))
            pg.draw.line(s,self.edge,(round(px-size*.6),round(py)),
                         (round(px),round(py-size*.72)),max(1,size//3))

    def _ants(self,t):
        cast = []
        for i,(start,lane,size) in enumerate(self.runners):
            progress = (t-start)/(1.44+.09*(i%3))
            if not 0. <= progress <= 1.:
                continue
            x,y = -26+325*progress,lane-29*progress
            color = self.coats[i%len(self.coats)]
            cast.append(((x,y),size,atan2(-29/.68,325),progress*52+i*1.31,
                         mix(color,self.floor,.21),False,1.18,0.,i%len(self.coats)))
        x,y,look,run,planted = spotter_pose(t)
        if t >= .34:
            cast.append(((x,y),2.75,atan2(-57/.68,166)-.17*look,run*40,
                         self.coats[0],planted,1.12,look,0))
        return sorted(cast,key=lambda pose: pose[0][1])

    def draw(self,target,frame):
        t = max(0,min(FRAMES-1,frame))/FPS
        s = self.canvas
        s.blit(self.back,(0,0))
        # The roof stays in place. Only the seams widen and chips fall;
        # the actual boulder first appears on the gameplay camera.
        shift = smoothstep(clamped((t-1.65)/1.55))
        wobble = round(sin(t*30)*shift*2.)
        roof_y = -14
        s.blit(self.slab,(wobble,roof_y))
        bevel = mix(self.rock,self.backlight,.50)
        for i,(start,duration,points) in enumerate(self.seams):
            if t < start:
                continue
            age = t-start
            crack = [(x+wobble,y+roof_y)
                     for x,y in visible_line(points,age/duration)]
            width = round(1 + (3 if i == 0 else 1) * smoothstep(clamped(age/1.1)))
            pg.draw.lines(s,bevel,False,[(x,y+1) for x,y in crack],width+1)
            pg.draw.lines(s,self.dark,False,crack,width)
        # Keep the inscription attached to the slab but above the seams.
        inscribe(s,"CAVE-IN",(96+wobble,71+roof_y),mix(self.edge,self.backlight,.35),
                 .84*reveal(t,2.06,3.75),tilt=.32)
        self._falling(s,t,wobble,0)
        ants = self._ants(t)
        # Shadows are translucent floor details, never painted on shells.
        # Bodies are sorted by ground contact, not by narrative importance.
        self.shadows.fill((0,0,0,0))
        for center,size,*_ in ants:
            walker_shadow(self.shadows,center,size,(11,15,18,115))
        s.blit(self.shadows,(0,0))
        for center,size,bearing,phase,color,planted,gait,look,index in ants:
            walker(s,center,size,bearing,phase,color,planted=planted,gait=gait,
                   look_up=look,shadow=False,
                   look=self.looks[index] if index < len(self.looks) else None,
                   role="worker" if size==2.75 else "warrior")
        self.lens.present(s,target,t)
