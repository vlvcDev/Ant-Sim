"""A low-angle four-second view from under an unstable cave ceiling."""

from math import atan2, sin
from random import Random

import pygame as pg

from reel_cinematic import ShotLens

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker, walker_shadow
from reel_motion import turn_toward
from reel_timing import FPS
from reel_scene_lettering import inscribe, reveal


# The main fracture and the smaller branching seams belong to the moving slab.
CRACK = ((31,101),(57,113),(75,144),(99,138),(112,165),(138,159),
         (157,179),(176,163),(194,188),(217,184),(234,210),(258,205))
BRANCHES = (((75,144),(69,169),(83,187)), ((138,159),(143,131),(162,116),(161,93)),
            ((194,188),(187,214),(202,232)), ((234,210),(242,191),(257,180)))


def visible_line(points, progress):
    """A partial seam, interpolated so the crack grows between vertices."""
    phase = clamped(progress) * (len(points)-1)
    index = min(int(phase), len(points)-2)
    (x,y), (tx,ty) = points[index:index+2]
    u = phase-index
    return [*points[:index+1], (round(x+(tx-x)*u), round(y+(ty-y)*u))]


class CaveInCutaway:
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
        self.haze = pg.Surface((W,H), pg.SRCALPHA)
        rng = Random(30761)
        self.pebbles = [(when, x, y, drift, size)
                        for when, x, y, drift, size in
                        ((.58,71,240,17,2), (1.08,168,248,-17,4), (1.51,212,239,-15,4),
                         (1.94,124,268,-22,5), (2.18,199,235,19,5), (2.43,88,253,22,6),
                         (2.64,169,255,-13,6), (2.83,137,267,14,9), (3.17,185,244,18,9))]
        self.grit = tuple((rng.uniform(.85,3.80), rng.randrange(41,245),
                           rng.randrange(220,277), rng.uniform(-34,34), rng.randrange(1,4))
                          for _ in range(68))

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

    def draw(self, target, frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        s.blit(self.back,(0,0))
        shift = smoothstep(clamped((t-2.53)/1.4))
        wobble = round(sin(t*30)*(1+4*shift)*smoothstep(clamped((t-1.35)/.45)))
        drop = round(shift*19 + max(0,t-3.65)*28)
        if drop > 5:
            s.fill(self.rock,(0,0,W,drop-5))
        s.blit(self.slab,(wobble,drop-5))
        inscribe(s,"CAVE-IN",(96+wobble,69+drop-5),mix(self.edge,self.backlight,.35),
                 .84*reveal(t,2.14,3.76),tilt=.32)

        def fracture(points, progress, thickness):
            line = [(x+wobble,y+drop-5) for x,y in visible_line(points,progress)]
            pg.draw.lines(s,mix(self.rock,self.backlight,.36),False,
                          [(x,y+2) for x,y in line],thickness+2)
            pg.draw.lines(s,self.dark,False,line,thickness)

        if t >= .82:
            fracture(CRACK,(t-.82)/2.42,round(2+3*shift))
        for start,branch in zip((1.41,2.02,2.52,3.05),BRANCHES):
            if t >= start:
                fracture(branch,(t-start)/.56,round(1+shift*2))

        for i, color in enumerate(self.colors):
            # Front ants cross in different lanes. They break away as the
            # dust thickens; the cutaway never depicts the real impact twice.
            start=(-15,285)[i]
            sign=(1,-1)[i]
            approach=smoothstep(clamped((t-i*.37)/2.15))
            retreat=smoothstep(clamped((t-2.62-i*.18)/1.20))
            x=start+sign*(117*approach-53*retreat)
            y=(391,337)[i]+(8,-13)[i]*approach+13*retreat
            start_bearing = atan2((8,-13)[i]/.68, sign*117)
            depart_bearing = atan2(13/.68,-sign*53)
            turn_start = max(2.31+i*.18, 2.15+i*.37)
            turn = smoothstep(clamped((t-turn_start)/(2.62+i*.18-turn_start)))
            bearing = depart_bearing if retreat else turn_toward(start_bearing, depart_bearing, turn)
            walker(s,(x,y),(1.96,1.61)[i],bearing,approach*31+retreat*20+i,
                   mix(color,self.floor,.18),planted=(approach in (0,1) and retreat in (0,1)),
                   look=self.looks[i] if i < len(self.looks) else None,role="worker" if i==0 else "warrior")

        self._falling(s,t,wobble,drop)
        self.haze.fill((0,0,0,0))
        for when,x,y,velocity,sz in self.grit:
            age=t-when
            if 0 < age < 1.12:
                px=round(x+velocity*age+wobble*.3)
                py=round(y+age*(22+36*age)+drop*.45)
                power=smoothstep(clamped(age/.12)) * (1-age/1.12)
                pg.draw.ellipse(self.haze,(*self.backlight,round(power*(66+55*shift))),
                                (px,py,sz*2,sz))
        if t > 2.6:
            # Backlit dust wafts down from the seam but leaves the floor readable.
            for x,y,d in ((71,266,48),(131,283,67),(191,268,58),(221,251,35)):
                grow=smoothstep(clamped((t-2.6)/1.34))
                pg.draw.ellipse(self.haze,(*self.backlight,round(33*grow)),
                                (round(x-d*grow/2),round(y+8*grow),round(d*grow+1),
                                 round(49*grow+1)))
        s.blit(self.haze,(0,0))
        self.lens.present(s,target,t)


def spotter_pose(t):
    """Position, head lift and foot plant for the one ant who notices."""
    run = clamped((t-.34)/1.30)
    # Most of the approach is a rush; brake only on the last few strides.
    run = 1.-(1.-run)**1.38
    look = smoothstep(clamped((t-1.63)/.27))
    recoil = smoothstep(clamped((t-3.49)/.27))
    return (-30+166*run-11*recoil,382-57*run+6*recoil,look,run,1.49 <= t < 3.49)


class BoulderCutaway(CaveInCutaway):
    """A low-angle rush through the chamber; only one ant clocks the ceiling."""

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
        super().__init__(palette,colors,looks=looks)
        self.lens = ShotLens("boulder")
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
        inscribe(s,"CAVE-IN",(96+wobble,71+roof_y),mix(self.edge,self.backlight,.35),
                 .84*reveal(t,2.06,3.75),tilt=.32)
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
