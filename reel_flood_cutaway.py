"""Waterline cutaway for a naturally triggered Ore Siege flash flood."""

from math import atan2, sin
from random import Random

import pygame as pg

from reel_cutscene import FRAMES
from reel_cutscene_props import dress
from reel_cutscene_art import H, INK, W, clamped, glow, mix, poly, smoothstep, walker
from reel_flood_art import FOAM
from reel_pool import tint_pool_floor
from reel_motion import turn_toward
from reel_timing import FPS


def flood_front(t):
    """The lip holds, then a single widening front runs at the camera."""
    head = smoothstep(clamped((t-.35)/1.50))
    release = clamped((t-1.65)/2.35)
    return 179 + 24*head + 180*release**1.85


def crest_points(t, y):
    half = 19 + (y-179)*.51
    height = 2.1 + (y-179)*.052
    points = []
    for j in range(27):
        u = (j-13)/13
        x = 136+u*half
        brow = (-.65+u*u)*height
        foam = (.60*sin(j*1.77-t*8)+.40*sin(j*.68+t*6))*height*.39
        points.append((round(x), round((y+brow+foam)/2)*2))
    return points


class FloodCutaway:
    def __init__(self, palette, colors, *, looks=()):
        self.colors = colors
        self.looks = looks
        self.dark = mix(palette.shadow, INK, .51)
        self.rock = mix(palette.rock, self.dark, .22)
        self.floor = mix(palette.floor, self.dark, .17)
        self.edge = mix(palette.edge, FOAM, .17)
        self.canvas = pg.Surface((W,H)).convert()
        self.ground = self._channel()
        self.tinted = self.ground.convert_alpha()
        tint_pool_floor(self.tinted)
        self.mask = pg.Surface((W,H),pg.SRCALPHA)
        self.alpha = pg.Surface((W,H),pg.SRCALPHA)
        self.banks = self._banks()
        self.sill = self._sill()
        rng = Random(30452)
        self.spray = tuple((rng.uniform(-.98,.98),rng.uniform(.5,2.3),
                            rng.random(),rng.randint(1,3)) for _ in range(37))

    def _channel(self):
        s = pg.Surface((W,H)).convert()
        s.fill(self.dark)
        poly(s,mix(self.rock,self.edge,.23),
             ((81,151),(100,109),(160,108),(190,148),(183,206),(91,225)))
        poly(s,mix(self.dark,FOAM,.27),
             ((104,160),(111,129),(143,122),(164,134),(175,173),(155,207),(105,194)))
        poly(s,self.floor,
             ((0,404),(63,296),(95,238),(106,190),(163,185),(182,238),
              (208,302),(270,411),(270,480),(0,480)))
        poly(s,mix(self.floor,self.edge,.21),
             ((38,414),(88,324),(108,236),(119,181),(156,183),(171,238),
              (179,292),(235,401),(191,458),(87,460)))
        glow(s,(136,186),68,mix(self.edge,FOAM,.26),1.)
        for seam in (((21,434),(74,405),(113,404),(164,388),(238,401)),
                     ((79,351),(109,345),(142,357),(202,349)),
                     ((112,240),(109,277),(87,312),(86,337)),
                     ((152,220),(161,255),(158,285),(181,318))):
            pg.draw.lines(s,mix(self.floor,self.dark,.54),False,seam,2)
        rng = Random(559)
        for _ in range(235):
            x,y=rng.randrange(W),rng.randrange(170,H)
            s.fill(mix(s.get_at((x,y))[:3],self.edge,rng.uniform(.04,.20)),
                   (x,y,rng.randrange(2,9),rng.randrange(1,3)))
        dress(s, (
            ('scree', 121, 242, 0.7), ('scree', 156, 316, 0.88),
            ('bones', 224, 437, 1.28), ('scree', 52, 451, 1.36),
        ), self.rock, self.edge, self.dark, 560)
        return s

    def _banks(self):
        s = pg.Surface((W,H),pg.SRCALPHA)
        bands = (
            ((0,0),(102,0),(102,113),(111,163),(109,184),(92,223),(83,269),
             (65,303),(50,354),(14,412),(0,427)),
            ((270,0),(167,0),(172,102),(160,133),(166,172),(175,203),
             (188,239),(198,272),(227,322),(236,359),(270,416)),
        )
        for bank in bands:
            poly(s,self.rock,bank)
            pg.draw.lines(s,mix(self.edge,self.rock,.55),False,bank[3:],3)
        for shape,depth in (
            (((0,23),(56,28),(94,82),(86,149),(60,182),(19,174),(0,149)),.13),
            (((0,216),(41,194),(74,213),(68,265),(38,287),(0,282)),.18),
            (((0,332),(29,313),(49,325),(37,365),(17,394),(0,392)),.24),
            (((202,22),(270,35),(270,157),(229,163),(191,136),(188,83)),.12),
            (((194,187),(227,171),(270,185),(270,278),(240,284),(214,260)),.19),
            (((231,312),(270,288),(270,384),(251,372),(237,352)),.24),
        ):
            poly(s,mix(self.rock,self.edge,depth),shape)
        dress(s, (
            ('caps', 62, 208, 0.72), ('reeds', 30, 289, 0.88),
            ('scree', 243, 296, 0.85), ('reeds', 243, 359, 1.12),
            ('reeds', 15, 388, 1.26),
        ), self.rock, self.edge, self.dark, 561)
        return s

    def _sill(self):
        s = pg.Surface((W,H),pg.SRCALPHA)
        # The water is held back by a low uneven shelf at the mouth.
        poly(s,mix(self.rock,self.dark,.34),
             ((84,213),(103,198),(116,200),(126,207),(150,200),(164,198),
              (182,210),(177,219),(160,225),(110,228),(93,225)))
        pg.draw.lines(s,mix(self.rock,self.edge,.39),False,
                      ((97,215),(111,205),(126,209),(148,204),(165,202),(175,214)),2)
        return s

    def _water(self, t, points):
        self.mask.fill((0,0,0,0))
        poly(self.mask,(255,255,255,240),((108,145),(167,145),*reversed(points)))
        wet = self.tinted.copy()
        wet.blit(self.mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
        self.canvas.blit(wet,(0,0))
        amount=smoothstep(clamped((t-.18)/.95))
        foam=mix(self.edge,FOAM,.58+.34*amount)
        width=1+round(5*smoothstep(clamped((t-1.75)/1.68)))
        pg.draw.lines(self.canvas,mix(foam,self.floor,.39),False,points,width+2)
        pg.draw.lines(self.canvas,foam,False,[(x,y-1) for x,y in points],width)
        # All spray is tethered to the nose of the wave, never striped through the water.
        for j,(u,v,phase,size) in enumerate(self.spray):
            if t<2.1 or j>round(37*clamped((t-2.1)/1.52)):
                continue
            idx=round((u+1)*13)
            x,y=points[idx]
            a=(phase+t*v)%1.
            if a>.72:
                continue
            px=round(x+u*a*12)
            py=round(y+4*a-16*sin(a*3.14159)*(1+abs(u)*.24))
            self.canvas.fill(mix(foam,self.edge,.45*a),(px,py,size,1+size//2))

    def draw(self, target, frame):
        t=max(0,min(FRAMES-1,frame))/FPS
        s=self.canvas
        s.blit(self.ground,(0,0))
        # The rock shelf sinks under the front; the side walls always mask
        # the water, so it never looks like a separate flat asset.
        sink=smoothstep(clamped((t-1.56)/.86))
        if t >= 1.76:
            s.blit(self.sill,(0,round(17*sink)))
        self._water(t,crest_points(t,flood_front(t)))
        if t < 1.76:
            s.blit(self.sill,(0,round(17*sink)))
        s.blit(self.banks,(0,0))
        for i,color in enumerate(self.colors):
            enter=smoothstep(clamped((t-i*.31)/1.72))
            step=smoothstep(clamped((t-2.40-i*.17)/1.12))
            side=(-1,1)[i]
            x=(27,243)[i] - side*(62*enter-60*step)
            y=(405,373)[i] - (23+6*i)*enter + (29+12*i)*step
            approach = atan2(-(23+6*i)/.68,-side*62)
            depart = atan2((29+12*i)/.68,side*60)
            turn = smoothstep(clamped((t-2.07-i*.17)/.33))
            bearing = depart if step else turn_toward(approach, depart, turn)
            walker(s,(x,y),2.12-i*.17,bearing,24*enter+22*step+i,
                   mix(color,self.floor,.19),planted=(enter in (0,1) and step in (0,1)),
                   look=self.looks[i] if i < len(self.looks) else None,role="worker" if i==0 else "warrior")
        s.fill(INK,(0,0,W,14))
        s.fill(INK,(0,H-14,W,14))
        pg.transform.scale(s,target.get_size(),target)
