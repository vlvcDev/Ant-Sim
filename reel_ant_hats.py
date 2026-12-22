"""Experimental cosmetic headwear, built in the same projected space as the rig.

Hats have no simulation state. A prototype may choose an explicit hat by
replacing the immutable colony look; regular colony generation stays hatless.
"""
from hashlib import blake2s
from unicodedata import normalize
from math import cos, sin, tau

import pygame as pg

HATS = ("cowboy", "top-hat", "wizard", "crown", "hard-hat", "pirate", "beanie", "propeller")
INK = (11, 16, 31)


def colony_hat(name):
    name = " ".join(normalize("NFKC", name).casefold().split())
    return HATS[blake2s(name.encode("utf8"), person=b"AntHatV1",
                         digest_size=1).digest()[0] % len(HATS)]


def draw_hat(tile, project, hat, density):
    """Attach brim to rear/top of head; all surfaces share head yaw and pose."""
    if hat not in HATS:
        raise ValueError(f"Unknown hat: {hat}")
    # Center slightly behind the eyes. x runs down the ant's forward axis.
    def p(x,y,z):
        return project(4.55+1.13*x, 1.13*y, 3.24+1.28*z)

    edge=max(1,round(density*.32))

    def poly(points, color, outline=True):
        pts = [p(*q) for q in points]
        pg.draw.polygon(tile, color, pts)
        if outline and edge:
            pg.draw.polygon(tile, INK, pts, edge)

    def line(points, color, width=1):
        pg.draw.lines(tile,color,False,[p(*q) for q in points],max(1,round(density*width)))

    def oval(rx,ry,z,x=0,y=0):
        return [(x+rx*cos(i*tau/12),y+ry*sin(i*tau/12),z) for i in range(12)]

    def loft(bottom, top, base, shade, light, rim=True):
        # Painter's order for the side facets, followed by the crown.
        sides = [(bottom[i-1], bottom[i], top[i], top[i-1]) for i in range(len(bottom))]
        for side in sorted(sides,key=lambda s:sum(p(*q)[1] for q in s)):
            xs=[p(*q)[0] for q in side]
            poly(side,shade if sum(xs)/4 > p(0,0,0)[0] else base,False)
        poly(top,light,rim)
        if edge:
            pg.draw.lines(tile,INK,False,[p(*q) for q in top],edge)

    def brim(rx,ry,color):
        poly(oval(rx,ry,0.),color)
    def band(rx,ry,z,h,color,shade):
        loft(oval(rx,ry,z),oval(rx,ry,z+h),color,shade,color,False)

    if density == 1:
        # At native pixel size a solid silhouette communicates better than
        # outlining a one-pixel brim and covering the entire color.
        edge=0

    if hat == "cowboy":
        # Broad upturned felt brim and a pinched, creased top.
        b=[(-2.3,-3.3,.65),(.9,-3.5,.8),(2.25,-1.8,.05),(2.4,1.8,.05),
           (.9,3.5,.8),(-2.3,3.3,.65),(-2.75,0,.1)]
        poly(b,(180,116,58))
        band(1.65,1.7,.18,.6,(68,40,28),(46,29,26))
        loft(oval(1.65,1.7,.78),oval(1.35,1.35,2.3),
             (180,116,58),(121,74,43),(220,155,85))
        line(((-1.0,0,2.33),(1.0,0,2.33)),(100,59,34),.65)
    elif hat == "top-hat":
        brim(2.5,2.8,(65,67,82))
        loft(oval(1.55,1.7,.1),oval(1.85,1.95,3.65),
             (54,58,75),(32,36,51),(89,91,110))
        band(1.66,1.82,.2,.65,(170,48,67),(102,29,50))
        poly(oval(1.85,1.95,3.65),(89,91,110))
        line(((-.9,-1.35,3.66),(.7,-1.55,3.66)),(146,148,168),.55)
    elif hat == "wizard":
        brim(2.5,2.9,(99,74,173))
        loft(oval(1.74,1.8,.1),oval(.65,.71,3.35,x=-.65),
             (112,81,193),(61,44,125),(146,110,213),False)
        loft(oval(.65,.71,3.35,x=-.65),oval(.05,.05,4.75,x=-1.55,y=.35),
             (132,99,205),(76,49,142),(177,143,244),False)
        band(1.72,1.78,.14,.48,(231,178,74),(137,92,45))
    elif hat == "crown":
        band(1.65,1.9,0.,.6,(219,161,53),(147,91,35))
        for i in sorted(range(8),key=lambda i:p(1.65*cos(i*tau/8),1.9*sin(i*tau/8),0)[1]):
            a=i*tau/8
            def q(k,z): return (1.65*cos(a+k),1.9*sin(a+k),z)
            poly([q(-.39,.44),q(-.39,1.3),q(0,2.7 if i%2==0 else 2.15),
                  q(.39,1.3),q(.39,.44)],(246,199,83) if i%2==0 else (198,135,39))
            if i%2==0:
                poly([q(-.12,.75),q(0,1.35),q(.12,.75),q(0,.56)],(177,40,60),False)
    elif hat == "hard-hat":
        brim(2.55,2.35,(229,161,36))
        loft(oval(2.0,1.95,.05),oval(1.45,1.4,1.85),
             (241,181,50),(179,112,24),(255,216,91))
        loft(oval(1.45,1.4,1.85),oval(.65,.55,2.45),
             (244,195,64),(204,135,32),(255,230,131))
        poly(((1.8,-.65,.72),(2.35,-.65,.72),(2.35,.65,.72),(1.8,.65,.72),
              (1.6,.65,1.6),(1.6,-.65,1.6)),(56,64,74))
        poly(((2.38,-.43,.82),(2.38,.43,.82),(1.96,.43,1.48),(1.96,-.43,1.48)),(255,244,180),False)
    elif hat == "pirate":
        brim(1.9,2.65,(54,48,61))

        for sign in sorted((-1,1),key=lambda sign:p(sign,0,0)[1]):
            poly(((sign*.8,-2.8,.1),(sign*.8,-3.1,1.5),(sign*.8,-1.7,2.25),
                  (sign*.8,0,3.35),(sign*.8,1.7,2.25),(sign*.8,3.1,1.5),
                  (sign*.8,2.8,.1)),(64,57,73))
            line(((sign*.8,-3.1,1.5),(sign*.8,-1.7,2.25),(sign*.8,0,3.35),
                  (sign*.8,1.7,2.25),(sign*.8,3.1,1.5)),(218,180,91),.4)
            poly(((sign*.84,-.55,1.9),(sign*.84,0,2.25),(sign*.84,.55,1.9),
                  (sign*.84,0,1.55)),(219,212,193),False)
    elif hat == "beanie":
        loft(oval(1.95,1.95,0.),oval(1.45,1.45,1.9),
             (158,55,81),(104,32,57),(199,86,111))
        loft(oval(1.45,1.45,1.9),oval(.45,.45,2.6),
             (177,66,93),(117,40,65),(224,112,135))
        band(2.,2.,0.,.45,(220,118,143),(148,55,84))
        line(((-1.15,0,2.3),(0,0,2.61),(1.15,0,2.3)),(247,157,175),.55)
        poly(oval(.65,.65,3.02),(233,167,184))
    elif hat == "propeller":
        loft(oval(1.85,1.95,0.),oval(1.35,1.4,1.8),
             (63,138,165),(39,82,120),(117,192,205))
        poly(((-1.35,-.4,1.8),(1.35,-.4,1.8),(1.2,.45,1.8),(-1.2,.45,1.8)),(238,165,59),False)
        band(.27,.27,1.8,1.0,(190,169,93),(105,89,52))
        poly(((-.45,-.25,2.87),(-1.0,-2.7,2.87),(-.28,-3.05,2.87),
              (.35,-.35,2.87),(1.,2.7,2.87),(.28,3.05,2.87)),(238,184,76))
