"""Optional headwear meshes projected, depth-tested and shaded on the ant rig."""
from functools import lru_cache
from collections import OrderedDict
from math import cos, sin, tau, floor, ceil

import numpy as np
import pygame as pg

from reel_hat_traits import HATS, colony_hat, colony_hat_variant, colony_wears_hat

INK = (11, 16, 31)

# The original material colors remain variant zero; other variants replace
# materials before shading, never geometry, light direction or depth.
HAT_PALETTES = {
    "cowboy": (
        ("Saddle", {}),
        ("Ivory", {(190,127,65):(224,205,166), (75,48,35):(70,44,34),
                   (115,73,42):(150,129,102)}),
        ("Black felt", {(190,127,65):(76,80,91), (75,48,35):(185,53,63),
                        (115,73,42):(38,43,53)})),
    "top-hat": (
        ("Scarlet band", {}),
        ("Gold band", {(174,45,68):(227,178,69)}),
        ("Jade band", {(174,45,68):(70,195,154)})),
    "wizard": (
        ("Amethyst", {}),
        ("Midnight", {(112,75,186):(61,107,186), (214,159,62):(205,221,231)}),
        ("Crimson", {(112,75,186):(174,51,93), (214,159,62):(244,181,97)})),
    "crown": (
        ("Ruby gold", {}),
        ("Sapphire silver", {(230,171,52):(182,201,216), (192,126,34):(133,150,169),
                             (249,191,69):(222,234,244), (130,83,32):(81,96,120),
                             (155,97,29):(103,116,142), (170,33,55):(43,112,221)}),
        ("Emerald copper", {(230,171,52):(217,125,74), (192,126,34):(155,76,48),
                            (249,191,69):(247,163,104), (130,83,32):(106,54,39),
                            (155,97,29):(127,65,40), (170,33,55):(36,183,113)})),
    "hard-hat": (
        ("Safety yellow", {}),
        ("Safety orange", {(235,176,43):(244,119,50)}),
        ("Chalk white", {(235,176,43):(223,228,225)})),
    "pirate": (
        ("Black gold", {}),
        ("Navy silver", {(55,51,66):(44,63,99), (62,56,74):(58,81,120),
                         (219,170,67):(198,215,231), (215,207,187):(224,235,241)}),
        ("Maroon brass", {(55,51,66):(100,40,52), (62,56,74):(133,56,68),
                          (219,170,67):(230,167,76), (215,207,187):(244,223,183)})),
    "beanie": (
        ("Rose", {}),
        ("Teal", {(170,60,87):(52,139,144), (218,112,140):(102,199,192),
                  (237,159,180):(183,231,220)}),
        ("Ochre", {(170,60,87):(174,116,51), (218,112,140):(224,177,81),
                   (237,159,180):(238,219,168)})),
    "propeller": (
        ("Primary", {}),
        ("Sherbet", {(64,142,170):(172,105,202), (211,71,73):(86,203,178),
                     (156,133,67):(118,92,149), (223,153,44):(226,110,64),
                     (247,195,66):(252,159,102), (232,85,63):(150,226,204)}),
        ("Lime pop", {(64,142,170):(121,173,65), (211,71,73):(226,155,62),
                      (156,133,67):(92,111,57), (223,153,44):(64,151,224),
                      (247,195,66):(108,204,252), (232,85,63):(255,204,104)})),
    "viking": (
        ("Iron & bone", {}),
        ("Bronze & bone", {(146,162,176):(192,127,79), (91,109,123):(129,78,51)}),
        ("Dark steel", {(146,162,176):(80,97,123), (91,109,123):(52,62,85),
                        (230,218,176):(226,184,111)})),
    "chef": (
        ("Classic white", {}),
        ("Patisserie", {(234,231,217):(237,188,204), (88,126,139):(162,65,101)}),
        ("Mint bakery", {(234,231,217):(190,231,211), (88,126,139):(54,140,116)})),
    "baseball": (
        ("Ballpark", {}),
        ("Away game", {(48,105,175):(179,62,66), (230,196,94):(232,214,185)}),
        ("Sandlot", {(48,105,175):(62,153,100), (230,196,94):(250,199,90)})),
    "jester": (
        ("Harlequin", {}),
        ("Carnival", {(177,52,104):(57,158,188), (77,63,157):(230,103,71),
                      (59,148,130):(115,83,178)}),
        ("Royal fool", {(177,52,104):(170,99,198), (77,63,157):(47,114,171),
                        (59,148,130):(219,166,57)})),
    "mushroom": (
        ("Fly agaric", {}),
        ("Indigo cap", {(205,63,60):(100,84,188), (246,227,187):(228,230,250)}),
        ("Golden cap", {(205,63,60):(225,158,57), (246,227,187):(253,241,180)})),
    "graduate": (
        ("Valedictorian", {}),
        ("Burgundy", {(62,65,81):(128,48,68), (218,170,61):(230,195,124)}),
        ("Navy & silver", {(62,65,81):(48,74,119), (218,170,61):(193,216,231)})),
    "traffic-cone": (
        ("Road work", {}),
        ("Hi-vis lime", {(241,111,38):(164,213,51), (60,64,71):(70,83,51)}),
        ("Work zone blue", {(241,111,38):(58,139,225), (60,64,71):(39,65,103)})),
    "frog": (
        ("Pond frog", {}),
        ("Strawberry frog", {(93,174,93):(215,90,112), (60,127,72):(163,58,81)}),
        ("Blue frog", {(93,174,93):(69,150,213), (60,127,72):(47,102,164)})),
}


def ring(rx, ry, z, x=0., y=0., n=12):
    return tuple((x+rx*cos(i*tau/n),y+ry*sin(i*tau/n),z) for i in range(n))


@lru_cache(maxsize=len(HATS))
def hat_mesh(hat):
    """Closed surfaces with real width/height; no painted disks on side bands."""
    faces = []
    def face(points, color):
        faces.append((tuple(points),color))
    def strips(lower, upper, color):
        for i in range(len(lower)):
            j=(i+1)%len(lower)
            face((lower[i],lower[j],upper[j],upper[i]),color)
    def body(levels, colors, top=None):
        for a,b,c in zip(levels,levels[1:],colors):
            strips(a,b,c)
        face(tuple(reversed(levels[0])),colors[0])
        if top is not None:
            face(levels[-1],top)
    def brim(rx,ry,color):
        body((ring(rx,ry,-.04),ring(rx,ry,.16)),(color,),color)
    def box(x0,x1,y0,y1,z0,z1,color,front=None):
        a=((x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0))
        b=tuple((x,y,z1) for x,y,_ in a)
        body((a,b),(color,),color)
        if front:
            face(((x1+.025,y0,z0),(x1+.025,y1,z0),(x1+.025,y1,z1),(x1+.025,y0,z1)),front)
    if hat=="cowboy":
        felt=(190,127,65)
        outer=tuple((2.7*cos(i*tau/12),3.65*sin(i*tau/12),
                     .12+.70*abs(sin(i*tau/12))**4) for i in range(12))
        lower=tuple((x,y,z-.18) for x,y,z in outer)
        inner=ring(1.65,1.65,.25)
        strips(lower,outer,felt)
        strips(outer,inner,felt)
        face(tuple(reversed(lower)),felt)
        levels=(ring(1.65,1.65,.15),ring(1.65,1.65,.73),
                ring(1.33,1.24,2.6))
        # A real hatband is a section of the crown, not a second solid cap.
        body(levels,((75,48,35),felt),felt)
        face(((-1.02,-.19,2.615),(1.02,-.19,2.615),(1.02,.19,2.615),
              (-1.02,.19,2.615)),(115,73,42))
    elif hat=="top-hat":
        slate=(63,65,82)
        brim(2.7,2.8,slate)
        body((ring(1.72,1.8,.12),ring(1.72,1.8,.83),
              ring(1.85,1.94,3.9)),((174,45,68),slate),slate)
    elif hat=="wizard":
        purple=(112,75,186)
        brim(2.8,3.,purple)
        body((ring(1.87,1.95,.11),ring(1.68,1.73,.64),
              ring(.65,.69,3.6,x=-.48),ring(.10,.10,5.15,x=-1.75,y=.5)),
             ((214,159,62),purple,purple),purple)
    elif hat=="crown":
        # Thick open ring with alternating points, dark inside, no solid disk.
        gold=(230,171,52)
        n=16
        a=ring(1.90,2.08,.03,n=n)
        b=ring(1.90,2.08,.70,n=n)
        top=tuple((x,y,2.8 if i%2==0 else 1.08) for i,(x,y,_) in enumerate(b))
        inner=tuple((x*.78,y*.78,z) for x,y,z in top)
        inside=ring(1.48,1.62,.03,n=n)
        strips(a,b,(192,126,34))
        strips(b,top,gold)
        strips(top,inner,(249,191,69))
        strips(inner,inside,(130,83,32))
        strips(inside,a,(155,97,29))
        # Red gems on four perpendicular outward-facing facets, planar on their wall.
        for i in range(0,n,4):
            j=(i+1)%n
            def along(t,z):
                return ((a[i][0]*(1-t)+a[j][0]*t)*1.012,
                        (a[i][1]*(1-t)+a[j][1]*t)*1.012,z)
            face((along(.24,.55),along(.50,.88),along(.76,.55),along(.50,.28)),(170,33,55))
    elif hat=="hard-hat":
        yellow=(235,176,43)
        brim(2.65,2.35,yellow)
        body((ring(2.0,1.95,.13),ring(1.81,1.76,1.18),
              ring(1.15,1.10,2.23),ring(.57,.53,2.49)),
             (yellow,yellow,yellow),yellow)
        box(1.45,2.40,-.79,.79,.55,1.64,(64,70,83),(255,242,162))
    elif hat=="pirate":
        # Single solid bicorne: thick continuous edge, not two overlapping panels.
        outline=((-3.15,.20),(-3.18,1.37),(-1.7,2.0),(0.,3.28),
                 (1.7,2.0),(3.18,1.37),(3.15,.20))
        a=tuple((-.90,y,z) for y,z in outline)
        b=tuple((.90,y,z) for y,z in outline)
        brim(1.75,2.50,(55,51,66))
        strips(a,b,(55,51,66))
        face(tuple(reversed(a)),(62,56,74))
        face(b,(62,56,74))
        # Embroidered upper edge as narrow surface strips on both panels.
        for sign in (-1,1):
            x=sign*.916
            for (y,z),(yy,zz) in zip(outline[1:-1],outline[2:]):
                face(((x,y,z-.10),(x,yy,zz-.10),(x,yy,zz-.28),(x,y,z-.28)),(219,170,67))
            face(((x,-.56,1.53),(x,0,2.16),(x,.56,1.53),(x,0,.95)),(215,207,187))
    elif hat=="beanie":
        rose=(170,60,87)
        body((ring(2.06,2.06,.0),ring(2.06,2.06,.52),ring(1.81,1.81,.59),
              ring(1.39,1.39,1.8),ring(.53,.53,2.61)),
             ((218,112,140),(218,112,140),rose,rose),rose)
        pom=(237,159,180)
        body((ring(.36,.36,2.55),ring(.80,.80,2.95),
              ring(.62,.62,3.5),ring(.10,.10,3.76)),(pom,pom,pom),pom)
    elif hat=="propeller":
        blue=(64,142,170)
        body((ring(1.98,2.02,.05),ring(1.88,1.94,.62),
              ring(1.25,1.30,1.84),ring(.41,.41,2.17)),
             ((211,71,73),blue,blue),blue)
        body((ring(.29,.29,2.10),ring(.29,.29,3.12)),((156,133,67),),(156,133,67))
        # Two broad blades and a visible hub, all solid geometry.
        for sign in (-1,1):
            a=tuple((x*sign,y*sign,z) for x,y,z in ((-.31,.0,3.07),
                    (-.74,2.35,3.07),(-.42,3.04,3.07),(.48,2.89,3.07),
                    (.65,1.67,3.07),(.28,.0,3.07)))
            b=tuple((x,y,z+.20) for x,y,z in a)
            strips(a,b,(223,153,44)); face(b,(247,195,66)); face(a,(223,153,44))
        body((ring(.47,.47,3.1),ring(.47,.47,3.38)),((232,85,63),),(232,85,63))
    elif hat=="viking":
        steel=(146,162,176)
        trim=(91,109,123)
        ivory=(230,218,176)
        body((ring(2.13,2.08,.0),ring(2.13,2.08,.48),ring(1.80,1.77,1.68),
              ring(.95,.92,2.53),ring(.45,.43,2.72)),(trim,steel,steel,steel),steel)
        # Horns turn outward, then up; use a continuous taper rather than
        # separate floating pieces. Each shoulder starts inside the helmet.
        for side in (-1,1):
            body((ring(.70,.65,.75,y=1.58*side,n=8),
                  ring(.73,.61,1.52,y=2.42*side,n=8),
                  ring(.53,.48,2.5,y=3.17*side,n=8),
                  ring(.27,.25,3.63,y=3.48*side,n=8),
                  ring(.045,.045,4.75,y=3.31*side,n=8)),
                 (trim,ivory,ivory,ivory),ivory)
    elif hat=="chef":
        cloth=(234,231,217)
        cuff=(88,126,139)
        def fluted(z,r):
            return tuple((r*(1.0 if i%2==0 else .78)*cos(i*tau/16),
                          r*(1.0 if i%2==0 else .78)*sin(i*tau/16),z) for i in range(16))
        body((ring(1.78,1.83,.0,n=16),ring(1.78,1.83,.92,n=16),
              fluted(1.38,2.55),fluted(2.77,2.75),fluted(3.55,2.16)),
             (cuff,cloth,cloth,cloth),cloth)
    elif hat=="baseball":
        canvas=(48,105,175)
        button=(230,196,94)
        # The visor faces along +u, not relative to the screen.
        visor=((.5,-1.55,.14),(2.65,-2.2,.14),(3.65,-1.48,.08),
               (4.0,0,.03),(3.65,1.48,.08),(2.65,2.2,.14),(.5,1.55,.14))
        below=tuple((x,y,z-.18) for x,y,z in visor)
        strips(below,visor,canvas); face(visor,canvas); face(below,canvas)
        body((ring(1.98,2.04,.07),ring(1.89,1.89,.63),ring(1.35,1.42,1.82),
              ring(.49,.49,2.23)),(canvas,canvas,canvas),canvas)
        body((ring(.35,.35,2.23),ring(.37,.37,2.43)),(button,),button)
        face(((1.91,-.46,.77),(1.91,.46,.77),(1.62,.42,1.42),
              (1.62,-.42,1.42)),button)
    elif hat=="jester":
        bells=(242,188,72)
        colors=((177,52,104),(77,63,157),(59,148,130))
        body((ring(1.92,1.94,.04),ring(1.92,1.94,.58),
              ring(1.56,1.55,1.18)),(colors[1],colors[0]),colors[0])
        for i,angle in enumerate((0,tau/3,2*tau/3)):
            dx,dy=cos(angle),sin(angle)
            c=colors[i]
            def r(radius,z,offset):
                return ring(radius,radius,z,x=dx*offset,y=dy*offset,n=8)
            body((r(.90,.95,.65),r(.78,2.4,1.35),r(.50,3.34,2.3),
                  r(.12,2.83,3.28)),(c,c,c),c)
            body((r(.25,2.54,3.3),r(.46,2.88,3.3),r(.30,3.23,3.3)),
                 (bells,bells),bells)
    elif hat=="mushroom":
        cap=(205,63,60)
        cream=(246,227,187)
        body((ring(1.53,1.57,.0),ring(1.65,1.66,.59)),(cream,),cream)
        body((ring(2.67,2.76,.62),ring(2.96,3.06,1.10),ring(2.25,2.35,2.25),
              ring(1.52,1.61,2.84)),(cream,cap,cap),cap)
        for x,y,r in ((-.72,-.51,.46),(.62,-.52,.44),(.04,.65,.46)):
            face(ring(r,r,2.858,x=x,y=y,n=8),cream)
        # Two tiny cream spots on the shoulder, honoring the slope.
        for side in (-1,1):
            face(((-.43,2.12*side,2.42),(.12,2.15*side,2.38),
                  (.39,1.77*side,2.71),(-.20,1.74*side,2.74)),cream)
    elif hat=="graduate":
        cloth=(62,65,81)
        tassel=(218,170,61)
        body((ring(1.75,1.80,.0),ring(1.75,1.8,.88),
              ring(1.55,1.57,1.55)),(cloth,cloth),cloth)
        # Four square corners and a thin slab, exactly aligned to the head.
        box(-2.70,2.70,-2.70,2.70,1.55,1.87,cloth)
        body((ring(.25,.25,1.87),ring(.27,.27,2.06)),(tassel,),tassel)
        face(((0,-.10,2.09),(0,.10,2.09),(2.69,2.69,1.93),
              (2.82,2.60,1.93)),tassel)
        box(2.58,2.82,2.65,2.90,.60,1.92,tassel)
        box(2.44,2.97,2.57,2.99,.20,.68,tassel)
    elif hat=="traffic-cone":
        plastic=(241,111,38)
        stripe=(238,239,223)
        box(-2.62,2.62,-2.62,2.62,.0,.26,(60,64,71))
        body((ring(2.01,2.01,.26),ring(1.57,1.57,1.18),
              ring(1.33,1.33,1.75),ring(.91,.91,2.62),
              ring(.67,.67,3.18),ring(.34,.34,4.06)),
             (plastic,stripe,plastic,stripe,plastic),plastic)
    elif hat=="frog":
        felt=(93,174,93)
        trim=(60,127,72)
        eye=(240,232,193)
        pupil=(24,31,38)
        body((ring(2.05,2.25,.04),ring(2.05,2.25,.44),
              ring(1.71,1.89,1.50),ring(.95,1.05,2.0)),
             (trim,felt,felt),felt)
        for side in (-1,1):
            def r(rad,z):
                return ring(rad,rad,z,x=.58,y=1.33*side,n=8)
            body((r(.58,1.25),r(.91,1.87),r(.72,2.72),r(.48,2.97)),
                 (felt,felt,felt),eye)
            face(ring(.27,.29,2.988,x=.71,y=1.33*side,n=8),pupil)
        # A curved little frog smile across the front surface.
        face(((1.91,-.58,.71),(1.93,-.31,.50),(1.95,.31,.50),
              (1.91,.58,.71),(1.87,.55,.81),(1.89,.30,.64),
              (1.89,-.30,.64),(1.87,-.55,.81)),trim)
    else:
        raise ValueError(f"Unknown hat: {hat}")
    return tuple(faces)


# Headwear projection is independent of legs, antennae, body dye and cave light.
# The sprite cache can miss on these frequently-changing non-hat properties.
_HAT_LAYERS = OrderedDict()
HAT_LAYER_LIMIT = 1024


def draw_hat(tile, project, hat, density, *, variant=0, cache_key=None):
    """Rasterize the hat in its own depth buffer, then composite above the rig.

    project returns precise screen x, y, and camera-space depth. Every triangle
    participates in the same depth test, so a band cannot paint over a crown
    and a rear crown tooth cannot paint through a nearer one.
    """
    key = (hat, variant, density, cache_key) if cache_key is not None else None
    if key is not None and key in _HAT_LAYERS:
        layer, pos = _HAT_LAYERS[key]
        _HAT_LAYERS.move_to_end(key)
        tile.blit(layer,pos)
        return
    projected=[]
    def p(x,y,z):
        # Put the brim behind the eyes; allow a little overhang on both sides.
        return project(4.65+1.08*x,1.08*y,3.16+1.22*z)
    if not 0 <= variant < 3:
        raise ValueError("Hat palette index must be 0, 1 or 2")
    materials=HAT_PALETTES[hat][variant][1]
    for points,color in hat_mesh(hat):
        color=materials.get(color,color)
        pts=np.asarray([p(*q) for q in points],dtype=np.float64)
        projected.append((pts,color))
    all_pts=np.concatenate([pts for pts,_ in projected])
    edge=max(0,round(density*.28)) if density>1 else 0
    left=max(0,floor(all_pts[:,0].min())-edge-2)
    top=max(0,floor(all_pts[:,1].min())-edge-2)
    right=min(tile.get_width(),ceil(all_pts[:,0].max())+edge+2)
    bottom=min(tile.get_height(),ceil(all_pts[:,1].max())+edge+2)
    if right<=left or bottom<=top:
        return
    w,h=right-left,bottom-top
    depths=np.full((w,h),-np.inf)
    colors=np.zeros((w,h,3),np.uint8)
    for pts,color in projected:
        pts=pts-np.array([left,top,0.])
        # Surface normal in camera coordinates, for consistent directional light.
        normal=np.cross(pts[1]-pts[0],pts[2]-pts[0])
        length=np.linalg.norm(normal)
        if length<1e-8:
            continue
        normal/=length
        # Orient the visible normal toward the camera. Lighting from upper left.
        if normal[2]<0:
            normal=-normal
        light=.70+.37*max(0.,float(np.dot(normal,(-.47,-.52,.70))))
        tint=tuple(min(255,round(c*light)) for c in color)
        # Triangulate the small convex surface as a fan.
        for i in range(1,len(pts)-1):
            a,b,c=pts[0],pts[i],pts[i+1]
            x0=max(0,floor(min(a[0],b[0],c[0])))
            x1=min(w,ceil(max(a[0],b[0],c[0]))+1)
            y0=max(0,floor(min(a[1],b[1],c[1])))
            y1=min(h,ceil(max(a[1],b[1],c[1]))+1)
            if x0>=x1 or y0>=y1:
                continue
            dx,dy=b[:2]-a[:2]
            ex,ey=c[:2]-a[:2]
            det=dx*ey-dy*ex
            if abs(det)<1e-8:
                continue
            xs=np.arange(x0,x1)[:,None]+.5-a[0]
            ys=np.arange(y0,y1)[None,:]+.5-a[1]
            u=(xs*ey-ys*ex)/det
            v=(dx*ys-dy*xs)/det
            depth=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
            region=depths[x0:x1,y0:y1]
            take=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1.0000001)&(depth>=region)
            region[take]=depth[take]
            colors[x0:x1,y0:y1][take]=tint
    filled=np.isfinite(depths)
    if edge:
        # Outline only the exterior, not each individual mesh facet.
        pad=np.pad(filled,edge)
        silhouette=np.zeros_like(filled)
        for dx in range(2*edge+1):
            for dy in range(2*edge+1):
                if (dx-edge)**2+(dy-edge)**2<=edge**2:
                    silhouette |= pad[dx:dx+w,dy:dy+h]
        colors[silhouette&~filled]=INK
    else:
        silhouette=filled
    layer=pg.Surface((w,h),pg.SRCALPHA)
    rgb=pg.surfarray.pixels3d(layer)
    rgb[:]=colors
    del rgb
    alpha=pg.surfarray.pixels_alpha(layer)
    alpha[:]=silhouette.astype(np.uint8)*255
    del alpha
    if key is not None:
        _HAT_LAYERS[key] = (layer, (left,top))
        if len(_HAT_LAYERS)>HAT_LAYER_LIMIT:
            _HAT_LAYERS.popitem(last=False)
    tile.blit(layer,(left,top))
