"""Small-scale, entirely fictional pixel-art blast and permanent nest ruin."""
from functools import lru_cache
from math import cos, pi, sin
from random import Random

import pygame as pg

INK = (20, 17, 27)
EMBER = (238, 110, 49)
GOLD = (255, 181, 83)
FLASH = (255, 234, 170)
BLAST_FRAMES = 54
DEBRIS_FRAMES = 35


def ruin(surface, center, radius, palette):
    x, y = center
    r = round(radius * .79)
    footprint = ((-1, .12), (-.76, -.52), (-.19, -.79), (.37, -.75),
                 (.84, -.36), (.95, .23), (.46, .66), (-.24, .73), (-.72, .51))
    points = [(x+round(r*a), y+round(r*b)) for a, b in footprint]
    pg.draw.polygon(surface, palette.shadow, points)
    pg.draw.polygon(surface, palette.rock, points, 2)
    pg.draw.lines(surface, palette.edge, False, points[1:5], 2)
    hole = [(x+round(r*a*.56), y+round(r*b*.57)+2) for a, b in footprint]
    pg.draw.polygon(surface, INK, hole)
    for a,b in ((-.61,-.05),(.53,.34),(-.34,.40),(.24,-.46),(-.67,-.37)):
        px,py=x+round(r*a),y+round(r*b)
        side=max(2,round(r*.18))
        pg.draw.rect(surface, palette.rock, (px, py, side+2, side))
        pg.draw.line(surface, palette.edge, (px,py), (px+side,py))


@lru_cache(maxsize=32)
def fragments(site, tick):
    rng = Random(f"ore-siege/trapped-nest-art/v1/{site}/{tick}")
    return tuple((i * 2*pi/28 + rng.uniform(-.09,.09),
                  rng.uniform(.70, 1.55), rng.randrange(2, 6), rng.randrange(15, 36))
                 for i in range(28))


def _unit(value):
    return max(0., min(1., value))


def _ease(value):
    t = _unit(value)
    return 1-(1-t)**3


# Uneven, stepped smoke lobes keep the same pixel vocabulary as the cave.
_LOBE = ((-1,.02),(-.87,-.44),(-.60,-.68),(-.35,-.94),(.17,-1),
         (.56,-.83),(.85,-.57),(1,-.20),(.91,.30),(.67,.57),
         (.22,.84),(-.30,.91),(-.72,.67),(-.92,.37))


def _lobe(target, x, y, w, h, rgb, alpha, flip=1):
    if alpha <= 0 or w <= 0 or h <= 0:
        return
    points = [(round(x+a*w*flip),round(y+b*h)) for a,b in _LOBE]
    pg.draw.polygon(target, (*rgb,round(alpha)), points)


@lru_cache(maxsize=32)
def _cloud_grain(site, tick):
    rng = Random(f"ore-siege/trapped-nest-cloud/{site}/{tick}")
    return rng.choice((-1,1)), tuple(rng.uniform(-1.,1.) for _ in range(16))


def _plume(s, x, y, r, age, site, tick):
    drift, grain = _cloud_grain(site,tick)
    spread = _ease((age-2)/21)
    rise = _ease((age-1)/19)
    heat = 1-_ease((age-4)/18)
    fade = 1-_unit((age-27)/(BLAST_FRAMES-27))
    cx = x+drift*r*(.13*rise+.40*_unit((age-16)/38))
    crown_y = y-r*(.23+1.47*rise+.46*_unit((age-18)/36))

    # A late, soft base skirts the footprint while the hotter core lifts.
    foot = _ease((age-2)/12)
    for i, sign in enumerate((-1,1)):
        _lobe(s,x+sign*r*(.22+.72*foot),y+grain[i]*r*.13,r*(.20+.48*foot),
              r*(.16+.19*foot),(76,65,71),135*fade*(1-_unit((age-19)/27)),sign)

    # A continuous stem with embedded curls, rather than a stack of rings.
    stem_alpha = 220*fade*(1-.51*_ease((age-30)/24))
    spine = []
    for i in range(7):
        h = i/6
        bend = (cx-x)*h*h+r*.09*grain[i+2]*rise
        yy = y+(crown_y-y)*h
        w = r*(.17+.23*(1-h)**2+.10*rise)
        spine.append((x+bend,yy,w,h))
    left = [(round(px-w),round(py)) for px,py,w,h in spine]
    right = [(round(px+w),round(py)) for px,py,w,h in reversed(spine)]
    pg.draw.polygon(s,(54,45,58,round(stem_alpha)),left+right)
    for i in (0,2,4,6):
        px,py,w,h = spine[i]
        lit = (round(91+80*heat*(1-h)),round(75+25*heat),round(75-19*heat))
        _lobe(s,px-w*.14,py,w*(.76+.17*grain[i]),r*(.18+.20*rise),
              lit,stem_alpha*.79,1 if i%4 else -1)

    # Separate dusty volumes are layered back to front, with clustered
    # highlight accents rather than seven copies of a round sticker.
    crown_alpha = 244*fade
    lobes = []
    for i,(lane,level,bulb) in enumerate(((-.95,.38,.80),(-.70,.02,.99),
                                         (-.38,-.40,1.10),(.02,-.53,1.24),
                                         (.43,-.21,1.10),(.81,.19,.99),
                                         (-.57,.39,1.06),(.03,.32,1.06),
                                         (.63,.45,.92))):
        texture = grain[(i+7)%len(grain)]
        roll = sin(age*.16+texture)*r*.074*spread
        px = cx+lane*r*(.20+1.00*spread)+roll
        py = crown_y+r*(level+texture*.13)*spread
        w = r*(.19+.36*spread)*bulb*(1+texture*.15)
        h = r*(.18+.28*spread)*bulb*(1-texture*.18)
        lobes.append((px,py,w,h,texture))
    for i,(px,py,w,h,grain_i) in enumerate(lobes):
        flip = -1 if i%3==0 else 1
        _lobe(s,px,py,w,h,(49,42,55),crown_alpha,flip)
        ash = (round(100+20*grain_i),round(86+16*grain_i),round(95+11*grain_i))
        _lobe(s,px-w*.08,py-h*.16,w*.87,h*.76,ash,crown_alpha*.98,flip)
        if i in (1,3,5):
            _lobe(s,px-w*.20,py-h*.37,w*.52,h*.40,(138,119,119),
                  crown_alpha*.84,flip)
        if heat > .04 and i>=6:
            lit = (round(136+104*heat),round(73+65*heat),round(47+23*heat))
            _lobe(s,px-w*.10,py+h*.22,w*.68,h*.40,lit,
                  crown_alpha*(.22+.67*heat),flip)


def _blit_tiles(surface, layer, box, cell, allowed):
    if allowed is None:
        surface.blit(layer,box)
        return
    clip = surface.get_clip().clip(box)
    for ty in range(clip.top//cell,(clip.bottom-1)//cell+1):
        for tx in range(clip.left//cell,(clip.right-1)//cell+1):
            if allowed(tx,ty):
                tile = pg.Rect(tx*cell,ty*cell,cell,cell).clip(clip)
                surface.blit(layer,tile.topleft,tile.move(-box.x,-box.y))


def blast(surface, center, radius, age, site, tick, *, cell=10, visible=None, floor=None):
    """A render-only impact, rolling dust stem and hot cap; no map mutation."""
    if not 0 <= age < BLAST_FRAMES or (visible is not None
                                      and not visible(center[0]//cell,center[1]//cell)):
        return
    # A revealed blast can send airborne smoke in front of undiscovered
    # terrain. This is an overlay only; the fog still hides the map below.
    r = max(9.,radius)
    x,y = center
    box = pg.Rect(x-round(2.9*r),y-round(3.05*r),round(5.8*r)+1,round(5.4*r)+1)
    if not surface.get_clip().colliderect(box):
        return
    layer = pg.Surface(box.size,pg.SRCALPHA)
    lx,ly = x-box.x,y-box.y

    if age < 26:
        p = age/26
        reach = r*(.42+1.95*_ease(p))
        ring_alpha = 216*(1-p)**1.4
        theta = tuple(i*2*pi/32 for i in range(32))
        ridge = [(round(lx+cos(a)*reach*(1+.09*sin(5*a))),
                  round(ly+sin(a)*reach*.68*(1+.09*sin(5*a)))) for a in theta]
        for i in range(0,len(theta),2):
            a,b,c = ridge[i],ridge[(i+1)%32],ridge[(i+2)%32]
            shade = GOLD if age<6 else (170,130,107)
            pg.draw.lines(layer,(*shade,round(ring_alpha*(.75+.25*sin(i+tick)))),
                          False,(a,b,c),max(1,round(3*(1-p))))
        _blit_tiles(surface,layer,box,cell,
                    None if visible is None and floor is None else
                    lambda tx,ty: (visible is None or visible(tx,ty)) and
                                  (floor is None or floor(tx,ty)))
        layer.fill((0,0,0,0))

    if age >= 2:
        _plume(layer,lx,ly,r,age,site,tick)
        # The caller already draws this above fog and below living ants.
        # Don't crop the cloud against the tile mask used for ground effects.
        surface.blit(layer,box)
        if age >= DEBRIS_FRAMES:
            return
        layer.fill((0,0,0,0))
    if age < 7:
        # One fast local hit, tapering off rather than flashing repeatedly.
        swell = r*(.38+.12*min(age,4))
        _lobe(layer,lx,ly,swell,swell*.67,EMBER,247-age*13)
        _lobe(layer,lx,ly-3,swell*.79,swell*.54,GOLD,250-age*17)
        if age<4:
            _lobe(layer,lx,ly-4,swell*.47,swell*.31,FLASH,245-age*18)

    for angle, speed, size, life in fragments(site,tick):
        if age >= min(life,DEBRIS_FRAMES):
            continue
        u = age/life
        travel = r*(.23+1.29*speed*_ease(u))
        lift = -r*.52*4*u*(1-u)*speed
        px,py = lx+round(cos(angle)*travel),ly+round(.72*sin(angle)*travel+lift)
        width = max(1,round(size*(1-u*.66)))
        pg.draw.rect(layer, (*INK,round(214*(1-u)**.6)), (px-1,py-1,width+2,width+2))
        pg.draw.rect(layer, (*(FLASH if u<.2 else GOLD if u<.45 else EMBER),
                             round(250*(1-u)**.57)), (px,py,width,max(1,width-1)))
    _blit_tiles(surface,layer,box,cell,visible)
