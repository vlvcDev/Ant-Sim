"""Readable and distinct flood fatalities, composited above water below ants."""
from math import sin, cos, tau
from random import Random
from types import SimpleNamespace

import pygame as pg

from reel_flood_tumble import paint_tumble
from reel_siege_fx import SPLAT_FRAMES
from reel_flash_flood import WARNING

SINK_TICKS=27
WALL_BURST_TICKS=15
WATER=(37,104,124)


def _blend(a,b,f):
    return tuple(round(x+(y-x)*f) for x,y in zip(a,b))


def _blit_clipped(surface,stamp,rect,cell,allowed):
    """A small effect never crosses hidden terrain or its allowed bank."""
    for ty in range(rect.top//cell,(rect.bottom-1)//cell+1):
        for tx in range(rect.left//cell,(rect.right-1)//cell+1):
            if allowed(tx,ty):
                box=rect.clip(pg.Rect(tx*cell,ty*cell,cell,cell))
                surface.blit(stamp,box,box.move(-rect.x,-rect.y))


def draw_sinking(surface,death,age,cell,color,look,segmented,wet):
    if not 0<=age<SINK_TICKS:return
    # Spin through the initial plunge, then progressively submerge the
    # actual colony sprite. The outgoing bubble trail is not a live wake.
    progress=max(0.,min(1.,(age-4)/18.))
    angle=death.angle+death.omega*(age+.015*age*age)
    travel=.60*(1-(1-min(1.,age/22.))**2)
    dx,dy=death.direction
    x,y=death.x+dx*travel,death.y+dy*travel
    if not wet(int(x),int(y)):
        x,y=death.x,death.y
    if not wet(int(x),int(y)):return
    center=(round(x*cell),round(y*cell))
    if age<22:
        actor=SimpleNamespace(colony={"color":_blend(color,WATER,progress*.72)},
                              worker=death.worker,is_hero=death.hero)
        stamp=pg.Surface((64,64),pg.SRCALPHA)
        paint_tumble(stamp,32,32,actor,(angle,int(age*1.1)%8,1-progress*.65),
                     segmented=segmented,look=look)
        span=max(12,round(64*(1-.38*progress)))
        if span!=64:stamp=pg.transform.scale(stamp,(span,span))
        # The body starts visible beside the crest, darkens underwater
        # and is wholly gone well before the final air bubbles dissipate.
        stamp.set_alpha(round(255*(1-progress)**1.15))
        rect=stamp.get_rect(center=center)
        _blit_clipped(surface,stamp,rect,cell,wet)
    # A handful of rising bubbles mark the actual submersion. They remain
    # local, shrink/fade, and never create an ant-shaped ghost.
    radius=cell*2
    bubble=pg.Surface((2*radius+1,2*radius+1),pg.SRCALPHA)
    for n,delay in enumerate((3,7,11,15)):
        t=age-delay
        if not 0<=t<12:continue
        px=radius+round((n%2*2-1)*(1+n*.8)+sin(t*.55+n)*1.1)
        py=radius-round(t*.53+n*.5)
        r=max(1,round(1.2+n*.22))
        pg.draw.circle(bubble,(205,243,235,round(185*(1-t/12))),(px,py),r,1)
    if 11<=age<24:
        t=(age-11)/13
        pg.draw.circle(bubble,(178,233,222,round(150*(1-t))),
                       (radius,radius),max(2,round(cell*(.26+.55*t))),1)
    _blit_clipped(surface,bubble,bubble.get_rect(center=center),cell,wet)


def draw_wall_splat(surface,death,age,cell,color,allowed):
    if not 0<=age<SPLAT_FRAMES:return
    nx,ny=death.normal
    sx,sy=-ny,nx
    radius=3*cell
    stamp=pg.Surface((2*radius+1,2*radius+1),pg.SRCALPHA)
    rng=Random(f"flood-wall-splat/v1/{death.tick}/{death.team}/{death.x:.3f}/{death.y:.3f}")
    dry=max(0.,(age-10)/(SPLAT_FRAMES-10))
    opacity=(1-dry)**1.45
    base=_blend(color,(18,24,31),.22)
    def dab(normal,side,w,h,tint,alpha):
        px=radius+round(nx*normal+sx*side)
        py=radius+round(ny*normal+sy*side)
        if nx:w,h=h,w
        pg.draw.rect(stamp,(*tint,alpha),(px-w//2,py-h//2,w,h))
    # A directional flattened stain straddles the actual bank contact;
    # accent pixels extend along the rock face, not through the cave wall.
    dab(.0,0.,10,5,base,round(205*opacity))
    dab(-1.8,0.,6,4,color,round(225*opacity))
    for i in range(14):
        side=rng.uniform(-8.,8.)
        normal=rng.uniform(-4.3,3.2)
        size=rng.randrange(1,4)
        dab(normal,side,size,max(1,size-1),color,round(rng.uniform(120,220)*opacity))
    if age<WALL_BURST_TICKS:
        p=age/WALL_BURST_TICKS
        # Rebounding particles fan back into the water and spread along
        # the bank. Fast initial ejection slows quadratically.
        travel=1-(1-p)**2
        for i in range(24):
            a=rng.uniform(-1.25,1.25)
            speed=rng.uniform(5,18)
            width=rng.choice((1,1,2,2,3))
            forward=-cos(a)*speed*travel
            lateral=sin(a)*speed*travel+rng.uniform(-3,3)
            dab(forward,lateral,width,max(1,width-1),_blend(color,(243,246,238),.12),
                round(245*(1-p)**.75))
    center=(round(death.x*cell),round(death.y*cell))
    _blit_clipped(surface,stamp,stamp.get_rect(center=center),cell,allowed)


def draw_flood_deaths(surface,event,tick,cell,cave,visible,teams,looks,segmented):
    def discovered(x,y):
        return (0<=y<len(cave) and 0<=x<len(cave[y])
                and (visible is None or visible(x,y)))
    field=event.fluid
    frame=None
    if field is not None and field.frames:
        age=int(tick-event.warned_at-WARNING)
        if age>=0:frame=field.frames[min(age,len(field.frames)-1)]
    def wet(x,y):
        return (frame is not None and discovered(x,y) and not cave[y][x]
                and field.water_at((x,y),frame))
    for death in reversed(event.sinking):
        age=tick-death.tick
        if age>=SINK_TICKS:break
        draw_sinking(surface,death,age,cell,teams[death.team].color,
                     looks[death.team],segmented,wet)
    for death in reversed(event.crushed):
        age=tick-death.tick
        if age>=SPLAT_FRAMES:break
        def allowed(x,y):
            return discovered(x,y) and (not cave[y][x] or (x,y)==death.rock)
        draw_wall_splat(surface,death,age,cell,teams[death.team].color,allowed)
