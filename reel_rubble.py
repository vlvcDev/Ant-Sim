"""Rigid stone fragments and lofted dust, cached at the boulder's impact.

Horizontal swept collisions use cave tiles, gravity acts vertically,
restitution converts impact speed into smaller rebounds, and friction
dissipates linear and angular motion. These secondary fragments are visual
only: the primary boulder owns the simulation's blocked footprint.
"""
from dataclasses import dataclass
from math import ceil, cos, floor, hypot, pi, sin
from random import Random

import pygame as pg

from reel_event_light import fall_light
from reel_stone_bevel import stone_bevel
from reel_timing import FPS

MAX_CHUNKS=42
FLIGHT_TICKS=2*FPS
DUST_TICKS=60


def mix(a,b,f):
    return tuple(round(x+(y-x)*f) for x,y in zip(a,b))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    lift: float
    rotation: float=0.


@dataclass(frozen=True)
class Chunk:
    radius: int
    phase: int
    track: tuple[Pose,...]
    shape: tuple=()


@dataclass(frozen=True)
class Dust:
    delay: int
    lifetime: int
    radius: float
    shade: float
    track: tuple[Pose,...]


def sample(track,age):
    i=max(0,min(int(age),len(track)-1))
    a,b=track[i],track[min(i+1,len(track)-1)]
    q=max(0.,min(1.,age-i))
    return Pose(*(x+(y-x)*q for x,y in zip((a.x,a.y,a.lift,a.rotation),(b.x,b.y,b.lift,b.rotation))))


def trajectory(x,y,lift,vx,vy,vz,passable,cell,spin=0.,angle=0.):
    """Swept rigid-body proxy with floor/wall restitution and rolling drag."""
    poses=[]
    grounded=False
    for _ in range(FLIGHT_TICKS):
        poses.append(Pose(x,y,lift,angle))
        # Substeps constrain tunneling through single cave tiles.
        steps=max(1,ceil(max(abs(vx),abs(vy))/(cell/5)))
        for _ in range(steps):
            nx=x+vx/steps
            if passable(nx,y):x=nx
            else:vx*=-.42;vy*=.82;spin*=-.65
            ny=y+vy/steps
            if passable(x,ny):y=ny
            else:vy*=-.42;vx*=.82;spin*=-.65
        angle+=spin
        if grounded:
            vx*=.78;vy*=.78;spin*=.72
            if hypot(vx,vy)<.12 and abs(spin)<.025:break
        else:
            vz-=1.05
            lift+=vz
            vx*=.975;vy*=.975;spin*=.965
            if lift<=0:
                lift=0.
                impact=abs(vz)
                vz=impact*.32
                vx*=.66;vy*=.66
                spin=spin*.58+.045*(vx-vy)
                if vz<1.2:
                    vz=0.;grounded=True
    poses.append(Pose(x,y,0.,angle))
    return tuple(poses)


def _floor(cave,cell,x,y):
    tx,ty=floor(x/cell),floor(y/cell)
    return 0<=ty<len(cave) and 0<=tx<len(cave[0]) and not cave[ty][tx]


def _exits(cave,cells,cell):
    footprint=set(cells)
    result=[]
    cx=sum(x+.5 for x,y in cells)/len(cells)
    cy=sum(y+.5 for x,y in cells)/len(cells)
    for x,y in sorted(footprint):
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            tx,ty=x+dx,y+dy
            if (tx,ty) in footprint or not _floor(cave,cell,(tx+.5)*cell,(ty+.5)*cell):continue
            # Eject from the exposed contact face, on open ground.
            px,py=(tx+.5-.18*dx)*cell,(ty+.5-.18*dy)*cell
            ux,uy=px-cx*cell,py-cy*cell
            length=max(1.,hypot(ux,uy))
            result.append((px,py,ux/length,uy/length))
    return result


def make_rubble(cave,cells,seed,cell):
    if not cells:return ()
    cells=tuple(sorted(cells))
    rng=Random(f"ore-siege/boulder-fracture/v2/{seed}/{cells}")
    exits=_exits(cave,cells,cell)
    if not exits:return ()
    rng.shuffle(exits)
    chunks=[]
    count=min(MAX_CHUNKS,12+2*len(cells))
    for i in range(count):
        x,y,dx,dy=exits[i%len(exits)]
        # The heavy fragments lose more momentum; small chips fly farther.
        radius=rng.randint(4,7) if i<8 else rng.randint(2,5)
        speed=rng.uniform(.24,.48)*cell if radius>=5 else rng.uniform(.37,.76)*cell
        sideways=rng.uniform(-.34,.34)*cell
        vx,vy=dx*speed-dy*sideways,dy*speed+dx*sideways
        track=trajectory(x,y,rng.uniform(.22,.9)*cell,vx,vy,
                         rng.uniform(.22,.61)*cell,
                         lambda px,py:_floor(cave,cell,px,py),cell,
                         spin=rng.uniform(-.5,.5),angle=rng.random()*2*pi)
        n=rng.randrange(5,8)
        shape=tuple((cos(j*2*pi/n)*rng.uniform(.68,1.0),sin(j*2*pi/n)*rng.uniform(.72,1.0)) for j in range(n))
        chunks.append(Chunk(radius,rng.randrange(2),track,shape))
    return tuple(chunks)


def make_dust(cave,cells,chunks,seed,cell):
    if not cells:return ()
    rng=Random(f"ore-siege/boulder-dust/v2/{seed}/{tuple(sorted(cells))}")
    exits=_exits(cave,cells,cell)
    if not exits:return ()
    sources=[(*rng.choice(exits),0) for _ in range(76)]
    # Ground rebounds shed smaller secondary puffs at their real contacts.
    for chunk in chunks:
        for i in range(1,len(chunk.track)):
            a,b=chunk.track[i-1],chunk.track[i]
            if a.lift>0 and b.lift==0:
                dx,dy=b.x-a.x,b.y-a.y
                n=max(.1,hypot(dx,dy))
                sources.append((b.x,b.y,dx/n,dy/n,i))
                break
    result=[]
    for x,y,dx,dy,delay in sources:
        speed=rng.uniform(.16,.50)*cell
        spread=rng.uniform(-.23,.23)*cell
        vx,vy=dx*speed-dy*spread,dy*speed+dx*spread
        lift=rng.uniform(.05,.7)*cell
        vz=rng.uniform(.01,.15)*cell
        track=[]
        life=rng.randrange(30,DUST_TICKS+1)
        for i in range(life):
            track.append(Pose(x,y,lift))
            # Swept dust motion stops at the cave wall and slides along it.
            steps=max(1,ceil(max(abs(vx),abs(vy))/(cell/5)))
            for _ in range(steps):
                nx=x+vx/steps
                if _floor(cave,cell,nx,y):x=nx
                else:vx*=-.17
                ny=y+vy/steps
                if _floor(cave,cell,x,ny):y=ny
                else:vy*=-.17
            vx*=.935;vy*=.935
            vz-=.025;lift=max(0.,lift+vz)
            if lift==0:vz=0.
        result.append(Dust(delay+rng.randrange(0,4),life,rng.uniform(5.0,11.5),rng.random(),tuple(track)))
    return tuple(result)


def _tile_blit(surface,layer,rect,cave,cell,visible,*,floor_only=True):
    bounds=surface.get_clip().clip(rect)
    if not bounds:return
    for ty in range(bounds.top//cell,(bounds.bottom-1)//cell+1):
        for tx in range(bounds.left//cell,(bounds.right-1)//cell+1):
            if visible is not None and not visible(tx,ty):continue
            if cave is not None:
                if not (0<=ty<len(cave) and 0<=tx<len(cave[0])):continue
                if floor_only and cave[ty][tx]:continue
            dest=bounds.clip(pg.Rect(tx*cell,ty*cell,cell,cell))
            if dest:surface.blit(layer,dest,dest.move(-rect.x,-rect.y))


def draw_rubble(surface,chunks,age,palette,cell,*,lit=False,visible=None,cave=None):
    if age<0:return
    flash=fall_light(age) if lit else 0.
    posed=[(sample(c.track,age),c) for c in chunks]
    for pose,chunk in sorted(posed,key=lambda row:row[0].y):
        if visible is not None and not visible(floor(pose.x/cell),floor(pose.y/cell)):continue
        x,fy=round(pose.x),round(pose.y)
        r=chunk.radius;settled=min(1.,max(0.,(age-len(chunk.track)+1)/8))
        shadow=pg.Surface((2*r+3,max(2,r)),pg.SRCALPHA)
        pg.draw.ellipse(shadow,(*palette.shadow,round(133/(1+pose.lift/10))),shadow.get_rect())
        _tile_blit(surface,shadow,shadow.get_rect(center=(x,fy)),cave,cell,visible)
        layer=pg.Surface((2*r+5,2*r+5),pg.SRCALPHA)
        center=r+2;c,s=cos(pose.rotation),sin(pose.rotation)
        shape=chunk.shape or ((-1,0),(0,-1),(1,0),(0,1))
        pts=[(round(center+r*(a*c-b*s)),round(center+r*(a*s+b*c))) for a,b in shape]
        stone=mix(palette.rock,palette.edge,.40-.16*settled)
        stone=mix(stone,palette.edge,.30*flash)
        pg.draw.polygon(layer,stone,pts)
        # Each face rotates with the same rigid body. Its upward-facing
        # normal controls the highlights, giving clear angular tumbling.
        # Faces extend to the outer polygon instead of leaving a dark ink ring.
        for j,a in enumerate(pts):
            b=pts[(j+1)%len(pts)]
            light=max(0.,min(1.,.48-(a[1]+b[1]-2*center)/(2*r+1)))
            tone=mix(stone,palette.edge,.62*light)
            tone=mix(tone,palette.shadow,.29*(1-light))
            pg.draw.polygon(layer,tone,((center,center),a,b))
        if r>=3:stone_bevel(layer,palette,width=1)
        _tile_blit(surface,layer,layer.get_rect(center=(x,fy-round(pose.lift))),cave,cell,visible,
                   floor_only=pose.lift<.5)


def draw_dust(surface,puffs,age,palette,cell,cave,visible=None):
    if not 0<=age<2*DUST_TICKS:return
    for puff in puffs:
        t=age-puff.delay
        if not 0<=t<puff.lifetime:continue
        p=sample(puff.track,t);q=t/puff.lifetime
        if visible is not None and not visible(floor(p.x/cell),floor(p.y/cell)):continue
        radius=max(2,round(puff.radius*(.64+1.25*q)))
        alpha=round((1-q)**1.6*(72+95*puff.shade)*min(1.,(t+1)/3))
        if not alpha:continue
        # Chunky soft dust, built on a little pixel grid rather than a
        # smooth overlay. Secondary puffs expand as the rocks come to rest.
        tile=pg.Surface((9,9),pg.SRCALPHA)
        # Dust scatters light but keeps the same mineral hue as the rock.
        # A neutral lift preserves visibility even in the darkest cave.
        dust_highlight=mix(palette.edge,(199,199,199),.34)
        color=mix(palette.rock,dust_highlight,.52+.24*puff.shade)
        pg.draw.ellipse(tile,(*color,alpha//3),(0,1,9,7))
        pg.draw.ellipse(tile,(*color,alpha),(2,2,5,5))
        pg.draw.ellipse(tile,(*color,alpha//2),(1,3,4,4))
        layer=pg.transform.scale(tile,(2*radius+1,2*radius+1))
        rect=layer.get_rect(center=(round(p.x),round(p.y-p.lift)))
        _tile_blit(surface,layer,rect,cave,cell,visible)
