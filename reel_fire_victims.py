"""Charred ant silhouettes, molten fragments and ash from actual Fire Trio hits."""
from dataclasses import dataclass
from math import ceil, floor, hypot
from random import Random

import pygame as pg

from reel_hit_spray import droplets
from reel_siege_fx import blend

BODY_TICKS=25
ASH_TICKS=180
ASH_OPACITY=64  # Maximum alpha per ash grain (25%); bodies and embers are unchanged.
ASH_DRIFT_TICKS=40
ASH_MAX_DELAY=8
COAL=(24,18,23)
RED=(196,42,15)
GOLD=(255,154,37)
HOT=(255,203,105)
BODY_FADE=18
BODY_OPACITY=155


def _floor(cave,cell,x,y,visible):
    tx,ty=floor(x/cell),floor(y/cell)
    return (0<=ty<len(cave) and 0<=tx<len(cave[ty]) and not cave[ty][tx]
            and (visible is None or visible(tx,ty)))


def _sprite_mask_blit(surface,image,rect,cave,cell,clip,visible):
    """Keep the silhouette and embers on visible walkable floor."""
    area=clip.clip(rect)
    if not area:return
    for ty in range(area.top//cell,(area.bottom-1)//cell+1):
        for tx in range(area.left//cell,(area.right-1)//cell+1):
            if not _floor(cave,cell,tx*cell,ty*cell,visible):continue
            p=area.clip(pg.Rect(tx*cell,ty*cell,cell,cell))
            if p:surface.blit(image,p.topleft,p.move(-rect.x,-rect.y))


@dataclass(frozen=True)
class AshGrain:
    delay: int
    positions: tuple
    size: int
    shade: float

    @property
    def settled(self):
        return self.delay+len(self.positions)-1

    def at(self,age):
        q=max(0.,min(len(self.positions)-1,age-self.delay))
        i=int(q);j=min(i+1,len(self.positions)-1)
        return tuple(a+(b-a)*(q-i) for a,b in zip(self.positions[i],self.positions[j]))


def ash_grains(cave,cell,event_tick,index,v,wind=None):
    """A short directional gust, drag and settling: never cross solid rock."""
    if not v.fatal:return ()
    rng=Random(f"fire-ash/{event_tick}/{index}/{v.team}")
    ox,oy=v.x*cell,v.y*cell
    dx,dy=v.direction
    length=hypot(dx,dy)
    if not length:dx,dy,length=1.,0.,1.
    dx,dy=dx/length,dy/length
    grains=[]
    for k in range(11):
        delay=rng.randrange(2,ASH_MAX_DELAY+1)
        spread=rng.uniform(-.35,.35)*cell
        x=ox-dy*spread+dx*rng.uniform(-.15,.15)*cell
        y=oy+dx*spread+dy*rng.uniform(-.15,.15)*cell
        if not _floor(cave,cell,x,y,None):x,y=ox,oy
        force=rng.uniform(1.9,3.3)*cell/10.
        side=rng.uniform(-.62,.62)*cell/10.
        vx,vy=dx*force-dy*side,dy*force+dx*side
        z,vz=0.,rng.uniform(.6,1.7)*cell/10.
        path=[(x,y,z)]
        for tick in range(1,ASH_DRIFT_TICKS):
            # The initial gust carries ash away from the nozzle; drag then
            # entrains it in the actual moving gas instead of a parallel overlay.
            if wind is not None:
                wx,wy=wind(delay+tick-1,x,y)
                vx+=.18*(wx-vx)
                vy+=.18*(wy-vy)
            # Subpixel sweeps permit sliding along a wall, but a particle
            # cannot jump through even one solid tile in a high-speed step.
            steps=max(1,ceil(max(abs(vx),abs(vy))))
            for _ in range(steps):
                qx=x+vx/steps
                if _floor(cave,cell,qx,y,None):x=qx
                else:vx=0.
                qy=y+vy/steps
                if _floor(cave,cell,x,qy,None):y=qy
                else:vy=0.
            vz-=.22*cell/10.
            z=max(0.,z+vz)
            if z==0. and vz<0:vz=0.
            drag=.942 if z>0. else .88
            vx*=drag;vy*=drag
            path.append((x,y,z))
            if tick>8 and z==0. and hypot(vx,vy)<.14:break
        grains.append(AshGrain(delay,tuple(path),rng.choice((1,1,1,2)),rng.uniform(.62,1.)))
    return tuple(grains)


def burn_body(v,team_color,cell,age):
    """Match the battlefield's circle/diamond footprint, not a zoomed rig."""
    t=min(1.,age/(BODY_FADE-1))
    radius=max(1,round((7 if v.hero else 4 if v.worker else 5)*cell/10*(1-.47*t)))
    height=max(1,round(radius*(1-.45*t)))
    if age<4:
        tint=blend(team_color,GOLD,.48)
    else:
        tint=blend(blend(team_color,GOLD,.68),COAL,min(1.,(age-3)/10))
    layer=pg.Surface((2*radius+3,2*height+3),pg.SRCALPHA)
    cx,cy=radius+1,height+1
    # A one-pixel charcoal border is comparable to a live ant's outline.
    # No legs, hat, large rig or contrasting white silhouette at this scale.
    if v.worker:
        pg.draw.ellipse(layer,COAL,(0,0,2*radius+3,2*height+3))
        pg.draw.ellipse(layer,tint,(1,1,2*radius+1,2*height+1))
    else:
        pg.draw.polygon(layer,COAL,((cx,0),(2*radius+2,cy),(cx,2*height+2),(0,cy)))
        pg.draw.polygon(layer,tint,((cx,1),(2*radius+1,cy),(cx,2*height+1),(1,cy)))
    if age<8:
        layer.set_at((cx,cy-1),blend(tint,HOT,.45*(1-age/8)))
    layer.set_alpha(round(BODY_OPACITY*min(1.,(BODY_FADE-age)/5)))
    return layer


class FireVictims:
    def __init__(self,event,cave,cell,wind=None):
        self.cell=cell
        self.birth=event.fired_at
        self.impacts=tuple(event.burns)
        self.embers=tuple(droplets(cave,cell,event.tick*41+i,event.fired_at,
                                    (v.x,v.y),v.direction,damage=6,fatal=v.fatal)
                          for i,v in enumerate(self.impacts))
        self.ash=tuple(ash_grains(cave,cell,event.tick,i,v,wind)
                       for i,v in enumerate(self.impacts))
    def ground(self,surface,cave,age,clip,visible=None):
        if not 0<=age<ASH_TICKS:return
        # A compact, irregular charcoal stain, not an ordinary blood splat.
        fade=(1.-max(0.,age-25)/(ASH_TICKS-25))**1.2
        for v,grains in zip(self.impacts,self.ash):
            if not v.fatal:continue
            cx,cy=round(v.x*self.cell),round(v.y*self.cell)
            if not clip.inflate(100,100).collidepoint(cx,cy):continue
            radius=round(self.cell*.55)
            layer=pg.Surface((radius*2+1,radius*2+1),pg.SRCALPHA)
            pg.draw.ellipse(layer,(*COAL,round(ASH_OPACITY*fade)),(1,radius//2,radius*2-1,radius+2))
            rect=layer.get_rect(center=(cx,cy))
            # A faint residue stays at the point of contact; most ash now
            # settles downwind instead of piling up in the same spot.
            layer.set_alpha(round(180*max(.35,1-age/65)))
            _sprite_mask_blit(surface,layer,rect,cave,self.cell,clip,visible)
            for grain in grains:
                if age<grain.settled:continue
                x,y,_=grain.positions[-1]
                self._ash_pixel(surface,cave,clip,visible,grain,x,y,
                                blend(COAL,(96,88,91),grain.shade*.60),fade*.7)
    def _ash_pixel(self,surface,cave,clip,visible,grain,x,y,color,fade):
        px,py=round(x),round(y)
        layer=pg.Surface((grain.size,grain.size),pg.SRCALPHA)
        layer.fill((*color,round(ASH_OPACITY*grain.shade*max(0.,min(1.,fade)))))
        _sprite_mask_blit(surface,layer,layer.get_rect(center=(px,py)),
                          cave,self.cell,clip,visible)

    def air_ash(self,surface,cave,age,clip,visible=None):
        # Within the plume for the short gust, then back under live ants.
        if not 0<=age<ASH_DRIFT_TICKS+ASH_MAX_DELAY:return
        for grains in self.ash:
            for grain in grains:
                if not grain.delay<=age<grain.settled:continue
                x,y,z=grain.at(age)
                if not _floor(cave,self.cell,x,y,visible):continue
                q=min(1.,(age-grain.delay)/20.)
                color=blend((115,79,46),(80,73,80),q)
                self._ash_pixel(surface,cave,clip,visible,grain,x,y-z,color,.82-.25*q)

    def before_plume(self,surface,cave,teams,age,clip,visible=None):
        self.air_ash(surface,cave,age,clip,visible)
        if not 0<=age<BODY_TICKS:return
        cell=self.cell
        for v in self.impacts:
            cx,cy=round(v.x*cell),round(v.y*cell)
            if not clip.inflate(45,45).collidepoint(cx,cy) or not _floor(cave,cell,cx,cy,visible):
                continue
            if v.fatal and age<BODY_FADE:
                layer=burn_body(v,tuple(teams[v.team].color),cell,age)
                knock=min(2.,age*.26)
                rect=layer.get_rect(center=(round(cx+v.direction[0]*knock),
                                            round(cy+v.direction[1]*knock)))
                _sprite_mask_blit(surface,layer,rect,cave,cell,clip,visible)
    def after_plume(self,surface,cave,age,clip,visible=None):
        """Only emissive sparks appear above the optically thick gas."""
        if not 0<=age<18:return
        cell=self.cell
        for v,particles in zip(self.impacts,self.embers):
            cx,cy=round(v.x*cell),round(v.y*cell)
            if not clip.inflate(45,45).collidepoint(cx,cy) or not _floor(cave,cell,cx,cy,visible):
                continue
            # All real hits throw incandescent fragments; survivors do not
            # receive a corpse or ash stain. The same ballistic integration
            # as ordinary hits keeps fragments from traversing solid walls.
            for j,drop in enumerate(particles[:4]):
                x,y,z=drop.at(age)
                if not _floor(cave,cell,x,y,visible):continue
                px,py=round(x),round(y-z)
                if not clip.collidepoint(px,py) or not _floor(cave,cell,px,py,visible):continue
                phase=min(1.,age/18.)
                color=blend(HOT if j==0 else GOLD,RED,min(1.,phase*1.4))
                strength=(1-phase)**.7
                qx,qy,qz=drop.at(max(0.,age-.8))
                tail=(round(qx),round(qy-qz))
                l,t=min(px,tail[0])-2,min(py,tail[1])-2
                rect=pg.Rect(l,t,max(px,tail[0])-l+3,max(py,tail[1])-t+3)
                spark_layer=pg.Surface(rect.size,pg.SRCALPHA)
                if age<5 and clip.collidepoint(*tail) and _floor(cave,cell,*tail,visible):
                    p0=(tail[0]-l,tail[1]-t);p1=(px-l,py-t)
                    pg.draw.line(spark_layer,(*color,round(170*strength)),p0,p1,1)
                size=2 if j==0 and age<5 else 1
                spark_layer.fill((*color,round(212*strength)),(px-l,py-t,size,size))
                _sprite_mask_blit(surface,spark_layer,rect,cave,cell,clip,visible)
