"""Charred ant silhouettes, molten fragments and ash from actual Fire Trio hits."""
from math import floor
from random import Random

import pygame as pg

from reel_hit_spray import droplets
from reel_siege_fx import blend

BODY_TICKS=25
ASH_TICKS=180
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
    def __init__(self,event,cave,cell):
        self.cell=cell
        self.birth=event.fired_at
        self.impacts=tuple(event.burns)
        self.embers=tuple(droplets(cave,cell,event.tick*41+i,event.fired_at,
                                    (v.x,v.y),v.direction,damage=6,fatal=v.fatal)
                          for i,v in enumerate(self.impacts))
        self.ash=[]
        for i,v in enumerate(self.impacts):
            rng=Random(f"fire-ash/{event.tick}/{i}/{v.team}")
            self.ash.append(tuple((rng.uniform(-.5,.5)*cell,rng.uniform(-.44,.44)*cell,
                                   rng.randrange(1,3),rng.uniform(.5,1.)) for _ in range(9)))
    def ground(self,surface,cave,age,clip,visible=None):
        if not 0<=age<ASH_TICKS:return
        # A compact, irregular charcoal stain, not an ordinary blood splat.
        fade=(1.-max(0.,age-25)/(ASH_TICKS-25))**1.2
        for v,grains in zip(self.impacts,self.ash):
            if not v.fatal:continue
            cx,cy=round(v.x*self.cell),round(v.y*self.cell)
            if not clip.inflate(20,20).collidepoint(cx,cy):continue
            radius=round(self.cell*.55)
            layer=pg.Surface((radius*2+1,radius*2+1),pg.SRCALPHA)
            pg.draw.ellipse(layer,(*COAL,round(128*fade)),(1,radius//2,radius*2-1,radius+2))
            for dx,dy,size,shade in grains:
                color=blend(COAL,(69,58,62),shade*.45)
                layer.fill((*color,round(160*fade*shade)),(round(radius+dx),round(radius+dy),size,size))
            rect=layer.get_rect(center=(cx,cy))
            _sprite_mask_blit(surface,layer,rect,cave,self.cell,clip,visible)
    def air(self,surface,cave,teams,age,clip,visible=None,looks=None):
        if not 0<=age<BODY_TICKS:return
        cell=self.cell
        for i,(v,particles) in enumerate(zip(self.impacts,self.embers)):
            cx,cy=round(v.x*cell),round(v.y*cell)
            if not clip.inflate(45,45).collidepoint(cx,cy) or not _floor(cave,cell,cx,cy,visible):
                continue
            if v.fatal and age<BODY_FADE:
                layer=burn_body(v,tuple(teams[v.team].color),cell,age)
                knock=min(2.,age*.26)
                rect=layer.get_rect(center=(round(cx+v.direction[0]*knock),
                                            round(cy+v.direction[1]*knock)))
                _sprite_mask_blit(surface,layer,rect,cave,cell,clip,visible)
            # All real hits throw incandescent fragments; survivors do not
            # receive a corpse or ash stain. The same ballistic integration
            # as ordinary hits keeps fragments from traversing solid walls.
            if age>=18:continue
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
