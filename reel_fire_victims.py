"""Charred ant silhouettes, molten fragments and ash from actual Fire Trio hits."""
from math import floor
from random import Random

import pygame as pg

from reel_ant_sprites import direction_frame, layered_sprite
from reel_hit_spray import SPRAY_TICKS, droplets
from reel_siege_fx import blend

BODY_TICKS=25
ASH_TICKS=180
COAL=(24,18,23)
RED=(196,42,15)
GOLD=(255,154,37)
HOT=(255,241,181)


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
            self.ash.append(tuple((rng.uniform(-.65,.65)*cell,rng.uniform(-.52,.52)*cell,
                                   rng.randrange(1,4),rng.uniform(.5,1.)) for _ in range(13)))
    def ground(self,surface,cave,age,clip,visible=None):
        if not 0<=age<ASH_TICKS:return
        # A compact, irregular charcoal stain, not an ordinary blood splat.
        fade=(1.-max(0.,age-25)/(ASH_TICKS-25))**1.2
        for v,grains in zip(self.impacts,self.ash):
            if not v.fatal:continue
            cx,cy=round(v.x*self.cell),round(v.y*self.cell)
            if not clip.inflate(20,20).collidepoint(cx,cy):continue
            radius=round(self.cell*.68)
            layer=pg.Surface((radius*2+1,radius*2+1),pg.SRCALPHA)
            pg.draw.ellipse(layer,(*COAL,round(162*fade)),(1,radius//2,radius*2-1,radius+2))
            for dx,dy,size,shade in grains:
                color=blend(COAL,(69,58,62),shade*.45)
                layer.fill((*color,round(209*fade*shade)),(round(radius+dx),round(radius+dy),size,size))
            rect=layer.get_rect(center=(cx,cy))
            _sprite_mask_blit(surface,layer,rect,cave,self.cell,clip,visible)
    def air(self,surface,cave,teams,age,clip,visible=None,looks=None):
        if not 0<=age<BODY_TICKS:return
        cell=self.cell
        for i,(v,particles) in enumerate(zip(self.impacts,self.embers)):
            cx,cy=round(v.x*cell),round(v.y*cell)
            if not clip.inflate(45,45).collidepoint(cx,cy) or not _floor(cave,cell,cx,cy,visible):
                continue
            if v.fatal and age<20:
                # The real ant silhouette remains for a short death beat:
                # incandescent shell, then charcoal with glowing cracks.
                # Flatten and shrink to visibly distinguish it from live ants.
                t=min(1.,age/19.)
                team_color=tuple(teams[v.team].color)
                if age<4:
                    tint=blend(team_color,HOT,.62)
                else:
                    tint=blend(blend(team_color,GOLD,.72),COAL,min(1.,(age-4)/10))
                look=looks[v.team] if looks is not None else None
                role="hero" if v.hero else "worker" if v.worker else "warrior"
                turn=(i%2*2-1) * min(1.,age/10.)*.94
                sprite=layered_sprite(tint,role,direction_frame(v.angle+turn),-1,
                                      pitch=min(1.,.70+.28*(1-t)),look=look,
                                      cave_light=(GOLD,max(0,6-round(age/3))))
                cropped=sprite.subsurface(sprite.get_bounding_rect()).copy()
                scale=(1.00+.18*(1-t))*cell/10.
                shape=pg.transform.scale(cropped,(max(1,round(cropped.get_width()*scale*(1-.33*t))),
                                                   max(1,round(cropped.get_height()*scale*(1-.56*t)))))
                outline=pg.mask.from_surface(shape).to_surface(setcolor=(14,11,16,255),
                                                                 unsetcolor=(0,0,0,0))
                layer=pg.Surface((shape.get_width()+4,shape.get_height()+6),pg.SRCALPHA)
                # Dark rim over the bright jets, red-orange lower rim.
                for xy in ((0,2),(4,2),(2,0),(2,4)):
                    layer.blit(outline,xy)
                layer.blit(shape,(2,2))
                layer.set_alpha(round(255*min(1.,(20-age)/5)))
                knock=min(3.,age*.40)
                rect=layer.get_rect(center=(round(cx+v.direction[0]*knock),
                                            round(cy+v.direction[1]*knock)))
                _sprite_mask_blit(surface,layer,rect,cave,cell,clip,visible)
                # Hot cracks flicker through the collapsing shell.
                if age<11:
                    spark=HOT if age<5 else GOLD
                    px,py=rect.center
                    if clip.collidepoint(px,py) and _floor(cave,cell,px,py,visible):
                        for x in (px-1,px):
                            if clip.collidepoint(x,py-1) and _floor(cave,cell,x,py-1,visible):
                                surface.set_at((x,py-1),spark)
            # All real hits throw incandescent fragments; survivors do not
            # receive a corpse or ash stain. The same ballistic integration
            # as ordinary hits keeps fragments from traversing solid walls.
            if age>=SPRAY_TICKS:continue
            for j,drop in enumerate(particles):
                x,y,z=drop.at(age)
                if not _floor(cave,cell,x,y,visible):continue
                px,py=round(x),round(y-z)
                if not clip.collidepoint(px,py) or not _floor(cave,cell,px,py,visible):continue
                phase=min(1.,age/SPRAY_TICKS)
                color=blend(HOT if j%2 else GOLD,RED,min(1.,phase*1.35))
                strength=(1-phase)**.7
                qx,qy,qz=drop.at(max(0.,age-.8))
                tail=(round(qx),round(qy-qz))
                l,t=min(px,tail[0])-2,min(py,tail[1])-2
                rect=pg.Rect(l,t,max(px,tail[0])-l+3,max(py,tail[1])-t+3)
                spark_layer=pg.Surface(rect.size,pg.SRCALPHA)
                if age<13 and clip.collidepoint(*tail) and _floor(cave,cell,*tail,visible):
                    p0=(tail[0]-l,tail[1]-t);p1=(px-l,py-t)
                    pg.draw.line(spark_layer,COAL,p0,p1,3)
                    pg.draw.line(spark_layer,blend(COAL,color,strength),p0,p1,1)
                spark_layer.fill(COAL,(px-l-1,py-t-1,4,3))
                spark_layer.fill(blend(COAL,color,strength),(px-l,py-t-1,2,2))
                _sprite_mask_blit(surface,spark_layer,rect,cave,cell,clip,visible)
