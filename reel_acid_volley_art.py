"""Presentation for the Acid Spitters. Nothing here writes to the match."""

from math import atan2, cos, floor, hypot, pi, sin
from random import Random

import pygame as pg

from reel_ant_sprites import direction_frame, layered_sprite
from reel_acid_fluid import AcidLiquid, impact_drops


MIRE = (34, 67, 31)
MOSS = (76, 129, 31)
LIME = (173, 229, 51)
GLINT = (233, 255, 166)


def _clamp(value):
    return min(1., max(0., value))


def _pixel(point, cell):
    return tuple(round(p*cell) for p in point)


def _open(race, x, y, visible):
    return race.map.open(x+.5,y+.5) and (visible is None or visible(x,y))


def _visible_at(race, point, visible):
    return _open(race,floor(point[0]),floor(point[1]),visible)


def _flight_point(lane, progress, index):
    (x,y),(ex,ey) = lane
    q = _clamp(progress)
    p = x+(ex-x)*q,y+(ey-y)*q
    height = (1.70+.17*(2-abs(index-2)))*4*q*(1-q)
    # The x/y trajectory is the simulation lane; apparent height is separate.
    return p, (p[0],p[1]-height)


class AcidVolleyPainter:
    """Five visible performers, ballistic liquid and a tile-accurate slow field."""

    def __init__(self):
        self._pool_key = None
        self._pool = None
        self._bursts = {}

    def _pool_for(self, event, cell, race):
        tiles = frozenset(event.slow_tiles)
        if self._pool_key is not None and self._pool_key[0] is event and self._pool_key[1:] == (cell,tiles):
            return self._pool
        self._pool_key = event,cell,tiles
        self._pool = None
        if not tiles:
            return None
        lanes=tuple((source,land) for source,land in event.lanes
                    if race.map.clear(*source,*land))
        liquid=AcidLiquid(tiles,lanes,event.tick*47+event.site,cell)
        rng=Random(event.tick*47+event.site)
        # Fermentation bubbles are rooted in the real liquid-depth field.
        bubbles=tuple(((x,y),rng.randrange(14,37),rng.randrange(80),
                       rng.uniform(.20,.80),rng.uniform(.20,.80),rng.choice((2,2,3,4)))
                      for x,y in sorted(tiles) if rng.random()<.52)
        self._pool=liquid,bubbles
        return self._pool

    def ground(self, surface, race, tick, cell, *, visible=None, view=None, pools=()):
        event = getattr(race,"acid_volley",None)
        if event is None:
            return
        # Small foot shadows keep all five planted around the fort lip.
        for x,y in event.positions(tick):
            if not _visible_at(race,(x,y),visible):
                continue
            f = _clamp(hypot(x-event.base[0],y-event.base[1])/.94)
            if f <= .05:
                continue
            shadow = pg.Surface((max(2,round(cell*1.38*f)),max(2,round(cell*.64*f))),pg.SRCALPHA)
            pg.draw.ellipse(shadow,(9,20,12,round(131*f)),shadow.get_rect())
            surface.blit(shadow,shadow.get_rect(center=_pixel((x,y+.26),cell)))
        if event.fired_at is None:return
        if event.fired_at<=tick<event.impact_tick:
            # Project the airborne volley onto the ground below live ants.
            age=tick-event.fired_at
            for i,lane in enumerate(event.lanes):
                p,_=_flight_point(lane,age/(event.impact_tick-event.fired_at),i)
                if not _visible_at(race,p,visible) or not race.map.clear(*lane[0],*p):continue
                shadow=pg.Surface((max(3,cell),max(2,cell//2)),pg.SRCALPHA)
                pg.draw.ellipse(shadow,(10,20,12,85),shadow.get_rect())
                surface.blit(shadow,shadow.get_rect(center=_pixel(p,cell)))
        if not event.impact_tick <= tick < event.slow_until:return
        compiled = self._pool_for(event,cell,race)
        if compiled is None:
            return
        liquid,bubbles = compiled
        box=liquid.box
        clip = surface.get_clip()
        if view is not None:
            clip = clip.clip(view)
        if not clip.colliderect(box):
            return
        age = tick-event.impact_tick
        intensity = _clamp((event.slow_until-tick)/24)
        depth,_=liquid.sample(age)
        walkers={}
        for ant in getattr(race,"ants",()):
            tile=(floor(ant.x),floor(ant.y))
            if tile not in event.slow_tiles or tile in walkers:continue
            if not _open(race,*tile,visible):continue
            ix,iy=tile[0]-box.x//cell,tile[1]-box.y//cell
            if depth[iy,ix]>.12:
                walkers[tile]=(ant.x,ant.y,getattr(ant,"angle",0.))
        layer=liquid.surface(age,walkers.values())
        for x,y in sorted(event.slow_tiles):
            if not _open(race,x,y,visible):
                continue
            area = clip.clip(pg.Rect(x*cell,y*cell,cell,cell))
            if area:
                surface.blit(layer,area.topleft,area.move(-box.x,-box.y))
        for (x,y),pace,offset,ux,uy,maximum in bubbles:
            if not _open(race,x,y,visible):
                continue
            ix,iy=x-box.x//cell,y-box.y//cell
            d=depth[iy,ix]
            if d<.08:continue
            px,py = _pixel((x+ux,y+uy),cell)
            if not clip.collidepoint(px,py):
                continue
            wave = (age+offset)%pace/pace
            if wave > .72:
                continue
            r = max(1, round(1+maximum*wave*cell/10))
            stamp = pg.Surface((r*2+1,r*2+1),pg.SRCALPHA)
            power = round((.88-wave)*185*intensity*min(1.,float(d)*2.4))
            pg.draw.circle(stamp,(*MIRE,power//2),(r,r),r)
            pg.draw.circle(stamp,(*LIME,power),(r,r),r,1)
            if r > 1:
                stamp.set_at((r-1,r-1),(*GLINT,power))
                # Brief popped bubble throws two tiny glints, within tile.
                if wave>.57:
                    stamp.set_at((0,r),(*GLINT,power//2))
                    stamp.set_at((r*2,r),(*GLINT,power//2))
            rect = stamp.get_rect(center=(px,py))
            area = clip.clip(rect).clip(pg.Rect(x*cell,y*cell,cell,cell))
            if area:
                surface.blit(stamp,area.topleft,area.move(-rect.x,-rect.y))

    def _flight(self,surface,race,event,tick,cell,visible):
        """A cohesive ballistic slug stretches along its velocity, with
        smaller trailing parcels detaching instead of a rigid green line."""
        age=tick-event.fired_at
        duration=event.impact_tick-event.fired_at
        for index,lane in enumerate(event.lanes):
            p,top=_flight_point(lane,age/duration,index)
            if not _visible_at(race,p,visible) or not race.map.clear(*lane[0],*p):
                continue
            trail=[]
            for j in range(9):
                t=age-j*.63
                if t<0:break
                q,point=_flight_point(lane,t/duration,index)
                if not _visible_at(race,q,visible) or not race.map.clear(*lane[0],*q):break
                trail.append(_pixel(point,cell))
            # Continuous, variable-width ribbon: join both sides of a
            # ballistic center line rather than drawing a string of beads.
            if len(trail)>1:
                normals=[]
                for j,(x,y) in enumerate(trail):
                    ax,ay=trail[max(0,j-1)]
                    bx,by=trail[min(len(trail)-1,j+1)]
                    dx,dy=bx-ax,by-ay
                    norm=max(1.,hypot(dx,dy))
                    normals.append((-dy/norm,dx/norm))
                def ribbon(scale,shift=0.):
                    sides=[]
                    for sign in (-1,1):
                        points=[]
                        for j,((x,y),(nx,ny)) in enumerate(zip(trail,normals)):
                            r=max(.65,cell*.37*(1-j/9)**.8)*scale
                            points.append((round(x+nx*r*sign),round(y+ny*r*sign+shift)))
                        sides.append(points)
                    return sides[0]+list(reversed(sides[1]))
                pg.draw.polygon(surface,MIRE,ribbon(1.24))
                pg.draw.polygon(surface,MOSS,ribbon(1.))
                pg.draw.polygon(surface,LIME,ribbon(.48,-.9))
            x,y=trail[0] if trail else _pixel(top,cell)
            r=max(2,round(cell*.38))
            pg.draw.circle(surface,MIRE,(x,y),r+1)
            pg.draw.circle(surface,MOSS,(x,y),r)
            pg.draw.circle(surface,LIME,(x-1,y-1),max(1,r-1))
            if r>=3 and surface.get_rect().collidepoint(x-1,y-2):
                surface.set_at((x-1,y-2),GLINT)
            # A few little detached droplets trail the fluid's main body.
            rng=Random(event.tick*89+index)
            for k in range(8):
                lag=rng.uniform(2.5,7.5)
                t=age-lag
                side=rng.uniform(-.28,.28)
                if t<0:continue
                q,point=_flight_point(lane,t/duration,index)
                dx,dy=lane[1][0]-lane[0][0],lane[1][1]-lane[0][1]
                norm=max(.01,hypot(dx,dy))
                q=(q[0]-dy/norm*side,q[1]+dx/norm*side)
                if not _visible_at(race,q,visible) or not race.map.clear(*lane[0],*q):continue
                x,y=_pixel((point[0]-dy/norm*side,point[1]+dx/norm*side),cell)
                radius=max(1,round(cell*rng.uniform(.08,.18)))
                pg.draw.circle(surface,MOSS,(x,y),radius+1)
                pg.draw.circle(surface,LIME,(x,y),radius)

    def _splash(self,surface,race,event,tick,cell,visible):
        age=tick-event.impact_tick
        if not 0<=age<32:return
        if self._bursts.get("event") is not event:
            lanes=tuple((source,land) for source,land in event.lanes
                        if race.map.clear(*source,*land))
            self._bursts={"event":event,"particles":impact_drops(lanes,event.slow_tiles,
                                                                event.tick*89+event.site)}
        # Depth sort the ballistic drops. Their horizontal paths bounce/slide
        # against real boundaries; gravity and drag determine apparent height.
        particles=[]
        for drop in self._bursts["particles"]:
            point=drop.at(age)
            if point is None:continue
            x,y,z=point
            if (floor(x),floor(y)) not in event.slow_tiles or not _visible_at(race,(x,y),visible):continue
            particles.append((y,x,z,int(age)-drop.delay,drop))
        for y,x,z,i,drop in sorted(particles,key=lambda p:p[0]):
            px,py=_pixel((x,y-z),cell)
            size=max(1,round(cell*drop.radius))
            # Impulse stretches droplets along their true projected
            # velocity, with a thin refractive streak instead of a ball.
            tx,ty,tz=drop.path[max(0,i-1)]
            tail=_pixel((tx,ty-tz),cell)
            dx,dy=px-tail[0],py-tail[1]
            norm=max(1.,hypot(dx,dy))
            if i>0 and (dx or dy):
                tail=(round(px-dx/norm*(size+norm)),round(py-dy/norm*(size+norm)))
                pg.draw.line(surface,MIRE,tail,(px,py),max(1,size+1))
                pg.draw.line(surface,LIME,tail,(px,py),max(1,size-1))
            tall=max(size,round(size*(1+.40*min(1.,z))))
            layer=pg.Surface((size*2+1,tall*2+1),pg.SRCALPHA)
            pg.draw.ellipse(layer,(*MIRE,197),layer.get_rect())
            if size>=2:
                pg.draw.ellipse(layer,(*LIME,205),layer.get_rect().inflate(-2,-2))
                layer.set_at((1,1),(*GLINT,223))
            else:
                layer.set_at((size,tall),(*LIME,215))
            surface.blit(layer,layer.get_rect(center=(px,py)))

    def air(self, surface, race, tick, cell, *, visible=None, view=None, looks=None):
        event = getattr(race,"acid_volley",None)
        if event is None:
            return
        age = tick-event.fired_at if event.fired_at is not None else -1
        fire_age = tick-event.fire_tick
        if event.fired_at is not None and event.fired_at <= tick < event.impact_tick:
            self._flight(surface,race,event,tick,cell,visible)
        if event.fired_at is not None:
            self._splash(surface,race,event,tick,cell,visible)
        positions = event.positions(tick)
        if not positions:
            return
        moving = positions != event.positions(tick-1)
        charge = event.charge(tick)
        recoil = (1-age/7)**2 if 0 <= age < 7 else 0.
        coat = tuple(race.teams[event.team].color)
        look = looks[event.team] if looks is not None else None
        for i,((x,y),(source,dest)) in enumerate(zip(positions,event.lanes)):
            if not _visible_at(race,(x,y),visible):
                continue
            delta = hypot(x-event.base[0],y-event.base[1])
            progress = _clamp(delta/.88)
            if progress < .04:
                continue
            angle = atan2(dest[1]-source[1],dest[0]-source[0])
            dx,dy = cos(angle),sin(angle)
            stride = (int(tick)//3+i)%4 if moving else -1
            crown = round(5*max(charge,recoil))
            art = layered_sprite(coat,"warrior",direction_frame(angle),stride,look=look,
                                 look_up=round(charge*4)/8,
                                 jaw_open=round(7*max(charge*.42,recoil))/8,
                                 action=round((recoil-charge*.17)*8)/8,
                                 cave_light=(LIME,crown) if crown else None)
            art = pg.transform.scale_by(art,(.43+.40*progress)*cell/10)
            art.set_alpha(round(255*progress))
            center = _pixel((x-dx*(.17+.33*recoil),y-dy*(.17+.33*recoil)),cell)
            surface.blit(art,art.get_rect(center=center))
            if charge > .08 and fire_age < 0:
                mouth = _pixel((x+.66*dx,y+.66*dy-.09),cell)
                r = max(1,round(cell*(.10+.28*charge)))
                halo = pg.Surface((r*4+1,r*4+1),pg.SRCALPHA)
                pg.draw.circle(halo,(*MOSS,round(charge*121)),(r*2,r*2),r*2)
                pg.draw.circle(halo,(*LIME,round(charge*243)),(r*2,r*2),r)
                halo.set_at((r*2,r*2),(*GLINT,round(charge*254)))
                surface.blit(halo,halo.get_rect(center=mouth))
