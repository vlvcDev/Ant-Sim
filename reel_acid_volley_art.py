"""Presentation for the Acid Spitters. Nothing here writes to the match."""

from math import atan2, cos, floor, hypot, pi, sin
from random import Random

import pygame as pg

from reel_ant_sprites import direction_frame, layered_sprite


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


def _tile_rounds(layer, tiles, box, cell):
    # Make a continuous liquid body, not a green copy of the tile grid.
    # Distance to the exposed edges rounds off tile corners; neighboring
    # eligible tiles are joined and have no visible seam.
    for x,y in sorted(tiles):
        exposed = tuple((dx,dy) for dx in (-1,0,1) for dy in (-1,0,1)
                        if (dx or dy) and (x+dx,y+dy) not in tiles)
        tx,ty = x*cell-box.x,y*cell-box.y
        for yy in range(0,cell,2):
            for xx in range(0,cell,2):
                near = min((hypot(xx+.5 if dx<0 else cell-xx-.5 if dx else 0,
                                  yy+.5 if dy<0 else cell-yy-.5 if dy else 0)
                            for dx,dy in exposed),default=cell)
                u,v = x*cell+xx,y*cell+yy
                wobble = sin(u*.24+v*.34)+.56*sin(u*.51-v*.46)
                inset = cell*(.12+.055*wobble)
                if near < inset:
                    continue
                depth = near-inset
                shimmer = .50+.24*sin(u*.15-v*.11)+.14*sin(v*.49+u*.18)
                a,b = (MOSS,LIME) if depth < 1.7 else (MIRE,MOSS)
                strength = shimmer*.68 if depth < 1.7 else .38+shimmer*.58
                col = tuple(round(low+(high-low)*strength) for low,high in zip(a,b))
                layer.fill((*col,round(167+shimmer*62)),
                           (tx+xx,ty+yy,min(2,cell-xx),min(2,cell-yy)))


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

    def _pool_for(self, event, cell):
        tiles = frozenset(event.slow_tiles)
        if self._pool_key is not None and self._pool_key[0] is event and self._pool_key[1:] == (cell,tiles):
            return self._pool
        self._pool_key = event,cell,tiles
        self._pool = None
        if not tiles:
            return None
        xs,ys = zip(*tiles)
        box = pg.Rect(min(xs)*cell,min(ys)*cell,
                      (max(xs)-min(xs)+1)*cell,(max(ys)-min(ys)+1)*cell)
        layer = pg.Surface(box.size,pg.SRCALPHA)
        _tile_rounds(layer,tiles,box,cell)
        rng = Random(event.tick*47 + event.site)
        bubbles = tuple(((x,y),rng.randrange(8,28),rng.randrange(40),
                         rng.uniform(.22,.72),rng.uniform(.22,.72),rng.randrange(2,5))
                        for x,y in sorted(tiles) if rng.random() < .43)
        self._pool = box,layer,bubbles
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
        if event.fired_at is None or not event.impact_tick <= tick < event.slow_until:
            return
        compiled = self._pool_for(event,cell)
        if compiled is None:
            return
        box,layer,bubbles = compiled
        clip = surface.get_clip()
        if view is not None:
            clip = clip.clip(view)
        if not clip.colliderect(box):
            return
        age = tick-event.impact_tick
        intensity = _clamp((event.slow_until-tick)/24)
        layer.set_alpha(round(255*intensity))
        for x,y in sorted(event.slow_tiles):
            if not _open(race,x,y,visible):
                continue
            area = clip.clip(pg.Rect(x*cell,y*cell,cell,cell))
            if area:
                surface.blit(layer,area.topleft,area.move(-box.x,-box.y))
        for (x,y),pace,offset,ux,uy,maximum in bubbles:
            if not _open(race,x,y,visible):
                continue
            px,py = _pixel((x+ux,y+uy),cell)
            if not clip.collidepoint(px,py):
                continue
            wave = (age+offset)%pace/pace
            if wave > .72:
                continue
            r = max(1, round(1+maximum*wave*cell/10))
            stamp = pg.Surface((r*2+1,r*2+1),pg.SRCALPHA)
            power = round((.88-wave)*218*intensity)
            pg.draw.circle(stamp,(*MOSS,power//2),(r,r),r)
            pg.draw.circle(stamp,(*LIME,power),(r,r),r,1)
            if r > 1:
                stamp.set_at((r-1,r-1),(*GLINT,power))
            rect = stamp.get_rect(center=(px,py))
            area = clip.clip(rect).clip(pg.Rect(x*cell,y*cell,cell,cell))
            if area:
                surface.blit(stamp,area.topleft,area.move(-rect.x,-rect.y))

    def _flight(self,surface,race,event,tick,cell,visible):
        age = tick-event.fired_at
        duration = event.impact_tick-event.fired_at
        for index,lane in enumerate(event.lanes):
            p,top = _flight_point(lane,age/duration,index)
            if not _visible_at(race,p,visible) or not race.map.clear(*lane[0],*p):
                continue
            x,y = _pixel(top,cell)
            trail = []
            for j in range(6):
                q,source = _flight_point(lane,(age-j*.67)/duration,index)
                if _visible_at(race,q,visible):
                    trail.append(_pixel(source,cell))
                else:
                    break
            if len(trail) > 1:
                pg.draw.lines(surface,MIRE,False,trail,max(2,round(cell*.49)))
                pg.draw.lines(surface,LIME,False,trail[:max(2,len(trail)-2)],max(1,cell//5))
            r = max(2,round(cell*.33))
            pg.draw.circle(surface,MIRE,(x,y),r+2)
            pg.draw.circle(surface,LIME,(x,y),r)
            pg.draw.circle(surface,GLINT,(x-1,y-1),max(1,r//2))

    def _splash(self,surface,race,event,tick,cell,visible):
        age = tick-event.impact_tick
        if not 0 <= age < 21:
            return
        if self._bursts.get("event") is not event:
            rng = Random(event.tick*89+event.site)
            self._bursts = {"event":event,"particles":tuple(
                tuple((rng.uniform(-pi,pi),rng.uniform(.024,.085),
                       rng.uniform(.09,.20),rng.randrange(10,21),rng.choice((1,2,2,3)))
                      for _ in range(21)) for _ in event.lanes)}
        for (_,target), drops in zip(event.lanes,self._bursts["particles"]):
            if (floor(target[0]),floor(target[1])) not in event.slow_tiles:
                continue
            for i,(theta,speed,loft,lifetime,size) in enumerate(drops):
                if age >= lifetime:
                    continue
                dx,dy = cos(theta),sin(theta)
                p = target[0]+dx*speed*age,target[1]+dy*speed*age
                if ((floor(p[0]),floor(p[1])) not in event.slow_tiles or
                        not _visible_at(race,p,visible)):
                    continue
                lift = max(0.,(loft-age*.009)*age)
                x,y = _pixel((p[0],p[1]-lift),cell)
                alpha = round((1-age/lifetime)*239)
                d = max(1,round(size*cell/9))
                stamp = pg.Surface((d*2+1,d*3+2),pg.SRCALPHA)
                pg.draw.ellipse(stamp,(*(LIME if i%3 else GLINT),alpha),stamp.get_rect())
                surface.blit(stamp,stamp.get_rect(center=(x,y)))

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
