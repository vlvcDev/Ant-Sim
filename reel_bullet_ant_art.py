"""Presentation for Ore Siege's fictional, single-discharge Bullet Ant.

Draw the scar beneath units and the discharge above the discovery fog. The
painter never changes the map, unit state, or either of the simulation RNGs.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, ceil, cos, hypot, pi, sin
from random import Random

import pygame as pg

from reel_ant_sprites import direction_frame, layered_sprite
from reel_bullet_ant import BEAM_FLASH_TICKS, EMERGE_TICKS

HOT = (255, 252, 227)
GOLD = (255, 200, 107)
AMBER = (222, 126, 60)
SOOT = (22, 16, 24)


def _unit(t):
    return max(0., min(1., t))


def _smooth(t):
    t = _unit(t)
    return t*t*(3.-2.*t)


def _palette(a, b, strength):
    return tuple(round(x + (y-x)*strength) for x,y in zip(a,b))


@dataclass(frozen=True)
class _Line:
    start: tuple
    end: tuple
    radius: float

    @property
    def length(self):
        return hypot(self.end[0]-self.start[0],self.end[1]-self.start[1])

    @property
    def angle(self):
        return atan2(self.end[1]-self.start[1],self.end[0]-self.start[0])

    def coord(self, along, across=0., offset=(0,0)):
        u,v=cos(self.angle),sin(self.angle)
        return (round(self.start[0]+along*u-across*v-offset[0]),
                round(self.start[1]+along*v+across*u-offset[1]))

    def box(self, pad=0):
        r = ceil(self.radius + pad)
        x0,y0=(round(min(a,b))-r for a,b in zip(self.start,self.end))
        x1,y1=(round(max(a,b))+r+1 for a,b in zip(self.start,self.end))
        return pg.Rect(x0,y0,x1-x0,y1-y0)

    def strip(self, a, b, radius, offset):
        return [self.coord(t,s,offset) for t,s in
                ((a,-radius),(b,-radius),(b,radius),(a,radius))]


def _line(event, cell):
    return _Line(tuple(x*cell for x in event.origin),
                 tuple(x*cell for x in event.end), event.half_width*cell)


def _tiles(rect, cell):
    for y in range(max(0,rect.top//cell), (rect.bottom-1)//cell+1):
        for x in range(max(0,rect.left//cell), (rect.right-1)//cell+1):
            yield x,y


def _tiles_near_line(line, bounds, cell):
    u,v=cos(line.angle),sin(line.angle)
    length = line.length
    padding = cell*.708 + 2
    for tx,ty in _tiles(bounds,cell):
        x,y = (tx+.5)*cell-line.start[0], (ty+.5)*cell-line.start[1]
        along, across = x*u+y*v, y*u-x*v
        if -padding <= along <= length+padding and abs(across) <= line.radius+padding:
            yield tx,ty


def _floor_blit(surface, layer, bounds, cell, cave, clip, visible, wet=(), tiles=None):
    area = clip.clip(bounds)
    if not area:
        return
    height,width = len(cave),len(cave[0])
    for x,y in (_tiles(area,cell) if tiles is None else tiles):
        if not (0<=x<width and 0<=y<height) or cave[y][x] or (x,y) in wet:
            continue
        if visible is not None and not visible(x,y):
            continue
        tile = area.clip(pg.Rect(x*cell,y*cell,cell,cell))
        if tile:
            surface.blit(layer,tile.topleft,tile.move(-bounds.x,-bounds.y))


@lru_cache(maxsize=6)
def _scar(line, cell, tick):
    """Prebake shade/grain for a single shot, then mask against live terrain."""
    box = line.box()
    sub = box.topleft
    solid = pg.Surface(box.size,pg.SRCALPHA)
    embers = pg.Surface(box.size,pg.SRCALPHA)
    rng = Random(f"ore-siege/bullet-ant/scorch/v1/{line.start}/{line.end}/{tick}")
    width, length = line.radius,line.length
    n = max(2,ceil(length/(.63*cell)))
    knots = [length*i/n for i in range(n+1)]
    rims = [(rng.uniform(.73,1.),rng.uniform(.73,1.)) for _ in knots]

    def band(f, color):
        points = [line.coord(t,-r[0]*width*f,sub) for t,r in zip(knots,rims)]
        points += [line.coord(t,r[1]*width*f,sub) for t,r in reversed(tuple(zip(knots,rims)))]
        pg.draw.polygon(solid,color,points)

    # Permanently dark, with broken coal facets. Irregular rims look baked
    # into the tiles, not like a filled vector stripe pasted onto the map.
    band(1.,(76,40,35,117))
    band(.85,(57,31,34,193))
    band(.65,(*SOOT,225))
    band(.32,(17,13,21,235))
    for t,before in zip(knots[1:],knots):
        for sign in (-1,1):
            near = rng.uniform(.42,.79)*width*sign
            far = near+sign*rng.uniform(.06,.16)*width
            offset = rng.uniform(-1.5,1.5)
            a,b,c = (line.coord(before+offset,near,sub),
                     line.coord((before+t)/2,far,sub),
                     line.coord(t+offset,near-sign*2,sub))
            pg.draw.lines(solid,(98,60,48,rng.randrange(127,209)),False,(a,b,c))
            if rng.random() < .56:
                pg.draw.lines(embers,(246,rng.randrange(91,163),52,rng.randrange(110,210)),
                              False,(a,b,c),1+rng.randrange(2))
        for _ in range(rng.randrange(1,5)):
            x,y=line.coord(rng.uniform(before,t),rng.uniform(-.61,.61)*width,sub)
            pg.draw.rect(solid,rng.choice(((107,69,56,172),(85,56,51,167),
                                          (14,11,22,184),(131,80,57,143))),
                         (x,y,rng.randrange(1,4),rng.randrange(1,3)))
            if rng.random()<.38:
                pg.draw.rect(embers,(254,160,80,207),(x,y,2,1))
    return solid,embers,box,tuple(_tiles_near_line(line,box,cell))


@lru_cache(maxsize=12)
def _spark_pattern(tick, site):
    rng = Random(f"ore-siege/bullet-ant/sparks/v1/{site}/{tick}")
    return tuple((rng.random(),rng.uniform(.45,1.0),rng.choice((-1,1)),
                  rng.uniform(1.,18.),rng.randrange(9,27),rng.random())
                 for _ in range(74))


def _continuing_air(surface, event, line, age, tint, field, view, beam_ticks):
    # Start nearly white once, then contract toward two hot rails and cinders.
    # Only the event overlay crosses fog; it never exposes terrain under it.
    if age >= max(31,beam_ticks) or age < 0:
        return
    box = line.box(25).clip(field if view is None else field.clip(view))
    if not box:
        return
    layer = pg.Surface(box.size,pg.SRCALPHA)
    sub = box.topleft
    width, length = line.radius, line.length
    if age < beam_ticks:
        t = age/beam_ticks
        power = (1-t)**.63
        # The first edge-to-edge frame is the gameplay footprint, not a
        # projectile animation. Subsequent frames collapse into afterimage.
        for radius, shade, opacity in (
            (width, _palette(tint,AMBER,.57), .64),
            (width*(.88-.30*t), _palette(tint,GOLD,.72), .98),
            (width*(.63-.41*t), GOLD, 1.),
            (width*(.38-.28*t), HOT, 1.)):
            pg.draw.polygon(layer,(*shade,round(255*power*opacity)),
                            line.strip(0.,length,radius,sub))
        teeth = max(5,round(length/29))
        for side in (-1,1):
            zigzag = []
            for i in range(teeth+1):
                f = i/teeth
                offset = side*width*(.8-.20*t+.19*sin(i*1.6+age*.6))
                zigzag.append(line.coord(f*length,offset,sub))
            pg.draw.lines(layer,(*HOT,round(204*power)),False,zigzag,1)
        mx,my=line.coord(width*.78,0,sub)
        spike=max(1.,width*(1.8-.80*t))
        if age < beam_ticks*.55:
            flash = [(mx+round(dx*spike),my+round(dy*spike))
                     for dx,dy in ((-1,0),(-.23,-.18),(0,-1),(.23,-.18),
                                   (1,0),(.23,.18),(0,1),(-.23,.18))]
            pg.draw.polygon(layer,(*HOT,round(232*power)),flash)
    for f,speed,side,offset,life,grain in _spark_pattern(event.tick,event.site):
        t = (age-5*grain)/life
        if t<0 or t>=1:
            continue
        along = f*length+(offset-8)*t
        across = side*(width*(.28+.85*speed*t)+offset*t)
        x,y = line.coord(along,across,sub)
        y -= round(9*speed*sin(pi*t))
        hot = HOT if t<.24 else GOLD if t<.57 else AMBER
        tail = (x-int(1+grain*4),y+int(speed*2))
        pg.draw.line(layer,(*hot,round(239*(1-t)**.58)),tail,(x,y),max(1,round(3-3*t)))
    surface.blit(layer,box)


@lru_cache(maxsize=8)
def _shadow(cell):
    size = (5*cell,2*cell)
    layer = pg.Surface(size,pg.SRCALPHA)
    pg.draw.ellipse(layer,(*SOOT,92),layer.get_rect())
    pg.draw.ellipse(layer,(*SOOT,145),layer.get_rect().inflate(-cell,-cell*.6))
    return layer


def _actor_scale(event,tick):
    if tick >= event.retreat_tick:
        p = _unit((event.hidden_tick-tick)/max(1,event.hidden_tick-event.retreat_tick))
        return (.46+.54*_smooth(p*2.2), _smooth(p*4.4))
    age = tick-event.tick
    # It pushes out from below the hatch. Leave the initial frame almost
    # bare so cutting back over the reveal doesn't teleport in a giant.
    return (.45+.55*_smooth(age/EMERGE_TICKS),_smooth(age/8))


def _charge_rays(s, anchor, charge, tick, tint, half_width, field, view, anticipation):
    if charge <= 0. or anticipation <= 0.:
        return
    x,y=anchor
    r = half_width*(.13+.44*charge)
    if r < 1.:
        return
    reach=round(6+3.4*r)
    box=pg.Rect(x-reach,y-reach,2*reach+1,2*reach+1).clip(field if view is None else field.clip(view))
    if not box:
        return
    burst=pg.Surface(box.size,pg.SRCALPHA)
    x-=box.x
    y-=box.y
    halo=_palette(tint,GOLD,.40)
    for scale, tone, strength in (
        (1.42,tint,.25),(1.,halo,.62),(.65,GOLD,.96),(.30,HOT,1.)):
        d=r*scale
        pg.draw.polygon(burst,(*tone,round(241*anticipation*strength)),
                        ((x-round(d),y),(x,y-round(d)),(x+round(d),y),(x,y+round(d))))
    # The particles pull inward during the charge, unlike the outward spray.
    for i in range(13):
        p = (tick*.073+i*.316)%1.
        angle = i*2.39996323+tick*.025
        radius = r*(.72+2.9*(1-p)**1.4)
        u,v=cos(angle),sin(angle)
        thickness = 1 if i%3 else 2
        a=x+round(radius*u),y+round(radius*v)
        b=x+round((radius+r*.37)*u),y+round((radius+r*.37)*v)
        pg.draw.line(burst,(*(GOLD if i%3 else HOT),round(194*charge*(1.-p*.38)*anticipation)),
                     a,b,thickness)
    s.blit(burst,box)


class BulletAntPainter:
    """Layered ant, light and persistent footprint using playback ticks."""

    def ground(self, surface, race, tick, cell, *, visible=None, view=None, pools=()):
        event = getattr(race,"bullet_ant",None)
        if event is None:
            return
        field = surface.get_clip()
        clip = field if view is None else field.clip(view)
        if event.fired_at is not None and tick>=event.fired_at:
            line = _line(event,cell)
            if line.length > .01:
                solid,embers,box,tiles = _scar(line,cell,event.fired_at)
                wet = {tile for pool in pools for tile in pool.cells}
                _floor_blit(surface,solid,box,cell,race.cave,clip,visible,wet,tiles)
                age = tick-event.fired_at
                if age < 83:
                    hot = embers.copy()
                    hot.set_alpha(round(240*(1.-age/83)**1.5))
                    _floor_blit(surface,hot,box,cell,race.cave,clip,visible,wet,tiles)
        point = event.position(tick)
        if point is not None:
            if visible is not None and not visible(int(point[0]),int(point[1])):
                return
            scale,alpha = _actor_scale(event,tick)
            shade = _shadow(cell).copy()
            shade.set_alpha(round(alpha*255))
            if scale < .99:
                shade = pg.transform.scale_by(shade,scale)
            pos = round(point[0]*cell),round(point[1]*cell+cell*.27)
            box = shade.get_rect(center=pos)
            _floor_blit(surface,shade,box,cell,race.cave,clip,visible)

    def air(self,surface,race,tick,cell,*,visible=None,view=None,looks=None):
        event = getattr(race,"bullet_ant",None)
        if event is None:
            return
        point = event.position(tick)
        origin_seen = visible is None or visible(int(event.base[0]),int(event.base[1]))
        if not origin_seen:    # Do not announce an undiscovered source fort.
            return
        line = _line(event,cell)
        tint = race.teams[event.team].color
        field = surface.get_clip()
        age = tick-event.fired_at if event.fired_at is not None else -1
        if 0 <= age:
            _continuing_air(surface,event,line,age,tint,field,view,BEAM_FLASH_TICKS)
        if point is None:
            return
        scale,alpha = _actor_scale(event,tick)
        if alpha<=0.:
            return
        angle = line.angle
        co,si = cos(angle),sin(angle)
        moving = tick < event.tick+EMERGE_TICKS or tick >= event.retreat_tick
        stride = int(tick*.44)%4 if moving else -1
        charge = event.charge(tick)
        if 0 <= age < 7:
            recoil = (1.-age/7)**2
        else:
            recoil = 0.
        forward = 1.-(1.-charge)**2
        vigor = round((.9*recoil-.62*forward)*8)/8
        elev = round(.32*forward*8)/8
        jaws = round((min(1.,.36+charge*.64) if charge else 0.)*8)/8
        look = looks[event.team] if looks is not None else None
        pigment = _palette(tint,GOLD,.13*forward)
        sprite = layered_sprite(pigment,"hero",direction_frame(angle),stride,density=2,
                                action=vigor,look_up=elev,jaw_open=jaws,look=look,
                                cave_light=(GOLD, round(4*forward)) if charge else None)
        if scale < .99:
            sprite = pg.transform.scale_by(sprite,scale)
        else:
            sprite = sprite.copy()
        sprite.set_alpha(round(alpha*255))
        center = (round(point[0]*cell-4*co*recoil),round(point[1]*cell-4*si*recoil))
        box = sprite.get_rect(center=center)
        clip = field if view is None else field.clip(view)
        if clip.colliderect(box):
            surface.blit(sprite,box)
        if charge and age < 0:
            # Lock the spark between the mandibles, not at the far end of
            # the target line; the cutaway has the same diamond-shaped core.
            reach = 24*scale
            anchor = (center[0]+round(co*reach),center[1]+round(si*reach)-4)
            _charge_rays(surface,anchor,charge,tick,tint,line.radius,field,view,alpha)
