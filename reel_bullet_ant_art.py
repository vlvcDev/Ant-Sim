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
    rng = Random(f"ore-siege/bullet-ant/impact-sparks/v2/{site}/{tick}")
    return tuple((rng.random(),rng.uniform(.45,1.0),rng.choice((-1,1)),
                  rng.uniform(4.,23.),rng.randrange(12,37),rng.random())
                 for _ in range(108))


def _pressure_crown(layer, line, age, sub, tint):
    """An expanding, broken crescent originating at the muzzle, not terrain."""
    if not 0. <= age < 13:
        return
    wave = 1-(1-age/13)**2
    fade = (1-age/13)**1.42
    width = line.radius
    center = width*(.48+.74*wave)
    along = width*(.31+.84*wave)
    across = width*(.65+1.49*wave)
    stroke = max(1,round(3-2*wave))
    for side in (-1,1):
        for first,last in ((1,5),(6,10),(11,15)):
            arc = [(cos(a*pi/16),side*sin(a*pi/16)) for a in range(first,last+1)]
            points = [line.coord(center+du*along,dv*across,sub) for du,dv in arc]
            pg.draw.lines(layer,(*_palette(tint,AMBER,.44),round(190*fade)),
                          False,points,stroke+2)
            lit = [line.coord(center+du*along,dv*(across-2),sub) for du,dv in arc]
            pg.draw.lines(layer,(*GOLD,round(229*fade)),False,lit,stroke)


def _beam_core(layer, line, age, sub, tint, beam_ticks):
    width, length = line.radius,line.length
    # The discharge is instantaneous across the hit footprint. Hold a big,
    # genuinely luminous core before collapsing it; opening ears/waves/cinders
    # are painterly afterimages, not beams with a later gameplay hit.
    collapse = _smooth((age-beam_ticks*.42)/(beam_ticks*.58))
    power = 1.-collapse
    # Outline against both a bright ore patch and dark discovery fog, while
    # leaving the lighter interior as wide as the actual five-tile band.
    for radius, shade, opacity in (
        (width, _palette(tint,(35,16,37),.43), .92),
        (width*(.97-.34*collapse), _palette(tint,AMBER,.42), .95),
        (width*(.90-.54*collapse), _palette(tint,GOLD,.71), 1.),
        (width*(.73-.49*collapse), GOLD, 1.),
        (width*(.54-.48*collapse), HOT, 1.)):
        pg.draw.polygon(layer,(*shade,round(253*power*opacity)),
                        line.strip(0.,length,radius,sub))

    # Run stretched, overlapping light along both edges so the beam reads
    # as hard moving power even while its centerline and width are fixed.
    teeth = max(5,round(length/27))
    for side in (-1,1):
        rim = width*(.86-.49*collapse)
        wiggle = width*(.105-.04*collapse)
        edge = [line.coord(i/teeth*length,side*(rim+wiggle*sin(i*2.3-age*.57)),sub)
                for i in range(teeth+1)]
        pg.draw.lines(layer,(*HOT,round(226*power)),False,edge,2 if power>.62 else 1)
        if length > 1:
            for i in range(6):
                t = ((i+.33*side)/6 + .056*age) % 1.
                tip = t*length
                base = max(0.,tip-width*(1.6+i%3*.55))
                depth = side*(rim-width*.15)
                slash = (line.coord(base,depth+side*2,sub),line.coord(tip,depth,sub),
                         line.coord(max(0.,tip-5),depth-side*3,sub))
                pg.draw.polygon(layer,(*HOT,round((149+i%3*28)*power)),slash)

    if age < 12:
        p = _smooth(age/12)
        along, across = width*(1.9-.65*p),width*(1.63-.80*p)
        spokes = ((-1.,0.),(-.18,-.16),(0.,-1.),(.20,-.19),(1.,0.),
                  (.22,.21),(0.,1.),(-.15,.20))
        reach = ceil(max(along,across))
        x,y = line.coord(width*.86,0,sub)
        box = pg.Rect(x-reach,y-reach,2*reach+1,2*reach+1).clip(layer.get_rect())
        if not box:
            return
        glint = pg.Surface(box.size,pg.SRCALPHA)
        local = sub[0]+box.x,sub[1]+box.y
        for shade, length_scale, span, alpha in ((GOLD,1.,1.,226),(HOT,.71,.77,253)):
            star = [line.coord(width*.86+du*along*length_scale,dv*across*span,local)
                    for du,dv in spokes]
            pg.draw.polygon(glint,(*shade,round(alpha*(1-p))),star)
        # Composite fading light rather than replacing the beam's alpha
        # under the flare; a firework shouldn't cut a dark hole in the core.
        layer.blit(glint,box)



def _continuing_air(surface, event, line, age, tint, field, view, beam_ticks):
    # Never sample/reproject the cave: wave, sparks, and beam optics can pass
    # in front of undiscovered ground while the fog stays completely intact.
    if not 0 <= age < max(44,beam_ticks):
        return
    box = line.box(ceil(line.radius*1.4+21)).clip(field if view is None else field.clip(view))
    if not box:
        return
    layer = pg.Surface(box.size,pg.SRCALPHA)
    sub = box.topleft
    width, length = line.radius, line.length
    _pressure_crown(layer,line,age,sub,tint)
    if age < beam_ticks:
        _beam_core(layer,line,age,sub,tint,beam_ticks)

    for f,speed,side,offset,life,grain in _spark_pattern(event.tick,event.site):
        t = (age-7*grain)/life
        if t<0 or t>=1:
            continue
        drift = 1-(1-t)**2
        along = min(length,max(0.,f*length+(offset-8)*drift))
        across = side*(width*(.63+.75*speed*drift)+offset*drift)
        x,y = line.coord(along,across,sub)
        y -= round((8+9*grain)*speed*sin(pi*t))
        if t>.35 and grain>.46:
            r = round(1+grain+2*t)
            pg.draw.rect(layer,(92,56,63,round(101*(1-t))),(x-r,y-r,2*r,2*r))
        hot = HOT if t<.22 else GOLD if t<.51 else AMBER
        # Cinders start streaked, then turn into falling rectangular coals.
        tail = (x-int(1+grain*6*(1-t)),y+int(speed*4*(1-t)))
        pg.draw.line(layer,(*hot,round(243*(1-t)**.72)),tail,(x,y),max(1,round(3-3*t)))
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
                if age < 102:
                    hot = embers.copy()
                    hot.set_alpha(round(245*(1.-age/102)**1.38))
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
        if 0 <= age < 11:
            recoil = (1.-age/11)**2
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
        center = (round(point[0]*cell-cell*.71*co*recoil),round(point[1]*cell-cell*.71*si*recoil))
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
