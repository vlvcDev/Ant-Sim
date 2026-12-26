"""Fire Ant Trio presentation. Playback never changes the match or its RNG."""

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, sin
from random import Random

import pygame as pg
import numpy as np
from reel_fire_fluid import FIRE_FRAMES, HOT_FRAMES, FluidBurst
from reel_fire_light import draw_fire_light
from reel_fire_victims import FireVictims

from reel_ant_sprites import direction_frame, layered_sprite
from reel_fire_trio import fan_ground


OXIDE = (137, 35, 28)
VERMILION = (220, 51, 22)
FLARE = (255, 127, 30)
GOLD = (255, 193, 64)
CREAM = (255, 238, 168)


def _clamp(t):
    return min(1., max(0., t))


def _mix(a, b, value):
    return tuple(round(x+(y-x)*value) for x,y in zip(a,b))


@dataclass(frozen=True)
class _Fan:
    x: float
    y: float
    dx: float
    dy: float
    length: float
    mouth: float
    tip: float

    @classmethod
    def build(cls, lane, event, cell):
        a,b = lane
        dx,dy = (b[0]-a[0])*cell,(b[1]-a[1])*cell
        length = hypot(dx,dy)
        return cls(a[0]*cell,a[1]*cell,dx/length,dy/length,length,
                   event.mouth_half_width*cell,event.half_width*cell)

    def point(self, distance, side, box):
        return (round(self.x+self.dx*distance-self.dy*side-box.x),
                round(self.y+self.dy*distance+self.dx*side-box.y))

    def width(self, p):
        return self.mouth+(self.tip-self.mouth)*p

    def band(self, box, knots, rims, taper, curl):
        def edge(i, sign):
            p = knots[i]
            wiggle = curl(p)
            return self.point(p*self.length, wiggle+sign*self.width(p)*taper*rims[i][sign>0], box)
        return [edge(i,-1) for i in range(len(knots))]+[
                edge(i,1) for i in reversed(range(len(knots)))]


def _clip(surface, view):
    area = surface.get_clip()
    return area if view is None else area.clip(view)


def _masked_blit(surface, layer, box, tiles, cell, clip, visible=None, wet=()):
    area = clip.clip(box)
    if not area:
        return
    for x,y in tiles:
        if (x,y) in wet or (visible is not None and not visible(x,y)):
            continue
        tile = area.clip(pg.Rect(x*cell,y*cell,cell,cell))
        if tile:
            surface.blit(layer,tile.topleft,tile.move(-box.x,-box.y))


def _scar_envelope(fans, box, cell):
    """Ground heat exposure tapers gradually to a narrow, irregular tip."""
    x,y=np.indices(box.size,dtype=np.float32)
    x+=box.x+.5
    y+=box.y+.5
    fade=np.zeros(box.size,np.float32)
    for i,fan in enumerate(fans):
        dx,dy=x-fan.x,y-fan.y
        along=dx*fan.dx+dy*fan.dy
        side=-dx*fan.dy+dy*fan.dx
        p=np.clip(along/fan.length,0.,1.)
        # The last ~9 tiles of the 25-tile jet progressively lose heat;
        # the exact endpoint is fully transparent. A small nozzle fade
        # avoids a second rectangular cutoff at the base.
        q=np.clip((fan.length-along)/min(9.*cell,.36*fan.length),0.,1.)
        distal=q*q*(3.-2.*q)
        start=np.clip(along/(.75*cell),0.,1.)
        start=start*start*(3.-2.*start)
        width=(fan.mouth+(fan.tip-fan.mouth)*p)*(.25+.75*np.sqrt(q))
        # A subtle ragged tip, varied per lane, rather than three aligned
        # straight bands. The modulation vanishes toward the full scar.
        offset=np.sin(p*31.+i*2.17)*cell*.20*(1.-q)
        rim=np.clip((width-np.abs(side-offset))/(.45*cell),0.,1.)
        rim=rim*rim*(3.-2.*rim)
        fade=np.maximum(fade,start*distal*rim)
    return fade


def _bake_scar(fans, box, cell, seed):
    char = pg.Surface(box.size,pg.SRCALPHA)
    heat = pg.Surface(box.size,pg.SRCALPHA)
    rng = Random(seed)
    for fan in fans:
        knots = tuple(i/21 for i in range(22))
        rims = [(rng.uniform(.48,.95),rng.uniform(.48,.95)) for _ in knots]
        for radius,color in ((1.,(99,46,36,123)),(.77,(72,33,31,187)),
                             (.52,(38,22,27,220)),(.28,(24,18,23,238))):
            pg.draw.polygon(char,color,fan.band(box,knots,rims,radius,lambda p: 0.))
        for _ in range(38):
            p = rng.uniform(.05,.98)
            s = rng.uniform(-.77,.77)*fan.width(p)
            pos = fan.point(p*fan.length,s,box)
            col = rng.choice(((255,88,32,207),(245,158,62,214),(253,206,122,197)))
            grain = rng.choice(((2,1),(2,2),(3,1),(1,1)))
            heat.fill(col,pg.Rect(*pos,*grain))
            if rng.random() < .67:
                char.fill((77,40,38,191),pg.Rect(*pos,*grain))
    # Apply the same geographic falloff to both the persistent soot and
    # its temporary glowing fragments. Do not affect flames or damage.
    fade=_scar_envelope(fans,box,cell)
    for layer in (char,heat):
        alpha=pg.surfarray.pixels_alpha(layer)
        alpha[:]=np.round(alpha.astype(np.float32)*fade).astype(np.uint8)
        del alpha
    return char,heat


def _cinders(layer, fans, box, age, phase):
    """The fluid plume trails a few ballistic, cooling sparks."""
    # A secondary rise of cinders outlives the hot front. Deterministic
    # ballistic paths are anchored to the original cast so there is no jitter.
    rng = Random(phase)
    for lane,fan in enumerate(fans):
        for i in range(29):
            start = rng.randrange(1,14)
            lifetime = rng.randrange(9,28)
            p = rng.uniform(.22,.96)
            side0 = rng.uniform(-.70,.70)
            speed = rng.uniform(.55,2.3)
            drift = rng.uniform(-.27,.27)
            size = rng.randrange(1,4)
            t = age-start
            if not 0 <= t < lifetime:
                continue
            along = min(.998*fan.length,p*fan.length+t*speed)
            side = fan.width(along/fan.length)*(side0+drift*t/10.)
            a = fan.point(along,side,box)
            b = fan.point(along-max(1.8,speed*1.7),side*.93,box)
            col = CREAM if i%5==0 else FLARE if i%3 else GOLD
            pg.draw.line(layer,(*col,round(229*(1.-t/lifetime)**1.7)),a,b,size)
    return layer


def fire_domain(race, fans, box, cell):
    """Grid-aligned floor cells, padded so ash can rise and curl away."""
    pad=8
    left=max(0,floor(box.left/cell)-pad)
    top=max(0,floor(box.top/cell)-pad)
    right=min(len(race.cave[0]),ceil(box.right/cell)+pad)
    bottom=min(len(race.cave),ceil(box.bottom/cell)+pad)
    domain=pg.Rect(left*cell,top*cell,(right-left)*cell,(bottom-top)*cell)
    mask=np.asarray([row[left:right] for row in race.cave[top:bottom]])==0
    # Sources are line-of-sight from the ants, but air transport uses only
    # the real cave walls. Do not put new heat in an occluded chamber.
    sight=np.zeros((len(fans),*mask.shape),bool)
    y,x=np.nonzero(mask)
    for k,fan in enumerate(fans):
        for ix,iy in zip(x,y):
            wx,wy=left+ix+.5,top+iy+.5
            px,py=wx*cell-fan.x,wy*cell-fan.y
            along=px*fan.dx+py*fan.dy
            across=abs(py*fan.dx-px*fan.dy)
            if -cell*.35 <= along <= fan.length and across <= fan.width(max(0.,along/fan.length))+cell:
                sight[k,iy,ix]=race.map.clear(fan.x/cell,fan.y/cell,wx,wy)
    return domain,mask,sight


class FireTrioPainter:
    """Paint only the event returned by Ore Siege; no per-ant visual state."""

    def __init__(self):
        self._key = None
        self._fluid = None
        self._victims = None

    def _prepare(self, race, event, cell):
        key = (race,event,cell)
        if self._key is not None and self._key[0] is race and self._key[1] is event and self._key[2] == cell:
            return
        if self._fluid is not None:
            self._fluid.close()
            self._fluid = None
        self._key = key
        self._victims = None
        self._fans = fans = tuple(_Fan.build(lane,event,cell) for lane in event.lanes)
        ends = tuple(fan.point(fan.length,0,pg.Rect(0,0,0,0)) for fan in fans)
        pad = ceil(max(fan.tip for fan in fans))+2
        xs = [*(fan.x for fan in fans),*(end[0] for end in ends)]
        ys = [*(fan.y for fan in fans),*(end[1] for end in ends)]
        left,top = int(min(xs))-pad,int(min(ys))-pad
        self._box = pg.Rect(left,top,ceil(max(xs))+pad-left,ceil(max(ys))+pad-top)
        self._tiles = None
        self._scar = _bake_scar(fans,self._box,cell,event.tick*31+event.site)

    def _mask(self,race,event,cell):
        if self._tiles is None:
            # Quantize like the rest of the pixel art, sub-tile so flame hugs
            # a jagged wall without chopping off an open neighboring tile.
            # Cache at discharge: later cave changes cannot expand the scar.
            box = self._box
            mask = pg.Surface(box.size,pg.SRCALPHA)
            tiles = set()
            for y in range(0,box.height,2):
                wy = (box.y+y+1)/cell
                for x in range(0,box.width,2):
                    wx = (box.x+x+1)/cell
                    if any(fan_ground(race.map,wx,wy,lane,event.half_width,
                                      event.mouth_half_width) for lane in event.lanes):
                        mask.fill((255,255,255,255),(x,y,2,2))
                        for a,b in ((0,0),(1,0),(0,1),(1,1)):
                            tiles.add(((box.x+x+a)//cell,(box.y+y+b)//cell))
            self._alpha_mask = mask
            self._tiles = tuple(sorted(tiles))
            for layer in self._scar:
                layer.blit(mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
        return self._tiles

    def _prepare_fluid(self,race,event,cell):
        if self._fluid is None:
            self._fluid_box,mask,sight=fire_domain(race,self._fans,self._box,cell)
            self._fluid=FluidBurst(self._fans,self._fluid_box,mask,event.tick*37+event.team,
                                   cell=cell,lane_visibility=sight)
            print("Fire fluid solver:",self._fluid.backend,"grid",mask.shape)
        if self._victims is None:
            self._victims=FireVictims(event,race.cave,cell,wind=self._fluid.velocity)

    def ground(self, surface, race, tick, cell, *, visible=None, view=None, pools=()):
        event = getattr(race,"fire_trio",None)
        if event is None:
            return
        self._prepare(race,event,cell)
        clip = _clip(surface,view)
        if event.fired_at is not None and tick >= event.fired_at:
            wet = {tile for pool in pools for tile in pool.cells}
            solid,embers = self._scar
            tiles = self._mask(race,event,cell)
            _masked_blit(surface,solid,self._box,tiles,cell,clip,visible,wet)
            age = tick-event.fired_at
            if self._victims is None:
                self._prepare_fluid(race,event,cell)
            self._victims.ground(surface,race.cave,age,clip,visible)
            if age < 76:
                glow = embers.copy()
                glow.set_alpha(round(248*(1.-age/76)**1.5))
                _masked_blit(surface,glow,self._box,tiles,cell,clip,visible,wet)
        for x,y in event.positions(tick):
            if visible is not None and not visible(int(x),int(y)):
                continue
            alpha = _clamp(hypot(x-event.base[0],y-event.base[1])/.9)
            if alpha <= 0.:
                continue
            box = pg.Rect(0,0,round(cell*2.2*alpha+1),round(cell*.87*alpha+1))
            box.center = round(x*cell),round(y*cell+cell*.29)
            if clip.colliderect(box):
                shadow = pg.Surface(box.size,pg.SRCALPHA)
                pg.draw.ellipse(shadow,(14,9,15,round(118*alpha)),shadow.get_rect())
                surface.blit(shadow,box)

    def air(self, surface, race, tick, cell, *, visible=None, view=None, looks=None):
        event = getattr(race,"fire_trio",None)
        if event is None:
            return
        if visible is not None and not visible(int(event.base[0]),int(event.base[1])):
            return
        self._prepare(race,event,cell)
        clip = _clip(surface,view)
        age = tick-event.fired_at if event.fired_at is not None else -1
        if 0 <= age < FIRE_FRAMES:
            self._prepare_fluid(race,event,cell)
            # Smoke and incandescent gas naturally obscure the dense debris.
            # Never composite a charcoal silhouette over the hot core.
            self._victims.before_plume(surface,race.cave,race.teams,age,clip,visible)
            pixels=self._fluid.frame(age)
            if age < HOT_FRAMES:
                # Light the cave, ordinary ants, ore and forts, before
                # compositing the hot core. Smoke is not an emitter.
                draw_fire_light(surface,self._fluid_box,self._fluid.illumination(age),
                                race.cave,cell,clip,visible)
            tiny=pg.image.frombuffer(pixels.tobytes(),(pixels.shape[1],pixels.shape[0]),"RGBA")
            # Nearest neighbor: one fluid sample is exactly one cave tile.
            # Visibility is applied at compositing, never to the air solver.
            layer=pg.transform.scale(tiny,self._fluid_box.size)
            left,top=self._fluid_box.x//cell,self._fluid_box.y//cell
            ys,xs=np.nonzero(pixels[...,3])
            occupied=((left+int(x),top+int(y)) for y,x in zip(ys,xs))
            _masked_blit(surface,layer,self._fluid_box,
                         ((x,y) for x,y in occupied if not race.cave[y][x]),
                         cell,clip,visible)
            if age < HOT_FRAMES-5:
                self._mask(race,event,cell)
                sparks=pg.Surface(self._box.size,pg.SRCALPHA)
                _cinders(sparks,self._fans,self._box,age,event.tick*37+event.team)
                sparks.blit(self._alpha_mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
                _masked_blit(surface,sparks,self._box,self._tiles,cell,clip,visible)
        if self._victims is not None:
            self._victims.after_plume(surface,race.cave,age,clip,visible)
        if age >= FIRE_FRAMES and self._fluid is not None:
            self._fluid.close()
            self._fluid = None
        coat = tuple(race.teams[event.team].color)
        look = looks[event.team] if looks is not None else None
        charge = event.charge(tick)
        positions = event.positions(tick)
        moving = event.positions(tick-1) != positions or tick >= event.retreat_tick
        for i,(point,fan) in enumerate(zip(positions,self._fans)):
            x,y = point
            if visible is not None and not visible(int(x),int(y)):
                continue
            progress = _clamp(hypot(x-event.base[0],y-event.base[1])/.95)
            if progress <= .05:
                continue
            angle = atan2(fan.dy,fan.dx)
            kick = (1.-age/8)**2 if 0 <= age < 8 else 0.
            stride = (tick//3+i)%4 if moving else -1
            jaw = round(max(charge*.65,kick)*8)/8
            sprite = layered_sprite(_mix(coat,FLARE,.19+.09*charge),"warrior",
                                    direction_frame(angle),stride,
                                    action=round((kick-charge*.26)*6)/6,
                                    look_up=round(charge*2)/8,jaw_open=jaw,look=look,
                                    cave_light=(GOLD,round(5*max(charge,kick))) if charge or kick else None)
            sprite = pg.transform.scale_by(sprite,(.55+.46*progress)*cell/10.)
            sprite.set_alpha(round(255*progress))
            center = (round(x*cell-fan.dx*cell*(.35+kick*.6)),
                      round(y*cell-fan.dy*cell*(.35+kick*.6)))
            rect = sprite.get_rect(center=center)
            if clip.colliderect(rect):
                surface.blit(sprite,rect)
            if charge and age < 0 and charge > .045:
                spark = fan.point(-cell*.09,0,pg.Rect(0,0,0,0))
                intensity = .85+.15*sin(tick*.6+i*.41)
                r = max(1,round(cell*(.15+.41*charge)*intensity))
                halo = pg.Surface((r*4+1,r*4+1),pg.SRCALPHA)
                p = (r*2,r*2)
                pg.draw.circle(halo,(*VERMILION,round(charge*94)),p,r*2)
                pg.draw.circle(halo,(*FLARE,round(charge*200)),p,r)
                pg.draw.circle(halo,(*CREAM,round(charge*255)),p,max(1,r//2))
                surface.blit(halo,halo.get_rect(center=spark))
