"""Seeded cave light with wall occlusion and fog attenuation."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, cos, floor, gcd, hypot, radians, sin, tan, tau
from random import Random

import numpy as np
import pygame as pg

from reel_timing import FPS


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


@dataclass(frozen=True)
class Shaft:
    x: float
    y: float
    slope: float
    reach: float
    mouth: float
    spill: float
    power: float


def _rock_lips(cave, homes):
    height, width = len(cave), len(cave[0])
    targets = []
    for y in range(4,height-11):
        for x in range(4,width-4):
            if cave[y][x] or not cave[y-1][x]:
                continue
            if cave[y][x-1] or cave[y][x+1] or not (cave[y-1][x-1] or cave[y-1][x+1]):
                continue
            # Favor ledges near starting rooms so fog doesn't hide every beam.
            near = min((abs(x+.5-a)+abs(y-b) for a,b in homes), default=10.)
            if near >= 3.:
                targets.append((x,y,near))
    return targets


def choose_shafts(cave, seed, homes=(), *, count=None):
    """Find a small number of distinct rock lips with room to cast light."""
    if count == 0:
        return ()
    requested = count
    rng = Random(f"ant-arena/light-shafts/v1/{seed}")
    height, width = len(cave), len(cave[0])
    targets = _rock_lips(cave,homes)
    rng.shuffle(targets)
    targets.sort(key=lambda point: not 4. <= point[2] <= 13.)
    chosen = []
    count = rng.choice((1,2,2,3))
    count = requested if requested is not None else count
    for x,y,_ in targets:
        if any((x+.5-s.x)**2+(y-s.y)**2 < 14**2 for s in chosen):
            continue
        slopes = [rng.uniform(.31,.55),-rng.uniform(.31,.55)]
        rng.shuffle(slopes)
        for slope in slopes:
            reach = rng.uniform(9.,13.)
            # Test a corridor of light, not just a pixel-thin diagonal lane.
            for step in range(1,ceil(reach*2)):
                d = step*.5
                tx,ty = int(x+.5+slope*d),int(y+d)
                if (not 1 <= tx < width-1 or ty >= height-1 or cave[ty][tx]
                        or (d > 3 and cave[ty][tx-1] and cave[ty][tx+1])):
                    reach = d-.5
                    break
            if reach >= 7.:
                chosen.append(Shaft(x+.5,y-.015,slope,reach,rng.uniform(.70,1.2),
                                    rng.uniform(1.9,2.9),rng.uniform(.88,1.)))
                break
        if len(chosen) == count:
            break
    return tuple(chosen)


class _Cast:
    def __init__(self, shaft, cave, cell, tint, *, sky=False, ceiling=False, intensity=1.):
        h,w = len(cave),len(cave[0])
        end = shaft.x + shaft.reach*shaft.slope
        left = max(0,floor(min(shaft.x-shaft.mouth,end-shaft.spill)))
        right = min(w,ceil(max(shaft.x+shaft.mouth,end+shaft.spill)))
        if ceiling:
            # The ellipsoidal spill can be wider partway along a slanted shaft
            # than its tip is on that side. Give the entire spill room.
            left = max(0,floor(min(shaft.x,end)-shaft.spill))
            right = min(w,ceil(max(shaft.x,end)+shaft.spill))
        top = max(0,floor(shaft.y))
        bottom = min(h,ceil(shaft.y+shaft.reach))
        self.tiles = left,top,right,bottom
        self.origin = left*cell,top*cell
        self.cell = cell
        self.size = (right-left)*cell,(bottom-top)*cell
        px,py = np.ogrid[left*cell:right*cell,top*cell:bottom*cell]
        world_x,world_y = (px+.5)/cell,(py+.5)/cell
        depth = world_y-shaft.y
        along = np.clip(depth/shaft.reach,0.,1.)
        center = shaft.x+shaft.slope*depth
        radius = shaft.mouth+(shaft.spill-shaft.mouth)*along
        side = (world_x-center)/radius
        edge = _ease((1.-np.abs(side))/.52)
        fade = _ease(depth/.85) * _ease((1.-along)/.64)
        # Broad colored light with a brighter, offset core; no opaque overlay
        # and no straight strokes crossing the floor texture.
        core = _ease((.63-np.abs(side+.12))/.54)
        if ceiling:
            # A narrow shaft fades in below an implied, off-plane ceiling.
            # Contact light spreads across the floor independently of its core.
            across = world_x-center
            air_width = shaft.mouth+.27*np.maximum(0.,depth)
            entry = _ease(depth/min(4.3,shaft.reach*.26))
            air = _ease((1.-np.abs(across)/air_width)/.65)
            filament = _ease((.25-np.abs(across/air_width+.17))/.20)
            air_fade = _ease((.58-along)/.27)
            landing_radius = ((across/(shaft.spill*.64))**2
                              + ((along-.37)/.29)**2)**.5
            landing = _ease(1.-landing_radius)
            spill_radius = ((across/shaft.spill)**2 + ((along-.48)/.47)**2)**.5
            spill = _ease(1.-spill_radius)
            power = (entry*(air*.23+filament*.045)*air_fade
                     + landing*.22 + spill*.20)*shaft.power
        elif sky:
            # Low ambient spill across the chamber, one richer diagonal core.
            edge = _ease((1.-np.abs(side))/.64)
            core = _ease((.47-np.abs(side+.10))/.40)
            fade = _ease(depth/2.2) * _ease((1.-along)/.70)
            power = (edge*.115+core*.17)*fade*shaft.power
        else:
            power = (edge*.135+core*.12)*fade*shaft.power
        if ceiling:
            tint = tuple(round(c*.59+n*.41) for c,n in zip(tint,(255,239,208)))
        else:
            tint = tuple(round(c*.75+240*.25) for c in tint)
        self.rgb = np.rint((power*intensity)[:,:,None]*tint).astype(np.uint8)

        # Sample at two rays per tile axis for the large sheet. The feathered
        # light itself stays full resolution, without storing full-res rays.
        ray_cell = gcd(cell,2) if sky else cell
        self.ray_scale = cell//ray_cell
        self.ray_size = ((right-left)*ray_cell,(bottom-top)*ray_cell)
        if self.ray_scale != 1:
            xx,yy = np.ogrid[left*ray_cell:right*ray_cell,top*ray_cell:bottom*ray_cell]
            ray_x,ray_y = (xx+.5)/ray_cell,(yy+.5)/ray_cell
            ray_depth = ray_y-shaft.y
            ray_radius = shaft.mouth+(shaft.spill-shaft.mouth)*np.clip(ray_depth/shaft.reach,0.,1.)
            ray_side = (ray_x-shaft.x-shaft.slope*ray_depth)/ray_radius
        else:
            ray_x,ray_y,ray_side = world_x,world_y,side
        # Roof rays project from in-room air; wall rays start below the ledge.
        sx = shaft.x+np.clip(ray_side,-1.,1.)*(shaft.mouth*.7)
        sy = shaft.y if ceiling else floor(shaft.y)+1.10
        x,y = np.broadcast_arrays(ray_x,ray_y)
        self.rays = tuple((np.clip(((sx+(x-sx)*u)).astype(np.int16)-left,0,right-left-1),
                           np.clip(((sy+(y-sy)*u)).astype(np.int16)-top,0,bottom-top-1))
                          for u in np.linspace(0,1,ceil(shaft.reach*3)+1))
        self._init_cache()

    def _init_cache(self):
        self.signature = None
        self.visibility = None
        self.surface = pg.Surface(self.size)
        self.floor = None

    def _update_floor(self, cave):
        x0,y0,x1,y1 = self.tiles
        signature = tuple(tuple(row[x0:x1]) for row in cave[y0:y1])
        if signature != self.signature:
            self.signature = signature
            walls = np.asarray(signature,dtype=bool).T
            open_pixels = np.ones(self.ray_size,dtype=bool)
            for x,y in self.rays:
                open_pixels &= ~walls[x,y]
            if self.ray_scale != 1:
                open_pixels = open_pixels.repeat(self.ray_scale,0).repeat(self.ray_scale,1)
            self.floor = self.rgb*open_pixels[:,:,None]
            lit = np.any(self.floor,axis=2).reshape(x1-x0,self.cell,y1-y0,self.cell)
            xs,ys = np.where(np.any(lit,axis=(1,3)))
            self.lit_tiles = tuple(zip(map(int,xs),map(int,ys)))
            self.visibility = None
    def floor_area(self, cave, threshold=12):
        """Count floor tiles whose mean added channel reaches the given level."""
        self._update_floor(cave)
        x0,y0,x1,y1 = self.tiles
        grid = self.floor.max(axis=2).reshape(x1-x0,self.cell,y1-y0,self.cell)
        return int(np.count_nonzero(grid.mean(axis=(1,3)) >= threshold))

    def draw(self, destination, cave, visible, *, fog=None):
        self._update_floor(cave)
        x0,y0,_,_ = self.tiles
        # Rebuild the composited patch only when the local fog has changed.
        shown = tuple((x,y) for x,y in self.lit_tiles
                      if visible is None or visible(x0+x,y0+y))
        signature = (shown, fog.mask_revision if fog is not None else None)
        if signature != self.visibility:
            self.visibility = signature
            if shown == self.lit_tiles:
                pg.surfarray.blit_array(self.surface,self.floor)
            else:
                self.surface.fill((0,0,0))
                pixels = pg.surfarray.pixels3d(self.surface)
                for x,y in shown:
                    a,b = x*self.cell,y*self.cell
                    area = np.s_[a:a+self.cell,b:b+self.cell]
                    pixels[area] = self.floor[area]
                del pixels
            if shown and fog is not None:
                # Add the same light that would survive drawing the cave fog
                # over it, without fogging already-composited scenery twice.
                alpha = pg.surfarray.pixels_alpha(fog.mask.subsurface((self.origin,self.size)))
                pixels = pg.surfarray.pixels3d(self.surface)
                pixels[:] = (np.multiply(pixels, (255-alpha)[:,:,None],
                                         dtype=np.uint16)+127)//255
                del alpha, pixels
        if shown:
            destination.blit(self.surface,self.origin,special_flags=pg.BLEND_RGB_ADD)


CEILING_INTENSITY = .70


BROAD_TARGET = 50
BROAD_MIN = 38
BROAD_MAX = 62


def choose_broad_shafts(cave, seed, tint, homes=()):
    """Find one or two soft, roughly 50-tile beams after occlusion.

    Score a small raster per candidate against the same ray mask used to draw
    it; raw geometric area would count wall and blocked pixels. Prefer a lip
    used by the narrow profile for an easy comparison when it has room.
    """
    rng = Random(f"ant-arena/broad-light-shafts/v1/{seed}")
    narrow = choose_shafts(cave,seed,homes)
    lips = _rock_lips(cave,homes)
    rng.shuffle(lips)
    lips.sort(key=lambda point: not 4. <= point[2] <= 17.)
    choices = [(s.x,s.y,s.slope) for s in narrow]
    choices += [(x+.5,y-.015,rng.uniform(.26,.55)*rng.choice((-1,1)))
                for x,y,_ in lips[:56]]
    chosen = []
    count = rng.choice((1,2,2))
    for x,y,slope in choices:
        if any((x-other.x)**2+(y-other.y)**2 < 20**2 for other in chosen):
            continue
        best, error = None, float("inf")
        for scale in (.90,1.,1.12,1.24):
            broad = Shaft(x,y,slope,17.8*scale,2.65*scale,5.8*scale,.94)
            area = _Cast(broad,cave,3,tint).floor_area(cave)
            delta = abs(area-BROAD_TARGET)
            if BROAD_MIN <= area <= BROAD_MAX and delta < error:
                best, error = broad, delta
            if delta <= 3 or area > BROAD_MAX:
                break
        if best is not None:
            chosen.append(best)
        if len(chosen) == count:
            break
    return tuple(chosen)


SKYLIGHT_FOOTPRINT = .15
SKYLIGHT_SPILL = 6


def choose_skylight(cave, seed, tint, homes=()):
    """Find one footprint near 15% of the arena without punching through walls."""
    width,height = len(cave[0]),len(cave)
    target = round(width*height*SKYLIGHT_FOOTPRINT)
    rng = Random(f"ant-arena/skylight/v1/{seed}")
    lips = [(x,y) for x,y,_ in _rock_lips(cave,homes)
            if .36*width <= x <= .72*width and .18*height <= y <= .53*height]
    rng.shuffle(lips)
    # Prefer mouths overlooking roomy, shared chambers, not a home nest.
    lips.sort(key=lambda point: -sum(not cave[y][x]
              for x in range(max(0,point[0]-14),min(width,point[0]+15))
              for y in range(point[1]+3,min(height,point[1]+23))))
    best,error = None,float("inf")
    for x,y in lips[:20]:
        slopes = (-.55,-.35,.35,.55)
        for slope in slopes:
            for reach,mouth,spill in ((46,11,23),(53,13,27),(57,15,31)):
                shaft = Shaft(x+.5,y-.015,slope,reach,mouth,spill,1.)
                area = _Cast(shaft,cave,1,tint,sky=True).floor_area(cave,SKYLIGHT_SPILL)
                delta = abs(area-target)
                if .83*target <= area <= 1.17*target and delta < error:
                    best,error = shaft,delta
            if error <= .02*target:
                return best
    return best


def choose_ceiling_skylight(cave, seed, homes=()):
    """Roll a roof shaft independently of the simulation, then fit it to rock."""
    # Plan the new profile in neutral light so palette changes cannot reroll it.
    planning_tint = (178,178,178)
    ledge = choose_skylight(cave,seed,planning_tint,homes)
    if ledge is None:
        return None
    w,h = len(cave[0]),len(cave)
    rng = Random(f"ore-siege/ceiling-shaft-shape/v1/{seed}")
    reach = rng.uniform(30.,62.)
    angle = rng.choice((-1,1))*rng.uniform(4.,38.)
    slope = tan(radians(angle))

    anchors = []
    for gap in (5.5,7.5,9.5,11.5):
        y = floor(ledge.y)+1+gap
        for side in (0,-2,2,-4,4):
            x = ledge.x + side
            a,b = int(x),int(y)
            if not (4 <= a < w-4 and 4 <= b < h-4):
                continue
            if any(cave[b+dy][a+dx] for dx in range(-4,5) for dy in range(-4,5)
                   if dx*dx+dy*dy <= 16):
                continue
            anchors.append((x,y))

    # Preserve the original roll if it fits anywhere near the opening. The
    # fallback may lean the other way or shorten rather than penetrate rock.
    shapes = ((reach,slope),(reach,-slope),(reach,slope*.58),(reach,-slope*.58),
              (min(reach,45.),ledge.slope),(min(reach,40.),ledge.slope))
    for length,tilt in shapes:
        spill = min(36.,max(23.,ledge.spill+3+(length-50.)*.38))
        for x,y in anchors:
            # Require a genuinely open path for the upper, airborne shaft.
            # The landing can still split naturally behind rock spurs.
            checks = [(int(x+tilt*depth),int(y+depth))
                      for depth in range(2,round(length*.23)+1)]
            if any(not (0 <= a < w and 0 <= b < h) or cave[b][a] for a,b in checks):
                continue
            candidate = Shaft(x,y,tilt,length,2.8,spill,1.)
            footprint = _Cast(candidate,cave,2,planning_tint,sky=True,ceiling=True)
            minimum = round(w*h*(.065+.038*length/62.))
            if footprint.floor_area(cave,SKYLIGHT_SPILL) >= minimum:
                return candidate
    return None


def skylight_count(seed):
    """Ordinary Ore Siege renders pick an even three-way cosmetic rotation."""
    return Random(f"ore-siege/skylight-count/v1/{seed}").randrange(3)


SKYLIGHT_TEMPERATURES = ("warm", "neutral", "cool")
_TEMPERATURE_RGB = {"warm": (255, 218, 164), "cool": (177, 220, 255)}
_LUMA = np.array((.2126, .7152, .0722), dtype=np.float32)


def skylight_temperature(seed):
    """One color per cave, independent of layout, palette and shaft count."""
    return Random(f"ore-siege/skylight-temperature/v1/{seed}").choice(SKYLIGHT_TEMPERATURES)


def _shift_temperature(rgb, temperature, strength=.85):
    """Preserve the light's approximate brightness while changing its color."""
    if temperature == "neutral":
        return rgb
    chroma = np.array(_TEMPERATURE_RGB[temperature], dtype=np.float32)
    return np.clip(np.rint(rgb*(1.-strength)
                           + (rgb @ _LUMA)[...,None]*(strength*chroma/(chroma @ _LUMA))),
                   0,255).astype(np.uint8)


@lru_cache(maxsize=len(SKYLIGHT_TEMPERATURES))
def _dust_colors(temperature):
    values = np.arange(141)
    rgb = np.stack((values,values,np.rint(values*.82)),axis=1)
    return tuple(tuple(map(int,color)) for color in _shift_temperature(rgb,temperature))


def choose_compact_skylights(cave, seed, homes, count):
    """Find small detached pockets, separated so separate shafts read clearly."""
    rng = Random(f"ore-siege/compact-skylights/v1/{seed}")
    w,h = len(cave[0]),len(cave)
    anchors = [(x,y) for y in range(6,h-8) for x in range(3,w-3)
               if not any(cave[y+dy][x+dx] for dx,dy in
                          ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)))]
    rng.shuffle(anchors)
    anchors.sort(key=lambda p: not (6 <= min((hypot(p[0]+.5-a,p[1]+.5-b)
                                              for a,b in homes),default=12) <= 22))
    picked = []
    for x,y in anchors:
        if any(hypot(x+.5-beam.x,y+.5-beam.y) < 19. for beam in picked):
            continue
        slope = rng.choice((-1,1))*tan(radians(rng.uniform(6,31)))
        reach = rng.uniform(10.,16.)
        mouth,spill = rng.uniform(.9,1.5),rng.uniform(4.5,6.5)
        for tilt in (slope,-slope,0.):
            shaft = Shaft(x+.5,y+.5,tilt,reach,mouth,spill,.86)
            raster = _Cast(shaft,cave,2,(178,178,178),sky=True,ceiling=True,
                           intensity=CEILING_INTENSITY)
            area = raster.floor_area(cave,SKYLIGHT_SPILL)
            if area >= 26:
                picked.append(shaft)
                break
        if len(picked)==count:
            break
    return tuple(picked)


class _WallBounce(_Cast):
    """One diffuse reflected patch, using the same rock and fog mask as a shaft."""

    def __init__(self, cave, cell, tint, floor_cell, normal, reflected, peak):
        ax,ay = self.floor_cell = floor_cell
        nx,ny = normal
        self.wall = ax-nx,ay-ny
        sx,sy = ax+.5-.46*nx,ay+.5-.46*ny
        rx,ry = reflected
        reach = 12.
        left,right = max(0,floor(sx-reach)),min(len(cave[0]),ceil(sx+reach))
        top,bottom = max(0,floor(sy-reach)),min(len(cave),ceil(sy+reach))
        self.tiles = left,top,right,bottom
        self.origin = left*cell,top*cell
        self.cell = cell
        self.size = (right-left)*cell,(bottom-top)*cell
        x,y = np.ogrid[left*cell:right*cell,top*cell:bottom*cell]
        dx,dy = (x+.5)/cell-sx,(y+.5)/cell-sy
        forward,side = dx*rx+dy*ry,dx*ry-dy*rx
        facing = dx*nx+dy*ny >= 0
        radius = ((forward/reach)**2+(side/(reach*.60))**2)**.5
        energy = peak*_ease(1.-radius)*_ease((forward+1.)/2.4)*facing
        pigment = np.array([.62+.38*c/255 for c in tint])
        self.rgb = np.rint(energy[:,:,None]*pigment).astype(np.uint8)
        ray_cell = gcd(cell,2)
        self.ray_scale = cell//ray_cell
        self.ray_size = (right-left)*ray_cell,(bottom-top)*ray_cell
        xx,yy = np.ogrid[left*ray_cell:right*ray_cell,top*ray_cell:bottom*ray_cell]
        x,y = np.broadcast_arrays((xx+.5)/ray_cell,(yy+.5)/ray_cell)
        self.rays = tuple((((sx+(x-sx)*u)).astype(np.int16)-left,
                           ((sy+(y-sy)*u)).astype(np.int16)-top)
                          for u in np.linspace(0,1,49))
        self._init_cache()

    def draw(self, destination, cave, visible, *, fog=None):
        x,y = self.wall
        a,b = self.floor_cell
        # No bounce from an opened wall or a reflection point still under fog.
        if cave[y][x] and not cave[b][a] and (visible is None or visible(a,b)):
            super().draw(destination,cave,visible,fog=fog)


def _choose_wall_bounce(shaft, cast, cave, tint):
    """Pick one lit floor-to-rock contact on the downstream side of the beam."""
    cast._update_floor(cave)
    x0,y0,x1,y1 = cast.tiles
    cell = cast.cell
    lit = cast.floor.max(axis=2).reshape(x1-x0,cell,y1-y0,cell).mean(axis=(1,3))
    norm = hypot(shaft.slope,1.)
    vx,vy = shaft.slope/norm,1./norm
    options = []
    for x,y in cast.lit_tiles:
        a,b = x+x0,y+y0
        progress = (b+.5-shaft.y)/shaft.reach
        incident = lit[x,y]
        if not .25 <= progress <= .72 or incident < 13:
            continue
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            u,v = a+dx,b+dy
            if not (0 <= u < len(cave[0]) and 0 <= v < len(cave) and cave[v][u]):
                continue
            facing = vx*dx+vy*dy
            if facing <= .20:
                continue
            # The reflected direction is broadened toward the wall normal:
            # stone scatters, it does not act as a mirror.
            rx,ry = vx-2*facing*dx-.8*dx,vy-2*facing*dy-.8*dy
            length = hypot(rx,ry)
            rx,ry = rx/length,ry/length
            path = [(floor(a+.5+rx*i),floor(b+.5+ry*i)) for i in range(1,7)]
            clearance = 0
            for px,py in path:
                if not (0 <= py < len(cave) and 0 <= px < len(cave[0])) or cave[py][px]:
                    break
                clearance += 1
            if clearance < 4:
                continue
            score = incident*facing*(.55+.45*clearance/6)*float(_ease(progress/.45))
            options.append((score,(a,b),(-dx,-dy),(rx,ry),min(29.,incident*.48)))
    if not options:
        return None
    _,site,normal,direction,peak = max(options,key=lambda item:item[0])
    return _WallBounce(cave,cell,tint,site,normal,direction,peak)


class _SkylightDust:
    """Sparse world-space dust. Its visibility comes from the actual light mask."""

    def __init__(self, cast, cave, seed, *, limit=42):
        cast._update_floor(cave)
        self.cell = cast.cell
        rng = Random(f"ore-siege/skylight-dust/{seed}")
        sites = list(cast.lit_tiles)
        rng.shuffle(sites)
        anchors = []
        self.motes = []
        for x, y in sites:
            a, b = (x+.5)*self.cell, (y+.5)*self.cell
            if int(cast.floor[int(a),int(b)].max()) < 26:
                continue
            if any((x-u)**2+(y-v)**2 < 5 for u,v in anchors):
                continue
            anchors.append((x,y))
            self.motes.append((a,b,rng.uniform(0,tau),rng.uniform(.72,1.55),
                               rng.uniform(.105,.235),rng.random(),rng.random() < .32))
            if len(self.motes) >= limit:
                break

    def draw(self, destination, cast, tick, temperature="neutral"):
        left,top = cast.origin
        w,h = cast.size
        colors = _dust_colors(temperature)
        for a,b,phase,speed,pulse,offset,large in self.motes:
            # Slowly change direction rather than flying across the screen.
            t = phase + tick*speed/FPS
            x = round(a + self.cell*(.68*sin(t)+.22*cos(t*1.43+phase)))
            y = round(b + self.cell*.49*sin(t*.68+phase))
            fade = max(0., (sin((tick/FPS*pulse+offset)*tau)+.30)/1.30)
            glow = fade*fade*(3.-2.*fade)
            if glow <= .05:
                continue
            # Sample every drawn pixel. No sparks on blocked rock, outside the
            # beam, or through fog; no alternate mask to drift during a zoom.
            spots = ((0,0,1.),(1,0,.35),(0,1,.28)) if large else ((0,0,1.),)
            for dx,dy,weight in spots:
                px,py = x+dx,y+dy
                if not (0 <= px < w and 0 <= py < h):
                    continue
                beam = max(cast.surface.get_at((px,py))[:3])
                level = min(140,round(max(0,beam-8)*2.0*glow*weight))
                if level:
                    destination.fill(colors[level],
                                     (left+px,top+py,1,1),special_flags=pg.BLEND_RGB_ADD)


class LightShafts:
    def __init__(self, cave, seed, cell, tint, homes=(), *, broad=False, skylight=False,
                 ceiling=False, count=None, temperature=None):
        if count not in (None,0,1,2):
            raise ValueError("Choose zero, one, or two ceiling shafts.")
        if temperature is not None and temperature not in SKYLIGHT_TEMPERATURES:
            raise ValueError("Choose a warm, neutral, or cool skylight temperature.")
        chamber = (choose_ceiling_skylight(cave,seed,homes)
                   if count==1 or (count is None and ceiling) else
                   choose_skylight(cave,seed,tint,homes)
                   if count is None and skylight else None)
        compact = (choose_compact_skylights(cave,seed,homes,count)
                   if count==2 or (count==1 and chamber is None) else ())
        self.ceiling = bool(compact or (chamber is not None and (ceiling or count==1)))
        self.skylight = chamber is not None or bool(compact)
        if self.skylight:
            self.shafts = (chamber,) if chamber is not None else compact
        elif count is not None:
            # On exceptionally cramped maps use only a safe rock lip rather
            # than projecting light through walls just to meet the target count.
            self.shafts = (choose_shafts(cave,seed,homes,count=count) if count else ())
        else:
            self.shafts = (choose_broad_shafts(cave,seed,tint,homes) if broad or skylight or ceiling else
                           choose_shafts(cave,seed,homes))
        self.casts = tuple(_Cast(item,cave,cell,tint,sky=self.skylight,ceiling=self.ceiling,
                                 intensity=CEILING_INTENSITY if self.ceiling else 1.)
                           for item in self.shafts)
        self.bounce = (_choose_wall_bounce(chamber,self.casts[0],cave,tint)
                       if self.ceiling and chamber is not None else None)
        self.temperature = (temperature or skylight_temperature(seed)) if self.ceiling else "neutral"
        # Recolor only after placement and bounce selection; lighting geometry
        # stays tied to the original cave, never to the temperature roll.
        if self.temperature != "neutral":
            for cast in self.casts:
                cast.rgb = _shift_temperature(cast.rgb,self.temperature)
                cast.signature = None
            if self.bounce is not None:
                self.bounce.rgb = _shift_temperature(self.bounce.rgb,self.temperature,.62)
        self._dust_layers = (tuple(_SkylightDust(cast,cave,seed if not i else f"{seed}/{i}",
                                                limit=8 if compact else 42)
                                   for i,cast in enumerate(self.casts)) if self.skylight else ())
        self.dust = self._dust_layers[0] if self._dust_layers else None

    def draw(self, destination, cave, visible=None, *, fog=None, tick=None):
        for cast in self.casts:
            cast.draw(destination,cave,visible,fog=fog)
        if self.bounce is not None:
            self.bounce.draw(destination,cave,visible,fog=fog)
        if tick is not None:
            for dust,cast in zip(self._dust_layers,self.casts):
                dust.draw(destination,cast,tick,self.temperature)
