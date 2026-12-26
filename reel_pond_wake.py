"""Short double-wave wakes for the overhead Pygame pond surface."""
from functools import lru_cache
from math import ceil, cos, floor, sin, tau

import numpy as np

import pygame as pg

WAKE_TICKS = 20
STEP_TICKS = 10
LOCAL_WAKE_SPACING = 5
MAX_PER_TICK = 6
MAX_WAKES = 36
WAKE_SPREAD_TICKS = 9


def _arc(x, y, heading, age, radius, span, cross_scale=1.):
    """Open crescent expanding behind actual travel, not a closed ring."""
    fx, fy = cos(heading), sin(heading)
    tail = 3.3 + .18*age
    points = []
    for i in range(11):
        t = (i-5)*span/5
        rear = tail + .48*radius*cos(t)
        width = cross_scale*radius*sin(t)
        points.append((x-fx*rear-fy*width, y-fy*rear+fx*width))
    return points


def wake_arc(x, y, heading, age, radius, span):
    return [(round(px), round(py)) for px, py in _arc(x, y, heading, age, radius, span)]


def _stroke(stamp, points, color, opacities, radius, origin):
    """Give each stroke a soft cross section and taper its tips into water."""
    ox, oy = origin
    alpha = np.zeros(stamp.get_size(), dtype=np.float32)
    for (ax, ay), (bx, by), a, b in zip(points, points[1:], opacities, opacities[1:]):
        x0, x1 = floor(min(ax, bx)-radius), ceil(max(ax, bx)+radius)+1
        y0, y1 = floor(min(ay, by)-radius), ceil(max(ay, by)+radius)+1
        px, py = np.ogrid[x0:x1, y0:y1]
        dx, dy = bx-ax, by-ay
        t = np.clip(((px-ax)*dx+(py-ay)*dy)/(dx*dx+dy*dy), 0., 1.)
        d2 = (px-ax-dx*t)**2 + (py-ay-dy*t)**2
        weight = np.clip(1-d2/(radius*radius), 0., 1.)
        # Quiet the shoulders of the stroke without dimming its centerline.
        feather = weight*weight*(3-2*weight)*(.66+.34*weight)
        region = alpha[x0-ox:x1-ox, y0-oy:y1-oy]
        np.maximum(region, feather*(a+(b-a)*t), out=region)
    layer = pg.Surface(stamp.get_size(), pg.SRCALPHA)
    layer.fill((*color, 0))
    pixels = pg.surfarray.pixels_alpha(layer)
    pixels[:] = np.rint(alpha).astype(np.uint8)
    del pixels
    stamp.blit(layer, (0, 0))


_WAKE_DIRECTIONS = 48
_TIP_TAPER = (.12,.37,.76,.94,1.,1.,1.,.94,.76,.37,.12)


def _wake_span_scale(age):
    """Ease the cross-travel span outward without changing stroke thickness."""
    t = min(1., max(0., age/WAKE_SPREAD_TICKS))
    return .5 + .5*t*t*(3-2*t)


@lru_cache(maxsize=1024)
def _wake_stamp(direction, age, head):
    heading = direction*tau/_WAKE_DIRECTIONS
    strokes = []
    cross_scale = _wake_span_scale(age)
    if not head:
        # Keep the initial trail, then restrain the widening of older crescents.
        start = WAKE_SPREAD_TICKS/2
        u = min(1., max(0., (age-start)/(WAKE_TICKS-1-start)))
        cross_scale *= 1-.25*u*u*(3-2*u)
    if head:
        fx, fy = cos(heading), sin(heading)
        for side in (-1, 1):
            points = [(-fx*rear-fy*side*width*cross_scale, -fy*rear+fx*side*width*cross_scale)
                      for rear, width in ((4,1.5),(7,3.5),(10,5.5),(13,8))]
            strengths = tuple(v*(1-age/10) for v in (174,150,101,38))
            strokes.append((points, (198,238,229), strengths, 1.6))
        # A moving ant pushes water ahead of itself as well as leaving
        # the previously approved split wake behind. This small bow wave
        # is a leading arc attached to the ant's actual travel direction.
        # It uses the same soft profile, faded tips and pond/fog masking.
        span=1.08
        bow_scale=max(.76,cross_scale)
        strength=(1-age/10)**.75
        for outward,color,peak,radius in ((1.8,(13,42,50),103,1.55),
                                           (0.,(179,234,229),149,1.45)):
            points=[]
            for i in range(11):
                t=(i-5)*span/5
                forward=1.6+(7.2+outward)*cos(t)
                side=(6.5+outward*.3)*sin(t)*bow_scale
                points.append((fx*forward-fy*side,fy*forward+fx*side))
            strokes.append((points,color,tuple(peak*strength*t for t in _TIP_TAPER),radius))
    else:
        strength = (1-age/WAKE_TICKS)**.92
        for delay, gain in ((0,1.),(5,.57)):
            local = age-delay
            if local < 0:
                continue
            radius = 7.1+local*.97
            span = min(1.16,.80+local*.031)
            crease = _arc(0,0,heading,local,radius+2.8,span,cross_scale)
            ridge = _arc(0,0,heading,local,radius,span,cross_scale)
            wide = gain == 1. and local < 19
            for points, color, peak, edge in (
                (crease, (13,42,50), 140, 1.95),
                (ridge, (179,234,229), 135 if wide else 155, 1.75 if wide else 1.35),
            ):
                strokes.append((points, color, tuple(peak*strength*gain*t for t in _TIP_TAPER), edge))
            if gain == 1. and local < 14:
                # A restrained specular accent, without a second sharp outline.
                strokes.append((ridge[3:8], (215,247,239),
                                tuple(v*strength for v in (0,32,62,32,0)), 1.2))
    coordinates = [point for points, *_ in strokes for point in points]
    xs, ys = zip(*coordinates)
    ox, oy = floor(min(xs))-2, floor(min(ys))-2
    stamp = pg.Surface((ceil(max(xs))+3-ox, ceil(max(ys))+3-oy), pg.SRCALPHA)
    for points, color, opacities, radius in strokes:
        _stroke(stamp, points, color, opacities, radius, (ox, oy))
    return stamp, ox, oy


def _draw(surface, x, y, heading, age, head):
    direction = round(heading*_WAKE_DIRECTIONS/tau) % _WAKE_DIRECTIONS
    stamp, ox, oy = _wake_stamp(direction, floor(age*2)*.5, head)
    surface.blit(stamp, (round(x)+ox, round(y)+oy))


def draw_wake(surface, x, y, heading, age):
    if 0 <= age < WAKE_TICKS:
        _draw(surface, x, y, heading, age, False)


def draw_wake_head(surface, x, y, heading, age):
    """Leading bow wave and short split wake attached to a moving ant."""
    if 0 <= age < 9:
        _draw(surface, x, y, heading, age, True)
