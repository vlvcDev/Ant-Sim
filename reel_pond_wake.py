"""Short double-wave wakes for the overhead Pygame pond surface."""
from math import cos, sin

import pygame as pg

WAKE_TICKS = 30
STEP_TICKS = 10
LOCAL_WAKE_SPACING = 5
MAX_PER_TICK = 6
MAX_WAKES = 36


def wake_arc(x, y, heading, age, radius, span):
    """Open crescent expanding behind actual travel, not a closed ring."""
    fx, fy = cos(heading), sin(heading)
    tail = 3.3 + .18*age
    points = []
    for i in range(11):
        t = (i-5)*span/5
        rear = tail + .48*radius*cos(t)
        width = radius*sin(t)
        points.append((round(x-fx*rear-fy*width), round(y-fy*rear+fx*width)))
    return points


def draw_wake(surface, x, y, heading, age):
    if not 0 <= age < WAKE_TICKS:
        return
    strength = (1-age/WAKE_TICKS)**.92
    for delay, gain in ((0,1.),(5,.57)):
        local = age-delay
        if local < 0:
            continue
        radius = 7.1+local*.97
        span = min(1.16,.80+local*.031)
        crease = wake_arc(x,y,heading,local,radius+2.8,span)
        pg.draw.lines(surface,(13,42,50,round(170*strength*gain)),False,crease,2)
        ridge = wake_arc(x,y,heading,local,radius,span)
        stroke = 2 if gain == 1. and local < 19 else 1
        # The old crest was one pixel wide. Spread its light over the wider
        # stroke instead of giving every pixel the old full opacity.
        opacity = 227 if stroke == 1 else 142
        pg.draw.lines(surface,(179,234,229,round(opacity*strength*gain)),False,ridge,stroke)
        if gain == 1. and local < 14:
            # A flick of lighter water at the strongest part of the crest.
            pg.draw.lines(surface,(215,247,239,round(183*strength)),False,ridge[4:7],1)


def draw_wake_head(surface,x,y,heading,age):
    """Connect the dispersing crescents to the ant as a short split wake."""
    if not 0 <= age < 9:
        return
    fx,fy=cos(heading),sin(heading)
    strength=1-age/10
    def point(rear,side):
        return round(x-fx*rear-fy*side),round(y-fy*rear+fx*side)
    for direction in (-1,1):
        points=[point(rear,direction*wide) for rear,wide in ((4,1.5),(7,3.5),(10,5.5),(13,8))]
        for i,(a,b) in enumerate(zip(points,points[1:])):
            pg.draw.line(surface,(198,238,229,round((200-38*i)*strength)),a,b)
