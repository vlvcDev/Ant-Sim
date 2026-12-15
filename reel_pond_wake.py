"""Short double-wave wakes for the overhead Pygame pond surface."""
from math import cos, sin

import pygame as pg

WAKE_TICKS = 23
STEP_TICKS = 11
WAKE_SPACING = 4
MAX_WAKES = 8


def wake_arc(x, y, heading, age, radius, span):
    """Open crescent expanding behind actual travel, not a closed ring."""
    fx, fy = cos(heading), sin(heading)
    tail = 2.5 + .13*age
    points = []
    for i in range(11):
        t = (i-5)*span/5
        rear = tail + .43*radius*cos(t)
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
        radius = 4.3+local*.71
        span = min(1.06,.64+local*.027)
        crease = wake_arc(x,y,heading,local,radius+1.8,span)
        pg.draw.lines(surface,(13,42,50,round(170*strength*gain)),False,crease,2)
        ridge = wake_arc(x,y,heading,local,radius,span)
        pg.draw.lines(surface,(179,234,229,round(227*strength*gain)),False,ridge,1)
        if gain == 1. and local < 11:
            # A flick of lighter water at the strongest part of the crest.
            pg.draw.lines(surface,(215,247,239,round(183*strength)),False,ridge[4:7],1)
