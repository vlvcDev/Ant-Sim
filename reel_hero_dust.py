"""A ground-level, render-only puff on real Hero strikes."""
from math import cos, sin
from random import Random

import pygame as pg

LIFE = 15
MIN_GAP = 18


def spaced_strikes(ticks):
    chosen = []
    for tick in ticks:
        if not chosen or tick - chosen[-1] >= MIN_GAP:
            chosen.append(tick)
    return frozenset(chosen)


class HeroFootDust:
    def __init__(self, strike_ticks):
        self.ticks = spaced_strikes(strike_ticks)
        self.burst = None

    def draw(self, s, race, visual_tick, cell, palette, visible=None):
        hero = race.hero_unit
        if hero is not None and race.tick in self.ticks and (
                self.burst is None or self.burst[0] != race.tick):
            rng = Random(f"hero-foot-dust/{race.tick}")
            grains = [(rng.choice((-1,1)),rng.uniform(1.9,4.6),rng.uniform(.51,1.15),
                       rng.uniform(.48,1.04),rng.randrange(2,5)) for _ in range(11)]
            self.burst = race.tick, hero.x*cell, hero.y*cell, hero.angle, grains
        if self.burst is None:
            return
        when, x, y, face, grains = self.burst
        age = visual_tick-when
        if not 0 <= age < LIFE:
            return
        fx,fy=cos(face),sin(face)
        stage = age/LIFE
        drift = age*(1-.4*stage)
        color = tuple(round(a+(b-a)*.41) for a,b in zip(palette.edge,(221,189,132)))
        cloud=pg.Surface((49,49),pg.SRCALPHA)
        origin=(round(x)-24,round(y)-24)
        for side,wide,back,out,size in grains:
            u = -2.6-drift*back
            v = side*(wide+drift*out)
            dx,dy=round(u*fx-v*fy),round(u*fy+v*fx)
            tx,ty=(round(x)+dx)//cell,(round(y)+dy)//cell
            if not (0<=ty<len(race.cave) and 0<=tx<len(race.cave[ty])) or race.cave[ty][tx]:
                continue
            if visible is not None and not visible(tx,ty):
                continue
            alpha=round(215*(1-stage)**1.38)
            pg.draw.rect(cloud,(*color,alpha),(24+dx,24+dy,max(1,size-round(stage)),3 if size==4 else 2))
        s.blit(cloud,origin)
