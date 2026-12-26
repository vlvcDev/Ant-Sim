"""Flood fatality artwork and actual collision regressions."""
import unittest
from types import SimpleNamespace

import pygame as pg

from reel_flood_deaths import WallCrush,wall_contact
from reel_flood_death_art import draw_wall_splat
from reel_siege_fx import SPLAT_FRAMES


class FloodDeathTests(unittest.TestCase):
    def test_glancing_or_slow_contact_is_not_a_wall_crush(self):
        cave=[[0]*10 for _ in range(10)]
        cave[4][5]=1
        world=SimpleNamespace(tiles=cave,open=lambda x,y:not cave[int(y)][int(x)])
        self.assertIsNone(wall_contact(world,4.9,4.5,5.1,4.5,4.9,4.5))
        self.assertIsNone(wall_contact(world,4.9,4.5,5.02,5.1,4.9,5.1))
        self.assertIsNotNone(wall_contact(world,4.8,4.5,5.6,4.5,4.8,4.5))

    def test_splat_is_directional_fog_clipped_and_fades(self):
        death=WallCrush(10,5.,4.5,0,(1,0),(5,4))
        cave=[[0]*10 for _ in range(10)];cave[4][5]=1
        def sample(age,allowed):
            s=pg.Surface((100,100),pg.SRCALPHA)
            draw_wall_splat(s,death,age,10,(230,140,90),allowed)
            return pg.surfarray.array_alpha(s)
        a=sample(4,lambda x,y:(x,y)==(5,4) or x==4)
        self.assertTrue(a.any())
        self.assertFalse(a[:40].any())
        self.assertFalse(a[60:].any())
        self.assertFalse(sample(4,lambda x,y:False).any())
        self.assertFalse(sample(SPLAT_FRAMES,lambda x,y:True).any())
        self.assertNotEqual(int(a.sum()),int(sample(20,lambda x,y:(x,y)==(5,4) or x==4).sum()))


if __name__=="__main__":unittest.main()
