from types import SimpleNamespace
import unittest

import pygame as pg

from reel_palette import PALETTES
from reel_pool import MAX_RIPPLES, MineralPool, PoolSite, choose_pool


class PoolTests(unittest.TestCase):
    def test_placement_is_seeded_clear_and_avoids_ore_and_forts(self):
        cave = [[0]*34 for _ in range(40)]
        for y in range(20,33):
            cave[y][17] = 1
        fort = SimpleNamespace(center=(9,25),radius=2)
        ore = {"position":(22,24),"size":3}
        traffic = {(13,33):100}
        pool = choose_pool(cave,[fort],[ore],traffic,5)
        self.assertEqual(pool,choose_pool(cave,[fort],[ore],traffic,5))
        self.assertIn((13,33),pool.cells)
        self.assertTrue(all(not cave[y][x] and not (22 <= x < 25 and 24 <= y < 27)
                            for x,y in pool.cells))

    def test_crossing_creates_ripples_without_moving_ants(self):
        ant = type("Ant", (), {})()
        ant.x, ant.y = 5.5, 5.5
        pool = MineralPool(PoolSite(3,4,5,3),PALETTES["amethyst"],10)
        race = SimpleNamespace(tick=0,ants=[ant],cave=[[0]*12 for _ in range(12)])
        pool.observe(race)
        pool.observe(race)
        self.assertEqual(len(pool.ripples),1)
        self.assertEqual((ant.x,ant.y),(5.5,5.5))
        for t in range(1,121):
            race.tick=t
            ant.x = 5.5 if t % 2 == 0 else 2.
            pool.observe(race)
        self.assertLessEqual(len(pool.ripples),MAX_RIPPLES)

    def test_hidden_pool_and_buried_pool_do_not_draw(self):
        pool = MineralPool(PoolSite(3,4,5,3),PALETTES["amethyst"],10)
        race = SimpleNamespace(tick=0,ants=[],cave=[[0]*12 for _ in range(12)])
        canvas = pg.Surface((120,120))
        canvas.fill((1,2,3))
        pool.draw(canvas,race,0,visible=lambda x,y:False)
        self.assertEqual(canvas.get_at((55,55))[:3],(1,2,3))
        pool.draw(canvas,race,0)
        self.assertNotEqual(canvas.get_at((55,55))[:3],(1,2,3))
        canvas.fill((1,2,3))
        race.cave[5][5] = 1
        pool.draw(canvas,race,0)
        self.assertEqual(canvas.get_at((55,55))[:3],(1,2,3))
