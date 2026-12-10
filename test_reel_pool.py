from types import SimpleNamespace
import unittest

import pygame as pg

from reel_palette import PALETTES
from reel_pool import (MAX_RIPPLES, POOL_TILE_TARGET, MineralPool, PoolSite,
                       basin_cells, choose_pool, dry_bank, expand_basin, wide_pool)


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

    def test_pool_clips_to_connected_cave_floor_and_preserves_tile_grain(self):
        cave = [[0]*15 for _ in range(15)]
        cave[5][5] = cave[6][5] = 1
        cave[5][6] = 1
        wet = basin_cells(cave,4,5,7,4)
        self.assertTrue(10 <= len(wet) < 28)
        self.assertNotIn((5,5),wet)
        visited = {wet[0]}
        for _ in wet:
            visited.update((x,y) for x,y in wet
                           if any((x+dx,y+dy) in visited for dx,dy in ((0,1),(0,-1),(1,0),(-1,0))))
        self.assertEqual(visited,set(wet))
        terrain = pg.Surface((150,150))
        terrain.fill((40,35,60))
        gx,gy = max(wet)
        terrain.set_at((gx*10+5,gy*10+5),(90,80,100))
        pool = MineralPool(PoolSite(4,5,7,4,wet), PALETTES["amethyst"], 10,
                           terrain=terrain,cave=cave)
        self.assertEqual(pool.mask.get_at((15,5)).a,0)
        px,py = (gx-4)*10+5,(gy-5)*10+5
        self.assertEqual(pool.mask.get_at((px,py)).a,255)
        self.assertGreater(pool.base.get_at((px,py)).r,pool.base.get_at((px+1,py)).r)
        self.assertTrue(all(dry_bank(cave,x,y) for x,y in wet))

    def test_larger_basin_fills_open_contours_but_never_crosses_a_wall(self):
        cave = [[0]*38 for _ in range(44)]
        for row in cave:
            row[18] = 1
        ore = {"position":(11,27),"size":2}
        fort = SimpleNamespace(center=(12.5,34.5),radius=2)
        initial = PoolSite(14,27,3,3)
        pool = expand_basin(cave,initial,[fort],[ore])
        self.assertEqual(len(pool.cells),POOL_TILE_TARGET)
        self.assertTrue(set(initial.cells).issubset(pool.cells))
        self.assertTrue(any(x==16 for x,_ in pool.cells))
        self.assertTrue(all(x<17 for x,_ in pool.cells))
        self.assertFalse(any(10<=x<14 and 26<=y<30 for x,y in pool.cells))
        self.assertFalse(any((x+.5-12.5)**2+(y+.5-34.5)**2 < 9 for x,y in pool.cells))

    def test_full_250_tile_pond_keeps_cardinal_and_diagonal_clearance(self):
        cave = [[0]*46 for _ in range(52)]
        for y in range(20,48):
            cave[y][21]=1
        pond = wide_pool(cave,[],[],{(26,31):40},250)
        self.assertEqual(len(pond.cells),250)
        self.assertIn((26,31),pond.cells)
        self.assertTrue(all(dry_bank(cave,x,y) for x,y in pond.cells))
        self.assertFalse(dry_bank(cave,20,19))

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
        self.assertEqual(canvas.get_at((45,55))[:3],(1,2,3))
        self.assertNotEqual(canvas.get_at((35,55))[:3],(1,2,3))
