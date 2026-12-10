import unittest

import pygame as pg

from reel_cave_roots import Root, paint_roots, root_sites
from reel_hybrid import OreSiege
from reel_palette import PALETTES
from reel_pool import choose_pool


class CaveRootTests(unittest.TestCase):
    def test_roots_are_seeded_and_avoid_forts_water_and_ore(self):
        race = OreSiege(901, shelf_chambers=True)
        cave = tuple(map(tuple, race.cave))
        pool = choose_pool(cave, race.forts, race.food, {}, 901, limit=145)
        args = cave, race.forts, race.food, (pool,), race.shelf_chamber, 901
        roots = root_sites(*args)
        self.assertEqual(roots, root_sites(*args))
        self.assertGreaterEqual(len(roots), 2)
        for root in roots:
            self.assertGreaterEqual(len(root.tiles), 12)
            x,y = root.trunk[0]
            self.assertTrue(cave[y][x])
            for xx,yy in root.tiles - {(x,y)}:
                self.assertFalse(cave[yy][xx])
                self.assertNotIn((xx,yy), pool.cells)
            self.assertIn(root.fork[0], root.trunk)
            for limb in (root.trunk, root.fork):
                for (x,y),(xx,yy) in zip(limb,limb[1:]):
                    self.assertEqual(abs(x-xx)+abs(y-yy), 1)
        self.assertEqual(cave, tuple(map(tuple, race.cave)))

    def test_limb_draws_one_contiguous_block_shape(self):
        canvas = pg.Surface((64,48))
        base = (34,39,30)
        canvas.fill(base)
        root = Root(((1,1),(2,1),(3,1),(4,1),(4,2)), ((2,1),(2,2),(2,3)))
        paint_roots(canvas, (root,), 8, PALETTES["moss"], 901)
        changed = {(x,y) for y in range(48) for x in range(64)
                   if canvas.get_at((x,y))[:3] != base}
        self.assertEqual({(x//8,y//8) for x,y in changed}, root.tiles)
        self.assertIn((15,12), changed)
        self.assertIn((16,12), changed)
        self.assertGreater(len([p for p in changed if p[0]//8 == 2 and p[1]//8 == 1]), 25)
        self.assertLess(len([p for p in changed if p[0]//8 == 2 and p[1]//8 == 3]), 18)
