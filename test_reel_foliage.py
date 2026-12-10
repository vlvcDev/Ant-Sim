import unittest
from collections import Counter

import pygame as pg

from reel_foliage import Growth, growth_sites, paint_growth
from reel_hybrid import OreSiege
from reel_palette import PALETTES
from reel_pool import NEIGHBORS, choose_pool


class CaveFoliageTests(unittest.TestCase):
    def test_seeded_placements_stay_on_wall_faces_or_dry_shore(self):
        race = OreSiege(901, shelf_chambers=True)
        cave = tuple(map(tuple, race.cave))
        pool = choose_pool(cave, race.forts, race.food, {}, 901, limit=145)
        self.assertIsNotNone(pool)
        sites = growth_sites(cave, race.forts, race.food, (pool,), race.shelf_chamber, 901)
        self.assertEqual(sites, growth_sites(cave, race.forts, race.food, (pool,), race.shelf_chamber, 901))
        self.assertEqual(set(Counter(g.kind for g in sites)), {"root", "fungus", "moss"})
        wet = set(pool.cells)
        for g in sites:
            x, y = g.tile
            dx, dy = g.toward
            self.assertNotIn(g.tile, wet)
            if g.kind == "moss":
                self.assertFalse(cave[y][x])
                self.assertIn((x+dx, y+dy), wet)
            else:
                self.assertTrue(cave[y][x])
                self.assertFalse(cave[y+dy][x+dx])
        self.assertEqual(cave, tuple(map(tuple, race.cave)))
        self.assertNotIn("moss", {g.kind for g in growth_sites(
            cave, race.forts, race.food, (), race.shelf_chamber, 901)})

    def test_paint_is_sparse_deterministic_and_confined_to_grow_tiles(self):
        surface = pg.Surface((64, 48))
        surface.fill((45, 39, 48))
        sites = tuple(Growth(kind, (i+1, 1), NEIGHBORS[i])
                      for i, kind in enumerate(("root", "fungus", "moss")))
        other = surface.copy()
        palette = PALETTES["amethyst"]
        paint_growth(surface, sites, 8, palette, 47)
        paint_growth(other, sites, 8, palette, 47)
        changed = Counter((x//8, y//8) for y in range(48) for x in range(64)
                          if surface.get_at((x,y))[:3] != (45, 39, 48))
        self.assertEqual(set(changed), {g.tile for g in sites})
        self.assertTrue(all(3 < n < 40 for n in changed.values()))
        self.assertEqual(pg.image.tobytes(surface, "RGB"), pg.image.tobytes(other, "RGB"))
