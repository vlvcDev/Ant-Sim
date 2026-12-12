from types import SimpleNamespace
import unittest

from reel_discovery_fog import DiscoveryFog, FADE_TICKS, HIDDEN_ALPHA, SCAN_TICKS


class DiscoveryFogTests(unittest.TestCase):
    def test_scouting_reveals_camps_and_ore_but_does_not_see_through_walls(self):
        cave = [[0]*12 for _ in range(12)]
        for y in range(12):
            cave[y][5] = 1
        home = SimpleNamespace(home=True, center=(3.5, 4.5))
        camp = SimpleNamespace(home=False, center=(6.5, 4.5))
        scout = SimpleNamespace(x=3.5, y=4.5, worker=True, site=None)
        race = SimpleNamespace(cave=cave, tick=0, ants=[scout], forts=[home,camp])
        fog = DiscoveryFog(cave, (18, 16, 25), (120,120))
        fog.update(race)
        self.assertTrue(fog.fort_visible(home, race.tick))
        self.assertTrue(fog.tile_visible(5, 4))  # near face of the blocking wall
        self.assertFalse(fog.tile_visible(6, 4))
        self.assertFalse(fog.fort_visible(camp, race.tick))
        self.assertEqual(fog.discovered_ore, set())
        scout.x, scout.site = 6.5, 2
        race.tick += SCAN_TICKS
        fog.update(race)
        self.assertTrue(fog.tile_visible(6, 4))
        self.assertFalse(fog.fort_visible(camp, race.tick))
        self.assertEqual(fog.discovered_ore, {2})
        race.tick += SCAN_TICKS
        race.ants.clear()
        fog.update(race)
        self.assertTrue(fog.fort_visible(camp, race.tick))
        self.assertTrue(fog.tile_visible(3, 4))
        self.assertFalse(fog.tile_visible(-1, 4))


    def test_unseen_tiles_stay_dark_but_explored_edge_is_feathered(self):
        cave = [[0]*12 for _ in range(12)]
        for y in range(12):
            cave[y][5] = 1
        scout = SimpleNamespace(x=3.5, y=4.5, worker=True, site=None)
        race = SimpleNamespace(cave=cave, tick=0, ants=[scout], forts=[])
        fog = DiscoveryFog(cave, (18, 16, 25), (120,120))
        fog.update(race)
        self.assertLess(fog.mask.get_at((54,45)).a, fog.mask.get_at((59,45)).a)
        for x in range(60, 70):
            self.assertEqual(fog.mask.get_at((x,45)).a, HIDDEN_ALPHA)
        scout.x = 6.5
        race.tick += SCAN_TICKS
        fog.update(race)
        self.assertEqual(fog.mask.get_at((65,45)).a, HIDDEN_ALPHA)
        race.tick += FADE_TICKS
        fog.update(race)
        self.assertLess(fog.mask.get_at((65,45)).a, HIDDEN_ALPHA)


if __name__ == "__main__":
    unittest.main()
