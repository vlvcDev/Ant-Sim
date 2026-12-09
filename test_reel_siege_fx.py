from types import SimpleNamespace
import unittest

import pygame as pg

from reel_hybrid import ORE_FLASH_SPACING, OreSiege
from reel_siege_fx import (FORT_RIPPLE_FRAMES, ORE_FLASH_FRAMES, SPLAT_FRAMES,
                           fort_ripple, ground_splats, ore_flash, recent_transfers)


class SiegeEffectTests(unittest.TestCase):
    def test_splats_fade_and_overlapping_marks_never_stack(self):
        teams = [SimpleNamespace(color=(220, 120, 80))]
        s = pg.Surface((40, 40))
        floor = (24, 20, 35)
        death = (100, 2, 2, 0)
        values = []
        for count, age in ((1, 0), (12, 0), (1, 18), (1, SPLAT_FRAMES)):
            s.fill(floor)
            ground_splats(s, [death]*count, 100+age, teams, 10)
            values.append(s.get_at((20, 20))[:3])
        bright, repeated, faint, finished = values
        self.assertEqual(bright, repeated)
        self.assertGreater(bright[0], faint[0])
        self.assertGreater(faint[0], floor[0])
        self.assertEqual(finished, floor)

    def test_repeat_ore_deliveries_coalesce_visually_but_all_spawn_warriors(self):
        match = OreSiege(47)
        worker = match.ants[0]
        team = worker.colony["id"]
        worker.x, worker.y = match.forts[team].center
        for tick in (10, 11, 10+ORE_FLASH_SPACING):
            match.tick, worker.cargo = tick, True
            self.assertTrue(match._deliver(worker, team))
        self.assertEqual(match.ore_delivered[team], 3)
        self.assertEqual(match.warriors(team), 3)
        self.assertEqual(list(match.ore_flashes),
                         [(t, team, team, (worker.x, worker.y)) for t in (10, 10+ORE_FLASH_SPACING)])

    def test_camp_recaptures_draw_one_ripple_and_old_effects_disappear(self):
        take = [(100, 2, 1, 4), (104, 3, 2, 4)]
        camp = [(90, 1, 4, None), (100, 2, 4, 1), (104, 3, 4, 2), (106, 0, 5, None)]
        self.assertEqual(recent_transfers(take, camp, 108), {4: (104, 3), 5: (106, 0)})
        self.assertEqual(recent_transfers(take, camp, 106+FORT_RIPPLE_FRAMES), {})
        s = pg.Surface((100, 100))
        s.fill((12, 16, 25))
        original = pg.image.tobytes(s, "RGB")
        fort = SimpleNamespace(center=(5,5), radius=2)
        fort_ripple(s, fort, 0, (220,200,120), 10)
        self.assertNotEqual(pg.image.tobytes(s, "RGB"), original)
        s.fill((12, 16, 25))
        fort_ripple(s, fort, FORT_RIPPLE_FRAMES, (220,200,120), 10)
        ore_flash(s, (4, 5), fort.center, ORE_FLASH_FRAMES, (220,200,120), 10)
        self.assertEqual(pg.image.tobytes(s, "RGB"), original)
        ore_flash(s, (4, 5), fort.center, 0, (220,200,120), 10)
        self.assertNotEqual(pg.image.tobytes(s, "RGB"), original)


if __name__ == "__main__":
    unittest.main()
