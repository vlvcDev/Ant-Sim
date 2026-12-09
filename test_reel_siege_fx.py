from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame as pg

from reel_hybrid import ORE_FLASH_SPACING, OreSiege
from reel_siege_fx import (DEFEAT_BURST_FRAMES, FORT_RIPPLE_FRAMES, ORE_FLASH_FRAMES, SPLAT_FRAMES,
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

    def test_bright_pixels_scatter_then_leave_only_the_ground_splat(self):
        teams = [SimpleNamespace(color=(220, 120, 80))]
        s = pg.Surface((40, 40))
        floor = (24, 20, 35)
        death = (100, 2, 2, 0)
        # A pixel outside the permanent splat but inside the first burst.
        point = (14, 16)
        s.fill(floor)
        ground_splats(s, [death], 100, teams, 10)
        self.assertGreater(s.get_at(point)[0], 180)
        s.fill(floor)
        ground_splats(s, [death], 100+DEFEAT_BURST_FRAMES, teams, 10)
        self.assertEqual(s.get_at(point)[:3], floor)
        self.assertNotEqual(s.get_at((20,20))[:3], floor)

    def test_final_fort_loss_marks_only_ants_that_do_not_convert(self):
        for convert in (False, True):
            with self.subTest(convert=convert):
                match = OreSiege(47, convert_survivors=convert)
                victims = [ant for ant in match.ants if ant.colony["id"] == 1]
                victims[0].hero_until = 200  # Heroes never defect.
                expected = victims[:1] if convert else victims
                match.tick = 101
                match._resolve_fallen_ants({0, 2, 3}, {1: 0})
                self.assertEqual(list(match.noncombat_defeats),
                                 [(101, ant.x, ant.y, 1) for ant in expected])
                self.assertTrue(all(ant not in match.ants for ant in expected))
                if convert:
                    self.assertTrue(all(ant in match.ants for ant in victims[1:]))

    def test_hero_expiry_marks_once_and_is_pruned(self):
        match = OreSiege(47)
        match._spawn(0, guard=False)
        hero = match.hero_unit = match.ants[-1]
        hero.hero_until = 101
        match.tick = 100

        def advance():
            match.tick += 1

        with patch("reel_hybrid.War.step", side_effect=advance):
            match.step()
            match.step()
            self.assertEqual(list(match.noncombat_defeats), [(101, hero.x, hero.y, 0)])
            self.assertNotIn(hero, match.ants)
            for _ in range(SPLAT_FRAMES):
                match.step()
        self.assertFalse(match.noncombat_defeats)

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
