from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import CELL, FIELD, cave_in_bounds, cave_in_mark, stand_ring
from reel_cave_in import CaveIn
from reel_palette import PALETTES
from reel_timing import FPS
from reel_hybrid import ORE_FLASH_SPACING, OreSiege, Truce
from reel_siege_fx import (DefeatHistory, DEFEAT_BURST_FRAMES, FORT_RIPPLE_FRAMES, ORE_FLASH_FRAMES, SPLAT_FRAMES, TRUCE_PULSE_FRAMES,
                           fort_ripple, ground_splats, ore_flash, recent_transfers,
                           truce_forts, truce_rim_pulse)


class SiegeEffectTests(unittest.TestCase):
    def test_stand_ring_draws_on_floor_but_not_on_wall_or_hiding_fog(self):
        s = pg.Surface(FIELD.size)
        cave = [[0]*(FIELD.width//CELL) for _ in range(FIELD.height//CELL)]
        fort = SimpleNamespace(center=(10.5, 10.5), radius=3)
        y = int(10.5*CELL)
        west, east = (int(7.5*CELL), y), (int(13.5*CELL)-1, y)
        stand_ring(s, fort, cave, 0, (240, 140, 90))
        self.assertNotEqual(s.get_at(west)[:3], (0,0,0))
        self.assertNotEqual(s.get_at(east)[:3], (0,0,0))
        s.fill((0,0,0))
        cave[10][7] = 1
        stand_ring(s, fort, cave, 0, (240, 140, 90),
                   visible=lambda x, y: x != 13)
        self.assertEqual(s.get_at(west)[:3], (0,0,0))
        self.assertEqual(s.get_at(east)[:3], (0,0,0))
        s.fill((0,0,0))
        stand_ring(s, fort, cave, 18, (240, 140, 90))
        self.assertEqual(s.get_at(east)[:3], (0,0,0))

    def test_cave_in_warning_is_a_rectangle_without_interior_marks(self):
        s = pg.Surface(FIELD.size)
        floor = (37, 48, 57)
        s.fill(floor)
        event = CaveIn(((4, 4), (5, 4), (6, 4), (4, 5), (5, 5), (6, 5)), 100)
        box = cave_in_bounds(event)
        outline = box.inflate(8, 8)
        border = outline.inflate(4, 4)
        # At the first beat of the warning no physical chips have fallen yet.
        cave_in_mark(s, event, 101, PALETTES["moss"])
        self.assertNotEqual(s.get_at(outline.topleft)[:3], floor)
        fill = s.get_at(box.center)[:3]
        self.assertNotEqual(fill, floor)
        self.assertTrue(all(s.get_at((x, y))[:3] == fill
                            for x in range(box.left, box.right)
                            for y in range(box.top, box.bottom)))
        scan = border.inflate(26, 12)
        self.assertTrue(all(s.get_at((x, y))[:3] == floor
                            for x in range(scan.left, scan.right)
                            for y in range(scan.top, scan.bottom)
                            if not border.collidepoint(x, y)))

    def test_ceiling_shakes_off_staggered_chips_before_the_actual_drop(self):
        s = pg.Surface(FIELD.size)
        event = CaveIn(((4, 4), (5, 4), (6, 4)), 100)
        with patch("reel_art.rock_chunk") as chip:
            cave_in_mark(s, event, 101, PALETTES["moss"])
            chip.assert_not_called()
            cave_in_mark(s, event, 105, PALETTES["moss"])
            self.assertEqual(chip.call_count, 2)
            early = chip.call_args_list[0].args[2]
            chip.reset_mock()
            cave_in_mark(s, event, 112, PALETTES["moss"])
            self.assertGreater(chip.call_count, 2)
            self.assertGreater(chip.call_args_list[0].args[2], early)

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

    def test_ground_stain_is_translucent_and_lasts_twenty_five_seconds(self):
        self.assertEqual(SPLAT_FRAMES, 25*FPS)
        floor, pigment = (24,20,35), (220,120,80)
        s = pg.Surface((40,40))
        teams = [SimpleNamespace(color=pigment)]
        red = []
        for age in (DEFEAT_BURST_FRAMES, 5*FPS, 20*FPS, 25*FPS):
            s.fill(floor)
            ground_splats(s, [(100,2,2,0)], 100+age, teams, 10)
            red.append(s.get_at((20,20)).r)
        self.assertEqual(red[0], round(floor[0]+(pigment[0]-floor[0])*.67))
        self.assertGreater(red[0], red[1])
        self.assertGreater(red[1], red[2])
        self.assertGreater(red[2], red[3])
        self.assertEqual(red[3], floor[0])

    def test_bright_pixels_scatter_then_leave_only_the_ground_splat(self):
        teams = [SimpleNamespace(color=(220, 120, 80))]
        s = pg.Surface((40, 40))
        floor = (24, 20, 35)
        death = (100, 2, 2, 0)
        s.fill(floor)
        ground_splats(s, [death], 103, teams, 10)
        active = s.copy()
        s.fill(floor)
        ground_splats(s, [death], 100+DEFEAT_BURST_FRAMES, teams, 10)
        scattered = [(x,y) for x in range(40) for y in range(40)
                     if s.get_at((x,y))[:3] == floor and active.get_at((x,y)).r > 100]
        self.assertGreater(len(scattered), 2)
        self.assertNotEqual(s.get_at((20,20))[:3], floor)

    def test_splats_stay_on_visible_ground(self):
        s = pg.Surface((40,40))
        teams = [SimpleNamespace(color=(220, 120, 80))]
        ground_splats(s, [(100, 2, 2, 0)], 102, teams, 10,
                      visible=lambda x,y: (x,y)==(2,2))
        self.assertGreater(s.get_at((20,20)).r, 0)
        for x in range(40):
            for y in range(40):
                if (x//10,y//10)!=(2,2):
                    self.assertEqual(s.get_at((x,y)).r, 0)

    def test_presentation_history_deduplicates_simulation_repeats(self):
        history = DefeatHistory()
        mark = (10,2,2,1)
        self.assertEqual(tuple(history.update([mark, mark], 10)), (mark,))
        self.assertEqual(tuple(history.update([], 10+SPLAT_FRAMES-1)), (mark,))
        self.assertEqual(tuple(history.update([], 10+SPLAT_FRAMES)), ())

    def test_final_fort_loss_marks_only_ants_that_do_not_convert(self):
        for convert in (False, True):
            with self.subTest(convert=convert):
                match = OreSiege(47, convert_survivors=convert)
                victims = [ant for ant in match.ants if ant.colony["id"] == 1]
                victims[0].is_hero = True  # Heroes never defect.
                expected = victims[:1] if convert else victims
                match.tick = 101
                match._resolve_fallen_ants({0, 2, 3}, {1: 0})
                self.assertEqual(list(match.noncombat_defeats),
                                 [(101, ant.x, ant.y, 1) for ant in expected])
                self.assertTrue(all(ant not in match.ants for ant in expected))
                if convert:
                    self.assertTrue(all(ant in match.ants for ant in victims[1:]))

    def test_hero_falls_once_when_its_colony_is_eliminated(self):
        match = OreSiege(47,convert_survivors=True)
        match._spawn(0,guard=False)
        hero = match.hero_unit = match.ants[-1]
        hero.is_hero = True
        match.tick = 1100

        def advance():
            match.tick += 1
            if match.tick == 1101:
                match.forts[0].owner = 1
                match._resolve_fallen_ants({1,2,3},{0:1})

        with patch("reel_hybrid.War.step",side_effect=advance):
            match.step()
            match.step()
            self.assertEqual(list(match.noncombat_defeats),[(1101,hero.x,hero.y,0)])
            self.assertEqual(match.hero_exit,(1101,0,(hero.x,hero.y)))
            self.assertNotIn(hero,match.ants)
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

    def test_truce_pulse_only_selects_allied_sites_and_pairs_colors(self):
        forts = [SimpleNamespace(owner=owner) for owner in (0, 1, 2, None, 0)]
        truce = Truce(100, (0, 2), 1, (6, 8, 21))
        self.assertEqual(truce_forts(forts, truce, None, 100),
                         ((forts[0], 2), (forts[2], 0), (forts[4], 2)))
        self.assertEqual(truce_forts(forts, truce, None, 99), ())
        self.assertEqual(truce_forts(forts, truce, 105, 105), ())
        self.assertEqual(truce_forts(forts, truce, None, 100+TRUCE_PULSE_FRAMES), ())

    def test_truce_rim_lights_partner_color_but_not_fort_center(self):
        fort = SimpleNamespace(center=(5, 5), radius=2)
        s = pg.Surface((100, 100))
        floor, partner = (22, 20, 28), (220, 80, 160)
        s.fill(floor)
        before = pg.image.tobytes(s, "RGB")
        truce_rim_pulse(s, fort, TRUCE_PULSE_FRAMES, partner, 10)
        self.assertEqual(pg.image.tobytes(s, "RGB"), before)
        truce_rim_pulse(s, fort, 8, partner, 10)
        self.assertEqual(s.get_at((50, 50))[:3], floor)
        self.assertGreater(s.get_at((50, 26))[0], 195)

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
