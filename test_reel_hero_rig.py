import unittest
from types import SimpleNamespace

import pygame as pg

from reel_hero_rig import FACINGS, STEPS, HeroGait, hero_cutout, leg_paths


class HeroRigTests(unittest.TestCase):
    def test_six_jointed_legs_stay_fixed_at_the_thorax_and_alternate_tripods(self):
        neutral = tuple(leg_paths(-1, 0))
        first = tuple(leg_paths(0, 0))
        opposite = tuple(leg_paths(4, 0))
        self.assertEqual(len(neutral), 6)
        self.assertEqual([leg[0] for leg in first], [leg[0] for leg in opposite])
        lifted = {i for i, leg in enumerate(first) if leg[-1][-1] > .5}
        self.assertEqual(len(lifted), 3)
        self.assertEqual({i for i, leg in enumerate(opposite) if leg[-1][-1] > .5},
                         set(range(6)) - lifted)
        self.assertTrue(all(point[2][2] == 0 for point in neutral))

    def test_all_facings_and_strides_stay_inside_the_tile(self):
        for facing in range(FACINGS):
            for phase in range(-1, STEPS):
                for strike in (0, 3):
                    frame = hero_cutout((94, 184, 134), facing, phase, strike)
                    box = frame.get_bounding_rect()
                    self.assertTrue(frame.get_rect().inflate(-2, -2).contains(box),
                                    (facing, phase, strike, box))
                    self.assertGreater(box.width * box.height, 200)
        self.assertIs(hero_cutout((94, 184, 134), 0, 0, 0),
                      hero_cutout((94, 184, 134), 0, 0, 0))

    def test_pose_renderer_does_not_mutate_the_simulation_actor(self):
        actor = SimpleNamespace(colony={"color": (94, 184, 134)}, angle=1.0)
        surface = pg.Surface((80, 80), pg.SRCALPHA)
        gait = HeroGait()
        gait.draw(surface, 40, 40, actor, 40, None)
        first = pg.image.tobytes(surface, "RGBA")
        surface.fill((0, 0, 0, 0))
        gait.draw(surface, 43, 40, actor, 41, 41)
        self.assertNotEqual(first, pg.image.tobytes(surface, "RGBA"))
        self.assertEqual(actor.__dict__, {"colony": {"color": (94, 184, 134)}, "angle": 1.0})
