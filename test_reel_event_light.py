from copy import deepcopy
from types import SimpleNamespace
import unittest

import pygame as pg

from reel_event_light import EventLight, FALL_FRAMES, HERO_FRAMES, facing_edges, fall_light


class EventLightingTests(unittest.TestCase):
    def setUp(self):
        self.cave = [[0] * 12 for _ in range(9)]
        for y in range(9):
            self.cave[y][5] = self.cave[y][8] = 1
        self.race = SimpleNamespace(tick=100, cave=self.cave, hero_arrival=(100, 0, 0, 5, 12),
                                    forts=[SimpleNamespace(center=(3.5, 4.5))])
        self.lights = EventLight(10)
        self.surface = pg.Surface((120, 90))
        self.surface.fill((30, 32, 35))
        self.baseline = self.surface.copy()

    def test_light_faces_the_source_and_does_not_cross_wall(self):
        edges = tuple(facing_edges(self.cave, (3.5, 4.5), 10))
        self.assertIn((5, 4, 2), [edge[:3] for edge in edges])
        self.assertNotIn((8, 4, 2), [edge[:3] for edge in edges])
        self.assertNotIn((5, 4, 3), [edge[:3] for edge in edges])

    def test_hero_lights_only_visible_lips_without_touching_game_state(self):
        self.race.tick += 8
        prior = deepcopy(self.race)
        self.lights.draw(self.surface, self.race, None, None, visible=lambda x,y: y != 3)
        self.assertGreater(self.surface.get_at((50, 45)).r, 30)
        self.assertEqual(self.surface.get_at((50, 35)), self.baseline.get_at((50, 35)))
        self.assertEqual(self.surface.get_at((49, 45)), self.baseline.get_at((49, 45)))
        self.assertEqual(self.surface.get_at((80, 45)), self.baseline.get_at((80, 45)))
        self.assertEqual(self.race, prior)
        self.race.tick = 100+HERO_FRAMES
        self.lights.draw(self.baseline, self.race, None, None)
        self.assertEqual(self.baseline.get_at((50, 45)).r, 30)

    def test_lip_has_a_hard_step_and_requires_its_facing_passage_to_be_seen(self):
        self.race.tick += 8
        self.lights.draw(self.surface, self.race, None, None)
        lip = self.surface.get_at((50,45)).r
        mids = self.surface.get_at((52,45)).r
        self.assertGreater(lip-30, 2*(mids-30))
        self.assertEqual(self.surface.get_at((55,45)), self.baseline.get_at((55,45)))
        self.lights.draw(self.baseline, self.race, None, None,
                         visible=lambda x,y: (x,y) != (4,4))
        self.assertEqual(self.baseline.get_at((50,45)).r, 30)
        self.assertGreater(self.baseline.get_at((50,55)).r, 30)

    def test_wider_lights_reach_distant_faces_without_leaking_behind_them(self):
        cave = [[0] * 24 for _ in range(9)]
        for y in range(9):
            cave[y][16] = cave[y][18] = 1
        self.race.cave = cave
        surface = pg.Surface((240, 90))
        surface.fill((30, 32, 35))
        self.race.tick = 119  # The Hero sweep has reached the far lip.
        self.lights.draw(surface, self.race, None, None)
        self.assertGreater(surface.get_at((160, 45)).r, 30)
        self.assertEqual(surface.get_at((180, 45)).r, 30)

        surface.fill((30, 32, 35))
        self.race.hero_arrival = None
        cave[4][3] = 1
        event = SimpleNamespace(cells=((3, 4),), fell_at=119)
        self.lights.draw(surface, self.race, event, (3.5, 4.5))
        self.assertGreater(surface.get_at((160, 45)).r, 30)
        self.assertEqual(surface.get_at((180, 45)).r, 30)

    def test_collapse_lights_after_impact_then_fades(self):
        self.race.hero_arrival = None
        self.cave[4][3] = 1
        hit = SimpleNamespace(cells=((3, 4),), fell_at=105)
        self.lights.draw(self.surface, self.race, hit, (3.5, 4.5))
        self.assertEqual(self.surface.get_at((50, 45)).r, 30)
        self.race.tick = hit.fell_at
        self.lights.draw(self.surface, self.race, hit, (3.5, 4.5))
        self.assertGreater(self.surface.get_at((50, 45)).r, 30)
        self.assertGreater(fall_light(0), fall_light(10))
        self.assertEqual(fall_light(FALL_FRAMES), 0)
