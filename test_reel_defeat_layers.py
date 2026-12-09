import os
import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import Art, CELL, SIZE
from reel_cave_in import CaveIn
from reel_hybrid import OreSiege
from reel_race import Capture
from reel_war import Hit


class DefeatLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if pg.display.get_surface() is None:
            with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
                pg.display.init()
                pg.display.set_mode((1, 1))
            cls.addClassCleanup(pg.display.quit)

    def setUp(self):
        self.match = OreSiege(42)
        self.ant = self.match.ants[0]
        self.ant.x, self.ant.y = (24.5, 50.5)
        self.match.tick = 100
        self.match.ants.clear()
        self.match.forts.clear()
        self.art = Art(self.match, 42)
        self.canvas = pg.Surface(SIZE)
        self.point = tuple(int(v*CELL) for v in (self.ant.x, self.ant.y))

    def render_pixel(self):
        self.art.cave(self.canvas, self.match)
        return self.canvas.get_at(self.point)[:3]

    def assert_mark_under_survivor(self):
        self.assertNotEqual(self.render_pixel(), self.ant.colony["color"])
        self.match.ants.append(self.ant)
        self.assertEqual(self.render_pixel(), self.ant.colony["color"])

    def test_combat_x_remains_visible_until_an_ant_covers_it(self):
        no_mark = self.render_pixel()
        self.match.capture_marks.append(
            Capture(90, (22, 50), (self.ant.x, self.ant.y), 0, 1))
        self.assertNotEqual(no_mark, self.render_pixel())
        self.assert_mark_under_survivor()

    def test_siege_hides_hit_flashes_but_preserves_colored_defeat_mark(self):
        self.match.hit_marks.append(Hit(self.match.tick, (22, 50), (23, 50), 0))
        self.match.capture_marks.append(
            Capture(self.match.tick, (22, 50), (self.ant.x, self.ant.y), 0, 1))
        with patch("reel_art.strike_flash") as hit, patch("reel_art.capture_flash") as defeat:
            self.render_pixel()
        hit.assert_not_called()
        defeat.assert_called_once()
        self.assertFalse(defeat.call_args.kwargs["show_impact"])

    def test_cave_in_x_is_also_below_a_survivor(self):
        # Isolate the death marker from the separately drawn flying rubble.
        with patch("reel_art.cave_in_mark"), patch("reel_art.cave_in_view", return_value=None):
            no_mark = self.render_pixel()
            self.match.cave_in = CaveIn(((24, 51),), 60, fell_at=80,
                                        losses=((self.ant.x, self.ant.y, 1, True),))
            self.assertNotEqual(no_mark, self.render_pixel())
            self.assert_mark_under_survivor()
