import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import Art, SIZE
from reel_cave_in import CaveIn
from reel_event_camera import Closeup, RAMP_IN
from reel_hybrid import OreSiege
from reel_war import War


class ZoomSpriteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.font.init()
        if pg.display.get_surface() is None:
            with patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy"}):
                pg.display.init()
                pg.display.set_mode((1, 1))
            cls.addClassCleanup(pg.display.quit)

    def setUp(self):
        self.match = OreSiege(47)
        self.art = Art(self.match, 47)
        self.canvas = pg.Surface(SIZE)

    def renders_segmented(self, match=None, art=None, **kwargs):
        with patch("reel_art.draw_segmented_ant") as draw:
            (art or self.art).cave(self.canvas, match or self.match, **kwargs)
        return [call.args[3] for call in draw.call_args_list]

    def test_uses_originals_before_and_after_zoom_and_on_result_screen(self):
        shot = Closeup("last-stand", 100, self.match.centers[0], 135, 2.15, 1)
        for tick in (99, 100, 234, 235):
            self.match.tick = tick
            self.assertEqual(self.renders_segmented(closeup=shot), [])
        self.match.tick = shot.tick + RAMP_IN
        self.assertEqual(self.renders_segmented(closeup=shot), self.match.ants)
        self.assertEqual(self.renders_segmented(closeup=shot, show_deliveries=False), [])

    def test_cave_in_uses_same_rule_and_hero_keeps_gold_sprite(self):
        self.match.cave_in = CaveIn(((24, 51), (25, 51)), 100)
        hero = self.match.ants[0]
        hero.hero_until = 200
        self.match.tick = 100
        self.assertEqual(self.renders_segmented(), [])
        self.match.tick = 117
        self.assertEqual(self.renders_segmented(), self.match.ants[1:])

    def test_ant_war_does_not_switch_sprites(self):
        war = War(47)
        war.tick = 100 + RAMP_IN
        shot = Closeup("last-stand", 100, war.centers[0], 135, 2.15, 1)
        self.assertEqual(self.renders_segmented(match=war, art=Art(war,47), closeup=shot), [])


if __name__ == "__main__":
    unittest.main()
