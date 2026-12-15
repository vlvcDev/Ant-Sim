import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import Art, SIZE, fort_mark
from reel_hybrid import OreSiege
from reel_fort_art import draw_carved_site
from reel_palette import PALETTES
from reel_war import Fortress, Siege, War


class CarvedSiteTests(unittest.TestCase):
    def setUp(self):
        self.canvas = pg.Surface((180, 160))
        self.center = (90, 80)
        self.palette = PALETTES["moss"]

    def bounds(self, home):
        self.canvas.fill("black")
        draw_carved_site(self.canvas, self.center, home, self.palette, 10, (255, 0, 0))
        self.canvas.set_colorkey("black")
        return self.canvas.get_bounding_rect()

    def test_both_shapes_center_on_capture_point_and_camp_is_smaller(self):
        fort = self.bounds(True)
        camp = self.bounds(False)
        for bounds in (fort, camp):
            self.assertEqual(bounds.centerx, self.center[0])
            self.assertLessEqual(abs(bounds.centery - self.center[1]), 2)
        self.assertGreater(fort.width, 1.5 * camp.width)
        self.assertGreater(fort.height, 1.5 * camp.height)

    def test_inlay_follows_meter_angle_without_recoloring_rock(self):
        def draw(progress, owner=(255, 0, 0), attacker=(0, 255, 0)):
            draw_carved_site(self.canvas, self.center, True, self.palette, 10, owner,
                             attacker=attacker, progress=progress)
            return self.canvas.copy()
        before = draw(0)
        halfway = draw(.5)
        after = draw(0, owner=(0, 255, 0), attacker=None)
        for x in (68, 112):
            self.assertNotEqual(before.get_at((x, 70)), after.get_at((x, 70)))
        self.assertEqual(halfway.get_at((68, 70)), after.get_at((68, 70)))
        self.assertEqual(halfway.get_at((112, 70)), before.get_at((112, 70)))
        self.assertEqual(before.get_at((90, 65)), after.get_at((90, 65)))

    def test_contested_fort_restores_owner_bands(self):
        class Team:
            def __init__(self, color):
                self.color = color
        fort = Fortress((9, 8), owner=0, home=True, siege=Siege(1, 25))
        teams = (Team((255, 0, 0)), Team((0, 255, 0)))
        with patch("reel_art.draw_carved_site") as art:
            fort_mark(self.canvas, fort, teams, 100, carved_palette=self.palette)
            self.assertEqual(art.call_args.kwargs["progress"], 25/fort.hold)
            self.assertEqual(art.call_args.kwargs["attacker"], teams[1].color)
            fort.siege.contested = True
            fort_mark(self.canvas, fort, teams, 100, carved_palette=self.palette)
            self.assertEqual(art.call_args.kwargs, {"attacker": None, "progress": 0})

    def test_ore_siege_is_always_carved_but_ant_war_keeps_its_icons(self):
        pg.display.init()
        pg.display.set_mode((1,1))
        pg.font.init()
        output = pg.Surface(SIZE)
        for race,modern in ((OreSiege(47),True),(War(47),False)):
            with self.subTest(mode=type(race).__name__), patch("reel_art.draw_carved_site") as carved:
                Art(race,47).cave(output,race)
                self.assertEqual(carved.called,modern)
