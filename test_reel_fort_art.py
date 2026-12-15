from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import fort_mark
from reel_fort_art import draw_carved_site
from reel_palette import PALETTES
from reel_war import Fortress, Siege
from render_reel import render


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
            fort_mark(self.canvas, fort, teams, 100, capture_style=True, carved_palette=self.palette)
            self.assertEqual(art.call_args.kwargs["progress"], 25/fort.hold)
            self.assertEqual(art.call_args.kwargs["attacker"], teams[1].color)
            fort.siege.contested = True
            fort_mark(self.canvas, fort, teams, 100, capture_style=True, carved_palette=self.palette)
            self.assertEqual(art.call_args.kwargs, {"attacker": None, "progress": 0})

    def test_cli_entry_passes_preview_without_changing_defaults(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), TemporaryDirectory() as temp:
                with (patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
                      patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", return_value=1),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    kwargs = {"carved_forts": True} if enabled else {}
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(temp)/"out.mp4", 1820, mode="ore-siege", silent=True, **kwargs)
                    self.assertIs(art.call_args.kwargs["carved_forts"], enabled)
        with self.assertRaisesRegex(ValueError, "only applies to Ore Siege"):
            render(Path("unused.mp4"), 1820, mode="war", carved_forts=True)
