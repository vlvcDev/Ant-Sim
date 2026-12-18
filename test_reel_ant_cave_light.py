import unittest
from unittest.mock import patch

import numpy as np
import pygame as pg

from reel_ant_sprites import layered_sprite
from reel_art import Art, SIZE
from reel_atmosphere import WALL_LIGHT
from reel_cave_depth import paint_contacts
from reel_event_camera import Closeup, RAMP_IN
from reel_hybrid import OreSiege


class AntCaveLightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.font.init()
        if pg.display.get_surface() is None:
            with patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy"}):
                pg.display.init()
                pg.display.set_mode((1, 1))
            cls.addClassCleanup(pg.display.quit)

    def test_light_catches_shell_without_changing_pose_or_darkening_team_color(self):
        coat = (60, 140, 100)
        base = layered_sprite(coat, "worker", 0, 1)
        lit = layered_sprite(coat, "worker", 0, 1, cave_light=(WALL_LIGHT["copper"], 8))
        before, after = map(pg.surfarray.array3d, (base, lit))
        np.testing.assert_array_equal(pg.surfarray.array_alpha(base), pg.surfarray.array_alpha(lit))
        self.assertTrue(np.all(after >= before))
        # Only parts of the opaque sprite light up, not the legs or outline.
        count = np.count_nonzero(np.any(after != before, axis=-1))
        self.assertGreater(count, 8)
        self.assertLess(count, pg.mask.from_surface(base).count()//2)
        dark = layered_sprite(coat, "worker", 0, 1, cave_light=(WALL_LIGHT["copper"], 0))
        self.assertEqual(pg.image.tobytes(dark, "RGBA"), pg.image.tobytes(base, "RGBA"))

    def test_contact_shadow_is_local_and_clipped_to_visible_floor(self):
        surface = pg.Surface((50, 50))
        mask = surface.copy()
        cave = [[0]*5 for _ in range(5)]
        cave[2][3] = 1
        base = (62, 104, 110)
        surface.fill(base)
        paint_contacts(surface, mask, cave, [(28, 27, False)], 10, subtle=True,
                       visible=lambda x, y: (x, y) != (2, 3))
        self.assertLess(surface.get_at((26, 29)).r, base[0])
        for point in ((31, 28), (27, 30), (21, 29)):
            self.assertEqual(surface.get_at(point)[:3], base)

    def test_effect_is_only_visible_in_existing_gameplay_closeups(self):
        race = OreSiege(47)
        disabled = Art(race, 47)
        enabled = Art(race, 47, ant_cave_lighting=True)
        shot = Closeup("last-stand", 100, race.centers[0], 135, 2.15, 1)
        race.tick = shot.tick + RAMP_IN

        def frame(art, **kwargs):
            canvas = pg.Surface(SIZE)
            art.cave(canvas, race, **kwargs)
            return pg.image.tobytes(canvas, "RGB")

        self.assertEqual(frame(enabled), frame(disabled))
        self.assertEqual(frame(enabled, closeup=shot, show_deliveries=False),
                         frame(disabled, closeup=shot, show_deliveries=False))
        self.assertNotEqual(frame(enabled, closeup=shot), frame(disabled, closeup=shot))

        with patch("reel_art.draw_segmented_ant") as draw:
            frame(enabled, closeup=shot, terrain_visible=lambda x, y: False)
        self.assertTrue(draw.called)
        self.assertTrue(all(call.kwargs["cave_light"] is None for call in draw.call_args_list))
