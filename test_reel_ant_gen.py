import os
import subprocess
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

import pygame as pg

from reel_ant_gen import JAW_PROFILES, ant_look
from reel_ant_sprites import DIRECTIONS, layered_sprite
from reel_art import Art, SIZE
from reel_event_camera import Closeup, RAMP_IN
from reel_hybrid import OreSiege
from reel_portraits import layered_portrait
from reel_ui import ReelUI
from reel_victory import FortVictory
from reel_palette import PALETTES


def rgba(surface):
    return pg.image.tostring(surface, "RGBA")


class ColonyLookTests(unittest.TestCase):
    def test_full_name_seed_is_reusable_and_process_stable(self):
        look = ant_look("Gorp the Third")
        self.assertIs(look, ant_look("  GORP  the Third "))
        self.assertNotEqual(look, ant_look("Gorp the Fourth"))
        self.assertEqual(len({ant_look(name).marking for name in map(str, range(128))}), 6)
        for hash_seed in ("2", "42"):
            actual = subprocess.check_output(
                [sys.executable, "-c",
                 "from reel_ant_gen import ant_look; print(repr(ant_look('Gorp the Third')))"],
                env={**os.environ, "PYTHONHASHSEED": hash_seed}, text=True).strip()
            self.assertEqual(actual, repr(look))

    def test_visible_profiles_differ_even_with_identical_coats(self):
        coat = (83,237,177)
        first, second = ant_look("Gorp"), ant_look("John Ant")
        for role in ("worker", "warrior", "hero"):
            before = layered_sprite(coat, role, 20, -1, look=first)
            after = layered_sprite(coat, role, 20, -1, look=second)
            self.assertNotEqual(rgba(before), rgba(after), role)
            self.assertIs(before, layered_sprite(coat, role, 20, -1, look=first))
        self.assertNotEqual(rgba(layered_portrait(0,coat,1,look=first)),
                            rgba(layered_portrait(0,coat,1,look=second)))

    def test_jaws_change_the_warrior_silhouette_not_the_worker(self):
        coat = (83,237,177)
        looks = [replace(ant_look("Gorp"),jaw_style=i) for i in range(len(JAW_PROFILES))]
        for density in (1,4):
            sprites = [layered_sprite(coat,"warrior",0,-1,density=density,look=look)
                       for look in looks]
            self.assertEqual(len({rgba(sprite) for sprite in sprites}),len(looks))
            # Check outlines, not just highlight colors, at native scale.
            silhouettes = {tuple(pg.mask.from_surface(sprite).outline()) for sprite in sprites}
            self.assertEqual(len(silhouettes),len(looks))
        workers = [layered_sprite(coat,"worker",0,-1,look=look) for look in looks]
        self.assertEqual(len({rgba(worker) for worker in workers}),1)
        self.assertEqual(len({ant_look(str(i)).jaw_style for i in range(128)}),len(looks))

    def test_largest_variant_keeps_all_facing_and_stride_poses_inside_canvas(self):
        look = replace(ant_look("Gorp"), abdomen_length=1.20, abdomen_width=1.15,
                       antenna_length=1.21, antenna_flare=1.21, mandible=1.22,
                       jaw_style=2)
        for role in ("worker", "warrior", "hero"):
            for facing in range(DIRECTIONS):
                for stride in (-1,0,1,2,3):
                    sprite = layered_sprite((83,237,177),role,facing,stride,look=look)
                    self.assertTrue(sprite.get_rect().inflate(-2,-2)
                                    .contains(sprite.get_bounding_rect()), (role,facing,stride))

    def test_hat_mode_shares_actual_profiles_with_opening_and_victory(self):
        pg.display.init()
        pg.display.set_mode((1,1))
        pg.font.init()
        self.addCleanup(pg.display.quit)
        race=OreSiege(47)
        art=Art(race,47,ant_hats=True)
        frame=pg.Surface(SIZE)
        with patch("reel_ui.layered_portrait", wraps=layered_portrait) as draw:
            ReelUI(ant_looks=art.ant_looks).opening(frame,race,3)
        self.assertEqual(tuple(call.kwargs["look"] for call in draw.call_args_list),art.ant_looks)
        for team,look in zip(race.teams,art.ant_looks):
            self.assertIs(look,ant_look(team.name,hats=True))
            self.assertIsNotNone(look.hat)
            victory=FortVictory(PALETTES["moss"], team.name, team.color, main_fort=True, look=look)
            self.assertIs(victory.look,look)

    def test_opening_and_gameplay_share_the_profile_for_every_ant_in_a_colony(self):
        pg.display.init()
        pg.display.set_mode((1, 1))
        pg.font.init()
        self.addCleanup(pg.display.quit)
        race = OreSiege(47)
        frame = pg.Surface(SIZE)
        art = Art(race,47)
        with patch("reel_ui.layered_portrait", wraps=layered_portrait) as draw:
            ReelUI().opening(frame,race,3)
        self.assertEqual(tuple(call.kwargs["look"] for call in draw.call_args_list),art.ant_looks)
        shot = Closeup("last-stand",100,race.centers[0],135,2.15,1)
        race.tick = shot.tick+RAMP_IN
        with patch("reel_art.draw_segmented_ant") as draw:
            art.cave(frame,race,closeup=shot)
        self.assertGreater(draw.call_count,len(race.teams))
        for call in draw.call_args_list:
            ant = call.args[3]
            self.assertIs(call.kwargs["look"],ant_look(race.teams[ant.colony["id"]].name))
