"""Cutscene props are deterministic and remain inside the picture."""

import unittest
from unittest.mock import patch

import numpy as np
import pygame as pg

import reel_cave_cutaway
import reel_cutscene_art
import reel_flood_cutaway
import reel_hero_entrance
import reel_victory
from reel_palette import PALETTES


class CutscenePropTests(unittest.TestCase):
    def test_scene_dressing_changes_only_picture_and_replays_exactly(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        pg.font.init()
        if pg.display.get_surface() is None:
            pg.display.set_mode((1, 1))
        target = pg.Surface((reel_cutscene_art.W, reel_cutscene_art.H))
        team, rival = (180, 230, 125), (199, 118, 162)
        for palette in (PALETTES["moss"], PALETTES["glacier"]):
            cases = (
                (reel_cutscene_art, reel_cutscene_art.TrappedNestCutaway, (team, rival), {}, (20, 68, 95)),
                (reel_cave_cutaway, reel_cave_cutaway.CaveInCutaway, ((team, rival),), {}, (44,)),
                (reel_flood_cutaway, reel_flood_cutaway.FloodCutaway, ((team, rival),), {}, (21, 119)),
                (reel_hero_entrance, reel_hero_entrance.HeroEntrance, (team, rival), {}, (80,)),
                (reel_victory, reel_victory.FortVictory, ("Gorp", team), {"main_fort": True}, (90,)),
            )
            for module, scene, args, kwargs, frames in cases:
                dressed = scene(palette, *args, **kwargs)
                replay = scene(palette, *args, **kwargs)
                with patch.object(module, "dress"):
                    plain = scene(palette, *args, **kwargs)
                for frame in frames:
                    with self.subTest(palette=palette.name, scene=scene.__name__, frame=frame):
                        dressed.draw(target, frame)
                        revised = pg.surfarray.array3d(target)
                        replay.draw(target, frame)
                        self.assertTrue(np.array_equal(revised, pg.surfarray.array3d(target)))
                        plain.draw(target, frame)
                        changed = np.any(revised != pg.surfarray.array3d(target), axis=2)
                        self.assertFalse(changed[:, :14].any())
                        self.assertFalse(changed[:, -14:].any())
                        self.assertGreater(changed.sum(), 100)
                        self.assertLess(changed.sum(), target.get_width()*target.get_height()*.10)
