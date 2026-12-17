import unittest
from unittest.mock import patch

import pygame as pg

import reel_cave_cutaway as cave
import reel_cutscene_art as trap
import reel_flood_cutaway as flood
import reel_hero_entrance as hero
import reel_stand_cutaway as stand
from reel_palette import PALETTES


class SceneLetteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.display.init()
        pg.display.set_mode((1,1))

    def test_letters_are_part_of_the_set_on_each_reveal(self):
        pal = PALETTES["moss"]
        a,b,*_ = pal.colonies[0]
        scenes = (
            (trap,trap.TrappedNestCutaway(pal,a,b),101),
            (flood,flood.FloodCutaway(pal,(a,b)),68),
            (cave,cave.CaveInCutaway(pal,(a,b)),85),
            (cave,cave.BoulderCutaway(pal,(a,b)),85),
            (hero,hero.HeroEntrance(pal,a,b),87),
            (stand,stand.LastStandCutaway(pal,a,b,defenders=10,main_fort=True),90),
        )
        target = pg.Surface((270,480)).convert()
        for module,shot,beat in scenes:
            with self.subTest(shot=type(shot).__name__):
                for frame in (0,beat,119):
                    shot.draw(target,frame)
                    result = pg.image.tobytes(target,"RGB")
                    with patch.object(module,"inscribe"):
                        shot.draw(target,frame)
                    baseline = pg.image.tobytes(target,"RGB")
                    self.assertEqual(result != baseline, frame == beat)
