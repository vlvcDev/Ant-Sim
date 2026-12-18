import unittest
from unittest.mock import patch

import pygame as pg

import reel_cave_cutaway as cave
import reel_cutscene_art as trap
import reel_flood_cutaway as flood
import reel_hero_entrance as hero
import reel_stand_cutaway as stand
from reel_palette import PALETTES
from reel_scene_lettering import _dots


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


    def test_flood_letters_fit_between_the_banks(self):
        pal = PALETTES["moss"]
        shot = flood.FloodCutaway(pal,pal.colonies[0][:2])
        ox,oy = flood.FLOOD_INSCRIPTION
        for dx,dy,index in _dots("FLASH FLOOD",11,.24):
            for sx,sy in ((0,0),(1,0),(0,1),(1,1)):
                self.assertEqual(shot.banks.get_at((ox+dx+sx,oy+dy+sy)).a,0,
                                 f"Bank covers a pixel in letter {index+1}")


    def test_cave_inscription_draws_after_both_crack_passes(self):
        pal = PALETTES["moss"]
        shot = cave.CaveInCutaway(pal,pal.colonies[0][:2])
        layers = []
        draw_lines = pg.draw.lines
        def lines(*args, **kwargs):
            layers.append("crack")
            return draw_lines(*args, **kwargs)
        def lettering(*args, **kwargs):
            layers.append("inscription")
        with patch.object(cave.pg.draw,"lines",side_effect=lines), \
             patch.object(cave,"inscribe",side_effect=lettering), \
             patch.object(shot,"_ants",return_value=[]), \
             patch.object(shot.lens,"present"):
            shot.draw(pg.Surface((270,480)),88)
        self.assertGreater(layers.count("crack"),0)
        self.assertEqual(layers[-1],"inscription")
