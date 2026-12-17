import unittest
from unittest.mock import patch

import pygame as pg

from reel_ant_gen import ant_look
from reel_ant_sprites import layered_sprite
from reel_cave_cutaway import BoulderCutaway, CaveInCutaway
from reel_cutscene_art import TrappedNestCutaway
from reel_flood_cutaway import FloodCutaway
from reel_hero_entrance import HeroEntrance
from reel_palette import PALETTES
from reel_stand_cutaway import LastStandCutaway
from reel_victory import FortVictory


class CinematicLookTests(unittest.TestCase):
    def test_all_seven_scene_casts_reuse_named_profiles(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        if not pg.font.get_init():
            pg.font.init()
        cave = PALETTES["ember"]
        coats = ((147,219,164),(204,154,241))
        names = ("Glorp","Glen")
        a,b = looks = tuple(map(ant_look,names))
        cases = (
            (CaveInCutaway(cave,coats,looks=looks),77,{a,b}),
            (BoulderCutaway(cave,coats,looks=looks),91,{a,b}),
            (FloodCutaway(cave,coats,looks=looks),76,{a,b}),
            (TrappedNestCutaway(cave,*coats,attacker_look=a),66,{a}),
            (LastStandCutaway(cave,*coats,defenders=10,main_fort=True,
                             defender_look=a,attacker_look=b),104,{a,b}),
            (HeroEntrance(cave,*coats,hero_look=a,attacker_look=b),111,{a,b}),
            (FortVictory(cave,names[0],coats[0],main_fort=True),92,{a}),
        )
        target = pg.Surface((270,480))
        for scene,frame,expected in cases:
            with self.subTest(scene=type(scene).__name__):
                with patch("reel_cutscene_art.layered_sprite",wraps=layered_sprite) as draw:
                    scene.draw(target,frame)
                self.assertEqual({call.kwargs["look"] for call in draw.call_args_list},expected)
                if isinstance(scene,HeroEntrance):
                    hero, = [call for call in draw.call_args_list if call.args[1]=="hero"]
                    self.assertIs(hero.kwargs["look"],a)
                    self.assertEqual(len(hero.kwargs["leg_pose"]),6)
                if isinstance(scene,BoulderCutaway):
                    lookout, = [call for call in draw.call_args_list if call.args[1]=="worker"]
                    self.assertEqual(lookout.kwargs["look_up"],1.)
                    self.assertEqual(lookout.args[3],-1)
