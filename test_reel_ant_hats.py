from dataclasses import replace
import unittest
import pygame as pg

from reel_ant_gen import ant_look
from reel_ant_hats import HATS, colony_hat
from reel_ant_sprites import DIRECTIONS, layered_sprite
from reel_portraits import layered_portrait

class HatTests(unittest.TestCase):
    def test_hats_remain_opt_in_and_name_seed_is_stable(self):
        self.assertIsNone(ant_look("Gorp").hat)
        self.assertEqual(colony_hat("  GORP "),colony_hat("Gorp"))
        self.assertEqual(set(colony_hat(str(i)) for i in range(128)),set(HATS))

    def test_each_hat_is_visible_and_keeps_sprite_bounds(self):
        coat=(123,218,171)
        bare=ant_look("Gorp")
        for hat in HATS:
            look=replace(bare,hat=hat)
            for role in ("worker","warrior","hero"):
                for facing in range(DIRECTIONS):
                    for stride in (-1,1,3):
                        sprite=layered_sprite(coat,role,facing,stride,look=look)
                        base=layered_sprite(coat,role,facing,stride,look=bare)
                        self.assertNotEqual(pg.image.tostring(sprite,"RGBA"),pg.image.tostring(base,"RGBA"))
                        self.assertTrue(sprite.get_rect().inflate(-2,-2).contains(sprite.get_bounding_rect()),
                                        (hat,role,facing,stride))
            portrait=layered_portrait(0,coat,0,look=look)
            self.assertNotEqual(pg.image.tostring(portrait,"RGBA"),
                                pg.image.tostring(layered_portrait(0,coat,0,look=bare),"RGBA"))

if __name__=="__main__":
    unittest.main()
