import unittest
from unittest.mock import Mock, patch

import pygame as pg

from reel_ant_sprites import (HERO_GOLD, INK, blend, draw_hero_ant, hero_legs, hero_orient, hero_sprite,
                              orient, segmented_sprite, thorax_legs)
from reel_art import Art, CELL, FIELD, ORE_LIGHT, SIZE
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

    def test_hero_plants_and_recoils_only_on_the_impact_pose(self):
        sprite = pg.Surface((1,1))
        target = Mock()
        hero = self.match.ants[0]
        hero.angle = 0
        with patch("reel_ant_sprites.hero_sprite", return_value=sprite):
            draw_hero_ant(target, 100, 100, hero, 100)
            rest = target.blit.call_args.args[1]
            draw_hero_ant(target, 100, 100, hero, 100, strike=100)
            self.assertEqual(target.blit.call_args.args[1], (rest[0]-4, rest[1]))
            draw_hero_ant(target, 100, 100, hero, 110, strike=100)
            self.assertEqual(target.blit.call_args.args[1], rest)
        self.assertEqual(hero.angle, 0)

    def test_uses_originals_before_and_after_zoom_and_on_result_screen(self):
        shot = Closeup("last-stand", 100, self.match.centers[0], 135, 2.15, 1)
        for tick in (99, 100, 234, 235):
            self.match.tick = tick
            self.assertEqual(self.renders_segmented(closeup=shot), [])
        self.match.tick = shot.tick + RAMP_IN
        self.assertEqual(self.renders_segmented(closeup=shot), self.match.ants)
        self.assertEqual(self.renders_segmented(closeup=shot, show_deliveries=False), [])

    def test_hero_switches_from_diamond_to_ant_and_back_with_other_ants(self):
        self.match.cave_in = CaveIn(((24, 51), (25, 51)), 100)
        shot = Closeup("cave-in", 100, (25, 51.5), 120, 2.7, 3, payoff=120)
        hero = self.match.ants[0]
        hero.hero_until = 200
        with patch("reel_art.draw_hero_ant") as draw:
            x, y = FIELD.x + int(hero.x*CELL), FIELD.y + int(hero.y*CELL)
            self.match.tick = 99
            self.assertEqual(self.renders_segmented(closeup=shot), [])
            self.assertEqual(self.canvas.get_at((x+9, y))[:3], ORE_LIGHT)
            self.match.tick = 100
            self.assertEqual(self.renders_segmented(closeup=shot), [])
            self.match.tick = 117
            self.assertEqual(self.renders_segmented(closeup=shot), self.match.ants[1:])
            self.assertEqual(self.renders_segmented(closeup=shot, show_deliveries=False), [])
            self.assertEqual(self.canvas.get_at((x+9, y))[:3], ORE_LIGHT)
            hero.hero_until = 0
            self.assertEqual(self.renders_segmented(closeup=shot), self.match.ants)
        self.assertEqual([call.args[3:] for call in draw.call_args_list],
                         [(hero, 117)])

    def test_damage_does_not_draw_hp_bars_for_regular_ants(self):
        for match in (self.match, War(47)):
            with self.subTest(mode=type(match).__name__):
                art = Art(match, 47)
                match.tick = 100
                art.cave(self.canvas, match)
                before = pg.image.tobytes(self.canvas, "RGB")
                ant = match.ants[0]
                ant.hp = 1
                ant.hit_at = match.tick
                art.cave(self.canvas, match)
                self.assertEqual(pg.image.tobytes(self.canvas, "RGB"), before)

    def test_the_hero_hp_bar_still_shows_partial_health(self):
        hero = self.match.ants[0]
        self.match.tick = 100
        hero.hero_until = 200
        hero.max_hp = 24
        hero.hp = 12
        self.art.cave(self.canvas, self.match)
        x, y = FIELD.x + int(hero.x*CELL), FIELD.y + int(hero.y*CELL)
        self.assertEqual(self.canvas.get_at((x-5, y-15))[:3], ORE_LIGHT)
        self.assertNotEqual(self.canvas.get_at((x+5, y-15))[:3], ORE_LIGHT)

    def test_hero_has_six_independent_feet_in_all_sixteen_poses(self):
        color = (97, 207, 228)
        tint = blend(color, HERO_GOLD, .32)
        for facing in range(8):
            for stride in (0, 1):
                tile = hero_sprite(color, facing, stride)
                feet = {hero_orient(facing, *foot) for _, _, foot in hero_legs(stride)}
                self.assertEqual(len(feet), 6)
                self.assertTrue(all(tile.get_at(pos)[:3] == tint for pos in feet))
            self.assertNotEqual(pg.image.tobytes(hero_sprite(color, facing, 0), "RGBA"),
                                pg.image.tobytes(hero_sprite(color, facing, 1), "RGBA"))

    def test_six_separate_legs_attach_to_the_thorax_in_both_strides(self):
        color = (180, 240, 104)
        tint = blend(INK, color, .83)
        poses = [list(thorax_legs(stride)) for stride in (0, 1)]
        for pose in poses:
            self.assertEqual(len(pose), 6)
            for side in (-1, 1):
                self.assertEqual([root for root, _, _ in pose if root[1] == 2*side],
                                 [(-2, 2*side), (0, 2*side), (2, 2*side)])
        self.assertEqual([b[-1][0]-a[-1][0] for a,b in zip(*poses)],
                         [2, -2, 2, -2, 2, -2])
        for facing in range(8):
            for stride, pose in enumerate(poses):
                toes = {orient(facing, *foot) for _, _, foot in pose}
                self.assertEqual(len(toes), 6)
                for warrior in (False, True):
                    tile = segmented_sprite(color, warrior, facing, stride)
                    self.assertTrue(all(tile.get_at(point)[:3] == tint for point in toes))

    def test_ant_war_does_not_switch_sprites(self):
        war = War(47)
        war.tick = 100 + RAMP_IN
        shot = Closeup("last-stand", 100, war.centers[0], 135, 2.15, 1)
        self.assertEqual(self.renders_segmented(match=war, art=Art(war,47), closeup=shot), [])


if __name__ == "__main__":
    unittest.main()
