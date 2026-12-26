import unittest
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree
import pygame

from reel_portraits import PORTRAITS, PORTRAIT_DIR, ant_portrait, layered_portrait
from reel_ui import ReelUI


class PortraitTests(unittest.TestCase):
    def test_each_svg_has_six_named_legs_and_antennae(self):
        for name in PORTRAITS:
            with self.subTest(portrait=name):
                svg = ElementTree.parse(PORTRAIT_DIR / f"{name}.svg")
                ids = {node.get("id") for node in svg.iter()}
                self.assertTrue({
                    "left-front", "left-middle", "left-rear",
                    "right-front", "right-middle", "right-rear", "antennae",
                }.issubset(ids))

    def test_all_portraits_render_transparent_and_match_team_color(self):
        for i, name in enumerate(PORTRAITS):
            with self.subTest(portrait=name):
                color = 103, 181, 243
                image = ant_portrait(i, color)
                self.assertEqual(image.get_size(), (168, 175))
                self.assertEqual(image.get_at((0, 0)).a, 0)
                self.assertIn(bytes((*color, 255)), pygame.image.tobytes(image, "RGBA"))
                self.assertIs(ant_portrait(i, color), image)


    def test_layered_portraits_fit_the_panel_and_keep_team_color(self):
        color = (103,181,243)
        for i in range(4):
            images = [layered_portrait(i,color,pose) for pose in range(8)]
            for image in images:
                self.assertEqual(image.get_size(), (168,175))
                self.assertTrue(image.get_rect().inflate(-2,-2).contains(image.get_bounding_rect()))
                self.assertIn(bytes((*color,255)),pygame.image.tobytes(image,"RGBA"))
            self.assertNotEqual(pygame.image.tobytes(images[0],"RGBA"),
                                pygame.image.tobytes(images[2],"RGBA"))
            self.assertIs(images[0],layered_portrait(i,color,0))

    @patch("reel_ui.txt",lambda *args,**kwargs:None)
    def test_only_ore_siege_uses_the_layered_intro(self):
        teams = [SimpleNamespace(name="Ant",color=(100+i*30,180,220)) for i in range(4)]
        battle = SimpleNamespace(layout="war",ore_siege=True,teams=teams)
        target = pygame.Surface((540,960))
        ui = ReelUI()
        with patch("reel_ui.layered_portrait",wraps=layered_portrait) as rig, \
             patch("reel_ui.ant_portrait",wraps=ant_portrait) as svg:
            ui.opening(target,battle,3,frame=5)
            self.assertEqual([call.args[2] for call in rig.call_args_list],[1,3,5,7])
            svg.assert_not_called()
            battle.ore_siege=False
            rig.reset_mock()
            ui.opening(target,battle,3,frame=5)
            self.assertEqual(svg.call_count,4)
            rig.assert_not_called()


if __name__ == "__main__":
    unittest.main()
