import unittest
from xml.etree import ElementTree
import pygame

from reel_portraits import PORTRAITS, PORTRAIT_DIR, ant_portrait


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


if __name__ == "__main__":
    unittest.main()
