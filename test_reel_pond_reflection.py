import unittest

import pygame

from reel_pond_reflection import draw_reflection


class PondReflectionTest(unittest.TestCase):
    def test_mirrors_compresses_tints_and_fades_without_mutating_source(self):
        sprite = pygame.Surface((10, 14), pygame.SRCALPHA)
        sprite.fill((210, 30, 10, 255), (2, 2, 6, 5))
        sprite.fill((20, 160, 220, 255), (2, 7, 6, 5))
        before = pygame.image.tobytes(sprite, "RGBA")
        target = pygame.Surface((30, 30), pygame.SRCALPHA)
        draw_reflection(target, sprite, 15, 10)
        self.assertEqual(target.get_bounding_rect(), pygame.Rect(13, 12, 5, 6))
        near = target.get_at((15, 12))
        far = target.get_at((15, 17))
        self.assertGreater(near.b, near.r)
        self.assertGreater(far.r, far.b)
        self.assertLess(near.a, 100)
        self.assertGreater(near.a, far.a)
        self.assertGreater(far.a, 0)
        self.assertEqual(before, pygame.image.tobytes(sprite, "RGBA"))

    def test_empty_sprite_draws_nothing(self):
        sprite = pygame.Surface((10, 10), pygame.SRCALPHA)
        target = pygame.Surface((20, 20), pygame.SRCALPHA)
        draw_reflection(target, sprite, 10, 10)
        self.assertEqual(target.get_bounding_rect().width, 0)
