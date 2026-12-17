import unittest

import pygame as pg

from reel_comic_caption import CAPTIONS, HOLD, draw_interjection
from reel_cutscene import FRAMES
from reel_timing import FPS


class ComicCutawayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.font.init()

    def test_each_caption_fits_and_clears_before_cutting_back(self):
        frame = pg.Surface((540,960), pg.SRCALPHA)
        for kind, (_, start, *_) in CAPTIONS.items():
            with self.subTest(kind=kind):
                self.assertLess(start+HOLD, FRAMES/FPS)
                for f in (int(start*FPS)-1, FRAMES-1):
                    frame.fill((0,0,0,0))
                    draw_interjection(frame, kind, f)
                    self.assertFalse(frame.get_bounding_rect())
                draw_interjection(frame, kind, round((start+.30)*FPS))
                box = frame.get_bounding_rect()
                self.assertGreater(box.width,200)
                self.assertTrue(pg.Rect(34,630,472,220).contains(box))

    def test_all_story_beats_are_labeled(self):
        self.assertEqual(set(CAPTIONS),
                         {"trapped-nest","flash-flood","cave-in","hero-rises","last-stand"})
        self.assertEqual(CAPTIONS["trapped-nest"][0], "IT'S A TRAP!")
