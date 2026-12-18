import unittest
from dataclasses import replace

import pygame as pg

from reel_cinematic import (FRAME_SIZE, INK, LENSES, LETTERBOX,
                            ShotLens, diffuse_stamp, frame_rect)


class CinematographyTests(unittest.TestCase):
    def test_every_camera_is_bounded_and_shake_only_lives_at_cues(self):
        bounds = pg.Rect((0,0),FRAME_SIZE)
        for kind,spec in LENSES.items():
            calm = replace(spec,moments=())
            shifts = []
            for tick in range(120):
                t=tick/30
                crop=frame_rect(spec,t)
                self.assertTrue(bounds.contains(crop),kind)
                unchanged=frame_rect(calm,t)
                shifts.append(max(abs(a-b) for a,b in zip(crop.center,unchanged.center)))
                if all(not at <= t < at+length for at,length,*_ in spec.moments):
                    self.assertEqual(crop,unchanged)
            self.assertGreater(max(shifts),0,kind)
            self.assertLessEqual(max(shifts),4,kind)

    def test_contact_diffusion_is_soft_and_never_unbounded(self):
        stamp=diffuse_stamp(31,15,(7,11,17,176))
        samples=[stamp.get_at((x,7)).a for x in (0,4,8,12,15)]
        self.assertEqual(samples[0],0)
        self.assertEqual(samples[-1],176)
        self.assertEqual(samples,sorted(set(samples)))

    def test_open_gate_preserves_subject_color_and_does_not_move_graphics(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        source=pg.Surface(FRAME_SIZE)
        target=pg.Surface(FRAME_SIZE)
        pigment=(80,135,190)
        source.fill(pigment)
        lens=ShotLens("hero")
        gold=(242,203,129)
        def overlay(surface):
            surface.set_at((60,83),gold)
        for t in (0.,2.45,3.18,3.9):
            lens.present(source,target,t,overlay=overlay)
            self.assertEqual(target.get_at((135,300))[:3],pigment)
            self.assertLess(target.get_at((8,28)).r,pigment[0])
            self.assertEqual(target.get_at((60,83))[:3],gold)
            self.assertEqual(target.get_at((0,LETTERBOX-1))[:3],INK)
            self.assertEqual(source.get_at((0,0))[:3],pigment)
