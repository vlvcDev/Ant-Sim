"""The new cloud is a bounded, deterministic gameplay layer."""
import unittest

import pygame as pg

from reel_trapped_nest_art import BLAST_FRAMES, blast


class BattlefieldBlastTests(unittest.TestCase):
    def paint(self, age, visible=None, floor=None, center=(130,130)):
        s = pg.Surface((260,260))
        s.fill((21,31,43))
        blast(s,center,27,age,6,1106,visible=visible,floor=floor)
        return s

    def test_grows_a_wider_cap_over_a_narrower_stem(self):
        s = self.paint(25)
        base = (21,31,43)
        def width(y):
            return sum(s.get_at((x,y))[:3] != base for x in range(90,171))
        self.assertGreater(width(82), 44)
        self.assertGreater(width(82), 2*width(111))
        self.assertGreater(width(111), 8)
        self.assertGreater(width(108), 8)

    def test_no_blast_before_impact_or_after_expiry(self):
        whole = (21,31,43)
        blank = pg.Surface((260,260))
        blank.fill(whole)
        raw = pg.image.tobytes(blank,"RGB")
        for age in (-.5,BLAST_FRAMES,BLAST_FRAMES+1):
            self.assertEqual(pg.image.tobytes(self.paint(age),"RGB"),raw)
        self.assertNotEqual(pg.image.tobytes(self.paint(0),"RGB"),raw)
        self.assertNotEqual(pg.image.tobytes(self.paint(BLAST_FRAMES-3),"RGB"),raw)

    def test_revealed_blast_cloud_crosses_fog_without_revealing_terrain(self):
        # After debris and the ground front expire only the cloud is left.
        base = (21,31,43)
        full = self.paint(37)
        fog_edge = self.paint(37, visible=lambda x,y: x>=13)
        self.assertEqual(pg.image.tobytes(full,"RGB"),pg.image.tobytes(fog_edge,"RGB"))
        self.assertTrue(any(fog_edge.get_at((x,y))[:3] != base
                            for x in range(75,130) for y in range(55,115)))
        self.assertEqual(fog_edge.get_at((10,10))[:3],base)
        hidden = self.paint(37, visible=lambda x,y: x<13)
        self.assertEqual(pg.image.tobytes(hidden,"RGB"),
                         pg.image.tobytes(self.paint(-1),"RGB"))

    def test_early_ground_effects_still_respect_fog(self):
        base = (21,31,43)
        full = self.paint(1)
        masked = self.paint(1, visible=lambda x,y: x>=13)
        self.assertTrue(any(full.get_at((x,y))[:3] != base
                            for x in range(70,130) for y in range(95,155)))
        self.assertTrue(all(masked.get_at((x,y))[:3] == base
                            for x in range(70,130) for y in range(95,155)))

    def test_ground_front_has_its_own_wall_mask_and_effect_is_repeatable(self):
        for age in (0,5,13,25,39,51):
            self.assertEqual(pg.image.tobytes(self.paint(age),"RGB"),
                             pg.image.tobytes(self.paint(age),"RGB"))
        front = self.paint(10)
        no_floor = self.paint(10, floor=lambda x,y: False)
        self.assertNotEqual(pg.image.tobytes(front,"RGB"),pg.image.tobytes(no_floor,"RGB"))
        self.assertNotEqual(pg.image.tobytes(no_floor,"RGB"),
                            pg.image.tobytes(self.paint(-1),"RGB"))
