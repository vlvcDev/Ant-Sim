"""The cutaway winds up five readable silhouettes without moving planted feet."""

from itertools import combinations
import unittest
from unittest.mock import patch

import pygame as pg

from reel_acid_cutaway import AcidVolleyCutaway, H, W
from reel_ant_gen import ant_look
from reel_bullet_cutaway import _rig
from reel_palette import select_palette


class AcidPoseTests(unittest.TestCase):
    def test_five_independent_silhouettes_and_lifted_jaws(self):
        pg.init()
        pg.display.set_mode((1,1))
        try:
            palette = select_palette(12180146,"auto")
            coat = (161,232,101)
            for name in ("Pickle", "Crumb Mic Muted", "Hank", "Zonk"):
                look = ant_look(name)
                cutaway = AcidVolleyCutaway(palette,coat,look=look)
                for time in (1.72,2.05,2.40,2.70):
                    silhouettes = []
                    def inspect(surface, look, tint, at, size, angle, **pose):
                        sprite = pg.Surface((W,H),pg.SRCALPHA)
                        jaw = _rig(sprite,look,tint,at,size,angle,**pose)
                        silhouettes.append(pg.mask.from_surface(sprite))
                        return jaw
                    with patch("reel_acid_cutaway._rig",side_effect=inspect):
                        cutaway._wide(time)
                    self.assertEqual(len(silhouettes),5)
                    for a,b in combinations(silhouettes,2):
                        for offset in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
                            self.assertIsNone(a.overlap(b,offset),(name,time,offset))
                surface = pg.Surface((W,H),pg.SRCALPHA)
                args = (surface,look,coat,(133,266),3.12,.24)
                neutral = _rig(*args,t=2.65,jaw=.82)
                loaded = _rig(*args,t=2.65,jaw=.82,action=-.72,look_up=1.08)
                self.assertLess(loaded[0],neutral[0]-8)  # body compresses rearward
                self.assertLess(loaded[1],neutral[1]-8)  # jaw visibly tips upward
        finally:
            pg.quit()


if __name__ == "__main__":
    unittest.main()
