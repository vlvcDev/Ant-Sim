import random
from types import SimpleNamespace
import unittest

import numpy as np
import pygame as pg

from reel_atmosphere import (GLINT_FRAMES, GLINT_INTERVAL, GLINT_START, Mote,
                             WALL_LIGHT, active_glint, draw_dust, dust_sites,
                             glint_order, wall_light_strength)
from reel_hybrid import OreSiege
from reel_ore import MINERALS, draw_site
from reel_palette import PALETTES


class AtmosphereTests(unittest.TestCase):
    def test_seeded_dust_and_glints_do_not_advance_simulation_rng(self):
        match = OreSiege(47)
        python_rng, match_rng = random.getstate(), match.rng.getstate()
        cave = [row[:] for row in match.cave]
        dust = dust_sites(match, 47)
        self.assertGreater(len(dust), 10)
        self.assertTrue(all(not cave[m.y][m.x] for m in dust))
        self.assertEqual(dust, dust_sites(match, 47))
        order = glint_order(47, match.food)
        self.assertEqual(set(order), {vein["position"] for vein in match.food})
        self.assertEqual(python_rng, random.getstate())
        self.assertEqual(match_rng, match.rng.getstate())
        self.assertEqual(cave, match.cave)

    def test_dust_is_one_pixel_and_masks_trails_ants_and_new_rubble(self):
        race = SimpleNamespace(cave=[[0]*8 for _ in range(10)], ants=[], tick=25)
        mote = Mote(3, 6, 0, 170, 80, 1)
        trails = np.zeros((8,10,3), dtype=np.uint8)
        s = pg.Surface((80,100))
        draw_dust(s,race,trails,(mote,),10,(160,160,160))
        self.assertEqual((pg.surfarray.array3d(s).max(axis=2)>0).sum(), 1)
        for obstacle in ("trail", "ant", "wall"):
            s.fill((0,0,0))
            race.cave[6][3] = int(obstacle == "wall")
            race.ants = [SimpleNamespace(x=4.2,y=6.1)] if obstacle == "ant" else []
            trails[3,6] = 100 if obstacle == "trail" else 0
            draw_dust(s,race,trails,(mote,),10,(160,160,160))
            self.assertFalse(pg.surfarray.array3d(s).any())

    def test_one_live_facet_blinks_at_a_time_and_empty_sites_stay_dark(self):
        order = ((3,4),(4,9))
        self.assertEqual(active_glint(order, GLINT_START), ((3,4),0))
        self.assertEqual(active_glint(order, GLINT_START+GLINT_FRAMES), (None,0))
        self.assertEqual(active_glint(order, GLINT_START+GLINT_INTERVAL), ((4,9),0))
        s = pg.Surface((64,64))
        for i in range(len(MINERALS)):
            for variant in (0,1):
                vein = {"size": 1, "value": 1, "initial": 24}
                s.fill((0,0,0))
                draw_site(s,vein,(32,32),10,(i,variant))
                normal = pg.surfarray.array3d(s)
                s.fill((0,0,0))
                draw_site(s,vein,(32,32),10,(i,variant),glint_age=6)
                lit = pg.surfarray.array3d(s)
                changed = (lit != normal).any(axis=2)
                self.assertGreaterEqual(changed.sum(),18)
                self.assertLessEqual(changed.sum(),64)
                x,y = np.where(changed)
                self.assertLessEqual(x.max()-x.min()+1,9)
                self.assertLessEqual(y.max()-y.min()+1,12)
                self.assertGreaterEqual(lit[changed].min(axis=1).max(), 240)
                s.fill((0,0,0))
                draw_site(s,dict(vein,value=0),(32,32),10,(i,variant),glint_age=6)
                self.assertFalse(pg.surfarray.array3d(s).any())

    def test_wall_tints_cover_every_theme_and_are_localized(self):
        self.assertEqual(set(WALL_LIGHT), set(PALETTES))
        self.assertGreater(WALL_LIGHT["glacier"][2], WALL_LIGHT["glacier"][0])
        self.assertGreater(WALL_LIGHT["ember"][0], WALL_LIGHT["ember"][2])
        strengths = [wall_light_strength(47,x,y) for x in range(54) for y in range(23,94)]
        self.assertGreater(max(strengths),.6)
        self.assertGreater(strengths.count(0),len(strengths)//5)


if __name__ == "__main__":
    unittest.main()
