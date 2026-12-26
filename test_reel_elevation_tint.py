"""Floor-only, palette-relative elevation color grade."""
import unittest
import numpy as np
import pygame as pg

from reel_art import Art,CELL
from reel_cave_elevation import floor_elevation_levels,tint_elevation
from reel_hybrid import OreSiege
from reel_war_map import WarMap
from reel_palette import PALETTES


class ElevationTintTests(unittest.TestCase):
    def test_grade_is_continuous_bounded_and_keeps_neutral(self):
        rgb=(84,62,51)
        lo=tint_elevation(rgb,-1)
        hi=tint_elevation(rgb,1)
        self.assertEqual(tint_elevation(rgb,0),rgb)
        self.assertLess(sum(lo),sum(rgb))
        self.assertGreater(sum(hi),sum(rgb))
        self.assertGreaterEqual(max(abs(a-b) for a,b in zip(rgb,lo)),24)
        self.assertLessEqual(max(abs(a-b) for a,b in zip(rgb,lo)),30)
        self.assertGreaterEqual(max(abs(a-b) for a,b in zip(rgb,hi)),22)
        self.assertLessEqual(max(abs(a-b) for a,b in zip(rgb,hi)),30)
        self.assertGreater(lo[2]-rgb[2],lo[0]-rgb[0])

    def test_actual_art_tints_floor_but_leaves_all_walls_identical(self):
        pg.init()
        pg.display.set_mode((1,1))
        race=OreSiege(1952,hero_event=False,cave_in_event=False)
        for name in ("ember","glacier"):
            a=Art(race,1952,PALETTES[name],elevation_tint=False)
            b=Art(race,1952,PALETTES[name],elevation_tint=True)
            raw=pg.surfarray.array3d(a.terrain)
            tinted=pg.surfarray.array3d(b.terrain)
            cave=np.asarray(race.cave,bool).T
            wall=np.repeat(np.repeat(cave,CELL,axis=0),CELL,axis=1)
            np.testing.assert_array_equal(raw[wall],tinted[wall])
            delta=tinted[~wall].astype(int)-raw[~wall].astype(int)
            self.assertGreater(float(np.mean(np.abs(delta))),2.)
            self.assertLess(float(np.mean(np.abs(delta))),12.)
        pg.quit()

    def test_lazy_bed_stays_identical_if_rock_changes_before_first_read(self):
        early=WarMap(1952)
        later=WarMap(1952)
        bed=early.floor_elevation.copy()
        x,y=next((x,y) for y,row in enumerate(later.tiles) for x,tile in enumerate(row) if not tile)
        later.close_tunnel(((x,y),))
        np.testing.assert_array_equal(bed,later.floor_elevation)


if __name__=="__main__":unittest.main()
