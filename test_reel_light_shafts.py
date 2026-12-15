import unittest
from unittest.mock import patch

import numpy as np
import pygame as pg

from reel_art import Art, FIELD, SIZE
from reel_atmosphere import WALL_LIGHT
from reel_hybrid import OreSiege
from reel_light_shafts import Shaft, _Cast, choose_shafts
from reel_war import War


class LightShaftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.font.init()
        if pg.display.get_surface() is None:
            with patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy"}):
                pg.display.init()
                pg.display.set_mode((1, 1))
            cls.addClassCleanup(pg.display.quit)

    def test_seeded_placement_uses_distinct_rock_lips(self):
        race = OreSiege(47, cave_layout="grand-caverns")
        homes = tuple(f.center for f in race.forts if f.home)
        first = choose_shafts(race.cave, 47, homes)
        self.assertTrue(1 <= len(first) <= 3)
        self.assertEqual(first, choose_shafts(race.cave, 47, homes))
        self.assertNotEqual(first, choose_shafts(race.cave, 48, homes))
        for i, light in enumerate(first):
            x,y = int(light.x),int(light.y)+1
            self.assertTrue(race.cave[y-1][x])
            self.assertFalse(race.cave[y][x])
            for other in first[i+1:]:
                self.assertGreaterEqual((light.x-other.x)**2+(light.y-other.y)**2,14**2)

    def test_broad_preview_lights_about_50_floor_tiles_without_removing_fog(self):
        from reel_art import CELL
        from reel_light_shafts import LightShafts
        for seed, layout in ((47,"grand-caverns"),(12143012,"fault-lines"),(17,"anthill")):
            with self.subTest(layout=layout):
                race = OreSiege(seed,cave_layout=layout)
                homes = tuple(f.center for f in race.forts if f.home)
                args = race.cave,seed,CELL,WALL_LIGHT["moss"],homes
                narrow = LightShafts(*args)
                broad = LightShafts(*args,broad=True)
                self.assertTrue(1 <= len(broad.shafts) <= 2)
                self.assertEqual(broad.shafts,LightShafts(*args,broad=True).shafts)
                old_areas = [cast.floor_area(race.cave) for cast in narrow.casts]
                areas = [cast.floor_area(race.cave) for cast in broad.casts]
                self.assertTrue(all(40 <= area <= 62 for area in areas), areas)
                self.assertGreater(min(areas),2*max(old_areas))
                canvas = pg.Surface(FIELD.size)
                broad.draw(canvas,race.cave,lambda x,y:False)
                self.assertFalse(np.any(pg.surfarray.array3d(canvas)))
                broad.draw(canvas,race.cave)
                changed = np.any(pg.surfarray.array3d(canvas),axis=2)
                self.assertTrue(np.any(changed))
                for x,y in np.argwhere(changed):
                    self.assertEqual(race.cave[y//CELL][x//CELL],0)

    def test_penumbra_fades_softly_and_respects_fog_and_current_walls(self):
        cave = [[0]*16 for _ in range(16)]
        cave[2][5] = 1
        cast = _Cast(Shaft(5.5, 2.985, .40, 11., .95, 2.4, 1.),
                     cave, 10, WALL_LIGHT["moss"])
        canvas = pg.Surface((160,160))
        cast.draw(canvas,cave,None)
        # Centerline, feather, outside at the same depth.
        c,e,o = (canvas.get_at((x,76)).g for x in (74,86,103))
        self.assertGreater(c,e)
        self.assertGreater(e,o)
        self.assertEqual(o,0)
        canvas.fill((0,0,0))
        cast.draw(canvas,cave,lambda x,y: y <= 6)
        self.assertEqual(canvas.get_at((74,76)).g,0)
        self.assertGreater(canvas.get_at((67,62)).g,0)
        canvas.fill((0,0,0))
        cave[7][:] = [1]*16
        cast.draw(canvas,cave,None)
        self.assertEqual(canvas.get_at((74,76)).g,0)
        self.assertEqual(canvas.get_at((79,93)).g,0)
        self.assertGreater(canvas.get_at((67,62)).g,0)

    def test_real_frames_change_only_visible_floor_and_keep_ants_intact(self):
        race = OreSiege(47, cave_layout="grand-caverns")
        base = Art(race,47,discovery_fog=True)
        shafts = Art(race,47,discovery_fog=True,light_shafts=True)
        for _ in range(50):
            race.step()
        a,b = pg.Surface(SIZE),pg.Surface(SIZE)
        base.cave(a,race)
        shafts.cave(b,race)
        diff = np.any(pg.surfarray.array3d(a.subsurface(FIELD)) !=
                      pg.surfarray.array3d(b.subsurface(FIELD)), axis=-1)
        self.assertGreater(np.count_nonzero(diff),500)
        for x,y in np.argwhere(diff):
            tx,ty = x//shafts.light_shafts.casts[0].cell,y//shafts.light_shafts.casts[0].cell
            self.assertTrue(shafts.discovery_fog.tile_visible(tx,ty))
            self.assertFalse(race.cave[ty][tx])
        for ant in race.ants:
            point = (int(ant.x*shafts.light_shafts.casts[0].cell),
                     int(ant.y*shafts.light_shafts.casts[0].cell))
            self.assertEqual(a.get_at(point),b.get_at(point))
        self.assertIsNone(Art(War(47),47,light_shafts=True).light_shafts)
