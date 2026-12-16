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

    def test_chamber_skylight_matches_target_and_respects_live_terrain(self):
        from reel_art import CELL, PALETTES
        from reel_light_shafts import SKYLIGHT_SPILL
        race = OreSiege(47,cave_layout="grand-caverns")
        palette = PALETTES["moss"]
        control = Art(race,47,palette,discovery_fog=True)
        art = Art(race,47,palette,discovery_fog=True,cave_skylight=True)
        light = art.light_shafts
        self.assertTrue(light.skylight)
        self.assertEqual(len(light.casts),1)
        cast = light.casts[0]
        area = cast.floor_area(race.cave,SKYLIGHT_SPILL)
        self.assertAlmostEqual(area/(len(race.cave)*len(race.cave[0])),.15,delta=.01)
        self.assertLess(cast.floor_area(race.cave,34),.45*area)
        for _ in range(120):
            race.step()
        base,beam = pg.Surface(SIZE),pg.Surface(SIZE)
        control.cave(base,race)
        art.cave(beam,race)
        delta = np.any(pg.surfarray.array3d(base.subsurface(FIELD)) !=
                       pg.surfarray.array3d(beam.subsurface(FIELD)),axis=2)
        self.assertGreater(np.count_nonzero(delta),1000)
        for i,j in np.argwhere(delta.reshape(FIELD.width//CELL,CELL,FIELD.height//CELL,CELL)
                                           .any(axis=(1,3))):
            self.assertFalse(race.cave[j][i])
            self.assertTrue(art.discovery_fog.tile_visible(i,j))
        peak = np.unravel_index(cast.floor.max(axis=2).argmax(),cast.floor.shape[:2])
        x,y = tuple(a+b for a,b in zip(cast.origin,peak))
        self.assertGreater(cast.floor[peak].max(),34)
        race.cave[y//CELL][x//CELL] = 1
        beam.fill((0,0,0))
        light.draw(beam,race.cave)
        self.assertEqual(beam.get_at((x,y))[:3],(0,0,0))

    def test_skylight_adds_light_on_top_of_world_layers(self):
        from reel_art import PALETTES
        race = OreSiege(47,cave_layout="grand-caverns")
        palette = PALETTES["moss"]
        control = Art(race,47,palette,discovery_fog=True)
        art = Art(race,47,palette,discovery_fog=True,cave_skylight=True)
        for _ in range(450):
            race.step()
        base, actual, light = (pg.Surface(SIZE) for _ in range(3))
        control.cave(base,race)
        art.cave(actual,race)
        fog = art.discovery_fog
        art.light_shafts.draw(light,race.cave,fog.tile_visible,fog=fog,tick=race.tick)
        # The actual match includes ore, forts and wide-shot ants. Lighting
        # must match additive composition over the finished scene, not under it.
        before = pg.surfarray.array3d(base)
        added = pg.surfarray.array3d(light)
        np.testing.assert_array_equal(pg.surfarray.array3d(actual),
                                      np.minimum(before.astype(np.uint16)+added,255))

    def test_skylight_respects_partial_fog_and_refreshes_after_reveal(self):
        from types import SimpleNamespace
        cave = [[0]*16 for _ in range(16)]
        cast = _Cast(Shaft(5.5,2.985,.40,11.,.95,2.4,1.),
                     cave,10,WALL_LIGHT["moss"],sky=True)
        canvas = pg.Surface((160,160))
        mask = pg.Surface(canvas.get_size(),pg.SRCALPHA)
        fog = SimpleNamespace(mask=mask,mask_revision=0)
        cast.draw(canvas,cave,None)
        full = canvas.get_at((74,76))[:3]
        self.assertGreater(max(full),20)
        for revision, opacity in enumerate((255,128,0),1):
            mask.fill((0,0,0,opacity))
            fog.mask_revision = revision
            canvas.fill((0,0,0))
            cast.draw(canvas,cave,None,fog=fog)
            self.assertEqual(canvas.get_at((74,76))[:3],
                             tuple((c*(255-opacity)+127)//255 for c in full))

    def test_skylight_dust_drifts_reproducibly_inside_visible_light(self):
        from reel_art import PALETTES
        race = OreSiege(47,cave_layout="grand-caverns")
        art = Art(race,47,PALETTES["moss"],cave_skylight=True)
        light = art.light_shafts
        self.assertTrue(light.skylight)
        self.assertGreaterEqual(len(light.dust.motes),20)

        def frame(tick, visible=None):
            canvas = pg.Surface(FIELD.size)
            light.draw(canvas,race.cave,visible,tick=tick)
            return pg.surfarray.array3d(canvas)

        bare = frame(None)
        first = frame(450)
        self.assertTrue(np.array_equal(first,frame(450)))
        self.assertFalse(np.array_equal(first,frame(480)))
        motes = np.any(first != bare,axis=2)
        self.assertGreater(motes.sum(),8)
        self.assertFalse(np.any(motes & ~np.any(bare,axis=2)))
        self.assertFalse(np.any(frame(450,lambda x,y:False)))

    def test_dust_highlights_stay_in_rgb_range_even_in_the_brightest_beam(self):
        from types import SimpleNamespace
        from reel_light_shafts import _SkylightDust

        dust = _SkylightDust.__new__(_SkylightDust)
        dust.cell = 1
        dust.motes = [(4,4,0.,1.,.25,.25,False)]
        illumination = pg.Surface((8,8))
        illumination.fill((255,255,255))
        cast = SimpleNamespace(surface=illumination,origin=(0,0),size=(8,8))
        canvas = pg.Surface((8,8))
        dust.draw(canvas,cast,0)
        self.assertEqual(canvas.get_at((4,4))[:3],(140,140,115))

    def test_tight_anthill_falls_back_to_broad_beams(self):
        race = OreSiege(17,cave_layout="anthill")
        art = Art(race,17,cave_skylight=True)
        self.assertFalse(art.light_shafts.skylight)
        self.assertIsNone(art.light_shafts.dust)
        self.assertTrue(art.light_shafts.casts)
        self.assertTrue(all(cast.floor_area(race.cave)<90 for cast in art.light_shafts.casts))

    def test_ceiling_shaft_fades_in_away_from_the_wall(self):
        from reel_art import CELL, PALETTES
        from reel_light_shafts import SKYLIGHT_SPILL
        race = OreSiege(47,cave_layout="grand-caverns")
        old = Art(race,47,PALETTES["moss"],cave_skylight=True).light_shafts
        light = Art(race,47,PALETTES["moss"],ceiling_skylight=True).light_shafts
        self.assertTrue(light.ceiling)
        self.assertIsNotNone(light.dust)
        shaft = light.shafts[0]
        self.assertGreaterEqual(shaft.y-old.shafts[0].y,5)
        self.assertTrue(all(not race.cave[int(shaft.y)+dy][int(shaft.x)+dx]
                            for dx in range(-3,4) for dy in range(-3,4)))
        canvas = pg.Surface(FIELD.size)
        light.draw(canvas,race.cave)
        def amount(depth):
            return max(canvas.get_at((round((shaft.x+shaft.slope*depth)*CELL),
                                      round((shaft.y+depth)*CELL)))[:3])
        self.assertEqual(amount(-2),0)
        self.assertLess(amount(1),10)
        self.assertGreater(amount(8),40)
        self.assertGreater(light.casts[0].floor_area(race.cave,SKYLIGHT_SPILL),400)
        canvas.fill((0,0,0))
        light.draw(canvas,race.cave,lambda x,y:False,tick=450)
        self.assertFalse(np.any(pg.surfarray.array3d(canvas)))

    def test_ceiling_beam_is_dimmer_and_bounces_once_off_solid_rock(self):
        from reel_art import CELL
        race = OreSiege(47,cave_layout="grand-caverns")
        light = Art(race,47,ceiling_skylight=True,shaft_temperature="neutral").light_shafts
        self.assertTrue(light.ceiling)
        cast = light.casts[0]
        bright = _Cast(light.shafts[0],race.cave,CELL,Art(race,47).wall_tint,
                       sky=True,ceiling=True)
        bright._update_floor(race.cave)
        self.assertAlmostEqual(int(cast.floor.max())/int(bright.floor.max()),.70,delta=.01)
        bounce = light.bounce
        self.assertIsNotNone(bounce)
        a,b = bounce.floor_cell
        x,y = bounce.wall
        self.assertEqual(abs(a-x)+abs(b-y),1)
        self.assertEqual(race.cave[y][x],1)
        canvas = pg.Surface(FIELD.size)
        bounce.draw(canvas,race.cave,None)
        pixels = pg.surfarray.array3d(canvas)
        self.assertGreater(pixels.max(),8)
        self.assertLess(pixels.max(),cast.floor.max()*.38)
        for px,py in np.argwhere(np.any(pixels,axis=2)):
            self.assertFalse(race.cave[py//CELL][px//CELL])
        canvas.fill((0,0,0))
        bounce.draw(canvas,race.cave,lambda px,py: (px,py)!=(a,b))
        self.assertFalse(np.any(pg.surfarray.array3d(canvas)))
        race.cave[y][x]=0
        bounce.draw(canvas,race.cave,None)
        self.assertFalse(np.any(pg.surfarray.array3d(canvas)))

    def test_ceiling_shape_rolls_are_repeatable_and_palette_independent(self):
        from math import atan, degrees
        from reel_art import CELL
        from reel_light_shafts import LightShafts, choose_ceiling_skylight
        shapes = []
        for seed in (47, 311, 304, 153):
            race = OreSiege(seed,cave_layout="grand-caverns")
            homes = tuple(f.center for f in race.forts if f.home)
            shaft = choose_ceiling_skylight(race.cave,seed,homes)
            self.assertIsNotNone(shaft)
            self.assertEqual(shaft,choose_ceiling_skylight(race.cave,seed,homes))
            colors = ((255,132,81),(129,194,241))
            self.assertTrue(all(LightShafts(race.cave,seed,CELL,tint,homes,ceiling=True)
                                .shafts[0]==shaft for tint in colors))
            shapes.append((shaft.reach,degrees(atan(shaft.slope))))
        reaches,angles = zip(*shapes)
        self.assertTrue(all(30 <= length <= 62 for length in reaches))
        self.assertGreater(max(reaches)-min(reaches),20)
        self.assertLess(min(angles),-25)
        self.assertGreater(max(angles),10)

    def test_seeded_rotation_and_shot_geometry(self):
        from collections import Counter
        from math import hypot
        from reel_light_shafts import skylight_count
        from reel_art import CELL
        rolls = Counter(skylight_count(seed) for seed in range(1200))
        self.assertEqual(set(rolls),{0,1,2})
        self.assertTrue(all(340 <= n <= 460 for n in rolls.values()))
        for seed,layout in ((47,"grand-caverns"),(17,"anthill"),(1952,"classic"),
                            (79,"broken-ring"),(311,"cavern-chain"),(14,"fault-lines")):
            with self.subTest(layout=layout):
                race = OreSiege(seed,cave_layout=layout)
                self.assertIsNone(Art(race,seed,shaft_count=0).light_shafts)
                lone = Art(race,seed,shaft_count=1).light_shafts
                pair = Art(race,seed,shaft_count=2).light_shafts
                self.assertEqual(len(lone.shafts),1)
                self.assertEqual(len(pair.shafts),2)
                self.assertTrue(pair.ceiling)
                self.assertEqual(len(pair._dust_layers),2)
                a,b = pair.shafts
                self.assertGreaterEqual(hypot(a.x-b.x,a.y-b.y),19)
                for shaft in pair.shafts:
                    self.assertTrue(10 <= shaft.reach <= 16)
                    self.assertLess(shaft.spill,7.)
                if layout=="grand-caverns":
                    self.assertGreaterEqual(lone.shafts[0].reach,30)
                canvas = pg.Surface(FIELD.size)
                pair.draw(canvas,race.cave,lambda x,y:False,tick=1200)
                self.assertFalse(np.any(pg.surfarray.array3d(canvas)))
                pair.draw(canvas,race.cave,tick=1200)
                pixels = pg.surfarray.array3d(canvas)
                for shaft in pair.shafts:
                    x,y=int(shaft.x*CELL),int((shaft.y+4)*CELL)
                    self.assertGreater(pixels[x-20:x+20,y-20:y+20,:].max(),12)

    def test_temperature_is_seeded_and_does_not_move_light(self):
        from reel_light_shafts import SKYLIGHT_TEMPERATURES, _LUMA, skylight_temperature
        race = OreSiege(47,cave_layout="grand-caverns")
        self.assertEqual({skylight_temperature(seed) for seed in range(100)},
                         set(SKYLIGHT_TEMPERATURES))
        auto = Art(race,47,shaft_count=1).light_shafts
        self.assertEqual(auto.temperature,skylight_temperature(47))
        profiles = [Art(race,47,shaft_count=1,shaft_temperature=t).light_shafts
                    for t in SKYLIGHT_TEMPERATURES]
        warm,neutral,cool = profiles
        for light in profiles:
            self.assertEqual(light.shafts,neutral.shafts)
            self.assertEqual(light.bounce.wall,neutral.bounce.wall)
            self.assertEqual(light.bounce.floor_cell,neutral.bounce.floor_cell)
            canvas = pg.Surface(FIELD.size)
            light.draw(canvas,race.cave,lambda x,y:False,tick=450)
            self.assertFalse(np.any(pg.surfarray.array3d(canvas)))
        level = neutral.casts[0].rgb @ _LUMA
        bright = level > 20
        for light in warm,cool:
            pixels = light.casts[0].rgb
            np.testing.assert_allclose((pixels @ _LUMA)[bright],level[bright],atol=.6)
        self.assertGreater(warm.casts[0].rgb[bright,0].mean(),warm.casts[0].rgb[bright,2].mean())
        self.assertGreater(cool.casts[0].rgb[bright,2].mean(),cool.casts[0].rgb[bright,0].mean())

    def test_ceiling_requires_an_open_chamber(self):
        race = OreSiege(17,cave_layout="anthill")
        light = Art(race,17,ceiling_skylight=True).light_shafts
        self.assertFalse(light.ceiling)
        self.assertFalse(light.skylight)
        self.assertIsNone(light.dust)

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
