from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame as pg

from reel_palette import PALETTES
from render_reel import render
from reel_pool import (MAX_RIPPLES, POOL_TILE_TARGET, MineralPool, PoolSite,
                       _traffic_interest, basin_cells, choose_pool, choose_random_pools, dry_bank,
                       expand_basin, roll_pool_sizes, wide_pool)


class PoolTests(unittest.TestCase):
    def test_traffic_box_sums_match_direct_counts_at_both_edges(self):
        cave = [[0]*12 for _ in range(21)]
        traffic = {(-2, -2): 64, (0, 0): 4, (11, 20): 9, (13, 22): 7,
                   (2, 16): 2, (7, 11): 33, (99, 20): 71}
        actual = _traffic_interest(cave, traffic)
        for y, row in enumerate(actual):
            for x, value in enumerate(row):
                self.assertEqual(value, sum(traffic.get((x+dx,y+dy), 0)
                                            for dx in range(-2, 3) for dy in range(-2, 3)))

    def test_default_renderer_rolls_pools_only_for_ore_siege_and_can_skip_or_override(self):
        sample = PoolSite(4, 20, 3, 3)
        for mode, options, rolls, size in (
            ("ore-siege", {}, True, None),
            ("ore-siege", {"shallow_pool": False}, False, None),
            ("ore-siege", {"pool_tiles": 250}, True, 250),
            ("war", {}, False, None),
            ("ore", {}, False, None),
        ):
            with self.subTest(mode=mode, options=options), TemporaryDirectory() as temp:
                def preplay(_seed, *, pool_sites, pool_tiles, **_):
                    self.assertIs(pool_sites is not None, rolls)
                    self.assertEqual(pool_tiles, size)
                    if pool_sites is not None:
                        pool_sites.append(sample)
                    return 1

                with (patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
                      patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", side_effect=preplay),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(temp) / "test.mp4", 901, mode=mode, silent=True, **options)
                    self.assertEqual(art.call_args.kwargs["pool_sites"], [sample] if rolls else ())

    def test_placement_is_seeded_clear_and_avoids_ore_and_forts(self):
        cave = [[0]*34 for _ in range(40)]
        for y in range(20,33):
            cave[y][17] = 1
        fort = SimpleNamespace(center=(9,25),radius=2)
        ore = {"position":(22,24),"size":3}
        traffic = {(13,33):100}
        pool = choose_pool(cave,[fort],[ore],traffic,5)
        self.assertEqual(pool,choose_pool(cave,[fort],[ore],traffic,5))
        self.assertIn((13,33),pool.cells)
        self.assertTrue(all(not cave[y][x] and not (22 <= x < 25 and 24 <= y < 27)
                            for x,y in pool.cells))

    def test_pool_clips_to_connected_cave_floor_and_preserves_tile_grain(self):
        cave = [[0]*15 for _ in range(15)]
        cave[5][5] = cave[6][5] = 1
        cave[5][6] = 1
        wet = basin_cells(cave,4,5,7,4)
        self.assertTrue(10 <= len(wet) < 28)
        self.assertNotIn((5,5),wet)
        visited = {wet[0]}
        for _ in wet:
            visited.update((x,y) for x,y in wet
                           if any((x+dx,y+dy) in visited for dx,dy in ((0,1),(0,-1),(1,0),(-1,0))))
        self.assertEqual(visited,set(wet))
        terrain = pg.Surface((150,150))
        terrain.fill((40,35,60))
        gx,gy = max(wet)
        terrain.set_at((gx*10+5,gy*10+5),(90,80,100))
        pool = MineralPool(PoolSite(4,5,7,4,wet), PALETTES["amethyst"], 10,
                           terrain=terrain,cave=cave)
        self.assertEqual(pool.mask.get_at((15,5)).a,0)
        px,py = (gx-4)*10+5,(gy-5)*10+5
        self.assertEqual(pool.mask.get_at((px,py)).a,255)
        self.assertGreater(pool.base.get_at((px,py)).r,pool.base.get_at((px+1,py)).r)
        self.assertTrue(all(dry_bank(cave,x,y) for x,y in wet))

    def test_larger_basin_fills_open_contours_but_never_crosses_a_wall(self):
        cave = [[0]*38 for _ in range(44)]
        for row in cave:
            row[18] = 1
        ore = {"position":(11,27),"size":2}
        fort = SimpleNamespace(center=(12.5,34.5),radius=2)
        initial = PoolSite(14,27,3,3)
        pool = expand_basin(cave,initial,[fort],[ore])
        self.assertEqual(len(pool.cells),POOL_TILE_TARGET)
        self.assertTrue(set(initial.cells).issubset(pool.cells))
        self.assertTrue(any(x==16 for x,_ in pool.cells))
        self.assertTrue(all(x<17 for x,_ in pool.cells))
        self.assertFalse(any(10<=x<14 and 26<=y<30 for x,y in pool.cells))
        self.assertFalse(any((x+.5-12.5)**2+(y+.5-34.5)**2 < 9 for x,y in pool.cells))

    def test_full_250_tile_pond_keeps_cardinal_and_diagonal_clearance(self):
        cave = [[0]*46 for _ in range(52)]
        for y in range(20,48):
            cave[y][21]=1
        pond = wide_pool(cave,[],[],{(26,31):40},250)
        self.assertEqual(len(pond.cells),250)
        self.assertIn((26,31),pond.cells)
        self.assertTrue(all(dry_bank(cave,x,y) for x,y in pond.cells))
        self.assertFalse(dry_bank(cave,20,19))

    def test_seeded_roll_covers_every_count_and_both_inclusive_size_limits(self):
        rolls = [roll_pool_sizes(seed) for seed in range(2000)]
        self.assertEqual({len(r) for r in rolls},set(range(5)))
        sizes = {n for r in rolls for n in r}
        self.assertEqual((min(sizes),max(sizes)),(50,264))
        self.assertEqual(roll_pool_sizes(901),rolls[901])

    def test_multiple_pools_keep_dry_space_and_use_exact_rolled_sizes(self):
        cave = [[0]*54 for _ in range(96)]
        pools = choose_random_pools(cave,[],[],{(20,25):10},901)
        self.assertEqual([len(p.cells) for p in pools],sorted(roll_pool_sizes(901),reverse=True))
        self.assertEqual(pools,choose_random_pools(cave,[],[],{(20,25):10},901))
        seen = set()
        for pool in pools:
            for x,y in pool.cells:
                self.assertTrue(dry_bank(cave,x,y))
                self.assertFalse(any((x+dx,y+dy) in seen for dx in (-1,0,1) for dy in (-1,0,1)))
            seen.update(pool.cells)
        zero = next(i for i in range(20) if not roll_pool_sizes(i))
        self.assertEqual(choose_random_pools(cave,[],[],{},zero),())
        self.assertEqual(choose_random_pools([[0]*8 for _ in range(24)],[],[],{},901),())

    def test_crossing_creates_ripples_without_moving_ants(self):
        ant = type("Ant", (), {})()
        ant.x, ant.y = 5.5, 5.5
        pool = MineralPool(PoolSite(3,4,5,3),PALETTES["amethyst"],10)
        race = SimpleNamespace(tick=0,ants=[ant],cave=[[0]*12 for _ in range(12)])
        pool.observe(race)
        pool.observe(race)
        self.assertEqual(len(pool.ripples),1)
        self.assertEqual((ant.x,ant.y),(5.5,5.5))
        for t in range(1,121):
            race.tick=t
            ant.x = 5.5 if t % 2 == 0 else 2.
            pool.observe(race)
        self.assertLessEqual(len(pool.ripples),MAX_RIPPLES)

    def test_hidden_pool_and_buried_pool_do_not_draw(self):
        pool = MineralPool(PoolSite(3,4,5,3),PALETTES["amethyst"],10)
        race = SimpleNamespace(tick=0,ants=[],cave=[[0]*12 for _ in range(12)])
        canvas = pg.Surface((120,120))
        canvas.fill((1,2,3))
        pool.draw(canvas,race,0,visible=lambda x,y:False)
        self.assertEqual(canvas.get_at((55,55))[:3],(1,2,3))
        pool.draw(canvas,race,0)
        self.assertNotEqual(canvas.get_at((55,55))[:3],(1,2,3))
        canvas.fill((1,2,3))
        race.cave[5][5] = 1
        pool.draw(canvas,race,0)
        self.assertEqual(canvas.get_at((55,55))[:3],(1,2,3))
        self.assertEqual(canvas.get_at((45,55))[:3],(1,2,3))
        self.assertNotEqual(canvas.get_at((35,55))[:3],(1,2,3))

    def test_directional_wakes_follow_travel_not_facing_and_stop_for_idle_ants(self):
        import math
        ant=type("Ant",(),{})()
        ant.x,ant.y,ant.angle = 5.,5.5,math.pi
        race=SimpleNamespace(tick=0,ants=[ant],cave=[[0]*12 for _ in range(12)])
        pool=MineralPool(PoolSite(3,4,5,3),PALETTES["amethyst"],10,directional_wakes=True)
        pool.observe(race)
        self.assertEqual(len(pool.wakes),1)
        for tick in range(1,16):
            race.tick=tick
            pool.observe(race)
        self.assertEqual(len(pool.wakes),1)
        race.tick=16
        ant.x+=.25
        pool.observe(race)
        self.assertEqual(len(pool.wakes),2)
        self.assertAlmostEqual(pool.wakes[-1][-1],0.)
        self.assertFalse(pool.ripples)
        self.assertEqual((ant.x,ant.y,ant.angle),(5.25,5.5,math.pi))

    def test_open_wake_reverses_and_is_clipped_to_visible_water(self):
        from math import pi
        from reel_pond_wake import wake_arc
        east = wake_arc(25,25,0.,10,9,.93)
        west = wake_arc(25,25,pi,10,9,.93)
        self.assertTrue(all(x<25 for x,y in east))
        self.assertTrue(all(x>25 for x,y in west))
        cave=[[0]*12 for _ in range(12)]
        pool=MineralPool(PoolSite(4,4,3,3),PALETTES["amethyst"],10,directional_wakes=True)
        race=SimpleNamespace(tick=15,ants=[],cave=cave)
        pool.wakes.append((5,2,13,0.))
        a=pg.Surface((120,120));a.fill((1,2,3))
        b=a.copy()
        pool.draw(b,race,15)
        self.assertEqual(b.get_at((39,50)),a.get_at((39,50)))
        b=a.copy()
        pool.draw(b,race,15,visible=lambda x,y:False)
        self.assertEqual(pg.image.tobytes(a,"RGB"),pg.image.tobytes(b,"RGB"))

    def test_different_patches_can_ripple_on_the_same_tick(self):
        actor=type("Ant",(),{})
        ants=[actor() for _ in range(5)]
        for ant,(x,y) in zip(ants,((4.4,4.4),(4.5,4.5),(6.,4.5),(4.5,6.),(6.,6.))):
            ant.x,ant.y,ant.angle=x,y,0.
        race=SimpleNamespace(tick=0,ants=ants,cave=[[0]*12 for _ in range(12)])
        pool=MineralPool(PoolSite(3,3,5,5),PALETTES["amethyst"],10,directional_wakes=True)
        pool.observe(race)
        # Four separate patches can emit, one shared spot does not double-emit.
        self.assertEqual(len(pool.wakes),4)
        self.assertEqual({w[0] for w in pool.wakes},{0})
        race.tick=21
        race.ants.clear()
        pool.observe(race)
        self.assertFalse(pool.wakes)

    def test_large_wake_has_a_broad_crest_at_mid_life(self):
        from reel_pond_wake import draw_wake
        surface=pg.Surface((100,100),pg.SRCALPHA)
        draw_wake(surface,50,50,0.,15)
        self.assertGreaterEqual(surface.get_bounding_rect().height,37)
        self.assertLess(surface.get_bounding_rect().right,50)

    def test_wake_blends_gradually_into_the_water(self):
        from reel_pond_wake import _stroke, draw_wake_head
        stamp = pg.Surface((40, 30), pg.SRCALPHA)
        _stroke(stamp, [(7., 15.), (29., 15.)], (179, 234, 229), (144, 144), 2.2, (0, 0))
        levels = [stamp.get_at((18, y)).a for y in range(15, 19)]
        self.assertEqual(levels[0], 144)
        # The outer shoulder is softer than the previous smoothstep (alpha 12 here),
        # while the centerline above still reaches the original peak.
        self.assertTrue(0 < levels[2] <= 9)
        self.assertEqual(levels[-1], 0)
        self.assertTrue(all(a > b for a, b in zip(levels, levels[1:])))
        water = pg.Surface(stamp.get_size())
        water.fill((57, 97, 110))
        water.blit(stamp, (0, 0))
        self.assertEqual(water.get_at((18, 18))[:3], (57, 97, 110))
        self.assertGreater(water.get_at((18, 16)).g, water.get_at((18, 17)).g)
        head = pg.Surface((36, 36), pg.SRCALPHA)
        draw_wake_head(head, 22, 18, 0., 0)
        bands = {int(a) for a in pg.surfarray.array_alpha(head).flat}
        self.assertTrue(any(0 < a < 30 for a in bands))
        self.assertGreater(max(bands), 90)

    def test_bow_wave_is_ahead_and_rotates_with_travel(self):
        from math import pi
        from reel_pond_wake import draw_wake_head
        east=pg.Surface((70,70),pg.SRCALPHA)
        west=east.copy()
        draw_wake_head(east,35,35,0.,0)
        draw_wake_head(west,35,35,pi,0)
        # The forward ridge is distinct from the previous split wake.
        self.assertGreater(east.get_at((44,35)).a,80)
        self.assertGreater(west.get_at((26,35)).a,80)
        self.assertEqual(east.get_at((26,35)).a,0)
        self.assertEqual(west.get_at((44,35)).a,0)
        self.assertGreater(east.get_bounding_rect().right,35)
        self.assertLess(east.get_bounding_rect().left,35)

    def test_wake_starts_half_as_wide_without_thinning_the_strokes(self):
        from unittest.mock import patch
        from reel_pond_wake import _wake_stamp, WAKE_SPREAD_TICKS
        for head, stroke_radius in ((True, 1.6), (False, 1.95)):
            ages = [(0, .5), (WAKE_SPREAD_TICKS/2, .75)]
            ages.append((8.5, 1.) if head else (19, .75))
            for age, ratio in ages:
                _wake_stamp.cache_clear()
                with patch("reel_pond_wake._stroke") as stroke:
                    _wake_stamp(0, age, head)
                calls = stroke.call_args_list[:2 if head else 1]
                self.assertAlmostEqual(calls[0].args[4], stroke_radius)
                xs, ys = zip(*(point for call in calls for point in call.args[1]))
                if head:
                    original_span = 16.
                else:
                    from math import sin
                    original_span = 2*(9.9+age*.97)*sin(min(1.16,.8+age*.031))
                self.assertAlmostEqual((max(ys)-min(ys))/original_span, ratio, delta=.005)
                if head:
                    self.assertEqual(max(xs), -4)
        _wake_stamp.cache_clear()

    def test_directional_wake_fades_and_expires_in_twenty_ticks(self):
        from reel_pond_wake import WAKE_TICKS, draw_wake
        self.assertEqual(WAKE_TICKS, 20)
        surface = pg.Surface((100, 100), pg.SRCALPHA)
        peaks = []
        for age in (0, 9, 18, 20):
            surface.fill((0, 0, 0, 0))
            draw_wake(surface, 50, 50, 0., age)
            peaks.append(int(pg.surfarray.array_alpha(surface).max()))
        self.assertGreater(peaks[0], peaks[1])
        self.assertGreater(peaks[1], peaks[2])
        self.assertGreater(peaks[2], 0)
        self.assertEqual(peaks[3], 0)

    def test_wake_head_is_attached_to_recent_motion_and_expires_at_rest(self):
        ant=type("Ant",(),{})()
        ant.x,ant.y,ant.angle=5.,5.,0.
        race=SimpleNamespace(tick=0,ants=[ant],cave=[[0]*12 for _ in range(12)])
        pool=MineralPool(PoolSite(3,3,6,6),PALETTES["amethyst"],10,directional_wakes=True)
        pool.observe(race)
        self.assertEqual(len(pool.wake_heads),1)
        race.tick=1;ant.x+=.2
        pool.observe(race)
        self.assertAlmostEqual(pool.wake_heads[0][1],22)
        self.assertEqual(len(pool.wakes),1)
        race.tick=2
        pool.observe(race)
        self.assertFalse(pool.wake_heads)
        self.assertEqual(len(pool.wakes),1)

    def test_reflection_does_not_cross_bank_or_render_from_hidden_source(self):
        pool=MineralPool(PoolSite(4,4,3,3),PALETTES["amethyst"],10)
        race=SimpleNamespace(tick=0,ants=[],cave=[[0]*12 for _ in range(12)])
        sprite=pg.Surface((17,17),pg.SRCALPHA)
        pg.draw.rect(sprite,(190,170,120,255),(2,2,13,13))
        baseline=pg.Surface((120,120)); baseline.fill((1,2,3))
        frame=baseline.copy()
        pool.draw(baseline,race,0)
        pool.draw(frame,race,0,reflections=[(65,62,sprite),(39,50,sprite)])
        self.assertNotEqual(pg.image.tobytes(frame,"RGB"),pg.image.tobytes(baseline,"RGB"))
        self.assertEqual(frame.get_at((70,65)),baseline.get_at((70,65)))
        a=pg.Surface((120,120));b=a.copy()
        pool.draw(a,race,0,visible=lambda x,y:x<5)
        pool.draw(b,race,0,visible=lambda x,y:x<5,reflections=[(65,62,sprite)])
        self.assertEqual(pg.image.tobytes(a,"RGB"),pg.image.tobytes(b,"RGB"))
