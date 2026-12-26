import unittest

import pygame as pg

from reel_palette import PALETTES
from reel_rubble import FLIGHT_TICKS, MAX_CHUNKS, draw_rubble, make_rubble, trajectory, make_dust, draw_dust


class RubbleTests(unittest.TestCase):
    def test_wall_reverses_motion_then_fragment_settles(self):
        track = trajectory(10, 20, 12, 5, 0, 2, lambda x,y: 0 <= x < 20, 10)
        self.assertGreater(max(p.x for p in track), 15)
        self.assertGreater(max(p.x for p in track), track[-1].x)
        self.assertTrue(all(0 <= p.x < 20 and p.lift >= 0 for p in track))
        first_touch = next(i for i,p in enumerate(track) if p.lift == 0)
        self.assertTrue(any(p.lift > 0 for p in track[first_touch+1:]))
        self.assertEqual(track[-1].lift, 0)
        self.assertLessEqual(len(track), FLIGHT_TICKS+1)

    def test_paths_are_deterministic_local_and_do_not_change_terrain(self):
        cave = [[0]*16 for _ in range(16)]
        footprint = [(x,y) for x in range(6,11) for y in range(6,9)]
        for x,y in footprint:
            cave[y][x] = 1
        for y in range(16):
            cave[y][4] = cave[y][11] = 1
        snapshot = tuple(map(tuple, cave))
        chunks = make_rubble(cave, footprint, 913, 10)
        self.assertEqual(chunks, make_rubble(cave, reversed(footprint), 913, 10))
        self.assertEqual(len(chunks), MAX_CHUNKS)
        self.assertEqual(tuple(map(tuple,cave)), snapshot)
        self.assertTrue(all(not cave[int(p.y//10)][int(p.x//10)] or
                            (int(p.x//10), int(p.y//10)) in footprint
                            for chunk in chunks for p in chunk.track))

    def test_angular_rebounds_produce_secondary_dust_without_crossing_walls(self):
        cave=[[0]*18 for _ in range(18)]
        footprint=[(x,y) for x in range(7,12) for y in range(7,12)]
        for x,y in footprint:cave[y][x]=1
        for y in range(18):cave[y][5]=1
        chunks=make_rubble(cave,footprint,21,10)
        self.assertTrue(any(abs(c.track[1].rotation-c.track[0].rotation)>.02 for c in chunks))
        puffs=make_dust(cave,footprint,chunks,21,10)
        self.assertEqual(puffs,make_dust(cave,footprint,chunks,21,10))
        self.assertGreater(len(puffs),76)
        self.assertTrue(any(p.delay>4 for p in puffs))
        self.assertTrue(all(not cave[int(p.y//10)][int(p.x//10)]
                            for dust in puffs for p in dust.track))
        s=pg.Surface((180,180)); s.fill((22,27,35))
        draw_dust(s,puffs,9,PALETTES["moss"],10,cave,visible=lambda x,y:x>=6)
        self.assertTrue(all(s.get_at((x,y))[:3]==(22,27,35) for x in range(60) for y in range(180)))
        self.assertTrue(any(s.get_at((x,y))[:3]!=(22,27,35) for x in range(60,180) for y in range(180)))
        self.assertTrue(all(s.get_at((10*x+5,10*y+5))[:3]==(22,27,35) for x,y in footprint))

    def test_primary_boulder_has_small_damped_rebounds(self):
        from reel_art import _boulder_rebound
        heights=[_boulder_rebound(i*.25,50) for i in range(60)]
        self.assertGreater(max(heights),1)
        self.assertLess(max(heights),5)
        self.assertEqual(heights[0],0)
        self.assertEqual(heights[-1],0)

    def test_settled_chips_persist_and_respect_fog(self):
        cave = [[0]*10 for _ in range(10)]
        chunks = make_rubble(cave, [(4,4)], 913, 10)
        base = pg.Surface((100,100))
        base.fill((22, 27, 35))
        a, b, hidden = base.copy(), base.copy(), base.copy()
        palette = PALETTES["amethyst"]
        draw_rubble(a, chunks, 60, palette, 10, lit=True)
        draw_rubble(b, chunks, 90, palette, 10, lit=True)
        draw_rubble(hidden, chunks, 60, palette, 10, visible=lambda x,y: False)
        pixels = lambda s: pg.image.tobytes(s, "RGB")
        self.assertEqual(pixels(a),pixels(b))
        self.assertNotEqual(pixels(a),pixels(base))
        self.assertEqual(pixels(hidden),pixels(base))
