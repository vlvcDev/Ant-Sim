import unittest

import pygame as pg

from reel_palette import PALETTES
from reel_rubble import FLIGHT_TICKS, MAX_CHUNKS, draw_rubble, make_rubble, trajectory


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
