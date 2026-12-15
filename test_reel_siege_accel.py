"""Equivalence checks for exact finite geometry and the optional fast path."""
from math import hypot
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_ore_siege import canonical
from reel_hybrid import OreSiege
from reel_siege_accel import (COLS, QUERY_SLOTS, ROWS, _bucket_rectangle, _candidate_key,
                              _clear, _move_slide, _norm, _open_neighborhood, _wander)
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP


class SiegeAccelerationTests(unittest.TestCase):
    def test_reference_norm_and_line_of_sight(self):
        rng = Random(102301)
        race = OreSiege(1820)
        tiles = np.asarray(race.cave, dtype=np.uint8)
        for i in range(4000):
            x, y = rng.uniform(1, 53), rng.uniform(20, 92)
            tx, ty = rng.uniform(1, 53), rng.uniform(20, 92)
            if i % 4 == 0:
                tx, ty = round(x), y + i % 6 / 3
            self.assertEqual(_norm(tx-x, ty-y), hypot(tx-x, ty-y))
            self.assertEqual(_clear(tiles, x, y, tx, ty), race.map.clear(x, y, tx, ty))

    def test_certified_open_floor_matches_all_reference_wall_checks(self):
        rng = Random(77230)
        race = OreSiege(1820)
        tiles = np.asarray(race.cave, dtype=np.uint8)
        safe = _open_neighborhood(tiles)
        grid = np.zeros_like(tiles, dtype=np.float32)
        self.assertFalse(safe[[TOP, BOTTOM+1], :].any())
        self.assertFalse(safe[:, [LEFT, RIGHT]].any())
        for _ in range(2200):
            x, y = rng.uniform(LEFT, RIGHT+1), rng.uniform(TOP, BOTTOM+1)
            dx, dy = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
            certified = bool(safe[int(y), int(x)])
            self.assertEqual(_move_slide(tiles, x, y, x+dx, y+dy, certified),
                             race.map.slide(x, y, x+dx, y+dy))
            angle, turn = rng.uniform(-8., 8.), rng.uniform(-.23, .23)
            self.assertEqual(_wander(tiles, grid, x, y, angle, .22, False, turn, certified),
                             _wander(tiles, grid, x, y, angle, .22, False, turn, False))

    def test_neighbor_cache_matches_the_ordered_bucket_union(self):
        rng = Random(6082)
        words = 4
        cache = np.empty((QUERY_SLOTS, words), dtype=np.uint64)
        valid = np.zeros(QUERY_SLOTS, dtype=np.bool_)
        for phase in range(2):
            valid[:] = False
            bits = np.random.default_rng(phase).integers(0, 1 << 63, (ROWS, COLS, words), dtype=np.uint64)
            by_key = {}
            for i in range(1600):
                x, y = rng.uniform(1, 52.9999), rng.uniform(20, 92.9999)
                radius = (.9, .95, 1.05, 1.4, 3.3, 4.4)[i % 6]
                x0, x1, y0, y1 = rectangle = _bucket_rectangle(x, y, radius)
                key = _candidate_key(bits, x, y, radius, cache, valid, words)
                self.assertEqual(by_key.setdefault(key, rectangle), rectangle)
                expected = np.bitwise_or.reduce(bits[y0:y1+1, x0:x1+1].reshape(-1, words), axis=0)
                np.testing.assert_array_equal(cache[key], expected)

    def test_accelerated_moves_match_public_reference(self):
        # Construct both matches with no bridge as well as stepping them
        # without it, even when the test process opts into native state.
        with patch("reel_siege_accel.bridge", None):
            before = OreSiege(1820, hero_event=True, cave_in_event=True)
            after = OreSiege(1820, hero_event=True, cave_in_event=True)
            before._accelerate = False
            after._accelerate = True
            for tick in range(245):
                before.step()
                after.step()
                with self.subTest(tick=tick+1):
                    self.assertEqual(canonical(before.ants), canonical(after.ants))
                    self.assertEqual(canonical(before.forts), canonical(after.forts))
                    self.assertEqual(canonical(before.maps), canonical(after.maps))
                    self.assertEqual(before.economy_rng.getstate(), after.economy_rng.getstate())
                    self.assertEqual(before.rng.getstate(), after.rng.getstate())
                    self.assertEqual(before.heal_rng.getstate(), after.heal_rng.getstate())

    def test_short_circuit_cargo_filter_preserves_a_courier_next_to_another_fort(self):
        race = OreSiege(1820)
        first = race.forts[0]
        camp = race.forts[4]
        camp.owner = first.owner
        worker = next(a for a in race.ants if a.colony["id"] == first.owner)
        worker.x, worker.y = camp.center
        worker.cargo = True
        self.assertEqual(race._home(worker), 4)
        race._spawn_reinforcements()
        self.assertFalse(worker.cargo)
        self.assertEqual(race.births[-1][-1], 4)
