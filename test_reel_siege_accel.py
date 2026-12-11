"""Equivalence checks for exact finite geometry and the optional fast path."""
from math import hypot
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_ore_siege import canonical
from reel_hybrid import OreSiege
from reel_siege_accel import _clear, _norm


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

    def test_accelerated_moves_match_public_reference(self):
        before = OreSiege(1820, hero_event=True, cave_in_event=True)
        after = OreSiege(1820, hero_event=True, cave_in_event=True)
        before._accelerate = False
        after._accelerate = True
        with patch("reel_siege_accel.bridge", None):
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
