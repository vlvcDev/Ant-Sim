"""Native actor memory is authoritative, even across growth and removal."""
from os import environ
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_ore_siege import canonical
from reel_hybrid import Forager, OreSiege
from reel_siege_accel import X, bridge, make_native_state
from reel_war import WarAnt


@unittest.skipUnless(getattr(bridge, "STATE_API", 0) == 2, "optional native actor store")
class NativeStoreTests(unittest.TestCase):
    def test_actor_views_alias_the_slot_and_remain_stable_after_growth(self):
        store = make_native_state()
        first = Forager(14.2, 35.8, {"id": 0}, False, 0.0, .2, 0)
        ant = store.add(first)
        self.assertIsInstance(ant, WarAnt)
        self.assertEqual(canonical(ant), canonical(first))
        ant.x = 15
        self.assertEqual(store.units[0, X], 15.)
        self.assertIs(type(ant.x), int)
        store.units[0, X] = 16
        self.assertEqual(ant.x, 16)
        active = [store.add(WarAnt(20.4, 44.7, {"id": i % 4}, False, 1.0, .2, 0))
                  for i in range(300)]
        # The prior actor isn't in the current order but may be read by art.
        self.assertEqual(ant.x, 16)
        order = np.empty(3, dtype=np.int64)
        self.assertTrue(store.order([active[299], active[4], active[0]], order))
        self.assertEqual(order.tolist(), [300, 5, 1])

    def test_unmapped_or_special_units_keep_the_python_fallback(self):
        store = make_native_state()
        legacy = WarAnt(23.4, 44.7, {"id": 0}, False, 1.0, .2, 0)
        order = np.empty(1, dtype=np.int64)
        self.assertFalse(store.order([legacy], order))
        ant = store.add(legacy)
        self.assertTrue(store.order([ant], order))
        ant.garrison = 0
        self.assertFalse(store.order([ant], order))

    def test_native_and_previous_ticks_keep_the_same_actor_records(self):
        with patch.dict(environ, {"ANT_SIM_ACCEL":"1", "ANT_SIM_TICK":"1", "ANT_SIM_STATE":"0"}):
            prior = OreSiege(1820)
        with patch.dict(environ, {"ANT_SIM_ACCEL":"1", "ANT_SIM_TICK":"1", "ANT_SIM_STATE":"1"}):
            latest = OreSiege(1820)
        self.assertIsNotNone(latest._native_state)
        with patch.dict(environ, {"ANT_SIM_ACCEL":"1", "ANT_SIM_TICK":"1", "ANT_SIM_STATE":"1"}):
            for tick in range(95):
                prior.step()
                latest.step()
                with self.subTest(tick=tick):
                    self.assertEqual(canonical(prior.ants), canonical(latest.ants))
                    self.assertEqual(canonical(prior.maps), canonical(latest.maps))
                    self.assertEqual(prior.economy_rng.getstate(), latest.economy_rng.getstate())
