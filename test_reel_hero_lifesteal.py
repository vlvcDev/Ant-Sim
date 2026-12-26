"""The Hero loses healing, not damage or its place in the match."""
from os import environ
import unittest
from unittest.mock import Mock, patch

import numpy as np

from reel_hybrid import HERO_HP, HERO_OPENING_DELAY, OreSiege
from reel_siege_accel import SiegeKernels, bridge
from reel_timing import FPS
from reel_war import RALLY_HOLD


class HeroLifestealTests(unittest.TestCase):
    def check_cutoff(self, backend):
        settings = {"ANT_SIM_ACCEL": "0" if backend == "portable" else "1",
                    "ANT_SIM_STATE": "1" if backend == "indexed" else "0",
                    "ANT_SIM_TICK": "1", "ANT_SIM_INDEXED_COMBAT": "1"}
        for elapsed, expected_hp in ((16*FPS-1, 11), (16*FPS, 10), (16*FPS+1, 10)):
            with self.subTest(elapsed=elapsed), patch.dict(environ, settings):
                match = OreSiege(89, hero_event=True, last_stand=False, territory_damage=False)
                match.tick = HERO_OPENING_DELAY
                fort = match.forts[0]
                fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
                for _ in range(10):
                    match._spawn(1, guard=False)
                foe_a, foe_b = match.ants[-2:]
                match._maybe_spawn_hero()
                hero = match.hero_unit
                match._spawn(0, guard=False)
                ally = match.ants[-1]
                hero.hp, ally.hp, foe_a.hp, foe_b.hp = 10, 1, 4, 1
                match.tick += elapsed
                self.assertFalse(match.overtime)
                match.heal_rng = Mock()
                match.heal_rng.random.side_effect = [0., 0.]
                strikes = {foe_a: [hero], foe_b: [ally]}
                if backend == "portable":
                    match._resolve_strikes(strikes)
                else:
                    kernels = SiegeKernels(match)
                    self.assertTrue(kernels.native_tick)
                    self.assertEqual(kernels.indexed_combat, backend == "indexed")
                    if kernels.indexed_combat:
                        kernels.tiles = np.array(match.cave, dtype=np.uint8)
                        units = [hero, ally, foe_a, foe_b]
                        slots = np.empty(len(units), dtype=np.int64)
                        self.assertTrue(kernels.store.order(units, slots))
                        kernels.store.contacts[slots] = [(ant.x, ant.y) for ant in units]
                    kernels.resolve_combat(match, strikes)
                self.assertIn(hero, match.ants)
                self.assertTrue(hero.is_hero)
                self.assertEqual((hero.hp, hero.max_hp, ally.hp), (expected_hp, HERO_HP, 2))
                self.assertEqual(hero.healed_at == match.tick, expected_hp == 11)
                self.assertNotIn(foe_a, match.ants)
                self.assertNotIn(foe_b, match.ants)
                self.assertEqual(match.heal_rng.random.call_count, 2)

    def test_portable_combat(self):
        self.check_cutoff("portable")

    @unittest.skipUnless(getattr(bridge, "TICK_API", 0) == 1, "optional native combat")
    def test_native_combat(self):
        self.check_cutoff("native")

    @unittest.skipUnless(getattr(bridge, "STATE_API", 0) == 2, "optional indexed combat")
    def test_indexed_combat(self):
        self.check_cutoff("indexed")
