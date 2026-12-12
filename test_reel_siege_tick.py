"""Exact bookkeeping checks for the experimental native Ore Siege tick."""
from math import cos, hypot, sin
import unittest

import numpy as np

from benchmark_ore_siege import canonical
from reel_hybrid import OreSiege
from reel_layout import HEIGHT, WIDTH
from reel_siege_accel import (TEAM, WORKER, CARGO, SX, SY, SSITE, _economy_actions, bridge)
from reel_war import Capture, Fortress, Hit, Siege, WarAnt, SIEGE_WARNING
from reel_timing import FPS


class NativeTickTests(unittest.TestCase):
    def test_two_workers_cannot_extract_the_same_last_shard(self):
        units = np.zeros((3, 14))
        units[:, WORKER] = 1
        units[2, CARGO] = 1
        units[:, TEAM] = 0
        poses = np.zeros((3, 6))
        poses[:2, SX], poses[:2, SY] = 21.5, 40.5
        poses[2, SX], poses[2, SY] = 24.9, 40.0
        poses[2, SSITE] = -1
        work = np.array([[0, 29], [0, 29], [-1, 0]], dtype=np.int64)
        forts = np.array([[24, 40, 0], [28, 40, 1]], dtype=np.int64)
        dead = np.zeros(3, dtype=np.bool_)
        tiles = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        cells = WIDTH * HEIGHT
        # Only the owned fort can prompt routing.
        parent = np.empty((cells, cells), dtype=np.int16)
        dist = np.empty_like(parent)
        valid = np.zeros(cells, dtype=np.bool_)
        queue = np.empty(cells, dtype=np.int16)
        ore = np.array([1], dtype=np.int64)
        moves = np.empty((3, 3), dtype=np.int64)
        count = _economy_actions(tiles, units, np.arange(len(units), dtype=np.int64), poses, work, 3, dead, forts,
                                 np.array([[21.5, 40.5, 1.]]), parent, dist, valid,
                                 queue, ore, 30, moves)
        self.assertEqual(count, 3)
        self.assertEqual(moves.tolist(), [[0, 2, 0], [1, 1, 0], [2, 3, 0]])
        self.assertEqual(ore.tolist(), [0])

    @unittest.skipUnless(getattr(bridge, "TICK_API", 0) == 1, "optional native tick bridge")
    def test_capture_preflight_rejects_whole_tick_at_warning_boundary(self):
        quiet = Fortress((24, 40), owner=0, home=True, siege=Siege(1, 3))
        warning = Fortress((26, 58), owner=0, home=True)
        warning.siege = Siege(1, warning.hold-SIEGE_WARNING-1)
        mask = np.array([2, 2], dtype=np.uint8)
        original = canonical([quiet, warning])
        self.assertFalse(bridge.quiet_sieges([quiet, warning], mask, FPS, SIEGE_WARNING))
        self.assertEqual(canonical([quiet, warning]), original)
        self.assertTrue(bridge.quiet_sieges([quiet], mask[:1], FPS, SIEGE_WARNING))
        self.assertEqual(quiet.siege, Siege(1, 4))

    @unittest.skipUnless(getattr(bridge, "TICK_API", 0) == 1, "optional native tick bridge")
    def test_combat_keeps_simultaneous_hits_and_rng_order(self):
        def battle():
            race = OreSiege(1820)
            x, y = race.forts[0].center
            a = WarAnt(x+.5, y, race.nests[0], False, 0., .2, 0, hp=2)
            b = WarAnt(x+.7, y, race.nests[1], False, 1., .2, 0)
            c = WarAnt(x+.8, y+.1, race.nests[1], False, 2., .2, 0)
            race.ants = [a, b, c]
            race.tick = 830
            return race, {a: [b, c], b: [a]}
        slow, strikes = battle()
        fast, native = battle()
        slow._resolve_strikes(strikes)
        bridge.resolve_combat(fast, native, Capture, Hit, hypot, cos, sin)
        for key in ("ants", "capture_marks", "hit_marks", "first_hit", "last_loss", "heal_rng",
                    "first_territory_hits"):
            self.assertEqual(canonical(getattr(slow, key)), canonical(getattr(fast, key)), key)
