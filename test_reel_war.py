import random
import unittest

from reel_timing import FPS
from reel_war import HOLD_TICKS, STARTING_ANTS, Siege, War
from render_reel import war_match_length


class WarTests(unittest.TestCase):
    def test_equal_starts_use_no_ore_and_do_not_change_the_race_rng(self):
        before = random.getstate()
        war = War(11)
        self.assertEqual(random.getstate(), before)
        self.assertFalse(war.food)
        self.assertEqual([war.population(i) for i in range(4)], [STARTING_ANTS] * 4)
        war.step()
        self.assertFalse(war.food)
        self.assertEqual(random.getstate(), before)

    def test_defender_or_third_colony_resets_the_entire_hold(self):
        siege = Siege()
        for _ in range(HOLD_TICKS - 1):
            self.assertIsNone(siege.update({1}, 0))
        self.assertIsNone(siege.update({0, 1}, 0))
        self.assertEqual(siege.ticks, 0)
        siege.update({1}, 0)
        self.assertIsNone(siege.update({1, 2}, 0))
        self.assertTrue(siege.contested)
        self.assertEqual(siege.ticks, 0)
        for _ in range(HOLD_TICKS - 1):
            self.assertIsNone(siege.update({1}, 0))
        self.assertEqual(siege.update({1}, 0), 1)

    def test_unoccupied_ring_and_attacker_change_start_over(self):
        siege = Siege()
        for _ in range(45):
            siege.update({1}, 0)
        self.assertIsNone(siege.update(set(), 0))
        self.assertEqual(siege.ticks, 0)
        for _ in range(20):
            siege.update({1}, 0)
        self.assertIsNone(siege.update({2}, 0))
        self.assertEqual((siege.owner, siege.ticks), (2, 1))

    def test_pilot_has_a_broken_siege_and_one_last_nest(self):
        war = War(11)
        breakout = False
        for _ in range(32 * FPS):
            if war.finished:
                break
            last_hold = war.sieges[1].ticks
            war.step()
            if last_hold >= 60 and war.sieges[1].contested:
                breakout = True
        self.assertTrue(breakout)
        self.assertEqual(war.leaders(), (0,))
        self.assertEqual(war.taken, [(299, 0, 2), (392, 3, 1), (703, 0, 3)])
        self.assertEqual(war.population(3), 0)
        self.assertEqual(war_match_length(11, 53), 25)
        self.assertEqual(war_match_length(11, 8), 8)


if __name__ == "__main__":
    unittest.main()
