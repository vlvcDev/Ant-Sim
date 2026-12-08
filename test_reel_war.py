from math import hypot
import random
import unittest

from reel_timing import FPS
from reel_war import HOLD_TICKS, MAX_HP, RING_RADIUS, STARTING_ANTS, Siege, War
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

    def test_a_nonlethal_knockback_can_break_a_near_complete_siege(self):
        war = War(11)
        x, y = war.centers[0]
        attacker = next(a for a in war.ants if a.colony["id"] == 1)
        defender = next(a for a in war.ants if a.colony["id"] == 0)
        # Both are within striking distance, but only the attacker is in the ring.
        attacker.x, attacker.y = x + RING_RADIUS - .01, y
        defender.x, defender.y = x + RING_RADIUS - .05, y + .75
        war.ants = [attacker, defender]
        war.tick = 90
        attacker.ready, defender.ready = 999, 0
        siege = war.sieges[0]
        siege.owner, siege.ticks = 1, 83
        self.assertGreater(hypot(defender.x-x, defender.y-y), RING_RADIUS)
        war._fight()
        self.assertEqual(attacker.hp, MAX_HP - 1)
        self.assertEqual(attacker.hit_at, war.tick)
        self.assertGreater(hypot(attacker.x-x, attacker.y-y), RING_RADIUS)
        self.assertEqual(war.hit_marks[0].team, 1)
        war._sieges()
        self.assertEqual(siege.ticks, 0)
        self.assertEqual(war.knockback_breaks, [(90, 0, 83)])

    def test_duel_raiders_push_the_nest_but_guards_stay_home(self):
        war = War(11)
        war.fallen.update({2, 3})
        war._choose_targets()
        raider = next(a for a in war.ants if a.colony["id"] == 0 and not a.guard)
        guard = next(a for a in war.ants if a.colony["id"] == 0 and a.guard)
        enemy = next(a for a in war.ants if a.colony["id"] == 1)
        home = war.centers[0]
        enemy_home = war.centers[1]
        # Put the raider between the two nests, with a nearby rival off to one side.
        x, y = (home[0]+enemy_home[0])/2, (home[1]+enemy_home[1])/2
        positions = {raider: (x, y), enemy: (x + 2.5, y + 1)}
        moving = war._movement(raider, positions, duel=True)
        self.assertLess(hypot(moving[0]-enemy_home[0], moving[1]-enemy_home[1]),
                        hypot(x-enemy_home[0], y-enemy_home[1]))
        guard_target = war._movement(guard, {guard: home, enemy: (x + 2.5, y + 1)}, duel=True)
        self.assertLess(hypot(guard_target[0]-home[0], guard_target[1]-home[1]), .25)

    def test_seeded_fast_pilot_reaches_a_final_duel_and_a_winner(self):
        war = War(11)
        for _ in range(32 * FPS):
            if war.finished:
                break
            war.step()
        self.assertLess(war.first_hit, 5 * FPS)
        self.assertIsNotNone(war.duel_at)
        self.assertEqual(war.leaders(), (0,))
        self.assertEqual(war.taken, [(215, 2, 1), (314, 0, 2), (535, 0, 3)])
        self.assertEqual(war_match_length(11, 53), 19)
        self.assertEqual(war_match_length(11, 8), 8)


if __name__ == "__main__":
    unittest.main()
