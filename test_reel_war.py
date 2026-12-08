from math import hypot
import random
import unittest

from reel_timing import FPS
from reel_war import (CAMP_HOLD, HOLD_TICKS, MAX_HP, REINFORCEMENTS, RING_RADIUS,
                      STARTING_ANTS, Siege, War)
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP, WarMap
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
        # Isolate the target preference from the separately tested terrain.
        war.map.tiles = [[0] * len(row) for row in war.cave]
        # Put the raider between the two nests, with a nearby rival off to one side.
        x, y = (home[0]+enemy_home[0])/2, (home[1]+enemy_home[1])/2
        positions = {raider: (x, y), enemy: (x + 2.5, y + 1)}
        moving = war._movement(raider, positions, duel=True)
        self.assertLess(hypot(moving[0]-enemy_home[0], moving[1]-enemy_home[1]),
                        hypot(x-enemy_home[0], y-enemy_home[1]))
        guard_target = war._movement(guard, {guard: home, enemy: (x + 2.5, y + 1)}, duel=True)
        self.assertLess(hypot(guard_target[0]-home[0], guard_target[1]-home[1]), .25)

    def test_seeded_open_cave_runs_a_complete_match_without_wall_clipping(self):
        seed = 0
        war = War(seed)
        for _ in range(53 * FPS):
            if war.finished:
                break
            war.step()
            self.assertTrue(all(war.map.open(a.x, a.y) for a in war.ants))
        self.assertLess(war.first_hit, 8 * FPS)
        self.assertIsNotNone(war.duel_at)
        self.assertEqual(len(war.leaders()), 1)
        self.assertEqual(len(war.taken), 3)
        self.assertLess(war_match_length(seed, 53), 53)
        self.assertEqual(war_match_length(seed, 6), 6)

    def test_every_site_is_reachable_and_has_clear_capture_floor(self):
        for seed in range(64):
            with self.subTest(seed=seed):
                cave = WarMap(seed)
                reachable = cave._routes_to(cave.starts[0])
                self.assertTrue(all(point in reachable for point in (*cave.starts, *cave.camp_centers)))
                n_floor = sum(cave.open(x+.5, y+.5) for y in range(TOP, BOTTOM+1)
                              for x in range(LEFT, RIGHT+1))
                self.assertEqual(len(reachable), n_floor)
                self.assertGreaterEqual(n_floor / ((RIGHT-LEFT+1)*(BOTTOM-TOP+1)), .68)
                self.assertLess(n_floor / ((RIGHT-LEFT+1)*(BOTTOM-TOP+1)), .93)
                for (x, y), radius in [*((p, 3.8) for p in cave.starts),
                                      *((p, 2.7) for p in cave.camp_centers)]:
                    for dy in range(-4, 5):
                        for dx in range(-4, 5):
                            if hypot(dx + .5, dy + .5) <= radius:
                                self.assertTrue(cave.open(x + dx + .5, y + dy + .5))
                camps = cave.camp_centers
                for i, (x, y) in enumerate(camps):
                    self.assertTrue(all(hypot(x-a, y-b) >= 8.6 for a, b in cave.starts))
                    self.assertTrue(all(hypot(x-a, y-b) >= 7.8 for a, b in camps[i+1:]))

    def test_terrain_and_fortresses_vary_and_replay_deterministically(self):
        caves = [WarMap(seed) for seed in range(12)]
        self.assertEqual(len({cave.starts for cave in caves}), 12)
        self.assertGreater(max(x for cave in caves for x, _ in cave.starts) -
                           min(x for cave in caves for x, _ in cave.starts), 30)
        a, b = caves[:2]
        self.assertGreater(sum(u != v for ar, br in zip(a.tiles, b.tiles)
                               for u, v in zip(ar, br)), 800)
        self.assertEqual(a.starts, WarMap(0).starts)
        self.assertEqual(a.camp_centers, WarMap(0).camp_centers)
        self.assertEqual(a.tiles, WarMap(0).tiles)

    def test_walls_block_hits_and_knockback(self):
        war = War(2)
        a, b = [next(ant for ant in war.ants if ant.colony["id"] == i) for i in (0, 1)]
        a.x, a.y, a.ready = 25.85, 45.85, 0
        b.x, b.y, b.ready = 26.42, 46.1, 0
        for x, y in ((25, 45), (26, 46), (25, 46)):
            war.cave[y][x] = 0
        war.cave[45][26] = 1
        war.ants = [a, b]
        war._fight()
        self.assertEqual((a.hp, b.hp), (MAX_HP, MAX_HP))
        self.assertLess(war.map.shove(25.7, 45.5, .83, 0)[0], 26)
        self.assertLess(war.map.slide(25.7, 45.5, 26.3, 45.5)[0], 26)

    def test_camp_holds_ownership_and_can_be_taken_by_a_rival(self):
        war = War(2)
        camp = war.camps[0]
        a, b = [next(ant for ant in war.ants if ant.colony["id"] == i) for i in (0, 1)]
        a.x, a.y = camp.center
        war.ants = [a, b]
        for _ in range(CAMP_HOLD - 1):
            war._camps()
        self.assertIsNone(camp.owner)
        b.x, b.y = camp.center
        war._camps()
        self.assertTrue(camp.siege.contested)
        self.assertEqual(camp.siege.ticks, 0)
        b.x, b.y = war.centers[1]
        for _ in range(CAMP_HOLD):
            war._camps()
        self.assertEqual(camp.owner, 0)
        self.assertEqual(war.population(0), 1 + REINFORCEMENTS)
        recruits = [ant for ant in war.ants if ant not in (a, b)]
        self.assertTrue(all(not ant.guard and war.map.open(ant.x, ant.y) for ant in recruits))
        self.assertEqual(sum(ant.garrison == 0 for ant in recruits), 2)
        self.assertEqual(war.camp_count(0), 1)
        # An empty territory remains owned; it isn't a disappearing pickup.
        war.ants = [b]
        for _ in range(CAMP_HOLD * 2):
            war._camps()
        self.assertEqual(camp.owner, 0)
        self.assertEqual(len(war.recruited), 1)
        b.x, b.y = camp.center
        for _ in range(CAMP_HOLD):
            war._camps()
        self.assertEqual(camp.owner, 1)
        self.assertEqual(war.camp_count(0), 0)
        self.assertEqual(war.camp_count(1), 1)
        self.assertEqual(war.population(1), 1 + REINFORCEMENTS)
        for _ in range(CAMP_HOLD * 2):
            war._camps()
        self.assertEqual(war.population(1), 1 + REINFORCEMENTS)
        self.assertEqual(len(war.recruited), 2)
        self.assertEqual(war.recruited[-1][1:], (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
