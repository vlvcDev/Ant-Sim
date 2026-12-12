from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest
import wave
from unittest.mock import patch

from reel_timing import FPS
from reel_war import (CAMP_HOLD, HOLD_TICKS, MAX_HP, OVERTIME_TICK, RALLY_ANTS,
                      RALLY_HOLD, REINFORCEMENTS, RING_RADIUS, SIEGE_WARNING,
                      SPAWN_INTERVAL, Siege, SiegeCue, War, starting_count)
from reel_war_map import BOTTOM, FORTRESS_LAYOUTS, LEFT, RIGHT, TOP, WarMap
from reel_war_strategy import COUNTER_WAIT, STRATEGIES
from reel_war_tunnel import CRACK_TICKS, scheduled_breach
from render_reel import soundtrack, war_match_length


class WarTests(unittest.TestCase):
    def test_equal_starts_use_no_ore_and_do_not_change_the_race_rng(self):
        before = random.getstate()
        war = War(11)
        self.assertEqual(random.getstate(), before)
        self.assertFalse(war.food)
        self.assertEqual([war.population(i) for i in range(4)], [war.starting_ants] * 4)
        war.step()
        self.assertFalse(war.food)
        self.assertEqual(random.getstate(), before)

    def test_swarm_sizes_preserve_four_guards_and_clear_starting_positions(self):
        for count in (14, 24, 31, 32, 33, 48, 63, 64):
            with self.subTest(count=count):
                war = War(7, starting_ants=count)
                for i in range(4):
                    ants = [a for a in war.ants if a.colony["id"] == i]
                    self.assertEqual(len(ants), count)
                    self.assertEqual(sum(a.guard for a in ants), 4)
                    self.assertEqual(len({(a.x, a.y) for a in ants}), count)
                    self.assertTrue(all(war.map.open(a.x, a.y) for a in ants))
        with self.assertRaisesRegex(ValueError, "Starting ants"):
            War(7, starting_ants=65)

    def test_starting_size_is_seeded_inclusive_and_shared(self):
        outcomes = {starting_count(seed) for seed in range(256)}
        self.assertEqual(outcomes, set(range(24, 65)))
        for seed in (44, 57, 8, 204):
            auto = War(seed)
            fixed = War(seed, starting_ants=starting_count(seed))
            self.assertEqual([auto.population(i) for i in range(4)], [starting_count(seed)] * 4)
            signature = lambda war: [(a.x, a.y, a.ready, a.speed) for a in war.ants]
            self.assertEqual(signature(auto), signature(fixed))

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
        siege = war.forts[0].siege
        siege.owner, siege.ticks = 1, 83
        self.assertGreater(hypot(defender.x-x, defender.y-y), RING_RADIUS)
        war._fight()
        self.assertEqual(attacker.hp, MAX_HP - 1)
        self.assertEqual(attacker.hit_at, war.tick)
        self.assertGreater(hypot(attacker.x-x, attacker.y-y), RING_RADIUS)
        self.assertEqual(war.hit_marks[0].team, 1)
        war._capture_forts()
        self.assertEqual(siege.ticks, 0)
        self.assertEqual(war.knockback_breaks, [(90, 0, 83)])
        self.assertEqual(war.siege_cues, [SiegeCue(90, 0, "save")])
        self.assertEqual(war.forts[0].saved_at, war.tick)

    def test_near_siege_warns_once_and_departure_is_not_a_knockback_save(self):
        war = War(7)
        fort = war.forts[0]
        attacker = next(a for a in war.ants if a.colony["id"] == 1)
        attacker.x, attacker.y = fort.center
        war.ants = [attacker]
        for tick in range(1, HOLD_TICKS):
            war.tick = tick
            war._capture_forts()
        self.assertEqual(war.siege_cues, [SiegeCue(HOLD_TICKS-SIEGE_WARNING, 0, "warning")])
        self.assertEqual(fort.owner, 0)
        war.ants = []
        war.tick += 1
        war._capture_forts()
        self.assertEqual(len(war.siege_cues), 1)

    def test_defender_reentering_in_the_final_half_second_creates_a_save(self):
        war = War(2)
        fort = war.forts[0]
        attacker, defender = [next(a for a in war.ants if a.colony["id"] == i) for i in (1, 0)]
        attacker.x, attacker.y = defender.x, defender.y = fort.center
        fort.siege.owner, fort.siege.ticks = 1, HOLD_TICKS - 1
        war.ants = [attacker, defender]
        war.tick = 100
        war._capture_forts()
        self.assertEqual(fort.owner, 0)
        self.assertTrue(fort.siege.contested)
        self.assertEqual(fort.saved_at, 100)
        self.assertEqual(war.siege_cues, [SiegeCue(100, 0, "save")])

    def test_siege_audio_cues_land_on_corresponding_match_frames(self):
        events = (SiegeCue(60, 0, "warning"), SiegeCue(71, 0, "save"))
        with TemporaryDirectory() as d:
            base, mixed = Path(d)/"base.wav", Path(d)/"mixed.wav"
            soundtrack(base, 15)
            soundtrack(mixed, 15, siege_cues=events)
            with wave.open(str(base), "rb") as a, wave.open(str(mixed), "rb") as b:
                rate = a.getframerate()
                start = int((3 + (events[0].tick-1)/FPS) * rate)
                self.assertEqual(a.readframes(start), b.readframes(start))
                for event in events:
                    frame = int((3 + (event.tick-1)/FPS) * rate)
                    a.setpos(frame)
                    b.setpos(frame)
                    self.assertNotEqual(a.readframes(rate//10), b.readframes(rate//10))

    def _sparring_pair(self):
        war = War(7)
        war.map.tiles = [[0] * len(row) for row in war.cave]
        a, b = [next(ant for ant in war.ants if ant.colony["id"] == i) for i in (0, 1)]
        a.x, a.y, a.ready = 25, 48, 0
        b.x, b.y, b.ready = 25.55, 48, 99
        war.ants = [a, b]
        war.tick = 10
        return war, a, b

    def test_lifesteal_hits_80_percent_threshold_and_heals_only_the_striker(self):
        for roll, expected in ((.799, 3), (.8, 2)):
            with self.subTest(roll=roll):
                war, a, b = self._sparring_pair()
                a.hp = 2
                with patch.object(war.heal_rng, "random", return_value=roll) as chance:
                    war._fight()
                chance.assert_called_once()
                self.assertEqual((a.hp, b.hp), (expected, 3))
                self.assertEqual(a.healed_at == war.tick, expected == 3)
                self.assertLess(b.healed_at, war.tick)

    def test_lifesteal_cannot_overheal_or_heal_on_a_miss(self):
        war, a, b = self._sparring_pair()
        with patch.object(war.heal_rng, "random", return_value=0) as chance:
            war._fight()
            self.assertEqual(a.hp, MAX_HP)
            a.hp, a.ready = 2, 0
            b.x = a.x + 2
            war._fight()
            self.assertEqual(a.hp, 2)
            chance.assert_not_called()

    def test_lifesteal_from_a_kill_cannot_revive_a_dead_striker(self):
        war, a, b = self._sparring_pair()
        a.hp, b.hp = 2, 1
        with patch.object(war.heal_rng, "random", return_value=0):
            war._fight()
        self.assertEqual(war.ants, [a])
        self.assertEqual(a.hp, 3)

        war, a, b = self._sparring_pair()
        a.hp = b.hp = 1
        b.ready = 0
        with patch.object(war.heal_rng, "random", return_value=0) as chance:
            war._fight()
        chance.assert_not_called()
        self.assertEqual(war.ants, [])

    def test_lifesteal_stops_after_exactly_one_minute_of_live_play(self):
        for tick, hp in ((OVERTIME_TICK, 3), (OVERTIME_TICK + 1, 2)):
            with self.subTest(tick=tick):
                war, a, b = self._sparring_pair()
                war.tick, a.hp, b.ready = tick, 2, tick + 1
                with patch.object(war.heal_rng, "random", return_value=0) as chance:
                    war._fight()
                self.assertEqual(a.hp, hp)
                self.assertEqual(b.hp, MAX_HP - 1)  # The attack still lands in overtime.
                self.assertEqual(chance.call_count, int(tick == OVERTIME_TICK))

    def test_render_preplay_does_not_end_the_match_at_one_minute(self):
        class OvertimeMatch:
            tick = 0

            @property
            def finished(self):
                return self.tick >= OVERTIME_TICK + 15

            def step(self):
                self.tick += 1

        fake = OvertimeMatch()
        with patch("render_reel.War", return_value=fake):
            self.assertEqual(war_match_length(6), 62)
        self.assertEqual(fake.tick, OVERTIME_TICK + 15)

    def test_duel_raiders_push_the_nest_but_guards_stay_home(self):
        war = War(11, strategies=False)
        war.forts[2].owner = war.forts[3].owner = None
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
        seed = 7
        war = War(seed, starting_ants=14, lifesteal=0, rally=False, strategies=False,
                  adaptive_spawns=False, fortress_layout="compact")
        was_still_in = False
        for _ in range(53 * FPS):
            if war.finished:
                break
            war.step()
            self.assertTrue(all(war.map.open(a.x, a.y) for a in war.ants))
            if war.forts[0].owner != 0 and war.fort_count(0):
                self.assertNotIn(0, war.fallen)
                was_still_in = True
        self.assertLess(war.first_hit, 8 * FPS)
        self.assertIsNotNone(war.duel_at)
        self.assertEqual(len(war.leaders()), 1)
        self.assertTrue(was_still_in)
        self.assertEqual(war.fallen, set(range(4)) - set(war.leaders()))
        self.assertGreaterEqual(len(war.taken), 3)

    def test_last_stand_is_once_and_sends_two_guards_and_four_raiders(self):
        war = War(7)
        first = [a for a in war.ants if a.colony["id"] == 0][:3]
        rival = [a for a in war.ants if a.colony["id"] == 1][:6]
        war.ants = first + rival[:5]
        fort = war.forts[0]
        fort.siege.owner = 1
        fort.siege.ticks = RALLY_HOLD
        war._last_stands()
        self.assertFalse(war.rallies)  # 5 vs 3 isn't enough.
        war.ants.append(rival[-1])
        fort.siege.ticks -= 1
        war._last_stands()
        self.assertFalse(war.rallies)  # No rally for a fleeting intrusion.
        fort.siege.ticks = RALLY_HOLD
        war.forts[4].owner = 0
        war._last_stands()
        self.assertFalse(war.rallies)  # A second fort means it isn't a last stand.
        war.forts[4].owner = None
        clock = fort.next_spawn
        war._last_stands()
        event, = war.rallies
        self.assertEqual((event.team, event.fort), (0, 0))
        self.assertIn(event.target, (1, 2, 3))
        distances = {i: war.map.path_length(fort.center, war.forts[i].center)
                     for i in (1, 2, 3)}
        self.assertEqual(distances[event.target], min(distances.values()))
        recruits = war.ants[-RALLY_ANTS:]
        self.assertEqual(war.population(0), 3 + RALLY_ANTS)
        self.assertTrue(all(war.map.open(a.x, a.y) for a in recruits))
        self.assertEqual(sum(a.guard and a.garrison == 0 for a in recruits), 2)
        self.assertEqual(sum(a.rally_target == event.target for a in recruits), 4)
        self.assertEqual(fort.next_spawn, clock)
        war.ants = first + rival
        war._last_stands()
        self.assertEqual(len(war.rallies), 1)
        self.assertEqual(war.population(0), 3)

    def test_seeded_last_stand_reaches_the_counterattack_target(self):
        war = War(7, starting_ants=24, strategies=False, adaptive_spawns=False, fortress_layout="compact")
        for _ in range(18 * FPS):
            war.step()
        rally = next(event for event in war.rallies if event.team == 1)
        self.assertTrue(any(t > rally.tick and a == rally.team and f == rally.target
                            for t, a, _, f in war.taken))
        self.assertGreater(war.fort_count(rally.team), 1)
        self.assertNotIn(rally.team, war.fallen)

    def test_seeded_openings_change_by_seed_and_send_squads_to_different_sites(self):
        styles = set()
        for seed in range(10):
            war = War(seed)
            self.assertEqual(len(set(war.opening_styles)), len(war.teams))
            styles.add(war.opening_styles)
            for team, style in enumerate(war.opening_styles):
                ants = [a for a in war.ants if a.colony["id"] == team]
                orders = [a.opening for a in ants if not a.guard]
                self.assertTrue(all(a.opening is None for a in ants if a.guard))
                targets = {o.target for o in orders}
                self.assertGreaterEqual(len(targets), 2)
                self.assertNotIn(team, targets)
                for i in targets:
                    self.assertTrue(war.map.path(war.centers[team], war.forts[i].center))
                if style == "camps":
                    self.assertEqual(len(targets), 3)
                    self.assertTrue(all(not war.forts[i].home for i in targets))
                if style == "two_fronts":
                    self.assertTrue(all(war.forts[i].home for i in targets))
        self.assertGreater(len(styles), 2)
        self.assertEqual(set().union(*styles), set(STRATEGIES))
        self.assertEqual(War(7).opening_styles, War(7).opening_styles)

    def test_delayed_counter_waits_at_home_then_advances(self):
        war = next(w for seed in range(10) if "counter" in (w := War(seed)).opening_styles)
        team = war.opening_styles.index("counter")
        ant = next(a for a in war.ants if a.colony["id"] == team and a.opening and a.opening.wait)
        home = war.centers[team]
        destination = war.forts[ant.opening.target].center
        with patch.object(war.map, "waypoint", wraps=war.map.waypoint) as waypoint:
            war.tick = COUNTER_WAIT - 1
            war._movement(ant, {ant: home})
            tx, ty = waypoint.call_args.args[2:]
            self.assertLess(hypot(tx-home[0], ty-home[1]), 2)
            war.tick += 1
            war._movement(ant, {ant: home})
            tx, ty = waypoint.call_args.args[2:]
            self.assertLess(hypot(tx-destination[0], ty-destination[1]), 2)

    def test_seeded_tunnel_opens_real_floor_and_ants_use_the_shortcut(self):
        war = War(60, starting_ants=24, fortress_layout="compact")
        while not war.tunnel:
            self.assertLess(war.tick, war.tunnel_at + 1)
            war.step()
        tunnel = war.tunnel
        before = [row[:] for row in war.cave]
        a, b = tunnel.mouths
        old = war.map.path_length(a, b)
        self.assertTrue(all(war.cave[y][x] for x, y in tunnel.rock))
        for _ in range(CRACK_TICKS-1):
            war.step()
        self.assertIsNone(tunnel.opened_at)
        self.assertEqual(war.cave, before)
        war.step()
        self.assertEqual(tunnel.opened_at, tunnel.warned_at + CRACK_TICKS)
        new = war.map.path_length(a, b)
        self.assertGreaterEqual(old - new, 9)
        self.assertEqual({(x, y) for y, row in enumerate(war.cave)
                          for x, value in enumerate(row) if value != before[y][x]},
                         set(tunnel.rock))
        for _ in range(2 * FPS):
            war.step()
            if any((int(ant.x), int(ant.y)) in tunnel.rock for ant in war.ants):
                break
        else:
            self.fail("No ants used the seeded shortcut")

    def test_tunnels_are_optional_and_seeded(self):
        triggers = [scheduled_breach(seed) for seed in range(20)]
        self.assertTrue(any(t is None for t in triggers))
        self.assertTrue(any(t is not None for t in triggers))
        self.assertEqual(triggers, [scheduled_breach(seed) for seed in range(20)])
        self.assertIsNone(War(60, tunnels=False).tunnel_at)

    def test_fortress_spread_varies_in_auto_and_can_be_replayed_explicitly(self):
        caves = [WarMap(seed) for seed in range(16)]
        self.assertEqual({c.fortress_layout for c in caves}, set(FORTRESS_LAYOUTS))
        for seed, cave in enumerate(caves):
            replay = WarMap(seed, cave.fortress_layout)
            self.assertEqual((cave.starts, cave.camp_centers, cave.tiles),
                             (replay.starts, replay.camp_centers, replay.tiles))
            x, y = zip(*cave.starts)
            if cave.fortress_layout == "wide":
                self.assertGreaterEqual(max(y) - min(y), 46)
                self.assertGreaterEqual(max(x) - min(x), 29)
            if cave.fortress_layout == "staggered":
                rows = sorted(y)
                self.assertGreaterEqual(rows[-1] - rows[0], 49)
                self.assertTrue(all(b-a >= 11 for a, b in zip(rows, rows[1:])))
        with self.assertRaisesRegex(ValueError, "Unknown fortress layout"):
            WarMap(0, "invalid")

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
        index = len(war.teams)
        camp = war.forts[index]
        a, b = [next(ant for ant in war.ants if ant.colony["id"] == i) for i in (0, 1)]
        a.x, a.y = camp.center
        war.ants = [a, b]
        for _ in range(CAMP_HOLD - 1):
            war._capture_forts()
        self.assertIsNone(camp.owner)
        b.x, b.y = camp.center
        war._capture_forts()
        self.assertTrue(camp.siege.contested)
        self.assertEqual(camp.siege.ticks, 0)
        b.x, b.y = war.centers[1]
        for _ in range(CAMP_HOLD):
            war._capture_forts()
        self.assertEqual(camp.owner, 0)
        self.assertEqual(war.population(0), 1 + REINFORCEMENTS)
        recruits = [ant for ant in war.ants if ant not in (a, b)]
        self.assertTrue(all(war.map.open(ant.x, ant.y) for ant in recruits))
        self.assertEqual(sum(ant.garrison == index for ant in recruits), 2)
        self.assertEqual(war.fort_count(0), 2)
        # An empty territory remains owned; it isn't a disappearing pickup.
        war.ants = [b]
        for _ in range(CAMP_HOLD * 2):
            war._capture_forts()
        self.assertEqual(camp.owner, 0)
        self.assertEqual(len(war.recruited), 1)
        b.x, b.y = camp.center
        for _ in range(CAMP_HOLD):
            war._capture_forts()
        self.assertEqual(camp.owner, 1)
        self.assertEqual(war.fort_count(0), 1)
        self.assertEqual(war.fort_count(1), 2)
        self.assertEqual(war.population(1), 1 + REINFORCEMENTS)
        for _ in range(CAMP_HOLD * 2):
            war._capture_forts()
        self.assertEqual(war.population(1), 1 + REINFORCEMENTS)
        self.assertEqual(len(war.recruited), 2)
        self.assertEqual(war.recruited[-1][1:], (1, index, 0))

    def test_zero_ants_can_recover_until_its_last_fort_is_taken(self):
        war = War(11)
        home, camp = war.forts[0], war.forts[4]
        camp.owner = 0
        enemy = next(ant for ant in war.ants if ant.colony["id"] == 1)
        # Lose the starting fort with no other units alive.
        enemy.x, enemy.y = home.center
        war.ants = [enemy]
        for _ in range(HOLD_TICKS):
            war._capture_forts()
        self.assertEqual(home.owner, 1)
        self.assertIn(0, war.leaders())
        self.assertNotIn(0, war.fallen)
        self.assertEqual(war.population(0), 0)
        # Both the captured home and the camp spawn for their current owner.
        for tick in (SPAWN_INTERVAL, 2 * SPAWN_INTERVAL):
            war.tick = tick - 1
            war._spawn_reinforcements()
            war.tick = tick
            war._spawn_reinforcements()
        self.assertEqual(war.population(0), 6)
        self.assertTrue(all(hypot(a.x-camp.center[0], a.y-camp.center[1]) <= camp.radius
                            for a in war.ants if a.colony["id"] == 0))
        self.assertTrue(any(a.colony["id"] == 1 and a.garrison == 0 for a in war.ants))
        # An ant outside the final fort cannot keep its colony in the match.
        survivor = next(a for a in war.ants if a.colony["id"] == 0)
        survivor.x, survivor.y = war.forts[3].center
        enemy.x, enemy.y = camp.center
        war.ants = [enemy, survivor]
        for _ in range(CAMP_HOLD):
            war._capture_forts()
        self.assertEqual(camp.owner, 1)
        self.assertNotIn(0, war.leaders())
        self.assertIn(0, war.fallen)
        self.assertEqual(war.population(0), 0)

    def test_reinforcement_batches_taper_using_the_same_population_snapshot(self):
        war = War(7)
        home, camp = war.forts[0], war.forts[4]
        camp.owner = 0
        raiders = [a for a in war.ants if a.colony["id"] == 0 and not a.guard][:5]
        war.ants = [a for a in war.ants if a.colony["id"] != 0] + raiders
        for cycle, expected, population in ((1, 3, 11), (2, 2, 15), (3, 1, 17)):
            war.tick = SPAWN_INTERVAL * cycle - 1
            before = war.population(0)
            war._spawn_reinforcements()
            self.assertEqual(war.population(0), before)
            war.tick += 1
            war._spawn_reinforcements()
            self.assertEqual(war.population(0), population)
            self.assertEqual((home.spawned_count, camp.spawned_count), (expected, expected))
            self.assertEqual(home.next_spawn, war.tick + SPAWN_INTERVAL)
        self.assertEqual(sum(a.garrison == 0 for a in war.ants), 2)
        self.assertEqual(sum(a.garrison == 4 for a in war.ants), 2)
        self.assertTrue(all(war.map.open(a.x, a.y) for a in war.ants))

    def test_simultaneous_swap_does_not_eliminate_either_colony(self):
        war = War(2)
        a, b = [next(ant for ant in war.ants if ant.colony["id"] == i and ant.guard)
                for i in (0, 1)]
        home_a, home_b = war.forts[:2]
        a.x, a.y = home_b.center
        b.x, b.y = home_a.center
        war.ants = [a, b]
        for _ in range(HOLD_TICKS):
            war._capture_forts()
        self.assertEqual((home_a.owner, home_b.owner), (1, 0))
        self.assertEqual(war.leaders(), (0, 1, 2, 3))
        self.assertEqual(war.fallen, set())
        self.assertFalse(a.guard or b.guard)
        self.assertIsNone(a.garrison)
        self.assertEqual(war.fort_count(0), 1)


if __name__ == "__main__":
    unittest.main()
