from itertools import combinations
from math import cos, dist, sin
from random import Random
import unittest
from unittest.mock import patch

from reel_art import trail_colors
from reel_hybrid import HERO_HP, HERO_OPENING_DELAY, ORE_PER_VEIN, SENSOR_TURN, STAND_TICKS, VEINS, VEIN_SPACING, OreSiege, starting_worker_count
from reel_hybrid import HERO_FEAR_SPEED, HERO_FEAR_TICKS
from reel_hybrid import TRUCE_LEAD_TICKS, TRUCE_OPENING_DELAY, TRUCE_TICKS, Truce
from reel_timing import FPS
from reel_war import MAX_HP, RALLY_HOLD


class OreSiegeTests(unittest.TestCase):
    def test_base_speed_rises_by_ten_percent_without_changing_spawn_rng(self):
        with patch.object(OreSiege, "movement_scale", 1.0):
            original = OreSiege(47)
            original._spawn_worker(0, 0, phase=.25)
            original._spawn(0, guard=False)
            original._spawn(0, guard=True)
        faster = OreSiege(47)
        faster._spawn_worker(0, 0, phase=.25)
        faster._spawn(0, guard=False)
        faster._spawn(0, guard=True)
        self.assertEqual(len(faster.ants), len(original.ants))
        self.assertEqual(faster.rng.getstate(), original.rng.getstate())
        self.assertEqual(faster.economy_rng.getstate(), original.economy_rng.getstate())
        for old,new in zip(original.ants, faster.ants):
            self.assertEqual((old.x,old.y,old.ready), (new.x,new.y,new.ready))
            self.assertAlmostEqual(new.speed, old.speed*1.10)

    def test_opening_crews_and_walkable_ore(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                match = OreSiege(seed)
                homes = [f for f in match.forts if f.home]
                camps = [f for f in match.forts if not f.home]
                self.assertEqual(len(homes), 4)
                self.assertEqual(len(camps), 5)
                self.assertTrue(all(camp.owner is None for camp in camps))
                self.assertEqual(len(match.food), 12)
                self.assertEqual(len(match.food), VEINS)
                sites = [ore["position"] for ore in match.food]
                self.assertTrue(all(dist(a, b) >= VEIN_SPACING
                                    for a, b in combinations(sites, 2)))
                self.assertTrue(all(dist((x+.5, y+.5), fort.center) >= 10
                                    for x, y in sites for fort in homes))
                self.assertTrue(all(dist((x+.5, y+.5), camp.center) >= camp.radius+1
                                    for x, y in sites for camp in camps))
                self.assertTrue(all(match._visible_vein(ant.x, ant.y) is None
                                    for ant in match.ants))
                self.assertGreater(max(x for x, _ in sites)-min(x for x, _ in sites), 20)
                self.assertGreater(max(y for _, y in sites)-min(y for _, y in sites), 30)
                self.assertEqual(len({(a.x, a.y) for a in match.ants}), 4*match.starting_workers)
                self.assertTrue(all(match.map.open(a.x, a.y) for a in match.ants))
                for team in match.leaders():
                    self.assertEqual(match.population(team), match.starting_workers)
                    self.assertEqual(match.warriors(team), 0)
                for ore in match.food:
                    self.assertEqual(ore["value"], ORE_PER_VEIN)
                    self.assertTrue(match.map.path(match.centers[0], ore["position"]))

    def test_seeded_worker_roll_is_shared_replayable_and_inclusive(self):
        counts = [starting_worker_count(seed) for seed in range(100)]
        self.assertEqual(set(counts), set(range(16, 33)))
        for seed in (41, 42, 89):
            first, second = OreSiege(seed), OreSiege(seed)
            self.assertEqual(first.starting_workers, counts[seed])
            self.assertEqual(second.starting_workers, counts[seed])
            self.assertEqual([first.population(i) for i in first.leaders()], [counts[seed]]*4)
            self.assertEqual([(a.x, a.y) for a in first.ants], [(a.x, a.y) for a in second.ants])
        self.assertEqual(starting_worker_count(42, 16), 16)
        self.assertEqual(starting_worker_count(42, 32), 32)

    def test_doubled_opening_spawns_only_workers_on_open_ground(self):
        for layout in ("compact", "wide", "staggered"):
            trial = OreSiege(42, fortress_layout=layout, starting_workers=32)
            default = OreSiege(42, fortress_layout=layout)
            self.assertEqual(trial.cave, default.cave)
            self.assertEqual(trial.food, default.food)
            self.assertEqual(len(trial.ants), 128)
            self.assertEqual(len({(a.x, a.y) for a in trial.ants}), 128)
            for i in trial.leaders():
                self.assertEqual(trial.population(i), 32)
                self.assertEqual(trial.warriors(i), 0)
            for ant in trial.ants:
                self.assertTrue(trial.map.open(ant.x, ant.y))
                self.assertIsNone(trial._visible_vein(ant.x, ant.y))
        for invalid in (0, 33):
            with self.assertRaises(ValueError):
                OreSiege(42, starting_workers=invalid)

    def test_undiscovered_ore_cannot_steer_a_worker_at_a_distance(self):
        with_ore = OreSiege(89, starting_workers=16)
        without_ore = OreSiege(89, starting_workers=16)
        without_ore.food = []
        a, b = with_ore.ants[0], without_ore.ants[0]
        self.assertIsNone(with_ore._visible_vein(a.x, a.y))
        for _ in range(5):
            a.x, a.y = with_ore._movement(a, {a: (a.x, a.y)})
            b.x, b.y = without_ore._movement(b, {b: (b.x, b.y)})
            self.assertEqual((a.x, a.y, a.angle), (b.x, b.y, b.angle))
            self.assertIsNone(a.site)
        x, y = with_ore._ore_point(with_ore.food[0])
        self.assertEqual(with_ore._visible_vein(x, y), 0)
        with patch.object(with_ore.map, "clear", return_value=False):
            self.assertIsNone(with_ore._visible_vein(x+.8, y))

    def test_workers_follow_only_their_colonys_scent(self):
        match = OreSiege(89, starting_workers=16)
        scout = match.ants[0]
        x, y = match.centers[0]
        x, y = x+.5, y+.5
        gx, gy = int(x+2.8*cos(SENSOR_TURN)), int(y-2.8*sin(SENSOR_TURN))
        rival_grid = match.maps[1]
        rival_grid[gy, gx] = 120
        scout.angle = 0
        match.economy_rng = Random(1)
        no_scent = match._explore(scout, x, y)
        scout.angle = 0
        match.economy_rng = Random(1)
        match.maps[0][gy, gx] = 120
        with_scent = match._explore(scout, x, y)
        self.assertGreater(no_scent[1], y)
        self.assertLess(with_scent[1], y)

    def test_ore_siege_overlay_strengthens_trails_in_the_owners_color(self):
        match = OreSiege(89, starting_workers=16)
        x, y = 5, 7
        match.maps[0][y, x] = 47
        base = trail_colors(match.maps, match.teams)
        bright = trail_colors(match.maps, match.teams, bright=True)
        self.assertGreater(int(bright[x, y].sum()), int(base[x, y].sum()) * 2)
        self.assertFalse(bright[x+1, y].any())
        match.maps[1][y, x] = 30
        overlap = trail_colors(match.maps, match.teams, bright=True)
        self.assertEqual(overlap[x, y].tolist(), bright[x, y].tolist())

    def test_only_carrying_workers_lay_scent_and_it_fades(self):
        match = OreSiege(89, starting_workers=16)
        scout = match.ants[0]
        positions = {scout: (scout.x, scout.y)}
        grid = match.maps[0]
        match._movement(scout, positions)
        self.assertEqual(float(grid.sum()), 0)
        scout.cargo = True
        match._movement(scout, positions)
        before = float(grid.sum())
        self.assertGreater(before, 0)
        match._movement(scout, positions)
        self.assertEqual(float(grid.sum()), before)
        match._spawn_reinforcements()
        self.assertLess(float(grid.sum()), before)
        self.assertFalse(match.maps[1].any())

    def test_cargo_converts_once_and_only_at_a_held_fort(self):
        match = OreSiege(89, starting_workers=16)
        worker = next(a for a in match.ants if a.colony["id"] == 0)
        self.assertFalse(match._deliver(worker, 0))
        worker.cargo = True
        self.assertFalse(match._deliver(worker, 1))
        self.assertTrue(worker.cargo)
        self.assertTrue(match._deliver(worker, 0))
        self.assertFalse(match._deliver(worker, 0))
        self.assertEqual(match.ore_delivered[0], 1)
        self.assertEqual(match.warriors(0), 1)
        warrior = match.ants[-1]
        self.assertFalse(warrior.guard)
        self.assertIsNotNone(match.targets[warrior.colony["id"]])

    def test_workers_cannot_fight_or_capture(self):
        match = OreSiege(89, starting_workers=16)
        rival = next(a for a in match.ants if a.colony["id"] == 1)
        rival.x, rival.y = match.forts[0].center
        own = match.ants[0]
        own.x, own.y = rival.x, rival.y
        match.tick = FPS
        match._fight()
        match._capture_forts()
        self.assertFalse(match.hit_marks)
        self.assertEqual(match.forts[0].siege.ticks, 0)

    def test_worker_loss_replacement_never_creates_warriors(self):
        match = OreSiege(89, starting_workers=16)
        match.ants[:] = [a for a in match.ants if a.colony["id"] != 0]
        match.tick = 4*FPS
        match._spawn_reinforcements()
        self.assertEqual(match.population(0), 1)
        self.assertEqual(match.warriors(0), 0)
        self.assertEqual(sum(match.ore_delivered), 0)

    def test_cap_gives_even_a_multi_fort_colony_only_one_worker_per_interval(self):
        match = OreSiege(89, starting_workers=16)
        match.forts[1].owner = 0
        match.ants[:] = [a for a in match.ants if a.colony["id"] != 1]
        for tick, extra in ((4*FPS-1, 0), (4*FPS, 1), (8*FPS, 2)):
            match.tick = tick
            match._spawn_reinforcements()
            self.assertEqual([match.population(i) for i in range(4)],
                             [16+extra, 0, 16+extra, 16+extra])
            self.assertTrue(all(a.worker for a in match.ants))
        self.assertFalse(match.births)
        self.assertEqual(sum(match.ore_delivered), 0)

    def test_last_stand_heals_existing_fighters_and_doubles_hits_once(self):
        match = OreSiege(89, starting_workers=16, territory_damage=False)
        match._spawn(0, guard=False)
        fighter = match.ants[-1]
        fighter.hp = 1
        for _ in range(2):
            match._spawn(1, guard=False)
        self.assertEqual(match._strike_damage(fighter), 1)
        fort = match.forts[0]
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD-1
        match.tick = 100
        match._last_stands()
        self.assertFalse(match.last_stands)
        fort.siege.ticks = RALLY_HOLD
        before = tuple(match.ants)
        match._last_stands()
        self.assertEqual(tuple(match.ants[:-10]), before)
        self.assertEqual(match.last_stands, [(100, 0, 0, 1)])
        guards = tuple(match.stand_guards)
        self.assertEqual(len(guards), 10)
        self.assertEqual(len({(a.x,a.y) for a in guards}), 10)
        for a in guards:
            self.assertIn(a,match.ants)
            self.assertTrue(a.guard and match.map.open(a.x,a.y))
            self.assertEqual((a.colony["id"],a.garrison,a.hp,a.max_hp),(0,0,4*MAX_HP,4*MAX_HP))
            self.assertLessEqual(dist((a.x,a.y),fort.center),fort.radius)
        self.assertEqual((fighter.hp, fighter.surge_until), (MAX_HP, 100+STAND_TICKS))
        self.assertEqual(match._strike_damage(fighter), 2)
        self.assertEqual(match._strike_damage(match.ants[-1]), 1)
        match._spawn(0, guard=False)
        self.assertEqual(match._strike_damage(match.ants[-1]), 1)
        match.tick = 101+STAND_TICKS
        self.assertEqual(match._strike_damage(fighter), 1)
        match._last_stands()
        self.assertEqual(len(match.last_stands), 1)

    def test_last_stand_wave_pushes_all_nearby_enemy_roles_without_damage(self):
        match = OreSiege(89, starting_workers=16)
        fort = match.forts[0]
        x, y = fort.center
        ally = next(a for a in match.ants if a.colony["id"] == 0)
        ally.x, ally.y = x+.1, y
        worker = next(a for a in match.ants if a.colony["id"] == 2)
        worker.x, worker.y = x, y-1
        match._spawn(1, guard=False)
        foe = match.ants[-1]
        foe.x, foe.y = x+1, y
        match._spawn(1, guard=False)
        distant = match.ants[-1]
        distant_position = distant.x, distant.y
        match._spawn(0, guard=False)
        match.tick = 100
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        before = (len(match.ants), worker.hp, foe.hp)
        match._last_stands()
        self.assertGreater(dist((foe.x, foe.y), (x, y)), fort.radius)
        self.assertGreater(dist((worker.x, worker.y), (x, y)), fort.radius)
        self.assertEqual((ally.x, ally.y), (x+.1, y))
        self.assertEqual((distant.x, distant.y), distant_position)
        self.assertEqual((len(match.ants), worker.hp, foe.hp), (before[0]+10,*before[1:]))
        self.assertEqual(match.stand_waves, [(100, 0, 0, 2, 2)])
        match.tick += 1
        match._last_stands()
        self.assertEqual(len(match.stand_waves), 1)

    def test_last_stand_guards_stay_beyond_the_buff_with_current_health(self):
        match = OreSiege(89,starting_workers=16)
        fort = match.forts[0]
        fort.siege.owner = 1
        match.tick = 100
        match._spawn_stand_guards(0)
        guards = set(match.stand_guards)
        wounded = next(iter(guards))
        wounded.hp = 9
        match.tick = 101+STAND_TICKS
        match.step()
        self.assertTrue(guards.issubset(match.ants))
        self.assertEqual(set(match.stand_guards),guards)
        self.assertEqual((wounded.hp,wounded.max_hp),(9,4*MAX_HP))
        self.assertFalse(match.noncombat_defeats)

    def test_stand_guards_are_removed_normally_when_killed(self):
        match = OreSiege(89,starting_workers=16)
        match.forts[0].siege.owner = 1
        match._spawn_stand_guards(0)
        dead = next(iter(match.stand_guards))
        match.ants.remove(dead)
        match.step()
        self.assertNotIn(dead,match.stand_guards)
        self.assertEqual(len(match.stand_guards),9)

    def test_last_stand_wave_does_not_push_through_a_wall(self):
        match = OreSiege(89, starting_workers=16)
        fort = match.forts[0]
        x, y = fort.center
        enemy = next(a for a in match.ants if a.colony["id"] == 1)
        enemy.x, enemy.y = x+1.15, y+.25
        match.cave[int(y)][int(x)+2] = 1
        match._stand_shockwave(0)
        self.assertGreater(enemy.x, x+1.15)
        self.assertLess(enemy.x, x+2)
        self.assertTrue(match.map.open(enemy.x, enemy.y))
        self.assertEqual(enemy.hp, 3)

    def test_empowered_warrior_actually_deals_two_damage(self):
        match = OreSiege(89, starting_workers=16, territory_damage=False)
        match._spawn(0, guard=False)
        attacker = match.ants[-1]
        match._spawn(1, guard=False)
        defender = match.ants[-1]
        attacker.x, attacker.y = match.forts[0].center
        defender.x, defender.y = attacker.x+.3, attacker.y
        match.tick = 11
        defender.ready = 100
        attacker.surge_until = 20
        match._fight()
        self.assertEqual(defender.hp, MAX_HP-2)

    def test_owned_ring_damage_and_capture_follow_current_owner(self):
        match = OreSiege(89, starting_workers=16)
        match._spawn(0, guard=False)
        ant = match.ants[-1]
        home, camp = match.forts[0], match.forts[4]
        match.tick = 100
        ant.x, ant.y = home.center
        self.assertEqual(match._strike_damage(ant), 2)
        ant.x += home.radius + .01
        self.assertEqual(match._strike_damage(ant), 1)
        ant.x, ant.y = camp.center
        self.assertEqual(match._strike_damage(ant), 1)
        camp.owner = 0
        self.assertEqual(match._strike_damage(ant), 2)
        camp.owner = 1
        self.assertEqual(match._strike_damage(ant), 1)

    def test_in_territory_last_stand_deals_four_and_one_shots_full_health(self):
        match = OreSiege(89, starting_workers=16)
        for team in (0, 1):
            match._spawn(team, guard=False)
        attacker, defender = match.ants[-2:]
        attacker.x, attacker.y = match.forts[0].center
        defender.x, defender.y = attacker.x+.3, attacker.y
        match.tick = 11
        defender.ready = 100
        attacker.surge_until = 20
        match._fight()
        self.assertNotIn(defender, match.ants)
        self.assertEqual(match.first_territory_hits[4], (11, 0))

    def test_last_stand_requires_one_site_and_a_two_to_one_deficit(self):
        match = OreSiege(89, starting_workers=16)
        match._spawn(0, guard=False)
        match._spawn(1, guard=False)
        fort = match.forts[0]
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        match.tick = 100
        match._last_stands()
        self.assertFalse(match.last_stands)
        match._spawn(1, guard=False)
        match.forts[4].owner = 0
        match._last_stands()
        self.assertFalse(match.last_stands)
        match.forts[4].owner = 2
        match.last_stand_enabled = False
        match._last_stands()
        self.assertFalse(match.last_stands)

    def test_experimental_forts_spawn_for_their_current_owners(self):
        match = OreSiege(89, starting_workers=16, fort_workers=True)
        match.tick = 4*FPS-1
        match._spawn_reinforcements()
        self.assertEqual([match.population(i) for i in range(4)], [16]*4)
        match.tick = 4*FPS
        match._spawn_reinforcements()
        self.assertEqual([match.population(i) for i in range(4)], [17]*4)
        # Capture the second fort and remove its eliminated colony.
        match.forts[1].owner = 0
        match.ants[:] = [a for a in match.ants if a.colony["id"] != 1]
        before = set(match.ants)
        match.tick = 8*FPS
        match._spawn_reinforcements()
        self.assertEqual([match.population(i) for i in range(4)], [19, 0, 18, 18])
        born = [ant for ant in match.ants if ant not in before]
        new_owner_workers = [a for a in born if a.colony["id"] == 0]
        self.assertTrue(all(a.worker for a in born))
        self.assertTrue(all(any(dist((a.x, a.y), match.forts[j].center) < 2
                                    for a in new_owner_workers) for j in (0, 1)))
        self.assertFalse(match.births)
        self.assertEqual(sum(match.ore_delivered), 0)

    def test_camp_capture_and_recapture_each_spawn_four_workers_only(self):
        match = OreSiege(89, starting_workers=16)
        camp = match.forts[4]
        for team in (0, 1, 0):
            match.ants[:] = [ant for ant in match.ants if ant.worker]
            match._spawn(team, guard=False)
            raider = match.ants[-1]
            raider.x, raider.y = camp.center
            before = set(match.ants)
            for _ in range(camp.hold):
                match.tick += 1
                match._capture_forts()
            born = [ant for ant in match.ants if ant not in before]
            self.assertEqual(camp.owner, team)
            self.assertEqual(len(born), 4)
            self.assertTrue(all(ant.worker and ant.colony["id"] == team for ant in born))
            self.assertEqual(match.warriors(team), 1)
            self.assertEqual(camp.spawned_count, 4)
        self.assertFalse(match.births)
        self.assertEqual(sum(match.ore_delivered), 0)

    def test_only_last_held_site_converts_living_ants_with_roles_intact(self):
        match = OreSiege(89, starting_workers=16, convert_survivors=True)
        camp = match.forts[4]
        camp.owner = 1
        match._spawn(0, guard=False)
        raider = match.ants[-1]
        match._spawn(1, guard=False)
        rival = match.ants[-1]
        worker = next(a for a in match.ants if a.worker and a.colony["id"] == 1)
        worker.hp, worker.cargo = 2, True
        worker.site, worker.dig_ticks = 0, 12
        worker.scent_steps, worker.scent_cell = 4, (5, 5)

        safe = next((x+.5, y+.5) for x, y in sorted(match.map._routes_to(camp.center))
                    if all(dist((x+.5, y+.5), f.center) > f.radius+1 for f in match.forts))

        def capture(index):
            fort = match.forts[index]
            raider.x, raider.y = fort.center
            # Keep the surviving warrior outside the capture zone.
            rival.x, rival.y = safe
            for _ in range(fort.hold):
                match.tick += 1
                match._capture_forts()
            self.assertEqual(fort.owner, 0)

        capture(1)
        self.assertEqual(rival.colony["id"], 1)
        self.assertFalse(match.conversions)
        rival.camp_target, rival.hp = 5, 2
        capture(4)
        self.assertIn(1, match.fallen)
        self.assertIs(rival.colony, match.nests[0])
        self.assertIs(worker.colony, match.nests[0])
        self.assertTrue(worker.cargo)
        self.assertTrue(worker.worker)
        self.assertEqual((worker.hp, rival.hp), (2, 2))
        self.assertIsNone(worker.site)
        self.assertEqual((worker.scent_steps, worker.scent_cell), (0, None))
        self.assertIsNone(rival.camp_target)
        self.assertEqual(match.conversions, [(match.tick, 0, 1, 16, 1)])
        self.assertFalse(match.births)

    def test_simultaneous_final_losses_choose_home_fort_captor(self):
        match = OreSiege(89, starting_workers=16, convert_survivors=True)
        camp = match.forts[4]
        camp.owner = 1
        worker = next(a for a in match.ants if a.worker and a.colony["id"] == 1)
        for team, index in ((0, 1), (2, 4)):
            fort = match.forts[index]
            match._spawn(team, guard=False)
            match.ants[-1].x, match.ants[-1].y = fort.center
            fort.siege.owner = team
            fort.siege.ticks = fort.hold - 1
        match.tick += 1
        match._capture_forts()
        self.assertEqual((match.forts[1].owner, camp.owner), (0, 2))
        self.assertIs(worker.colony, match.nests[0])

    def test_hero_arrives_once_for_an_outnumbered_last_site(self):
        match = OreSiege(89, hero_event=True)
        fort = match.forts[0]
        match.tick = HERO_OPENING_DELAY
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        for _ in range(9):
            match._spawn(1, guard=False)
        match._maybe_spawn_hero()
        self.assertIsNone(match.hero_arrival)
        match._spawn(1, guard=False)
        match.forts[4].owner = 0
        match._maybe_spawn_hero()
        self.assertIsNone(match.hero_arrival)
        match.forts[4].owner = None
        match._maybe_spawn_hero()
        hero = match.ants[-1]
        self.assertEqual(match.hero_arrival, (match.tick, 0, 0, 0, 10))
        self.assertEqual(hero.hp,HERO_HP)
        self.assertIs(hero.is_hero,True)
        self.assertFalse(hero.worker)
        self.assertAlmostEqual(hero.speed, .297)
        self.assertFalse(match.births)
        match._maybe_spawn_hero()
        self.assertEqual(sum(bool(a.is_hero) for a in match.ants), 1)
        # Pass the old lifetime with no combat kill in play. Hero identity,
        # current wounds, and the once-per-match gate all survive the clock.
        match.ants[:] = [a for a in match.ants if a.worker or a is hero]
        hero.hp = 11
        match.tick += 18*FPS
        match.step()
        self.assertIn(hero,match.ants)
        self.assertIsNone(match.hero_exit)
        self.assertEqual((hero.hp,hero.max_hp,match._strike_damage(hero)),(11,HERO_HP,4))
        match._maybe_spawn_hero()
        self.assertEqual(sum(a.is_hero for a in match.ants),1)

    def test_hero_panics_both_colonies_once_and_resumes_after_three_seconds(self):
        match = OreSiege(89, hero_event=True, last_stand=False)
        fort = match.forts[0]
        cx, cy = fort.center
        match.tick = HERO_OPENING_DELAY
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        for _ in range(10):
            match._spawn(1, guard=False)
        attacker = match.ants[-1]
        attacker.x, attacker.y, attacker.ready = cx+1, cy, 0
        worker = next(a for a in match.ants if a.worker and a.colony["id"] == 0)
        worker.x, worker.y, worker.cargo = cx, cy-.2, True
        outsider = match.ants[-2]
        outsider.x, outsider.y = cx+fort.radius+.01, cy
        match._maybe_spawn_hero()
        spawn = match.tick
        hero = match.hero_unit

        self.assertIn(attacker, match.hero_fear_routes)
        self.assertIn(worker, match.hero_fear_routes)
        self.assertNotIn(outsider, match.hero_fear_routes)
        self.assertNotIn(hero, match.hero_fear_routes)
        self.assertEqual(match.hero_fear_until-spawn, 3*FPS)
        self.assertEqual(match._siege_occupants(fort), {0})
        attacker.x = cx+.6
        self.assertFalse(any(attacker in hitters for hitters in match._select_strikes().values()))
        match._mine_workers()
        self.assertTrue(worker.cargo)

        for ant in (attacker, worker):
            x, y = ant.x, ant.y
            nx, ny = match._movement(ant, {ant: (x, y)})
            self.assertGreater(dist((nx, ny), (cx, cy)), dist((x, y), (cx, cy)))
            self.assertAlmostEqual(dist((nx, ny), (x, y)), ant.speed*HERO_FEAR_SPEED)
            self.assertTrue(match.map.clear(x, y, nx, ny))

        # Entering after the spawn must not add an ant to the original pulse.
        outsider.x, outsider.y = fort.center
        match.tick = spawn + HERO_FEAR_TICKS-1
        match.step()
        self.assertIn(attacker, match.hero_fear_routes)
        self.assertNotIn(outsider, match.hero_fear_routes)
        match.step()
        self.assertEqual(match.tick, spawn + HERO_FEAR_TICKS+1)
        self.assertFalse(match.hero_fear_routes)

    def test_hero_fear_weaves_diverge_and_are_seed_replayable(self):
        def retreat():
            match = OreSiege(89, hero_event=True)
            fort = match.forts[0]
            cx, cy = fort.center
            match.tick = HERO_OPENING_DELAY
            fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
            for _ in range(10):
                match._spawn(1, guard=False)
            first, second = match.ants[-2:]
            for ant in (first, second):
                ant.x, ant.y, ant.angle, ant.speed = cx+1, cy, 0., .21
            match._maybe_spawn_hero()
            self.assertNotEqual(match.hero_fear_weaves[first], match.hero_fear_weaves[second])
            for ant in (first, second):
                bends = [match.hero_fear_weaves[ant].turn(age) for age in range(HERO_FEAR_TICKS)]
                self.assertLess(min(bends), -.35)
                self.assertGreater(max(bends), .35)
            result = []
            for _ in range(25):
                match.tick += 1
                poses = []
                for ant in (first, second):
                    x, y = ant.x, ant.y
                    ant.x, ant.y = match._movement(ant, {ant: (x, y)})
                    self.assertTrue(match.map.clear(x, y, ant.x, ant.y))
                    poses.append((ant.x, ant.y))
                result.append(tuple(poses))
            self.assertGreater(max(dist(a, b) for a, b in result), .70)
            for x, y in result[-1]:
                self.assertGreater(dist((x, y), (cx, cy)), 2.)
            return result

        self.assertEqual(retreat(), retreat())

    def test_hero_hits_three_enemies_and_no_more(self):
        match = OreSiege(89, hero_event=True)
        match.tick = HERO_OPENING_DELAY
        fort = match.forts[0]
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        for _ in range(10):
            match._spawn(1, guard=False)
        match._maybe_spawn_hero()
        hero = match.ants[-1]
        victims = [a for a in match.ants if not a.worker and a.colony["id"] == 1][:4]
        for n, victim in enumerate(victims):
            victim.x, victim.y = hero.x+.4+n*.2, hero.y
            victim.ready = match.tick+60
        hero.ready = match.tick
        match._fight()
        self.assertTrue(all(a not in match.ants for a in victims[:3]))
        self.assertIn(victims[3], match.ants)
        self.assertEqual(len(match.hero_defeats), 3)
        self.assertEqual(list(match.hero_impacts),
                         [(match.tick, 0, (a.x, a.y)) for a in victims[:3]])

    def test_hero_killed_in_combat_records_the_final_position(self):
        match = OreSiege(89, hero_event=True, last_stand=False)
        fort = match.forts[0]
        match.tick = HERO_OPENING_DELAY
        fort.siege.owner, fort.siege.ticks = 1, RALLY_HOLD
        for _ in range(10):
            match._spawn(1, guard=False)
        foe = match.ants[-1]
        match._maybe_spawn_hero()
        hero = match.hero_unit
        hero.hp = 1
        foe.x, foe.y = hero.x+.4, hero.y
        foe.ready = match.tick
        with patch.object(match, "_movement", side_effect=lambda ant, positions, duel: positions[ant]):
            match.step()
        self.assertNotIn(hero, match.ants)
        self.assertEqual(match.hero_exit, (match.tick, 0, (hero.x, hero.y)))

    def test_truce_default_is_seeded_and_has_explicit_overrides(self):
        for seed, expected in ((6, True), (7, False)):
            with self.subTest(seed=seed):
                self.assertIs(OreSiege(seed).truce_event, expected)
                self.assertIs(OreSiege(seed, starting_workers=16, hero_event=True).truce_event, expected)
                self.assertTrue(OreSiege(seed, truce_event=True).truce_event)
                self.assertFalse(OreSiege(seed, truce_event=False).truce_event)
        match = OreSiege(7)
        for team, count in ((0, 16), (1, 6), (2, 8)):
            for _ in range(count):
                match._spawn(team, guard=False)
        for elapsed in range(TRUCE_LEAD_TICKS+2):
            match.tick = TRUCE_OPENING_DELAY+elapsed
            match._maybe_start_truce()
        self.assertIsNone(match.truce)

    def test_a_sustained_lead_creates_one_truce_and_points_both_at_leader(self):
        match = OreSiege(89, truce_event=True)
        for team, count in ((0, 16), (1, 6), (2, 8), (3, 2)):
            for _ in range(count):
                match._spawn(team, guard=False)
        match.tick = TRUCE_OPENING_DELAY
        match._maybe_start_truce()
        self.assertIsNone(match.truce)
        match.tick += TRUCE_LEAD_TICKS
        match._maybe_start_truce()
        self.assertEqual(match.truce.allies, (1, 2))
        self.assertEqual(match.truce.leader, 0)
        self.assertEqual(match.truce.armies, (6, 8, 16))
        self.assertEqual([match.forts[match.targets[i]].owner for i in (1, 2)], [0, 0])
        match.tick += TRUCE_TICKS
        match.step()
        self.assertIsNone(match._ally(1))
        self.assertEqual(match.truce_ended, match.truce.tick+TRUCE_TICKS)
        match._maybe_start_truce()
        self.assertEqual(match.truce_ended, match.truce.tick+TRUCE_TICKS)

    def test_truce_stops_friendly_strikes_and_can_jointly_hold_or_capture(self):
        match = OreSiege(89)
        match.lifesteal = 0
        match.tick = 100
        match.truce = Truce(100, (0, 1), 2, (6, 7, 18))
        for team in (0, 1):
            match._spawn(team, guard=False)
        a, b = match.ants[-2:]
        a.x, a.y = match.forts[0].center
        b.x, b.y = a.x+.3, a.y
        a.ready = b.ready = 0
        match._fight()
        self.assertEqual((a.hp, b.hp), (MAX_HP, MAX_HP))
        self.assertEqual(match._siege_occupants(match.forts[0]), {0})
        camp = match.forts[4]
        a.x, a.y = camp.center
        b.x, b.y = a.x+.3, a.y
        camp.siege.owner = 1
        self.assertEqual(match._siege_occupants(camp), {1})
        match._end_truce()
        self.assertEqual(match._siege_occupants(camp), {0, 1})
        match._fight()
        self.assertLess(a.hp, MAX_HP)
        self.assertLess(b.hp, MAX_HP)

    def test_sample_finishes_and_every_delivery_has_a_warrior_birth(self):
        match = OreSiege(41, starting_workers=16)
        for _ in range(120*FPS):
            match.step()
            if match.finished:
                break
        self.assertTrue(match.finished)
        self.assertEqual(len(match.leaders()), 1)
        self.assertEqual([sum(team == i for _, team, _ in match.births) for i in range(4)],
                         match.ore_delivered)
        self.assertTrue(all(count > 0 for count in match.ore_delivered))
        self.assertEqual(len(match.fallen), 3)
