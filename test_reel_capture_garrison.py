"""Capture garrisons reuse living warriors without touching the economy."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from reel_hybrid import CAPTURE_GARRISON_TICKS, OreSiege
from reel_war import Siege
from reel_timing import FPS
from render_reel import main, render


class GarrisonTests(unittest.TestCase):
    def build(self, *, enabled=True):
        race = OreSiege(89, starting_workers=4, trapped_nest=False,
                        capture_ore_cooldown=True, capture_garrison=enabled)
        race.tick = 100
        return race

    def warriors(self, race, site, team, count):
        x, y = race.forts[site].center
        result = []
        for i in range(count):
            race._spawn(team, guard=False, angle=0)
            ant = race.ants[-1]
            ant.x, ant.y = x+i/16, y
            result.append(ant)
        return result

    def capture(self, race, site, team):
        fort = race.forts[site]
        fort.siege = Siege(team, fort.hold-1)
        with patch.object(race, "_siege_occupants", side_effect=lambda f: {team} if f is fort else set()):
            race._capture_forts()
        self.assertEqual(fort.owner, team)

    def test_enemy_transfer_reserves_at_most_four_existing_warriors(self):
        race = self.build()
        race.forts[4].owner = 1  # Rival keeps a camp; the home loss is not an elimination.
        ants = self.warriors(race, 1, 0, 12)
        ants[0].is_hero = True
        ants[1].garrison, ants[1].guard = 0, True
        population = list(race.ants)
        births = list(race.births)
        self.capture(race, 1, 0)
        self.assertEqual(race.ants, population)
        self.assertEqual(set(race.capture_guards), set(ants[2:6]))
        self.assertEqual(race.garrison_assignments, [(100, 1, 0, 4)])
        self.assertTrue(all(a.garrison == 1 and a.guard for a in ants[2:6]))
        self.assertEqual(race.births, births)
        self.assertEqual(race._ore_open_at[1], 100+8*FPS)

    def test_small_capture_releases_survivor_and_prunes_dead(self):
        race = self.build()
        race.forts[4].owner = 1
        ants = self.warriors(race, 4, 0, 5)
        self.capture(race, 4, 0)
        self.assertEqual(set(race.capture_guards), set(ants[:2]))
        race.ants.remove(ants[0])
        race.tick += CAPTURE_GARRISON_TICKS-1
        race._release_capture_guards()
        self.assertEqual(set(race.capture_guards), {ants[1]})
        race.tick += 1
        race._release_capture_guards()
        self.assertFalse(race.capture_guards)
        self.assertIn(ants[1], race.ants)
        self.assertIsNone(ants[1].garrison)
        self.assertFalse(ants[1].guard)

    def test_lost_or_ruined_site_releases_without_resetting_health(self):
        for new_owner in (1, None):
            with self.subTest(new_owner=new_owner):
                race = self.build()
                self.warriors(race, 4, 0, 3)
                race.forts[4].owner = 1
                self.capture(race, 4, 0)
                ant = next(iter(race.capture_guards))
                ant.hp = 2
                race.forts[4].owner = new_owner
                race._release_capture_guards()
                self.assertEqual(ant.hp, 2)
                self.assertFalse(ant.guard)
                self.assertIsNone(ant.garrison)
                self.assertIn(ant, race.ants)

    def test_neutral_or_disabled_never_posts(self):
        for owner, enabled in ((None, True), (1, False)):
            race = self.build(enabled=enabled)
            self.warriors(race, 4, 0, 8)
            race.forts[4].owner = owner
            before = sum(a.worker for a in race.ants)
            self.capture(race, 4, 0)
            self.assertEqual(sum(a.worker for a in race.ants), before+4)
            self.assertFalse(race.capture_guards)

    def test_portable_and_accelerated_move_same_way_through_release(self):
        results = []
        for option in ("0", "1"):
            with patch.dict(os.environ, {"ANT_SIM_ACCEL": option}):
                race = self.build()
            if option == "1" and not race._accelerate:
                self.skipTest("optional acceleration unavailable")
            race.forts[4].owner = 1
            self.warriors(race, 4, 0, 6)
            self.capture(race, 4, 0)
            guards = tuple(race.capture_guards)
            race.tick += CAPTURE_GARRISON_TICKS-2
            result = []
            for _ in range(3):
                race.step()
                result.append(tuple((a.x, a.y, a.garrison, a.hp) for a in guards))
            self.assertTrue(all(a[2] == 4 for a in result[0]))
            self.assertTrue(all(a[2] is None for a in result[1]))
            results.append(result)
        for a, b in zip(*results):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x[0], y[0], places=12)
                self.assertAlmostEqual(x[1], y[1], places=12)
                self.assertEqual(x[2:], y[2:])

    def test_garrison_defaults_to_ore_siege_and_keeps_the_ore_gate(self):
        class PreplayReached(Exception):
            pass
        for mode, flags, enabled in (
                ("ore-siege", [], True),
                ("ore-siege", ["--capture-garrison"], True),
                ("ore-siege", ["--no-capture-garrison"], False),
                ("war", [], False)):
            with self.subTest(mode=mode, flags=flags), patch(
                    "sys.argv", ["render_reel.py", "--mode", mode, "--seed", "89",
                                 "--output", "/tmp/not-rendered.mp4", *flags]), patch(
                    "render_reel.war_match_length", side_effect=PreplayReached) as preplay:
                with self.assertRaises(PreplayReached):
                    main()
                self.assertIs(preplay.call_args.kwargs["capture_garrison"], enabled)
                self.assertIs(preplay.call_args.kwargs["capture_ore_cooldown"], mode == "ore-siege")
        with self.assertRaisesRegex(ValueError, "only applies to Ore Siege"):
            render(Path("/tmp/not-rendered.mp4"), 89, mode="war", capture_garrison=True)

    def test_seed_scout_uses_the_same_garrison_default(self):
        from buffer_publish import PublishError, choose_seed

        with patch("render_reel.war_match_length", side_effect=ValueError("test seed")) as preplay:
            with self.assertRaises(PublishError):
                choose_seed([(89, "moss")])
        self.assertIs(preplay.call_args.kwargs["capture_garrison"], True)
        self.assertIs(preplay.call_args.kwargs["capture_ore_cooldown"], True)
