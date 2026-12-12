from math import dist
from types import SimpleNamespace
import unittest

from reel_cave_in import CaveIn
from reel_event_camera import (GAP, MAX_SHOTS, RAMP_IN, RAMP_OUT, SHOT_DURATION,
                               active_closeup, event_closeups, follow_center)
from reel_timing import FPS
from reel_war import Rally


def match(**overrides):
    attrs = dict(tick=900, forts=[SimpleNamespace(center=(1, 20)),
                                  SimpleNamespace(center=(49, 88))],
                 rallies=[], taken=[], fallen=set())
    return SimpleNamespace(**(attrs | overrides))


class EventCameraTests(unittest.TestCase):
    def test_keep_two_big_moments_and_hold_the_zoom(self):
        shots = event_closeups(match(
            hero_arrival=(120, 0, 0, 4, 12),
            last_stands=[(120, 0, 0, 4), (400, 1, 1, 5), (650, 1, 0, 9)],
            stand_waves=[(400, 1, 1, 16, 11), (650, 0, 1, 3, 2)],
            hero_exit=(300, 0, (17.5, 30.5), "expired"),
            fallen={2},
            taken=[(330, 0, 2, 0)],
        ))
        self.assertEqual([shot.kind for shot in shots], ["hero-rises", "last-stand"])
        self.assertEqual([shot.center for shot in shots], [(1, 20), (49, 88)])
        self.assertEqual(len(shots), MAX_SHOTS)
        self.assertGreaterEqual(shots[1].tick-shots[0].tick-shots[0].duration, GAP)
        hero = shots[0]
        self.assertIsNone(active_closeup(shots, hero.tick-1))
        self.assertIs(active_closeup(shots, hero.tick), hero)
        self.assertIsNone(active_closeup(shots, hero.tick+hero.duration))
        self.assertGreaterEqual(hero.duration-RAMP_IN-RAMP_OUT, 3*FPS)
        for time in range(hero.tick+RAMP_IN, hero.tick+hero.duration-RAMP_OUT):
            self.assertEqual(hero.zoom_at(time), hero.zoom)
        self.assertEqual(hero.zoom_at(hero.tick+hero.duration-1), 1)

    def test_cave_in_stays_and_counts_toward_the_limit(self):
        shots = event_closeups(match(cave_in=CaveIn(((1, 20),), 100, fell_at=120),
                                     hero_arrival=(430, 0, 0, 3, 16),
                                     last_stands=[(700, 0, 0, 3)]))
        self.assertEqual([shot.kind for shot in shots], ["cave-in", "hero-rises"])

    def test_skip_a_closeup_that_cannot_finish_before_the_winner(self):
        shots = event_closeups(match(rallies=[Rally(100, 1, 1, 0)],
                                     hero_arrival=(900-SHOT_DURATION+1, 0, 0, 3, 16)))
        self.assertEqual([(shot.kind, shot.tick) for shot in shots], [("last-stand", 100)])

    def test_last_stand_prefers_a_real_clear_and_leads_into_the_push(self):
        shots = event_closeups(match(
            last_stands=[(100, 0, 0, 20), (420, 1, 1, 8)],
            stand_waves=[(100, 0, 0, 12, 0), (420, 1, 1, 8, 7)],
        ))
        shot, = shots
        self.assertLess(shot.tick, 420-RAMP_IN)
        self.assertEqual(shot.payoff, 420)
        self.assertEqual(shot.zoom_at(420), shot.zoom)
        self.assertEqual(shot.zoom_at(420+2*FPS), shot.zoom)
        self.assertLess(shot.zoom, 2.15)

    def test_hero_shot_includes_first_knockout_before_release(self):
        shot, = event_closeups(match(hero_arrival=(180, 0, 0, 3, 16),
                                     hero_defeats=[(290, 2, True), (500, 1, True)]))
        self.assertLess(shot.tick+RAMP_IN, 180)
        self.assertEqual(shot.payoff, 290)
        self.assertEqual(shot.zoom_at(290+FPS-1), shot.zoom)

    def test_follow_smooths_small_motions_and_caps_large_ones(self):
        self.assertEqual(follow_center((2, 3), (2, 3)), (2, 3))
        self.assertEqual(follow_center((0, 0), (1, 0)), (.16, 0))
        self.assertAlmostEqual(dist((0, 0), follow_center((0, 0), (30, 40))), .36)
