from types import SimpleNamespace
import unittest

from reel_cave_in import CaveIn
from reel_event_camera import active_closeup, event_closeups, GAP
from reel_timing import FPS
from reel_war import Rally


def match(**overrides):
    attrs = dict(tick=750, forts=[SimpleNamespace(center=(1, 20)),
                                  SimpleNamespace(center=(49, 88))],
                 rallies=[], taken=[], fallen=set())
    return SimpleNamespace(**(attrs | overrides))


class EventCameraTests(unittest.TestCase):
    def test_hero_and_last_stand_at_same_fort_get_one_shot(self):
        shots = event_closeups(match(
            hero_arrival=(120, 0, 0, 4, 12),
            last_stands=[(120, 0, 0, 4), (400, 1, 1, 5)],
            hero_exit=(250, 0, (17.5, 30.5), "expired"),
        ))
        self.assertEqual([shot.kind for shot in shots], ["hero-rises", "hero-exit", "last-stand"])
        self.assertEqual([shot.center for shot in shots], [(1, 20), (17.5, 30.5), (49, 88)])
        self.assertTrue(all(a.tick+a.duration+GAP <= b.tick for a, b in zip(shots, shots[1:])))
        hero = shots[0]
        self.assertIsNone(active_closeup(shots, hero.tick-1))
        self.assertIs(active_closeup(shots, hero.tick), hero)
        self.assertIsNone(active_closeup(shots, hero.tick+hero.duration))
        self.assertLess(hero.zoom_at(hero.tick), hero.zoom_at(hero.tick+FPS//3))
        self.assertLess(hero.zoom_at(hero.tick+hero.duration-1), hero.zoom_at(hero.tick+FPS//3))

    def test_cave_in_keeps_the_existing_shot_during_adjacent_events(self):
        shots = event_closeups(match(cave_in=CaveIn(((1, 20),), 100, fell_at=120),
                                     hero_arrival=(115, 0, 0, 3, 16),
                                     last_stands=[(202, 0, 0, 3)]))
        self.assertEqual([shot.kind for shot in shots], ["cave-in"])

    def test_ant_war_rally_and_early_elimination_focus_but_winner_reveal_does_not(self):
        shots = event_closeups(match(rallies=[Rally(100, 1, 1, 0)], fallen={1, 2},
                                     taken=[(60, 0, 1, 0), (200, 0, 3, 1),
                                            (320, 0, 1, 1), (749, 0, 2, 0)]))
        self.assertEqual([(shot.kind, shot.tick, shot.team) for shot in shots],
                         [("last-stand", 100, 1), ("fort-falls", 320, 1)])
