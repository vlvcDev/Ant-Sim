from types import SimpleNamespace
from unittest import TestCase

from reel_hero_pose import hero_action, landed_strike


class HeroPoseTests(TestCase):
    def test_actual_hit_uses_same_simulation_tick(self):
        hero = SimpleNamespace(ready=35)
        trial = SimpleNamespace(hero_unit=hero, tick=30)
        self.assertIsNone(landed_strike(trial, None, None))
        self.assertIsNone(landed_strike(trial, hero, 35))
        self.assertEqual(landed_strike(trial, hero, 29), 30)
        self.assertEqual(hero.ready, 35)

    def test_brace_reach_and_settle(self):
        strikes = (30,)
        self.assertEqual(hero_action(24,strikes),0.)
        self.assertLess(hero_action(29.5,strikes),hero_action(27,strikes))
        self.assertEqual(hero_action(30,strikes),1.)
        self.assertLess(hero_action(33,strikes),0.)
        self.assertEqual(hero_action(36,strikes),0.)
        self.assertEqual(hero_action(30,(30,35)),1.)
        self.assertEqual(hero_action(31,(30,35)),.70)
        self.assertEqual(hero_action(35,(30,35)),1.)
