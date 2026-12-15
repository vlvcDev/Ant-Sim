from types import SimpleNamespace
from unittest import TestCase


from reel_ant_sprites import layered_sprite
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
        self.assertEqual(hero_action(20,strikes),0.)
        self.assertLess(hero_action(29.5,strikes),hero_action(25,strikes))
        self.assertEqual(hero_action(30,strikes),1.)
        self.assertGreater(hero_action(31,strikes),.75)
        self.assertLess(hero_action(33,strikes),0.)
        self.assertEqual(hero_action(39,strikes),0.)
        self.assertEqual(hero_action(30,(30,35)),1.)
        self.assertAlmostEqual(hero_action(31,(30,35)),.82)
        self.assertLess(hero_action(34,(30,35)), -.9)
        self.assertEqual(hero_action(35,(30,35)),1.)

    def test_body_motion_visible_in_silhouette_and_does_not_clip(self):
        coat = (220, 110, 167)
        baseline = layered_sprite(coat, "hero", 0, -1)
        for facing in range(24):
            for phase in (-1,1):
                tile = layered_sprite(coat, "hero", facing, -1, action=phase)
                bounds = tile.get_bounding_rect()
                self.assertTrue(tile.get_rect().inflate(-4,-4).contains(bounds))
        right_extent = lambda tile: tile.get_bounding_rect().right-tile.get_width()//2
        brace = layered_sprite(coat, "hero", 0, -1, action=-1)
        lunge = layered_sprite(coat, "hero", 0, -1, action=1)
        self.assertGreaterEqual(right_extent(baseline)-right_extent(brace),4)
        self.assertGreaterEqual(right_extent(lunge)-right_extent(baseline),6)


class HeroAnimationDefaultTests(TestCase):
    def test_default_collects_pose_timing_only_when_hero_events_are_enabled(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from render_reel import render

        cases = (
            ("ore-siege", {}, []),
            ("ore-siege", {"hero_event": False}, None),
            ("ore-siege", {"hero_strike_animation": False}, None),
            ("ore-siege", {"hero_strike_animation": True}, []),
            ("war", {}, None),
        )
        with TemporaryDirectory() as directory:
            for mode, options, expected in cases:
                with self.subTest(mode=mode, options=options):
                    with patch("render_reel.shutil.which", return_value="/usr/bin/ffmpeg"):
                        with patch("render_reel.war_match_length", side_effect=StopIteration) as preplay:
                            with self.assertRaises(StopIteration):
                                render(Path(directory)/"test.mp4", 41, mode=mode, **options)
                    self.assertEqual(preplay.call_args.kwargs["hero_strike_ticks"], expected)
