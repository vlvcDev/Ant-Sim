from types import SimpleNamespace
import unittest

from reel_event_camera import Closeup
from reel_timing import FPS
from reel_war import OVERTIME_TICK
from reel_war_pace import ORE_SIEGE_OT_SPEED, PaceProbe, SLOW_MIN, closeup_slow_windows, playback_ticks


class WarPaceTests(unittest.TestCase):
    def test_quiet_frames_skip_samples_without_skipping_live_events(self):
        protected = set(range(145, 185))
        ticks = playback_ticks(360, 315, protected)
        self.assertLess(len(ticks), 360)
        self.assertEqual(len(ticks) % FPS, 0)
        self.assertEqual((ticks[0], ticks[-1]), (1, 360))
        self.assertTrue(all(0 <= b-a <= 2 for a, b in zip(ticks, ticks[1:])))
        self.assertIn(2, {b-a for a, b in zip(ticks, ticks[1:])})
        self.assertEqual([t for t in ticks if 145 <= t < 185], list(range(145,185)))
        self.assertEqual(ticks[:60], list(range(1, 61)))
        self.assertTrue(all(t in ticks for t in range(255, 361)))

    def test_dense_action_is_not_edited(self):
        self.assertEqual(playback_ticks(240, 200, set(range(1,241))), list(range(1,241)))

    def test_quiet_run_eases_both_ways_before_protected_action(self):
        rates = []
        ticks = playback_ticks(360, 315, set(range(185, 205)), rates=rates)
        speed = dict(zip(ticks, rates))
        self.assertEqual(len(rates), len(ticks))
        self.assertEqual(speed[61], 1.)
        self.assertEqual(speed[184], 1.)
        self.assertTrue(all(speed[t] == 1. for t in range(185, 205)))
        self.assertTrue(any(1.2 < rate < 1.8 for rate in rates))
        self.assertIn(2., rates)
        self.assertLess(max(abs(a-b) for a,b in zip(rates,rates[1:])), .15)

    def test_closeup_slowmo_never_skips_source_ticks_or_the_impact_cue(self):
        hero = Closeup("hero-rises", 100, (1, 1), 135, 2.4, 2)
        cave = Closeup("cave-in", 250, (0, 0), 95, 1, 3)
        hit = 272
        windows = closeup_slow_windows([hero, cave], SimpleNamespace(fell_at=hit), 420)
        self.assertEqual(len(windows), 2)
        self.assertTrue(windows[1][0] < hit < windows[1][1])
        ticks, rates = [], []
        ticks = playback_ticks(450, 420, set(range(1, 451)),
                               slow_windows=windows, rates=rates)
        for start, stop in windows:
            beat = [(t, r) for t, r in zip(ticks, rates) if start <= t < stop]
            self.assertEqual({t for t, _ in beat}, set(range(start, stop)))
            self.assertEqual((beat[0][1], beat[-1][1]), (1., 1.))
            self.assertAlmostEqual(min(r for _, r in beat), SLOW_MIN)
            self.assertIn(len(beat), range(54, 65))
        self.assertEqual(ticks[ticks.index(hit)], hit)
        self.assertEqual(ticks[-1], 450)

    def test_ore_siege_overtime_speeds_up_without_dropping_pinned_ticks(self):
        finish = OVERTIME_TICK + 20*FPS
        protected = set(range(1,finish+1))
        normal = playback_ticks(finish,finish,protected,pad_to_second=False)
        rates = []
        pins = {OVERTIME_TICK+1, OVERTIME_TICK+193, OVERTIME_TICK+271, finish}
        faster = playback_ticks(finish,finish,protected,pad_to_second=False,
                                overtime_speed=ORE_SIEGE_OT_SPEED,sync_ticks=pins,rates=rates)
        self.assertEqual(ORE_SIEGE_OT_SPEED, 1.4)
        self.assertEqual(faster[:OVERTIME_TICK],normal[:OVERTIME_TICK])
        self.assertTrue(pins <= set(faster))
        ot = len(faster)-OVERTIME_TICK
        self.assertLessEqual(abs(ot-20*FPS/1.4),4)
        self.assertEqual(rates[OVERTIME_TICK],1.)
        self.assertEqual(rates[-1],1.4)

    def test_overtime_keeps_authored_slow_motion_and_does_not_affect_short_matches(self):
        stop = OVERTIME_TICK+4*FPS
        window = (stop-2*FPS,stop-FPS)
        protected = set(range(1,stop+1))
        base = playback_ticks(stop,stop,protected,slow_windows=[window],pad_to_second=False)
        fast = playback_ticks(stop,stop,protected,slow_windows=[window],pad_to_second=False,
                              overtime_speed=ORE_SIEGE_OT_SPEED)
        self.assertEqual([t for t in fast if window[0]<=t<window[1]],
                         [t for t in base if window[0]<=t<window[1]])
        short = OVERTIME_TICK-1
        self.assertEqual(playback_ticks(short,short,(),overtime_speed=ORE_SIEGE_OT_SPEED),
                         playback_ticks(short,short,()))

    def test_last_stand_slowmo_brackets_the_push_not_the_zoom_in(self):
        shot = Closeup("last-stand", 100, (1, 1), 155, 1.9, 2,
                       beat=122, payoff=122)
        (start, stop), = closeup_slow_windows([shot], None, 420)
        self.assertLess(start, 122)
        self.assertGreater(stop, 122)
        self.assertEqual(stop-start, FPS)
        self.assertGreater(start, shot.tick+12)

    def test_probe_preserves_events_and_tunnel_warning_through_dust(self):
        w = SimpleNamespace(tick=120, hit_marks=[], capture_marks=[], taken=[], recruited=[],
                            rallies=[], siege_cues=[], forts=[], tunnel=None)
        p = PaceProbe()
        p.observe(w)
        self.assertEqual(p.protected, set())
        w.hit_marks = [SimpleNamespace(tick=t) for t in (115, 116, 117, 118, 119, 120, 120)]
        w.capture_marks = [SimpleNamespace(tick=120)]
        p.observe(w)
        self.assertTrue(set(range(110, 131)) <= p.protected)
        w.taken = [(150, 0, 1, 3)]
        w.tick = 150
        p.observe(w)
        self.assertTrue(set(range(150, 181)) <= p.protected)
        w.tunnel = SimpleNamespace(warned_at=240, opened_at=None)
        for t in range(240,270):
            w.tick = t
            p.observe(w)
        w.tick = w.tunnel.opened_at = 270
        p.observe(w)
        self.assertTrue(set(range(240,316)) <= p.protected)
        w.tick = OVERTIME_TICK + 1
        p.observe(w)
        self.assertTrue(set(range(w.tick - 22, w.tick + 31)) <= p.protected)


if __name__ == "__main__":
    unittest.main()
