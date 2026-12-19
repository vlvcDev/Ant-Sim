from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import wave

import numpy as np

from reel_cutscene import CutawayEvents, Cutscene, StandBeat, FRAMES, choose_cutscene, first_playback_frames, insert_soundtrack
from reel_event_camera import Closeup
from reel_cave_in import CaveIn
from reel_flash_flood import FlashFlood, Spillway
from reel_hybrid import TrappedNest
from reel_timing import FPS, INTRO


class CutsceneTests(unittest.TestCase):
    def setUp(self):
        self.event = TrappedNest(96, 2, 1, 0, 8)
        self.shot = Closeup("trapped-nest", 72, (5., 9.), 150, 2.3, 5, payoff=96)

    def test_default_catalog_records_all_events_and_can_prefer_an_eligible_scene(self):
        catalog = CutawayEvents()
        self.assertEqual(set(catalog.preplay()),{"cutscene_events","hero_cutscene_events",
                                                 "cave_cutscene_events","flood_cutscene_events",
                                                 "stand_cutscene_events","bullet_cutscene_events",
                                                 "fire_cutscene_events","acid_cutscene_events"})
        self.assertTrue(all(isinstance(events,list) for events in catalog.preplay().values()))
        self.assertTrue(all(value is None for value in CutawayEvents(False).preplay().values()))
        catalog.traps.append(self.event)
        catalog.heroes.append((111,2,3))
        hero = Closeup("hero-rises",99,(7.,12.),150,2.3,2,beat=111,payoff=117)
        frames = {96:100,111:126}
        self.assertIn(catalog.select([self.shot,hero],frames,seed=80).kind,
                      ("hero-rises","trapped-nest"))
        self.assertEqual(catalog.select([self.shot,hero],frames,preferred="trapped-nest").kind,
                         "trapped-nest")
        self.assertEqual(catalog.select([self.shot],frames,preferred="hero-rises").kind,
                         "trapped-nest")
        self.assertIsNone(CutawayEvents(False).select([self.shot],frames))

    def test_bullet_reveal_returns_to_battle_before_the_shot(self):
        bullet = SimpleNamespace(tick=75, fired_at=120, team=3)
        catalog = CutawayEvents()
        catalog.bullets.append(bullet)
        catalog.traps.append(self.event)
        frames = {96: 100, 112: 116, 120: 124}
        self.assertEqual(catalog.select([self.shot], frames),
                         Cutscene("bullet-ant", INTRO*FPS+115, None, 3))
        self.assertEqual(catalog.select([self.shot], frames, preferred="trapped-nest").kind,
                         "trapped-nest")
        bullet.fired_at = None
        self.assertEqual(catalog.select([self.shot], frames).kind, "trapped-nest")

    def test_seeded_rotation_uses_each_eligible_type_once(self):
        first = StandBeat(120,2,0,10,True,(16.,20.))
        second = StandBeat(190,3,1,10,True,(21.,30.))
        shots = [
            self.shot,
            Closeup("last-stand",100,first.center,25,1.9,2,beat=120,payoff=120),
            Closeup("last-stand",170,second.center,25,1.9,2,beat=190,payoff=190),
        ]
        frames = {96:100,120:126,190:195}
        picks = Counter()
        for seed in range(200):
            kwargs = dict(seed=seed,stands=(first,second))
            pick = choose_cutscene([self.event],shots,frames,**kwargs)
            self.assertEqual(pick,choose_cutscene([self.event],shots,frames,**kwargs))
            self.assertEqual(pick,choose_cutscene([self.event],shots[:2],frames,**kwargs))
            picks[pick.kind] += 1
        self.assertEqual(set(picks),{"last-stand","trapped-nest"})
        self.assertTrue(all(75 <= n <= 125 for n in picks.values()),picks)

    def test_only_selected_closeup_gets_cutaway_at_first_playback_frame(self):
        early = TrappedNest(33, 4, 3, 1, 2)
        got = choose_cutscene([early, self.event], [self.shot], {33: 29, 96: 100})
        self.assertEqual(got, Cutscene("trapped-nest", INTRO * FPS + 99, 1, 0))
        self.assertEqual(choose_cutscene([self.event], [self.shot], None).frame, INTRO * FPS + 95)
        self.assertIsNone(choose_cutscene([self.event], [], None))
        self.assertIsNone(choose_cutscene([self.event], [self.shot], {33: 29}))

    def test_playback_uses_first_copy_of_a_slow_motion_tick(self):
        self.assertEqual(first_playback_frames([1, 3, 3, 4]), {1: 1, 3: 2, 4: 4})
        self.assertIsNone(first_playback_frames(None))

    def test_hero_takes_one_slot_and_cuts_on_spawn_not_first_hit(self):
        hero = (111, 2, 3)  # tick, defending Hero owner, besieging team
        hero_shot = Closeup("hero-rises", 99, (7., 12.), 150, 2.3, 2, beat=111, payoff=117)
        frames = {96: 100, 111: 126, 117: 136}
        cut = choose_cutscene([self.event], [self.shot, hero_shot], frames, hero_arrival=hero,
                              preferred="hero-rises")
        self.assertEqual(cut, Cutscene("hero-rises", INTRO * FPS + 125, 3, 2))
        self.assertEqual(choose_cutscene([self.event], [self.shot], frames, hero_arrival=hero),
                         Cutscene("trapped-nest", INTRO * FPS + 99, 1, 0))
        self.assertIsNone(choose_cutscene([], [hero_shot], frames))

    def test_cave_in_requires_a_selected_impact_and_preserves_colony_colors(self):
        collapse = CaveIn(((5, 9), (6, 9)), 100, 120,
                          ((5.1, 9.1, 3, False), (6.1, 9.1, 0, True), (5.9, 9.3, 3, True)))
        shot = Closeup("cave-in", 89, (6., 9.), 150, 2.7, 3, beat=100, payoff=120)
        frames = {96: 100, 100: 105, 120: 134}
        cut = choose_cutscene([self.event], [self.shot, shot], frames, collapse=collapse,
                              preferred="cave-in")
        self.assertEqual(cut, Cutscene("cave-in", INTRO * FPS + 133, 3, 0))
        self.assertEqual(choose_cutscene([self.event], [self.shot], frames, collapse=collapse).kind,
                         "trapped-nest")
        self.assertIsNone(choose_cutscene([], [shot], {100: 105}, collapse=collapse))
        self.assertIsNone(choose_cutscene([], [shot], frames, collapse=CaveIn((), 100)))
        empty = CaveIn(((5, 9),), 100, 120)
        self.assertEqual(choose_cutscene([], [shot], frames, collapse=empty),
                         Cutscene("cave-in", INTRO * FPS + 133, None, None))

    def test_boulder_scene_splices_at_warning_before_the_live_drop(self):
        event = CaveIn(((5,9),),100,120,boulder=True)
        shot = Closeup("cave-in",89,(6.,9.),150,2.7,3,beat=100,payoff=120)
        frames = {100:105,106:114,120:134}
        cut = choose_cutscene([], [shot], frames, collapse=event)
        self.assertEqual(cut.frame,INTRO*FPS+104)
        self.assertLess(cut.frame,INTRO*FPS+frames[106]-1)
        self.assertIsNone(choose_cutscene([], [shot], {100:105}, collapse=event))

    def test_cave_in_cutaway_draws_a_repeatable_moving_scene(self):
        import pygame as pg
        from reel_cave_cutaway import CaveInCutaway
        from reel_cutscene_art import H, W
        from reel_palette import PALETTES

        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1, 1))
        scene = CaveInCutaway(PALETTES["moss"], ((210, 80, 120), (72, 200, 190)))
        surface = pg.Surface((W, H))
        frames = []
        for n in (0, 37, 84, FRAMES-1, 37):
            scene.draw(surface, n)
            frames.append(pg.surfarray.array3d(surface))
        self.assertTrue(np.array_equal(frames[1], frames[-1]))
        for before, after in zip(frames[:3], frames[1:4]):
            self.assertGreater(np.any(before != after, axis=2).sum(), 200)

    def test_flood_cutaway_bridges_to_first_burst_with_actual_team_colors(self):
        wave = FlashFlood(Spillway((3,4), (1,0), (((4,4),),)), 90)
        wave.burst_at = 116
        wave.crossed = {1: (2, True), 2: (0, False), 3: (2, False)}
        shot = Closeup("flash-flood", 80, (4.,4.), 160, 1.8, 2, beat=90, payoff=116)
        frames = {90: 94, 96: 102, 116: 124}
        self.assertEqual(choose_cutscene([self.event], [self.shot, shot], frames, flood=wave,
                                         preferred="flash-flood"),
                         Cutscene("flash-flood", INTRO*FPS+123, 2, 0))
        self.assertEqual(choose_cutscene([self.event], [self.shot], frames, flood=wave).kind,
                         "trapped-nest")
        wave.burst_at = None
        self.assertIsNone(choose_cutscene([], [shot], frames, flood=wave))

    def test_flood_cutaway_front_advances_and_frames_are_deterministic(self):
        import pygame as pg
        from reel_cutscene_art import H, W
        from reel_flood_cutaway import FloodCutaway, crest_points, flood_front
        from reel_palette import PALETTES

        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1, 1))
        self.assertGreater(flood_front(3.8)-flood_front(1), 130)
        near = crest_points(3.8, flood_front(3.8))
        far = crest_points(.5, flood_front(.5))
        self.assertGreater(near[-1][0]-near[0][0], 3*(far[-1][0]-far[0][0]))
        scene = FloodCutaway(PALETTES["glacier"], ((229, 162, 187), (180, 221, 133)))
        target = pg.Surface((W,H))
        scene.draw(target, 21)
        quiet = pg.surfarray.array3d(target)
        scene.draw(target, FRAMES-1)
        self.assertGreater(np.any(quiet != pg.surfarray.array3d(target), axis=2).sum(), 3000)
        scene.draw(target, 21)
        self.assertTrue(np.array_equal(quiet, pg.surfarray.array3d(target)))

    def test_hero_six_leg_gait_has_fixed_ground_contacts(self):
        from reel_hero_entrance import STRIDE, STANCE, entrance_legs
        a = list(entrance_legs(.12))
        b = list(entrance_legs(.20))
        self.assertEqual(len(a), 6)
        self.assertEqual({(x[0], x[1]) for x in a},
                         {(side, pair) for side in (-1, 1) for pair in range(3)})
        planted = [(x, y) for x, y in zip(a, b) if x[5] and y[5]]
        self.assertEqual(len(planted), 3)
        for left, right in planted:
            self.assertAlmostEqual(left[4][0] + .12*STRIDE,
                                   right[4][0] + .20*STRIDE)
            self.assertEqual(left[4][2], 0)
            self.assertEqual(right[4][2], 0)
        self.assertTrue(all(x[6] <= STANCE for x in entrance_legs(1.5)))

    def test_hero_mandibles_flare_once_then_close_before_reveal(self):
        from reel_hero_entrance import mandible_flare
        self.assertEqual(mandible_flare(3.2), 0)
        self.assertGreater(mandible_flare(3.45), .9)
        self.assertEqual(mandible_flare(3.6), 0)
        self.assertEqual(mandible_flare(4), 0)

    def test_overhang_covers_rear_plates_but_leaves_the_exit_open(self):
        from reel_hero_entrance import HeroEntrance
        entrance = object.__new__(HeroEntrance)
        entrance.dark = (12, 22, 23)
        entrance.rock = (34, 45, 43)
        entrance.edge = (125, 145, 118)
        layer = entrance._overhang()
        self.assertEqual(layer.get_at((135, 240)).a, 255)
        self.assertEqual(layer.get_at((135, 290)).a, 0)
        self.assertEqual(layer.get_at((135, 380)).a, 0)

    def test_hero_shot_stays_continuous_and_uses_both_colony_colors(self):
        import pygame as pg
        from reel_cutscene_art import H, W, mix
        from reel_hero_entrance import BLACK, HeroEntrance
        from reel_palette import PALETTES

        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        had_surface = pg.display.get_surface() is not None
        if not had_surface:
            pg.display.set_mode((1, 1))
        hero, attacker = (59, 211, 248), (253, 133, 71)
        entrance = HeroEntrance(PALETTES["moss"], hero, attacker)
        target = pg.Surface((W, H))
        entrance.draw(target, 41)
        before = pg.surfarray.array3d(target)
        entrance.draw(target, 42)
        after = pg.surfarray.array3d(target)
        # Crossing the old edit point must not repaint the cave.
        self.assertLess(np.any(before != after, axis=2).sum(), W*H*.04)
        entrance.draw(target, 81)
        retreat = pg.surfarray.array3d(target)
        self.assertGreater(np.all(retreat == attacker, axis=2).sum(), 20)
        entrance.draw(target, FRAMES-1)
        last = pg.surfarray.array3d(target)
        self.assertGreater(np.all(last == mix(hero, BLACK, .19), axis=2).sum(), 20)
        self.assertFalse(np.any(np.all(last == attacker, axis=2)))

    def test_boulder_spotter_stops_and_looks_up_while_crowd_keeps_moving(self):
        import pygame as pg
        from reel_cave_cutaway import CaveInCutaway, spotter_pose
        from reel_art import PALETTES
        self.assertFalse(spotter_pose(1.)[-1])
        a,b = spotter_pose(2.2),spotter_pose(3.)
        self.assertEqual(a[:2],b[:2])
        self.assertEqual(a[2],1.)
        self.assertTrue(a[-1])
        self.assertLess(spotter_pose(3.8)[0],a[0])
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        scene = CaveInCutaway(PALETTES["ember"], ((138,208,228),(177,145,209)))
        target = pg.Surface((270,480))
        for tick in range(50,105):
            ants = scene._ants(tick/FPS)
            spotter = ants[-1]
            self.assertEqual(spotter[1],2.75)
            for runner in ants[:-1]:
                # No foreground feet or shadow straddle the rushing lane.
                self.assertGreaterEqual(spotter[0][1]-runner[0][1],22)
        def pixels(frame):
            scene.draw(target,frame)
            return pg.surfarray.array3d(target)
        np.testing.assert_array_equal(pixels(66),pixels(66))
        # The floor keeps moving around the stationary spotter.
        self.assertGreater(np.count_nonzero(pixels(66)[:,270:]!=pixels(90)[:,270:]),200)
        # A seam opens overhead and spreads outward.
        opening, late = pixels(25), pixels(116)
        self.assertGreater(np.count_nonzero(opening[:,35:225]!=late[:,35:225]),500)
        from unittest.mock import patch
        # The cinematic must never use the live boulder sprite.
        with patch("reel_art._boulder", side_effect=AssertionError("live rock in cutaway")):
            crack_only = CaveInCutaway(PALETTES["ember"], ())
            for tick in (0, 58, 90, FRAMES-1):
                crack_only.draw(target,tick)

    def test_original_audio_on_either_side_of_the_insert_is_exact(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "audio.wav"
            rate = 44100
            pcm = np.arange(rate * 4, dtype="<i2").tobytes()
            for kind in ("trapped-nest", "hero-rises", "cave-in", "flash-flood", "bullet-ant"):
                with self.subTest(kind=kind):
                    with wave.open(str(path), "wb") as handle:
                        handle.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                        handle.writeframes(pcm)
                    frame = 67
                    insert_soundtrack(path, Cutscene(kind, frame, 1, 0))
                    with wave.open(str(path), "rb") as handle:
                        after = handle.readframes(handle.getnframes())
                    a = frame * rate // FPS * 2
                    b = a + FRAMES * rate // FPS * 2
                    self.assertEqual(after[:a] + after[b:], pcm)
                    self.assertGreater(sum(v != 0 for v in after[a:b]), 8000)


if __name__ == "__main__":
    unittest.main()
