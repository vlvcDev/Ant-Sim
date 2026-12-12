from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import fort_mark
from reel_siege_fx import (FORT_RIPPLE_FRAMES, HANDOFF_FRAMES, blend,
                           capture_lock, capture_sweep, handoff_floor, recent_stolen_forts)
from reel_war import Siege
from render_reel import render


class FortHandoffTests(unittest.TestCase):
    def test_latest_real_take_supersedes_previous_handoff(self):
        records = [(60, 1, 0, 3), (100, 2, 1, 3), (102, 0, 2, 1), (105, 3, 2, 3)]
        self.assertEqual(recent_stolen_forts(records, 104), {3:(100,2,1),1:(102,0,2)})
        self.assertEqual(recent_stolen_forts(records, 105)[3], (105,3,2))
        self.assertEqual(recent_stolen_forts(records, 105+max(HANDOFF_FRAMES,FORT_RIPPLE_FRAMES)), {})

    def test_ring_replaces_old_color_in_place_and_leaves_nothing_outside(self):
        s = pg.Surface((100,100))
        old, new, rim = (247,60,60),(97,247,191),(50,67,98)
        former = blend(rim,old,.78)
        box = pg.Rect(18,18,64,64)
        capture_sweep(s,box,old,new,rim,.5)
        self.assertGreater(pg.mask.from_threshold(s,new,(1,1,1,255)).count(), 200)
        self.assertGreater(pg.mask.from_threshold(s,former,(1,1,1,255)).count(), 150)
        self.assertEqual(s.get_at(box.center)[:3], (0,0,0))
        self.assertEqual(s.get_at((50,16))[:3], (0,0,0))
        s.fill((0,0,0))
        capture_lock(s,box,new,rim,0)
        self.assertEqual(pg.mask.from_threshold(s,former,(1,1,1,255)).count(), 0)
        self.assertGreater(pg.mask.from_threshold(s,new,(1,1,1,255)).count(), 600)

    def test_floor_wash_starts_on_the_lock_and_then_clears(self):
        self.assertGreater(handoff_floor(0), handoff_floor(HANDOFF_FRAMES-1))
        self.assertEqual(handoff_floor(HANDOFF_FRAMES), .21)

    def test_fort_uses_actual_progress_and_only_locks_after_ownership_changes(self):
        s = pg.Surface((100,100))
        colors = [SimpleNamespace(color=(247,60,60)), SimpleNamespace(color=(97,247,191))]
        fort = SimpleNamespace(center=(5,5),radius=3.2,owner=0,home=False,
                               hold=80,siege=Siege(1,37),spawned_at=-99,saved_at=-99)
        with (patch("reel_art.capture_sweep") as wipe,
              patch("reel_art.capture_lock") as lock):
            fort_mark(s,fort,colors,100,capture_style=True)
            self.assertEqual(wipe.call_args.args[-1], 37/80)
            self.assertEqual(wipe.call_args.args[2:4], (colors[0].color,colors[1].color))
            lock.assert_not_called()
            wipe.reset_mock()
            fort.siege = Siege(contested=True)
            fort_mark(s,fort,colors,101,capture_style=True)
            wipe.assert_not_called()
            lock.assert_not_called()
            fort.owner, fort.siege = 1, Siege()
            fort_mark(s,fort,colors,102,capture_style=True,lock_age=0)
            wipe.assert_not_called()
            self.assertEqual(lock.call_args.args[2],colors[1].color)

    def test_renderer_passes_preview_flag_without_changing_defaults(self):
        for flag in (False, True):
            with self.subTest(flag=flag), TemporaryDirectory() as temp:
                with (patch.dict("os.environ", {"SDL_VIDEODRIVER":"dummy","SDL_AUDIODRIVER":"dummy"}),
                      patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", return_value=1),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    args = {"fort_handoff":True} if flag else {}
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(temp)/"out.mp4", 382, mode="ore-siege", silent=True, **args)
                    self.assertIs(art.call_args.kwargs["fort_handoff"],flag)
        with self.assertRaisesRegex(ValueError, "only applies to Ore Siege"):
            render(Path("unused.mp4"),382,mode="war",fort_handoff=True)
