from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame as pg

from reel_siege_fx import (HANDOFF_FRAMES, HANDOFF_SWEEP, blend, handoff_floor,
                           handoff_ring, recent_stolen_forts)
from render_reel import render


class FortHandoffTests(unittest.TestCase):
    def test_latest_real_take_supersedes_previous_handoff(self):
        records = [(60, 1, 0, 3), (100, 2, 1, 3), (102, 0, 2, 1), (105, 3, 2, 3)]
        self.assertEqual(recent_stolen_forts(records, 104), {3:(100,2,1),1:(102,0,2)})
        self.assertEqual(recent_stolen_forts(records, 105)[3], (105,3,2))
        self.assertEqual(recent_stolen_forts(records, 105+HANDOFF_FRAMES), {})

    def test_ring_replaces_old_color_in_place_and_leaves_nothing_outside(self):
        s = pg.Surface((100,100))
        old, new, rim = (247,60,60),(97,247,191),(50,67,98)
        former = blend(rim,old,.78)
        box = pg.Rect(18,18,64,64)
        handoff_ring(s,box,old,new,rim,HANDOFF_SWEEP//2-1)
        self.assertGreater(pg.mask.from_threshold(s,new,(1,1,1,255)).count(), 200)
        self.assertGreater(pg.mask.from_threshold(s,former,(1,1,1,255)).count(), 150)
        self.assertEqual(s.get_at(box.center)[:3], (0,0,0))
        self.assertEqual(s.get_at((50,16))[:3], (0,0,0))
        s.fill((0,0,0))
        handoff_ring(s,box,old,new,rim,HANDOFF_SWEEP)
        self.assertEqual(pg.mask.from_threshold(s,former,(1,1,1,255)).count(), 0)
        self.assertGreater(pg.mask.from_threshold(s,new,(1,1,1,255)).count(), 600)

    def test_floor_wash_peaks_with_the_color_lock_and_then_clears(self):
        self.assertGreater(handoff_floor(HANDOFF_SWEEP), handoff_floor(0))
        self.assertGreater(handoff_floor(HANDOFF_SWEEP), handoff_floor(HANDOFF_FRAMES-1))
        self.assertEqual(handoff_floor(HANDOFF_FRAMES), .21)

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
