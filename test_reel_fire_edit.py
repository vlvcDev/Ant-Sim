"""The Fire Trio edit must stay in sync with actual gameplay."""

from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest
import wave

import numpy as np

from reel_cutscene import (FIRE_CUTAWAY_LEAD, FRAMES, CutawayEvents, choose_cutscene,
                           first_playback_frames, insert_soundtrack)
from reel_fire_audio import FIRE_TRIO_CUES, fire_trio_build_up, fire_trio_cue
from reel_timing import FPS, INTRO


class FireTrioEditTests(unittest.TestCase):
    def test_only_fired_trio_gets_a_cutaway_and_retime_keeps_lead(self):
        fire = SimpleNamespace(tick=500, fired_at=None, team=2)
        self.assertIsNone(choose_cutscene([], [], None, fire_trio=fire))
        fire.fired_at = 569
        retime = {fire.fired_at - FIRE_CUTAWAY_LEAD: 441}
        cut = choose_cutscene([], [], retime, fire_trio=fire)
        self.assertEqual((cut.kind, cut.home_team, cut.frame),
                         ("fire-trio", 2, INTRO*FPS+440))
        self.assertIsNone(choose_cutscene([], [], {}, fire_trio=fire))

    def test_audio_is_original_deterministic_and_splice_preserves_battle(self):
        rate = 8000
        mix = fire_trio_build_up(rate, FRAMES/FPS)
        self.assertTrue(.1 < np.max(np.abs(mix)) < 1.)
        self.assertFalse(np.any(mix[-rate//4:]))
        self.assertTrue(np.array_equal(mix,fire_trio_build_up(rate, FRAMES/FPS)))
        for cue in FIRE_TRIO_CUES:
            sample = fire_trio_cue(cue, rate)
            self.assertTrue(.02 < np.max(np.abs(sample)) < 1.)
        cut = choose_cutscene([], [], None,
                              fire_trio=SimpleNamespace(tick=30, fired_at=100, team=0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"cut.wav"
            original = (np.arange(7*rate, dtype="<i2") // 4).tobytes()
            with wave.open(str(path),"wb") as wav:
                wav.setparams((1,2,rate,0,"NONE","not compressed"))
                wav.writeframes(original)
            insert_soundtrack(path, cut)
            with wave.open(str(path),"rb") as wav:
                edited = wav.readframes(wav.getnframes())
        splice = 2*(cut.frame*rate//FPS)
        self.assertEqual(len(edited)-len(original),2*len(mix))
        self.assertEqual(edited[:splice],original[:splice])
        self.assertEqual(edited[splice+2*len(mix):],original[splice:])

    def test_natural_fire_roll_and_disable_use_the_real_preplay(self):
        from render_reel import war_match_length
        from reel_cave_layouts import select_cave_layout
        seed=12190208
        for flag in (None,False):
            edits=CutawayEvents()
            playback,shots,cues=[],[],[]
            war_match_length(seed,hybrid=True,exact_finish=True,hero_event=True,cave_in_event=True,
                             capture_ore_cooldown=True,capture_garrison=True,
                             cave_layout=select_cave_layout(seed,"auto",ore_siege=True),
                             playback=playback,closeups=shots,event_ticks=cues,
                             **({} if flag is None else {"fire_trio":False}),
                             **edits.preplay())
            if flag is None:
                fire,=edits.fires
                self.assertIsNotNone(fire.fired_at)
                self.assertIn((fire.fired_at,"fire-trio-fire"),cues)
                self.assertEqual(edits.select(shots,first_playback_frames(playback),seed=seed).kind,"fire-trio")
            else:
                self.assertFalse(edits.fires)
                self.assertFalse(any(kind.startswith("fire-trio") for _,kind in cues))

    def test_actual_preplay_protects_gameplay_fire_return_and_camera(self):
        from render_reel import war_match_length, FIELD, CELL

        edits, playback, shots, cues = CutawayEvents(), [], [], []
        war_match_length(12190239, hybrid=True, exact_finish=True, fire_trio_force=True,
                         playback=playback, closeups=shots, event_ticks=cues,
                         cave_layout="classic", capture_ore_cooldown=True, capture_garrison=True,
                         **edits.preplay())
        fire, = edits.fires
        self.assertIsNotNone(fire.fired_at)
        retime = first_playback_frames(playback)
        cut = edits.select(shots, retime)
        self.assertEqual(cut.kind,"fire-trio")
        self.assertLess(cut.frame,INTRO*FPS+retime[fire.fired_at]-1)
        self.assertEqual([s.kind for s in shots if s.tick <= fire.fired_at < s.tick+s.duration],
                         ["fire-trio"])
        shot=next(s for s in shots if s.kind=="fire-trio")
        xs,ys=zip(fire.base,*(point for lane in fire.lanes for point in lane))
        pad=2*(fire.half_width+3.)
        self.assertGreaterEqual(FIELD.width/CELL/shot.zoom+1e-6,max(xs)-min(xs)+pad)
        self.assertGreaterEqual(.85*FIELD.height/CELL/shot.zoom+1e-6,max(ys)-min(ys)+pad)
        for tick,kind in [(fire.tick,"fire-trio-charge"), (fire.fired_at,"fire-trio-fire"),
                          (fire.retreat_tick,"fire-trio-return")]:
            self.assertIn(tick,retime)
            self.assertIn((tick,kind),cues)
        self.assertIn(fire.hidden_tick,retime)


if __name__ == "__main__":
    unittest.main()
