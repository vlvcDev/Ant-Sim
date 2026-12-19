"""Acid Spitter slow and playback work through the actual Ore Siege entry points."""

import unittest

import numpy as np

from reel_acid_audio import ACID_CUES, acid_build_up, acid_cue
from reel_cutscene import ACID_CUTAWAY_LEAD, CutawayEvents, first_playback_frames
from reel_timing import FPS, INTRO


class AcidEditTests(unittest.TestCase):
    def test_preplay_preserves_charge_launch_impact_and_retreat(self):
        from render_reel import war_match_length
        catalog, playback, shots, cues = CutawayEvents(), [], [], []
        war_match_length(12180146,hybrid=True,exact_finish=True,acid_volley_force=True,
                         cave_layout="anthill",hero_event=True,cave_in_event=True,
                         capture_ore_cooldown=True,capture_garrison=True,
                         playback=playback,closeups=shots,event_ticks=cues,**catalog.preplay())
        acid, = catalog.acids
        retime = first_playback_frames(playback)
        cut = catalog.select(shots,retime)
        self.assertEqual(cut.kind,"acid-volley")
        self.assertEqual(cut.frame,INTRO*FPS+retime[acid.fired_at-ACID_CUTAWAY_LEAD]-1)
        self.assertLess(retime[acid.fired_at],retime[acid.impact_tick])
        self.assertIn(acid.hidden_tick,retime)
        self.assertEqual([s.kind for s in shots if s.tick <= acid.impact_tick < s.tick+s.duration],
                         ["acid-volley"])
        self.assertIn((acid.fired_at,"acid-volley-fire"),cues)
        self.assertIn((acid.impact_tick,"acid-volley-splash"),cues)
        self.assertGreater(len(acid.slowed_units),0)

    def test_audio_is_repeatable_with_separate_launch_and_impact(self):
        rate=8000
        build=acid_build_up(rate,4)
        self.assertEqual(len(build),rate*4)
        self.assertTrue(np.array_equal(build,acid_build_up(rate,4)))
        self.assertFalse(np.any(build[-rate//4:]))
        cues=[acid_cue(k,rate) for k in ACID_CUES]
        self.assertTrue(all(.04 < np.max(np.abs(x)) < 1 for x in cues))
        self.assertNotEqual(cues[1].tobytes(),cues[2].tobytes())


if __name__ == "__main__":
    unittest.main()
