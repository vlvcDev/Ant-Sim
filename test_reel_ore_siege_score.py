from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np

from reel_ore_siege_score import FLAG_CHORD_AT, OPENING, VICTORY, ore_siege_score
from reel_timing import FPS, INTRO, REVEAL
from render_reel import RATE, soundtrack


class OreSiegeScoreTests(unittest.TestCase):
    def test_reprise_changes_key_but_preserves_the_motif(self):
        self.assertEqual(tuple(b-a for a,b in zip(OPENING,VICTORY)),(0,1,0,0))
        self.assertEqual(round(FLAG_CHORD_AT*FPS),62)
        rate = 16000
        finish = 22.0
        a,b = (np.zeros(round((finish+REVEAL)*rate),dtype=np.float32) for _ in range(2))
        for score in (a,b):
            ore_siege_score(score,rate,INTRO,finish)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.any(a[:round(.15*rate)]))
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(np.max(np.abs(a)),.65)
        def rms(start,end):
            x = a[round(start*rate):round(end*rate)]
            return np.sqrt(np.mean(x*x))
        self.assertGreater(rms(.2,2.8),rms(3.,21.))
        self.assertGreater(rms(finish+2.08,finish+2.35),rms(finish+1.83,finish+2.04))
        self.assertLess(rms(finish+3.90,finish+4.),.002)

    def test_capture_cue_waveform_is_preserved_over_the_new_music(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"score.wav"
            def pcm(ore_siege,cues=()):
                soundtrack(file,15,ore_siege=ore_siege,event_ticks=cues)
                with wave.open(str(file),"rb") as w:
                    self.assertEqual(w.getframerate(),RATE)
                    return np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(np.int32)
            cue = ((FPS+1,"fort-taking"),)
            previous, new = pcm(False),pcm(True)
            self.assertEqual(len(previous),len(new))
            self.assertFalse(np.array_equal(previous,new))
            # Fort capture does not duck the bed; its change to the mix
            # should be identical up to independent PCM rounding.
            np.testing.assert_allclose(pcm(True,cue)-new,pcm(False,cue)-previous,atol=2)
