from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import wave

import numpy as np

from reel_electro import BATTLE_ROTATION, GENRE_PREVIEWS, ELECTRO_TRACKS, _CLOCK_CHORDS, _CLOCK_HOOK, choose_music
from reel_ore_siege_score import ore_siege_score
from reel_timing import FPS, INTRO, REVEAL
from render_reel import RATE, soundtrack


class ElectroScoreTests(unittest.TestCase):
    def test_seed_rotates_tracks_reproducibly(self):
        picks = tuple(choose_music(i) for i in range(50))
        self.assertEqual(set(picks),{"overclock", "neon-rush", "march", "trip-hop"})
        self.assertEqual(set(GENRE_PREVIEWS),{"rock", "neoclassical", "jungle", "dnb",
                                             "fault-step", "glass-circuit", "redline"})
        for removed in ("riddim", "tech-death"):
            with self.assertRaises(ValueError):
                choose_music(711,removed)
        self.assertEqual(picks,tuple(choose_music(i) for i in range(50)))
        expanded = tuple(choose_music(i,"variety") for i in range(80))
        self.assertEqual(set(expanded),set((*BATTLE_ROTATION,*GENRE_PREVIEWS)))
        self.assertEqual(expanded,tuple(choose_music(i,"variety") for i in range(80)))
        for track in (*BATTLE_ROTATION,*GENRE_PREVIEWS):
            self.assertEqual(choose_music(711,track),track)
        with self.assertRaises(ValueError):
            choose_music(711,"not-a-track")

    def test_electro_beds_are_distinct_evolving_and_preserve_bookends(self):
        rate, length = 22050, 32
        finish = INTRO+length
        battle = slice(INTRO*rate,finish*rate)
        mixes = {}
        for track in (*ELECTRO_TRACKS,"march"):
            a = np.zeros((finish+REVEAL)*rate,dtype=np.float32)
            ore_siege_score(a,rate,INTRO,finish,track=track)
            self.assertTrue(np.isfinite(a).all())
            self.assertLess(np.max(np.abs(a)),.75)
            mixes[track] = a
        legacy = mixes["march"]
        rms = lambda x: np.sqrt(np.mean(x*x))
        for track in ELECTRO_TRACKS:
            a = mixes[track]
            repeat = np.zeros_like(a)
            ore_siege_score(repeat,rate,INTRO,finish,track=track)
            np.testing.assert_array_equal(a,repeat)
            np.testing.assert_array_equal(a[:battle.start],legacy[:battle.start])
            np.testing.assert_array_equal(a[battle.stop:],legacy[battle.stop:])
            self.assertGreater(rms(a[battle.start:battle.start+rate//4]), .045)
            self.assertGreater(rms(a[battle]),2*rms(legacy[battle]))
        self.assertGreater(rms(mixes["overclock"][battle]-mixes["neon-rush"][battle]),.08)

    def test_overclock_hook_repeats_its_rhythm_and_lands_on_its_chords(self):
        f_minor = {5,7,8,10,0,1,3}
        self.assertEqual(tuple(chord[0]%12 for chord in _CLOCK_CHORDS),(5,1,8,3))
        self.assertEqual(tuple(n for _,n in _CLOCK_HOOK[0]),(72,68,65))
        self.assertEqual(_CLOCK_HOOK[0][1:],_CLOCK_HOOK[1][1:])
        for voicing,phrase in zip(_CLOCK_CHORDS,_CLOCK_HOOK):
            chord = {n%12 for n in voicing}
            self.assertLessEqual(chord,f_minor)
            self.assertEqual(tuple(step for step,_ in phrase),(0,6,8))
            self.assertLessEqual({n%12 for _,n in phrase},chord)

    def test_drops_have_a_full_beat_of_space_and_read_on_small_speakers(self):
        rate, finish = 22050, INTRO+16
        for track,bpm in (("overclock",136),("neon-rush",148)):
            with self.subTest(track=track):
                mix = np.zeros((finish+REVEAL)*rate,dtype=np.float32)
                ore_siege_score(mix,rate,INTRO,finish,track=track)
                beat = 60/bpm
                drop = INTRO+8*beat
                def window(a,b):
                    return mix[round(a*rate):round(b*rate)]
                self.assertLess(np.max(np.abs(window(drop-.92*beat,drop-.02))),.003)
                # Compare the midrange (roughly a phone's range), not just sub and loudness.
                def rms_mid(x):
                    w = np.hanning(len(x))
                    f = np.fft.rfftfreq(len(x),1/rate)
                    mag = np.abs(np.fft.rfft(x*w))
                    return np.linalg.norm(mag[(f>=250)&(f<=4500)])/len(x)
                tease = rms_mid(window(INTRO+.12,INTRO+1.12))
                hit = rms_mid(window(drop+.015,drop+1.015))
                self.assertGreater(hit,1.55*tease)

    def test_seed_auto_selects_pcm_and_species_prelaunch_stays_quiet(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"score.wav"
            def pcm(track="auto", cues=()):
                soundtrack(path,match_frames=12*FPS,ore_siege=True,music=track,seed=42,event_ticks=cues)
                with wave.open(str(path),"rb") as f:
                    self.assertEqual(f.getnframes(),(INTRO+12+REVEAL)*RATE)
                    return np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(float)
            clean = pcm()
            np.testing.assert_array_equal(clean,pcm(choose_music(42)))
            for track in ELECTRO_TRACKS:
                a = pcm(track)
                mixed = pcm(track,((5*FPS+1,"bullet-ant-fire"),))
                impact = (INTRO+5)*RATE
                pre = slice(impact-RATE//10,impact)
                np.testing.assert_allclose(mixed[pre],a[pre]*.06,atol=2)
                self.assertGreater(np.max(np.abs(mixed[impact:impact+RATE//4])),8000)
                self.assertLess(np.max(np.abs(mixed)),32767)


if __name__ == "__main__":
    unittest.main()
