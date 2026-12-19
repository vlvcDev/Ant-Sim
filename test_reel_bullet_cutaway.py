from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
import pygame as pg

from reel_ant_gen import ant_look
from reel_bullet_audio import bullet_ant_build_up, bullet_ant_cue
from reel_bullet_cutaway import BulletAntCutaway
from reel_cutscene import Cutscene, FRAMES, SECONDS, insert_soundtrack
from reel_cutscene_art import H, W
from reel_palette import PALETTES
from reel_timing import FPS


class BulletCutawayTests(unittest.TestCase):
    def test_scene_is_repeatable_and_all_four_shots_are_distinct(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        team=(131,231,253)
        look=ant_look("Gorp")
        palette=PALETTES["amethyst"]
        target=pg.Surface((W,H))
        for direction in ((-1.,.1),(1.,-.1)):
            with self.subTest(direction=direction):
                scene=BulletAntCutaway(palette,team,look=look,direction=direction)
                stills=[]
                for f in (15,36,64,FRAMES-1,36,FRAMES-1):
                    scene.draw(target,f)
                    stills.append(pg.surfarray.array3d(target))
                for a,b in zip(stills[:3],stills[1:4]):
                    changed=np.any(a!=b,axis=2).sum()
                    self.assertGreater(changed,W*H*.2)
                np.testing.assert_array_equal(stills[1],stills[4])
                np.testing.assert_array_equal(stills[3],stills[5])
                # Whichever way the actor is facing, the stencil has the
                # same left-to-right upright screen-space geometry.
                title=stills[3][50:229,377:413]
                bright=(title[:,:,0]>110)&(title[:,:,1]>110)&(title[:,:,2]>110)
                if direction[0]<0:
                    left_title=bright
                else:
                    np.testing.assert_array_equal(left_title,bright)

    def test_synthesized_build_and_three_cues_are_finite_distinct_and_unclipped(self):
        rate=8000
        build=bullet_ant_build_up(rate,SECONDS)
        self.assertEqual(build.shape,(rate*SECONDS,))
        np.testing.assert_array_equal(build,bullet_ant_build_up(rate,SECONDS))
        voices=[bullet_ant_cue(kind,rate) for kind in
                ("bullet-ant-charge","bullet-ant-fire","bullet-ant-return")]
        for audio in [build,*voices]:
            self.assertTrue(np.isfinite(audio).all())
            self.assertGreater(float(np.max(np.abs(audio))),.025)
            self.assertLess(float(np.max(np.abs(audio))),.85)
        self.assertGreater(float(np.max(np.abs(voices[1]))),float(np.max(np.abs(voices[0]))))
        self.assertGreater(float(np.max(np.abs(voices[1]))),float(np.max(np.abs(voices[2]))))

    def test_bullet_insert_preserves_the_entire_battle_bus(self):
        rate=6000
        raw=(np.arange(3*rate)%313-157).astype("<i2").tobytes()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder,"score.wav")
            with wave.open(str(path),"wb") as handle:
                handle.setparams((1,2,rate,0,"NONE","not compressed"))
                handle.writeframes(raw)
            insert_soundtrack(path,Cutscene("bullet-ant",FPS,None,0))
            with wave.open(str(path),"rb") as handle:
                self.assertEqual(handle.getnframes(),(3+SECONDS)*rate)
                mixed=handle.readframes(handle.getnframes())
        first=rate*2
        last=first+SECONDS*rate*2
        self.assertEqual(mixed[:first]+mixed[last:],raw)
        self.assertTrue(any(mixed[first:last]))
        self.assertFalse(any(mixed[last-2*round(.14*rate):last]))
