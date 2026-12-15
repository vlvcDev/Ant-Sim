import tempfile
import unittest
import wave
from pathlib import Path

import pygame as pg

from reel_cutscene import Cutscene, FRAMES, StandBeat, choose_cutscene, insert_soundtrack
from reel_cutscene_art import H, W
from reel_event_camera import Closeup
from reel_palette import PALETTES
from reel_stand_cutaway import LastStandCutaway
from reel_timing import FPS, INTRO


class StandCutawayTests(unittest.TestCase):
    def test_cut_goes_at_the_actual_trigger_and_uses_the_selected_fort(self):
        other = StandBeat(45,2,3,3,True,(7.,14.))
        right = StandBeat(45,1,0,2,False,(5.,9.))
        shot = Closeup("last-stand",20,(5.,9.),150,1.9,1,beat=45,payoff=45)
        retime = {44:48,45:49,46:51}
        result = choose_cutscene([], [shot], retime, stands=(other,right))
        self.assertEqual(result,Cutscene("last-stand",INTRO*FPS+48,0,1))
        self.assertIsNone(choose_cutscene([], [], retime, stands=(right,)))
        self.assertIsNone(choose_cutscene([], [shot], {44:48}, stands=(right,)))
        self.assertEqual(choose_cutscene([], [shot], None, stands=(right,)).frame,INTRO*FPS+44)

    def test_insert_only_adds_four_seconds_and_keeps_the_original_bus(self):
        from struct import pack
        rate = 3000
        old = b"".join(pack("<h",i%253-126) for i in range(rate*3))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder,"bus.wav")
            with wave.open(str(path),"wb") as w:
                w.setparams((1,2,rate,0,"NONE","not compressed"))
                w.writeframes(old)
            insert_soundtrack(path,Cutscene("last-stand",FPS,1,0))
            with wave.open(str(path),"rb") as w:
                self.assertEqual(w.getnframes(),rate*7)
                edited = w.readframes(rate*7)
        start, stop = 2*rate,10*rate
        self.assertEqual(edited[:start]+edited[stop:],old)
        self.assertTrue(any(edited[start:stop]))
        self.assertFalse(any(edited[stop-2*round(.14*rate):stop]))

    def test_cast_uses_only_existing_survivors_and_caps_at_ten(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        color = (125,211,166)
        cases = ((1,1,2),(1,14,10),(10,0,10),(14,0,10))
        for warriors,workers,cast in cases:
            with self.subTest(warriors=warriors,workers=workers):
                scene = LastStandCutaway(PALETTES["moss"],color,(228,199,135),
                                         defenders=warriors,workers=workers,main_fort=True)
                poses = list(scene._defenders(3.5))
                self.assertEqual(len(poses),cast)
                self.assertEqual(len({(round(x),round(y)) for x,y,*_ in poses}),cast)
                self.assertTrue(all(pose[5] == color for pose in poses))

    def test_draws_a_deterministic_four_second_animated_scene(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1,1))
        scene = LastStandCutaway(PALETTES["copper"],(170,225,125),(228,150,198),
                                 defenders=2,main_fort=False)
        target = pg.Surface((W,H))
        pictures = []
        for t in (0,52,FRAMES-1,52):
            scene.draw(target,t)
            pictures.append(pg.image.tobytes(target,"RGB"))
        self.assertEqual(pictures[1],pictures[3])
        self.assertTrue(all(sum(x!=y for x,y in zip(a,b))>W*H//20
                            for a,b in zip(pictures[:2],pictures[1:3])))
