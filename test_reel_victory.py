from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import wave

import numpy as np
import pygame as pg

from reel_cutscene_art import H, W
from reel_palette import PALETTES
from reel_timing import FPS, INTRO, REVEAL
from reel_victory import FortVictory, final_victory_site, pole_at
from render_reel import RATE, soundtrack, war_match_length


class VictoryTests(unittest.TestCase):
    def test_result_uses_the_last_captured_fort_or_an_intact_fallback(self):
        forts = [SimpleNamespace(owner=2, home=True, ruined=False),
                 SimpleNamespace(owner=2, home=False, ruined=False)]
        match = SimpleNamespace(leaders=lambda: (2,), tick=780, forts=forts,
                                taken=[(502, 2, 0, 0), (780, 2, 1, 1)])
        self.assertEqual(final_victory_site(match), (2, 1))
        forts[1].ruined = True
        self.assertEqual(final_victory_site(match), (2, 0))
        match.taken.clear()
        self.assertEqual(final_victory_site(match), (2, 0))

    def test_exact_finish_has_no_padding_or_duplicate_final_frame(self):
        def play():
            return SimpleNamespace(tick=0, ants=[], forts=[], finished=False,
                                   leaders=lambda: (0, 1))
        for realtime in (False, True):
            match = play()
            def step():
                match.tick += 1
                match.finished = match.tick == 107
            match.step = step
            playback = [] if not realtime else None
            with (patch("render_reel.OreSiege", return_value=match),
                  patch("render_reel.PaceProbe.observe")):
                length = war_match_length(1, hybrid=True, exact_finish=True, playback=playback)
            self.assertEqual(length, 107/FPS)
            if playback is not None:
                self.assertEqual(playback[-1], 107)
                self.assertEqual(playback.count(107), 1)
                self.assertNotIn(108, playback)
                self.assertNotEqual(len(playback)%FPS, 0)

    def test_soundtrack_matches_the_exact_picture_length(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"exact.wav"
            soundtrack(path, match_frames=107)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnframes(), ((INTRO+REVEAL)*FPS+107)*RATE//FPS)

    def test_flag_is_raised_and_victory_stays_visible(self):
        if not pg.display.get_init():
            pg.display.init()
            self.addCleanup(pg.display.quit)
        if not pg.font.get_init():
            pg.font.init()
            self.addCleanup(pg.font.quit)
        if pg.display.get_surface() is None:
            pg.display.set_mode((1, 1))
        foot, low, _ = pole_at(0)
        _, high, _ = pole_at(2.6)
        self.assertGreater(low[0]-foot[0], 120)
        self.assertAlmostEqual(high[0], foot[0])
        self.assertLess(high[1], low[1]-85)
        surface = pg.Surface((W,H))
        scene = FortVictory(PALETTES["moss"], "Kank", (93,215,170), main_fort=True)
        scene.draw(surface,0)
        before=pg.surfarray.array3d(surface)
        scene.draw(surface,REVEAL*FPS-1)
        after=pg.surfarray.array3d(surface)
        # Camera motion can change scenery under the text, not the text itself.
        from reel_ui import PAPER
        pixels = np.all(before[:,96:125] == PAPER,axis=2)
        self.assertGreater(pixels.sum(),200)
        self.assertTrue(np.array_equal(pixels,np.all(after[:,96:125] == PAPER,axis=2)))
        self.assertTrue(np.array_equal(before[35:236,83],after[35:236,83]))
        self.assertGreater(np.any(before != after, axis=2).sum(), 600)


if __name__ == "__main__":
    unittest.main()
