from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import wave

from reel_layout import make_layout
from reel_race import Race
from reel_timing import FPS, match_seconds
from render_reel import RATE, soundtrack
from scout_reels import rank_candidates, scout


class ScoutTests(unittest.TestCase):
    def test_duration_includes_fixed_intro_and_reveal(self):
        self.assertEqual(match_seconds(30), 23)
        self.assertEqual(match_seconds(60), 53)
        for duration in (0, 14, 121):
            with self.assertRaises(ValueError):
                match_seconds(duration)

    def test_one_minute_soundtrack_has_exact_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "score.wav")
            soundtrack(path, 60)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnframes(), 60 * RATE)
                audio.setpos(56 * RATE)
                self.assertTrue(any(audio.readframes(RATE // 10)))

    def test_auto_layout_matches_explicit_layout(self):
        for seed in range(30):
            plan = make_layout(seed)
            self.assertEqual(plan, make_layout(seed, plan[0]))

    def test_scout_matches_a_one_minute_seeded_replay(self):
        result = scout(65, "auto", 60)
        race = Race(65, result.layout)
        for _ in range(53 * FPS):
            race.step()
        self.assertEqual(result.final_scores, tuple(race.scores))
        self.assertEqual(result.lead_changes, race.lead_changes)
        self.assertEqual(result.final_margin, race.lead_margin())

    def test_layout_balance_interleaves_without_considering_winner(self):
        class MockRace:
            layout = "scatter"
            lead_changes = 0

            def __init__(self, seed, layout):
                self.scores = [0, 0, 0, 0]

            def step(self):
                self.scores[0] += 2
                self.scores[1] += 1

            def lead_margin(self):
                return sorted(self.scores)[-1] - sorted(self.scores)[-2]

        a = scout(1, "scatter", 15, race_factory=MockRace)
        b = replace(a, seed=2, final_scores=a.final_scores[::-1])
        c = replace(a, seed=3, layout="pockets", rating=a.rating - 1)
        self.assertEqual(rank_candidates([c, b, a]), [a, b, c])
        self.assertEqual(rank_candidates([c, b, a], balance_layouts=True), [a, c, b])


if __name__ == "__main__":
    unittest.main()
