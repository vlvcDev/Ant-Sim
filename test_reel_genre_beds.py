"""Genre previews use the real score interface and preserve mix boundaries."""
import unittest

import numpy as np

from reel_electro import GENRE_PREVIEWS
from reel_ore_siege_score import ore_siege_score
from reel_timing import INTRO, REVEAL


class GenreBedsTests(unittest.TestCase):
    def test_original_bookends_stay_bit_identical_and_beds_are_distinct(self):
        rate, finish = 22050, INTRO+16
        base = np.zeros((finish+REVEAL)*rate,np.float32)
        ore_siege_score(base,rate,INTRO,finish)
        start, stop = INTRO*rate, finish*rate
        distinct = set()
        for track in (*GENRE_PREVIEWS, "trip-hop"):
            with self.subTest(track=track):
                a,b = np.zeros_like(base),np.zeros_like(base)
                for score in (a,b):
                    ore_siege_score(score,rate,INTRO,finish,track=track)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(a[:start],base[:start])
                np.testing.assert_array_equal(a[stop:],base[stop:])
                cue = a[start:stop]
                self.assertTrue(np.isfinite(cue).all())
                self.assertGreater(np.std(cue),.025)
                self.assertLess(np.max(np.abs(cue)),.61)
                self.assertLess(abs(cue[-1]),.004)
                distinct.add(cue.tobytes())
        self.assertEqual(len(distinct),len(GENRE_PREVIEWS)+1)

    def test_short_match_truncates_the_genre_bed_without_spill(self):
        rate, finish = 22050, INTRO+.037
        base = np.zeros(round((finish+REVEAL)*rate),np.float32)
        ore_siege_score(base,rate,INTRO,finish)
        end = round(finish*rate)
        for track in (*GENRE_PREVIEWS, "trip-hop"):
            with self.subTest(track=track):
                mix = np.zeros_like(base)
                ore_siege_score(mix,rate,INTRO,finish,track=track)
                np.testing.assert_array_equal(mix[end:],base[end:])
                self.assertTrue(np.isfinite(mix).all())


if __name__ == "__main__":
    unittest.main()
