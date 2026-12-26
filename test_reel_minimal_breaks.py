import unittest
from unittest.mock import patch

import numpy as np
from reel_minimal_breaks import MINIMAL_TRACKS, minimal_break_battle


class MinimalBreaksTests(unittest.TestCase):
    def test_three_distinct_percussion_grooves_without_chords(self):
        rate, intro, finish = 22050, 3, 19
        percussion = []
        with patch("reel_minimal_breaks._chord", side_effect=lambda t,_: np.zeros_like(t)):
            for name in MINIMAL_TRACKS:
                a = np.zeros(rate*(finish+4), np.float32)
                minimal_break_battle(a,rate,intro,finish,name)
                self.assertFalse(a[:intro*rate].any())
                self.assertFalse(a[finish*rate:].any())
                drum = a[intro*rate:finish*rate]
                self.assertGreater(np.std(drum), .025)
                self.assertLess(np.max(np.abs(drum)), .58)
                percussion.append(drum)
        for i, a in enumerate(percussion):
            for b in percussion[i+1:]:
                self.assertGreater(np.std(a-b), .03)


if __name__ == "__main__":
    unittest.main()
