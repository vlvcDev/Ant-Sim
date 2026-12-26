import unittest

import numpy as np
from reel_neoclassical import (
    _BAR, _PROGRESSION, _SOLO, _SOLO_START, _SUBJECT, neoclassical_battle,
)


class NeoclassicalSoloTests(unittest.TestCase):
    def test_solo_after_three_phrases_with_dominant_and_return(self):
        self.assertEqual(_SOLO_START, 3 * len(_SUBJECT))
        self.assertEqual(_PROGRESSION[_SOLO_START:_SOLO_START+4],
                         ("Dm", "Gm", "Bb", "A7"))
        self.assertEqual(_PROGRESSION[_SOLO_START+4:], ("Dm", "Gm", "Bb", "A7"))
        self.assertEqual(_SOLO[-1][-1][1] % 12, 1)  # C-sharp
        self.assertEqual(_SUBJECT[0][0][1] % 12, 2)  # resolves to D
        self.assertGreater(sum(len(bar) for bar in _SOLO),
                           2*sum(len(bar) for bar in _SUBJECT))
        for bar in _SOLO:
            self.assertLessEqual(bar[-1][0]+bar[-1][2], 16)
            for a, b in zip(bar, bar[1:]):
                self.assertLessEqual(a[0]+a[2], b[0])

    def test_solo_is_audible_and_deterministic_without_boundary_spill(self):
        rate, intro, finish = 22050, 3, 38
        a = np.zeros(rate*(finish+4), np.float32)
        b = np.zeros_like(a)
        for bus in (a,b):
            neoclassical_battle(bus,rate,intro,finish)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(a[:intro*rate].any())
        self.assertFalse(a[finish*rate:].any())
        lo = round((intro+_SOLO_START*_BAR)*rate)
        hi = round((intro+(_SOLO_START+4)*_BAR)*rate)
        solo = a[lo:hi]
        self.assertGreater(np.std(solo), .04)
        self.assertLess(np.max(np.abs(solo)), .55)
        self.assertTrue(np.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
