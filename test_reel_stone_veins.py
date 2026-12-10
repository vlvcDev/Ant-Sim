import unittest

from reel_stone_veins import mineral_tint, stone_layers


class StoneVeinTests(unittest.TestCase):
    def test_seeded_nonuniform_levels(self):
        sample = stone_layers(60, 96, 901)
        self.assertEqual(sample, stone_layers(60, 96, 901))
        self.assertNotEqual(sample, stone_layers(60, 96, 902))
        self.assertEqual({v for row in sample for v in row}, {0, 1, 2, 3})
        ratio = sum(v > 0 for row in sample for v in row)/(60*96)
        self.assertGreater(ratio, .12)
        self.assertLess(ratio, .47)

    def test_secondary_stone_forms_diagonal_slashes_not_speckle(self):
        size = 88
        field = stone_layers(size, size, 901)
        def agreement(dx, dy):
            return sum(field[y][x] > 0 and field[y+dy][x+dx] > 0
                       for y in range(6,size-6) for x in range(6,size-6))
        along = max(agreement(5,4), agreement(5,-4))
        across = min(agreement(5,4), agreement(5,-4))
        self.assertGreater(along, across * 1.25)

    def test_wall_tint_is_stronger_than_floor_and_leaves_bare_tiles_alone(self):
        base = (32, 52, 40)
        delta = lambda color: sum(abs(a-b) for a,b in zip(base,color))
        for wall in (False, True):
            self.assertEqual(base, mineral_tint(base, "moss", 0, wall))
            levels = [delta(mineral_tint(base, "moss", n, wall)) for n in (1,2,3)]
            self.assertEqual(levels, sorted(set(levels)))
        self.assertGreater(delta(mineral_tint(base, "moss", 3, True)),
                           delta(mineral_tint(base, "moss", 3, False)))
