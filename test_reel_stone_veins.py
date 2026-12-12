from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reel_stone_veins import COVERAGE, PATTERNS, PIGMENTS, mineral_tint, stone_layers, stone_look
from render_reel import render


class StoneVeinTests(unittest.TestCase):
    def test_seeded_nonuniform_levels(self):
        sample = stone_layers(60, 96, 901)
        self.assertEqual(sample, stone_layers(60, 96, 901))
        self.assertNotEqual(sample, stone_layers(60, 96, 902))
        self.assertEqual({v for row in sample for v in row}, {0, 1, 2, 3})
        ratio = sum(v > 0 for row in sample for v in row)/(60*96)
        self.assertAlmostEqual(ratio, stone_look(901, "classic").coverage, delta=.001)

    def test_secondary_stone_forms_diagonal_slashes_not_speckle(self):
        size = 88
        field = stone_layers(size, size, 901, replace(stone_look(901, 'moss'), pattern='banded'))
        def agreement(dx, dy):
            return sum(field[y][x] > 0 and field[y+dy][x+dx] > 0
                       for y in range(6,size-6) for x in range(6,size-6))
        along = max(agreement(5,4), agreement(5,-4))
        across = min(agreement(5,4), agreement(5,-4))
        self.assertGreater(along, across * 1.25)

    def test_wall_tint_is_stronger_than_floor_and_leaves_bare_tiles_alone(self):
        base = (32, 52, 40)
        pigment = stone_look(901, "moss").pigment
        delta = lambda color: sum(abs(a-b) for a,b in zip(base,color))
        for wall in (False, True):
            self.assertEqual(base, mineral_tint(base, pigment, 0, wall))
            levels = [delta(mineral_tint(base, pigment, n, wall)) for n in (1,2,3)]
            self.assertEqual(levels, sorted(set(levels)))
        self.assertGreater(delta(mineral_tint(base, pigment, 3, True)),
                           delta(mineral_tint(base, pigment, 3, False)))


    def test_palette_density_and_noise_are_seeded_and_independently_varied(self):
        looks = {stone_look(seed, "moss") for seed in range(80)}
        self.assertEqual({look.pattern for look in looks}, set(PATTERNS))
        self.assertEqual({look.coverage for look in looks}, set(COVERAGE))
        self.assertEqual({look.pigment for look in looks}, set(PIGMENTS["moss"]))
        first = stone_look(47, "moss")
        other_theme = stone_look(47, "ember")
        self.assertEqual((first.pattern, first.coverage), (other_theme.pattern, other_theme.coverage))
        self.assertNotEqual(first.pigment, other_theme.pigment)

    def test_same_seed_varies_with_noise_type_and_respects_coverage(self):
        first = stone_look(47, "moss")
        layers = set()
        for pattern in PATTERNS:
            for coverage in COVERAGE:
                look = replace(first, pattern=pattern, coverage=coverage)
                layer = stone_layers(60, 96, 47, look)
                ratio = sum(v > 0 for row in layer for v in row) / (60*96)
                self.assertAlmostEqual(ratio, coverage, delta=.001)
                self.assertNotIn(layer, layers)
                layers.add(layer)

    def test_preview_seeds_keep_their_look_at_half_coverage(self):
        for seed, pattern, pigment, old_coverage in (
            (900, "banded", (106, 126, 148), .37),
            (904, "ridged", (116, 96, 132), .17),
            (903, "fractured", (130, 91, 78), .27),
        ):
            with self.subTest(seed=seed):
                look = stone_look(seed, "moss")
                self.assertEqual((look.pattern, look.pigment), (pattern, pigment))
                self.assertEqual(look.coverage, old_coverage / 2)
                before = stone_layers(60, 96, seed, replace(look, coverage=old_coverage))
                after = stone_layers(60, 96, seed, look)
                self.assertTrue(all(not right or left for brow, arow in zip(before, after)
                                    for left, right in zip(brow, arow)))
                count = lambda field: sum(v > 0 for row in field for v in row)
                self.assertAlmostEqual(count(after) / count(before), .5, delta=.001)

    def test_default_renderer_enables_stone_only_for_ore_siege_and_can_disable_it(self):
        for mode, options, expected in (
            ("ore-siege", {}, True),
            ("ore-siege", {"stone_veins": False}, False),
            ("war", {}, False),
            ("ore", {}, False),
        ):
            with self.subTest(mode=mode, options=options), TemporaryDirectory() as temp:
                with (patch.dict("os.environ", {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}),
                      patch("render_reel.shutil.which", return_value="/ffmpeg"),
                      patch("render_reel.war_match_length", return_value=1),
                      patch("render_reel.Art", side_effect=RuntimeError("art reached")) as art):
                    with self.assertRaisesRegex(RuntimeError, "art reached"):
                        render(Path(temp) / "test.mp4", 901, mode=mode, silent=True, **options)
                    self.assertIs(art.call_args.kwargs["stone_veins"], expected)
