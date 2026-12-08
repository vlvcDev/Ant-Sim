import random
import unittest

import pygame as pg

from reel_ore import MINERALS, _deposit_sprite, _source, shard_count, site_styles
from reel_race import Race


class OreArtTests(unittest.TestCase):
    def test_style_has_all_minerals_without_mutating_gameplay(self):
        race = Race(30, "scatter")
        originals = [deposit.copy() for deposit in race.food]
        before = random.getstate()
        styles = site_styles(30, race.food)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(race.food, originals)
        self.assertEqual(set(styles), {d["position"] for d in race.food})
        self.assertEqual({style for style, _ in styles.values()}, set(range(len(MINERALS))))
        self.assertEqual(styles, site_styles(30, race.food))
        self.assertNotEqual(styles, site_styles(31, race.food))

    def test_depletion_never_gains_shards(self):
        for initial in (35, 48):
            counts = [shard_count(current, initial) for current in range(initial, -1, -1)]
            self.assertEqual(counts, sorted(counts, reverse=True))
            self.assertEqual((counts[0], counts[-2], counts[-1]), (6, 1, 0))

    def test_each_svg_has_six_removable_layers_and_a_bed(self):
        for i in range(len(MINERALS)):
            ids = {layer.get("id") for layer in _source(i)}
            self.assertIn("bedrock", ids)
            self.assertTrue({f"shard-{j}" for j in range(1, 7)} <= ids)

    def test_depletion_changes_every_stage_without_growing_the_footprint(self):
        for i in range(len(MINERALS)):
            frames = [_deposit_sprite(i, 0, stage, 90) for stage in range(7)]
            self.assertTrue(all(frame.get_size() == (90, 90) for frame in frames))
            self.assertEqual(len({pg.image.tobytes(frame, "RGBA") for frame in frames}), 7)
            areas = [pg.mask.from_surface(frame).count() for frame in frames]
            self.assertEqual(areas, sorted(areas))
            self.assertEqual(areas[0], 0)

    def test_sprites_have_distinct_shapes_and_palette(self):
        images = [_deposit_sprite(i, 0, 6, 40) for i in range(len(MINERALS))]
        self.assertEqual(len({pg.image.tobytes(img, "RGBA") for img in images}), len(MINERALS))
        self.assertEqual(len({tuple(pg.mask.from_surface(img).outline()) for img in images}), len(MINERALS))
        self.assertFalse(pg.mask.from_surface(_deposit_sprite(0, 0, 0, 40)).count())
