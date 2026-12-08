import random
import unittest
from itertools import combinations

from reel_palette import PALETTES, THEMES, apply_colony_palette, select_palette
from reel_race import Race
from reel_roster import hue_distance
from reel_war import War


def brightness(color):
    def linear(channel):
        c = channel / 255
        return c / 12.92 if c <= 0.04045 else ((c + .055) / 1.055) ** 2.4
    return sum(linear(c) * w for c, w in zip(color, (.2126, .7152, .0722)))


class ReelPaletteTests(unittest.TestCase):
    def test_seeded_selection_covers_every_new_theme_without_global_randomness(self):
        before = random.getstate()
        self.assertEqual({select_palette(i).name for i in range(100)}, set(THEMES))
        self.assertEqual(select_palette(42), select_palette(42))
        self.assertEqual(select_palette(42, "moss"), PALETTES["moss"])
        self.assertEqual(before, random.getstate())
        with self.assertRaises(ValueError):
            select_palette(42, "unknown")

    def test_colonies_are_readable_and_have_separated_hues(self):
        for name in THEMES:
            cave = PALETTES[name]
            self.assertEqual(len(cave.colonies), 2)
            self.assertTrue(set(cave.colonies[0]).isdisjoint(cave.colonies[1]))
            for colors in cave.colonies:
                with self.subTest(theme=name, colors=colors):
                    self.assertEqual(len(colors), 4)
                    for a, b in combinations(colors, 2):
                        self.assertGreaterEqual(hue_distance(a, b), .13)
                    for color in colors:
                        self.assertGreaterEqual((brightness(color) + .05) /
                                                (brightness(cave.rock) + .05), 4)

    def test_recoloring_reaches_ants_and_leaves_match_outcomes_alone(self):
        seed = 42
        for make in (Race, War):
            snapshots = []
            for name in ("classic", "moss"):
                race = make(seed)
                original = race.teams
                before = random.getstate()
                apply_colony_palette(race, seed, select_palette(seed, name))
                self.assertEqual(before, random.getstate())
                self.assertEqual([t.parts for t in race.teams], [t.parts for t in original])
                if name == "classic":
                    self.assertEqual(original, race.teams)
                else:
                    self.assertNotEqual(original, race.teams)
                for _ in range(600):
                    race.step()
                for ant in race.ants:
                    self.assertEqual(ant.colony["color"],
                                     race.teams[ant.colony["id"]].color)
                snapshots.append((race.scores, [(a.x, a.y) for a in race.ants]))
            self.assertEqual(*snapshots)
