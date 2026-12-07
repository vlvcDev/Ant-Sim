from dataclasses import replace
from itertools import combinations
import random
import unittest
from unittest.mock import patch

from reel_race import Race
from reel_roster import (
    GOOFY_ENDINGS, GOOFY_PREFIXES, REGULAR_ENDINGS, REGULAR_PREFIXES,
    Team, hue_distance, make_roster,
)
from reel_ui import ATLAS


class RosterTests(unittest.TestCase):
    def test_replaying_a_seed_preserves_roster(self):
        self.assertEqual(make_roster(30), make_roster(30))
        self.assertNotEqual(make_roster(30), make_roster(31))
        self.assertNotEqual({t.color for t in make_roster(30)},
                            {t.color for t in make_roster(31)})

    def test_every_roster_has_unique_callsigns_and_a_mix_of_tones(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                teams = make_roster(seed)
                self.assertEqual(len({t.callsign for t in teams}), 4)
                self.assertEqual({t.goofy for t in teams}, {True, False})
                self.assertTrue(all(hue_distance(a.color, b.color) >= 0.115
                                    for a, b in combinations(teams, 2)))
                for team in teams:
                    prefix, middle, postfix = team.parts
                    prefixes = GOOFY_PREFIXES if team.goofy else REGULAR_PREFIXES
                    endings = GOOFY_ENDINGS if team.goofy else REGULAR_ENDINGS
                    self.assertIn(prefix, prefixes)
                    self.assertIn((middle, postfix), endings)
                    self.assertEqual(team.callsign, prefix)
                    self.assertTrue(set(team.callsign.upper()) <= ATLAS.keys())

    def test_empty_and_space_slots(self):
        examples = {
            ("Spud", "", ""): "Spud",
            ("Spud", " ", ""): "Spud",
            ("Spud", "", "sworth"): "Spudsworth",
            ("Spud", " ", "Jr."): "Spud Jr.",
        }
        for parts, expected in examples.items():
            self.assertEqual(Team(parts, (1, 2, 3), True).name, expected)
        shapes = {(middle, bool(postfix))
                  for seed in range(100)
                  for _, middle, postfix in (t.parts for t in make_roster(seed))}
        self.assertEqual(shapes, {("", False), ("", True), (" ", True)})

    def test_cosmetics_do_not_advance_match_rng(self):
        before = random.getstate()
        make_roster(30)
        self.assertEqual(random.getstate(), before)
        race = Race(30)
        for _ in range(690):
            race.step()
        scores = race.scores.copy()
        recolored = tuple(replace(team, color=(1, 2, 3)) for team in race.teams)
        with patch("reel_race.make_roster", return_value=recolored):
            another = Race(30)
            for _ in range(690):
                another.step()
        self.assertEqual(another.scores, scores)
        self.assertEqual([nest["color"] for nest in race.nests],
                         [team.color for team in race.teams])
