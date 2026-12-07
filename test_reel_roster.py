from itertools import combinations
import random
import unittest

from reel_race import Race
from reel_roster import GOOFY, REGULAR, hue_distance, make_roster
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
                    expected = GOOFY if team.goofy else REGULAR
                    self.assertEqual(len(team.parts), 3)
                    self.assertTrue(all(part in bank for part, bank in zip(team.parts, expected)))
                    self.assertTrue(set(team.callsign.upper()) <= ATLAS.keys())

    def test_cosmetics_do_not_advance_match_rng(self):
        before = random.getstate()
        make_roster(30)
        self.assertEqual(random.getstate(), before)
        race = Race(30)
        for _ in range(690):
            race.step()
        self.assertEqual(race.scores, [88, 18, 48, 96])
        self.assertEqual([nest["color"] for nest in race.nests],
                         [team.color for team in race.teams])
