import unittest

from scout_war import Beat, Match, scout, select_pairs


def match(seed, length, *kinds, score=10, layout="wide", ants=40):
    return Match(seed, length, layout, ants, "test",
                 {kind: Beat(score, 18, "test") for kind in kinds}, None)


class TestWarScout(unittest.TestCase):
    def test_pairing_maximizes_number_of_distinct_story_pairs(self):
        matches = [
            match(1, 42, "counterattack", "save", score=15),
            match(2, 40, "counterattack"), match(3, 66, "counterattack"),
            match(4, 66, "save"), match(5, 44, "duel"), match(6, 63, "duel"),
        ]
        pairs = select_pairs(matches, (35,45), (60,75))
        self.assertEqual([(kind, a.seed, b.seed) for kind,a,b in pairs],
                         [("counterattack", 2, 3), ("save", 1, 4), ("duel", 5, 6)])

    def test_pairing_prefers_comparable_armies_when_story_quality_ties(self):
        a = match(1, 40, "duel", ants=36)
        b = match(2, 65, "duel", ants=56)
        c = match(3, 65, "duel", ants=39)
        self.assertEqual(select_pairs([a,b,c], (35,45), (60,75)), [("duel", a, c)])
        self.assertEqual(select_pairs([a,b,c], (20,35), (60,75)), [])

    def test_scout_checks_winner_and_edited_length(self):
        result = scout(219, limit=70)
        self.assertEqual((result.seconds, result.starting_ants, result.winner), (46, 64, "Dusk"))
        self.assertIsNone(scout(219, limit=1))


if __name__ == "__main__":
    unittest.main()
