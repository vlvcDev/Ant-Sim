from dataclasses import replace
from itertools import combinations
import random
from random import Random
import unittest
from unittest.mock import patch

from reel_race import Race
from reel_hybrid import OreSiege
from reel_war import War
from reel_roster import (
    FORMAL_ENDINGS, GIVEN_PREFIXES, HOUSE_ENDINGS, HOUSE_PREFIXES,
    PALETTE_COMBOS, WRY_ENDINGS,
    CAVE_PREFIXES, CAVE_TAILS, DEADPAN_NAMES, MEME_ENDINGS, ODDBALL_NAMES, Team, _siege_name_cards, hue_distance, make_roster, siege_names,
)
from reel_ui import ATLAS
from reel_ant_gen import ant_look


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
                self.assertIn(sum(t.wry for t in teams), (1, 2))
                self.assertTrue(all(hue_distance(a.color, b.color) >= 0.115
                                    for a, b in combinations(teams, 2)))
                self.assertEqual(len({t.name for t in teams}), 4)
                self.assertEqual(len({t.parts[2] for t in teams if t.wry}), sum(t.wry for t in teams))
                for team in teams:
                    prefix, middle, postfix = team.parts
                    if team.wry:
                        prefixes, endings = GIVEN_PREFIXES, WRY_ENDINGS
                    elif prefix in HOUSE_PREFIXES:
                        prefixes, endings = HOUSE_PREFIXES, HOUSE_ENDINGS
                    else:
                        prefixes, endings = GIVEN_PREFIXES, FORMAL_ENDINGS
                    self.assertIn(prefix, prefixes)
                    self.assertIn((middle, postfix), endings)
                    self.assertEqual(team.callsign, prefix)
                    self.assertLessEqual(len(prefix), 7)  # Fits the winner stamp.
                    self.assertTrue(set(team.callsign.upper()) <= ATLAS.keys())

    def test_new_names_do_not_change_the_palette_for_existing_seeds(self):
        for seed in (0, 30, 65, 87, 92):
            old = Random(f"ant-arena/roster/v1/{seed}")
            colors = list(old.choice(PALETTE_COMBOS))
            old.shuffle(colors)
            self.assertEqual([team.color for team in make_roster(seed)], colors)

    def test_empty_and_space_slots(self):
        examples = {
            ("Isolde", "", ""): "Isolde",
            ("Isolde", " ", ""): "Isolde",
            ("Thorn", "", "watch"): "Thornwatch",
            ("Osric", " ", "the Unready"): "Osric the Unready",
        }
        for parts, expected in examples.items():
            self.assertEqual(Team(parts, (1, 2, 3), True).name, expected)
        shapes = {(middle, bool(postfix))
                  for seed in range(100)
                  for _, middle, postfix in (t.parts for t in make_roster(seed))}
        self.assertEqual(shapes, {("", False), ("", True), (" ", True)})

    def test_ore_siege_names_favor_deadpan_and_oddballs(self):
        sampled = set()
        mostly_new = 0
        short = 0
        seed_count = 2048
        oddballs = {name[0] for name in ODDBALL_NAMES}
        known_prefixes = set(CAVE_PREFIXES) | oddballs | {name[0] for name in DEADPAN_NAMES}
        for seed in range(seed_count):
            old = make_roster(seed)
            teams = siege_names(seed, old)
            self.assertEqual(teams, siege_names(seed, old))
            self.assertEqual([t.color for t in teams], [t.color for t in old])
            self.assertEqual(len({t.callsign for t in teams}), 4)
            cards = _siege_name_cards(seed)
            families = {parts for parts, _ in cards}
            self.assertEqual([t.callsign for t in teams], [parts[0] for parts,_ in cards])
            word_counts = [len(t.name.split()) for t in teams]
            self.assertLessEqual(sum(n > 1 for n in word_counts), 1)
            short += word_counts.count(1)
            self.assertTrue(families.intersection(DEADPAN_NAMES))
            self.assertTrue(families.intersection(ODDBALL_NAMES))
            new_style_count = sum(parts in DEADPAN_NAMES or parts in ODDBALL_NAMES
                                  for parts,_ in cards)
            self.assertIn(new_style_count, (2,3))
            mostly_new += new_style_count == 3
            self.assertTrue(any(parts[1:] in MEME_ENDINGS or
                                (parts[0] in CAVE_PREFIXES and
                                 parts[1:] in (("", ""), *CAVE_TAILS)) for parts,_ in cards))
            self.assertTrue(all(t.callsign in known_prefixes and len(t.callsign) <= 7
                                and set(t.callsign.upper()) <= ATLAS.keys() for t in teams))
            sampled.update(t.name for t in teams)
        self.assertTrue({"John Ant", "Dave From HR", "Toaster", "Kank", "Gorp"} <= sampled)
        self.assertGreater(len(sampled), 200)
        self.assertTrue(.65 < mostly_new/seed_count < .75)
        self.assertTrue(.85 < short/(4*seed_count) < .90)

    def test_efren_is_an_exact_name_with_a_jester_hat(self):
        self.assertIn(("Efren","",""),DEADPAN_NAMES)
        self.assertEqual(ant_look(" EFREN ").hat,"jester")
        self.assertEqual(ant_look("Efren",hats=True).hat,"jester")
        self.assertIsNone(ant_look("Efren",hats=False).hat)
        teams=siege_names(12220418,make_roster(12220418))
        self.assertEqual([t.name for t in teams if ant_look(t.name).hat],["Efren"])
        for seed in range(2048):
            roster=siege_names(seed,make_roster(seed))
            self.assertTrue(all(t.name=="Efren" for t in roster if t.callsign=="Efren"))

    def test_ore_siege_renaming_is_cosmetic_and_leaves_other_modes_alone(self):
        seed = 60
        a = OreSiege(seed)
        with patch("reel_hybrid.siege_names", side_effect=lambda _, teams: teams):
            b = OreSiege(seed)
        self.assertNotEqual(a.teams, b.teams)
        self.assertEqual(Race(seed).teams, b.teams)
        self.assertEqual(War(seed).teams, b.teams)
        for _ in range(240):
            a.step()
            b.step()
        self.assertEqual(a.centers, b.centers)
        self.assertEqual(a.cave, b.cave)
        self.assertEqual(a.births, b.births)
        self.assertEqual(a.scores, b.scores)
        self.assertEqual([(ant.x,ant.y,ant.hp) for ant in a.ants],
                         [(ant.x,ant.y,ant.hp) for ant in b.ants])
        self.assertEqual(a.rng.getstate(), b.rng.getstate())
        self.assertEqual(a.economy_rng.getstate(), b.economy_rng.getstate())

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
