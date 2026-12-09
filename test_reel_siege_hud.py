import unittest
from unittest.mock import patch

import pygame as pg

from reel_art import SIZE
from reel_hybrid import OreSiege, Truce
from reel_ui import ReelUI
from reel_war import War


class SiegeHudTests(unittest.TestCase):
    def setUp(self):
        self.screen = pg.Surface(SIZE)
        self.ui = ReelUI()

    def labels(self, match, *, result=False):
        with patch("reel_ui.txt") as draw:
            if result:
                self.ui.war_result(self.screen, match)
            else:
                self.ui.war_hud(self.screen, match, 20, fast=True)
        return [(call.args[1], call.args[3]) for call in draw.call_args_list]

    def test_short_event_headlines_without_countdowns_or_ore_totals(self):
        match = OreSiege(47)
        match.tick = 601
        match.truce = Truce(590, (0, 1), 2, (1, 1, 3))
        match.ore_delivered[:] = [41] * 4
        labels = self.labels(match)
        self.assertIn((f"TRUCE: {match.teams[0].callsign} + {match.teams[1].callsign}", 42), labels)

        match.hero_arrival = (600, 1, (0, 0), 0, 0)
        labels = self.labels(match)
        self.assertIn((f"HERO RISES: {match.teams[1].callsign}", 42), labels)
        self.assertIn("20s", [label for label, _ in labels])
        self.assertIn("2×", [label for label, _ in labels])
        self.assertEqual(sum(label == "warriors" for label, _ in labels), 4)
        self.assertEqual(sum(label == "1 fort" for label, _ in labels), 4)
        self.assertFalse(any("left" in label or " ore" in label or "KOs" in label for label, _ in labels))
        self.assertTrue(all(y < self.ui.siege_scrim.get_height() for _, y in labels))

    def test_siege_scrim_ends_earlier_without_changing_war(self):
        self.screen.fill((255, 255, 255))
        self.labels(OreSiege(47))
        self.assertEqual(self.screen.get_at((0, 200))[:3], (255, 255, 255))
        labels = self.labels(War(47))
        self.assertIn(("Last colony standing", 64), labels)
        self.assertNotEqual(self.screen.get_at((0, 200))[:3], (255, 255, 255))

    def test_siege_winner_reveal_omits_ore_total(self):
        match = OreSiege(47)
        with patch.object(match, "leaders", return_value=(0,)):
            labels = self.labels(match, result=True)
        self.assertIn((match.teams[0].name, 405), labels)
        self.assertFalse(any("ore delivered" in label for label, _ in labels))


if __name__ == "__main__":
    unittest.main()
