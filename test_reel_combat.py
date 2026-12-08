import unittest
from unittest.mock import patch

from ant import SoldierAnt, WorkerAnt
from reel_race import CAPTURE_FLASH, Race
from reel_timing import FPS


class CombatTests(unittest.TestCase):
    def test_worker_loss_marks_the_exact_position_and_team(self):
        race = Race(92, "motherlode")
        soldier = next(a for a in race.nests[0]["ants"] if isinstance(a, SoldierAnt))
        victim = next(a for a in race.nests[1]["ants"] if isinstance(a, WorkerAnt))
        original_population = race.population(1)
        race.tick = 33
        soldier.capture_rival_ant(victim, race.cave)
        self.assertEqual(race.population(1), original_population - 1)
        self.assertNotIn(victim, race.ants)
        self.assertEqual(race.scores, [0, 0, 0, 0])
        (mark,) = race.capture_marks
        self.assertEqual((mark.tick, mark.attacker_team, mark.victim_team), (33, 0, 1))
        self.assertEqual(mark.victim, (victim.x, victim.y))
        self.assertTrue(race.recent_loss(1))
        self.assertFalse(race.recent_loss(0))

    def test_duel_records_the_winner_not_the_initiator(self):
        race = Race(92, "motherlode")
        a, b = [next(ant for ant in n["ants"] if isinstance(ant, SoldierAnt))
                for n in race.nests[:2]]
        with patch("ant.random.random", return_value=.8):
            a.duel(b, race.cave)
        self.assertEqual(race.capture_marks[0].victim_team, 0)
        self.assertEqual(race.capture_marks[0].attacker_team, 1)
        self.assertNotIn(a, race.ants)
        self.assertIn(b, race.ants)
        race.tick += CAPTURE_FLASH - 1
        race.step()
        self.assertFalse(any(mark.tick == 0 for mark in race.capture_marks))

    def test_combat_feedback_does_not_alter_a_published_pilot(self):
        race = Race(92, "motherlode")
        for _ in range(53 * FPS):
            race.step()
        self.assertEqual(race.scores, [74, 15, 11, 65])
        self.assertEqual(race.lead_changes, 11)
        self.assertEqual(race.population(1), 0)  # The natural wipeout in this pilot.
        self.assertGreater(sum(n["ants_captured"] for n in race.nests), 0)


if __name__ == "__main__":
    unittest.main()
