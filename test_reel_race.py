import unittest

from ant import SoldierAnt, WorkerAnt
from reel_art import FIELD, SIZE
from reel_race import DELIVERY_FLASH, HEIGHT, WIDTH, Race


class RaceTests(unittest.TestCase):
    def test_generated_cave_fills_the_portrait_frame(self):
        race = Race(18)
        self.assertEqual(FIELD.topleft, (0, 0))
        self.assertEqual(FIELD.size, SIZE)
        self.assertEqual(len(race.cave), HEIGHT)
        self.assertTrue(all(len(row) == WIDTH for row in race.cave))
        self.assertEqual(SIZE[0] * 16, SIZE[1] * 9)

    def test_worker_delivery_scores_even_when_spent(self):
        race = Race(18)
        nest = race.nests[0]
        worker = next(a for a in nest["ants"] if isinstance(a, WorkerAnt))
        worker.has_resource = True
        worker.state = "transporting"
        nest["resources_returned"] = 4
        race.step()
        self.assertEqual(race.scores, [1, 0, 0, 0])
        self.assertEqual(race.delivery_flash(0), (1, 0))
        self.assertEqual(race.lead_margin(), 1)
        race.tick += DELIVERY_FLASH
        self.assertEqual(race.delivery_flash(0)[0], 0)
        self.assertEqual(nest["resources_returned"], 0)
        self.assertEqual(len(nest["ants"]), 17)

    def test_soldier_reward_does_not_score(self):
        race = Race(18)
        soldier = next(a for a in race.nests[0]["ants"] if isinstance(a, SoldierAnt))
        soldier.has_resource = True
        soldier.state = "transporting"
        race.step()
        self.assertEqual(race.scores, [0, 0, 0, 0])
        self.assertEqual(race.nests[0]["resources_returned"], 4)
        self.assertEqual(race.delivery_flash(0)[0], 0)

    def test_seed_replays_full_race_and_scores_never_drop(self):
        def replay():
            race = Race(18)
            for _ in range(690):
                before = race.scores.copy()
                race.step()
                self.assertTrue(all(a <= b for a, b in zip(before, race.scores)))
            self.assertTrue(all(score > 0 for score in race.scores))
            self.assertGreater(race.lead_changes, 0)
            return race.scores

        self.assertEqual(replay(), replay())

    def test_tie_includes_every_colony_with_the_top_score(self):
        race = Race(18)
        race.scores[:] = [4, 9, 9, 3]
        self.assertEqual(race.leaders(), (1, 2))
        self.assertEqual(race.lead_margin(), 0)


if __name__ == "__main__":
    unittest.main()
