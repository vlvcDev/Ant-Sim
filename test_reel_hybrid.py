import unittest

from reel_hybrid import ORE_PER_VEIN, WORKERS, OreSiege
from reel_timing import FPS


class OreSiegeTests(unittest.TestCase):
    def test_opening_crews_and_walkable_ore(self):
        for seed in (29, 41, 89, 265):
            with self.subTest(seed=seed):
                match = OreSiege(seed)
                self.assertEqual(len(match.forts), 4)
                self.assertEqual(len(match.food), 4)
                for team in match.leaders():
                    self.assertEqual(match.population(team), WORKERS)
                    self.assertEqual(match.warriors(team), 0)
                for ore in match.food:
                    self.assertEqual(ore["value"], ORE_PER_VEIN)
                    self.assertTrue(match.map.path(match.centers[0], ore["position"]))

    def test_cargo_converts_once_and_only_at_a_held_fort(self):
        match = OreSiege(89)
        worker = next(a for a in match.ants if a.colony["id"] == 0)
        self.assertFalse(match._deliver(worker, 0))
        worker.cargo = True
        self.assertFalse(match._deliver(worker, 1))
        self.assertTrue(worker.cargo)
        self.assertTrue(match._deliver(worker, 0))
        self.assertFalse(match._deliver(worker, 0))
        self.assertEqual(match.ore_delivered[0], 1)
        self.assertEqual(match.warriors(0), 1)
        warrior = match.ants[-1]
        self.assertFalse(warrior.guard)
        self.assertIsNotNone(match.targets[warrior.colony["id"]])

    def test_workers_cannot_fight_or_capture(self):
        match = OreSiege(89)
        rival = next(a for a in match.ants if a.colony["id"] == 1)
        rival.x, rival.y = match.forts[0].center
        own = match.ants[0]
        own.x, own.y = rival.x, rival.y
        match.tick = FPS
        match._fight()
        match._capture_forts()
        self.assertFalse(match.hit_marks)
        self.assertEqual(match.forts[0].siege.ticks, 0)

    def test_worker_loss_replacement_never_creates_warriors(self):
        match = OreSiege(89)
        match.ants[:] = [a for a in match.ants if a.colony["id"] != 0]
        match.tick = 4*FPS
        match._spawn_reinforcements()
        self.assertEqual(match.population(0), 1)
        self.assertEqual(match.warriors(0), 0)
        self.assertEqual(sum(match.ore_delivered), 0)

    def test_sample_finishes_and_every_delivery_has_a_warrior_birth(self):
        match = OreSiege(89)
        for _ in range(60*FPS):
            match.step()
            if match.finished:
                break
        self.assertTrue(match.finished)
        self.assertEqual(len(match.leaders()), 1)
        self.assertEqual([sum(team == i for _, team, _ in match.births) for i in range(4)],
                         match.ore_delivered)
        self.assertTrue(all(count > 0 for count in match.ore_delivered))
        self.assertEqual(len(match.fallen), 3)
