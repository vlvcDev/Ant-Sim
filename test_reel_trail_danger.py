import unittest
from types import SimpleNamespace

import numpy as np

from reel_hybrid import OreSiege
from reel_trail_danger import SUPPRESSION, TRAIL_CAP, TrailDanger


class SplitCave:
    """A solid wall separates two scent trails behind the same contact area."""
    def open(self,x,y):
        return int(x)!=5

    def clear(self,x,y,tx,ty):
        return (x<5 and tx<5) or (x>=6 and tx>=6)


class TrailDangerTests(unittest.TestCase):
    def setUp(self):
        self.race = SimpleNamespace(tick=40,maps=[np.full((10,10),20.) for _ in range(4)],
                                    map=SplitCave())
        self.danger = TrailDanger()

    def test_repeated_worker_losses_only_quiet_the_local_allied_trail(self):
        maps = self.race.maps
        self.danger.loss(self.race,1,4.6,4.5)
        self.danger.hush(self.race)
        self.assertEqual(maps[1][4,4],20.)
        self.race.tick+=1
        self.danger.loss(self.race,1,4.4,4.9)
        self.danger.hush(self.race)
        self.assertEqual(len(self.danger.activations),1)
        self.assertEqual(maps[1][4,4],TRAIL_CAP)
        self.assertEqual(maps[0][4,4],20.)
        self.assertEqual(maps[1][4,6],20.)
        self.assertEqual(maps[1][0,0],20.)
        self.race.tick+=SUPPRESSION-1
        maps[1][4,4]=25.
        self.danger.hush(self.race)
        self.assertEqual(maps[1][4,4],TRAIL_CAP)
        self.race.tick+=1
        maps[1][4,4]=25.
        self.danger.hush(self.race)
        self.assertEqual(maps[1][4,4],25.)

    def test_no_scent_means_no_suppression_and_no_default_change(self):
        race = self.race
        race.maps[1].fill(0.)
        self.danger.loss(race,1,4.4,4.4)
        self.danger.loss(race,1,4.3,4.3)
        self.assertFalse(self.danger.activations)
        self.assertIsNone(OreSiege(48).trail_danger)
        self.assertIsInstance(OreSiege(48,safer_trails=True).trail_danger,TrailDanger)

    def test_contacts_on_opposite_sides_of_a_wall_do_not_combine(self):
        self.danger.loss(self.race,1,4.8,4.5)
        self.danger.loss(self.race,1,6.1,4.5)
        self.assertFalse(self.danger.activations)
