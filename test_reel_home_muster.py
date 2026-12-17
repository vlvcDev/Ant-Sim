import unittest
from math import dist
from pathlib import Path

from reel_hybrid import OreSiege
from render_reel import render


class HomeMusterTests(unittest.TestCase):
    def test_ore_drop_off_and_newborn_use_separate_forts(self):
        for option in (False,True):
            with self.subTest(home_muster=option):
                match = OreSiege(89,starting_workers=4,home_muster=option)
                home,camp = 0,4
                match.forts[camp].owner=0
                match.tick=200
                worker=next(ant for ant in match.ants if ant.colony["id"]==0)
                worker.x,worker.y=match.forts[camp].center
                worker.cargo=True
                match._spawn_reinforcements()
                expected=home if option else camp
                self.assertEqual(match.ore_delivered[0],1)
                self.assertEqual(match.warriors(0),1)
                self.assertFalse(worker.cargo)
                self.assertEqual(match.ore_flashes[-1][1],camp)
                self.assertEqual(match.births[-1],(200,0,expected))
                self.assertEqual(match.forts[expected].spawned_at,200)
                self.assertLess(dist((match.ants[-1].x,match.ants[-1].y),
                                     match.forts[expected].center),
                                match.forts[expected].radius)

    def test_losing_home_musters_at_the_oldest_still_held_site(self):
        match=OreSiege(89,home_muster=True)
        match.forts[0].owner=1
        for i in (2,4,5,6):
            match.forts[i].owner=0
        match.recruited.extend(((40,0,4,None),(90,0,5,None),(100,0,6,None),(140,0,4,1)))
        match.taken.extend(((75,0,2,2),(130,1,0,4),(140,0,1,4)))
        self.assertEqual(match._ore_spawn_site(6),2)
        match.forts[2].owner=2
        self.assertEqual(match._ore_spawn_site(6),5)
        match.forts[5].owner=1
        self.assertEqual(match._ore_spawn_site(6),6)
        match.forts[0].owner=0
        self.assertEqual(match._ore_spawn_site(6),0)

    def test_muster_flag_is_ore_siege_only(self):
        with self.assertRaisesRegex(ValueError,"only applies to Ore Siege"):
            render(Path("/tmp/should-not-render.mp4"),4,mode="war",home_muster=True)
