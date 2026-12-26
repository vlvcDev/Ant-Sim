"""Presentation-only flood tumble regressions."""
import unittest
from math import pi,tau

import pygame as pg
from reel_war import WarAnt
from reel_flood_tumble import Tumble,flailing_legs,paint_tumble,RECOVERY_TICKS


class FloodTumbleTests(unittest.TestCase):
    def ant(self,x=3.5,y=4.5):
        return WarAnt(x,y,{"id":0,"color":(140,226,100)},False,.13,.1,0)

    def test_seeded_tumbles_spin_both_directions_and_do_not_mutate_ant(self):
        spins=[]
        for n in range(20):
            ant=self.ant(3.5+n*.03)
            a=Tumble.catch(ant,100,1)
            b=Tumble.catch(ant,100,1)
            self.assertEqual(a,b)
            snapshot=(ant.x,ant.y,ant.hp,ant.angle)
            for tick in range(100,119):
                a.advance(tick,.75,.4)
                b.advance(tick,.75,.4)
            self.assertEqual(a,b)
            self.assertGreater(abs(a.angle-.13),tau)
            self.assertEqual(snapshot,(ant.x,ant.y,ant.hp,ant.angle))
            spins.append(a.sign)
        self.assertEqual(set(spins),{-1,1})

    def test_fractional_pose_and_recovery(self):
        ant=self.ant();a=Tumble.catch(ant,100,1)
        self.assertIsNone(a.pose(99.5,0.))
        a.advance(100,.6,0.)
        a.advance(101,.6,0.)
        self.assertAlmostEqual(a.pose(100.5,0.)[0],(a.angle+a.previous)/2)
        a.release_at(101)
        self.assertLess(a.pose(103,0.)[2],1.)
        self.assertIsNone(a.pose(101+RECOVERY_TICKS,0.))

    def test_six_legs_flail_and_spin_is_visible_in_both_views(self):
        self.assertEqual(len(flailing_legs(0,1.)),6)
        self.assertNotEqual(flailing_legs(0,1.),flailing_legs(2,1.))
        ant=self.ant()
        for segmented in (True,False):
            images=[]
            for angle,phase in ((0,0),(pi/2,3)):
                s=pg.Surface((80,80),pg.SRCALPHA)
                paint_tumble(s,40,40,ant,(angle,phase,1.),segmented=segmented)
                self.assertTrue(pg.surfarray.array_alpha(s).any())
                images.append(pg.image.tobytes(s,"RGBA"))
            self.assertNotEqual(*images)


if __name__=="__main__":unittest.main()
