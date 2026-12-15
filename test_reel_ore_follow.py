import unittest
from dataclasses import dataclass

from reel_event_camera import Closeup
from reel_ore_follow import OreFollowProbe, PAYOFF_HOLD


@dataclass(eq=False)
class Actor:
    x: float
    y: float
    colony: dict


class Trial:
    def __init__(self):
        self.carrier = Actor(5.,10.,{"id":0})
        self.ants = [self.carrier]
        self.tick = 60
        self.ore_delivered = {0:0}

    def _extract_ore(self,ant,vein):
        vein["left"] -= 1

    def _deliver(self,ant,site):
        self.ore_delivered[ant.colony["id"]] += 1
        self.warrior = Actor(15.,11.,ant.colony)
        self.ants.append(self.warrior)
        return True


class OreFollowTests(unittest.TestCase):
    def after_delivery(self, *, survived=True):
        trial = Trial()
        probe = OreFollowProbe(trial)
        vein = {"left":2}
        trial._extract_ore(trial.carrier,vein)
        self.assertEqual(vein["left"],1)
        for tick in range(60,110):
            trial.tick = tick
            trial.carrier.x = 5.+(tick-60)*.17
            probe.observe()
        trial.tick = 110
        trial.carrier.x = 13.5
        trial._deliver(trial.carrier,3)
        self.assertEqual(trial.ore_delivered[0],1)
        if not survived:
            trial.ants.remove(trial.warrior)
        for tick in range(110,110+PAYOFF_HOLD+1):
            trial.tick = tick
            trial.warrior.y = 11.+(tick-110)*.13
            probe.observe()
        probe.close()
        self.assertNotIn("_deliver",trial.__dict__)
        return probe

    def test_selects_real_carrier_and_actual_newborn_in_one_camera_move(self):
        follow = self.after_delivery().choose((),200)
        self.assertEqual((follow.pickup,follow.payoff,follow.team,follow.fort),(60,110,0,3))
        self.assertEqual(follow.subject_at(60),(5.,10.))
        self.assertAlmostEqual(follow.subject_at(75)[0],7.55)
        self.assertEqual(follow.subject_at(110),(15.,11.))
        self.assertEqual(follow.subject_at(120),(15.,12.3))
        self.assertIsNone(follow.subject_at(110+PAYOFF_HOLD+1))
        self.assertEqual(follow.zoom_at(follow.tick),1.)
        self.assertGreater(follow.zoom_at(60),2.)
        self.assertEqual(follow.zoom_at(follow.end-1),1.)
        self.assertIsNone(follow.zoom_at(follow.end))
        for t in range(60,110+PAYOFF_HOLD):
            (x,y),(nx,ny) = follow.center_at(t),follow.center_at(t+1)
            self.assertLessEqual((nx-x)**2+(ny-y)**2,.361**2)

    def test_prefers_existing_events_and_skips_a_missing_payoff(self):
        probe = self.after_delivery()
        hero = Closeup("hero-rises",130,(20.,20.),100,2.3,2)
        self.assertIsNone(probe.choose((hero,),300))
        self.assertIsNone(probe.choose((),130))
        self.assertIsNone(self.after_delivery(survived=False).choose((),300))


if __name__ == "__main__":
    unittest.main()
