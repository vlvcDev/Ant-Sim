import unittest
from types import SimpleNamespace as NS

from reel_hybrid import OreSiege
from reel_regroup import Regroup, LIMIT, MIN_REST


class Ant:
    def __init__(self,team,x,y,**fields):
        self.colony = {"id":team}
        self.x,self.y = x,y
        self.hp = 1
        self.angle = 0.
        self.speed = .2
        self.recoil_x = self.recoil_y = 0.
        self.worker = self.guard = False
        self.is_hero = False
        self.surge_until = 0
        self.garrison = None
        self.__dict__.update(fields)


class World:
    def clear(self,*args):
        return True

    def path_length(self,start,goal):
        return abs(start[0]-goal[0])+abs(start[1]-goal[1])

    def waypoint(self,x,y,tx,ty):
        return tx,ty

    def slide(self,x,y,tx,ty):
        return tx,ty


class RegroupTests(unittest.TestCase):
    def setUp(self):
        self.group = [Ant(0,10+i*.2,10) for i in range(3)]
        self.enemies = [Ant(1,8+i*.13,10.5) for i in range(7)]
        self.fort = NS(owner=0,ruined=False,siege=NS(owner=None),center=(15,10),radius=2.7)
        self.race = NS(tick=100,map=World(),ants=self.group+self.enemies,
                       forts=[self.fort],hero_fear_routes={},ore_delivered=[0]*4,
                       finished=False,_ally=lambda _:None)

    def trigger(self,enabled=True):
        regroup = Regroup(enabled)
        regroup.note_loss(self.race,Ant(0,10,10))
        regroup.observe(self.race)
        self.assertFalse(regroup.events)
        self.race.tick+=1
        regroup.note_loss(self.race,Ant(0,10.2,10))
        regroup.observe(self.race)
        return regroup

    def test_brief_withdrawal_uses_existing_speed_and_leaves_hp_unchanged(self):
        decision = self.trigger()
        self.assertEqual(tuple(decision.orders),tuple(self.group))
        self.assertEqual(decision.in_transit(),set(self.group))
        ant=self.group[0]
        x,y=decision.move(self.race,ant,ant.x,ant.y)
        self.assertGreater(x,ant.x)
        self.assertLessEqual((x-ant.x)**2+(y-ant.y)**2,(ant.speed+1e-9)**2)
        self.assertEqual(ant.hp,1)
        # A fighter already inside the rally point can defend on contact.
        ant.x,ant.y=self.fort.center
        decision.move(self.race,ant,ant.x,ant.y)
        self.assertNotIn(ant,decision.in_transit())
        self.race.tick+=MIN_REST
        self.race.ore_delivered[0]+=1
        decision.observe(self.race)
        self.assertNotIn(ant,decision.orders)
        self.assertEqual(decision.events[0].released[ant],"reinforced")
        self.race.tick=decision.events[0].tick+LIMIT
        decision.observe(self.race)
        self.assertFalse(decision.orders)
        self.assertEqual(decision.events[0].survived[LIMIT],3)

    def test_same_initial_detection_without_changing_control_orders(self):
        decision=self.trigger(enabled=False)
        self.assertFalse(decision.orders)
        self.assertEqual(decision.events[0].squad,tuple(self.group))
        self.assertIsNone(OreSiege(1800).regroup)

    def test_no_orders_to_unsafe_fort_and_existing_orders_cancel_if_it_falls(self):
        self.fort.siege.owner=1
        self.assertFalse(self.trigger().events)
        self.fort.siege.owner=None
        decision=self.trigger()
        self.fort.owner=1
        self.race.tick+=1
        decision.observe(self.race)
        self.assertFalse(decision.orders)
        self.assertEqual(set(decision.events[0].released.values()),{"interrupted"})

    def test_does_not_pull_guards_heroes_workers_or_an_extant_last_stand(self):
        champions = [Ant(0,10,10,worker=True),Ant(0,10,10,is_hero=True),
                     Ant(0,10,10,guard=True),Ant(0,10,10,surge_until=120)]
        self.race.ants.extend(champions)
        self.race.ants.extend(Ant(1,8.5+i*.07,9.7) for i in range(6))
        decision=self.trigger()
        self.assertEqual(set(decision.orders),set(self.group))
