"""One-shot Acid Spitter formation and slow pool geometry."""

from math import atan2, degrees
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from reel_timing import FPS
from reel_acid_volley import (EMERGE_TICKS, FIRST_TICK, FLIGHT_TICKS, LAST_TICK,
                              AcidVolleyEvent, advance_acid_volley,
                              SLOW_FACTOR, opening_tick, _perches, _landing, _pool_tiles)


class AcidVolleyTests(unittest.TestCase):
    def fixture(self):
        base = (20.,40.)
        perches = tuple((22.,38.5+i) for i in range(5))
        lanes = tuple(((22.5,y),(31.5,y)) for _,y in perches)
        event = AcidVolleyEvent(FIRST_TICK,0,0,base,perches,lanes)
        fort = NS(owner=0,ruined=False,home=True,center=base)
        cave = NS(open=lambda x,y: True,clear=lambda sx,sy,x,y: True)
        match = NS(tick=event.fire_tick,acid_volley=event,_acid_volley_opening=FIRST_TICK,
                   _acid_volley_force=True,forts=[fort],ants=[],map=cave,
                   _ally=lambda team: 1 if team == 0 else None,leaders=lambda: (0,1,2,3))
        return match,event

    def ant(self,match,x,y,team):
        ant = NS(x=x,y=y,colony={"id":team},hp=4,worker=False,speed=.12)
        match.ants.append(ant)
        return ant

    def test_five_ants_remain_in_formation_until_retreat(self):
        _,e = self.fixture()
        self.assertEqual(e.positions(e.tick-1),())
        self.assertEqual(e.positions(e.tick),(e.base,)*5)
        self.assertEqual(e.positions(e.tick+EMERGE_TICKS),e.perches)
        self.assertEqual(e.positions(e.fire_tick),e.positions(e.impact_tick))
        self.assertEqual(e.positions(e.fire_tick),e.positions(e.retreat_tick))
        self.assertGreater(e.charge(e.fire_tick-1),.99)
        self.assertEqual(e.charge(e.fire_tick),0.)
        self.assertEqual(e.positions(e.hidden_tick),())

    def test_airborne_volley_has_no_pool_or_damage_until_landing_and_never_refires(self):
        m,e = self.fixture()
        ants = [self.ant(m,31.5,40.5,i) for i in range(4)]
        advance_acid_volley(m)
        self.assertEqual(e.fired_at,e.fire_tick)
        for m.tick in range(e.fire_tick+1,e.impact_tick):
            advance_acid_volley(m)
            self.assertFalse(e.slow_tiles)
        self.assertEqual(e.impact_tick-e.fire_tick,FLIGHT_TICKS)
        m.tick = e.impact_tick
        advance_acid_volley(m)
        mask = e.slow_tiles
        self.assertIn((31,40),mask)
        self.assertIn((33,40),mask)
        self.assertIn((34,40),mask)
        self.assertNotIn((35,40),mask)
        self.assertEqual(e.slow_until-e.impact_tick,30*FPS)
        self.assertIsNone(m._acid_volley_opening)
        m.tick = e.slow_until
        advance_acid_volley(m)
        self.assertIs(m.acid_volley,e)
        self.assertIs(e.slow_tiles,mask)
        self.assertEqual(e.fired_at,e.fire_tick)
        self.assertEqual(m.ants,ants)
        self.assertTrue(all(a.hp==4 and a.speed==.12 for a in ants))

    def test_open_ground_volley_uses_five_spokes_and_wider_pools(self):
        m,e = self.fixture()
        formation = _perches(m.map,e.base,1.,0.)
        angles = [round(degrees(atan2(dy,dx))) for _,_,dx,dy in formation]
        self.assertEqual(angles,[-50,-25,0,25,50])
        lanes = tuple((mouth,_landing(m.map,mouth,dx,dy,9.5))
                      for _,mouth,dx,dy in formation)
        landings = [land for _,land in lanes]
        self.assertEqual(len(set(landings)),5)
        self.assertGreater(landings[-1][1]-landings[0][1],16.)
        self.assertGreater(len(_pool_tiles(m.map,lanes)),120)

    def test_splash_does_not_cross_wall_or_reach_around_it(self):
        m,e = self.fixture()
        # One closed tile catches the direct splash ray to the next tile.
        m.map.open = lambda x,y: (int(x),int(y)) != (32,40)
        m.map.clear = lambda sx,sy,x,y: m.map.open(x,y) and int(x) <= 32
        advance_acid_volley(m)
        m.tick = e.impact_tick
        advance_acid_volley(m)
        self.assertIn((31,40),e.slow_tiles)
        self.assertNotIn((32,40),e.slow_tiles)
        self.assertNotIn((33,40),e.slow_tiles)

    def test_new_wall_between_launch_and_landing_prevents_pool_on_far_side(self):
        m,e = self.fixture()
        advance_acid_volley(m)
        m.map.clear = lambda sx,sy,x,y: not (sx < 29. < x)
        m.tick = e.impact_tick
        advance_acid_volley(m)
        self.assertFalse(e.slow_tiles)

    def test_fort_capture_cancels_if_unfired_but_not_midflight(self):
        m,e = self.fixture()
        m.forts[0].owner = 2
        advance_acid_volley(m)
        self.assertEqual(e.cancelled_at,e.fire_tick)
        self.assertIsNone(e.fired_at)
        self.assertEqual(e.positions(e.fire_tick),())
        m,e = self.fixture()
        advance_acid_volley(m)
        m.forts[0].owner = 2
        m.tick = e.impact_tick
        advance_acid_volley(m)
        self.assertIn((31,40),e.slow_tiles)
        self.assertIsNone(e.cancelled_at)

    def test_preview_requires_real_hostile_traffic_and_never_deploys_late(self):
        m,_ = self.fixture()
        m.acid_volley,m.tick = None,FIRST_TICK
        self.ant(m,30.5,40.5,0)
        self.ant(m,30.5,40.5,1)
        self.ant(m,60.5,40.5,2)
        advance_acid_volley(m)
        self.assertIsNone(m.acid_volley)
        self.ant(m,30.5,40.5,2)
        self.ant(m,30.5,41.5,3)
        advance_acid_volley(m)
        self.assertEqual(len(m.acid_volley.lanes),5)
        m.acid_volley,m.tick = None,LAST_TICK+1
        advance_acid_volley(m)
        self.assertIsNone(m._acid_volley_opening)

    def test_movement_slows_only_hostiles_in_pool_then_restores_normal_speed(self):
        from reel_hybrid import OreSiege
        from reel_war import WarAnt

        _,e = self.fixture()
        match = OreSiege(10)
        match.acid_volley = e
        e.fired_at = e.fire_tick
        e.slow_tiles = frozenset({(31,40)})
        for i,(team,x) in enumerate(((0,31.5),(1,31.5),(2,31.5),(3,36.5))):
            ant = WarAnt(x,40.5,{"id":team},False,0.,.12,0)
            match.ants[i] = ant
        match.ants[:] = match.ants[:4]
        team,ally,enemy,outside = match.ants
        observations = []
        with patch.object(match,"_ally",return_value=1), \
                patch.object(match,"_advance_siege_units",
                             side_effect=lambda _: observations.append(tuple(a.speed for a in match.ants))):
            for tick in (e.impact_tick-1,e.impact_tick,e.impact_tick+29*FPS,e.slow_until-1,e.slow_until):
                match.tick = tick
                match._advance_units(False)
                self.assertEqual(tuple(a.speed for a in match.ants),(.12,)*4)
                self.assertEqual(tuple(a.hp for a in match.ants),(4,)*4)
        self.assertEqual(observations,[(.12,)*4]+[(.12,.12,.12*SLOW_FACTOR,.12)]*3+[(.12,)*4])
        self.assertEqual(e.slowed_units,{enemy})
        self.assertEqual(e.slowed_ticks,3)

    def test_pool_halves_actual_warrior_and_hero_attack_frequency(self):
        from reel_hybrid import OreSiege
        from reel_war import WarAnt

        def attack_gaps(hero, affected):
            _,event = self.fixture()
            match = OreSiege(10)
            match.ants.clear()
            x,y = map(int,match.forts[0].center)
            if affected:
                match.acid_volley = event
                event.fired_at = event.fire_tick
                event.slow_tiles = frozenset({(x,y)})
            match.lifesteal = 0
            match._spawn_worker(0,0,phase=0,radius=0)
            match._keep_ant(WarAnt(x+.2,y+.5,match.nests[2],False,0.,0.,0,is_hero=hero))
            victim,attacker = match.ants
            victim.max_hp = victim.hp = 500
            victim.speed = 0.
            strikes = []
            for offset in range(145):
                match.tick = event.impact_tick + offset
                victim.x,victim.y = x+.6,y+.5
                attacker.x,attacker.y = x+.2,y+.5
                victim.recoil_x = victim.recoil_y = 0.
                match._advance_units(False)
                if victim.hit_at == match.tick:
                    strikes.append(offset)
                    if len(strikes) == 5:
                        break
            self.assertEqual(len(strikes),5)
            self.assertEqual(strikes[0],0)
            return [b-a for a,b in zip(strikes,strikes[1:])]

        for hero in (False,True):
            with self.subTest(hero=hero):
                normal = attack_gaps(hero,False)
                self.assertEqual(attack_gaps(hero,True),[2*n for n in normal])

    def test_cooldown_recovers_normally_outside_pool_and_at_expiry(self):
        from reel_hybrid import OreSiege
        from reel_war import WarAnt

        _,event = self.fixture()
        match = OreSiege(10)
        match.acid_volley = event
        event.fired_at = event.fire_tick
        event.slow_tiles = frozenset({(31,40)})
        t = event.impact_tick
        match.ants[:] = [WarAnt(31.5,40.5,{"id":team},False,0.,.12,t+10)
                         for team in range(4)]
        owner,ally,enemy,outside = match.ants
        outside.x = 30.5
        with patch.object(match,"_ally",return_value=1), \
                patch.object(match,"_advance_siege_units"):
            match.tick = t-1
            match._advance_units(False)
            self.assertEqual(enemy.ready,t+10)
            match.tick = t
            match._advance_units(False)
            self.assertEqual(enemy.ready,t+11)
            match.tick += 1
            match._advance_units(False)
            self.assertEqual(enemy.ready,t+11)
            match.tick += 1
            enemy.x = 30.5
            match._advance_units(False)
            self.assertEqual(enemy.ready,t+11)
            enemy.x = 31.5
            match.tick = event.slow_until-2
            enemy.ready = event.slow_until
            match._advance_units(False)
            self.assertEqual(enemy.ready,event.slow_until+1)
            match.tick += 1
            match._advance_units(False)
            self.assertEqual(enemy.ready,event.slow_until+1)
            match.tick = event.slow_until
            match._advance_units(False)
            self.assertEqual(enemy.ready,event.slow_until+1)
        self.assertEqual([a.ready for a in (owner,ally,outside)],[t+10]*3)

    def test_pool_is_visible_late_and_clears_on_the_expiry_tick(self):
        import pygame as pg
        from reel_acid_volley_art import AcidVolleyPainter

        race,e = self.fixture()
        e.fired_at = e.fire_tick
        e.slow_tiles = frozenset({(31,40)})
        ground = (18,19,23)
        painter = AcidVolleyPainter()
        surface = pg.Surface((400,500))
        for tick, visible in ((e.impact_tick-1,False),(e.impact_tick,True),
                              (e.impact_tick+29*FPS,True),(e.slow_until,False)):
            surface.fill(ground)
            painter.ground(surface,race,tick,10)
            self.assertEqual(surface.get_at((315,405))[:3] != ground,visible)

    def test_default_off_and_seeded_opt_in(self):
        self.assertTrue(all(opening_tick(seed,False) is None for seed in range(100)))
        seq = [opening_tick(seed,True) for seed in range(100)]
        self.assertEqual(seq,[opening_tick(seed,True) for seed in range(100)])
        self.assertTrue(any(t is None for t in seq))
        self.assertTrue(any(t is not None for t in seq))
        self.assertEqual(opening_tick(1,False,force=True),FIRST_TICK)


if __name__ == "__main__":
    unittest.main()
