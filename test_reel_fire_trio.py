"""Fire Ant Trio rules, including simultaneous overlap and wall occlusion."""
from collections import deque
from types import SimpleNamespace as NS
import unittest

from reel_fire_trio import (DAMAGE, EMERGE_TICKS, FIRST_TICK, LAST_TICK,
                            FireTrioEvent, REACH, _formation, advance_fire_trio, fan_ground, opening_tick, fire_trio_enabled)


class FireTrioTests(unittest.TestCase):
    def fixture(self):
        base = (20.,40.)
        perches = ((22.,39.),(22.,40.),(22.,41.))
        lanes = tuple(((23.,y),(23.+REACH,y)) for _,y in perches)
        event = FireTrioEvent(FIRST_TICK,0,0,base,perches,lanes)
        fort = NS(owner=0,ruined=False,home=True,center=base)
        hits = []
        # A wall shields a single fixture ant, even from all three lanes.
        cave = NS(clear=lambda sx,sy,x,y: x != 31.)
        match = NS(tick=event.fire_tick,fire_trio=event,_fire_trio_opening=FIRST_TICK,
                   _fire_trio_force=True,forts=[fort],ants=[],map=cave,
                   _ally=lambda team: 1 if team == 0 else None,
                   note_external_damage=lambda a,dmg,direction: hits.append((a,dmg,direction)),
                   hits=hits,last_loss=[0]*4,noncombat_defeats=deque(),
                   leaders=lambda: (0,1,2,3))
        return match,event

    def ant(self, match, x, y, team, hp=4, worker=False):
        ant = NS(x=x,y=y,colony={"id":team},hp=hp,worker=worker)
        match.ants.append(ant)
        return ant

    def test_fixed_formation_charges_and_goes_back_below_the_same_fort(self):
        _, e = self.fixture()
        self.assertEqual(e.positions(e.tick-1),())
        self.assertEqual(e.positions(e.tick),(e.base,)*3)
        self.assertEqual(e.positions(e.tick+EMERGE_TICKS),e.perches)
        self.assertEqual(e.positions(e.fire_tick),e.positions(e.retreat_tick))
        self.assertEqual(e.charge(e.tick+EMERGE_TICKS),0.)
        self.assertGreater(e.charge(e.fire_tick-1),.99)
        self.assertEqual(e.charge(e.fire_tick),0.)
        for x,y in e.positions(e.hidden_tick-1):
            self.assertLess(abs(x-e.base[0])+abs(y-e.base[1]),.02)
        self.assertEqual(e.positions(e.hidden_tick),())

    def test_single_instantaneous_hit_even_in_three_fans(self):
        m,e = self.fixture()
        overlap = self.ant(m,32.,40.,2,hp=16)
        victim = self.ant(m,28.,39.,3,worker=True,hp=3)
        distant = self.ant(m,44.,40.,2,hp=4)
        allied = self.ant(m,30.,40.,1)
        friendly = self.ant(m,30.,40.,0)
        shielded = self.ant(m,31.,40.,2)
        behind = self.ant(m,22.,40.,2)
        too_far = self.ant(m,23.+REACH+1.,40.,2)
        too_wide = self.ant(m,32.,44.,2)
        self.assertTrue(all(fan_ground(m.map,overlap.x,overlap.y,lane) for lane in e.lanes))
        self.assertFalse(any(fan_ground(m.map,shielded.x,shielded.y,lane) for lane in e.lanes))
        advance_fire_trio(m)
        self.assertEqual(overlap.hp,16-DAMAGE)
        self.assertEqual([dmg for _,dmg,_ in m.hits],[DAMAGE,3,4])
        self.assertEqual(e.affected,3)
        self.assertEqual([(v.team,v.fatal) for v in e.burns],[(2,False),(3,True),(2,True)])
        self.assertEqual({(v.x,v.y,v.team,v.worker) for v in e.burns if v.fatal},set(e.losses))
        self.assertEqual(m.ants,[overlap,allied,friendly,shielded,behind,too_far,too_wide])
        self.assertEqual(e.losses,((victim.x,victim.y,3,True),(distant.x,distant.y,2,False)))
        self.assertEqual(m.last_loss[3],e.fire_tick)
        self.assertEqual(e.fired_at,e.fire_tick)
        self.assertEqual([a.hp for a in (allied,friendly,shielded,behind,too_far,too_wide)],[4]*6)
        m.tick = e.fire_tick+1
        late = self.ant(m,30.,40.,2)
        advance_fire_trio(m)
        self.assertEqual(late.hp,4)
        self.assertIs(m.fire_trio,e)

    def test_actual_formation_reaches_twenty_five_tiles(self):
        from math import hypot
        _,lanes=_formation(NS(clear=lambda *a: True),(20.,40.),0.)
        self.assertEqual(REACH,25.)
        for a,b in lanes:
            self.assertAlmostEqual(hypot(b[0]-a[0],b[1]-a[1]),25.)
        x,y=lanes[1][0]
        self.assertTrue(fan_ground(NS(clear=lambda *a: True),x+24.,y,lanes[1]))
        self.assertFalse(fan_ground(NS(clear=lambda *a: True),x+26.,y,lanes[1]))
        self.assertFalse(fan_ground(NS(clear=lambda *a: False),x+24.,y,lanes[1]))

    def test_capture_before_ignition_cancels_without_redeploying(self):
        m,e = self.fixture()
        target = self.ant(m,30.,40.,2)
        m.forts[0].owner = 2
        advance_fire_trio(m)
        self.assertIsNone(e.fired_at)
        self.assertEqual(e.cancelled_at,e.fire_tick)
        self.assertEqual(e.positions(e.fire_tick),())
        self.assertEqual(target.hp,4)
        m.forts[0].owner = 0
        m.tick = e.fire_tick+1
        advance_fire_trio(m)
        self.assertIs(m.fire_trio,e)
        self.assertIsNone(e.fired_at)

    def test_spawn_requires_a_viable_enemy_cluster_or_window_expires(self):
        m,_ = self.fixture()
        m.fire_trio,m.tick = None,FIRST_TICK
        self.ant(m,29.,40.,1)
        self.ant(m,29.,40.,0)
        self.ant(m,60.,40.,2)
        advance_fire_trio(m)
        self.assertIsNone(m.fire_trio)
        self.ant(m,27.,40.,2)
        self.ant(m,27.,41.,2)
        advance_fire_trio(m)
        self.assertIsNotNone(m.fire_trio)
        self.assertEqual(len(m.fire_trio.positions(m.fire_trio.fire_tick)),3)
        m.fire_trio,m.tick = None,LAST_TICK+1
        advance_fire_trio(m)
        self.assertIsNone(m._fire_trio_opening)
        self.assertIsNone(m.fire_trio)

    def test_roll_off_and_preview_bypasses_only_the_seed_roll(self):
        self.assertTrue(all(opening_tick(seed,False) is None for seed in range(100)))
        seq = [opening_tick(seed,True) for seed in range(100)]
        self.assertEqual(seq,[opening_tick(seed,True) for seed in range(100)])
        self.assertTrue(any(t is None for t in seq))
        self.assertTrue(any(t is not None for t in seq))
        self.assertEqual(opening_tick(1,False,force=True),FIRST_TICK)

    def test_regular_match_default_and_explicit_species_overrides(self):
        from reel_hybrid import OreSiege
        seed=next(s for s in range(100) if opening_tick(s,True) is not None)
        self.assertTrue(fire_trio_enabled())
        self.assertFalse(fire_trio_enabled(hybrid=False))
        self.assertFalse(fire_trio_enabled(other_species=True))
        self.assertFalse(fire_trio_enabled(False))
        self.assertTrue(fire_trio_enabled(force=True))
        self.assertEqual(OreSiege(seed)._fire_trio_opening,opening_tick(seed,True))
        self.assertIsNone(OreSiege(seed,fire_trio=False)._fire_trio_opening)
        self.assertIsNone(OreSiege(seed,bullet_ant_force=True)._fire_trio_opening)
        self.assertIsNone(OreSiege(seed,acid_volley=True)._fire_trio_opening)
        self.assertIsNone(OreSiege(seed,invader_kind="acid")._fire_trio_opening)

    def test_cli_and_renderer_use_same_default_as_preplay(self):
        from unittest.mock import patch
        from render_reel import main, render
        from pathlib import Path
        for args,expected in (([],None),(["--fire-ant"],True),(["--no-fire-ant"],False)):
            with patch("sys.argv",["render_reel.py","--mode","ore-siege",*args]), \
                 patch("render_reel.render",return_value=[]) as preview:
                main()
                self.assertIs(preview.call_args.kwargs["fire_trio"],expected)
        for kwargs,expected in (({},True),({"fire_trio":False},False),
                                ({"bullet_ant_force":True},False),
                                ({"acid_volley_force":True},False),
                                ({"invader_kind":"fire"},True)):
            with patch("render_reel.war_match_length",side_effect=ValueError("preplay")) as preplay:
                with self.assertRaisesRegex(ValueError,"preplay"):
                    render(Path("unused.mp4"),12190225,mode="ore-siege",**kwargs)
                self.assertIs(preplay.call_args.kwargs["fire_trio"],expected)
        with patch("render_reel.war_match_length",side_effect=ValueError("preplay")) as preplay:
            with self.assertRaisesRegex(ValueError,"preplay"):
                render(Path("unused.mp4"),12190225,mode="war")
            self.assertFalse(preplay.call_args.kwargs["fire_trio"])


if __name__ == "__main__":
    unittest.main()
