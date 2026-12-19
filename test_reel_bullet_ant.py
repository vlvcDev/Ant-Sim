"""Regression coverage for the Ore Siege Bullet Ant lifecycle and beam."""

import unittest
from math import sqrt
from types import SimpleNamespace as NS
from unittest.mock import patch

from reel_bullet_ant import (BEAM_FLASH_TICKS, EMERGE_TICKS, FIRST_TICK,
                             LAST_TICK, BulletAntEvent, _in_beam, _select_venue,
                             opening_tick)
from reel_hybrid import OreSiege, Truce


class BulletAntTests(unittest.TestCase):
    def fixture(self):
        race = OreSiege(77, bullet_ant_force=True, truce_event=False)
        race.ants.clear()
        bx, by = race.forts[0].center
        race.bullet_ant = BulletAntEvent(FIRST_TICK,0,0,(bx,by),(bx+2.2,by),
                                          (bx+3.2,by),(bx+16,by))
        race.tick = race.bullet_ant.fire_tick-1
        return race, race.bullet_ant

    def spawn(self, race, team, x, y, *, worker=False, hp=None):
        if worker:
            race._spawn_worker(team,team,phase=0.)
        else:
            race._spawn(team,guard=False)
        ant = race.ants[-1]
        ant.x, ant.y = x, y
        if hp is not None:
            ant.hp = ant.max_hp = hp
        return ant

    def test_oversized_sprite_emerges_charges_fires_then_retracts_to_same_base(self):
        _, event = self.fixture()
        self.assertIsNone(event.position(event.tick-1))
        self.assertEqual(event.position(event.tick),event.base)
        self.assertEqual(event.position(event.tick+EMERGE_TICKS),event.perch)
        self.assertEqual(event.charge(event.tick+EMERGE_TICKS),0.)
        self.assertGreater(event.charge(event.fire_tick-1),.99)
        self.assertEqual(event.charge(event.fire_tick),0.)
        self.assertEqual(event.position(event.fire_tick),event.perch)
        self.assertEqual(event.retreat_tick,event.fire_tick+BEAM_FLASH_TICKS)
        self.assertEqual(event.position(event.retreat_tick),event.perch)
        step = event.position(event.hidden_tick-1)
        self.assertLess(abs(step[0]-event.base[0]),.01)
        self.assertIsNone(event.position(event.hidden_tick))
        self.assertIsNone(event.position(event.hidden_tick+999))

    def test_fires_once_and_removes_every_hostile_inside_only(self):
        race,event = self.fixture()
        ox,oy = event.origin
        ex,_ = event.end
        self.assertEqual(event.half_width * 2, 5.)
        # Current truce partner remains safe even if the lane crosses it.
        race.truce = Truce(race.tick,(0,1),2,(3,3,3))
        victim_hp = self.spawn(race,2,ox+2,oy,hp=24)
        worker = self.spawn(race,2,ox+3,oy+event.half_width,worker=True)
        end_victim = self.spawn(race,3,ex,oy)
        widened_lane_victim = self.spawn(race,3,ox+6,oy-2.)
        friendly = self.spawn(race,0,ox+4,oy)
        ally = self.spawn(race,1,ox+5,oy)
        outside = self.spawn(race,2,ox+2,oy-event.half_width-.01)
        behind = self.spawn(race,3,ox-.01,oy)
        beyond = self.spawn(race,3,ex+.01,oy)
        survivors = [friendly,ally,outside,behind,beyond]
        owners = [f.owner for f in race.forts]
        with patch.object(race,"_advance_units"), patch.object(race,"_capture_forts"), \
                patch.object(race,"_spawn_reinforcements"):
            race.step()
            self.assertEqual(race.ants,survivors)
            self.assertEqual([a.hp for a in survivors],[4]*5)
            self.assertEqual([a.hp for a in (victim_hp,worker,end_victim,widened_lane_victim)],[0]*4)
            self.assertEqual(event.fired_at,event.fire_tick)
            self.assertEqual(event.losses,((ox+2,oy,2,False),(ox+3,oy+2.5,2,True),
                                           (ex,oy,3,False),(ox+6,oy-2.,3,False)))
            self.assertEqual(race.last_loss[2:], [event.fire_tick]*2)
            self.assertEqual(len(race.noncombat_defeats),4)
            self.assertEqual([hit.damage for hit in race.external_hits],[24,3,4,4])
            self.assertTrue(all(hit.fatal for hit in race.external_hits))
            later = self.spawn(race,3,ox+5,oy)
            for _ in range(event.hidden_tick-event.fire_tick+1):
                race.step()
            self.assertIn(later,race.ants)  # Visual linger isn't a damage-over-time zone.
            self.assertEqual(race.external_hits,[])
            self.assertIsNone(event.position(race.tick))
            self.assertIs(race.bullet_ant,event)
            self.assertEqual(event.fired_at,event.fire_tick)  # Scorch can persist after hiding.
            race.tick = LAST_TICK+100
            race.step()
            self.assertIs(race.bullet_ant,event)
        self.assertEqual([f.owner for f in race.forts],owners)

    def test_losing_the_source_fort_before_fire_cancels_and_cannot_respawn(self):
        race,event = self.fixture()
        ox,oy = event.origin
        victim = self.spawn(race,2,ox+4,oy)
        race.forts[event.site].owner = 2
        with patch.object(race,"_advance_units"), patch.object(race,"_capture_forts"), \
                patch.object(race,"_spawn_reinforcements"):
            race.step()
            self.assertEqual(event.cancelled_at,event.fire_tick)
            self.assertIsNone(event.fired_at)
            self.assertIsNone(event.position(race.tick))
            self.assertIn(victim,race.ants)
            race.forts[event.site].owner = event.team
            race.step()
            self.assertIs(race.bullet_ant,event)
            self.assertIsNone(event.fired_at)

    def test_terminal_shot_retreat_survives_in_playback_and_audio(self):
        from render_reel import war_match_length
        from reel_timing import FPS

        class TerminalBulletMatch(OreSiege):
            def __init__(self,seed,**opts):
                super().__init__(seed,**opts)
                bx,by = self.forts[0].center
                self.bullet_ant = BulletAntEvent(FIRST_TICK,0,0,(bx,by),(bx+2.2,by),
                                                 (bx+3.2,by),(bx+16,by))
                self.tick = FIRST_TICK-1

            def _advance_units(self,duel):
                pass

            def _spawn_reinforcements(self):
                pass

            def _capture_forts(self):
                if self.tick == self.bullet_ant.fire_tick:
                    # Arrange a victory on the exact fire tick. Only the
                    # presentation may run past this point.
                    for fort in self.forts[1:]:
                        fort.owner = None

        playback, cues, events = [], [], []
        with patch("render_reel.OreSiege",TerminalBulletMatch):
            duration = war_match_length(77,hybrid=True,exact_finish=True,playback=playback,
                                        event_ticks=cues,bullet_cutscene_events=events,
                                        bullet_ant_force=True)
        event, = events
        self.assertEqual(event.fired_at,event.fire_tick)
        self.assertEqual(round(duration*FPS),event.hidden_tick)
        self.assertEqual(playback[-1],event.hidden_tick)
        self.assertIn(event.retreat_tick,playback)
        self.assertIn((event.retreat_tick,"bullet-ant-return"),cues)

    def aim_fixture(self, *, tied=False, ally=None, blocked=False):
        fort = NS(owner=0, home=True, ruined=False, center=(20.,40.))
        # The smaller colony has a dense south lane of warriors. The larger
        # colony has workers scattered around the map and two in the east lane.
        ants = [NS(x=20.,y=48.+i,colony={"id":1},worker=False) for i in range(6)]
        ants += [NS(x=x,y=y,colony={"id":2},worker=True) for x,y in
                 [(30.,40.),(32.,41.),(7.,30.),(8.,31.),(9.,32.),(10.,33.)]]
        if not tied:
            ants.append(NS(x=11.,y=34.,colony={"id":2},worker=True))
        return NS(tick=FIRST_TICK, forts=[fort],
                  ants=ants, leaders=lambda: (0,1,2), _ally=lambda team: ally,
                  map=NS(clear=lambda bx,by,ox,oy: not blocked or ox == bx))

    @patch("reel_bullet_ant._AIM", ((1.,0.),(0.,1.)))
    def test_population_beats_denser_lane_and_includes_workers(self):
        event = _select_venue(self.aim_fixture(),2)
        self.assertEqual(event.target_team,2)
        self.assertEqual(event.origin[1],event.end[1])

    @patch("reel_bullet_ant._AIM", ((1.,0.),(0.,1.)))
    def test_does_not_fall_back_to_smaller_colony_if_largest_is_allied_or_blocked(self):
        self.assertIsNone(_select_venue(self.aim_fixture(ally=2),2))
        self.assertIsNone(_select_venue(self.aim_fixture(blocked=True),2))

    @patch("reel_bullet_ant._AIM", ((1.,0.),(0.,1.)))
    def test_tied_largest_colonies_can_both_be_targeted(self):
        self.assertEqual(_select_venue(self.aim_fixture(tied=True),2).target_team,1)
        self.assertEqual(_select_venue(self.aim_fixture(tied=True,ally=1),2).target_team,2)

    def test_diagonal_cross_section_and_origin_are_exact(self):
        d = sqrt(.5)
        self.assertTrue(_in_beam(3*d,3*d,(0,0),d,d,8,1.5))
        self.assertTrue(_in_beam(4.5*d,1.5*d,(0,0),d,d,8,1.5))
        self.assertFalse(_in_beam(4.51*d,1.49*d,(0,0),d,d,8,1.5))
        self.assertFalse(_in_beam(-d,-d,(0,0),d,d,8,1.5))
        self.assertFalse(_in_beam(9*d,9*d,(0,0),d,d,8,1.5))

    def test_seed_gate_is_deterministic_and_default_is_off(self):
        draws = [opening_tick(seed,True) for seed in range(100)]
        self.assertEqual(draws,[opening_tick(seed,True) for seed in range(100)])
        self.assertTrue(any(tick is None for tick in draws))
        self.assertTrue(any(tick is not None for tick in draws))
        self.assertTrue(all(opening_tick(seed,False) is None for seed in range(100)))
        self.assertEqual(opening_tick(100,False,force=True),FIRST_TICK)


if __name__ == "__main__":
    unittest.main()
