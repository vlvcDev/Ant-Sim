import os
import unittest
from pathlib import Path
from unittest.mock import patch

from reel_hybrid import CAPTURE_ORE_COOLDOWN_TICKS, OreSiege
from reel_war import Siege
from render_reel import render


class OreDropoffCooldownTests(unittest.TestCase):
    def setUp(self):
        self.race = OreSiege(89,starting_workers=4,capture_ore_cooldown=True,trapped_nest=False)
        self.race.tick=100
        self.camp=4
        self.worker=next(a for a in self.race.ants if a.colony["id"]==0)

    def capture(self,index,team):
        fort=self.race.forts[index]
        fort.siege=Siege(team,fort.hold-1)
        with patch.object(self.race,"_siege_occupants",side_effect=lambda f: {team} if f is fort else set()):
            self.race._capture_forts()
        self.assertEqual(fort.owner,team)

    def test_camp_capture_keeps_reward_but_reroutes_ore_for_exactly_eight_seconds(self):
        before=self.race.population(0)
        self.capture(self.camp,0)
        self.assertEqual(self.race.population(0),before+4)
        self.worker.x,self.worker.y=self.race.forts[self.camp].center
        self.worker.cargo=True
        self.assertEqual(self.race._home(self.worker),0)
        self.race._mine_workers()
        self.assertTrue(self.worker.cargo)
        self.assertFalse(self.race._deliver(self.worker,self.camp))
        self.race.tick+=CAPTURE_ORE_COOLDOWN_TICKS-1
        self.race._mine_workers()
        self.assertEqual(self.race.ore_delivered[0],0)
        self.race.tick+=1
        self.assertEqual(self.race._home(self.worker),self.camp)
        self.race._mine_workers()
        self.assertFalse(self.worker.cargo)
        self.assertEqual(self.race.ore_delivered[0],1)
        self.assertEqual(self.race.births[-1][-1],self.camp)

    def test_last_fort_exception_takes_effect_immediately(self):
        self.capture(self.camp,0)
        self.race.tick+=1
        self.capture(0,1)
        self.assertEqual(self.race.fort_count(0),1)
        self.worker.x,self.worker.y=self.race.forts[self.camp].center
        self.worker.cargo=True
        self.assertTrue(self.race._deliver(self.worker,self.camp))

    def test_recapture_restarts_gate_and_cargo_survives_if_no_site_is_ready(self):
        self.capture(self.camp,0)
        self.race.tick+=CAPTURE_ORE_COOLDOWN_TICKS+1
        self.capture(self.camp,1)
        self.race.tick+=1
        self.capture(self.camp,0)
        self.race.tick+=1
        self.capture(5,0)
        self.capture(0,1)
        self.assertEqual(self.race.fort_count(0),2)
        self.worker.x,self.worker.y=self.race.forts[self.camp].center
        self.worker.cargo=True
        self.assertEqual(self.race._home(self.worker),self.camp)
        self.race._mine_workers()
        self.assertTrue(self.worker.cargo)
        self.assertEqual(self.race.ore_delivered[0],0)
        self.race.tick+=CAPTURE_ORE_COOLDOWN_TICKS-1
        self.assertTrue(self.race._deliver(self.worker,self.camp))

    def test_accelerated_and_portable_routing_agree_across_expiry(self):
        scenarios=[]
        for option in ("0","1"):
            with patch.dict(os.environ,{"ANT_SIM_ACCEL":option}):
                race=OreSiege(89,starting_workers=4,capture_ore_cooldown=True,trapped_nest=False)
            race.forts[self.camp].owner=0
            race.tick=100
            race._ore_open_at[self.camp]=102
            worker=next(a for a in race.ants if a.colony["id"]==0)
            worker.x,worker.y=race.forts[self.camp].center
            worker.cargo=True
            scenarios.append((race,worker))
        if not scenarios[1][0]._accelerate:
            self.skipTest("optional accelerated engine unavailable")
        for tick in (101,102,103):
            for race,worker in scenarios:
                race.step()
                self.assertEqual(race.tick,tick)
            (reference,a),(fast,b)=scenarios
            self.assertAlmostEqual(a.x,b.x,places=12)
            self.assertAlmostEqual(a.y,b.y,places=12)
            self.assertEqual(a.cargo,b.cargo)
            self.assertEqual(reference.births,fast.births)
        self.assertEqual(scenarios[1][0].births[-1][-1],self.camp)

    def test_flag_is_ore_siege_only(self):
        with self.assertRaisesRegex(ValueError,"only applies to Ore Siege"):
            render(Path("/tmp/cooldown-do-not-render.mp4"),4,mode="war",capture_ore_cooldown=True)

    def test_render_cli_defaults_only_ore_siege_to_cooldown(self):
        from render_reel import main

        class PreplayReached(Exception):
            pass

        for mode, flags, expected in (
                ("ore-siege", [], True),
                ("ore-siege", ["--no-capture-ore-cooldown"], False),
                ("ore-siege", ["--capture-ore-cooldown"], True),
                ("war", [], False)):
            with self.subTest(mode=mode,flags=flags), patch(
                    "sys.argv", ["render_reel.py","--mode",mode,"--seed","89",
                                 "--output","/tmp/ore-cooldown-default-test.mp4",*flags]), patch(
                    "render_reel.war_match_length",side_effect=PreplayReached) as preview:
                with self.assertRaises(PreplayReached):
                    main()
                self.assertIs(preview.call_args.kwargs["capture_ore_cooldown"],expected)

    def test_seed_scout_uses_the_same_cooldown_without_publishing(self):
        from buffer_publish import PublishError, choose_seed

        with patch("render_reel.war_match_length",side_effect=ValueError("test seed")) as preview:
            with self.assertRaises(PublishError):
                choose_seed([(89,"moss")])
        self.assertIs(preview.call_args.kwargs["capture_ore_cooldown"],True)
