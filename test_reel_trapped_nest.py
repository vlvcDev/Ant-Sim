from random import Random
from types import SimpleNamespace
import unittest

from reel_event_camera import event_closeups
from reel_hybrid import OreSiege, TrappedNest
from reel_sound_events import battle_sound_cues
from reel_war import Siege


class TrapRules(unittest.TestCase):
    def setup_siege(self, *, chance=0, site=0):
        match = OreSiege(77, trapped_nest=True, convert_survivors=True, truce_event=False)
        match.ants.clear()
        match.trap_rng = SimpleNamespace(random=lambda: chance)
        match.tick = 120
        fort = match.forts[site]
        fort.siege = Siege(1, fort.hold - 1)
        return match, fort

    def spawn_on(self, match, owner, pos, *, worker=False):
        if worker:
            match._spawn_worker(owner, owner, phase=0)
        else:
            match._spawn(owner, guard=False)
        ant = match.ants[-1]
        ant.x, ant.y = pos
        return ant

    def test_trap_only_kills_sieging_warriors_and_cannot_grant_ownership(self):
        match, fort = self.setup_siege()
        match.forts[4].owner = 0  # Defender survives elsewhere.
        x, y = fort.center
        attackers = {self.spawn_on(match, 1, (x, y)), self.spawn_on(match, 1, (x+.2, y))}
        courier = self.spawn_on(match, 1, (x, y), worker=True)
        far = self.spawn_on(match, 1, (x+fort.radius+.2, y))
        far.camp_target = 0
        far.rally_target = 0
        survivor = self.spawn_on(match, 0, match.forts[4].center)
        match._capture_forts()
        self.assertTrue(fort.ruined)
        self.assertIsNone(fort.owner)
        self.assertIsNone(fort.siege.owner)
        self.assertEqual(match.trapped_nests, [TrappedNest(120, 0, 1, 0, 2)])
        self.assertFalse(set(match.ants) & attackers)
        self.assertIn(courier, match.ants)
        self.assertIn(far, match.ants)
        self.assertIn(survivor, match.ants)
        self.assertIsNone(far.camp_target)
        self.assertIsNone(far.rally_target)
        self.assertEqual(match.taken, [])
        self.assertEqual(match.scores, [0, 0, 0, 0])
        self.assertEqual(match.recruited, [])
        self.assertEqual(len(match.noncombat_defeats), 2)
        far.x, far.y = x, y
        for _ in range(fort.hold+3):
            match.tick += 1
            match._capture_forts()
        self.assertEqual((fort.owner, fort.siege.ticks), (None, 0))
        self.assertNotIn(0, match.targets.values())
        self.assertFalse(match._deliver(courier, 0))

    def test_last_nest_loss_eliminates_old_team_without_defectors(self):
        match, fort = self.setup_siege()
        loser = self.spawn_on(match, 0, (fort.center[0]+fort.radius+.2, fort.center[1]))
        self.spawn_on(match, 1, fort.center)
        match._capture_forts()
        self.assertIn(0, match.fallen)
        self.assertNotIn(loser, match.ants)
        self.assertEqual(match.conversions, [])
        self.assertIn(1, match.leaders())

    def test_ordinary_capture_and_neutral_camp_are_not_retired(self):
        match, fort = self.setup_siege(chance=.25)
        self.spawn_on(match, 1, fort.center)
        match._capture_forts()
        self.assertEqual(fort.owner, 1)
        self.assertFalse(fort.ruined)
        self.assertEqual(match.trapped_nests, [])
        match, camp = self.setup_siege(site=4)
        self.assertIsNone(camp.owner)
        self.spawn_on(match, 1, camp.center)
        match._capture_forts()
        self.assertEqual(camp.owner, 1)
        self.assertFalse(camp.ruined)
        self.assertEqual(match.trapped_nests, [])
        self.assertEqual(len(match.recruited), 1)

    def test_no_per_tick_roll_and_default_can_be_disabled(self):
        match, fort = self.setup_siege()
        self.spawn_on(match, 1, fort.center)
        fort.siege = Siege(1, 0)
        before = Random(6)
        match.trap_rng = Random(6)
        match._capture_forts()
        self.assertEqual(match.trap_rng.getstate(), before.getstate())
        self.assertIsNotNone(OreSiege(77).trap_rng)
        disabled = OreSiege(77, trapped_nest=False)
        self.assertIsNone(disabled.trap_rng)

    def test_trap_has_visible_and_audible_event_cues(self):
        match, fort = self.setup_siege()
        self.spawn_on(match, 1, fort.center)
        match._capture_forts()
        match.tick += 180
        shots = event_closeups(match)
        self.assertEqual([shot.kind for shot in shots], ["trapped-nest"])
        self.assertEqual(shots[0].payoff, 120)
        self.assertIn((120, "trapped-nest"), battle_sound_cues(match))


if __name__ == "__main__":
    unittest.main()
