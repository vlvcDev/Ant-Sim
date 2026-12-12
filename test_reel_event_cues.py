from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame as pg

from reel_cave_in import CaveIn
from reel_event_camera import CAVE_RELEASE, Closeup
from reel_event_cues import CUE_BREATH, TRUCE_LABEL_FRAMES, TrucePresentation, schedule_truce
from reel_hybrid import OreSiege, Truce
from reel_siege_fx import truce_forts
from reel_sound_events import battle_sound_cues
from reel_ui import ReelUI


class CueSpacingTests(unittest.TestCase):
    def test_uncontested_truce_preserves_its_original_ticks(self):
        match = SimpleNamespace(tick=600, truce=Truce(120, (0, 1), 2, (5, 6, 17)),
                                truce_ended=380)
        self.assertEqual(schedule_truce(match, ()), TrucePresentation(120, 380))

    def test_truce_waits_for_cave_in_and_an_imminent_camera_shot(self):
        cave = CaveIn(((17, 18),), 100, fell_at=120)
        shot = Closeup("last-stand", 220, (30,35), 135, 2.15, 1)
        match = SimpleNamespace(tick=700, truce=Truce(138, (0, 1), 2, (5, 6, 17)),
                                truce_ended=550, cave_in=cave)
        plan = schedule_truce(match, (shot,))
        self.assertEqual(plan, TrucePresentation(shot.tick+shot.duration+CUE_BREATH, 550))
        self.assertEqual(match.truce.tick, 138)
        self.assertEqual(match.cave_in.fell_at, 120)

    def test_short_truce_is_not_announced_after_it_ends(self):
        match = SimpleNamespace(tick=500, truce=Truce(200, (0, 1), 2, (5, 6, 17)),
                                truce_ended=238, last_stands=((201, 0, 0, 2),))
        self.assertEqual(schedule_truce(match, ()), TrucePresentation())

    def test_delayed_banner_rim_and_chime_share_the_same_start(self):
        match = OreSiege(47)
        match.tick = 500
        match.truce = Truce(126, (0, 1), 2, (5, 6, 17))
        match.truce_ended = 430
        match.cave_in = CaveIn(((17, 30),), 100, fell_at=120)
        plan = schedule_truce(match, ())
        self.assertEqual(plan.start, 120+CAVE_RELEASE+CUE_BREATH)
        sounds = battle_sound_cues(match, truce_presentation=plan)
        self.assertIn((plan.start, "truce-start"), sounds)
        self.assertNotIn((126, "truce-start"), sounds)
        match.truce_ended = None
        ui = ReelUI()
        surface = pg.Surface((540,960))
        for tick, should_show in ((126, False), (plan.start-1, False), (plan.start, True),
                                  (plan.start+TRUCE_LABEL_FRAMES, False)):
            match.tick = tick
            with patch("reel_ui.txt") as labels:
                ui.war_hud(surface,match,tick/30,truce_presentation=plan)
            self.assertEqual(any(c.args[1].startswith("TRUCE:") for c in labels.call_args_list), should_show)
            self.assertEqual(bool(truce_forts(match.forts,match.truce,None,tick,presentation=plan)), should_show)


if __name__ == "__main__":
    unittest.main()
