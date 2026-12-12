from unittest import TestCase
from unittest.mock import patch

from reel_hybrid import OreSiege
from render_reel import main
from reel_invaders import KINDS, species
from reel_sound_events import battle_sound_cues
from reel_event_camera import event_closeups
from reel_timing import FPS


class InvaderTests(TestCase):
    def test_cli_forwards_an_invader_to_the_renderer(self):
        with patch("sys.argv", ["render_reel.py", "--mode", "ore-siege", "--invader", "bullet"]), \
                patch("render_reel.render", return_value=()) as render:
            main()
        self.assertEqual(render.call_args.kwargs["invader_kind"], "bullet")

    def test_default_match_does_not_spawn_invasion(self):
        race = OreSiege(1830)
        self.assertIsNone(race.invader_rules)
        for _ in range(13*FPS):
            race.step()
        self.assertIsNone(race.invader)

    def test_each_showcase_has_only_its_own_cue_and_camera(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                all_runs = []
                for _ in range(2):
                    race = OreSiege(1830, invader_kind=kind, truce_event=False)
                    while not race.finished:
                        race.step()
                        self.assertLess(race.tick, 150*FPS)
                    event = race.invader
                    self.assertIsNotNone(event)
                    self.assertLess(event.start, event.impact)
                    self.assertLess(event.impact, event.end)
                    cues = [(t,k) for t,k in battle_sound_cues(race) if k.startswith("invader-")]
                    self.assertEqual(cues, [(event.impact, "invader-"+kind)])
                    self.assertIn("invader-"+kind, {shot.kind for shot in event_closeups(race)})
                    if kind == "fire":
                        self.assertGreater(len(race.invader_contacts), 1)
                    elif kind == "bullet":
                        self.assertEqual(len(race.invader_contacts), 1)
                    else:
                        self.assertGreater(race.invader_slowed_ticks, 0)
                        self.assertFalse(event.slow_tiles)
                        self.assertFalse(race.invader_contacts)
                    all_runs.append((race.tick, tuple(race.scores), event.center,
                                     event.impact, race.invader_contacts, race.invader_slowed_ticks))
                self.assertEqual(*all_runs)

    def test_acid_speed_is_only_temporary_during_the_movement_call(self):
        race = OreSiege(1830, invader_kind="acid")
        worker = race.ants[0]
        race.invader = species("acid").create(race, (worker.x, worker.y), race.tick)
        race.tick = race.invader.impact
        race.invader.slow_tiles = {(int(worker.x), int(worker.y))}
        original = worker.speed
        with patch.object(race, "_advance_siege_units") as advance:
            advance.side_effect = lambda duel: self.assertAlmostEqual(worker.speed, original*.52)
            race._advance_units(False)
        self.assertEqual(worker.speed, original)
