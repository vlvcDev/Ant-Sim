from unittest import TestCase
from unittest.mock import patch

from reel_hybrid import OreSiege
from render_reel import main
from reel_invaders import KINDS, hostile, species, sting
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
                    self.assertIn((event.start, "invader-arrival"), cues)
                    self.assertIn((event.shots[0], "invader-"+kind), cues)
                    self.assertTrue(all(name in {"invader-arrival", "invader-"+kind, "invader-"+kind+"-impact"}
                                        for _,name in cues))
                    self.assertIn(event.team, range(len(race.teams)))
                    self.assertIn("invader-"+kind, {shot.kind for shot in event_closeups(race)})
                    if kind == "fire":
                        self.assertGreater(len(race.invader_contacts), 1)
                        self.assertEqual(len(event.units), 3)
                    elif kind == "bullet":
                        self.assertEqual(len(event.shots), 1)
                        self.assertTrue(1 <= len(race.invader_contacts) <= 4)
                    else:
                        self.assertGreater(race.invader_slowed_ticks, 0)
                        self.assertEqual(len(event.units), 5)
                        self.assertFalse(any(e for e in race.invader_contacts))
                        self.assertFalse(event.slow_tiles)
                        self.assertFalse(race.invader_contacts)
                    all_runs.append((race.tick, tuple(race.scores), event.center,
                                     event.team, event.shots, event.impact,
                                     race.invader_contacts, race.invader_slowed_ticks))
                self.assertEqual(*all_runs)

    def test_acid_only_slows_rivals_and_does_not_change_hp(self):
        race = OreSiege(1830, invader_kind="acid")
        team = race.ants[0].colony["id"]
        owner = race.ants[0]
        rival = next(a for a in race.ants if a.colony["id"] != team)
        ally = next(a for a in race.ants if a.colony["id"] not in (team,rival.colony["id"]))
        race.invader = species("acid").create(race, (owner.x, owner.y), race.tick, team=team)
        race.tick = race.invader.impact
        race.invader.slow_tiles = {(int(a.x),int(a.y)) for a in (owner,ally,rival)}
        original = [(ant.speed,ant.hp) for ant in (owner,ally,rival)]
        with patch.object(race, "_ally", return_value=ally.colony["id"]), \
                patch.object(race, "_advance_siege_units") as advance:
            self.assertFalse(hostile(race, team, ally.colony["id"]))
            self.assertFalse(sting(race, owner, 1, .5, (owner.x,owner.y)))
            self.assertFalse(sting(race, ally, 1, .5, (ally.x,ally.y)))
            def during_movement(duel):
                self.assertEqual(owner.speed, original[0][0])
                self.assertEqual(ally.speed, original[1][0])
                self.assertAlmostEqual(rival.speed, original[2][0]*.52)
            advance.side_effect = during_movement
            race._advance_units(False)
        self.assertEqual([(a.speed,a.hp) for a in (owner,ally,rival)], original)
