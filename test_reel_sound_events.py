from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import wave

import numpy as np

from reel_cutscene import BULLET_CUTAWAY_LEAD
from reel_cave_in_audio import cave_in_build_up, cave_in_cue
from reel_flood_audio import flood_build_up, flood_cue
from reel_hero_audio import hero_cue, hero_entrance_audio
from reel_stand_audio import last_stand_cue, stand_build_up
from reel_fort_audio import fort_cue
from reel_sound_events import CUE_VOICES, battle_sound_cues, ore_sound_cues
from reel_timing import FPS, INTRO
from reel_war import OVERTIME_TICK, Rally
from reel_trap_audio import trapped_nest_build_up, trapped_nest_cue
from render_reel import PROCEDURAL_CUES, soundtrack


class EventSoundTests(unittest.TestCase):
    def test_major_events_and_final_captures_get_the_right_cues(self):
        m = SimpleNamespace(
            tick=OVERTIME_TICK+2, forts=[SimpleNamespace(home=True),
                                        SimpleNamespace(home=False)],
            taken=[(110, 1, 0, 0), (250, 1, 0, 1)],
            recruited=[(90, 0, 1, None), (250, 1, 1, 0)], fallen={0},
            rallies=[Rally(180, 2, 0, 1)], last_stands=[(180, 2, 0, 3)],
            knockback_breaks=[(66, 0, 3)],
            hero_arrival=(201, 1, 0, 3, 12), hero_exit=(220, 1, (2, 3)),
            truce=SimpleNamespace(tick=183), truce_ended=290, duel_at=250,
            conversions=[(250, 1, 0, 4, 5)],
            first_territory_hits={2: (33, 0), 4: (205, 1)},
        )
        self.assertEqual(dict((cue, tick) for tick, cue in battle_sound_cues(m)), {
            "territory-hit": 33, "save": 66, "camp-taking": 90, "fort-taking": 110,
            "last-stand": 180, "truce-start": 183, "hero-rises": 201, "territory-surge": 205,
            "hero-falls": 220, "colony-out": 250, "defectors": 250, "duel": 250,
            "truce-end": 290, "overtime": OVERTIME_TICK+1,
        })

    def test_ore_cues_fire_once_even_when_a_race_event_remains_visible(self):
        class Race:
            tick, event = 0, None

            def step(self):
                self.tick += 1
                if self.tick in (2, 5, 9):
                    name = {2: "TAKES THE LEAD", 5: "RAID", 9: "RIVAL CAPTURED"}[self.tick]
                    self.event = (self.tick, name, 1)

        self.assertEqual(ore_sound_cues(Race(), 12),
                         ((2, "race-lead"), (5, "race-raid"), (9, "race-capture")))

    def test_distinct_audible_cues_start_on_the_requested_frame(self):
        kinds = ("hero-rises", "hero-falls", "truce-start",
                 "truce-end", "camp-taking", "fort-taking", "colony-out", "ceiling-crack", "collapse",
                 "flood-warning", "flash-flood", "trapped-nest", "last-stand")
        with TemporaryDirectory() as d:
            path = Path(d) / "score.wav"

            def samples(cues=()):
                soundtrack(path, 15, event_ticks=cues)
                with wave.open(str(path), "rb") as wav:
                    return wav.getframerate(), np.frombuffer(wav.readframes(wav.getnframes()), "<i2")

            rate, baseline = samples()
            first = INTRO*rate
            signatures = set()
            for i, kind in enumerate(kinds):
                tick = 1 + (i % 4) * FPS
                _, heard = samples(((tick, kind),))
                start = first + (tick-1)*rate//FPS
                self.assertTrue(np.array_equal(heard[:start], baseline[:start]), kind)
                delta = heard[start:start+rate//20].astype(np.int32)-baseline[start:start+rate//20]
                self.assertGreater(np.linalg.norm(delta)/np.sqrt(len(delta)), 350, kind)
                signatures.add(delta.tobytes())
            self.assertEqual(len(signatures), len(kinds))
            _, crowded = samples(tuple((30, kind) for kind in CUE_VOICES.keys() | PROCEDURAL_CUES.keys()))
            self.assertLess(np.count_nonzero(np.abs(crowded.astype(np.int32)) >= 32766), rate//100)

    def test_bullet_ant_sound_leaves_a_vacuum_before_live_impact(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "test.wav"
            fire = 61
            def read(cues):
                soundtrack(path,15,event_ticks=cues)
                with wave.open(str(path), "rb") as wav:
                    return wav.getframerate(), np.frombuffer(
                        wav.readframes(wav.getnframes()), "<i2").astype(np.float32)
            rate, baseline = read(())
            _, discharge = read(((fire,"bullet-ant-fire"),))
            impact = round((INTRO+(fire-1)/FPS)*rate)
            lead = round(BULLET_CUTAWAY_LEAD*rate/FPS)
            np.testing.assert_array_equal(discharge[:impact-lead],baseline[:impact-lead])
            quiet = slice(impact-lead//2,impact)
            rms = lambda a: np.sqrt(np.mean(a*a))
            self.assertLess(rms(discharge[quiet]),.10*rms(baseline[quiet]))
            self.assertGreater(rms(discharge[impact:impact+rate//12]),8*rms(discharge[quiet]))

    def test_cave_in_has_a_heavier_attack_and_a_lingering_debris_tail(self):
        rate = 44100
        warning = cave_in_cue("ceiling-crack", rate)
        collapse = cave_in_cue("collapse", rate)
        np.testing.assert_array_equal(collapse,cave_in_cue("collapse", rate))
        self.assertTrue(np.isfinite(collapse).all())
        sample = slice(0,round(.15*rate))
        rms = lambda a: np.sqrt(np.mean(a*a))
        self.assertGreater(rms(collapse[sample]),2*rms(warning[sample]))
        self.assertGreater(rms(collapse[rate:round(1.3*rate)]),.002)
        self.assertLess(rms(collapse[-441:]),.001)
        self.assertEqual(len(cave_in_build_up(rate,4)),4*rate)
        self.assertFalse(np.any(cave_in_build_up(rate,4)[-round(.19*rate):]))

    def test_flood_surge_is_sustained_and_cutaway_leaves_room_for_impact(self):
        rate = 44100
        warning = flood_cue("flood-warning",rate)
        surge = flood_cue("flash-flood",rate)
        intro = flood_build_up(rate,4)
        np.testing.assert_array_equal(surge,flood_cue("flash-flood",rate))
        self.assertTrue(np.isfinite(surge).all())
        rms = lambda a: np.sqrt(np.mean(a*a))
        self.assertGreater(rms(surge[:rate//5]),2*rms(warning[:rate//5]))
        self.assertGreater(rms(surge[rate:rate+rate//2]),.015)
        self.assertLess(rms(surge[-441:]),.001)
        self.assertGreater(rms(intro[2*rate:3*rate]),3*rms(intro[:rate]))
        self.assertFalse(np.any(intro[-round(.065*rate):]))

    def test_trap_build_up_leaves_the_blast_to_the_live_match(self):
        rate = 44100
        build = trapped_nest_build_up(rate,4)
        blast = trapped_nest_cue("trapped-nest",rate)
        np.testing.assert_array_equal(blast,trapped_nest_cue("trapped-nest",rate))
        self.assertTrue(np.isfinite(blast).all())
        rms = lambda a: np.sqrt(np.mean(a*a))
        self.assertGreater(rms(build[round(2.13*rate):round(2.21*rate)]),
                           2*rms(build[round(.2*rate):round(.28*rate)]))
        self.assertFalse(np.any(build[round(3.80*rate):]))
        self.assertGreater(rms(blast[:rate//10]),8*rms(blast[rate//2:rate]))
        self.assertLess(rms(blast[-441:]),.001)

    def test_hero_jaw_snap_and_live_spawn_and_death_are_distinct(self):
        rate = 44100
        spawn = hero_cue("hero-rises",rate)
        death = hero_cue("hero-falls",rate)
        entrance = hero_entrance_audio(rate,4)
        np.testing.assert_array_equal(entrance,hero_entrance_audio(rate,4))
        self.assertTrue(np.isfinite(entrance).all())
        self.assertFalse(np.any(entrance[round(3.80*rate):]))
        # The visible jaw close adds a sharp transient after the heavy steps.
        def edge_rms(a, t):
            x = np.diff(a[round(t*rate):round((t+.04)*rate)])
            return np.sqrt(np.mean(x*x))
        self.assertGreater(edge_rms(entrance,3.567),3*edge_rms(entrance,3.43))
        self.assertGreater(edge_rms(death,0.),1.4*edge_rms(spawn,0.))
        self.assertFalse(np.array_equal(spawn[:rate//3],death[:rate//3]))

    def test_stand_clacks_align_with_slabs_but_only_live_cue_has_shockwave(self):
        rate = 44100
        build = stand_build_up(rate,4)
        shock = last_stand_cue("last-stand",rate)
        np.testing.assert_array_equal(build,stand_build_up(rate,4))
        self.assertTrue(np.isfinite(shock).all())
        rms = lambda a: np.sqrt(np.mean(a*a))
        def window(a,start,end):
            return a[round(start*rate):round(end*rate)]
        self.assertGreater(rms(window(build,1.2,1.7)),rms(window(build,0.,.6)))
        for contact in (2.08,2.22):
            self.assertGreater(rms(window(build,contact,contact+.07)),.05)
        self.assertFalse(np.any(build[round(3.75*rate):]))
        self.assertGreater(rms(shock[:rate//7]),9*rms(window(shock,.6,.9)))
        self.assertLess(rms(shock[-441:]),.001)

    def test_small_capture_big_capture_and_elimination_read_differently(self):
        rate = 44100
        camp,fort,out = (fort_cue(kind,rate) for kind in
                        ("camp-taking","fort-taking","colony-out"))
        np.testing.assert_array_equal(camp,fort_cue("camp-taking",rate))
        rms = lambda a: np.sqrt(np.mean(a*a))
        self.assertLess(len(camp),len(fort))
        self.assertLess(len(fort),len(out))
        self.assertGreater(rms(fort[:rate//8]),1.7*rms(camp[:rate//8]))
        self.assertGreater(rms(out[round(.22*rate):round(.34*rate)]),.05)
        for x in (camp,fort,out):
            self.assertTrue(np.isfinite(x).all())
            self.assertLess(rms(x[-441:]),.002)


if __name__ == "__main__":
    unittest.main()
