from dataclasses import dataclass, field
from types import SimpleNamespace
import unittest

import pygame as pg

from reel_trail_pulses import HISTORY, MAX_PER_TEAM, TrailPulses


@dataclass(eq=False)
class Ant:
    worker: bool = True
    cargo: bool = True
    x: float = 1.5
    y: float = 1.5
    colony: dict = field(default_factory=lambda: {"id": 0})


class TrailPulseTests(unittest.TestCase):
    def setUp(self):
        self.trails = TrailPulses()
        self.ant = Ant()
        self.cave = [[0]*12 for _ in range(12)]
        self.race = SimpleNamespace(tick=0, ants=[self.ant], cave=self.cave,
                                    teams=[SimpleNamespace(color=(90, 235, 170))])

    def test_tracks_only_loaded_workers_and_caps_each_colony(self):
        self.race.ants += [Ant(), Ant(), Ant(cargo=False), Ant(worker=False), Ant(colony={"id":1})]
        self.trails.observe(self.race)
        self.assertEqual(sum(t.team == 0 for t in self.trails.tracks.values()), MAX_PER_TEAM)
        self.assertEqual(sum(t.team == 1 for t in self.trails.tracks.values()), 1)
        self.assertTrue(all(a.worker and a.cargo for a in self.trails.tracks))
        self.ant.cargo = False
        self.race.tick += 1
        self.trails.observe(self.race)
        self.assertNotIn(self.ant, self.trails.tracks)
        self.assertIn(self.race.ants[2], self.trails.tracks)

    def test_pulses_follow_bends_and_mask_closed_or_hidden_tiles(self):
        for tick in range(23):
            self.race.tick = tick
            self.ant.x = 1.5+min(tick, 12)*.25
            self.ant.y = 1.5+max(0,tick-12)*.25
            self.trails.observe(self.race)
        strokes = list(self.trails.strokes(self.cave))
        self.assertTrue(any(a[0]!=b[0] and a[1]==b[1] for _,a,b,_ in strokes))
        self.assertTrue(any(a[1]!=b[1] and a[0]==b[0] for _,a,b,_ in strokes))
        self.assertTrue(all(a[0]==b[0] or a[1]==b[1] for _,a,b,_ in strokes))
        self.cave[2][4] = 1
        safe = list(self.trails.strokes(self.cave, visible=lambda x,y:y<3))
        self.assertTrue(safe)
        self.assertTrue(all(y<3 and not self.cave[int(y)][int(x)]
                            for _,a,b,_ in safe for x,y in (a,b)))
        canvas = pg.Surface((120,120))
        self.trails.draw(canvas,self.race,10)
        self.assertGreater(canvas.get_at((40,15)).g,90)
        self.assertEqual(canvas.get_at((40,25)).g,0)

    def test_history_is_bounded_and_does_not_bridge_unobserved_ticks(self):
        for tick in range(2*HISTORY):
            self.race.tick = tick
            self.trails.observe(self.race)
        track = self.trails.tracks[self.ant]
        self.assertEqual(len(track.points), HISTORY)
        self.race.tick += 2
        self.trails.observe(self.race)
        self.assertEqual(len(self.trails.tracks[self.ant].points), 1)
        self.assertFalse(list(self.trails.strokes(self.cave)))
