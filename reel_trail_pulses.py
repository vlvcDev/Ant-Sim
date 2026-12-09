"""Renderer-side highlights on the real recent route of loaded workers."""
from collections import Counter, deque
from dataclasses import dataclass, field
from math import floor

import pygame as pg

from reel_event_light import clear_path

MAX_PER_TEAM = 2
HISTORY = 31
PERIOD = 37
SWEEP = 27
TAIL = 13


@dataclass
class Track:
    team: int
    start: int
    points: deque = field(default_factory=lambda: deque(maxlen=HISTORY))


class TrailPulses:
    def __init__(self):
        self.tracks = {}
        self.tick = None

    def observe(self, race):
        """Sample every simulation tick, even if fast playback omits that frame."""
        if race.tick == self.tick:
            return
        if self.tick is not None and race.tick != self.tick+1:
            self.tracks.clear()  # Never connect points across unobserved motion.
        self.tick = race.tick
        carriers = [a for a in race.ants if a.worker and a.cargo]
        live = set(carriers)
        for ant, track in tuple(self.tracks.items()):
            if ant not in live or track.team != ant.colony["id"]:
                del self.tracks[ant]
        slots = Counter(t.team for t in self.tracks.values())
        for ant in carriers:
            team = ant.colony["id"]
            if ant not in self.tracks and slots[team] < MAX_PER_TEAM:
                self.tracks[ant] = Track(team, race.tick + 10*slots[team])
                slots[team] += 1
            if ant in self.tracks:
                self.tracks[ant].points.append((ant.x, ant.y))

    def strokes(self, cave, visible=None):
        """Yield the tapered, forward-moving stretch of each recorded trail."""
        for track in self.tracks.values():
            phase = (self.tick-track.start) % PERIOD
            if phase >= SWEEP:
                continue
            points = tuple(track.points)
            end = len(points)-1 - max(2, 24-phase)
            start = max(0, end-TAIL)
            if end <= start:
                continue
            envelope = min(1., (phase+1)/5, (SWEEP-phase)/4)
            for i in range(start, end):
                a, b = points[i:i+2]
                if a == b or not clear_path(cave, a, b):
                    continue
                if visible is not None and not all(visible(floor(x), floor(y)) for x,y in (a,b)):
                    continue
                strength = envelope*(.26+.74*(i-start+1)/(end-start))
                yield track.team, a, b, strength

    def draw(self, surface, race, cell, *, visible=None):
        for team, a, b, strength in self.strokes(race.cave, visible):
            color = race.teams[team].color
            ink = tuple(round(c*(.48+.45*strength)) for c in color)
            a, b = ((round(x*cell), round(y*cell)) for x,y in (a,b))
            pg.draw.line(surface, ink, a, b, 3+round(3*strength))
            if strength > .57:
                core = tuple(round(c+(255-c)*.38) for c in color)
                pg.draw.line(surface, core, a, b, 3)
