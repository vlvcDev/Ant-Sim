"""Playback-only acceleration for low-action stretches of Ant War."""

from itertools import groupby
from math import ceil

from reel_timing import FPS, MIN_DURATION, match_seconds
from reel_war import OVERTIME_TICK
from reel_war_tunnel import DUST_TICKS

MIN_FAST_GAP = FPS


def full_match_frames(finish_tick):
    return max(match_seconds(MIN_DURATION), ceil(finish_tick/FPS) + 1) * FPS


class PaceProbe:
    def __init__(self):
        self.protected = set()

    def _protect(self, tick, before, after):
        self.protected.update(range(max(1, tick-before), tick+after+1))

    def observe(self, war):
        tick = war.tick
        # A few isolated hits may land while most ants are traveling.
        # Keep sustained exchanges at full speed instead of letting a distant
        # one-on-one hold the whole reel at 1×.
        strikes = sum(hit.tick >= tick-5 for hit in war.hit_marks)
        falls = sum(mark.tick >= tick-5 for mark in war.capture_marks)
        if strikes + 2*falls >= 9:
            self._protect(tick, FPS//3, FPS//2)
        if (any(events and events[-1][0] == tick for events in (war.taken, war.recruited, getattr(war, "last_stands", ())))
                or any(events and events[-1].tick == tick
                       for events in (war.rallies, war.siege_cues))
                or tick == OVERTIME_TICK + 1):
            self._protect(tick, 3*FPS//4, FPS)
        if any(tick == t for t, _ in getattr(war, "first_territory_hits", {}).values()):
            self._protect(tick, FPS//2, FPS)
        hero = getattr(war, "hero_arrival", None)
        if hero and hero[0] == tick:
            self._protect(tick, FPS//2, 2*FPS)
        hero_exit = getattr(war, "hero_exit", None)
        if hero_exit and hero_exit[0] == tick:
            self._protect(tick, FPS//2, FPS)
        truce = getattr(war, "truce", None)
        if truce and tick in (truce.tick, war.truce_ended):
            self._protect(tick, FPS//2, 2*FPS)
        collapse = getattr(war, "cave_in", None)
        if collapse:
            if tick == collapse.warned_at or tick == collapse.fell_at:
                self._protect(tick, FPS//2, 5*FPS//2)
        births = getattr(war, "births", ())
        if births and tick == births[0][0]:
            self._protect(tick, FPS, FPS)
        if any(fort.owner is not None and fort.hold - FPS//2 <= fort.siege.ticks
               for fort in war.forts):
            self._protect(tick, FPS//3, FPS//3)
        if war.tunnel:
            if tick == war.tunnel.warned_at:
                self._protect(tick, FPS//2, FPS//4)
            if war.tunnel.opened_at is None:
                self.protected.add(tick)
            elif tick == war.tunnel.opened_at:
                self._protect(tick, FPS//2, DUST_TICKS + FPS//2)


def playback_ticks(total_frames, finish_tick, protected):
    """One-based source ticks for each rendered frame; combat stays 1×."""
    frames = []
    def active(tick):
        return tick <= 2*FPS or tick >= finish_tick-2*FPS or tick in protected

    for is_active, seq in groupby(range(1, total_frames+1), active):
        region = list(seq)
        if is_active or len(region) < MIN_FAST_GAP:
            frames.extend(region)
        else:
            frames.extend(region[::2])
            if frames[-1] != region[-1]:
                frames.append(region[-1])
    # Keep the original synth score and reveal on exact frame boundaries.
    frames.extend([total_frames] * (-len(frames) % FPS))
    return frames
