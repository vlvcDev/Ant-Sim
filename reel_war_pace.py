"""Playback-only acceleration for low-action stretches of Ant War."""

from itertools import groupby
from math import ceil

from reel_event_camera import RAMP_IN, RAMP_OUT, smoothstep
from reel_timing import FPS, MIN_DURATION, match_seconds
from reel_war import OVERTIME_TICK
from reel_war_tunnel import DUST_TICKS

MIN_FAST_GAP = FPS
FAST_RAMP = FPS
SLOW_RAMP = FPS//4
SLOW_LENGTH = 7*FPS//5
SLOW_MIN = .62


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


def closeup_slow_windows(shots, collapse, finish_tick):
    """Just the payoff of each chosen close-up, before its camera pulls back."""
    windows = []
    for shot in shots:
        if shot.payoff is not None:
            # Last Stand's push is instantaneous: keep only a short beat around it.
            span = FPS if shot.kind == "last-stand" else SLOW_LENGTH
            start = max(shot.tick, shot.payoff-SLOW_RAMP)
            stop = min(shot.tick+shot.duration-RAMP_OUT, start+span)
        elif shot.kind == "cave-in":
            if collapse is None or collapse.fell_at is None:
                continue
            start = max(shot.tick, collapse.fell_at-SLOW_RAMP)
            stop = min(shot.tick+shot.duration-FPS//2, start+SLOW_LENGTH)
        else:
            start = shot.tick+RAMP_IN
            stop = min(shot.tick+shot.duration-RAMP_OUT, start+SLOW_LENGTH)
        stop = min(stop, finish_tick-FPS)
        if stop-start > 2*SLOW_RAMP:
            windows.append((start, stop))
    return tuple(windows)


def playback_ticks(total_frames, finish_tick, protected, *, slow_windows=(), rates=None, pad_to_second=True):
    """Map output frames to source ticks. Ease only the presentation, never the sim."""
    frames = []
    slow = {}
    for start, stop in slow_windows:
        for tick in range(max(1, start), min(stop, total_frames+1)):
            edge = min(tick-start, stop-1-tick)
            slow[tick] = 1-(1-SLOW_MIN)*smoothstep(min(1., edge/SLOW_RAMP))

    def keep(tick):
        return tick <= 2*FPS or tick >= finish_tick-2*FPS or tick in protected or tick in slow

    def append(tick, rate):
        frames.append(tick)
        if rates is not None:
            rates.append(rate)

    for keep_every_tick, seq in groupby(range(1, total_frames+1), keep):
        region = list(seq)
        if keep_every_tick or len(region) < MIN_FAST_GAP:
            credit = 0.
            for tick in region:
                rate = slow.get(tick, 1.)
                append(tick, rate)
                if tick not in slow:
                    credit = 0.
                    continue
                # Preserve every source tick, but repeat selected pictures in slow-mo.
                credit += 1/rate-1
                if credit >= 1:
                    append(tick, rate)
                    credit -= 1
        else:
            tick, end = region[0], region[-1]
            credit = 0.
            while tick <= end:
                edge = min(tick-region[0], end-tick)
                rate = 1+smoothstep(min(1., edge/FAST_RAMP))
                append(tick, rate)
                # Spread out the two-tick steps at fractional speeds instead
                # of jumping straight from taking every frame to every other.
                credit += rate-1
                step = 1+int(credit >= 1)
                credit -= step-1
                tick += min(step, max(1, end-tick))
    # Keep the original synth score and reveal on exact frame boundaries.
    if pad_to_second:
        for _ in range(-len(frames) % FPS):
            append(total_frames, 1.)
    return frames
