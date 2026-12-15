"""One authored edit beat per reel, independent of the simulation clock."""
from collections import Counter
from dataclasses import dataclass
import wave

import numpy as np

from reel_timing import FPS, INTRO

SECONDS = 4
FRAMES = SECONDS * FPS


@dataclass(frozen=True)
class Cutscene:
    kind: str
    frame: int          # Zero-based on the *uncut* video timeline.
    team: int | None
    home_team: int | None


def first_playback_frames(playback):
    """Map source ticks to their first one-based frame in the battle edit."""
    if playback is None:
        return None
    retime = {}
    for i, tick in enumerate(playback, 1):
        retime.setdefault(tick, i)
    return retime


def choose_cutscene(traps, closeups, retime, *, hero_arrival=None, collapse=None):
    """One slot: an eligible cave-in preview, Hero preview, or Trapped Nest."""
    def schedule(kind, tick, team, home_team):
        frame = tick if retime is None else retime.get(tick)
        if frame is None or frame < 2:
            return None
        return Cutscene(kind, INTRO * FPS + frame - 1, team, home_team)

    if collapse is not None and collapse.fell_at is not None and any(
            shot.kind == "cave-in" and shot.payoff == collapse.fell_at for shot in closeups):
        teams = Counter(team for _, _, team, _ in collapse.losses).most_common(2)
        first = teams[0][0] if teams else None
        second = teams[1][0] if len(teams) > 1 else first
        cave = schedule("cave-in", collapse.fell_at, first, second)
        if cave is not None:
            return cave

    if hero_arrival is not None:
        tick, owner, attacker = hero_arrival
        if any(shot.kind == "hero-rises" and shot.beat == tick for shot in closeups):
            hero = schedule("hero-rises", tick, attacker, owner)
            if hero is not None:
                return hero

    shot = next((s for s in closeups if s.kind == "trapped-nest"), None)
    if shot is None:
        return None
    event = next((t for t in traps if t.tick == shot.payoff), None)
    return None if event is None else schedule(
        "trapped-nest", event.tick, event.attacker, event.defender
    )


def insert_soundtrack(path, cutscene):
    """Splice in an original stinger; preserve every sample of the battle bus."""
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        original = source.readframes(params.nframes)
    assert params.nchannels == 1 and params.sampwidth == 2
    rate = params.framerate
    at = cutscene.frame * rate // FPS * 2
    mix = np.zeros(SECONDS * rate, dtype=np.float32)

    def tone(start, hz, length, amp, *, sweep=0., grit=0.):
        i = round(start * rate)
        n = min(len(mix)-i, round(length*rate))
        t = np.arange(n, dtype=np.float32) / rate
        phase = (hz*t + .5*sweep*t*t) * (2*np.pi)
        env = np.minimum(t/.025, 1) * np.exp(-4*t/length)
        mix[i:i+n] += amp * env * (np.sin(phase) + grit*np.sin(2.9*phase))

    if cutscene.kind == "hero-rises":
        # Approaching feet lead into the rumble before the Hero clears the rock.
        for t in (.17, .37, .55, .76, .94):
            tone(t, 177, .135, .076, sweep=-690, grit=.46)
        tone(.87, 44, 2.74, .12, sweep=5, grit=.22)
        for t, hz in ((1.90, 93), (2.52, 84), (3.16, 79)):
            tone(t, hz, .40, .27, sweep=-113, grit=.61)
            tone(t+.018, 354, .145, .10, sweep=-996, grit=.63)
        # One dry chitin snap, clear of the in-match spawn chime.
        tone(3.57, 930, .092, .14, sweep=-4800, grit=.73)
        tone(3.58, 238, .10, .085, sweep=-1030, grit=.31)
    elif cutscene.kind == "cave-in":
        # High stone ticks give way to a low strain; the actual boom still
        # belongs to the unmodified in-match collapse cue.
        def bed(start, stop, hz, amp):
            a, b = round(start*rate), round(stop*rate)
            t = np.arange(b-a, dtype=np.float32)/rate
            envelope = np.minimum(t/.24, 1) * np.minimum((stop-start-t)/.14, 1)
            mix[a:b] += amp * envelope * (np.sin(2*np.pi*(hz*t+1.1*t*t))
                                         + .22*np.sin(t*373+.4*np.sin(t*13)))
        bed(.62, 3.85, 36, .15)
        for t, hz, amp in ((.97, 390, .11), (1.49, 325, .15), (2.12, 485, .18),
                           (2.35, 290, .15), (2.73, 235, .22), (3.14, 187, .25),
                           (3.48, 100, .21), (3.65, 136, .21)):
            tone(t, hz, .17, amp, sweep=-3*hz, grit=.78)
    else:
        # Soft footfalls and air, a stone tick, then an unreal mineral resonance.
        tone(0, 48, 1.7, .12, sweep=-7, grit=.18)
        for t in (.28, .57, .89, 1.28):
            tone(t, 190, .20, .12, sweep=-610, grit=.65)
        tone(2.15, 450, .24, .24, sweep=-1300, grit=.8)
        tone(2.19, 80, .46, .16, sweep=-56, grit=.3)
        tone(2.68, 117, 1.15, .16, sweep=240, grit=.3)
        tone(2.84, 221, .97, .11, sweep=375, grit=.25)
        tone(3.24, 560, .49, .15, sweep=510, grit=.24)
    # Leave a beat of quiet before the unchanged in-match impact sound.
    mix[-round(.14*rate):] = 0
    payload = (np.clip(mix, -1., 1.) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as sink:
        sink.setparams(params)
        sink.writeframes(original[:at] + payload + original[at:])
