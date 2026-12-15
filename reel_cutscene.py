"""One authored edit beat per reel, independent of the simulation clock."""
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
    team: int
    home_team: int


def first_playback_frames(playback):
    """Map source ticks to their first one-based frame in the battle edit."""
    if playback is None:
        return None
    retime = {}
    for i, tick in enumerate(playback, 1):
        retime.setdefault(tick, i)
    return retime


def choose_cutscene(traps, closeups, retime, *, hero_arrival=None):
    """At most one cutaway; prefer a requested Hero preview over the trap."""
    def schedule(kind, tick, team, home_team):
        frame = tick if retime is None else retime.get(tick)
        if frame is None or frame < 2:
            return None
        return Cutscene(kind, INTRO * FPS + frame - 1, team, home_team)

    if hero_arrival is not None:
        tick, owner, *_ = hero_arrival
        if any(shot.kind == "hero-rises" and shot.beat == tick for shot in closeups):
            hero = schedule("hero-rises", tick, owner, owner)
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
        # Retreating feet taper to silence; the real reveal cue stays on the match.
        tone(.04, 43, 1.18, .10, sweep=-9, grit=.16)
        for t in (.23, .47, .65, .90, 1.14):
            tone(t, 225, .13, .085, sweep=-900, grit=.48)
        tone(2.68, 82, .43, .26, sweep=-125, grit=.46)
        tone(2.70, 330, .16, .12, sweep=-740, grit=.32)
        tone(3.14, 460, .37, .08, sweep=-20, grit=.20)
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
