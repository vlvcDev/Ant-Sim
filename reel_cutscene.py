"""One authored edit beat per reel, independent of the simulation clock."""
from collections import Counter
from dataclasses import dataclass
from random import Random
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


@dataclass(frozen=True)
class StandBeat:
    tick: int
    defender: int
    attacker: int
    defenders: int
    main_fort: bool
    center: tuple[float,float]


def first_playback_frames(playback):
    """Map source ticks to their first one-based frame in the battle edit."""
    if playback is None:
        return None
    retime = {}
    for i, tick in enumerate(playback, 1):
        retime.setdefault(tick, i)
    return retime


def choose_cutscene(traps, closeups, retime, *, hero_arrival=None, collapse=None,
                    flood=None, stands=(), preferred=None, seed=0):
    """Choose one seeded cutaway among the event types with a camera close-up."""
    def schedule(kind, tick, team, home_team):
        frame = tick if retime is None else retime.get(tick)
        if frame is None or frame < 2:
            return None
        return Cutscene(kind, INTRO * FPS + frame - 1, team, home_team)

    eligible = []
    if flood is not None and flood.burst_at is not None and any(
            shot.kind == "flash-flood" and shot.payoff == flood.burst_at for shot in closeups):
        teams = Counter(team for team, _ in flood.crossed.values()).most_common(2)
        first = teams[0][0] if teams else None
        second = teams[1][0] if len(teams) > 1 else first
        wave = schedule("flash-flood", flood.burst_at, first, second)
        if wave is not None:
            eligible.append(wave)

    if collapse is not None and collapse.fell_at is not None and any(
            shot.kind == "cave-in" and shot.payoff == collapse.fell_at for shot in closeups):
        teams = Counter(team for _, _, team, _ in collapse.losses).most_common(2)
        first = teams[0][0] if teams else None
        second = teams[1][0] if len(teams) > 1 else first
        cave = schedule("cave-in", collapse.fell_at, first, second)
        if cave is not None:
            eligible.append(cave)

    if hero_arrival is not None:
        tick, owner, attacker = hero_arrival
        if any(shot.kind == "hero-rises" and shot.beat == tick for shot in closeups):
            hero = schedule("hero-rises", tick, attacker, owner)
            if hero is not None:
                eligible.append(hero)

    for stand in stands:
        if any(s.kind == "last-stand" and s.center == stand.center
               and s.beat == stand.tick and s.payoff == stand.tick
               for s in closeups):
            cut = schedule("last-stand", stand.tick, stand.attacker, stand.defender)
            if cut is not None:
                eligible.append(cut)

    shot = next((s for s in closeups if s.kind == "trapped-nest"), None)
    if shot is not None:
        event = next((t for t in traps if t.tick == shot.payoff), None)
        if event is not None:
            trapped = schedule("trapped-nest", event.tick, event.attacker, event.defender)
            if trapped is not None:
                eligible.append(trapped)
    # One ticket per type: multiple Last Stands must not increase its odds.
    # Keep the first valid shot for that type and sort by type for stable draws.
    by_kind = {}
    for cut in eligible:
        by_kind.setdefault(cut.kind, cut)
    if preferred in by_kind:
        return by_kind[preferred]
    if not by_kind:
        return None
    rng = Random(f"ore-siege/cutaway-choice/v1/{seed}")
    return by_kind[rng.choice(sorted(by_kind))]


class CutawayEvents:
    """Share the same source events and cutaway selection with the seed scout."""

    def __init__(self,enabled=True):
        self.traps = [] if enabled else None
        self.heroes = [] if enabled else None
        self.caves = [] if enabled else None
        self.floods = [] if enabled else None
        self.stands = [] if enabled else None

    def preplay(self):
        return dict(cutscene_events=self.traps, hero_cutscene_events=self.heroes,
                    cave_cutscene_events=self.caves, flood_cutscene_events=self.floods,
                    stand_cutscene_events=self.stands)

    def select(self, closeups, retime, *, preferred=None, seed=0):
        if self.traps is None:
            return None
        return choose_cutscene(self.traps,closeups,retime,
                               hero_arrival=next(iter(self.heroes),None),
                               collapse=next(iter(self.caves),None),
                               flood=next(iter(self.floods),None),
                               stands=self.stands,preferred=preferred,seed=seed)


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
    elif cutscene.kind == "flash-flood":
        # Seeded filtered noise, not a pitched alarm or a borrowed sample.
        # The rising wash yields to the original in-match splash.
        rng = np.random.default_rng(884)
        t = np.arange(len(mix), dtype=np.float32)/rate
        source = rng.normal(0, 1, len(mix)).astype(np.float32)
        wash = np.convolve(source, np.ones(25, dtype=np.float32)/25, mode="same")
        swell = np.clip((t-.15)/3.52, 0, 1)**2.1 * np.clip((3.86-t)/.14, 0, 1)
        mix += .7*wash*swell + .12*np.sin(2*np.pi*(37*t+3.6*t*t))*swell
        for beat, hz, volume in ((.42, 690, .075), (1.05, 570, .09), (1.66, 490, .10),
                                 (2.30, 325, .13), (2.83, 266, .16), (3.13, 214, .15)):
            tone(beat, hz, .24, volume, sweep=-2.7*hz, grit=.51)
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
    elif cutscene.kind == "last-stand":
        # Two heavy slabs grind across the floor, then settle with a clack.
        # No charge-up sound; the existing shockwave cue owns the cut.
        for t,hz in ((.16,136),(.30,197),(.51,145),(.64,186),(.72,173),
                     (.91,154),(1.08,161),(1.19,192),(1.42,139),(1.65,157),(1.78,139)):
            tone(t,hz,.13,.13,sweep=-2.4*hz,grit=.52)
        for t,hz in ((1.04,171),(1.34,152),(1.58,126),(1.85,141)):
            tone(t,hz,.35,.12,sweep=-91,grit=.91)
        for t,hz in ((2.08,101),(2.22,89)):
            tone(t,hz,.24,.39,sweep=-3.1*hz,grit=.68)
            tone(t+.008,427,.095,.16,sweep=-1500,grit=.63)
        for t,hz in ((3.26,148),(3.42,104),(3.63,132)):
            tone(t,hz,.14,.24,sweep=-2.8*hz,grit=.70)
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
