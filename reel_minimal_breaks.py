"""Three original minimal breakbeat scores, no lead or bass instruments."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from reel_dnb import _kick, _snare, _hat, _chord, _env

MINIMAL_TRACKS = ("fault-step", "glass-circuit", "redline")


@dataclass(frozen=True)
class Arrangement:
    bpm: int
    chords: tuple
    kicks: tuple
    snares: tuple
    hats: tuple
    swing: float
    tuning: float
    chord_gain: float
    seed: int


# Slots are sixteenths, with gain. Alternate the two principal bars to
# make a recognizable groove rather than a random sequence of hits.
_ARRANGEMENTS = {
    # Dry, steady two-step with a staggered kick pickup. D minor.
    "fault-step": Arrangement(
        172, ((62,65,69), (58,62,65), (60,64,67), (57,61,64)),
        (((0,1.),(7,.64),(10,.94)), ((0,1.),(6,.68),(10,.94),(14,.51))),
        (((4,1.),(12,1.)), ((4,1.),(12,1.),(15,.25))),
        ((0,.56),(2,.91),(4,.45),(6,.80),(8,.57),(10,.97),(12,.42),(14,.95)),
        .035, .97, .050, 1721),
    # Loose, shuffled broken beat with ghost snares and warm suspended chords.
    "glass-circuit": Arrangement(
        162, ((60,65,68,72),(58,61,65,68),(61,65,68,72),(60,64,67,70)),
        (((0,1.),(6,.80),(9,.87),(14,.53)), ((0,1.),(3,.55),(8,.9),(13,.73))),
        (((4,1.),(7,.24),(11,.41),(12,1.)),
         ((4,1.),(6,.22),(11,1.),(14,.73),(15,.20))),
        ((0,.60),(2,.95),(3,.34),(4,.44),(6,.86),(7,.28),
         (8,.60),(10,.90),(11,.28),(12,.46),(14,.92),(15,.32)),
        .18, 1.06, .051, 1622),
    # Fast dry double-kick accents and an occasional snare turnaround. E minor.
    "redline": Arrangement(
        182, ((59,64,67),(59,62,66),(60,64,67),(59,63,66)),
        (((0,1.),(2,.62),(8,.88),(10,.91)), ((0,1.),(7,.60),(10,.98),(11,.55))),
        (((4,1.),(12,1.)), ((4,1.),(12,1.),(14,.40),(15,.31))),
        ((0,.65),(2,.88),(4,.42),(6,.92),(7,.40),(8,.65),(10,.92),
         (12,.43),(14,.90),(15,.41)),
        .015, 1.12, .043, 1823),
}


def minimal_break_battle(bus, rate, intro, finish, track):
    """Write only the selected battle interval; leave the opener/finale untouched."""
    p = _ARRANGEMENTS[track]
    start, stop = max(0, round(intro*rate)), min(len(bus),round(finish*rate))
    count = stop-start
    if count < 2:
        return
    step = 60/p.bpm/4
    bar_len = 16*step
    kit = np.zeros(count,np.float32)
    chords = np.zeros_like(kit)
    duck = np.ones_like(kit)

    @lru_cache(maxsize=24)
    def sample(kind, variant):
        length = {"kick":.155,"snare":.20,"hat":.066,"open":.145,
                  "crash":.34,"riser":bar_len*.47}[kind]
        n = max(2,round(length*rate))
        t = np.arange(n,dtype=np.float32)/rate
        rng = np.random.default_rng(p.seed+41*variant+
                                    ("kick","snare","hat","open","crash","riser").index(kind))
        raw = rng.standard_normal(n,dtype=np.float32)
        def smoothed(hz):
            width = min(n,max(2,round(rate/hz)))
            return np.convolve(raw,np.ones(width,np.float32)/width,"same")
        smooth = smoothed(2600)
        mids, highs = smooth-smoothed(730),raw-smooth
        if kind=="kick":
            y = _kick(t*p.tuning)
        elif kind=="snare":
            y = _snare(t*p.tuning,raw,mids,highs)
        elif kind in ("hat","open"):
            y = _hat(t*p.tuning,highs,kind=="open")
        elif kind=="riser":
            y = np.tanh(highs)*(t/length)**2
        else:
            y = (.66*np.tanh(highs)+.33*np.tanh(mids))*np.exp(-t/.15)
        return (y*_env(t,n/rate,.0016,.012)).astype(np.float32)

    @lru_cache(maxsize=48)
    def pad(pitch):
        n = max(2,round(14.8*step*rate))
        t = np.arange(n,dtype=np.float32)/rate
        return (_chord(t,pitch)*_env(t,n/rate,.06,.16)).astype(np.float32)

    def add(lane, at, wave, gain, gate):
        pos = round(at*rate)
        n = min(count-pos,len(wave))
        if gate is not None:
            n = min(n,round((gate-at)*rate))
        if n<=0:
            return
        data = wave[:n]
        if n<len(wave) and gate is not None:
            data = data.copy()
            tail = min(n,max(2,round(.012*rate)))
            data[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
        lane[pos:pos+n] += gain*data

    def hit(kind,at,gain,gate,variant=0):
        add(kit,at,sample(kind,variant),gain,gate)
        if kind in ("kick","snare"):
            pos = round(at*rate)
            n = min(count-pos,max(2,round(.085*rate)))
            if n>0:
                t = np.arange(n,dtype=np.float32)/rate
                curve=1.-(.78 if kind=="kick" else .30)*np.exp(-t/.027)
                duck[pos:pos+n] = np.minimum(duck[pos:pos+n],curve)

    for bar in range(ceil(count/rate/bar_len)):
        at = bar*bar_len
        tease = bar<2
        phrase = bar if tease else (bar-2)%12
        gate = at+12*step if bar==1 else at+14*step if not tease and phrase==7 else None
        def when(slot):
            return at+(slot+(p.swing if int(slot)%2 else 0))*step
        kick_pattern = ((0,1.),) if tease else p.kicks[phrase%2]
        snare_pattern = ((4,1.),) if tease else p.snares[phrase%2]
        for slot,gain in kick_pattern:
            hit("kick",when(slot),gain*(.33 if tease else .49),gate)
        for slot,gain in snare_pattern:
            hit("snare",when(slot),gain*(.31 if tease else .45),gate,bar%3)
        for slot,gain in p.hats:
            if tease and slot not in (2,6,10):
                continue
            kind = "open" if slot in (2,14) else "hat"
            hit(kind,when(slot),gain*(.067 if tease else .105),gate,(bar+slot)%3)
        if bar==1:
            for slot,gain in ((8,.23),(10,.17),(11,.13)):
                hit("snare",when(slot),gain,gate,slot%3)
            hit("riser",when(4),.105,gate)
        elif not tease and phrase in (3,11):
            hit("snare",when(15),.125,gate,2)
        if not tease and phrase in (0,8):
            hit("crash",at,.16,gate)
        # One quiet, sustained chord per bar; no arpeggio, bass or lead.
        for pitch in p.chords[phrase%4]:
            add(chords,at,pad(pitch),p.chord_gain*(1.35 if tease else 1.),gate)

    out=.58*np.tanh((kit+chords*(.83+.17*duck))/.66)
    tail=min(count,max(2,round(.065*rate)))
    out[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[start:stop] += out
