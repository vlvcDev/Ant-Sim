"""Two original, sample-free electro arrangements for the Ore Siege battle bed."""

from math import ceil, tau
from random import Random

import numpy as np


ELECTRO_TRACKS = ("overclock", "neon-rush")
MUSIC_CHOICES = ("auto", *ELECTRO_TRACKS, "march")
_BPM = {"overclock": 136, "neon-rush": 148}


def choose_music(seed, choice="auto"):
    if choice == "auto":
        return Random(f"ore-siege/music/v1/{seed}").choice(ELECTRO_TRACKS)
    if choice not in MUSIC_CHOICES:
        raise ValueError(f"Unknown Ore Siege soundtrack: {choice!r}")
    return choice


def _hz(note):
    return 440*2**((note-69)/12)


def _kick(t):
    phase = tau*(52*t + 92*.024*(1-np.exp(-t/.024)))
    body = np.tanh(1.65*np.sin(phase)) * np.exp(-t/.074)
    click = .26*np.sin(tau*2160*t)*np.exp(-t/.005)
    return body + click


def _clap(t, noise):
    short = .6*noise + .31*np.r_[0., np.diff(noise)]
    bursts = np.exp(-t/.009)
    for delay in (.012,.024):
        bursts += np.where(t>=delay,np.exp(-np.maximum(t-delay,0)/.010),0)
    return short*(.58*bursts+.24*np.exp(-t/.055)) + .20*np.sin(tau*184*t)*np.exp(-t/.035)


def _hat(t, noise, opened):
    bright = .59*np.r_[0.,np.diff(noise)] + .13*np.sin(tau*7037*t)
    return bright*np.exp(-t/(.043 if opened else .009))


def _bass(t, note, bite):
    p = tau*_hz(note)*t
    mid = np.sin(2*p+.72*np.sin(p)) + .5*np.sin(3*p) + .27*np.sin(5*p)*np.exp(-t/.095)
    shape = .62*np.sin(p) + (.44 if bite else .31)*np.tanh(1.8*mid)
    return shape*(.68+.32*np.exp(-t/.10))


def _lead(t, note, bite):
    p = tau*_hz(note)*t
    if bite:
        # FM chip stabs, with a short brightness decay.
        return .80*np.sin(p+.92*np.exp(-t/.085)*np.sin(2*p)) + .20*np.sin(2.006*p)
    # Detuned, band-limited saw partials. No alias-heavy discontinuities.
    signal = np.zeros_like(t)
    for h in range(1,10):
        signal += ((-1)**(h+1)/h)*np.sin(h*p)*np.exp(-(h-1)*t/.34)
    return .62*signal + .28*np.sin(1.005*p+.18*np.sin(t*21))+.18*np.sin(.994*p)


def electro_battle(bus, rate, intro, finish, track):
    """Write a beat-synced battle cue without touching intro, victory, or FX."""
    bite = track == "overclock"
    beat = 60/_BPM[track]
    duration = max(0.,finish-intro)
    if duration == 0:
        return
    count = round(finish*rate)-round(intro*rate)
    kit, synths = (np.zeros(count,dtype=np.float32) for _ in range(2))
    rng = np.random.default_rng(221 if bite else 818)
    noise = rng.uniform(-1.,1.,round(.25*rate)).astype(np.float32)

    def place(lane, at, length, gain, voice, *, a=.004, r=.024):
        start = round(at*rate)
        size = min(round(length*rate),len(lane)-start)
        if size <= 0:
            return
        t = np.arange(size,dtype=np.float32)/rate
        env = np.minimum(t/a,1.)*np.minimum((size/rate-t)/r,1.)
        lane[start:start+size] += gain*env*voice(t)

    kicks = []
    roots = (41,41,44,46,41,41,48,43) if bite else (42,38,45,40)
    hooks = (
        ((0,72),(3,77),(6,75),(9,72),(11,68),(14,70)),
        ((0,72),(3,77),(6,80),(8,79),(11,75),(14,77)),
        ((0,75),(3,80),(6,84),(9,82),(12,80)),
        ((0,77),(4,82),(7,80),(10,77),(13,75),(15,73)),
    ) if bite else (
        ((0,78),(2,85),(3,83),(6,81),(8,78),(11,76),(14,78)),
        ((0,76),(3,81),(6,78),(8,76),(10,74),(12,76),(14,81)),
        ((0,81),(2,88),(4,85),(7,83),(8,81),(10,76),(14,81)),
        ((0,80),(2,83),(4,88),(6,85),(8,83),(11,80),(14,76)),
    )
    for bar in range(ceil(duration/(4*beat))):
        at = bar*4*beat
        section = bar%16
        lift = 8<=section<12
        breakdown = section == 12
        turn = section in (7,15)
        root = roots[bar%len(roots)]
        for q in ((0,2) if breakdown else (0,1,2,3)):
            k = at+q*beat
            kicks.append(k)
            place(kit,k,.24,.30,_kick,a=.0015)
        if turn:
            place(kit,at+3.625*beat,.145,.17,_kick,a=.0015)
            kicks.append(at+3.625*beat)
        for q in (1,3):
            place(kit,at+q*beat,.20,.15,lambda t: _clap(t,noise[:len(t)]),a=.001)
        for j in (2,4,6,10,12,14,15):
            if breakdown and j not in (6,14):
                continue
            opened = j in (2,6,10,14) and not breakdown
            place(kit,at+(j+.07*(j%2))*beat/4,.14 if opened else .044,
                  .089 if opened else .048,lambda t: _hat(t,noise[:len(t)],opened),a=.001)
        if turn:
            for q in (3.25,3.50,3.75,3.875):
                place(kit,at+q*beat,.07,.11,lambda t: _clap(t,noise[:len(t)]),a=.001)
        if breakdown:
            bass = ((2,0),(10,0))
        elif bite:
            bass = ((0,0),(3,0),(5,12),(6,0),(8,0),(10,7),(13,0),(15,12))
        else:
            bass = ((2,0),(6,0),(10,0),(14,12 if turn else 0))
        for j,interval in bass:
            length = beat*(.30 if bite else .43)
            place(synths,at+j*beat/4,length,.228,
                  lambda t: _bass(t,root+interval,bite),a=.007,r=.035)
        # A/B hook, then an octave lift and a stripped-down restart, not a single loop.
        notes = hooks[bar%4]
        if breakdown:
            notes = notes[:2]
        elif 4<=section<8:
            notes = tuple((j,n) for j,n in notes if j not in (2,3,8,9,10,11))
        for j,n in notes:
            start = at+j*beat/4
            length = beat*(.27 if bite else .43)
            place(synths,start,length,.112 if bite else .098,lambda t: _lead(t,n,bite))
            if lift and n<84:
                place(synths,start,length,.042,lambda t: _lead(t,n+12,bite))
            place(synths,start+.75*beat,length,.028,lambda t: _lead(t,n,bite))
        if not bite and not breakdown:
            third = 3 if root in (42,40) else 4
            for interval in (12,12+third,19):
                for q in (.5,2.5):
                    place(synths,at+q*beat,beat*.78,.040,
                          lambda t: _lead(t,root+interval,False),a=.026,r=.09)
    # Kick ducks only the synths; transient cues duck the complete score later.
    duck = np.ones(count,dtype=np.float32)
    for at in kicks:
        k = round(at*rate)
        n = len(duck[k:k+round(.19*rate)])
        recovery = 1-.71*np.exp(-np.arange(n,dtype=np.float32)/(rate*.063))
        np.minimum(duck[k:k+n],recovery,out=duck[k:k+n])
    mix = .51*np.tanh((kit+synths*duck)/.51)
    tail = min(len(mix),round(.065*rate))
    if tail:
        mix[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[round(intro*rate):round(finish*rate)] += mix
