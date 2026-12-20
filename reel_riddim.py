"""Original, sample-free riddim battle cue for Ore Siege."""

from math import ceil, tau

import numpy as np


_BPM = 144
# F1 is the hook; the lower E and upper Ab are answers, not a busy arp.
_PITCH = (29, 28, 32)
# (beat, length, note index, bass voice). Keep a recurring space in each bar.
_CALL = ((0., .76, 0, 0), (1., .47, 0, 0), (1.64, .22, 0, 1),
         (2.42, .48, 0, 1), (3.19, .60, 0, 0))
_ANSWER = ((0., .76, 0, 0), (1., .43, 0, 0), (1.65, .19, 0, 1),
           (2.45, .50, 1, 1), (3.18, .36, 2, 1), (3.68, .25, 0, 0))
_FILL = ((0., .76, 0, 0), (1., .47, 0, 0), (1.64, .22, 0, 1),
         (2.52, .28, 1, 1), (3., .27, 0, 0), (3.48, .38, 0, 1))


def _kick(t):
    phase = tau*(49*t + 98*.018*(1-np.exp(-t/.018)))
    return (np.tanh(1.5*np.sin(phase))*np.exp(-t/.061)
            + .19*np.sin(tau*2120*t)*np.exp(-t/.0048))


def _clap(t, rng):
    noise = rng.uniform(-1., 1., len(t))
    edge = noise-.71*np.r_[0., noise[:-1]]
    env = .60*np.exp(-t/.037)
    for offset in (0., .011, .026):
        env += .33*(t >= offset)*np.exp(-np.maximum(t-offset, 0.)/.009)
    return edge*env+.24*np.sin(tau*176*t)*np.exp(-t/.036)


def _hat(t, rng, opened=False):
    noise = rng.uniform(-1., 1., len(t))
    return (.55*np.r_[0., np.diff(noise)]+.12*np.sin(tau*6729*t))*np.exp(
        -t/(.045 if opened else .012))


def _bass(t, hz, voice, beat, rate):
    # A clean low fundamental underneath a modulated odd-harmonic wavetable.
    # Slow movement through two formants leaves the mid-bass audible on phones.
    u = t/beat
    p = tau*hz*t
    wob = .5+.5*np.sin(tau*(1.15*u+.5) if voice == 0 else tau*(1.75*u+.84))
    f1 = 270+390*wob if voice == 0 else 450+510*wob
    f2 = 1100+580*(1-wob) if voice == 0 else 980+740*wob
    sweep = .23*np.sin(2*p+.4)*np.exp(-t/.22)
    mid = np.zeros_like(t)
    for h in range(3, min(39, int(.42*rate/hz))+1):
        f = hz*h
        formants = (np.exp(-.5*((f-f1)/190)**2)
                    + .32*np.exp(-.5*((f-f2)/330)**2))
        weight = (1. if h%2 else .31)*formants/(h**.53)
        mid += weight*np.sin(h*(p+sweep)+.09*h*(h%5))
    mid = np.tanh(mid*(2.25 if voice == 0 else 3.0))
    pulse = .86+.14*wob
    return .54*np.sin(p) + .59*mid*pulse


def riddim_battle(bus, rate, intro, finish):
    """Mix the 144-BPM riddim bed only in the requested battle interval."""
    start, stop = round(intro*rate), min(len(bus), round(finish*rate))
    count = stop-start
    if count <= 0:
        return
    beat = 60/_BPM
    drums, low = (np.zeros(count, dtype=np.float32) for _ in range(2))
    rng = np.random.default_rng(29166)
    sidechain = np.ones(count, dtype=np.float32)

    def place(lane, at, length, gain, play, attack=.003, release=.033):
        pos = round(at*rate)
        size = min(round(length*rate), count-pos)
        if size < 2:
            return
        t = np.arange(size, dtype=np.float32)/rate
        env = np.minimum(t/attack, 1.)*np.minimum((size/rate-t)/release, 1.)
        lane[pos:pos+size] += gain*env*play(t)

    def kick(at, gain):
        place(drums, at, .21, gain, _kick, .0015)
        pos = round(at*rate)
        window = sidechain[pos:pos+round(.18*rate)]
        t = np.arange(len(window), dtype=np.float32)/rate
        np.minimum(window, 1-.80*np.exp(-t/.044), out=window)

    def clap(at, gain, length=.15):
        place(drums, at, length, gain, lambda t:_clap(t,rng), .0012, .025)

    def bass(at, span, note, voice, gain):
        hz = 440*2**((_PITCH[note]-69)/12)
        place(low, at, beat*span, gain, lambda t:_bass(t,hz,voice,beat,rate),
              .005, .036)

    # The teaser gives the snare and filter room before the first downbeat.
    kick(0., .24)
    for q,gain in ((0.,.132),(1.58,.135),(2.64,.15),(4.,.17),(5.,.19),(6.,.19)):
        bass(q*beat, .27 if q>=5 else .44, 0, int(q>=5), gain)
    for q,gain in ((2.,.15),(4.5,.10),(5.5,.12),(6.28,.15),(6.60,.18),(6.85,.20)):
        # Last clap tail ends before the silent final beat of the build.
        clap(q*beat,gain,min(.14,(7.-q)*beat))
    for bar in range(2, ceil(count/rate/(4*beat))):
        at = bar*4*beat
        phase = (bar-2)%16
        spare = phase in (6, 13)
        for q in ((0.,2.) if spare else (0.,1.,2.,3.)):
            kick(at+q*beat, .31 if q in (0.,2.) else .249)
        for q in (.5, 2.0, 2.5):
            clap(at+q*beat, .174 if q == 2.0 else .086)
        if not spare:
            for i,q in enumerate((.72, 1.48, 2.74, 3.50, 3.79)):
                place(drums, at+q*beat, .13 if i == 3 else .066,
                      .094 if i == 3 else .060, lambda t:_hat(t,rng,i==3), .0012)
        pattern = (_CALL[:2] if spare else _FILL if phase in (3,7,11,15)
                   else _ANSWER if phase%2 else _CALL)
        for q,span,note,voice in pattern:
            bass(at+q*beat,span,note,voice,.38 if q == 0. else .327)

    mix = .54*np.tanh((drums+low*sidechain)/.54)
    tail = min(count, round(.060*rate))
    if tail:
        mix[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[start:stop] += mix
