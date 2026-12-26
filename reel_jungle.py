"""Canopy Rush: original 168 BPM atmospheric jungle, entirely synthesized."""

from functools import lru_cache
from math import ceil, tau
import numpy as np


_BPM = 168
_STEP = 60 / _BPM / 4
_BAR = 16 * _STEP

# A Dorian: the F-sharp in D9 adds lift without changing the minor centre.
# Upper chord voicings keep the bass register clear.
_CHORDS = (
    (33, (55, 59, 60, 64)),  # Am9
    (38, (54, 60, 64, 69)),  # D9
    (31, (54, 59, 62, 67)),  # Gmaj7
    (40, (55, 59, 62, 64)),  # Em7
)
_HOOK = (
    ((2, 76, 3), (6, 72, 2), (9, 76, 2), (13, 79, 2)),
    ((2, 76, 3), (6, 72, 2), (9, 78, 2), (13, 81, 2)),
    ((2, 76, 3), (6, 74, 2), (9, 71, 2), (13, 79, 2)),
    ((2, 76, 3), (6, 74, 2), (9, 76, 2), (13, 71, 2)),
)

# Hand-arranged break slices. Tuple: 16th-note step, kit voice, strength.
# Keep the 2/4 pulse audible while extra kicks and ghosted snare answers
# sit between it. B is an intentionally different second-bar answer.
_BREAK_A = (
    (0, "kick", .96), (4, "snare", .95), (6, "kick", .77),
    (7.1, "ghost", .48), (9, "kick", .93), (11.2, "ghost", .48),
    (12, "snare", 1.), (14.15, "kick", .70),
)
_BREAK_B = (
    (0, "kick", .98), (2.9, "kick", .66), (4, "snare", .95),
    (6.15, "ghost", .53), (8, "kick", .88), (10.95, "snare", .87),
    (12.55, "kick", .75), (14, "snare", .82), (15.1, "ghost", .46),
)
_BREAK_FILL = (
    (0, "kick", 1.), (4, "snare", .98), (6, "kick", .83),
    (7.15, "ghost", .53), (8, "kick", .88), (10, "snare", .9),
    (12, "snare", .95), (13, "ghost", .57), (14, "ghost", .7),
    (14.5, "ghost", .55), (15, "snare", .78), (15.5, "ghost", .64),
)
_HATS = ((0, .82), (2, .77), (3.14, .38), (4, .64), (6, .90),
         (7.15, .36), (8, .77), (10, .90), (11.16, .38),
         (12, .70), (14, 1.), (15.12, .48))
_BASS_PATTERNS = (
    ((0, 0, 5.25), (6, 0, 2.2), (9, 12, 2.1), (12, 0, 3.1)),
    ((0, 0, 4.6), (6.5, 0, 3.5), (11, 12, 1.6), (13, 0, 2.65)),
)


def _hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def _soft_env(t, length, attack, release):
    a = np.minimum(t / attack, 1.)
    b = np.clip((length-t)/release, 0., 1.)
    return (a*a*(3.-2.*a)) * (b*b*(3.-2.*b))


def _band_noise(rng, n, rate, lo, hi):
    """Short shaped noise bursts; no external recordings or scipy dependency."""
    if not n:
        return np.zeros(0, np.float32)
    f = np.fft.rfftfreq(n, 1/rate)
    highpass = 1 - np.exp(-(f/max(lo, 1))**2)
    lowpass = np.exp(-(f/max(hi, 1))**4)
    w = rng.standard_normal(n)
    y = np.fft.irfft(np.fft.rfft(w)*highpass*lowpass, n)
    return (y/(np.sqrt(np.mean(y*y))+1e-9)).astype(np.float32)


def _drums(rate):
    rng = np.random.default_rng(168081)
    kit = {}

    def build(name, seconds, body):
        t = np.arange(max(2, round(seconds*rate)), dtype=np.float32)/rate
        y = body(t)
        # A common tiny, band-limited room creates the sensation of one kit.
        noise = _band_noise(rng,len(t),rate,270,6300)
        y += .075*noise*np.exp(-t/.072)*(1-np.exp(-t/.003))
        y *= _soft_env(t, len(t)/rate, .0018, min(.012, seconds/3))
        y = np.tanh(y*1.1)
        # A few short reflection taps, rather than a long reverb wash.
        for delay,gain in ((.011,.075),(.027,.044)):
            d = round(delay*rate)
            if 0 < d < len(y):
                y[d:] += gain*y[:-d]
        kit[name] = y.astype(np.float32)

    def kick(t):
        phase = tau*(54*t+90*.021*(1-np.exp(-t/.021)))
        wood = .30*np.sin(tau*176*t)*np.exp(-t/.020)
        thump = (np.sin(phase)+.17*np.sin(2*phase))*np.exp(-t/.073)
        click = .19*_band_noise(rng,len(t),rate,1000,6100)*np.exp(-t/.009)
        return thump+wood+click

    def snare(t, light=False):
        # Membrane ring plus stretched wire chatter; quicker decay for grace notes.
        phase = tau*(196*t+34*.010*(1-np.exp(-t/.010)))
        drum = (.65*np.sin(phase)+.26*np.sin(phase*1.48)+.12*np.sin(phase*2.23))
        drum *= np.exp(-t/(.031 if light else .052))
        wire = _band_noise(rng,len(t),rate,850 if light else 580,6100)
        strike = .23*_band_noise(rng,len(t),rate,2200,6700)*np.exp(-t/.007)
        wire_env = np.exp(-t/(.027 if light else .044))*(.75+.25*np.cos(tau*81*t))
        return .74*drum+.74*wire*wire_env+strike

    def hat(t, opened):
        y = .65*_band_noise(rng,len(t),rate,4300,10200)
        for f in (3871, 5107, 6319, 7137, 8171):
            if f < .44*rate:
                y += .125*np.sin(tau*f*t+.21*f)
        return y*np.exp(-t/(.067 if opened else .023))

    # Kick/snare voices are created once, then replayed as a synthetic break.
    build("kick", .20, kick)
    build("snare", .145, snare)
    build("ghost", .092, lambda t:snare(t,True))
    build("hat", .09, lambda t:hat(t,False))
    build("open", .19, lambda t:hat(t,True))
    return kit


def jungle_battle(bus, rate, intro, finish):
    """Add original battle music to precisely [intro,finish) on the mono bus."""
    start,stop = max(0,round(intro*rate)),min(len(bus),round(finish*rate))
    count = stop-start
    if count < 2:
        return
    mix = np.zeros(count,np.float32)
    drum_bus = np.zeros_like(mix)
    kit = _drums(rate)

    def hit(kind, step, gain, limit=None):
        pos = round(step*_STEP*rate)
        source = kit[kind]
        n = min(len(source),count-pos)
        if limit is not None:
            n = min(n,round(limit*_STEP*rate))
        if n < 2:
            return
        y = source[:n]
        if n < len(source):
            y = y.copy()
            tail = min(n,max(2,round(.004*rate)))
            y[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
        drum_bus[pos:pos+n] += gain*y

    @lru_cache(maxsize=256)
    def voice(kind,pitch,n,glide=0):
        t = np.arange(n,dtype=np.float32)/rate
        length = n/rate
        f = _hz(pitch)
        p = tau*f*t
        if kind == "bass":
            # 808/sub core with a brief pitched attack and audible warm midrange.
            # Short note-down glides occur only on the written pickups.
            p += tau*f*.10*.020*(1-np.exp(-t/.020))
            if glide:
                q = np.maximum(0,t-(length*.67))
                p += tau*f*(2**(glide/12)-1)*q*q/max(.001,length*.66)
            y = (.92*np.sin(p)+.31*np.sin(2*p+.17)+.21*np.sin(3*p)
                 +.21*np.sin(4*p)*np.exp(-t/.17)+.19*np.sin(5*p)
                 +.10*np.sin(6*p)*np.exp(-t/.21))
            y *= (.78+.22*np.exp(-t/.17))
            env = _soft_env(t,length,.012,min(.075,length*.45))
        elif kind == "pad":
            # Slowly opening, breathy detuned oscillators: chord bed, not lead.
            y = (.45*np.sin(p+.18*np.sin(tau*.63*t))
                 +.27*np.sin(p*.997+.35)+.27*np.sin(p*1.003-.34))
            y += .22*np.sin(2*p)*(.5+.5*np.sin(tau*.6*t+.3))
            y += .075*np.sin(3*p)
            env = _soft_env(t,length,min(.25,length*.35),min(.34,length*.46))
        elif kind == "stab":
            # A slightly gritty, fast-filtering poly-rave chord stab.
            y = .62*np.sin(p)+.28*np.sin(p*1.005)+.20*np.sin(2*p)
            for k in (3,4,5):
                if k*f < .43*rate:
                    y += .36/k*np.sin(k*p)*np.exp(-t/.047)
            y *= np.exp(-t/.12)
            env = _soft_env(t,length,.008,min(.06,length*.4))
        else:
            # Glassy FM pluck, intentionally the only foreground melodic voice.
            mod = .67*np.exp(-t/.09)*np.sin(2.005*p)
            y = .78*np.sin(p+mod)+.28*np.sin(2*p)*np.exp(-t/.16)
            y += .10*np.sin(3*p)*np.exp(-t/.09)
            y *= np.exp(-t/.30)
            env = _soft_env(t,length,.009,min(.06,length*.42))
        return (y*env).astype(np.float32)

    def note(kind,step,pitch,steps,gain,glide=0):
        pos = round(step*_STEP*rate)
        n = min(round(steps*_STEP*rate),count-pos)
        if n < 2:
            return
        mix[pos:pos+n] += gain*voice(kind,pitch,n,glide)

    for bar in range(ceil(count/rate/_BAR)):
        a = 16*bar
        phase = bar % 24
        prelude = phase < 2
        sparse = phase in (10,11)
        after_drop = phase in (12,16,20)
        chord_index = (phase if prelude else phase-2)%4
        root,chord = _CHORDS[chord_index]
        # Brief filtered teaser with hook in front; full break and bass hit
        # together at bar 3, 2.857 s into the battle.
        if prelude:
            pattern = () if phase==0 else ((0,"kick",.64),(4,"snare",.66),
                                          (6,"ghost",.5),(12,"snare",.79))
        elif sparse:
            pattern = ((0,"kick",.91),(4,"snare",.98),(12,"snare",.92))
        elif phase%4 == 1:
            pattern = _BREAK_FILL
        else:
            pattern = _BREAK_B if phase%2 else _BREAK_A
        for i,(q,kind,vel) in enumerate(pattern):
            level = {"kick":.39,"snare":.48,"ghost":.31}[kind]
            # Cut the drum tail when an adjacent retrigger is very close:
            # the audible stutters come from an intentional chain of slices.
            limit = None
            if i+1 < len(pattern):
                next_q = pattern[i+1][0]
                if next_q-q <= 1.25:
                    limit = next_q-q
            hit(kind,a+q,level*vel*(.50 if prelude else 1.),limit)
        if phase not in (0,10):
            for q,vel in _HATS:
                if sparse and q not in (0,4,8,12):
                    continue
                opened = q in (6,14) and not sparse and not prelude
                hit("open" if opened else "hat",a+q,
                    (.13 if opened else .125)*vel*(.43 if prelude else 1.))
        if not prelude:
            for q,octave,length in _BASS_PATTERNS[phase%2]:
                if sparse and q not in (0,9,11):
                    continue
                note("bass",a+q,root+octave,length,
                     .34 if octave==0 else .235,
                     -2 if q>=12 and chord_index==3 else 0)
        elif phase == 1:
            note("bass",a,root,5,.15)
        # Broad harmonies and occasional offbeat stabs underpin one clear tune.
        for i,pitch in enumerate(chord):
            note("pad",a+.16+i*.06,pitch,15.5-.16-i*.06,
                 (.034 if prelude else .050 if sparse else .036))
        if not sparse and not prelude:
            for q in (1.5,10.5):
                for pitch in chord[1:]:
                    note("stab",a+q,pitch+12,2.6,.047 if q==1.5 else .032)
        # End of the variation gives a little space before the next drop.
        for q,pitch,length in _HOOK[chord_index]:
            if sparse and q > 6:
                continue
            level = .118 if prelude else .135 if sparse else .19
            if after_drop:
                level *= 1.08
            note("lead",a+q,pitch,length,level)
            # Half-beat echo is deliberately quiet and never introduces new notes.
            if q+3 < 16:
                note("lead",a+q+3,pitch,min(2.8,length),.034)
        # Turnaround breath: the final eighth of the second prelude bar is
        # empty, followed by the accented drop at the next downbeat.
        if phase==1:
            begin = round((a+15)*_STEP*rate)
            end = min(count,round((a+16)*_STEP*rate))
            if end>begin:
                fade = np.linspace(1,0,end-begin,dtype=np.float32)**1.2
                mix[begin:end] *= fade
                drum_bus[begin:end] *= fade

    # Mild saturation gives the synthetic kit glue/low-bit-era grit without
    # flattening its dynamics; retain enough headroom for ant battle effects.
    mix += .78 * np.tanh(drum_bus / .78)
    out = .54*np.tanh(mix/.58)
    tail = min(count,max(2,round(.080*rate)))
    out[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[start:stop] += out
