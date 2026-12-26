"""Two original, sample-free electro arrangements for the Ore Siege battle bed."""

from math import ceil, tau
from random import Random

import numpy as np

from reel_acid_audio import acid_cue
from reel_cave_in_audio import cave_in_cue


ELECTRO_TRACKS = ("overclock", "neon-rush")
BATTLE_ROTATION = (*ELECTRO_TRACKS, "march", "trip-hop")
GENRE_PREVIEWS = ("rock", "neoclassical", "jungle", "dnb",
                  "fault-step", "glass-circuit", "redline")
MUSIC_CHOICES = ("auto", "variety", *BATTLE_ROTATION, *GENRE_PREVIEWS)
_BPM = {"overclock": 136, "neon-rush": 148}


def choose_music(seed, choice="auto"):
    if choice == "auto":
        return Random(f"ore-siege/music/v2/{seed}").choice(BATTLE_ROTATION)
    if choice == "variety":
        return Random(f"ore-siege/music/variety/v1/{seed}").choice((*BATTLE_ROTATION,*GENRE_PREVIEWS))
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


def _vowel(t, note, bright):
    """Synthesize a tiny, pitched vowel grain, not a vocal recording."""
    f = _hz(note)
    age = t/(t[-1]+.001)
    p = tau*f*t + .18*np.sin(tau*5.8*t)
    f1 = (425 + 250*age) if bright else (735 - 315*age)
    f2 = (1950 - 460*age) if bright else (910 + 480*age)
    voice = .23*np.sin(p)
    for h in range(2,17):
        hz = f*h
        weight = .51*np.exp(-.5*((hz-f1)/190)**2)
        weight += .40*np.exp(-.5*((hz-f2)/285)**2)
        weight += .11*np.exp(-.5*((hz-2650)/410)**2)
        voice += weight*np.sin(h*p+.22*h)/h**.35
    return np.tanh(1.5*voice)*(.92+.08*np.cos(tau*19*t))


def _stack(t, note, open_filter):
    """Five drifting oscillators: bright at the drop, soft in the teaser."""
    f = _hz(note)
    out = np.zeros_like(t)
    for j,detune in enumerate((-.008,-.003,0.,.004,.009)):
        phase = tau*f*(1+detune)*t + .28*j + .10*np.sin(tau*(.63+.1*j)*t)
        for h in range(1,min(15,int(9200/f))+1):
            rolloff = np.exp(-(h-1)*(.57-.45*open_filter+.16*t))
            out += ((-1)**(h+1)/h)*rolloff*np.sin(h*phase)/5
    return np.tanh(1.3*out)


def _clock_lead(t,note):
    # Body and a little late vibrato, without another pitch competing with the hook.
    vibrato = .17*np.clip((t-.15)/.18,0.,1.)*np.sin(tau*5.4*t)
    p = tau*_hz(note)*t+vibrato
    return (.72*np.sin(p)+.24*np.sin(2*p)+.13*np.sin(3*p)*np.exp(-t/.23)
            +.09*np.sin(4*p)*np.exp(-t/.11))


def _glass(t,note):
    p = tau*_hz(note)*t
    return (.66*np.sin(p+.22*np.exp(-t/.075)*np.sin(2.03*p))
            + .23*np.sin(2.016*p)*np.exp(-t/.22)
            + .14*np.sin(5.65*p)*np.exp(-t/.031))*np.exp(-t/.25)


def _growl(t,note):
    p = tau*_hz(note)*t
    scrape = np.sin(2*p+(.47+1.55*np.exp(-t/.066))*np.sin(3*p)) + .5*np.sin(5*p+.4)
    # Mid harmonics carry the line on small speakers, not just the sub.
    return .57*np.sin(p)+.55*np.tanh(2.2*scrape)*(.64+.36*np.exp(-t/.085))


def _crush(t,noise):
    """A dry drum layer with a short metallic head and low-mid knock."""
    shards = noise[:len(t)]*.39+.61*np.sin(tau*1443*t)*np.sin(tau*837*t)
    body = .62*np.sin(tau*(171*t+2.0*(1-np.exp(-t/.015))))*np.exp(-t/.039)
    return body+shards*np.exp(-t/.032)


def _sweep(t,noise,up):
    duration = t[-1]+.001
    x = t/duration
    if up:
        bend = np.sin(tau*(162*t+740*t*t/duration))
        haze = .63*noise[:len(t)] + .34*bend
        return haze*x**2
    bend = np.sin(tau*(59*t+45*.045*(1-np.exp(-t/.045))))
    return (.53*bend+.40*noise[:len(t)])*np.exp(-t/.12)


# MIDI chord voicings and original motif, expressed in 16th-note slots.
_NEON_CHORDS = ((42,54,57,61,64), (38,54,57,62,66),
                (45,52,57,59,61), (40,52,56,59,66))
# F natural minor: Fm–Db–Ab–Eb (i–bVI–bIII–bVII).
# Inner voices stay close between chords; the bass alone spells the roots.
_CLOCK_CHORDS = ((41,48,53,56), (37,49,53,56),
                 (44,48,51,56), (39,46,51,55))
_NEON_HOOK = (((0,78),(3,81),(6,85),(9,83),(13,80)),
              ((0,78),(4,76),(7,78),(10,81),(14,76)),
              ((0,81),(3,85),(6,88),(10,85),(13,83)),
              ((0,80),(4,83),(7,78),(10,76),(14,73)))
# A three-note call, then the same rhythm with a one-semitone answer.
# C–Ab–F, Db–Ab–F, C–Eb–Ab, Bb–G–Eb. Every landing belongs to its chord.
_CLOCK_HOOK = (((0,72),(6,68),(8,65)),
               ((0,73),(6,68),(8,65)),
               ((0,72),(6,75),(8,68)),
               ((0,70),(6,67),(8,63)))


def electro_battle(bus, rate, intro, finish, track):
    """Arrange a full battle cue. The opener, finale, and effects live elsewhere."""
    bite = track == "overclock"
    beat = 60/_BPM[track]
    duration = max(0.,finish-intro)
    count = round(finish*rate)-round(intro*rate)
    if count <= 0:
        return
    kit, synths, air = (np.zeros(count,dtype=np.float32) for _ in range(3))
    rng = np.random.default_rng(221 if bite else 818)
    noise = rng.uniform(-1,1,ceil(4*beat*rate)+4).astype(np.float32)
    clocks = []
    # Turn two of our own synthesis cues into unrecognizable percussion grains.
    stone = cave_in_cue("ceiling-crack",rate)[:round(.095*rate)]
    splash = acid_cue("acid-volley-splash",rate)[round(.035*rate):round(.24*rate)][::-1]
    stone = stone/max(.01,float(np.max(np.abs(stone))))
    splash = splash/max(.01,float(np.max(np.abs(splash))))

    def pitched(t,grain,rate_ratio):
        pos = np.arange(len(t))*rate_ratio
        return np.interp(pos,np.arange(len(grain)),grain,right=0.)

    def place(lane, at, length, gain, voice, *, a=.004, r=.024, gate=None):
        start = round(at*rate)
        span = min(length,gate-at) if gate is not None else length
        size = min(round(span*rate),count-start)
        if size < 2:
            return
        # Preserve the original envelope until a truncation or an explicit gate.
        t = np.arange(size,dtype=np.float32)/rate
        env = np.minimum(t/a,1.)*np.clip((size/rate-t)/r,0.,1.)
        lane[start:start+size] += gain*env*voice(t)

    def chop(at, length, n, gain, bright, gate=None):
        place(synths,at,length,gain,lambda t: _vowel(t,n,bright),a=.007,r=.027,gate=gate)

    def kick(at,gain=.31):
        clocks.append(round(at*rate))
        place(kit,at,.23,gain,_kick,a=.0015)

    def perc(at,gain,kind,gate=None,offset=0):
        if kind == "clap":
            play = lambda t: _clap(t,noise[offset:offset+len(t)])
            length = .18
        elif kind == "metal":
            play = lambda t: _crush(t,noise[offset:offset+len(t)])
            length = .13
        else:
            play = lambda t: _hat(t,noise[offset:offset+len(t)],kind=="open")
            length = .125 if kind == "open" else .050
        place(kit,at,length,gain,play,a=.0014,gate=gate)

    progression, hooks = (_CLOCK_CHORDS,_CLOCK_HOOK) if bite else (_NEON_CHORDS,_NEON_HOOK)
    # Each 16-bar pass contains a theme tease, the drop, a switch and a rebuild.
    for bar in range(ceil(duration/(4*beat))):
        at = bar*4*beat
        section = bar%16
        teaser = section in (0,1,12,13)
        build = section in (1,13)
        first_drop = section in (2,14)
        switch = section in (6,7,10,11,15)
        fill = section in (5,7,11,15)
        gate = at+3*beat if build else None
        harmonic = (section if teaser else section-2)%4
        root,*chord = progression[harmonic]
        motif = hooks[harmonic]
        off = 2797*(bar%5)

        if teaser:
            if not build:
                kick(at,.23)
            else:
                for q,gain in ((0,.15),(1,.12),(1.5,.10),(2,.11),(2.25,.13),(2.5,.15),(2.75,.18)):
                    perc(at+q*beat,gain,"metal",gate,off)
                place(air,at,3*beat,.17,lambda t:_sweep(t,noise,True),
                      a=.052,r=.045,gate=gate)
                place(air,at+2.56*beat,.15,.097,
                      lambda t:pitched(t,splash,1.55),a=.034,r=.009,gate=gate)
            for n in chord:
                place(air,at+.035,3.65*beat,.038,lambda t:_stack(t,n,.13),
                      a=.10,r=.17,gate=gate)
            for j,n in motif[:3]:
                echoes = ((0,.116),(.74,.034)) if bite else ((0,.112),(.73,.047),(1.45,.024))
                for delay,gain in echoes:
                    place(air,at+(j/4+delay)*beat,.72*beat,gain,
                          lambda t:_glass(t,n+12),r=.12,gate=gate)
            if build:
                if bite:
                    chop(at+2.74*beat,.24*beat,motif[-1][1]+12,.08,False,gate)
                else:
                    chop(at+2.47*beat,.28*beat,motif[0][1]+12,.12,True,gate)
                    chop(at+2.74*beat,.24*beat,motif[0][1]+7,.13,False,gate)
            continue

        if bite:
            # Electro/halftime breaks with syncopated kicks and clipped bass replies.
            for q in ((0,1.5,2.75,3.5) if switch else (0,1.25,2.5,3.25)):
                kick(at+q*beat)
            perc(at+2*beat,.22,"metal",offset=off)
            perc(at+2*beat+.012,.122,"clap",offset=off+845)
            perc(at+3.75*beat,.078,"metal",offset=off+205)
            bass = ((0,0,.70),(3,12,.24),(5,0,.62),(8,0,.36),(10,0,.49),(13,7,.28),(15,0,.28))
        else:
            for q in (0,1,2,3):
                kick(at+q*beat,.29)
            for q in (1,3):
                perc(at+q*beat,.16,"clap",offset=off)
                perc(at+q*beat+.012,.078,"metal",offset=off+154)
            bass = ((2,0,.39),(6,0,.37),(9,12,.21),(10,0,.33),(14,0,.37))
        if first_drop:
            place(air,at,.48,.18,lambda t:_sweep(t,noise,False),a=.001,r=.18)
        for j in (2,4,6,7,10,12,14,15):
            loud = j in (2,6,10,14)
            if switch and j in (4,10):
                continue
            perc(at+(j+.08*(j%2))*beat/4,.094 if loud else .045,
                 "open" if loud else "tight",offset=off+121*(j%4))
        for j,interval,length in bass:
            place(synths,at+j*beat/4,beat*length,.235 if bite else .22,
                  lambda t: _growl(t,root+interval) if bite else _bass(t,root+interval,False),
                  a=.006,r=.028)
        if fill:
            place(kit,at+2.63*beat,.06,.116,
                  lambda t:pitched(t,stone,1.57),a=.002,r=.014)
            for j,gain in ((13,.078),(14,.105),(15,.126),(15.5,.16)):
                perc(at+j*beat/4,gain,"metal",offset=off)

        # Chopped chord wash, weighted so the center hook still cuts through.
        chord_stabs = ((.00,.72),(.90,.29),(2.10,.42),(3.03,.48)) if bite else (
                       (.00,.88),(1.06,.59),(2.00,.87),(3.06,.56))
        for q,length in chord_stabs:
            if switch and q not in (0.,2.):
                continue
            for i,n in enumerate(chord):
                gain = (.059 if i<3 else .077)*(1.15 if first_drop else 1.)
                place(synths,at+q*beat+.004*i,beat*length,gain,
                      lambda t:_stack(t,n+12,.66 if bite else .90),
                      a=.021,r=.055)

        if bite:
            for k,(j,n) in enumerate(motif):
                start = at+j*beat/4
                length = beat*(1.18,.39,1.44 if switch else 1.68)[k]
                place(synths,start,length,.191 if k==0 else .164,
                      lambda t:_clock_lead(t,n),a=.013,r=.071)
                if first_drop and k==0:
                    place(synths,start,.58*beat,.041,
                          lambda t:_stack(t,n-12,.55),a=.018,r=.07)
            # An answer in the hook's own pitch, not a second competing melody.
            chop(at+3.55*beat,.25*beat,motif[-1][1],.074,False)
            if switch:
                chop(at+3.80*beat,.16*beat,motif[-1][1],.059,True)
            continue

        for k,(j,n) in enumerate(motif):
            if switch and k%2:
                continue
            start = at+j*beat/4
            length = beat*(.30 if bite else .48)
            # A chopped syllable answers the lead on its offbeats.
            place(synths,start,length,.153 if k<2 else .112,
                  lambda t:_lead(t,n,bite),a=.009)
            chop(start+beat*.17,beat*.28,n+12 if k%3==1 else n,.12,k%2==0)
            place(air,start+beat*.75,beat*.44,.043,lambda t:_glass(t,n+12),r=.10)
            if first_drop or section in (8,9):
                place(synths,start,length,.052,lambda t:_stack(t,n+12,.75),a=.01)
        if switch:
            n = motif[-1][1]
            for j,gain in ((9,.17),(11,.135),(12,.13),(13,.10),(14,.105),(15,.08)):
                chop(at+j*beat/4,beat*.17,n+(12 if j==14 else 0),gain,j%2==0)

    # Track-local kick sidechain: sound effects are ducked/mixed separately.
    duck = np.ones(count,dtype=np.float32)
    for start in clocks:
        n = len(duck[start:start+round(.19*rate)])
        recovery = 1-.76*np.exp(-np.arange(n,dtype=np.float32)/(rate*.055))
        np.minimum(duck[start:start+n],recovery,out=duck[start:start+n])
    mix = .53*np.tanh((kit+synths*duck+.86*air)/.53)
    tail = min(len(mix),round(.065*rate))
    if tail:
        mix[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[round(intro*rate):round(finish*rate)] += mix
