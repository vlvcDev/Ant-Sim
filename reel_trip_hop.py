"""An original smoky, swung battle bed; all instruments are synthesized."""

from math import ceil, tau

import numpy as np


_CHORDS = ((38, (53, 57, 60, 64)), (34, (53, 57, 62, 65)),
           (43, (53, 57, 58, 62)), (33, (52, 55, 58, 61)))
# D minor, with a deliberately tense A7(b9) returning to D.
_CALLS = (((.5,69), (1.75,65), (2.75,64)), ((.75,65), (2.7,62)),
          ((.5,69), (1.75,67), (2.8,65)), ((.75,64), (2.7,61)))


def _hz(n):
    return 440*2**((n-69)/12)


def _keys(t, n):
    phase = tau*_hz(n)*t+.095*np.sin(tau*2.2*t)
    tine = .59*np.sin(phase + .35*np.exp(-t/.17)*np.sin(2.02*phase))
    tine += .24*np.sin(2.001*phase)*np.exp(-t/.40)
    tine += .12*np.sin(6.96*phase)*np.exp(-t/.031)
    return tine*np.exp(-t/.58)


def _lead(t, n):
    phase = tau*_hz(n)*t + .77*(1.-np.exp(-t/.051)) + .35*np.sin(tau*4.4*t)
    env = (-np.expm1(-t/.062))*np.exp(-t/.62)
    return env*(.67*np.sin(phase)+.21*np.sin(2*phase)+.13*np.sin(3.001*phase))


def _bass(t, n):
    phase = tau*_hz(n)*t
    return (.67*np.sin(phase)+.28*np.sin(2*phase)+.17*np.sin(3*phase))*np.exp(-t/.37)


def _kick(t):
    phase = tau*(49*t+68*.029*(1.-np.exp(-t/.029)))
    return np.sin(phase)*np.exp(-t/.09)+.25*np.sin(2*phase)*np.exp(-t/.023)


def _rim(t, grit):
    phase = tau*(167*t+61*.018*(1.-np.exp(-t/.018)))
    return .55*np.sin(phase)*np.exp(-t/.050)+.8*grit*np.exp(-t/.060)


def trip_hop_battle(bus, rate, intro, finish):
    # Keep rests above the groove rather than layering an ostinato on every beat.
    begin, end = round(intro*rate), min(len(bus),round(finish*rate))
    count = end-begin
    if count <= 0:
        return
    beat = 60/92
    mix = np.zeros(count,np.float32)
    rng = np.random.default_rng(921103)
    grit = rng.standard_normal(round(.4*rate)+1,dtype=np.float32)
    grit = .64*grit+.18*np.r_[0.,np.diff(grit)]

    def add(at, length, gain, voice, attack=.005, release=.048):
        pos = round(at*rate)
        n = min(round(length*rate),count-pos)
        if n < 2:
            return
        t = np.arange(n,dtype=np.float32)/rate
        env = np.clip(t/attack,0.,1.)*np.clip((n/rate-t)/release,0.,1.)
        mix[pos:pos+n] += gain*env*voice(t)

    for bar in range(ceil((finish-intro)/(4*beat))):
        a = bar*4*beat
        root, notes = _CHORDS[bar%4]
        breakdown = bar%12 in (6,7)
        wide = bar%12 in (4,5,10,11)
        for q in (0.,2.56) if breakdown else ((0.,1.64,2.81,3.53) if bar%2 else (0.,1.54,2.75)):
            add(a+q*beat,.27,.29 if q==0 else .21,_kick,attack=.0015)
        if not breakdown:
            for q, gain in ((.95,.045),(1.033,.175),(3.027,.184)):
                add(a+q*beat,.18,gain,lambda t:_rim(t,grit[:len(t)]),attack=.002)
        for j in (1,2,3,5,6,7):
            if breakdown and j not in (3,7):
                continue
            q = (j+.17*(j%2))/2
            add(a+q*beat,.088 if j in (3,7) else .049,.032 if j%2 else .018,
                lambda t:grit[:len(t)]*np.exp(-t/.018),attack=.002,release=.017)
        for q,pitch, gain in ((0,root,.20),(1.65,root,.14),(2.58,root+12,.12)):
            add(a+q*beat,.49,gain,lambda t:_bass(t,pitch),attack=.015)
        for q,gain,length in ((0.,.130,1.52),(2.35,.067,.90)):
            for i,pitch in enumerate(notes):
                add(a+q*beat+i*.015,length,gain*(.8 if i==3 else 1.),
                    lambda t:_keys(t,pitch),attack=.011,release=.16)
        for q,pitch in _CALLS[bar%4]:
            add(a+q*beat,.59,.106 if not wide else .152,lambda t:_lead(t,pitch),
                attack=.027,release=.14)
            if q<2.8:
                add(a+(q+.71)*beat,.50,.029,lambda t:_lead(t,pitch),
                    attack=.041,release=.16)
        if wide:
            for pitch in notes[1:3]:
                add(a+.3*beat,2.12,.047,lambda t:_lead(t,pitch+12),
                    attack=.33,release=.31)
        # Synthetic flecks evoke tape grit without continuously hissing over SFX.
        if bar%4 in (0,3):
            add(a+3.69*beat,.096,.052,lambda t:grit[:len(t)]*np.exp(-t/.019),
                attack=.007,release=.023)
    out = .49*np.tanh(mix/.48)
    n = min(len(out),round(.09*rate))
    if n:
        out[-n:] *= np.linspace(1,0,n,dtype=np.float32)
    bus[begin:end] += out
