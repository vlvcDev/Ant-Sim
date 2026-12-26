"""Seeded rush and spray for Ore Siege's flood, with no external samples."""

import numpy as np

FLOOD_CUES = frozenset(("flood-warning", "flash-flood"))


def _water(seconds, rate, seed):
    t = np.arange(round(seconds*rate),dtype=np.float32)/rate
    rng = np.random.default_rng(seed)

    def band(low, high):
        noise = rng.standard_normal(len(t),dtype=np.float32)

        def smooth(hz):
            size = max(1,round(.44*rate/hz)) | 1
            return np.convolve(noise,np.full(size,1/size,dtype=np.float32),
                               mode="full")[size//2:size//2+len(t)]

        texture = smooth(high)-smooth(low)
        return texture/max(.001,float(np.sqrt(np.mean(texture**2))))

    return t, rng, band


def _ramp(t, start, width):
    x = np.clip((t-start)/width,0.,1.)
    return x*x*(3.-2.*x)


def _swells(t, beats, width):
    return sum(weight*np.exp(-.5*((t-center)/width)**2) for center,weight in beats)


def flood_cue(kind, rate):
    if kind == "flood-warning":
        t,_,band = _water(.80,rate,6143)
        # A distant gurgle swells behind the shelf; no pitched alarm.
        pressure = _ramp(t,0.,.075)*(1.-_ramp(t,.54,.26))
        wave = .48 + _swells(t,((.20,.52),(.37,.62),(.54,.27)),.047)
        return (.078*band(110,560)+.031*band(660,1800))*pressure*wave
    if kind != "flash-flood":
        raise ValueError(f"Unknown flood cue: {kind}")
    t,rng,band = _water(2.68,rate,22267)
    # A bright foam slap leads the surge; the sustained mids sell water
    # on phone speakers instead of leaving the weight to sub-bass alone.
    slap = _ramp(t,0.,.013)*np.exp(-t/.105)
    current = _ramp(t,0.,.045)*np.exp(-t/.68)*(1.-_ramp(t,1.92,.72))
    rolls = 1.+_swells(t,((.21,.29),(.49,.46),(.81,.34),(1.17,.20)),.097)
    body = .25*band(110,640)*current*rolls
    wash = .26*band(430,2300)*slap+.104*band(540,2440)*current
    foam = _ramp(t,.028,.09)*np.exp(-t/.57)*(1.-_ramp(t,1.65,.88))
    beads = [(float(at),float(weight)) for at,weight in
             zip(rng.uniform(.12,1.67,24),rng.uniform(.08,.38,24))]
    spray = .096*band(2050,7600)*foam*(.55+_swells(t,beads,.018))
    return (.70*np.tanh((body+wash+spray)/.70)).astype(np.float32)


def flood_build_up(rate, seconds):
    t,_,band = _water(seconds,rate,884)
    # Start with near-field trickles, then let the pressure and spray rise
    # together. Leave the end clear for the live wave front.
    end = 1.-_ramp(t,seconds-.36,.29)
    pressure = _ramp(t,.22,3.18)**1.35
    froth = _ramp(t,1.10,2.49)**2
    seep = _swells(t,((.50,.62),(.91,.44),(1.33,.71),(1.89,.53),(2.26,.34)),.066)
    pulse = 1.+_swells(t,((1.4,.12),(2.3,.20),(2.98,.27),(3.43,.34)),.15)
    mix = (.205*band(100,620)*pressure*pulse
           + .134*band(530,2350)*froth + .051*band(1700,6900)*(seep+.57*froth))
    return (.68*np.tanh(mix*end/.68)).astype(np.float32)
