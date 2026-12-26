"""Heavy, close-miked Foley for the Hero, built without external samples."""

import numpy as np

HERO_CUES = frozenset(("hero-rises", "hero-falls"))


class _ShellFoley:
    def __init__(self, rate, seconds, seed):
        self.rate = rate
        self.mix = np.zeros(round(rate*seconds),dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def layer(self, at, length, gain, *, resonances=(), color=None, attack=.005, decay=4.):
        start = round(at*self.rate)
        n = min(round(length*self.rate),len(self.mix)-start)
        if n <= 0:
            return
        t = np.arange(n,dtype=np.float32)/self.rate
        sound = np.zeros(n,dtype=np.float32)
        for hz,end,weight in resonances:
            phase = 2*np.pi*(hz*t+(end-hz)*t*t/(2*length))
            sound += weight*np.sin(phase)
        if color:
            noise = self.rng.standard_normal(n,dtype=np.float32)

            def smooth(hz):
                k = max(1,round(.44*self.rate/hz)) | 1
                return np.convolve(noise,np.full(k,1/k,dtype=np.float32),
                                   mode="full")[k//2:k//2+n]

            dust = smooth(color[1])-smooth(color[0])
            sound += dust/max(.001,float(np.sqrt(np.mean(dust*dust))))
        env = np.minimum(t/attack,1.)*np.exp(-decay*t/length)
        env *= np.clip((length-t)/.025,0.,1.)
        self.mix[start:start+n] += gain*sound*env

    def plant(self, t, gain, size=1.):
        self.layer(t,.31*size,.58*gain,resonances=((146,82,1.),(315,149,.63)),
                   attack=.007,decay=3.8)
        self.layer(t+.008,.11*size,.32*gain,color=(260,1450),attack=.006)

    def snap(self, t, gain):
        self.layer(t,.055,.72*gain,color=(960,5500),attack=.0015)
        self.layer(t+.004,.087,.44*gain,resonances=((772,440,1.),(1526,677,.40)),
                   attack=.003)

    def result(self):
        return (.68*np.tanh(self.mix/.68)).astype(np.float32)


def hero_cue(kind, rate):
    if kind == "hero-rises":
        audio = _ShellFoley(rate,1.06,2251)
        # A heavy double plant followed by a short shell scrape. No fanfare.
        audio.plant(0.,.63,1.18)
        audio.plant(.18,.47,1.2)
        audio.layer(.09,.63,.075,color=(116,484),attack=.085,decay=1.8)
        audio.snap(.28,.155)
    elif kind == "hero-falls":
        audio = _ShellFoley(rate,1.20,6277)
        # One buckle, then the body settles and the plates rattle to a stop.
        audio.snap(0.,.30)
        audio.plant(.053,.69,1.45)
        audio.layer(.073,.64,.12,resonances=((214,94,1.),(517,161,.35)),
                    attack=.011,decay=3.4)
        audio.layer(.15,.57,.088,color=(145,1080),attack=.034,decay=2.8)
        audio.snap(.236,.145)
        audio.snap(.342,.067)
    else:
        raise ValueError(f"Unknown Hero cue: {kind}")
    return audio.result()


def hero_entrance_audio(rate, seconds):
    audio = _ShellFoley(rate,seconds,411)
    # Small retreats lead into the Hero's visible alternating tripod contacts.
    for t,gain in ((.19,.039),(.41,.035),(.57,.044),(.77,.030),(.99,.047),
                   (1.19,.051),(1.34,.047),(1.53,.034)):
        audio.layer(t,.078,gain,color=(380,2050),attack=.003)
    audio.layer(.97,2.68,.099,resonances=((55,76,1.),(120,153,.53)),
                attack=.63,decay=.85)
    for t,gain in ((1.433,.078),(1.70,.10),(1.933,.15),(2.167,.17),
                   (2.40,.28),(2.60,.38),(2.833,.25),(3.133,.43)):
        audio.plant(t,gain,1.16)
    audio.layer(2.40,.75,.073,color=(180,1280),attack=.28,decay=1.55)
    # Mandibles close quickly near 3.57 s. Let the reveal breathe afterward.
    audio.snap(3.567,.29)
    return audio.result()
