"""Three related but distinct territory-change cues for Ore Siege."""

import numpy as np

FORT_CUES = frozenset(("camp-taking", "fort-taking", "colony-out"))


def fort_cue(kind, rate):
    lengths = {"camp-taking": .29, "fort-taking": .74, "colony-out": .98}
    if kind not in lengths:
        raise ValueError(f"Unknown fort cue: {kind}")
    mix = np.zeros(round(rate*lengths[kind]),dtype=np.float32)
    rng = np.random.default_rng({"camp-taking":6901,"fort-taking":6902,"colony-out":6903}[kind])

    def strike(at, seconds, gain, *, partials=(), texture=None, attack=.003, decay=4.):
        start = round(at*rate)
        n = min(round(seconds*rate),len(mix)-start)
        t = np.arange(n,dtype=np.float32)/rate
        body = np.zeros(n,dtype=np.float32)
        for hz,end,weight in partials:
            phase = 2*np.pi*(hz*t+(end-hz)*t*t/(2*seconds))
            body += weight*np.sin(phase)
        if texture:
            noise = rng.standard_normal(n,dtype=np.float32)

            def smooth(hz):
                size = max(1,round(.44*rate/hz)) | 1
                return np.convolve(noise,np.full(size,1/size,dtype=np.float32),
                                   mode="full")[size//2:size//2+n]

            sound = smooth(texture[1])-smooth(texture[0])
            body += sound/max(.001,float(np.sqrt(np.mean(sound**2))))
        env = np.minimum(t/attack,1.)*np.exp(-decay*t/seconds)
        env *= np.clip((seconds-t)/.024,0.,1.)
        mix[start:start+n] += gain*body*env

    if kind == "camp-taking":
        # A light, dry handoff that won't dominate when camps flip repeatedly.
        strike(0.,.069,.090,texture=(880,4100),attack=.0017)
        strike(.003,.17,.124,partials=((636,587,1.),(1071,940,.38)))
        strike(.084,.14,.080,partials=((828,764,1.),(1286,1100,.27)))
    elif kind == "fort-taking":
        # A heavy latch followed by a short hollow ring on the recolor.
        strike(0.,.11,.226,texture=(320,2200),attack=.002)
        strike(.006,.37,.34,partials=((253,118,1.),(462,357,.43)),attack=.006)
        strike(.092,.55,.147,partials=((388,337,1.),(642,606,.46),(1042,998,.15)),
               attack=.018,decay=3.3)
    else:
        # A distinct falling cadence, not a louder capture confirmation.
        strike(0.,.16,.171,texture=(215,1420),attack=.003)
        strike(.018,.46,.357,partials=((177,81,1.),(293,143,.67)),attack=.008,decay=3.70)
        strike(.162,.61,.212,partials=((262,170,1.),(424,247,.48)),
               attack=.042,decay=3.20)
        strike(.285,.65,.076,texture=(110,640),attack=.060)
    return (.67*np.tanh(mix/.67)).astype(np.float32)
