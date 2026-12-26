"""Stone barricade Foley and a single pressure hit for Last Stand."""

import numpy as np

STAND_CUES = frozenset(("last-stand",))


def _channel(rate, seconds, seed):
    mix = np.zeros(round(rate*seconds),dtype=np.float32)
    rng = np.random.default_rng(seed)

    def layer(at, length, gain, *, band=None, pitch=None, end=None,
              attack=.005, release=.022, decay=3.5, drag=False):
        start = round(at*rate)
        n = min(round(length*rate),len(mix)-start)
        if n <= 0:
            return
        t = np.arange(n,dtype=np.float32)/rate
        if band is not None:
            noise = rng.standard_normal(n,dtype=np.float32)

            def smooth(hz):
                size = max(1,round(.44*rate/hz)) | 1
                return np.convolve(noise,np.full(size,1/size,dtype=np.float32),
                                   mode="full")[size//2:size//2+n]

            sound = smooth(band[1])-smooth(band[0])
            sound /= max(.001,float(np.sqrt(np.mean(sound*sound))))
        else:
            slope = ((end if end is not None else pitch)-pitch)/length
            phase = 2*np.pi*(pitch*t+.5*slope*t*t)
            sound = np.sin(phase)+.35*np.sin(2.17*phase)+.10*np.sin(3.62*phase)
        env = np.minimum(t/attack,1.)*np.clip((length-t)/release,0.,1.)
        if drag:
            # Uneven friction: the slab sticks and slips as the ants push.
            env *= .46+.54*np.sin(2*np.pi*(3.8*t+2.9*t*t)+.53)**2
        mix[start:start+n] += gain*sound*env*np.exp(-decay*t/length)

    return mix,layer


def last_stand_cue(kind, rate):
    if kind not in STAND_CUES:
        raise ValueError(f"Unknown Last Stand cue: {kind}")
    mix,layer = _channel(rate,1.22,5127)
    # One compact pressure front. Keep the upper mids audible on phones
    # without the hard crack, glass, or long falling rubble of other events.
    layer(0.,.25,.35,pitch=149,end=55,attack=.007,decay=3.10)
    layer(0.,.29,.185,pitch=335,end=113,attack=.016,decay=3.35)
    layer(.004,.43,.235,band=(167,1450),attack=.016,decay=3.35)
    layer(.010,.29,.107,band=(740,3700),attack=.023,decay=3.20)
    layer(.058,1.07,.075,band=(110,520),attack=.070,decay=3.75)
    return (.69*np.tanh(mix/.69)).astype(np.float32)


def stand_build_up(rate, seconds):
    mix,layer = _channel(rate,seconds,594)
    for at,gain in ((.12,.043),(.26,.055),(.42,.061),(.61,.050),(.74,.052),(.87,.039)):
        layer(at,.089,gain,band=(550,2400),attack=.003)
    # Motion in the shot lasts 1.18 s per slab, starting at .90 / 1.04.
    for start,level,lock,hz in ((.90,.105,2.08,150),(1.04,.086,2.22,122)):
        layer(start,1.18,level,band=(120,910),attack=.095,release=.14,
              decay=.40,drag=True)
        layer(start+.035,1.145,level*.30,band=(710,3100),attack=.20,
              release=.12,decay=.78,drag=True)
        layer(lock,.24,.27,pitch=hz,end=hz*.45,attack=.006)
        layer(lock+.005,.14,level*1.75,band=(250,2300),attack=.003)
    # Only small contact sounds during the brace; don't pre-play the hit.
    for at,gain in ((2.91,.045),(3.23,.083),(3.36,.062),(3.49,.043),(3.62,.039)):
        layer(at,.11,gain,band=(420,1900),attack=.009)
    return (.68*np.tanh(mix/.68)).astype(np.float32)
