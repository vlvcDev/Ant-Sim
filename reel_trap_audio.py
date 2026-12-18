"""Original Foley for the fictional Trapped Nest cutaway and impact."""

import numpy as np

TRAP_CUES = frozenset(("trapped-nest",))


def _layers(rate, seconds, seed):
    mix = np.zeros(round(rate*seconds),dtype=np.float32)
    rng = np.random.default_rng(seed)

    def add(at, length, gain, *, bands=None, pitch=None, end_pitch=None,
            attack=.003, release=.016, decay=4., inharmonic=.25):
        start = round(at*rate)
        n = min(round(length*rate),len(mix)-start)
        if n <= 0:
            return
        t = np.arange(n,dtype=np.float32)/rate
        if bands is not None:
            noise = rng.standard_normal(n,dtype=np.float32)

            def smooth(hz):
                k = max(1,round(.44*rate/hz)) | 1
                return np.convolve(noise,np.full(k,1/k,dtype=np.float32),
                                   mode="full")[k//2:k//2+n]

            body = smooth(bands[1])-smooth(bands[0])
            body /= max(.001,float(np.sqrt(np.mean(body**2))))
        else:
            slope = ((end_pitch if end_pitch is not None else pitch)-pitch)/length
            phase = 2*np.pi*(pitch*t+.5*slope*t*t)
            body = np.sin(phase)+inharmonic*np.sin(2.73*phase)
        env = np.minimum(t/attack,1.)*np.clip((length-t)/release,0.,1.)
        mix[start:start+n] += gain*body*env*np.exp(-decay*t/length)

    return mix,add


def trapped_nest_cue(kind, rate):
    if kind not in TRAP_CUES:
        raise ValueError(f"Unknown Trapped Nest cue: {kind}")
    mix,add = _layers(rate,1.18,8301)
    # A sharp, contained crack with a short thump, not the cave-in's long
    # rolling rockfall. The mids give the little blast weight on a phone.
    add(0.,.102,.34,bands=(600,4500),attack=.0015,decay=4.8)
    add(.006,.35,.46,pitch=154,end_pitch=52,attack=.005,decay=3.9)
    add(.012,.25,.24,bands=(150,930),attack=.006)
    add(.034,.39,.19,pitch=321,end_pitch=128,attack=.007,decay=4.9)
    # A glassy release and little reflections suggest a mineral chamber.
    add(.084,.48,.055,pitch=1110,end_pitch=775,attack=.009,inharmonic=.45)
    for at,gain,hz in ((.18,.075,720),(.31,.052,960),(.48,.033,535),(.60,.023,684)):
        add(at,.082,gain,bands=(670,3300),attack=.002)
        add(at+.005,.12,gain*.55,pitch=hz,end_pitch=hz*.72)
    add(.21,.96,.035,bands=(130,860),attack=.061,decay=3.)
    return (.74*np.tanh(mix/.74)).astype(np.float32)


def trapped_nest_build_up(rate, seconds):
    mix,add = _layers(rate,seconds,2249)
    # Feet are close and dry in the approach; the trigger is aligned with
    # the first amber fracture in the macro shot (1.56 + .57 seconds).
    for at,gain in ((.20,.050),(.39,.041),(.56,.069),(.76,.052),(.94,.073),
                    (1.13,.055),(1.31,.043),(1.82,.041)):
        add(at,.082,gain,bands=(580,2600))
    add(2.13,.085,.23,bands=(810,5100),attack=.0014)
    add(2.144,.15,.11,pitch=432,end_pitch=172)
    add(2.26,.35,.065,bands=(100,590),attack=.022)
    # The glowing crack snakes down the cutaway, ending before the live blast.
    add(2.67,1.04,.087,pitch=163,end_pitch=370,attack=.57,release=.13,decay=.31)
    add(2.73,.96,.062,pitch=513,end_pitch=850,attack=.61,release=.15,decay=.42)
    for at in (2.77,3.02,3.24,3.42,3.56):
        add(at,.095,.069,bands=(1500,6200),attack=.002)
    return mix
