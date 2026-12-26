"""Procedural stone Foley for the cave-in, independent of simulation RNG."""

import numpy as np

CAVE_IN_CUES = frozenset(("ceiling-crack", "collapse"))


def _track(rate, seconds, seed):
    mix = np.zeros(round(rate*seconds), dtype=np.float32)
    rng = np.random.default_rng(seed)

    def add(at, length, gain, color, *, hz=0., end_hz=None, attack=.004, decay=4.):
        start = round(at*rate)
        n = min(round(length*rate), len(mix)-start)
        if n <= 0:
            return
        t = np.arange(n, dtype=np.float32)/rate
        if hz:
            slope = ((end_hz if end_hz is not None else hz)-hz)/length
            phase = 2*np.pi*(hz*t+.5*slope*t*t)
            raw = np.sin(phase)+.32*np.sin(2.13*phase)+.13*np.sin(3.71*phase)
        else:
            low,high = color

            def smooth(cutoff):
                width = max(1, round(.44*rate/cutoff)) | 1
                return np.convolve(noise, np.full(width,1/width,dtype=np.float32),
                                   mode="full")[width//2:width//2+n]

            noise = rng.standard_normal(n, dtype=np.float32)
            raw = smooth(high)-smooth(low)
            raw /= max(float(np.sqrt(np.mean(raw**2))), .01)
        env = np.minimum(t/attack,1.)*np.exp(-decay*t/length)
        env *= np.clip((length-t)/.020,0.,1.)
        mix[start:start+n] += gain*raw*env

    return mix,add,rng


def cave_in_cue(kind, rate):
    if kind == "ceiling-crack":
        mix,add,_ = _track(rate,.84,754)
        # Three dry fractures, not a warning beep.
        for at, gain, hz in ((0.,.12,880.),(.27,.081,1240.),(.47,.105,710.)):
            add(at,.095,gain,(780,3700),attack=.002)
            add(at+.004,.088,gain*.38,None,hz=hz,end_hz=hz*.62)
        add(.12,.66,.033,(100,470),attack=.17,decay=2.)
        return mix
    if kind != "collapse":
        raise ValueError(f"Unknown cave-in cue: {kind}")
    mix,add,rng = _track(rate,1.84,901)
    # The first crack reads above the music on small speakers. The two
    # descending voices underneath give it mass without relying on sub-bass.
    add(0.,.17,.29,(500,4200),attack=.002)
    add(.008,.81,.53,None,hz=119,end_hz=38,attack=.009,decay=3.6)
    add(.020,.51,.28,None,hz=285,end_hz=133,attack=.011)
    add(.035,1.38,.20,(76,640),attack=.025,decay=3.)
    for at, gain in ((.14,.16),(.25,.23),(.39,.13),(.61,.11),(.80,.078),(1.02,.052)):
        add(at,.22,gain,(210,2100),attack=.004)
        hz = float(rng.uniform(125,260))
        add(at+.006,.24,gain*.8,None,hz=hz,end_hz=hz*.44)
    # The smaller rock chips thin out into silence instead of ending abruptly.
    for at in sorted(rng.uniform(.24,1.55,23)):
        add(at,.10,.044*(1.-at/1.85),(830,3600),attack=.002,decay=5.)
    return mix


def cave_in_build_up(rate, seconds):
    mix,add,_ = _track(rate,seconds,426)
    add(.52,3.13,.074,(72,590),attack=.78,decay=.46)
    add(.94,2.72,.064,None,hz=62,end_hz=89,attack=.49,decay=.6)
    for at, gain in ((.70,.043),(1.23,.060),(1.80,.071),(2.12,.097),
                     (2.44,.11),(2.68,.13),(2.87,.16),(3.03,.19),(3.17,.20),(3.27,.24)):
        add(at,.145,gain,(480,3200),attack=.002)
    add(2.56,1.12,.19,(115,1120),attack=.55,decay=.70)
    # Drop to a short silence; the in-match impact supplies the real crash.
    n = len(mix)
    x = np.arange(n,dtype=np.float32)/rate
    mix *= np.clip((seconds-.20-x)/.18,0.,1.)
    return mix
