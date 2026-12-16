"""Original Ore Siege music: a small motif, a sparse march, and a reprise."""

from math import ceil

import numpy as np

# D–F–E–A in the opening; F sharp lifts the same shape in the victory.
OPENING = (62,65,64,69)
VICTORY = (62,66,64,69)
MARCH_BEAT = .60
FLAG_CHORD_AT = 2.07  # first 30 fps frame after the pole reaches full height


def _hz(midi):
    return 440.*2.**((midi-69)/12.)


class _Score:
    def __init__(self, bus, rate):
        self.bus, self.rate = bus, rate

    def _span(self, at, seconds, until):
        start = round(at*self.rate)
        stop = min(len(self.bus),round((at+seconds)*self.rate))
        if until is not None:
            stop = min(stop,round(until*self.rate))
        n = max(0,stop-start)
        t = np.arange(n,dtype=np.float32)/self.rate
        tail = np.clip((n/self.rate-t)/.028,0.,1.)
        return self.bus[start:start+n],t,tail

    def pluck(self, at, midi, seconds, gain, *, until=None, soft=False):
        target,t,tail = self._span(at,seconds,until)
        phase = 2*np.pi*_hz(midi)*t
        attack = np.minimum(t/(.015 if soft else .007),1.)
        ring = np.sin(phase+.17*np.exp(-t/.10)*np.sin(2.01*phase))
        ring += .29*np.sin(2*phase)*np.exp(-t/.22)
        ring += (.09 if soft else .19)*np.sin(4.08*phase)*np.exp(-t/.100)
        target += gain*attack*tail*np.exp(-2.65*t/seconds)*ring

    def bow(self, at, midi, seconds, gain, *, until=None):
        target,t,tail = self._span(at,seconds,until)
        f = _hz(midi)
        phase = 2*np.pi*f*t
        # Slightly detuned voices avoid a sterile, perfectly static hum.
        signal = (.54*np.sin(phase+.13*np.sin(t*24.))
                  + .35*np.sin(phase*1.003) + .19*np.sin(2*phase))
        env = np.clip(t/.28,0.,1.)*np.clip((seconds-t)/.38,0.,1.)
        target += gain*signal*env*tail

    def drum(self, at, gain, *, until=None, high=False):
        seconds = .095 if high else .23
        target,t,tail = self._span(at,seconds,until)
        hz = 395 if high else 142
        ph = 2*np.pi*(hz*t+hz*.54*.075*(1.-np.exp(-t/.075)))
        strike = np.sin(ph)+.42*np.sin(2.42*ph)*np.exp(-t/.045)
        target += gain*np.clip(t/.005,0.,1.)*tail*np.exp(-5*t/seconds)*strike


def ore_siege_score(bus, rate, intro, finish):
    """Write the score only. Cue mixing and cutaway splices remain separate."""
    s = _Score(bus,rate)
    for at,pitch,gain in zip((.20,.61,1.16,1.86),OPENING,(.16,.125,.113,.143)):
        s.pluck(at,pitch,.91,gain,until=intro)
        s.pluck(at+.105,pitch,.62,.032,until=intro,soft=True)
    s.bow(.16,50,2.65,.034,until=intro)
    s.bow(.49,57,2.39,.019,until=intro)
    # Four minor-key harmonies, with some bars left deliberately unfilled.
    # The melody shows up briefly every eight bars rather than looping on top.
    chords = ((38,50,57,65),(34,50,53,62),(43,50,58,65),(33,45,52,62))
    bar = 4*MARCH_BEAT
    for i in range(max(0,ceil((finish-intro)/bar))):
        at = intro+i*bar
        bass,low,fifth,color = chords[i%len(chords)]
        s.bow(at+.06,low,1.98,.033 if i%4 in (0,2) else .022,until=finish)
        s.bow(at+.41,fifth,1.62,.019,until=finish)
        s.pluck(at,bass+12,.52,.070,until=finish,soft=True)
        s.drum(at,.088,until=finish)
        s.pluck(at+MARCH_BEAT*2.04,bass,.56,.060,until=finish,soft=True)
        if i%4!=3:
            s.drum(at+MARCH_BEAT*2.04,.057,until=finish)
        if i%4 in (1,2):
            s.drum(at+MARCH_BEAT*3.1,.035,until=finish,high=True)
            s.pluck(at+MARCH_BEAT*1.55,color,.40,.045,until=finish,soft=True)
        if i%8==4:
            for beat,pitch in zip((.53,1.09,1.81,2.7),OPENING):
                s.pluck(at+MARCH_BEAT*beat,pitch,.46,.047,until=finish,soft=True)

    # Quiet entry, bright reprise as the pennant rises, full harmony as it locks.
    for at,pitch,gain in zip((.18,.60,1.10,1.63),VICTORY,(.14,.14,.12,.17)):
        s.pluck(finish+at,pitch,1.23,gain)
    s.bow(finish+.21,50,2.86,.067)
    s.bow(finish+.62,57,2.70,.047)
    s.bow(finish+1.03,61,1.0,.024)
    at = finish+FLAG_CHORD_AT
    s.drum(at,.155)
    for pitch,gain in ((50,.081),(57,.044),(62,.064),(66,.070),(69,.077)):
        s.pluck(at,pitch,1.68,gain)
    s.bow(at,66,1.65,.057)
    s.bow(at,69,1.65,.036)
