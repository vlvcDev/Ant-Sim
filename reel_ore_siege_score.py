"""Original Ore Siege music: a quick hook, a sparse march, and a fanfare."""

from math import ceil

import numpy as np

from reel_electro import ELECTRO_TRACKS, electro_battle

# Keep the approved battle phrase independent of the opening and finale.
BATTLE_MOTIF = (62,65,64,69)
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

    def brass(self, at, midi, seconds, gain, *, until=None, attack=.035):
        target,t,tail = self._span(at,seconds,until)
        phase = 2*np.pi*_hz(midi)*t
        bloom = np.clip(t/.18,0.,1.)
        voice = (.70*np.sin(phase) + (.21+.13*bloom)*np.sin(2*phase)
                 + .17*np.sin(3*phase) + .10*np.sin(4*phase)
                 + .17*np.sin(phase*1.004))
        shape = np.clip(t/attack,0.,1.)*np.clip((seconds-t)/.22,0.,1.)
        target += gain*voice*shape*tail

    def drum(self, at, gain, *, until=None, high=False):
        seconds = .095 if high else .23
        target,t,tail = self._span(at,seconds,until)
        hz = 395 if high else 142
        ph = 2*np.pi*(hz*t+hz*.54*.075*(1.-np.exp(-t/.075)))
        strike = np.sin(ph)+.42*np.sin(2.42*ph)*np.exp(-t/.045)
        target += gain*np.clip(t/.005,0.,1.)*tail*np.exp(-5*t/seconds)*strike


def ore_siege_score(bus, rate, intro, finish, *, track="march"):
    """Write the score only. Cue mixing and cutaway splices remain separate."""
    s = _Score(bus,rate)
    # Two short, syncopated calls. The first note and downbeat arrive
    # together, rather than opening on several tenths of silence.
    for at,pitch,length,gain in ((.025,74,.27,.19),(.20,77,.22,.14),
                                  (.36,81,.33,.17),(.60,79,.38,.13),
                                  (1.17,69,.31,.15),(1.35,72,.23,.14),
                                  (1.53,74,.50,.19),(1.91,77,.41,.13),
                                  (2.33,76,.36,.10)):
        s.pluck(at,pitch,length,gain,until=intro)
    for at,notes in ((.026,(50,57,65)),(.59,(46,58,65)),
                     (1.17,(48,55,64)),(1.53,(50,57,65)),(2.34,(45,57,64))):
        for pitch in notes:
            s.pluck(at,pitch,.39,.065 if pitch>=55 else .13,until=intro,soft=True)
    for at,gain,high in ((.025,.17,False),(.36,.09,True),(.60,.12,False),
                         (1.17,.14,False),(1.53,.11,True),(2.06,.066,True),
                         (2.37,.076,False),(2.65,.043,True)):
        s.drum(at,gain,until=intro,high=high)
    # Four minor-key harmonies, with some bars left deliberately unfilled.
    # The melody shows up briefly every eight bars rather than looping on top.
    if track in ELECTRO_TRACKS:
        electro_battle(bus,rate,intro,finish,track)
    elif track == "rock":
        from reel_guitar_beds import guitar_battle
        guitar_battle(bus,rate,intro,finish,track)
    elif track == "neoclassical":
        from reel_neoclassical import neoclassical_battle
        neoclassical_battle(bus,rate,intro,finish)
    elif track == "jungle":
        from reel_jungle import jungle_battle
        jungle_battle(bus,rate,intro,finish)
    elif track == "dnb":
        from reel_dnb import dnb_battle
        dnb_battle(bus,rate,intro,finish)
    elif track in ("fault-step", "glass-circuit", "redline"):
        from reel_minimal_breaks import minimal_break_battle
        minimal_break_battle(bus,rate,intro,finish,track)
    elif track == "trip-hop":
        from reel_trip_hop import trip_hop_battle
        trip_hop_battle(bus,rate,intro,finish)
    elif track == "march":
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
                for beat,pitch in zip((.53,1.09,1.81,2.7),BATTLE_MOTIF):
                    s.pluck(at+MARCH_BEAT*beat,pitch,.46,.047,until=finish,soft=True)

    else:
        raise ValueError(f"Unknown Ore Siege battle bed: {track!r}")

    # Separate victory fanfare. A climbing answer and drum pickup make
    # room for the held major chord on the flagpole's visible settle.
    at = finish
    for offset,notes in ((.04,(50,57,62)),(.54,(55,62,67)),(1.17,(57,64,73))):
        for pitch in notes:
            s.bow(at+offset,pitch,.98,.074 if pitch<60 else .058)
    for offset,pitch,length,gain in ((.09,62,.34,.145),(.29,69,.35,.145),
                                      (.54,71,.40,.181),(.84,74,.38,.164),
                                      (1.20,76,.34,.154),(1.49,73,.33,.154),
                                      (1.77,69,.25,.122)):
        s.brass(at+offset,pitch,length,gain,until=at+FLAG_CHORD_AT)
    for offset,gain,high in ((.04,.17,False),(.55,.12,False),(1.18,.11,False),
                             (1.55,.052,True),(1.71,.074,True),(1.87,.10,True)):
        s.drum(at+offset,gain,high=high)
    at += FLAG_CHORD_AT
    s.drum(at,.22)
    for pitch,gain in ((38,.090),(50,.105),(57,.075),(62,.084),(66,.095),(74,.12),(78,.10)):
        s.pluck(at,pitch,1.66,gain)
    for pitch,gain in ((50,.086),(57,.075),(62,.093),(66,.102),(69,.085),(74,.144)):
        s.brass(at,pitch,1.72,gain,attack=.068)
    s.pluck(at+.52,81,.92,.095,soft=True)
    # Leave headroom for the last battle cue to ring into the reveal.
    bus[round(finish*rate):] *= .76
