"""Original rock and technical death metal cues synthesized without samples."""

from functools import lru_cache
from math import ceil, tau

import numpy as np


def _hz(note):
    return 440. * 2. ** ((note-69)/12)


def _string(t, midi, muted, phase, detune):
    """A picked string: narrow attack, dispersive partials, and fret damping."""
    hz = _hz(midi)*(1+detune)
    p = tau*hz*(t+.0011*(1-np.exp(-t/.012))) + phase
    body = np.zeros_like(t)
    for harmonic in range(1, min(24, int(5800/hz))+1):
        dispersion = 1+(.000013*harmonic**2)
        pick = .78+ .22*np.cos(harmonic*1.12)
        fade = np.exp(-(harmonic**.75)*t/(.055 if muted else .43))
        body += pick*fade*np.sin(harmonic*p*dispersion)/harmonic**.8
    return body


def _amp(note, count, rate, muted, power, lead):
    t = np.arange(count,dtype=np.float64)/rate
    a = _string(t,note,muted,.03,-.0018)
    b = _string(t,note,muted,.21,.0025)
    if power:
        # Distort a fifth/open octave as a real power-chord, not separate synths.
        a += .61*_string(t,note+7,muted,.17,.0007)
        b += .61*_string(t,note+7,muted,.42,-.0011)
        if not muted:
            a += .20*_string(t,note+12,False,.10,0.)
    if lead:
        # Slight late vibrato reinforcement under the single picked line.
        hz = _hz(note)
        a += .21*np.sin(tau*hz*t + .34*np.clip((t-.045)/.14,0,1)*np.sin(tau*5.6*t))
    onset = np.clip(t/.004,0,1)
    out = (.56*np.tanh(3.9*(a+.035)*onset)+.44*np.tanh(3.1*(b-.055)*onset))
    # A cabinet rolloff and low-mid notch keep the tone guitar-like and phone-sized.
    f = np.fft.rfftfreq(count,1/rate)
    cab = (f*f/(f*f+115**2))/np.sqrt(1+(f/3720)**6)
    cab *= 1-.39*np.exp(-.5*((f-520)/205)**2)
    eq = np.fft.irfft(np.fft.rfft(out)*cab,n=count)
    body = np.exp(-t/(.075 if muted else (.68 if lead else .42)))
    end = np.clip((count/rate-t)/(.010 if muted else .024),0,1)
    return (eq*onset*body*end).astype(np.float32)


def _kit(rate, metal):
    rng = np.random.default_rng(1037 if metal else 9127)

    def sample(seconds, synth):
        t = np.arange(round(seconds*rate),dtype=np.float64)/rate
        noise = rng.uniform(-1.,1.,size=len(t))
        envelope = np.clip(t/.0015,0,1)*np.clip((seconds-t)/.013,0,1)
        return (synth(t,noise)*envelope).astype(np.float32)

    return {
        "kick": sample(.22,lambda t,n: (.75*np.sin(tau*(48*t+2.6*(1-np.exp(-t/.018))))
                     +.29*np.sin(tau*(104*t+2.9*(1-np.exp(-t/.025)))))*np.exp(-t/.051)
                     +(.25 if metal else .15)*np.sin(tau*2600*t)*np.exp(-t/.005)),
        "snare": sample(.24,lambda t,n: (.65*n+.20*np.diff(n,prepend=0))*np.exp(-t/.073)
                     +.44*np.sin(tau*192*t)*np.exp(-t/.033)
                     +.14*np.sin(tau*325*t)*np.exp(-t/.027)),
        "hat": sample(.09,lambda t,n: (.56*np.diff(n,prepend=0)
                     +.24*np.sin(tau*5713*t)*np.sin(tau*3877*t))*np.exp(-t/.026)),
        "ride": sample(.34,lambda t,n: (.34*np.diff(n,prepend=0)
                     +.44*np.sin(tau*3119*t)*np.sin(tau*1871*t))*np.exp(-t/.122)),
        "tom": sample(.21,lambda t,n: (.76*np.sin(tau*(89*t+3.0*(1-np.exp(-t/.05))))
                     +.23*n*np.exp(-t/.013))*np.exp(-t/.059)),
    }


def guitar_battle(bus, rate, intro, finish, track):
    """Add an original battle arrangement while leaving the bookends alone."""
    if track not in {"tech-death","rock"}:
        raise ValueError(f"Unknown guitar battle track: {track!r}")
    start, stop = round(intro*rate),round(finish*rate)
    if stop <= start:
        return
    metal = track == "tech-death"
    beat = 60/(182 if metal else 128)
    dt = beat/4
    music = np.zeros(stop-start,dtype=np.float32)
    samples = _kit(rate,metal)

    @lru_cache(maxsize=128)
    def guitar(note, ticks, muted, fifth, lead):
        return _amp(note,max(2,round(ticks*dt*rate)),rate,muted,fifth,lead)

    def place(at, data, gain):
        i = round(at*rate)
        n = min(len(data),len(music)-i)
        if n>0:
            music[i:i+n] += gain*data[:n]

    def drum(at, name, gain):
        place(at,samples[name],gain)

    def fret(at, note, length, gain, mode="open"):
        place(at,guitar(note,length,mode=="mute",mode!="lead",mode=="lead"),gain)

    def bass(at, note, length, gain):
        t = np.arange(round(length*dt*rate),dtype=np.float32)/rate
        p = tau*_hz(note)*t
        env = np.clip(t/.007,0,1)*np.clip((length*dt-t)/.022,0,1)*np.exp(-t/.54)
        place(at,env*(.56*np.sin(p)+.29*np.sin(2*p)+.15*np.sin(3*p)),gain)

    if metal:
        # Uneven 7/8 (3+2+2) pedal riff, followed by a four-beat release.
        main = ((0,40),(1,40),(2,41),(3,40),(4,46),(5,45),(6,40),
                (7,40),(8,43),(9,41),(10,40),(11,40),(12,39),(13,40))
        answer = ((0,40),(1,40),(2,43),(3,40),(4,46),(5,45),(6,40),
                  (7,41),(8,40),(9,38),(10,40),(11,40),(12,41),(13,39))
        release = ((0,40),(3,41),(6,43),(8,46),(10,45),(13,40),(15,40))
        step = 0
        bar = 0
        while step*dt<len(music)/rate:
            section = bar%8
            open_bar = section in (3,7)
            length = 16 if open_bar else 14
            at = step*dt
            riff = release if open_bar else (main if section%2==0 else answer)
            for j,n in riff:
                accent = j in (0,6,10)
                fret(at+j*dt,n,1.9 if open_bar and j<13 else .91,
                     .48 if accent else .37,"open" if open_bar else "mute")
                if accent or open_bar:
                    bass(at+j*dt,n-12,1.6 if open_bar else 1.,.18)
            if section in (1,2,4,5):
                for j in range(length):
                    drum(at+j*dt,"kick",.195 if j in (0,6,10) else .129)
                    if j%4==2:
                        drum(at+j*dt+.002,"snare",.178)
                    elif j%2==0:
                        drum(at+j*dt,"hat",.075)
            else:
                for j in ((0,3,6,8,10,13,14,15) if open_bar else (0,1,4,6,7,10,11,13)):
                    drum(at+j*dt,"kick",.24 if j in (0,6,10) else .17)
                for j in ((4,12) if open_bar else (3,8,12)):
                    drum(at+j*dt,"snare",.195)
                for j in range(0,length,2):
                    drum(at+j*dt,"hat",.105 if j%4==0 else .068)
            if section in (0,3,4,7):
                drum(at,"ride",.105)
            if open_bar:
                # Short contrasting upper-register answer; chord tones, no run of random notes.
                for j,n in ((2,64),(5,65),(9,67),(12,64)):
                    fret(at+j*dt,n,2.65,.19,"lead")
            step += length
            bar += 1
    else:
        # Straight backbeat and a recurring open E5–G5–A5 guitar hook.
        chords = (
            ((0,40,5.2),(7,43,2.8),(11,45,3.8)),
            ((0,40,3.1),(5,40,1.8),(8,43,2.8),(12,38,3.1)),
            ((0,40,5.2),(7,43,2.8),(11,45,3.8)),
            ((0,43,3.4),(5,38,2.8),(9,45,4.4),(15,47,.95)),
        )
        refrain = (
            ((0,40,6.8),(8,43,6.8)), ((0,45,6.8),(9,38,6.2)),
            ((0,40,6.8),(8,43,6.8)), ((0,45,6.8),(9,47,6.2)),
        )
        for bar in range(ceil(len(music)/(16*dt*rate))):
            at = bar*16*dt
            section = bar%12
            open_up = section in (4,5,6,7)
            pattern = (refrain if open_up else chords)[section%4]
            for j,n,length in pattern:
                fret(at+j*dt,n,length,.43 if j==0 else .36)
                bass(at+j*dt,n-12,length+.25,.169)
            if open_up:
                for j,n in (((2,67),(7,64),(10,67),(13,71)) if section%2==0 else
                            ((1,69),(5,64),(10,62),(13,66))):
                    fret(at+j*dt,n,2.4,.173,"lead")
            elif section in (1,3,9,11):
                for j,n in ((3,64),(7,67),(10,64)):
                    fret(at+j*dt,n,1.8,.141,"lead")
            for j in ((0,6,8,11) if section%2==0 else (0,3,8,10,14)):
                drum(at+j*dt,"kick",.269 if j in (0,8) else .2)
            for j in (4,12):
                drum(at+j*dt+.003,"snare",.23)
            for j in range(0,16,2):
                drum(at+j*dt+(.004 if j%4 else 0),"ride" if open_up else "hat",
                     .10 if j%4==0 else .065)
            if section in (0,4,8):
                drum(at,"ride",.135)
            if section in (3,7,11):
                for j,g in ((13,.13),(14,.17),(15,.195)):
                    drum(at+j*dt,"tom",g)

    shaped = .55*np.tanh(music/.61)
    tail = min(len(music),round(.060*rate))
    if tail:
        shaped[-tail:] *= np.linspace(1,0,tail,dtype=np.float32)
    bus[start:stop] += shaped
