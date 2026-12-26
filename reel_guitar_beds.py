"""Original sample-free, guitar-led rock battle bed."""

from functools import lru_cache
from math import ceil, tau

import numpy as np


_ROCK_BPM = 124
_SLOTS = 8  # eighth notes in a straight 4/4 bar

# (eighth-note slot, MIDI root, length in slots, palm-muted)
# E5–G5–A5 call, E5–D5–E5 answer. The same pickup rhythm fixes the
# listener's bearings before the longer, more open lift.
_CALL = ((0, 40, 2.5, False), (3, 40, .85, True),
         (4, 43, 1.8, False), (6, 45, 1.55, False))
_ANSWER = ((0, 40, 2.5, False), (3, 38, .85, True),
           (4, 40, 3.3, False))
_TURN = ((0, 40, 2.5, False), (3, 40, .85, True),
         (4, 43, 1.8, False), (6, 38, 1.55, False))
_LIFT_C = ((0, 48, 3.55, False), (4, 43, 3.6, False))
_LIFT_D = ((0, 38, 3.55, False), (4, 45, 1.8, False), (6, 45, 1.65, False))
_LIFT_HOME = ((0, 43, 3.55, False), (4, 40, 3.5, False))
_ROCK_FORM = (
    _CALL, _ANSWER, _CALL, _TURN,
    _LIFT_C, _LIFT_D, _LIFT_C, _LIFT_HOME,
    _CALL, _ANSWER, _CALL, _TURN,
)


def _hz(note):
    return 440. * 2. ** ((note - 69) / 12.)


def _string(t, midi, muted, phase, detune):
    """A picked string: sharp attack, dispersive partials, and fret damping."""
    hz = _hz(midi) * (1 + detune)
    p = tau * hz * (t + .00062 * (1 - np.exp(-t / .011))) + phase
    body = np.zeros_like(t)
    for harmonic in range(1, min(22, int(5800 / hz)) + 1):
        dispersion = 1 + .000009 * harmonic**2
        pick = .78 + .22 * np.cos(harmonic * 1.12)
        fade = np.exp(-(harmonic**.74) * t / (.083 if muted else .51))
        body += pick * fade * np.sin(harmonic * p * dispersion) / harmonic**.86
    return body


def _amp(note, count, rate, muted):
    t = np.arange(count, dtype=np.float64) / rate
    a = _string(t, note, muted, .03, -.0011)
    b = _string(t, note, muted, .21, .0016)
    if not muted:
        # One combined power chord into each mild amp, not two competing leads.
        a += .52 * _string(t, note + 7, False, .17, .0007)
        b += .52 * _string(t, note + 7, False, .42, -.0011)
        a += .20 * _string(t, note + 12, False, .10, 0.)
    onset = np.clip(t / .003, 0, 1)
    out = .68 * np.tanh(2.45 * (a + .023) * onset) + .32 * np.tanh(2.05 * b * onset)
    # Cabinet rolloff, retain body and definition on phones.
    f = np.fft.rfftfreq(count, 1 / rate)
    cab = (f * f / (f * f + 105**2)) / np.sqrt(1 + (f / 3490)**6)
    cab *= 1 - .20 * np.exp(-.5 * ((f - 520) / 205)**2)
    eq = np.fft.irfft(np.fft.rfft(out) * cab, n=count)
    body = np.exp(-t / (.092 if muted else .59))
    end = np.clip((count / rate - t) / (.013 if muted else .024), 0, 1)
    return (eq * onset * body * end).astype(np.float32)


def _kit(rate):
    rng = np.random.default_rng(9127)

    def sample(seconds, synth):
        t = np.arange(round(seconds * rate), dtype=np.float64) / rate
        noise = rng.uniform(-1., 1., size=len(t))
        env = np.clip(t / .0015, 0, 1) * np.clip((seconds - t) / .013, 0, 1)
        return (synth(t, noise) * env).astype(np.float32)

    return {
        "kick": sample(.18, lambda t, n:
                       (.77 * np.sin(tau * (56*t + 1.85*(1-np.exp(-t/.020))))
                        + .25 * np.sin(tau * (110*t + .9*(1-np.exp(-t/.018)))))
                       * np.exp(-t/.046)
                       + .22 * n * np.exp(-t/.004)),
        "snare": sample(.19, lambda t, n:
                        (.58*n + .29*np.diff(n, prepend=0))*np.exp(-t/.053)
                        + .56*np.sin(tau*192*t)*np.exp(-t/.048)
                        + .13*np.sin(tau*325*t)*np.exp(-t/.027)),
        "hat": sample(.086, lambda t, n:
                      (.56*np.diff(n, prepend=0)
                       + .24*np.sin(tau*5713*t)*np.sin(tau*3877*t))*np.exp(-t/.026)),
        "ride": sample(.31, lambda t, n:
                       (.29*np.diff(n, prepend=0)
                        + .40*np.sin(tau*3119*t)*np.sin(tau*1871*t))*np.exp(-t/.106)),
    }


def guitar_battle(bus, rate, intro, finish, track="rock"):
    """Add the rock arrangement on one grid, leaving both bookends unchanged."""
    if track != "rock":
        raise ValueError(f"Unknown guitar battle track: {track!r}")
    start, stop = round(intro * rate), round(finish * rate)
    if stop <= start:
        return
    dt = 30 / _ROCK_BPM
    music = np.zeros(stop - start, dtype=np.float32)
    samples = _kit(rate)

    @lru_cache(maxsize=80)
    def guitar(note, slots, muted):
        return _amp(note, max(2, round(slots * dt * rate)), rate, muted)

    @lru_cache(maxsize=80)
    def bass(note, slots):
        count = max(2, round(slots * dt * rate))
        t = np.arange(count, dtype=np.float32) / rate
        p = tau * _hz(note - 12) * t
        env = np.clip(t / .004, 0, 1) * np.clip((count/rate - t) / .020, 0, 1)
        out = .50*np.sin(p) + .29*np.sin(2*p) + .15*np.sin(3*p) + .10*np.sin(5*p)
        return out * env * np.exp(-t / .65)

    def place(slot, data, gain):
        i = round(slot * dt * rate)
        n = min(len(data), len(music) - i)
        if n > 0:
            music[i:i+n] += gain * data[:n]

    for bar in range(ceil(len(music) / (_SLOTS * dt * rate))):
        at = bar * _SLOTS
        section = bar % len(_ROCK_FORM)
        lifted = 4 <= section < 8
        for j in range(_SLOTS):
            place(at + j, samples["hat"], .081 if j % 2 == 0 else .051)
        for j in (2, 6):  # snare makes beats two and four unmistakable
            place(at + j, samples["snare"], .31)
        if section in (0, 4, 8):
            place(at, samples["ride"], .13)
        for j, note, slots, muted in _ROCK_FORM[section]:
            # Kick, bass, and guitar share the exact same onset. Leave the
            # snare-only beats and riff gaps empty rather than layering fills.
            downbeat = j == 0
            place(at + j, samples["kick"], .33 if downbeat else (.18 if muted else .24))
            place(at + j, bass(note, slots), .195 if downbeat else .153)
            gain = .415 if downbeat or lifted else (.31 if muted else .385)
            place(at + j, guitar(note, slots, muted), gain)

    shaped = .55 * np.tanh(music / .61)
    tail = min(len(music), round(.060 * rate))
    if tail:
        shaped[-tail:] *= np.linspace(1, 0, tail, dtype=np.float32)
    bus[start:stop] += shaped
