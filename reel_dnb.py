"""Cave Pressure: an original, sample-free minimal drum-and-bass-inspired battle bed."""
from functools import lru_cache
from math import ceil, tau
import numpy as np

_BPM = 174
_STEP = 60 / _BPM / 4
_BAR = 16 * _STEP
_DROP_BAR = 2

# C minor: i – bVI – iv – V7. Sustained chords behind the drums.
_HARMONY = (
    (60, 63, 67),
    (56, 60, 63),
    (53, 56, 60),
    (55, 59, 62, 65),
)


def _hz(n):
    return 440 * 2 ** ((n - 69) / 12)


def _env(t, length, attack, release):
    return np.clip(t / attack, 0., 1.) * np.clip((length - t) / release, 0., 1.)


def _kick(t):
    p = tau * (53 * t + 136 * .018 * (-np.expm1(-t / .018)))
    body = np.tanh(1.5 * np.sin(p)) * np.exp(-t / .052)
    return body + .26 * np.sin(tau * 2300 * t) * np.exp(-t / .005)


def _snare(t, raw, mids, highs):
    p = tau * (181 * t + 44 * .019 * (-np.expm1(-t / .019)))
    body = (.64 * np.sin(p) + .15 * np.sin(1.67 * p)) * np.exp(-t / .039)
    crack = .62 * np.tanh(1.4 * mids) * np.exp(-t / .051)
    top = .34 * np.tanh(highs) * np.exp(-t / .013)
    room = .10 * raw * np.exp(-t / .092)
    return np.tanh(1.1 * (body + crack + top + room))


def _hat(t, highs, opened):
    metallic = .17 * np.sin(tau * 4463 * t) * np.sin(tau * 2711 * t)
    return (.68 * np.tanh(1.25 * highs) + metallic) * np.exp(
        -t / (.057 if opened else .012))


def _chord(t, note):
    p = tau * _hz(note) * t
    return (.59 * np.sin(p) + .24 * np.sin(1.003 * p + .5)
            + .16 * np.sin(2 * p) * np.exp(-t / .39))


def dnb_battle(bus, rate, intro, finish):
    """Mix the self-contained mono battle bed with exact bookend boundaries."""
    start = max(0, round(intro * rate))
    stop = min(len(bus), round(finish * rate))
    count = stop - start
    if count < 2:
        return
    kit, music = (np.zeros(count, dtype=np.float32) for _ in range(2))
    duck = np.ones(count, dtype=np.float32)

    @lru_cache(maxsize=24)
    def drum(kind, variant=0):
        length = {"kick": .155, "snare": .20, "hat": .066, "open": .145,
                  "crash": .34, "riser": _BAR * .47}[kind]
        n = max(2, round(length * rate))
        t = np.arange(n, dtype=np.float32) / rate
        local = np.random.default_rng(1740 + 41 * variant + {
            "kick": 0, "snare": 1, "hat": 2, "open": 3, "crash": 4, "riser": 5
        }[kind])
        raw = local.standard_normal(n).astype(np.float32)
        k = min(n, max(2, round(rate / 2600)))
        smooth = np.convolve(raw, np.ones(k, np.float32) / k, "same")
        m = min(n, max(2, round(rate / 730)))
        mids = smooth - np.convolve(raw, np.ones(m, np.float32) / m, "same")
        highs = raw - smooth
        if kind == "kick":
            y = _kick(t)
        elif kind == "snare":
            y = _snare(t, raw, mids, highs)
        elif kind in ("hat", "open"):
            y = _hat(t, highs, kind == "open")
        elif kind == "riser":
            x = t / length
            y = np.tanh(highs) * x ** 2
        else:
            y = (.66 * np.tanh(highs) + .33 * np.tanh(mids)) * np.exp(-t / .15)
        return (y * _env(t, n / rate, .0016, .012)).astype(np.float32)

    @lru_cache(maxsize=96)
    def voice(note, steps):
        n = max(2, round(steps * _STEP * rate))
        t = np.arange(n, dtype=np.float32) / rate
        y = _chord(t, note)
        attack, release = .060, .16
        return (y * _env(t, n / rate, attack, release)).astype(np.float32)

    def add(lane, at, sound, gain, gate=None):
        pos = round(at * rate)
        n = min(count - pos, len(sound))
        if gate is not None:
            n = min(n, round((gate - at) * rate))
        if n > 0:
            data = sound[:n]
            if n < len(sound) and gate is not None:
                tail = min(n, max(2, round(rate * .012)))
                data = data.copy()
                data[-tail:] *= np.linspace(1., 0., tail, dtype=np.float32)
            lane[pos:pos+n] += gain * data

    def hit(kind, at, gain, gate=None, variant=0):
        add(kit, at, drum(kind, variant), gain, gate)
        if kind not in ("kick", "snare"):
            return
        pos = round(at * rate)
        n = min(count - pos, max(2, round((.092 if kind == "kick" else .058) * rate)))
        if n > 0:
            t = np.arange(n, dtype=np.float32) / rate
            depth = .79 if kind == "kick" else .32
            curve = 1. - depth * np.exp(-t / (.026 if kind == "kick" else .016))
            duck[pos:pos+n] = np.minimum(duck[pos:pos+n], curve)

    def note(at, pitch, steps, gain, gate=None):
        add(music, at, voice(pitch, steps), gain, gate)

    for bar in range(ceil(count / rate / _BAR)):
        at = bar * _BAR
        tease = bar < _DROP_BAR
        phrase = bar if tease else (bar - _DROP_BAR) % 12
        h = bar % 4 if tease else phrase % 4
        harmony = _HARMONY[h]
        breakbar = not tease and phrase == 7
        gate = at + (12 * _STEP if bar == 1 else 14 * _STEP) if bar == 1 or breakbar else None
        kick_slots = (0,) if tease else (0, 10)
        for slot in kick_slots:
            hit("kick", at + slot * _STEP, .33 if tease else .49, gate)
        if not tease and phrase in (3, 11):
            hit("kick", at + 8 * _STEP, .31, gate)
        for slot in ((4,) if tease else (4, 12)):
            hit("snare", at + slot * _STEP, .31 if tease else .45, gate, bar % 3)
        if bar == 1:
            hit("snare", at + 8 * _STEP, .24, gate, 1)
            hit("snare", at + 10 * _STEP, .19, gate, 2)
            hit("snare", at + 11 * _STEP, .15, gate, 0)
            hit("riser", at + 4 * _STEP, .12, gate)
        elif not tease and phrase in (1, 5, 9, 11):
            hit("snare", at + 15.06 * _STEP, .115, gate, 2)

        for i in range(0, 16, 2):
            if tease and i not in (2, 6, 10):
                continue
            opened = i in (2, 14)
            hit("open" if opened else "hat", at + i * _STEP,
                (.103 if opened else .081 if i % 4 == 2 else .055) *
                (.72 if tease else 1.), gate, (bar + i) % 3)
        if not tease:
            for i in (7, 13, 15):
                hit("hat", at + (i + .055) * _STEP, .037, gate, i % 3)
            if phrase in (0, 8):
                hit("crash", at, .18, gate)

        for pitch in harmony:
            note(at, pitch, 14.8, .071 if tease else .048, gate)

    raw = kit + music * (.83 + .17 * duck)
    out = .58 * np.tanh(raw / .66)
    tail = min(count, max(2, round(.065 * rate)))
    out[-tail:] *= np.linspace(1., 0., tail, dtype=np.float32)
    bus[start:stop] += out
