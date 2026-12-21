"""Chitin Concerto: original D-minor battle bed, with no sample dependencies."""

from functools import lru_cache
from math import ceil, tau

import numpy as np


_BPM = 148
_BEAT = 60 / _BPM
_BAR = 4 * _BEAT

# Harmony is divided between a short, purposeful basso and plucked continuo.
# MIDI pitches: bass root, low fifth, upper chord (root/third/fifth[/seventh]).
_HARMONY = {
    "Dm": (50, 45, (62, 65, 69)),
    "Gm": (43, 50, (55, 58, 62)),
    "Bb": (46, 53, (58, 62, 65)),
    "A7": (45, 52, (57, 61, 64, 67)),
    "F": (41, 48, (57, 60, 65)),
    "C": (48, 43, (60, 64, 67)),
}
_PROGRESSION = (
    "Dm", "Gm", "Bb", "A7",
    "Dm", "F", "Gm", "A7",
    "F", "C", "Gm", "A7",
    "Dm", "Gm", "Bb", "A7",
    "Dm", "Gm", "Bb", "A7",
)
# Entries are (sixteenth position, pitch, sixteenths, weight).
# Show the full question and answer in the first four bars (6.5 s). The repeated
# long-short-long accent on beats 1–2 is the hook; faster notes answer it.
_SUBJECT = (
    ((0, 74, 3, 1.), (3, 81, 1, .81), (4, 77, 4, .96),
     (8, 76, 2, .66), (10, 77, 2, .75), (12, 74, 3, .92)),
    ((0, 79, 3, .98), (3, 86, 1, .76), (4, 82, 4, .92),
     (8, 81, 2, .61), (10, 82, 2, .72), (12, 79, 3, .86)),
    ((0, 77, 3, .99), (3, 82, 1, .76), (4, 81, 2, .86),
     (6, 79, 2, .73), (8, 77, 4, .85), (12, 74, 4, .78)),
    ((0, 76, 2, .85), (2, 81, 2, .94), (4, 79, 4, .90),
     (8, 77, 2, .66), (10, 76, 2, .72), (12, 73, 4, .88)),
)
_ANSWER = (
    _SUBJECT[0],
    ((0, 77, 3, .91), (3, 84, 1, .76), (4, 81, 4, .95),
     (8, 79, 2, .67), (10, 81, 2, .71), (12, 77, 3, .83)),
    ((0, 79, 4, .97), (4, 77, 2, .66), (6, 74, 2, .62),
     (8, 82, 4, .91), (12, 81, 2, .75), (14, 79, 2, .69)),
    ((0, 76, 4, .91), (4, 81, 2, .90), (6, 79, 2, .72),
     (8, 76, 3, .76), (11, 74, 1, .60), (12, 73, 4, .87)),
)
# An episode takes the top line down and lets the harpsichord come forward.
_EPISODE = (
    ((0, 72, 7, .80), (10, 69, 5, .72)),
    ((0, 71, 3, .69), (4, 72, 7, .77)),
    ((0, 74, 6, .80), (8, 70, 4, .76)),
    ((0, 73, 5, .76), (8, 76, 3, .79), (12, 81, 3, .86)),
)


# Following three four-bar phrases, a four-bar solo takes the spotlight.
# Written rather than randomly sampled: a D-minor broken-chord motif climbs,
# is answered in G minor, accelerates through Bb, and cadences on C# over A7.
# Half-sixteenth positions give one brief 32nd-note flourish per climax.
_SOLO_START = 12
_SOLO = (
    ((0, 74, 2, 1.), (2, 77, 1, .83), (3, 81, 1, .9),
     (4, 86, 3, 1.12), (7, 84, 1, .78), (8, 81, 1, .92),
     (9, 77, 1, .80), (10, 79, 1, .88), (11, 81, 1, .91),
     (12, 84, 1, 1.), (13, 86, 1, .86), (14, 88, 1, .86),
     (15, 89, 1, 1.)),
    ((0, 91, 3, 1.12), (3, 89, 1, .83), (4, 86, 2, 1.),
     (6, 82, 1, .85), (7, 86, 1, .9), (8, 91, 2, 1.07),
     (10, 89, 1, .83), (11, 86, 1, .84), (12, 85, 1, .77),
     (13, 86, 1, .89), (14, 82, 1, .84), (15, 79, 1, .87)),
    ((0, 82, 1, 1.), (1, 86, 1, .81), (2, 89, 1, .90),
     (3, 94, 1, .92), (4, 93, 2, 1.09), (6, 89, 1, .82),
     (7, 86, 1, .84), (8, 82, .5, .90), (8.5, 84, .5, .73),
     (9, 86, .5, .84), (9.5, 88, .5, .76),
     (10, 89, .5, .96), (10.5, 91, .5, .83),
     (11, 93, .5, .90), (11.5, 94, .5, 1.),
     (12, 89, 3.5, 1.15)),
    ((0, 88, 1, 1.), (1, 85, 1, .86), (2, 81, 1, .86),
     (3, 79, 1, .82), (4, 85, 1, 1.), (5, 88, 1, .88),
     (6, 91, 1, 1.), (7, 93, 1, 1.04), (8, 91, .5, 1.),
     (8.5, 89, .5, .78), (9, 88, .5, .89), (9.5, 86, .5, .78),
     (10, 85, .5, .91), (10.5, 82, .5, .78), (11, 81, .5, .89),
     (11.5, 79, .5, .78), (12, 76, 1, .95), (13, 74, 1, .83),
     (14, 73, 2, 1.03)),
)


def _soft_ramp(t, duration):
    x = np.minimum(1.0, t / duration)
    return x * x * (3.0 - 2.0 * x)


def neoclassical_battle(bus, rate, intro, finish):
    """Add a self-contained battle bed to a mono float bus; never touch bookends."""
    start, stop = max(0, round(intro * rate)), min(len(bus), round(finish * rate))
    count = stop - start
    if count < 2:
        return
    mix = np.zeros(count, dtype=np.float32)

    @lru_cache(maxsize=144)
    def note(voice, pitch, duration, bow):
        t = np.arange(duration, dtype=np.float32) / rate
        frequency = 440 * 2 ** ((pitch - 69) / 12)
        phase = (tau * frequency) * t
        length = duration / rate
        if voice == "pluck":
            # Rapid loss of upper harmonics and two closely spaced courses.
            phase += .42 * (1 - np.exp(-t / .006))
            y = .54 * np.sin(phase) + .25 * np.sin(phase * 1.002 + .19)
            for harmonic, weight, decay in ((2, .33, .12), (3, .28, .085),
                                            (5, .22, .060), (8, .11, .029)):
                if frequency * harmonic < .45 * rate:
                    y += weight * np.sin(harmonic * phase) * np.exp(-t / decay)
            y *= np.exp(-t / .25) * _soft_ramp(t, .003)
            release = .038
        elif voice == "kettle":
            phase += tau * 38 * .028 * (-np.expm1(-t / .028))
            y = np.sin(phase) + .32 * np.sin(1.49 * phase) * np.exp(-t / .052)
            y *= np.exp(-t / .135) * _soft_ramp(t, .005)
            release = .057
        else:
            cello = voice == "cello"
            solo = voice == "solo"
            # Alternate bow direction via transients. Vibrato blooms after the
            # onset; quick détaché notes remain mostly centered on the pitch.
            bloom = _soft_ramp(t, .100 if cello else .137)
            phase += .53 * (1 - np.exp(-t / .022)) * bow
            phase += .50 * bloom * np.sin(tau * (4.8 if cello else 5.65) * t)
            harmonics = ((.73, .43, .24, .17, .11, .07, .040) if cello
                         else (.64, .44, .31, .23, .15, .10, .057, .037))
            y = np.zeros_like(t)
            for partial, weight in enumerate(harmonics, 1):
                if frequency * partial >= .45 * rate:
                    break
                strike = 1.0 + (.31 + .13 * bow) * np.exp(-t / .021)
                y += weight * np.sin(partial * phase + .125 * partial ** 2) * (
                    1.0 if partial < 3 else strike
                )
            # Tiny bow-pressure swells, with soft releases rather than gates.
            y *= (.79 + .17 * np.sin(np.pi * t / length)
                  + .04 * np.sin(tau * 3.1 * t + .66 * bow))
            attack = .014 if solo else .024 if cello else .031
            y *= _soft_ramp(t, min(length * .30, attack))
            release = min(length * .32, .040 if solo else .072 if cello else .081)
        y *= _soft_ramp(length - t, release)
        return y

    def add(at, beats, pitch, gain, voice, bow=1):
        pos = round(at * rate)
        n = min(round(beats * _BEAT * rate), count - pos)
        if n >= 2:
            mix[pos:pos + n] += gain * note(voice, pitch, n, bow)

    for bar in range(ceil(count / rate / _BAR)):
        section_bar = bar % len(_PROGRESSION)
        phrase_bar = section_bar % 4
        episode = 8 <= section_bar < 12
        solo = _SOLO_START <= section_bar < _SOLO_START + len(_SOLO)
        returning = section_bar >= _SOLO_START + len(_SOLO)
        at = bar * _BAR
        bass, fifth, upper = _HARMONY[_PROGRESSION[section_bar]]
        # Ground rhythm breathes on beats two and four; at the dominant,
        # the continuo pauses to expose the C-sharp before the D return.
        low = ((0., 1.55, bass, .155), (2., .83, fifth, .11),
               (3.12, .65, bass, .10))
        if phrase_bar == 3:
            low = ((0., 1.65, bass, .153), (2., 1.42, fifth, .112))
        for index, (beat, length, pitch, gain) in enumerate(low):
            add(at + beat * _BEAT, length, pitch, gain * (.88 if solo else 1.), "cello",
                -1 if index % 2 else 1)
        if not episode and phrase_bar in (0, 2):
            add(at, 1.04, 38 if phrase_bar == 0 else 45, .13, "kettle")
        if episode:
            continuo = ((.0, 0), (.5, 1), (1., 2), (1.5, 1),
                         (2., 0), (2.5, 1), (3., 2), (3.5, 1))
        else:
            continuo = ((.0, 0), (1., 1), (1.5, 2),
                         (2.5, 1), (3.25, 2)) if phrase_bar != 3 else (
                (0., 0), (1., 1), (2., 3), (2.5, 2))
        for index, (beat, degree) in enumerate(continuo):
            add(at + beat * _BEAT, .65 if episode else .54, upper[degree],
                (.070 if solo else .115 if episode else .091) * (1.0 if index % 2 == 0 else .78),
                "pluck")
        line = (_SOLO if solo else _EPISODE if episode else _ANSWER if 4 <= section_bar < 8
                else _SUBJECT)[phrase_bar]
        if returning:
            add(at, 1.66, upper[1], .067, "cello")
            add(at + 2 * _BEAT, 1.52, upper[2], .056, "cello", -1)
        for index, (step, pitch, length, accent) in enumerate(line):
            offset = at + step * _BEAT / 4
            duration = (length / 4) * (.91 if length <= 2 else .96)
            direction = -1 if index % 2 else 1
            add(offset, duration, pitch, accent * (.285 if solo else .145 if episode else .221),
                "solo" if solo else "violin", direction)
            if returning and length >= 3:
                add(offset + .010, duration * .97, pitch - 12, accent * .060,
                    "cello", -direction)
    # One quiet early reflection ties the voices together in mono.
    echo = round(.044 * rate)
    if 0 < echo < count:
        mix[echo:] += .085 * mix[:-echo]
    out = .54 * np.tanh(mix / .56)
    tail = min(count, max(2, round(.078 * rate)))
    out[-tail:] *= np.linspace(1, 0, tail, dtype=np.float32)
    bus[start:stop] += out
