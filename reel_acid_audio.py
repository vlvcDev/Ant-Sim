"""Original Acid Spitter foley: percolation, one launch, and a wet landing."""

from reel_bullet_audio import _ChargeBus

ACID_CUES = ("acid-volley-charge", "acid-volley-fire", "acid-volley-splash",
            "acid-volley-return")


def _bubble(s, at, pitch, strength, span=.14):
    s.tone(at, span, strength, pitch, pitch*1.55, attack=.012, fall=span*.68,
           harmonics=(1., .25, .12))
    s.grit(at+.025, .047, strength*.34, attack=.006, fall=.039, color=1280.)


def acid_build_up(rate, seconds):
    s = _ChargeBus(rate, seconds, 12533)
    s.tone(.03, 3.56, .12, 57, 82, attack=.36, fall=.18, harmonics=(1., .36, .17))
    for i, at in enumerate((.22, .48, .69, 1.03)):
        s.step(at, .31+.07*i)
        s.grit(at+.04, .145, .047, attack=.02, fall=.11, color=1080.+180*i)
    s.step(1.58, .76)
    s.grit(1.58, .20, .16, attack=.012, fall=.17, color=1450.)
    for i, at in enumerate((1.77, 2.04, 2.27, 2.43, 2.58, 2.76, 2.9, 3.06, 3.24, 3.39)):
        _bubble(s, at, 96+(i%4)*29+i*10, .085+.009*i)
    s.tone(2.73, .79, .21, 270, 609, attack=.12, fall=.17, harmonics=(1., .22, .14))
    s.grit(2.74, .82, .19, attack=.38, fall=.09, color=1930.)
    s.tone(3.48, .105, .36, 162, 51, attack=.008, fall=.09, harmonics=(1., .32))
    return s.out()


def acid_cue(kind, rate):
    if kind == "acid-volley-charge":
        s = _ChargeBus(rate, 1.5, 12534)
        for i, at in enumerate((.23, .49, .72, .89, 1.11)):
            _bubble(s, at, 92+i*22, .088+.009*i)
        s.grit(.52, .91, .082, attack=.49, fall=.16, color=935.)
    elif kind == "acid-volley-fire":
        s = _ChargeBus(rate, .78, 12535)
        s.tone(.0, .33, .46, 290, 83, attack=.007, fall=.30, harmonics=(1., .48, .15))
        s.grit(.0, .33, .28, attack=.011, fall=.30, color=1850.)
        s.tone(.09, .55, .13, 548, 218, attack=.047, fall=.45, harmonics=(1., .32))
    elif kind == "acid-volley-splash":
        s = _ChargeBus(rate, 1.68, 12536)
        for i, at in enumerate((.0, .023, .055, .093, .132)):
            s.tone(at, .20, .24-i*.028, 143+i*36, 59+i*12, attack=.006,
                   fall=.16, harmonics=(1., .37))
            s.grit(at, .29, .24-i*.024, attack=.005, fall=.26, color=1280.+150*i)
        s.grit(.16, 1.31, .14, attack=.075, fall=1.13, color=1990.)
        for i, at in enumerate((.28, .53, .69, .96, 1.25)):
            _bubble(s, at, 90+i*19, .14/(1.+i*.4), span=.17)
    elif kind == "acid-volley-return":
        s = _ChargeBus(rate, .81, 12537)
        s.step(.26, .16)
        s.step(.41, .11)
        s.grit(.34, .43, .05, attack=.045, fall=.35, color=870.)
    else:
        raise ValueError(f"Unknown Acid Spitter cue: {kind}")
    return s.out()
