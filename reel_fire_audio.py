"""Original Fire Ant Trio foley: three arrivals, ignition, then one bassy rush."""

from reel_bullet_audio import _ChargeBus

FIRE_TRIO_CUES = ("fire-trio-charge", "fire-trio-fire", "fire-trio-return")


def fire_trio_build_up(rate, seconds):
    s = _ChargeBus(rate, seconds, 73013)
    s.tone(.08, 3.48, .12, 49, 65, attack=.36, fall=.13, harmonics=(1., .63, .24))
    s.grit(.12, 2.82, .052, attack=.38, fall=.27, color=380.)
    for i, at in enumerate((.48, 1.06, 1.20)):
        s.step(at, .61 + .11*i)
        s.grit(at+.06, .29, .12, attack=.02, fall=.23, color=1000.+310*i)
        s.tone(at+.105, .26, .092, 178+i*26, 105+i*24, fall=.18, harmonics=(1., .45))
    s.grit(1.56, .14, .14, attack=.025, fall=.10, color=1760.)
    # Gallery scrape, ledge landing, then one synchronized pivot.
    s.grit(.25, .57, .073, attack=.10, fall=.34, color=1150.)
    s.grit(.82, .37, .087, attack=.19, fall=.13, color=1440.)
    s.step(2.61, .63)
    s.grit(2.60, .12, .21, attack=.006, fall=.11, color=2150.)
    for i, at in enumerate((2.22, 2.51, 2.73)):
        s.grit(at, .10, .13+i*.03, attack=.008, fall=.073, color=2500.+380*i)
        s.tone(at, 3.58-at, .082, 91+i*26, 246+i*79, attack=.09, fall=.17,
               harmonics=(1., .44, .13))
    s.grit(2.98, .61, .255, attack=.37, fall=.07, color=815.)
    s.tone(3.49, .10, .34, 146, 51, attack=.006, fall=.09, harmonics=(1., .39))
    return s.out()


def fire_trio_cue(kind, rate):
    if kind == "fire-trio-charge":
        s = _ChargeBus(rate, 1.55, 73014)
        for i, at in enumerate((.06, .22, .38)):
            s.step(at, .19+i*.03)
        s.grit(.52, .97, .13, attack=.61, fall=.16, color=690.)
        s.tone(.58, .90, .073, 88, 217, attack=.48, fall=.115, harmonics=(1., .28))
    elif kind == "fire-trio-fire":
        s = _ChargeBus(rate, 1.86, 73015)
        s.tone(.0, .72, .47, 109, 32, attack=.005, fall=.65, harmonics=(1., .51, .14))
        # Three pressure waves within a single audiovisual beat.
        for i, at in enumerate((.0, .027, .059)):
            s.grit(at, .78+i*.13, .29-i*.036, attack=.011, fall=.74, color=730.+350*i)
        s.grit(.19, 1.56, .12, attack=.11, fall=1.28, color=288.)
        for i, at in enumerate((.37, .52, .65, .84, 1.1, 1.31)):
            s.grit(at, .065, .092/(1.+i*.17), attack=.005, fall=.058, color=2500.+190*i)
    elif kind == "fire-trio-return":
        s = _ChargeBus(rate, .92, 73016)
        for at in (.12, .27, .41):
            s.step(at, .12)
        s.grit(.21, .64, .044, attack=.08, fall=.47, color=1150.)
    else:
        raise ValueError(f"Unknown Fire Ant Trio cue: {kind}")
    return s.out()
