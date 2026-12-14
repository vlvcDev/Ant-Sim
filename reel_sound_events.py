"""Original arcade sound cues tied to simulation events, not camera cuts."""

from reel_war import OVERTIME_TICK

# Each voice is (delay, Hz, duration, gain, second harmonic, Hz/sec).
# Little score cues are short; larger events have a distinctive rhythm/register.
CUE_VOICES = {
    "trapped-nest": ((0, 147, .34, .44, .83, -230), (0, 920, .10, .24, .80, -6650),
                     (.07, 290, .21, .23, .79, -920), (.17, 167, .25, .12, .36, -320)),
    "invader-arrival": ((0, 392, .18, .23, .26, 35), (.12, 587, .29, .20, .45, -12)),
    "invader-fire": ((0, 180, .30, .28, .82, -210), (.07, 430, .10, .22, .65, -1500),
                     (.16, 520, .12, .22, .73, -2000), (.25, 640, .17, .19, .55, -2300)),
    "invader-bullet": ((0, 120, .40, .48, .82, -238), (0, 665, .13, .31, .90, -5200),
                       (.10, 245, .24, .16, .70, -670)),
    "invader-bullet-impact": ((0, 110, .33, .46, .60, -180), (0, 590, .13, .24, .86, -2900)),
    "invader-acid": ((0, 940, .17, .19, .80, -1850), (.13, 710, .22, .24, .66, -1450),
                     (.33, 420, .19, .18, .50, 420), (.46, 530, .16, .15, .50, -490)),
    "warning": ((0, 145, .16, .20, .60, -290),),
    "save": ((0, 1480, .10, .24, .45, -10300), (0, 235, .13, .14, 0, -850)),
    "crack": ((0, 690, .12, .10, .72, -3200), (.27, 570, .15, .10, .67, -2200)),
    "ceiling-crack": ((0, 78, .62, .16, .65, -22), (.08, 680, .18, .19, .55, -1800),
                      (.35, 995, .20, .22, .69, -2400)),
    "collapse": ((0, 100, .58, .43, .55, -95), (0, 515, .24, .21, .86, -1250),
                 (.10, 315, .28, .15, .78, -620), (.22, 147, .36, .14, .59, -205)),
    "breach": ((0, 145, .28, .22, .60, -410), (0, 760, .18, .15, .74, -3700)),
    "hero-rises": ((0, 392, .26, .22, .38, 20), (.08, 587, .28, .22, .35, 12),
                   (.17, 784, .48, .27, .43, 10), (.19, 1175, .31, .12, .25, -10)),
    "hero-falls": ((0, 330, .24, .25, .65, -650), (.09, 208, .30, .24, .50, -320),
                   (.19, 98, .39, .26, .55, -120)),
    "hero-fades": ((0, 988, .32, .18, .18, -130), (.12, 740, .31, .16, .12, -170),
                   (.22, 494, .48, .15, .08, -155)),
    "last-stand": ((0, 156, .27, .31, .52, -410), (.12, 132, .34, .37, .60, -205),
                   (.15, 247, .30, .17, .70, 35)),
    "truce-start": ((0, 523, .24, .18, .13, 5), (.07, 659, .24, .18, .16, -4),
                    (.15, 784, .38, .20, .12, 3), (.15, 523, .38, .14, .12, 0)),
    "truce-end": ((0, 740, .10, .15, .30, -100), (.13, 392, .20, .21, .26, -220)),
    "flood-warning": ((0, 670, .16, .12, .55, 1800), (.19, 915, .20, .12, .35, -290)),
    "flash-flood": ((0, 115, .56, .29, .73, -125), (0, 325, .31, .19, .68, -810),
                    (.07, 780, .29, .14, .76, -2330), (.20, 148, .50, .12, .45, -80)),
    "living-bridge": ((0, 575, .18, .16, .60, 10), (.06, 790, .17, .12, .46, 15),
                      (.14, 1020, .26, .16, .23, -30)),
    "camp-taking": ((0, 1060, .07, .18, .42, -1780), (.07, 1450, .08, .15, .33, -550)),
    "fort-taking": ((0, 294, .18, .23, .30, 3), (.11, 587, .30, .23, .32, 3)),
    "colony-out": ((0, 182, .24, .29, .50, -120), (.15, 144, .42, .27, .30, -125)),
    "defectors": ((0, 466, .15, .16, .30, 15), (.06, 698, .15, .17, .27, 20),
                  (.12, 932, .24, .18, .22, 22)),
    "territory-hit": ((0, 314, .09, .17, .65, -780),),
    "territory-surge": ((0, 290, .09, .21, .65, -680), (.06, 432, .13, .18, .37, -460)),
    "overtime": ((0, 220, .18, .24, .35, 0), (.17, 220, .22, .24, .35, 0),
                 (.36, 311, .39, .26, .45, 0)),
    "duel": ((0, 196, .23, .20, .42, 0), (0, 294, .23, .14, .25, 0),
             (.20, 392, .31, .24, .24, 0)),
    "race-lead": ((0, 659, .13, .13, .24, 0), (.08, 880, .19, .17, .17, 0)),
    "race-capture": ((0, 405, .12, .17, .47, -1700), (.04, 880, .09, .12, .19, -3200)),
    "race-raid": ((0, 1160, .10, .15, .31, -380), (.07, 697, .10, .13, .24, -420)),
}
FEATURED_CUES = frozenset((
    "trapped-nest",
    "invader-arrival", "invader-fire", "invader-bullet", "invader-acid",
    "hero-rises", "hero-falls", "hero-fades", "last-stand", "truce-start", "truce-end",
    "collapse", "ceiling-crack", "colony-out", "duel", "overtime", "living-bridge", "flash-flood",
))
ORE_CUE_NAMES = {
    "TAKES THE LEAD": "race-lead", "RIVAL CAPTURED": "race-capture", "RAID": "race-raid",
}


def battle_sound_cues(match, *, truce_presentation=None):
    """One cue per kind and tick; losing a last fort uses the elimination sound."""
    cues = {(event.tick, "trapped-nest") for event in getattr(match, "trapped_nests", ())}
    final_loss = {}
    for tick, _, loser, site in match.taken:
        if loser in match.fallen:
            if loser not in final_loss or tick > final_loss[loser][0]:
                final_loss[loser] = (tick, site)
    final_sites = set(final_loss.values())
    cues.update((tick, "colony-out") for tick, _ in final_sites)
    cues.update((tick, "camp-taking") for tick, _, site, _ in match.recruited
                if (tick, site) not in final_sites)
    cues.update((tick, "fort-taking") for tick, _, _, site in match.taken
                if match.forts[site].home and (tick, site) not in final_sites)
    cues.update((rally.tick, "last-stand") for rally in match.rallies)
    cues.update((tick, "last-stand") for tick, *_ in getattr(match, "last_stands", ()))
    # A knockback hold shares the existing clutch-save cue.
    cues.update((tick, "save") for tick, *_ in match.knockback_breaks)
    cues.update((tick, "defectors") for tick, *_ in getattr(match, "conversions", ()))
    cues.update((tick, "territory-surge" if damage >= 4 else "territory-hit")
                for damage, (tick, _) in getattr(match, "first_territory_hits", {}).items())
    flood = getattr(match, "flash_flood", None)
    if flood:
        cues.add((flood.warned_at, "flood-warning"))
        if flood.burst_at is not None:
            cues.add((flood.burst_at, "flash-flood"))
    bridge = getattr(match, "living_bridge", None)
    if bridge and bridge.opened_at is not None:
        cues.add((bridge.opened_at, "living-bridge"))
    invader = getattr(match, "invader", None)
    if invader is not None:
        cues.add((invader.start, "invader-arrival"))
        # Short performances often overlap within a group. Keep one sound
        # per cluster of shots, without accidentally cueing a missed attack.
        last = -10_000
        for tick in sorted(set(getattr(invader, "shots", ()))):
            if tick <= match.tick and tick-last >= 18:
                cues.add((tick, "invader-"+match.invader_kind))
                last = tick
        if (match.invader_kind == "bullet" and invader.shots and invader.hit is not None
                and invader.impact <= match.tick and invader.impact < invader.end):
            cues.add((invader.impact, "invader-bullet-impact"))
    arrival = getattr(match, "hero_arrival", None)
    if arrival:
        cues.add((arrival[0], "hero-rises"))
    ending = getattr(match, "hero_exit", None)
    if ending:
        cues.add((ending[0], "hero-fades" if ending[3] == "expired" else "hero-falls"))
    truce = getattr(match, "truce", None)
    if truce:
        start = truce.tick if truce_presentation is None else truce_presentation.start
        end = match.truce_ended if truce_presentation is None else truce_presentation.end
        if start is not None:
            cues.add((start, "truce-start"))
        if end is not None:
            cues.add((end, "truce-end"))
    if match.duel_at is not None and match.duel_at < match.tick:
        cues.add((match.duel_at, "duel"))
    if match.tick > OVERTIME_TICK:
        cues.add((OVERTIME_TICK+1, "overtime"))
    return tuple(sorted(cues))


def ore_sound_cues(race, frames):
    """Preplay the resource race to capture its existing lead, raid and capture beats."""
    cues = []
    for _ in range(frames):
        race.step()
        if race.event and race.event[0] == race.tick:
            tick, kind, _ = race.event
            cues.append((tick, ORE_CUE_NAMES[kind]))
    return tuple(cues)
