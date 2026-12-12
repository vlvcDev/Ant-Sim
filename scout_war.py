"""Scout complete Ant War battles without encoding video or changing the winner."""

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
import json
from pathlib import Path

from reel_timing import FPS, INTRO, REVEAL
from reel_war import War
from reel_war_pace import PaceProbe, full_match_frames, playback_ticks

STORIES = ("counterattack", "save", "duel")


@dataclass(frozen=True)
class Beat:
    score: float
    at: float
    why: str


@dataclass(frozen=True)
class Match:
    seed: int
    seconds: int
    layout: str
    starting_ants: int
    winner: str
    story: dict[str, Beat]
    tunnel: float | None


def scout(seed, limit=110):
    war = War(seed)
    pace = PaceProbe()
    pressure, recovery, saves, duels, trades = {}, {}, [], [], []
    out = {}
    previous = 0
    while not war.finished and war.tick < limit * FPS:
        holds = [fort.siege.ticks for fort in war.forts]
        war.step()
        pace.observe(war)
        for cue in reversed(war.siege_cues):
            if cue.tick != war.tick:
                break
            if cue.kind == "save":
                fort = war.forts[cue.fort]
                saves.append((fort.hold - holds[cue.fort], cue.tick,
                              tuple(fort.center)))

        if len(war.taken) > previous:
            for tick, attacker, defender, fort in war.taken[previous:]:
                if attacker in pressure:
                    moment, ours, theirs, held = pressure[attacker]
                    score = 3 + 4*(1-ours/theirs) + min(theirs, 48)/24 + (2-held)
                    prior = recovery.setdefault(attacker, [])
                    prior.append((score, tick, moment, ours, theirs, held))
                if war.duel_at is not None and war.duel_at < tick:
                    trades.append((tick, attacker, fort))
                if defender in war.fallen:
                    out.setdefault(defender, tick)
            previous = len(war.taken)

        if war.tick % (FPS//3) or war.tick < 8*FPS:
            continue
        alive = war.leaders()
        forts = Counter(f.owner for f in war.forts)
        ants = Counter(a.colony["id"] for a in war.ants)
        if war.taken:
            for team in alive:
                rival = max((ants[i] for i in alive if i != team), default=0)
                ours = ants[team]
                if forts[team] <= 2 and rival >= max(8, 1.5*ours):
                    value = ours/rival + .15 * (forts[team]-1)
                    if (team not in pressure or value < (
                            pressure[team][1]/pressure[team][2] + .15*(pressure[team][3]-1))):
                        pressure[team] = (war.tick, ours, rival, forts[team])
        if len(alive) == 2:
            a, b = alive
            if min(ants[a], ants[b]) and abs(forts[a]-forts[b]) <= 2:
                ratio = min(ants[a], ants[b]) / max(ants[a], ants[b])
                if ratio >= .6:
                    duels.append((war.tick, ratio, (ants[a], ants[b]), (forts[a], forts[b])))

    if not war.finished:
        return None
    winner, = war.leaders()
    frames = playback_ticks(full_match_frames(war.tick), war.tick, pace.protected)

    def video_time(tick):
        return round(INTRO + bisect_left(frames, tick)/FPS, 2)

    story = {}
    rebounds = []
    for team, attempts in recovery.items():
        for score, capture_tick, underdog_tick, ours, theirs, held in attempts:
            survived = (out.get(team, war.tick) - capture_tick)/FPS
            if survived >= 6 or team == winner:
                rebounds.append((score + min(survived, 18)/6 + 3*(team == winner),
                                 capture_tick, underdog_tick, ours, theirs, held, team, survived))
    if rebounds:
        score, tick, underdog, ours, theirs, held, team, survived = max(rebounds)
        story["counterattack"] = Beat(round(score, 2), video_time(tick),
            f"{war.teams[team].callsign} had {held} fort{'s' if held != 1 else ''} and "
            f"{ours} ants vs. {theirs} at {video_time(underdog):.2f}s, took a rival fort, "
            + ("and won." if team == winner else f"and stayed in another {survived:.0f}s."))
    if saves:
        remaining, tick, center = min(saves)
        story["save"] = Beat(round(12-remaining/2 + min(len(saves),3)*.4,2), video_time(tick),
                             f"Fort {center} held with {remaining} frame{'s' if remaining != 1 else ''} left.")
    close = [item for item in duels if war.tick-12*FPS <= item[0] <= war.tick-1*FPS]
    if close:
        tick, ratio, sizes, holdings = max(close, key=lambda x: x[1]*3 - (war.tick-x[0])/FPS/6)
        score = 5*ratio + 4 + min(len(close), 16)/8
        story["duel"] = Beat(round(score, 2), video_time(tick),
                             f"Last two colonies: {sizes[0]} vs. {sizes[1]} ants, "
                             f"{holdings[0]} vs. {holdings[1]} forts.")
    else:
        # A real late reversal is another kind of contested finale, even
        # if the armies are not equal. Don't pass a routine takedown as one.
        threats = [(t, a, f) for t,a,f in trades if a != winner and t >= war.tick-22*FPS]
        if threats:
            tick, team, fort = max(threats)
            story["duel"] = Beat(round(6 + min(len(threats),3)*.8,2), video_time(tick),
                                 f"{war.teams[team].callsign} took fort "
                                 f"{war.forts[fort].center} in the final duel before the winner took it back."
                                 if any(t > tick and i == winner and f == fort for t,i,f in trades)
                                 else f"{war.teams[team].callsign} took a rival fort in the final duel.")
    return Match(seed, INTRO + len(frames)//FPS + REVEAL, war.map.fortress_layout,
                 war.starting_ants, war.teams[winner].callsign, story,
                 video_time(war.tunnel.opened_at) if war.tunnel and war.tunnel.opened_at else None)


def select_pairs(matches, short, long):
    """Maximize story coverage first; avoid duplicate seeds and favor like-for-like pairs."""
    options = {}
    for kind in STORIES:
        buckets = []
        for lo, hi in (short, long):
            bucket = sorted((m for m in matches if lo <= m.seconds <= hi and kind in m.story),
                            key=lambda m: (-m.story[kind].score, m.seed))[:12]
            buckets.append(bucket)
        pairs = []
        for a, b in product(*buckets):
            if a.seed == b.seed:
                continue
            similarity = (.9 if a.layout == b.layout else 0) - abs(a.starting_ants-b.starting_ants)*.08
            pairs.append((a.story[kind].score + b.story[kind].score + similarity, a, b))
        options[kind] = sorted(pairs, key=lambda p: (-p[0], p[1].seed, p[2].seed))[:30]

    best_score, best = (-1, 0), []

    def search(index, used, pairs, score):
        nonlocal best_score, best
        if index == len(STORIES):
            variety = {match.layout for _, a, b in pairs for match in (a, b)}
            key = (len(pairs), score + 1.25*len(variety))
            if key > best_score:
                best_score, best = key, pairs
            return
        kind = STORIES[index]
        search(index+1, used, pairs, score)
        for value, a, b in options[kind]:
            if a.seed not in used and b.seed not in used:
                search(index+1, used | {a.seed, b.seed},
                       pairs + [(kind, a, b)], score+value)

    search(0, set(), [], 0)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=220)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=110, help="seconds of live play for scouting only")
    p.add_argument("--short", type=int, nargs=2, default=(35,45), metavar=("MIN","MAX"))
    p.add_argument("--long", type=int, nargs=2, default=(60,75), metavar=("MIN","MAX"))
    p.add_argument("--json", type=Path, help="save the shortlist and observations")
    args = p.parse_args()
    if min(args.count, args.workers, args.limit) <= 0:
        p.error("count, workers, and limit must be positive")
    if not 0 < args.short[0] <= args.short[1] < args.long[0] <= args.long[1]:
        p.error("short and long runtime bands must be positive and must not overlap")
    with ProcessPoolExecutor(args.workers) as pool:
        matches = [m for m in pool.map(partial(scout, limit=args.limit),
                                      range(args.start,args.start+args.count)) if m]
    slate = select_pairs(matches,args.short,args.long)
    print(f"{len(matches)}/{args.count} decisive before the scouting limit.")
    for kind, a, b in slate:
        for band, m in (("short",a),("long",b)):
            beat = m.story[kind]
            print(f"{kind:>8} {band}: seed {m.seed}, {m.seconds}s, {m.layout}, "
                  f"{m.starting_ants}/colony | {beat.at:.2f}s: {beat.why}")
    if len(slate) < len(STORIES):
        print("Not all story/length pairs were available. Scan more seeds or widen the bands.")
    if args.json:
        data = {"attempted": args.count, "finished": len(matches),
                "start": args.start, "limit": args.limit,
                "bands": {"short": args.short, "long": args.long},
                "pairs": [{"kind": k, "short": asdict(a), "long": asdict(b)} for k,a,b in slate],
                "matches": [asdict(m) for m in matches]}
        args.json.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
