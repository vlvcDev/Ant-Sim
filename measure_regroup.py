"""Paired Ore Siege evaluation of the first qualifying retreat squad."""

import argparse
from collections import Counter
import json

from reel_flash_flood import OPENING_TRAFFIC_SECONDS, flood_roll
from reel_hybrid import OreSiege
from reel_pool import choose_random_pools, roll_pool_sizes
from reel_regroup import CHECKS
from reel_timing import FPS


def play(seed, *, regroup):
    m = OreSiege(seed,hero_event=True,cave_in_event=True,regroup=regroup,observe_regroup=True)
    use_flood = flood_roll(seed) and roll_pool_sizes(seed)
    opening = OPENING_TRAFFIC_SECONDS*FPS
    terrain = tuple(map(tuple,m.cave)) if use_flood else None
    traffic = Counter()
    while not m.finished and m.tick < 150*FPS:
        m.step()
        if use_flood:
            if m.tick <= opening and m.tick % 4 == 0:
                traffic.update((int(a.x),int(a.y)) for a in m.ants)
            if m.tick == opening:
                m.configure_flood(choose_random_pools(terrain,m.forts,m.food,traffic,seed))
    winners = m.leaders() if m.finished else ()
    events = m.regroup.events
    first = events[0] if events else None
    return dict(seed=seed,tick=m.tick,winner=winners[0] if len(winners)==1 else None,
                scores=m.scores,ore=list(m.ore_delivered),events=len(events),
                first=None if first is None else dict(
                    tick=first.tick,team=first.team,fort=first.fort,contact=first.contact,
                    size=len(first.squad),foes=first.enemy,
                    survivors=[first.survived.get(k) for k in CHECKS],
                    arrivals=len(first.arrived),left_fort=first.departures,
                    released=dict(Counter(first.released.values()))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",type=int,default=12154000)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--regroup",action="store_true")
    args=p.parse_args()
    if args.count<1:
        p.error("--count must be positive")
    for seed in range(args.start,args.start+args.count):
        print(json.dumps(play(seed,regroup=args.regroup)),flush=True)
