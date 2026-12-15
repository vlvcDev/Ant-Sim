"""Compare early warrior production and safer-trail matches on matched seeds."""

import argparse
from collections import Counter
import json

from reel_flash_flood import OPENING_TRAFFIC_SECONDS, flood_roll
from reel_hybrid import OreSiege
from reel_pool import choose_random_pools, roll_pool_sizes
from reel_timing import FPS

WINDOWS = (10,15,20)
MAX_TICKS = 150*FPS


def play(seed, *, safer_trails=False):
    options = {"safer_trails": True} if safer_trails else {}
    m = OreSiege(seed,hero_event=True,cave_in_event=True,**options)
    use_flood = flood_roll(seed) and roll_pool_sizes(seed)
    terrain = tuple(map(tuple,m.cave)) if use_flood else None
    traffic = Counter()
    opening = OPENING_TRAFFIC_SECONDS*FPS
    checkpoints = {}
    losses = [0]*4
    original_defeat = m._record_defeat

    def record(attacker,victim):
        losses[victim.colony["id"]] += int(victim.worker)
        original_defeat(attacker,victim)

    m._record_defeat = record
    while not m.finished and m.tick < MAX_TICKS:
        m.step()
        if use_flood:
            if m.tick <= opening and m.tick % 4 == 0:
                traffic.update((int(a.x),int(a.y)) for a in m.ants)
            if m.tick == opening:
                m.configure_flood(choose_random_pools(terrain,m.forts,m.food,traffic,seed))
        if m.tick % FPS == 0 and m.tick//FPS in WINDOWS and not m.finished:
            checkpoints[m.tick//FPS] = {"births":list(m.ore_delivered),
                                        "alive":[m._warrior_population()[i] for i in range(4)]}
    winners = m.leaders() if m.finished else ()
    danger = getattr(m,"trail_danger",None)
    return dict(seed=seed,tick=m.tick,winner=winners[0] if len(winners)==1 else None,
                scores=m.scores,ore=list(m.ore_delivered),early=checkpoints,
                danger=list(danger.activations) if danger is not None else [],
                worker_losses=losses)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",type=int,default=12154000)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--safer-trails",action="store_true")
    args=p.parse_args()
    for seed in range(args.start,args.start+args.count):
        print(json.dumps(play(seed,safer_trails=args.safer_trails)),flush=True)
