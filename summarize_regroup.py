"""Aggregate paired first-squad survival and match pacing."""

import argparse
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean, median

from reel_timing import FPS


def load(path):
    return {r["seed"]:r for line in Path(path).read_text().splitlines() if line
            for r in (json.loads(line),)}


def estimate(delta):
    if not delta:
        return None
    rng = Random(82888)
    sample = sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
    return dict(mean=round(mean(delta),3),median=round(median(delta),3),
                ci95=[round(sample[i],3) for i in (125,4874)])


def summarize(off,on):
    pairs = [(off[k],on[k]) for k in sorted(off.keys()&on.keys())]
    first_matches = []
    mismatch = []
    for a,b in pairs:
        x,y = a["first"],b["first"]
        if x is None and y is None:
            continue
        if (not x or not y or any(x[k]!=y[k] for k in ("tick","team","fort","size","foes"))
                or not all(isclose(i,j,rel_tol=0.,abs_tol=1e-9) for i,j in zip(x["contact"],y["contact"]))):
            mismatch.append(a["seed"])
        else:
            first_matches.append((a,b,x,y))
    results = {}
    for i,seconds in enumerate((3,6)):
        cohorts = [(x,y) for _,_,x,y in first_matches
                   if None not in (x["survivors"][i],y["survivors"][i])]
        off_alive = sum(x["survivors"][i] for x,y in cohorts)
        on_alive = sum(y["survivors"][i] for x,y in cohorts)
        results[seconds] = dict(squads=len(cohorts),started=sum(x["size"] for x,y in cohorts),
                                off_alive=off_alive,on_alive=on_alive,
                                delta_per_group=estimate([y["survivors"][i]-x["survivors"][i] for x,y in cohorts]))
    complete = [(a,b) for a,b in pairs if None not in (a["winner"],b["winner"])]
    first_complete = [(a,b,x) for a,b,x,y in first_matches
                      if None not in (a["winner"],b["winner"])]
    return dict(pairs=len(pairs),first_squads=len(first_matches),mismatching=mismatch,
                checkpoints=results,ordered_total=sum(y["size"] for _,_,x,y in first_matches),
                arrived_total=sum(y["arrivals"] for _,_,x,y in first_matches),
                left_fort_after_arriving_at_6s=sum(y["left_fort"] or 0 for _,_,x,y in first_matches),
                treated_first_squad_released=dict(
                    (key,sum(y["released"].get(key,0) for _,_,x,y in first_matches))
                    for key in ("reinforced","rested","deadline","interrupted")),
                decisive_pairs=len(complete),winners_changed=sum(a["winner"]!=b["winner"] for a,b in complete),
                control_censored=sum(a["winner"] is None for a,b in pairs),
                experiment_censored=sum(b["winner"] is None for a,b in pairs),
                seconds=dict(off=round(mean(a["tick"]/FPS for a,b in complete),2),
                             on=round(mean(b["tick"]/FPS for a,b in complete),2),
                             delta=estimate([(b["tick"]-a["tick"])/FPS for a,b in complete])),
                first_squad_colony_wins=dict(n=len(first_complete),
                     off=sum(a["winner"]==x["team"] for a,b,x in first_complete),
                     on=sum(b["winner"]==x["team"] for a,b,x in first_complete)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control")
    p.add_argument("regroup")
    arg=p.parse_args()
    print(json.dumps(summarize(load(arg.control),load(arg.regroup)),indent=2))
